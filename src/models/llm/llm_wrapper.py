import warnings
from contextlib import nullcontext
from typing import Any, Dict, List, Optional

import torch
from torch import Tensor

from src.modifiers import Modifier

try:
    from transformers.tokenization_utils_base import BatchEncoding
except ImportError:
    BatchEncoding = Dict

IGNORE_INDEX = -100
MAX_TXT_LEN = 16384
MAX_NEW_TOKENS = 32
PADDING_SIDE = 'left'


class LLM(torch.nn.Module):
    r"""A wrapper around a Large Language Model (LLM) from HuggingFace.

    model_name (str): The HuggingFace model name, *e.g.*, "llama2" or
        "gemma".
    num_params (int): Number of parameters (in billions), used for device mapping.
    dtype (torch.dtype, optional): Data type for the LLM (default: torch.bfloat16).
    """
    def __init__(
        self,
        model_name: str,
        num_params: int,
        dtype=torch.bfloat16,
    ) -> None:
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Load tokenizer and model
        kwargs = dict(revision='main', low_cpu_mem_usage=True)
        kwargs['device_map'] = f"cuda:{torch.cuda.current_device()}"
        kwargs['torch_dtype'] = dtype

        print(f"Setting up '{model_name}' with configuration: {kwargs}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=False,
        )
        # Fallback pad token to eos if not provided
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError("Tokenizer must have at least an eos_token_id")
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = PADDING_SIDE

        # Load model
        self.llm = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.device = self.llm.device
        self.dtype = dtype
        self.autocast_context = torch.amp.autocast(device_type="cuda", dtype=dtype)

        # Word embeddings
        self.word_embedding = self.llm.get_input_embeddings()
        emb_device = self.word_embedding.weight.device

        # Cache special token ids and embeddings on same device as embeddings
        self.bos_token_id = self.tokenizer.bos_token_id
        self.eos_token_id = self.tokenizer.eos_token_id
        self.pad_token_id = self.tokenizer.pad_token_id

        self.bos_embeds = self.word_embedding(
            torch.tensor(self.bos_token_id, device=emb_device)
        )
        self.pad_embeds = self.word_embedding(
            torch.tensor(self.pad_token_id, device=emb_device)
        )

        # Cache chat prompt template if available to avoid repeated transfers
        # (Assumes llm has attribute `chat_template`; adapt as needed)
        self.chat_template = getattr(self.llm, 'chat_template', None)

    def _encode_inputs(
        self,
        questions: List[str],
        contexts: Optional[List[str]] = None,
    ) -> tuple:
        batch_size = len(questions)
        # Apply chat template if available
        if self.chat_template:
            # Example: wrap user input using chat_template; adjust to actual API
            inputs = [self.chat_template.format(role="user", text=q) for q in questions]
            enc = self.tokenizer(inputs, add_special_tokens=False)
        else:
            enc = self.tokenizer(questions, add_special_tokens=False)

        ctx_enc = None
        if contexts is not None:
            if self.chat_template:
                ctx_inputs = [self.chat_template.format(role="system", text=c) for c in contexts]
                ctx_enc = self.tokenizer(ctx_inputs, add_special_tokens=False)
            else:
                ctx_enc = self.tokenizer(contexts, add_special_tokens=False)

        return batch_size, enc, ctx_enc

    def _label_input_ids(
        self,
        i: int,
        label: BatchEncoding,
    ) -> List[int]:
        ids = label.input_ids[i][:MAX_NEW_TOKENS]
        # Append eos_token_id
        return ids + [self.eos_token_id]

    def _input_ids(
        self,
        i: int,
        context: BatchEncoding,
        question: BatchEncoding,
    ) -> List[int]:
        ids: List[int] = []
        if context is not None:
            ids += context.input_ids[i][:MAX_TXT_LEN]
        ids += question.input_ids[i]
        # Append eos_token_id for user turn
        ids += [self.eos_token_id]
        return ids

    def _inputs_embeds(
        self,
        input_ids: List[int],
    ) -> Tensor:
        # Map token ids to embeddings
        token_tensor = torch.tensor(input_ids, device=self.word_embedding.weight.device)
        embeds = self.word_embedding(token_tensor)
        # Prepend bos_embeds
        return torch.cat([self.bos_embeds.unsqueeze(0), embeds], dim=0)

    def _pad_and_build_batch(
        self,
        batch_embeds: List[Tensor],
        batch_masks: List[List[int]],
        batch_labels: Optional[List[List[int]]] = None,
    ) -> tuple:
        max_len = max(x.size(0) for x in batch_embeds)
        padded_embeds = []
        padded_masks = []
        padded_labels = [] if batch_labels is not None else None

        for i, emb in enumerate(batch_embeds):
            pad_len = max_len - emb.size(0)
            # pad with pad_embeds
            pad_block = self.pad_embeds.unsqueeze(0).repeat(pad_len, 1)
            new_emb = torch.cat([pad_block, emb], dim=0)
            padded_embeds.append(new_emb)
            padded_masks.append([0] * pad_len + batch_masks[i])
            if batch_labels is not None:
                lbl = batch_labels[i]
                padded_labels.append([IGNORE_INDEX] * pad_len + lbl)

        inputs_embeds = torch.stack(padded_embeds, dim=0)
        attention_mask = torch.tensor(padded_masks, device=self.device)
        labels = torch.tensor(padded_labels, device=self.device) if padded_labels is not None else None
        return inputs_embeds, attention_mask, labels

    def _get_embeds(
        self,
        questions: List[str],
        contexts: Optional[List[str]] = None,
        embedding: Optional[List[Tensor]] = None,
        answers: Optional[List[str]] = None,
        modifier: Optional[Modifier] = None,
    ) -> tuple:
        bs, q_enc, c_enc = self._encode_inputs(questions, contexts)
        if modifier:
            q_enc, c_enc, embedding = modifier(q_enc, c_enc, embedding, self.tokenizer)

        batch_embeds = []
        batch_masks = []
        batch_labels = [] if answers is not None else None

        # Tokenize answers if provided
        lbl_enc = self.tokenizer(answers, add_special_tokens=False) if answers else None

        for i in range(bs):
            ids = self._input_ids(i, c_enc, q_enc)
            if answers:
                lbl_ids = self._label_input_ids(i, lbl_enc)
                ids += lbl_ids
            embeds = self._inputs_embeds(ids)
            batch_embeds.append(embeds)
            batch_masks.append([1] * embeds.size(0))
            if answers:
                batch_labels.append([IGNORE_INDEX] * (embeds.size(0) - len(lbl_ids)) + lbl_ids)

        return self._pad_and_build_batch(batch_embeds, batch_masks, batch_labels)

    def forward(
        self,
        questions: List[str],
        answers: List[str],
        contexts: Optional[List[str]] = None,
        embedding: Optional[List[Tensor]] = None,
    ) -> Tensor:
        inputs_embeds, attention_mask, labels = self._get_embeds(
            questions, contexts, embedding, answers
        )
        with self.autocast_context:
            out = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=labels,
            )
        return out.loss

    @torch.no_grad()
    def inference(
        self,
        questions: List[str],
        contexts: Optional[List[str]] = None,
        embedding: Optional[List[Tensor]] = None,
        max_tokens: Optional[int] = MAX_NEW_TOKENS,
    ) -> List[str]:
        inputs_embeds, attention_mask, _ = self._get_embeds(
            questions, contexts, embedding, None
        )
        with self.autocast_context:
            outputs = self.llm.generate(
                inputs_embeds=inputs_embeds,
                bos_token_id=self.bos_token_id,
                max_new_tokens=max_tokens,
                attention_mask=attention_mask,
                use_cache=True,
            )
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.model_name})"
