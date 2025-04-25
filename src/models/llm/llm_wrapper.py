from typing import Any, Dict, List, Optional

import torch
from torch import Tensor

from src.modifiers import Modifier

try:
    from transformers.tokenization_utils_base import BatchEncoding
except ImportError:
    BatchEncoding = Dict

import src.models.llm.api as litgptapi
import src.models.llm.lora as litgptlora

IGNORE_INDEX = -100
MAX_TXT_LEN = 16384
MAX_NEW_TOKENS = 32
PADDING_SIDE = 'left'
SYSTEM_PROMPT = "You are a helpful assistant."


class LLM(torch.nn.Module):
    r"""A wrapper around a Large Language Model (LLM) from HuggingFace.

    model_name (str): The HuggingFace model name, *e.g.*, :obj:`"llama2"` or
        :obj:`"gemma"`.
    num_params (int): An integer representing how many parameters the
        HuggingFace model has, in billions. This is used to automatically
        allocate the correct number of GPUs needed, given the available GPU
        memory of your GPUs.
    dtype (torch.dtype, optional): The data type to use for the LLM.
        (default :obj: `torch.bloat16`)
    """
    def __init__(
        self,
        model_name: str,
        use_lora: bool,
        trainer_ckpt_path,
    ) -> None:
        super().__init__()

        from transformers import AutoTokenizer

        self.model_name = model_name
        self.lora_config = None
        if use_lora:
            self.lora_config = litgptlora.Config(
                lora_r=8,
                lora_alpha=16,
                lora_dropout=0.05,
                lora_query=True,
                lora_value=True,
                bias=False,
            )
        self.llm = litgptapi.LLM.load(
            model=model_name,
            init="pretrained",
            distribute=None,
            lora_config=self.lora_config,
        )
        self.llm.trainer_setup(trainer_ckpt=trainer_ckpt_path)
        litgptlora.mark_only_lora_as_trainable(self.llm)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=False,
        )
        
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        self.tokenizer.padding_side = PADDING_SIDE
        self.word_embedding = self.llm.model.transformer.wte

        self._initialize_template_parts()
        
        pad_embed = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id)).unsqueeze(0)
        self.register_buffer('pad_embeds', pad_embed)
    
    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        self.word_embedding = self.llm.model.transformer.wte
        # Re-initialize template parts after model weights are moved
        self._initialize_template_parts()
        return self

    def _initialize_template_parts(self):
        prefix_embeds, suffix_embeds, suffix_ids = self._extract_template_parts()
        
        # Store these as buffers so they move with the model
        if hasattr(self, 'prefix_embeds'):
            self.prefix_embeds.copy_(prefix_embeds)
            if suffix_embeds is not None:
                self.suffix_embeds.copy_(suffix_embeds)
            if suffix_ids is not None:
                self.suffix_ids = suffix_ids
        else:
            self.register_buffer('prefix_embeds', prefix_embeds)
            if suffix_embeds is not None:
                self.register_buffer('suffix_embeds', suffix_embeds)
            if suffix_ids is not None:
                self.suffix_ids = suffix_ids
            else:
                self.suffix_ids = []

    def _extract_template_parts(self) -> tuple:
        try:
            if hasattr(self.tokenizer, "apply_chat_template"):
                MARKER = "CONTENT_MARKER"
                
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"{MARKER}"}
                ]
                
                template_text = self.tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False, 
                    add_generation_prompt=True
                )
                
                parts = template_text.split(MARKER)
                prefix = parts[0]
                suffix = parts[1] if len(parts) > 1 else ""
                
                prefix_tokens = self.tokenizer(prefix, add_special_tokens=False)
                prefix_embeds = self.word_embedding(
                    torch.tensor(prefix_tokens.input_ids).to(self.word_embedding.weight.device).long()
                )
                
                suffix_tokens = self.tokenizer(suffix, add_special_tokens=False)
                suffix_embeds = None
                suffix_ids = None
                if suffix:
                    suffix_ids = suffix_tokens.input_ids
                    suffix_embeds = self.word_embedding(
                        torch.tensor(suffix_ids).to(self.word_embedding.weight.device).long()
                    )
                
                return prefix_embeds, suffix_embeds, suffix_ids
                
        except Exception as e:
            prefix_text = ""
            suffix_text = ""
            
            prefix_tokens = self.tokenizer(prefix_text, add_special_tokens=True)
            prefix_embeds = self.word_embedding(
                torch.tensor(prefix_tokens.input_ids).to(self.word_embedding.weight.device).long()
            )
            
            suffix_embeds = None
            suffix_ids = []
            if suffix_text:
                suffix_tokens = self.tokenizer(suffix_text, add_special_tokens=False)
                suffix_ids = suffix_tokens.input_ids
                suffix_embeds = self.word_embedding(
                    torch.tensor(suffix_ids).to(self.word_embedding.weight.device).long()
                )
            
            return prefix_embeds, suffix_embeds, suffix_ids

    def _encode_inputs(
        self,
        question: List[str],
        context: Optional[List[str]] = None,
    ) -> tuple:
        batch_size = len(question)
        questions = self.tokenizer(question, add_special_tokens=False)
        if context is not None:
            context = self.tokenizer(context, add_special_tokens=False)

        return batch_size, questions, context, self.prefix_embeds, self.suffix_embeds, self.suffix_ids, self.pad_embeds

    def _label_input_ids(
        self,
        i: int,
        label: BatchEncoding,
        suffix_ids: List[int] = None,
    ) -> List[int]:
        label_input_ids = label.input_ids[i][:MAX_NEW_TOKENS]
        if suffix_ids:
            label_input_ids = label_input_ids + suffix_ids
        return label_input_ids

    def _input_ids(
        self,
        i: int,
        context: BatchEncoding,
        question: BatchEncoding,
    ) -> List[int]:
        input_ids: List[int] = []
        if context is not None:
            input_ids += context.input_ids[i][:MAX_TXT_LEN]
        input_ids += question.input_ids[i]
        return input_ids

    def _inputs_embeds(
        self,
        i: int,
        input_ids: List[int],
        prefix_embeds: Tensor,
        suffix_embeds: Optional[Tensor] = None,
        embedding: Optional[List[Tensor]] = None,
    ) -> Tensor:
        inputs_embeds = self.word_embedding(
            torch.tensor(input_ids, dtype=torch.long).to(prefix_embeds).long()
        )

        to_cat = [prefix_embeds]
        if embedding is not None and embedding[i] is not None:
            to_cat.append(embedding[i])
        to_cat.append(inputs_embeds)
        if suffix_embeds is not None:
            to_cat.append(suffix_embeds)
        return torch.cat(to_cat, dim=0)

    def _append_embeds(
        self,
        inputs_embeds: Tensor,
        batch_inputs_embeds: List[Tensor],
        batch_attention_mask: List[List[int]],
        label_input_ids: List[int] = None,
        batch_label_input_ids: Optional[List[List[int]]] = None,
    ) -> tuple:
        batch_inputs_embeds.append(inputs_embeds)
        batch_attention_mask.append([1] * inputs_embeds.size(0))
        if label_input_ids is not None:
            pad = inputs_embeds.size(0) - len(label_input_ids)
            label_input_ids = [IGNORE_INDEX] * pad + label_input_ids
            batch_label_input_ids.append(label_input_ids)
        return batch_inputs_embeds, batch_attention_mask, batch_label_input_ids

    def _pad_embeds(
        self,
        pad_embeds: Tensor,
        batch_inputs_embeds: List[Tensor],
        batch_attention_mask: List[List[int]],
        batch_label_input_ids: Optional[List[List[int]]] = None,
    ) -> tuple:
        max_length = max(x.size(0) for x in batch_inputs_embeds)
        batch_size = len(batch_inputs_embeds)
        for i in range(batch_size):
            pad = max_length - batch_inputs_embeds[i].size(0)
            batch_inputs_embeds[i] = torch.cat([
                pad_embeds.repeat(pad, 1),
                batch_inputs_embeds[i],
            ])
            batch_attention_mask[i] = [0] * pad + batch_attention_mask[i]
            if batch_label_input_ids is not None:
                batch_label_input_ids[i] = [IGNORE_INDEX] * pad + batch_label_input_ids[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0)
        attention_mask = torch.tensor(batch_attention_mask).to(inputs_embeds).long()
        label_input_ids = None
        if batch_label_input_ids is not None:
            label_input_ids = torch.tensor(batch_label_input_ids).to(inputs_embeds).long()
        return inputs_embeds, attention_mask, label_input_ids

    def _get_embeds(
        self,
        question: List[str],
        context: Optional[List[str]] = None,
        embedding: Optional[List[Tensor]] = None,
        answer: Optional[List[str]] = None,
        modifier: Optional[Modifier] = None,
    ) -> tuple:
        (batch_size, question, context, prefix_embeds, suffix_embeds, suffix_ids,
         pad_embeds) = self._encode_inputs(question, context)
        
        # Apply the modifier
        if modifier is not None:
            question, context, embedding = modifier(question, context, embedding, self.tokenizer)
        
        batch_label_input_ids = None
        if answer is not None:
            label = self.tokenizer(answer, add_special_tokens=False)
            batch_label_input_ids = []

        batch_inputs_embeds = []
        batch_attention_mask = []
        for i in range(batch_size):
            input_ids = self._input_ids(i, context, question)
            if answer is not None:
                label_input_ids = self._label_input_ids(i, label, suffix_ids)
                input_ids += label_input_ids
            else:
                label_input_ids = None

            inputs_embeds = self._inputs_embeds(i, input_ids, prefix_embeds, 
                                              suffix_embeds, embedding)

            (
                batch_inputs_embeds,
                batch_attention_mask,
                batch_label_input_ids,
            ) = self._append_embeds(
                inputs_embeds,
                batch_inputs_embeds,
                batch_attention_mask,
                label_input_ids,
                batch_label_input_ids,
            )

        inputs_embeds, attention_mask, label_input_ids = self._pad_embeds(
            pad_embeds, batch_inputs_embeds, batch_attention_mask,
            batch_label_input_ids)

        return inputs_embeds, attention_mask, label_input_ids

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}({self.model_name})'