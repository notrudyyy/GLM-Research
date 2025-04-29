import warnings
from contextlib import nullcontext
from typing import Any, Dict, List, Optional
from absl import logging
import torch
from torch import Tensor

from src.modifiers import Modifier

try:
    from transformers.tokenization_utils_base import BatchEncoding
except ImportError:
    BatchEncoding = Dict

# Special tokens and settings
BOS = '<s>[INST]'
EOS_USER = '[/INST]'
EOS = '[/s]'
IGNORE_INDEX = -100
MAX_TXT_LEN = 16384
MAX_NEW_TOKENS = 32
PAD_TOKEN_ID = 0
PADDING_SIDE = 'left'

# System prompt for chat template extraction
SYSTEM_PROMPT = "You are a helpful assistant."


EOS_TOKEN_MAPPING = {
    "microsoft/Phi-3.5-mini-instruct": "<|end|>"
}

class LLM(torch.nn.Module):
    r"""A wrapper around a Large Language Model (LLM) from HuggingFace.

    model_name (str): The HuggingFace model name, e.g., "llama2" or "gemma".
    num_params (int): Number of parameters of the model in billions. Used to
        allocate GPUs based on available memory.
    dtype (torch.dtype, optional): Data type for model weights. (default: bfloat16)
    """
    def __init__(
        self,
        model_name: str,
        num_params: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()

        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Configuration for loading the model
        kwargs = dict(revision='main', low_cpu_mem_usage=True)
        kwargs['device_map'] = f"cuda:{torch.cuda.current_device()}"
        kwargs['torch_dtype'] = dtype

        print(f"Setting up '{model_name}' with configuration: {kwargs}")

        self.model_name = model_name

        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=False,
        )
        self.tokenizer.pad_token_id = PAD_TOKEN_ID
        self.tokenizer.padding_side = PADDING_SIDE

        # Load model
        self.llm = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.word_embedding = self.llm.model.get_input_embeddings()

        # Initialize prefix/suffix template embeddings
        self._initialize_template_parts()

        # Create and register pad embeddings for left-padding
        pad_id = self.tokenizer.pad_token_id
        pad_embed = self.word_embedding.weight[pad_id].unsqueeze(0).detach() # [1, hidden_size]
        self.register_buffer('pad_embeds', pad_embed)
        
        # set the model eos token
        self.EOS_TOKEN_ID = self.tokenizer.eos_token_id
        if self.model_name in EOS_TOKEN_MAPPING:
            self.LLM_EOS_TOKEN_ID = self.tokenizer.encode(
                EOS_TOKEN_MAPPING[self.model_name], add_special_tokens=False
            )[0]

        # Device and mixed-precision context
        self.device = self.llm.device
        self.autocast_context = torch.amp.autocast(
            device_type="cuda", dtype=dtype
        )

    def _initialize_template_parts(self):
        prefix_embeds, suffix_embeds = self._extract_template_parts()
        # Register as buffers so they move with the model
        if hasattr(self, 'prefix_embeds'):
            self.prefix_embeds.copy_(prefix_embeds)
            if suffix_embeds is not None:
                self.suffix_embeds.copy_(suffix_embeds)
        else:
            self.register_buffer('prefix_embeds', prefix_embeds)
            if suffix_embeds is not None:
                self.register_buffer('suffix_embeds', suffix_embeds)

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

                # Tokenize and embed
                prefix_tokens = self.tokenizer(prefix, add_special_tokens=False)
                prefix_embeds = self.word_embedding(
                    torch.tensor(prefix_tokens.input_ids, dtype=torch.long)
                          .to(self.word_embedding.weight.device)
                )

                suffix_embeds = None
                if suffix:
                    suffix_tokens = self.tokenizer(suffix, add_special_tokens=False)
                    suffix_embeds = self.word_embedding(
                        torch.tensor(suffix_tokens.input_ids, dtype=torch.long)
                              .to(self.word_embedding.weight.device)
                    )
                return prefix_embeds.detach(), suffix_embeds.detach()
        except Exception:
            # Fallback to empty templates
            prefix_embeds = self.word_embedding(
                torch.tensor([], dtype=torch.long)
                      .to(self.word_embedding.weight.device)
            )
            return prefix_embeds.detach(), None

    def _encode_inputs(
        self,
        question: List[str],
        context: Optional[List[str]] = None,
    ) -> tuple:
        batch_size = len(question)
        questions = self.tokenizer(question, add_special_tokens=False)
        if context is not None:
            context = self.tokenizer(context, add_special_tokens=False)

        return batch_size, questions, context, self.prefix_embeds, self.suffix_embeds, self.pad_embeds

    def _label_input_ids(
        self,
        i: int,
        label: BatchEncoding,
    ) -> List[int]:
        label_input_ids = label.input_ids[i][:MAX_NEW_TOKENS]
        if self.model_name == "microsoft/Phi-3.5-mini-instruct":
            end_token = "<|end|>"
            end_token_id = self.tokenizer.encode(
                end_token, add_special_tokens=False
            )[0]
            label_input_ids += [end_token_id]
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
            torch.tensor(input_ids, dtype=torch.long).to(prefix_embeds.device)
        )

        parts = [prefix_embeds]
        if embedding is not None and embedding[i] is not None:
            parts.append(embedding[i])
        parts.append(inputs_embeds)
        if suffix_embeds is not None:
            parts.append(suffix_embeds)
        return torch.cat(parts, dim=0)

    def _append_embeds(
        self,
        inputs_embeds: Tensor,
        batch_inputs_embeds: List[Tensor],
        batch_attention_mask: List[List[int]],
        label_input_ids: Optional[List[int]] = None,
        batch_label_input_ids: Optional[List[List[int]]] = None,
    ) -> tuple:
        batch_inputs_embeds.append(inputs_embeds)
        batch_attention_mask.append([1] * inputs_embeds.size(0))
        if label_input_ids is not None and batch_label_input_ids is not None:
            pad = inputs_embeds.size(0) - len(label_input_ids)
            padded_labels = [IGNORE_INDEX] * pad + label_input_ids
            batch_label_input_ids.append(padded_labels)
        return batch_inputs_embeds, batch_attention_mask, batch_label_input_ids

    def _pad_embeds(
        self,
        pad_embeds: Tensor,
        batch_inputs_embeds: List[Tensor],
        batch_attention_mask: List[List[int]],
        batch_label_input_ids: Optional[List[List[int]]] = None,
    ) -> tuple:
        max_length = max(embed.size(0) for embed in batch_inputs_embeds)
        batch_size = len(batch_inputs_embeds)
        for idx in range(batch_size):
            pad_len = max_length - batch_inputs_embeds[idx].size(0)
            if pad_len > 0:
                # left-pad with pad_embeds
                batch_inputs_embeds[idx] = torch.cat([
                    pad_embeds.repeat(pad_len, 1),
                    batch_inputs_embeds[idx]
                ], dim=0)
                batch_attention_mask[idx] = [0] * pad_len + batch_attention_mask[idx]
                if batch_label_input_ids is not None:
                    batch_label_input_ids[idx] = [IGNORE_INDEX] * pad_len + batch_label_input_ids[idx]
        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0)
        attention_mask = torch.tensor(batch_attention_mask, dtype=torch.long).to(inputs_embeds.device)
        labels = None
        if batch_label_input_ids is not None:
            labels = torch.tensor(batch_label_input_ids, dtype=torch.long).to(inputs_embeds.device)
        return inputs_embeds, attention_mask, labels

    def _get_embeds(
        self,
        question: List[str],
        context: Optional[List[str]] = None,
        embedding: Optional[List[Tensor]] = None,
        answer: Optional[List[str]] = None,
        modifier: Optional[Modifier] = None,
    ) -> tuple:
        batch_size, question_tok, context_tok, prefix_embeds, suffix_embeds, pad_embeds = \
            self._encode_inputs(question, context)

        if modifier is not None:
            question_tok, context_tok, embedding = modifier(
                question_tok, context_tok, embedding, self.tokenizer
            )

        batch_label_input_ids = None
        if answer is not None:
            labels = self.tokenizer(answer, add_special_tokens=False)
            batch_label_input_ids = []

        batch_inputs_embeds, batch_attention_mask = [], []
        if answer is not None:
            batch_label_input_ids = []

        for i in range(batch_size):
            ids = self._input_ids(i, context_tok, question_tok)
            lbl_ids = None
            if answer is not None:
                lbl_ids = self._label_input_ids(i, labels)
                ids += lbl_ids
            embeds = self._inputs_embeds(i, ids, prefix_embeds, suffix_embeds, embedding)
            batch_inputs_embeds, batch_attention_mask, batch_label_input_ids = \
                self._append_embeds(embeds, batch_inputs_embeds, batch_attention_mask, lbl_ids, batch_label_input_ids)

        return self._pad_embeds(pad_embeds, batch_inputs_embeds, batch_attention_mask, batch_label_input_ids)
    
    def _in_house_generate(self, inputs_embeds, attention_mask, max_length):
        # Cache the embedding layer outside the loop.
        embedding_layer = self.llm.get_input_embeddings()

        # First forward pass with full input embeddings.
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=None,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        next_token_logits = outputs.logits[:, -1, :]
        next_token_id = next_token_logits.argmax(dim=-1, keepdim=True)

        generated_tokens = [next_token_id]

        # For subsequent iterations, only process the newly generated token.
        current_token_embedding = embedding_layer(next_token_id)

        # Loop from 1 to max tokens.
        for _ in range(1, max_length):
            outputs = self.llm(
                inputs_embeds=current_token_embedding,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]
            next_token_id = next_token_logits.argmax(dim=-1, keepdim=True)
            
            # check if the next token is the end of sequence token
            if next_token_id.item() == self.EOS_TOKEN_ID or next_token_id.item() == self.LLM_EOS_TOKEN_ID:
                break
            generated_tokens.append(next_token_id)

            # Get embedding for next token.
            current_token_embedding = embedding_layer(next_token_id)

        # Concatenate generated token ids.
        generated_sequence = torch.cat(generated_tokens, dim=1)
        
        logging.debug(f"Number of generated tokens: {len(generated_tokens)}")
        
        return generated_sequence

    def forward(
        self,
        question: List[str],
        answer: List[str],
        context: Optional[List[str]] = None,
        embedding: Optional[List[Tensor]] = None,
    ) -> Tensor:
        """Compute training loss for a batch of prompts and answers."""
        inputs_embeds, attention_mask, label_ids = self._get_embeds(
            question, context, embedding, answer
        )
        with self.autocast_context:
            outputs = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=label_ids,
            )
        return outputs.loss

    @torch.no_grad()
    def inference(
        self,
        question: List[str],
        context: Optional[List[str]] = None,
        embedding: Optional[List[Tensor]] = None,
        max_tokens: Optional[int] = MAX_NEW_TOKENS,
    ) -> List[str]:
        """Generate responses for a batch of prompts."""
        inputs_embeds, attention_mask, _ = self._get_embeds(
            question, context, embedding
        )

        bos_token_id = self.tokenizer(BOS, add_special_tokens=False).input_ids[0]
        with self.autocast_context:
            generated = self.llm.generate(
                inputs_embeds=inputs_embeds,
                bos_token_id=bos_token_id,
                max_new_tokens=max_tokens,
                attention_mask=attention_mask,
                use_cache=True,
            )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.model_name})"
