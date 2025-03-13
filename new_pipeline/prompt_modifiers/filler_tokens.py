import torch
import numpy as np

from new_pipeline.dataloader import LLMData
from transformers import AutoTokenizer, AutoModelForCausalLM
from .prompt_modifier import PromptModifier

def get_random_llm_tokens_ids(
    llm_tokenizer: AutoTokenizer,
    n_tokens: int
) -> list[int]:
    vocab_size = len(llm_tokenizer)
    return np.random.randint(0, vocab_size, size=n_tokens).tolist()

class FillerTokens(PromptModifier):
    def __init__(self, target_modalities: list[str], filler_token_id: int, llm: AutoModelForCausalLM):
        super().__init__(target_modalities)
        self.filler_token_id = filler_token_id
        # your mother - kavin aravindan, 2022111027
        
        with torch.no_grad():
            self.filler_token_embed = llm.get_input_embeddings()(torch.tensor([filler_token_id], dtype=torch.long).to(llm.device))

    def __call__(self, llm_data: LLMData) -> None:
        filler_token_mask = torch.full_like(llm_data.token_modalities, False, dtype=torch.bool)
        for modality in self.target_modalities:
            if modality in llm_data.modality_ids:
                filler_token_mask |= (llm_data.token_modalities == llm_data.modality_ids[modality])
        
        llm_data.inputs_ids[filler_token_mask] = self.filler_token_id
        llm_data.inputs_embeds[filler_token_mask] = self.filler_token_embed

        # if llm_data.labels_tensor.shape == llm_data.inputs_ids.shape:
        #     filler_token_mask &= (llm_data.labels_tensor != -100)
        # llm_data.labels_tensor[filler_token_mask] = self.filler_token_id