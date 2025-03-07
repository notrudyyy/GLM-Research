from transformers import AutoModelForCausalLM, AutoTokenizer
from modality_encoder import ModalityEncoder

class TextEncoder(ModalityEncoder):
    def __init__(
        self,
        llm_model: AutoModelForCausalLM,
        llm_tokenizer: AutoTokenizer,
        add_special_tokens: bool = False,
    ) -> None:
        super(TextEncoder, ModalityEncoder).__init__()
        self.llm_embedder = llm_model.get_input_embeddings()
        self.llm_tokenizer = llm_tokenizer
        self.add_special_tokens = add_special_tokens
    
    def forward(self, modality_dict, **kwargs) -> None:    
        for key in modality_dict:
            text = modality_dict[key]
            modality_dict[key] = {}
            
            modality_dict[key]["tokens"] = self.llm_tokenizer.encode(
                text,
                add_special_tokens=self.add_special_tokens,
                return_tensors="pt"
            )

            modality_dict[key]["embeddings"] = self.llm_embedder(modality_dict[key]["tokens"])