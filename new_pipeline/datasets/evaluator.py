from dataloader import LLMData
from transformers import CausalLMOutput, AutoTokenizer

class DatasetEvaluator:
    def __init__(self):
        pass

    def __call__(self, llm_data: LLMData, llm_output: CausalLMOutput, llm_tokenizer: AutoTokenizer):
        pass