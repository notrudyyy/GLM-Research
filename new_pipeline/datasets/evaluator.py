from ..dataloader import LLMData
from transformers import AutoTokenizer

class DatasetEvaluator:
    def __init__(self):
        pass

    def __call__(self, llm_data: LLMData, llm_output, llm_tokenizer: AutoTokenizer):
        pass