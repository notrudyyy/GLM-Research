import torch

from .evaluator import DatasetEvaluator
from ..dataloader import LLMData
from transformers import AutoTokenizer

class CoraEvaluator(DatasetEvaluator):
    def __init__(self):
        super().__init__()
        self.class_names = [
            "theory", "reinforcement learning", "genetic algorithms",
            "neural networks", "probabilistic methods", "case based",
            "rule learning"
        ]
        self.class_to_label = {class_name:idx for idx, class_name in enumerate(self.class_names)}
        self._max_class_toklen = None
        self.preds = []
        self.gts = []
    
    def max_class_toklen(self, llm_tokenizer: AutoTokenizer) -> int:
        # Tokenize each class name separately
        tokenized_class_names = [llm_tokenizer(name, add_special_tokens=False).input_ids for name in self.class_names]

        if self._max_class_toklen is None:
            self._max_class_toklen = max(len(class_name_toks) for class_name_toks in tokenized_class_names)

            # Print all class names with their token length
            for class_name, class_name_toks in zip(self.class_names, tokenized_class_names):
                print(f"{class_name}: {len(class_name_toks)}")
                

        return self._max_class_toklen
    
    def __call__(self, llm_data: LLMData, llm_output: torch.Tensor, llm_tokenizer: AutoTokenizer) -> tuple[list[int], list[int]]:
        preds = llm_tokenizer.batch_decode(llm_output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        gts = llm_tokenizer.batch_decode(llm_data.labels_tensor, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        
        self.preds.extend(preds)
        self.gts.extend(gts)
        
        preds = [self.class_to_label[pred.strip('\n').strip().lower()] if pred.strip('\n').strip().lower() in self.class_to_label else -1 for pred in preds]
        gts = [self.class_to_label[gt] for gt in gts]
        
        return preds, gts