from sklearn.metrics import accuracy_score
from src.data.evaluators.evaluator import DatasetEvaluator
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
        
        # add None for handling no prediction
        self.class_to_label["None"] = len(self.class_names)
        
        self._max_class_toklen = None
        self.preds = []
        self.gts = []
        self.metric = accuracy_score
    
    def max_class_toklen(self, llm_tokenizer: AutoTokenizer) -> int:
        # Tokenize each class name separately
        tokenized_class_names = [llm_tokenizer(name, add_special_tokens=False).input_ids for name in self.class_names]

        if self._max_class_toklen is None:
            self._max_class_toklen = max(len(class_name_toks) for class_name_toks in tokenized_class_names)

            # Print all class names with their token length
            for class_name, class_name_toks in zip(self.class_names, tokenized_class_names):
                print(f"{class_name}: {len(class_name_toks)}")
                

        return self._max_class_toklen
    
    def __call__(self, preds, gts) -> float:
        self.preds.extend([self.match_prediction(pred, self.class_names) for pred in preds])
        self.gts.extend(gts)
        
        # convert to labels
        preds = [self.class_to_label[pred] for pred in self.preds]
        gts = [self.class_to_label[gt] for gt in self.gts]
        
        return self.metric(preds, gts)