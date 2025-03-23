from sklearn.metrics import accuracy_score
from src.data.evaluators.evaluator import DatasetEvaluator
from transformers import AutoTokenizer

class PubMedEvaluator(DatasetEvaluator):
    def __init__(self):
        super().__init__()
        self.class_names = [
            "Diabetes Mellitus, Experimental",
            "Diabetes Mellitus Type 1",
            "Diabetes Mellitus Type 2"
        ]
        # Map each class name to its label index (0, 1, 2)
        self.class_to_label = {class_name: idx for idx, class_name in enumerate(self.class_names)}
        # add "None" for handling no prediction
        self.class_to_label["None"] = len(self.class_names)
        
        self._max_class_toklen = None
        self.preds = []
        self.gts = []
        self.metric = accuracy_score

    def max_class_toklen(self, llm_tokenizer: AutoTokenizer) -> int:
        # Tokenize each class name separately
        tokenized_class_names = [
            llm_tokenizer(name, add_special_tokens=False).input_ids for name in self.class_names
        ]
        if self._max_class_toklen is None:
            self._max_class_toklen = max(len(toks) for toks in tokenized_class_names)
            # Print each class name with its token length
            for class_name, toks in zip(self.class_names, tokenized_class_names):
                print(f"{class_name}: {len(toks)}")
        return self._max_class_toklen

    def __call__(self, preds, gts) -> float:
        # Convert predictions using match_prediction (inherited from DatasetEvaluator)
        self.preds.extend([self.match_prediction(pred, self.class_names) for pred in preds])
        self.gts.extend(gts)
        
        # Convert to label indices
        preds_labels = [self.class_to_label[pred] for pred in self.preds]
        gt_labels = [self.class_to_label[gt] for gt in self.gts]
        
        return self.metric(preds_labels, gt_labels)
