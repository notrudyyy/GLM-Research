
from transformers import AutoTokenizer

class DatasetEvaluator:
    def __init__(self):
        self.preds = []
        self.gts = []

    def __call__(self, llm_output, llm_tokenizer: AutoTokenizer):
        pass
    
    def match_prediction(self, prediction, ground_truths):
        # Remove any extra whitespace from the prediction
        prediction = prediction.strip()
        for truth in ground_truths:
            # If the prediction starts with the ground truth, consider it a match
            if prediction.startswith(truth):
                return truth
        return "None"