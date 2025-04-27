from .evaluator import DatasetEvaluator
import re

def normalize_answer(s: str) -> str:
    """
    Lower text and remove punctuation, articles and extra whitespace.
    """
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def remove_punc(text):
        return re.sub(r"[^0-9a-zA-Z ]+", "", text)
    def white_space_fix(text):
        return " ".join(text.split())

    s = s.lower().strip()
    s = remove_articles(s)
    s = remove_punc(s)
    s = white_space_fix(s)
    return s

class WebQSPEvaluator(DatasetEvaluator):
    """
    Evaluator for WebQSP question-answering. Expects samples with attributes:
      - data.label : the ground-truth answer string
      - raw_output  : LLM string output (may include 'Answer:' prefix)
    """
    def __call__(self, data, raw_output: str):
        # keep raw logs
        self.add_raw(raw_output, data.label)

        # extract prediction text after any 'Answer:' prefix
        pred = raw_output.strip()
        if pred.lower().startswith("answer:"):
            pred = pred[len("answer:"):].strip()

        gt_str = data.label
        if isinstance(gt_str, list):
            gt_str = gt_str[0]

        # normalize prediction and ground truth
        pred_norm = normalize_answer(pred)
        gt_norm = normalize_answer(gt_str)

        # record for metrics
        self.add(pred_norm, gt_norm)
        return pred_norm, gt_norm