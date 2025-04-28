from .evaluator import DatasetEvaluator
import re
import string

def normalize(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    s = s.lower()
    exclude = set(string.punctuation)
    s = "".join(char for char in s if char not in exclude)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    # remove <pad> token:
    s = re.sub(r"\b(<pad>)\b", " ", s)
    s = " ".join(s.split())
    return s


def match(s1: str, s2: str) -> bool:
    s1 = normalize(s1)
    s2 = normalize(s2)
    return s2 in s1


def eval_f1(prediction, answer):
    if len(prediction) == 0:
        return 0, 0, 0
    matched = 0
    prediction_str = " ".join(prediction)
    for a in answer:
        if match(prediction_str, a):
            matched += 1
    precision = matched / len(prediction)
    recall = matched / len(answer)
    if precision + recall == 0:
        return 0, precision, recall
    else:
        return 2 * precision * recall / (precision + recall), precision, recall


def eval_acc(prediction, answer):
    matched = 0.0
    for a in answer:
        if match(prediction, a):
            matched += 1
    return matched / len(answer)


def eval_hit(prediction, answer):
    for a in answer:
        if match(prediction, a):
            return 1
    return 0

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

        # record for metrics
        self.add(pred, gt_str)
        return pred

    def compute_metrics(self):
        # accumulators
        f1_list, precision_list, recall_list = [], [], []
        acc_list, hit_list = [], []

        for pred_str, gt_str in zip(self.preds, self.gts):
            # turn “|” into newlines, then split to tokens
            tokens = pred_str.replace("|", "\n").split("\n")
            # multiple golds are pipe-delimited
            golds = gt_str.split("|")

            # F1, precision, recall on token sets
            f1, prec, rec = eval_f1(tokens, golds)
            f1_list.append(f1)
            precision_list.append(prec)
            recall_list.append(rec)

            # for acc/hit we compare the joined prediction
            joined = " ".join(tokens)
            acc_list.append(eval_acc(joined, golds))
            hit_list.append(eval_hit(joined, golds))

        n = len(f1_list)
        return {
            "accuracy": sum(acc_list)     / n,
            "hit"     : sum(hit_list)     / n,
            "precision": sum(precision_list) / n,
            "recall"   : sum(recall_list)    / n,
            "f1"       : sum(f1_list)        / n,
        }