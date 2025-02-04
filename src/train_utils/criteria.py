from absl import flags, logging
from src.flags import data_flags
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

FLAGS = flags.FLAGS

def eval_criteria(y_true, y_pred):
    if FLAGS.task == "node":
        return {"metric": "accuracy", "score": accuracy_score(y_true, y_pred)}
    elif FLAGS.task == "graph":
        return {"metric": "roc_auc", "score": roc_auc_score(y_true, y_pred)}
    else:
        raise ValueError(f"Task {FLAGS.task} not recognized.")