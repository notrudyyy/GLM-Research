from collections import defaultdict
import re

# —— aggregate metrics ——
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    root_mean_squared_error,
    jaccard_score,
    f1_score,
)


from .evaluator import DatasetEvaluator


class CLEGREvaluator(DatasetEvaluator):
    def __init__(self):
        # store one record per example
        self.records = []
        # dispatch table: maps question_type (or subgroup) → evaluation fn
        self.scorers = {
            # fact‑based
            "StationPropertyCleanliness": self.exact_match,
            "StationPropertyCleanliness2": self.exact_match,
            "StationPropertySize": self.exact_match,
            "StationPropertySize2": self.exact_match,
            "StationPropertyMusic": self.exact_match,
            "StationPropertyMusic2": self.exact_match,
            "StationPropertyArchitecture": self.exact_match,
            "StationPropertyArchitecture2": self.exact_match,
            "StationPropertyDisabledAccess": self.boolean_match,
            "StationPropertyDisabledAccess2": self.boolean_match,
            "StationPropertyHasRail": self.boolean_match,
            "StationPropertyHasRail2": self.boolean_match,
            "StationExistence1": self.boolean_match,
            "StationExistence2": self.boolean_match,
            "StationLine": self.list_match,
            "StationLineCount": self.numeric_match,
            "StationAdjacent": self.boolean_match,
            "StationPairAdjacent": self.exact_match,
            "StationArchitectureAdjacent": self.exact_match,
            # reasoning‑based
            "LineTotalArchitectureCount": self.numeric_match,
            "LineTotalMusicCount": self.numeric_match,
            "LineTotalSizeCount": self.numeric_match,
            "LineFilterMusicCount": self.numeric_match,
            "LineFilterCleanlinessCount": self.numeric_match,
            "LineFilterSizeCount": self.numeric_match,
            "LineFilterDisabledAccessCount": self.numeric_match,
            "LineFilterHasRailCount": self.numeric_match,
            "LineStations": self.list_match,
            "StationShortestCount": self.numeric_match,
            "StationShortestAvoidingCount": self.numeric_match,
            "StationTwoHops": self.numeric_match,
            "DistinctRoutes": self.numeric_match,
            "HasCycle": self.boolean_match,
            "StationOneApart": self.boolean_match,
            "StationSameLine": self.boolean_match,
        }

    def __call__(self, data_obj, llm_output: str):
        """
        Collect one prediction + ground truth.
        data_obj must have:
          - .label (str)
          - .question_type (str)
          - .question_group (str)
          - .question_subgroup (str)
        llm_output is the raw string answer from the model.
        """
        pred = llm_output.strip()
        gt = data_obj.label[0].strip()
        qtype = data_obj.question_type[0]

        scorer = self.scorers.get(qtype, self.exact_match)
        correct = scorer(pred, gt)

        self.records.append(
            {
                "pred": pred,
                "gt": gt,
                "type": qtype,
                "group": data_obj.question_group[0],
                "subgroup": data_obj.question_subgroup[0],
                "correct": correct,
            }
        )
        return correct

    # —— normalization helpers ——
    def normalize(self, s: str) -> str:
        return re.sub(r"[^\w\s]", "", s).lower().strip()

    def parse_list(self, s: str):
        # split on commas or semicolons
        items = re.split(r"[;,]\s*", s.strip())
        return [self.normalize(x) for x in items if x]

    # —— scorer functions ——
    def exact_match(self, pred: str, gt: str) -> bool:
        return self.normalize(pred) == self.normalize(gt)

    def boolean_match(self, pred: str, gt: str) -> bool:
        p = self.normalize(pred)
        g = self.normalize(gt)
        # allow yes/no, true/false
        yes = {"yes", "true"}
        no = {"no", "false"}
        if g in yes:
            return p in yes
        if g in no:
            return p in no
        # fallback to exact
        return p == g

    def numeric_match(self, pred: str, gt: str) -> bool:
        try:
            return float(pred) == float(gt)
        except ValueError:
            # strip non‑digits and retry
            p = re.sub(r"[^\d\-\.]", "", pred)
            g = re.sub(r"[^\d\-\.]", "", gt)
            try:
                return float(p) == float(g)
            except ValueError:
                return False

    def list_match(self, pred: str, gt: str) -> bool:
        p_list = set(self.parse_list(pred))
        g_list = set(self.parse_list(gt))
        return p_list == g_list

    def compute_metrics(self):
        """
        Compute a suite of metrics for mixed question types:
        - overall accuracy
        - per-question-type metrics (accuracy, MAE/RMSE, set-F1)
        - per-group and per-subgroup accuracies
        - total number of examples
        """
        # Organize preds and gts by question type
        by_type = defaultdict(lambda: {"preds": [], "gts": []})
        for r in self.records:
            qt = r["type"]
            by_type[qt]["preds"].append(r["pred"])
            by_type[qt]["gts"].append(r["gt"])

        metrics = {
            "overall": {},
            "by_type": {},
            "by_group": {},
            "by_subgroup": {},
            "n_examples": len(self.records),
        }

        # 1) Overall accuracy
        total = len(self.records)
        correct = sum(int(r["correct"]) for r in self.records)
        metrics["overall"]["accuracy"] = correct / total if total else 0.0

        # 2) Per-question-type metrics
        for qtype, data in by_type.items():
            preds, gts = data["preds"], data["gts"]
            scorer = self.scorers.get(qtype, self.exact_match)

            # Exact / Boolean → simple accuracy
            if scorer in (self.exact_match, self.boolean_match):
                acc = accuracy_score(gts, preds)
                metrics["by_type"][qtype] = {"accuracy": acc}

            # Numeric → exact accuracy + MAE + RMSE
            elif scorer == self.numeric_match:
                def to_float(s):
                    try:
                        return float(s)
                    except ValueError:
                        s_clean = re.sub(r"[^\d\.\-]", "", s)
                        try:
                            return float(s_clean)
                        except ValueError:
                            return float("nan")

                p_nums = [to_float(p) for p in preds]
                g_nums = [to_float(g) for g in gts]
                # exact match rate
                exact_acc = sum(p == g for p, g in zip(p_nums, g_nums)) / len(g_nums)
                mae = mean_absolute_error(g_nums, p_nums)
                rmse = root_mean_squared_error(g_nums, p_nums)
                metrics["by_type"][qtype] = {
                    "exact_accuracy": exact_acc,
                    "MAE": mae,
                    "RMSE": rmse,
                }

            # List/Set → set-based F1
            else:
                f1s = []
                jaccard = []
                for p, g in zip(preds, gts):
                    p_set = set(self.parse_list(p))
                    g_set = set(self.parse_list(g))
                    if not g_set:
                        f1s.append(1.0 if not p_set else 0.0)
                    else:
                        common = p_set & g_set
                        prec = len(common) / len(p_set) if p_set else 0.0
                        rec = len(common) / len(g_set)
                        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
                        f1s.append(f1)
                metrics["by_type"][qtype] = {
                    "mean_set_F1": sum(f1s) / len(f1s) if f1s else 0.0,
                }

        # 3) By-group and by-subgroup accuracy
        by_group = defaultdict(lambda: [0, 0])
        by_subgrp = defaultdict(lambda: [0, 0])
        for r in self.records:
            grp, sub = r["group"], r["subgroup"]
            by_group[grp][0] += int(r["correct"])
            by_group[grp][1] += 1
            by_subgrp[sub][0] += int(r["correct"])
            by_subgrp[sub][1] += 1

        metrics["by_group"] = {g: c / t for g, (c, t) in by_group.items()}
        metrics["by_subgroup"] = {s: c / t for s, (c, t) in by_subgrp.items()}

        return metrics
    
    def max_class_toklen(self, llm_tokenizer) -> int:
        return 32