import re
from collections import defaultdict
import numpy as np  # Added for safe averaging

# Import necessary metrics from sklearn
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_score,  # Added for set-F1 calculation
    recall_score,  # Added for set-F1 calculation
)


# Assuming DatasetEvaluator is defined elsewhere
# from .evaluator import DatasetEvaluator
class DatasetEvaluator:  # Placeholder base class
    def __init__(self):
        self.total = 0
        self.correct = 0
        self.preds = []
        self.gts = []

    def add(self, correct, total):
        self.correct += correct
        self.total += total

    def add_raw(self, pred, gt):
        self.preds.append(pred)
        self.gts.append(gt)

    def accuracy(self):
        return self.correct / self.total if self.total else 0.0


class CLEGREvaluator(DatasetEvaluator):
    def __init__(self):
        super().__init__()
        self.records = []
        # Mapping question types to specific evaluation functions
        # Note: This mapping determines WHICH function calculates the score for an individual record,
        # but the compute_metrics function handles the AGGREGATE metrics based on the type.
        self.scorers = {
            # fact‑based (Removed as per user request to focus on reasoning)
            # "StationPropertyCleanliness": self.exact_match,
            # ... other fact-based removed ...
            # reasoning‑based - Assign types for metric calculation
            "LineTotalArchitectureCount": self._numeric_scorer,
            "LineTotalMusicCount": self._numeric_scorer,
            "LineTotalSizeCount": self._numeric_scorer,
            "LineFilterMusicCount": self._numeric_scorer,
            "LineFilterCleanlinessCount": self._numeric_scorer,
            "LineFilterSizeCount": self._numeric_scorer,
            "LineFilterDisabledAccessCount": self._numeric_scorer,
            "LineFilterHasRailCount": self._numeric_scorer,
            "LineStations": self._list_scorer,
            "StationShortestCount": self._numeric_scorer,
            "StationShortestAvoidingCount": self._numeric_scorer,
            "StationTwoHops": self._numeric_scorer,
            "DistinctRoutes": self._numeric_scorer,
            "HasCycle": self._boolean_scorer,
            "StationOneApart": self._boolean_scorer,
            "StationSameLine": self._boolean_scorer,
            # Add mappings for any new reasoning questions here
        }
        # Define sets for boolean normalization
        self._bool_true = {"yes", "true", "1"}
        self._bool_false = {"no", "false", "0"}

    def normalize(self, s: str) -> str:
        """Lowercase, remove punctuation, strip whitespace."""
        return re.sub(r"[^\w\s]", "", s).lower().strip()

    def parse_list(self, s: str):
        """Split string by common delimiters and normalize items."""
        # Handle potential None or empty strings
        if not s:
            return []
        # Split by comma or semicolon, allowing for optional space
        items = re.split(r"[;,]\s*", str(s).strip())
        # Normalize and filter out empty strings resulting from split
        return [self.normalize(x) for x in items if x and self.normalize(x)]

    def _get_scorer_type(self, qtype_str: str) -> str:
        """Determine if a question type is boolean, numeric, list, or exact."""
        scorer_func = self.scorers.get(qtype_str)
        if scorer_func == self._boolean_scorer:
            return "boolean"
        elif scorer_func == self._numeric_scorer:
            return "numeric"
        elif scorer_func == self._list_scorer:
            return "list"
        else:  # Default or unmapped
            return "exact"  # Fallback to exact match logic if needed

    # --- Individual Scorers (used by __call__) ---
    # These determine correctness for a SINGLE example

    def _exact_scorer(self, p, g):
        return self.normalize(p) == self.normalize(g)

    def _boolean_scorer(self, p, g):
        p_norm, g_norm = self.normalize(p), self.normalize(g)
        if g_norm in self._bool_true:
            return p_norm in self._bool_true
        if g_norm in self._bool_false:
            return p_norm in self._bool_false
        # Fallback for unexpected boolean formats? Or treat as mismatch?
        # Let's be strict: if ground truth isn't recognizable, prediction can't match.
        return False

    def _numeric_scorer(self, p, g):
        try:
            # Attempt direct float conversion
            # Use np.isclose for robust float comparison
            return np.isclose(float(p), float(g))
        except (ValueError, TypeError):
            # If direct fails, clean and try again
            p_clean = re.sub(r"[^\d\.\-eE]", "", str(p))  # Allow scientific notation
            g_clean = re.sub(r"[^\d\.\-eE]", "", str(g))
            try:
                # Handle empty strings after cleaning
                if not p_clean or not g_clean:
                    return False
                # Use np.isclose for robust float comparison
                return np.isclose(float(p_clean), float(g_clean))
            except (ValueError, TypeError):
                # If all fails, consider it a mismatch
                return False

    def _list_scorer(self, p, g):
        # Compares sets of normalized list items
        return set(self.parse_list(p)) == set(self.parse_list(g))

    # --- Helper to convert boolean strings to 0/1 for sklearn ---
    def _normalize_to_binary(self, val_str: str) -> int | None:
        """Convert normalized boolean string to 1 (True), 0 (False), or None."""
        norm = self.normalize(val_str)
        if norm in self._bool_true:
            return 1
        if norm in self._bool_false:
            return 0
        return None  # Indicate unparseable boolean

    # --- Helper to convert numeric strings to float for sklearn ---
    def _normalize_to_float(self, val_str: str) -> float | None:
        """Convert numeric string to float, cleaning first. Return None on failure."""
        try:
            return float(val_str)
        except (ValueError, TypeError):
            s_clean = re.sub(r"[^\d\.\-eE]", "", str(val_str))
            try:
                if not s_clean:
                    return None  # Handle empty string after cleaning
                return float(s_clean)
            except (ValueError, TypeError):
                return None  # Indicate unparseable numeric

    def __call__(self, data_obj, llm_output):
        """
        Process a single prediction.
        data_obj must have .label, .question_type, .question_group, .question_subgroup
        llm_output is the raw string prediction.
        Returns True/False indicating correctness for this example.
        """
        pred_raw = llm_output.strip() if llm_output else ""
        # Ensure label is treated as string, handle potential None
        gt_raw = (
            str(data_obj.label[0]).strip()
            if data_obj.label and data_obj.label[0]
            else ""
        )
        qtype = data_obj.question_type[0]

        # Get the appropriate scoring function for this question type
        scorer = self.scorers.get(qtype, self._exact_scorer)  # Default to exact match
        correct = scorer(pred_raw, gt_raw)

        # Store raw prediction and ground truth for later metric calculation
        self.add_raw(pred_raw, gt_raw)  # From base class (optional)

        # Store detailed record for metric computation
        self.records.append(
            {
                "pred_raw": pred_raw,
                "gt_raw": gt_raw,
                "type": qtype,
                "group": data_obj.question_group[0],
                "subgroup": data_obj.question_subgroup[0],
                "correct": correct,  # Store basic correctness
            }
        )
        return correct

    def _calculate_boolean_metrics(self, gts_binary, preds_binary):
        """Helper to calculate boolean metrics, handling edge cases."""
        metrics = {}
        # Filter out pairs where ground truth couldn't be parsed as boolean
        valid_indices = [i for i, g in enumerate(gts_binary) if g is not None]
        if not valid_indices:
            return {"error": "No valid boolean ground truths"}

        gts_filt = [gts_binary[i] for i in valid_indices]
        preds_filt = [preds_binary[i] for i in valid_indices]

        # Replace None predictions with the opposite of ground truth for a pessimistic score.
        preds_final = [
            preds_filt[i] if preds_filt[i] is not None else 1 - gts_filt[i]
            for i in range(len(gts_filt))
        ]

        if len(set(gts_filt)) <= 1:  # Handle cases with only one class present
            metrics["accuracy"] = accuracy_score(gts_filt, preds_final)
            metrics["balanced_accuracy"] = metrics["accuracy"]  # Degenerate case
            metrics["f1_score_macro"] = float("nan")
            metrics["mcc"] = float("nan")
            # Add individual class F1s as NaN too
            metrics["f1_score_true"] = float("nan")
            metrics["f1_score_false"] = float("nan")
        else:
            metrics["accuracy"] = accuracy_score(gts_filt, preds_final)
            metrics["balanced_accuracy"] = balanced_accuracy_score(
                gts_filt, preds_final
            )
            metrics["f1_score_true"] = f1_score(
                gts_filt, preds_final, pos_label=1, zero_division=0
            )
            metrics["f1_score_false"] = f1_score(
                gts_filt, preds_final, pos_label=0, zero_division=0
            )
            metrics["f1_score_macro"] = f1_score(
                gts_filt, preds_final, average="macro", zero_division=0
            )
            metrics["mcc"] = matthews_corrcoef(gts_filt, preds_final)
        return metrics

    def _calculate_numeric_metrics(self, gts_numeric, preds_numeric):
        """Helper to calculate numeric metrics, handling edge cases."""
        metrics = {}
        # Filter out pairs where ground truth or prediction couldn't be parsed
        valid_pairs = [
            (g, p)
            for g, p in zip(gts_numeric, preds_numeric)
            if g is not None and p is not None
        ]

        if not valid_pairs:
            return {"error": "No valid numeric pairs"}

        gts_filt = [g for g, p in valid_pairs]
        preds_filt = [p for g, p in valid_pairs]

        # Exact match based on the filtered float values using np.isclose
        exact_correct = sum(np.isclose(g, p) for g, p in valid_pairs)
        metrics["exact_accuracy"] = (
            exact_correct / len(valid_pairs) if valid_pairs else 0.0
        )
        metrics["mae"] = mean_absolute_error(gts_filt, preds_filt)
        metrics["rmse"] = root_mean_squared_error(gts_filt, preds_filt)
        metrics["n_valid_numeric_pairs"] = len(valid_pairs)
        return metrics

    def _calculate_list_metrics(self, preds_raw, gts_raw):
        """Helper to calculate list metrics."""
        metrics = {}
        f1s, precisions, recalls = [], [], []
        for p_raw, g_raw in zip(preds_raw, gts_raw):
            p_set = set(self.parse_list(p_raw))
            g_set = set(self.parse_list(g_raw))

            if not g_set:  # Handle empty ground truth set
                prec = 1.0 if not p_set else 0.0
                rec = 1.0
                f1 = 1.0 if not p_set else 0.0
            elif not p_set:  # Handle empty prediction set
                prec = 0.0  # Precision is 0 if prediction is empty but GT is not
                rec = 0.0
                f1 = 0.0
            else:  # Normal case
                common = len(p_set.intersection(g_set))
                prec = common / len(p_set)
                rec = common / len(g_set)
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

        metrics["mean_set_precision"] = np.mean(precisions) if precisions else 0.0
        metrics["mean_set_recall"] = np.mean(recalls) if recalls else 0.0
        metrics["mean_set_f1"] = np.mean(f1s) if f1s else 0.0
        return metrics

    def compute_metrics(self):
        """
        Compute a suite of metrics for mixed question types, addressing imbalance
        and using appropriate metrics per type. Aggregates by type, group, and subgroup.
        """
        # Organize records by type, group, and subgroup for easier processing
        by_type = defaultdict(list)
        by_group = defaultdict(list)
        by_subgroup = defaultdict(list)

        for r in self.records:
            by_type[r["type"]].append(r)
            by_group[r["group"]].append(r)
            by_subgroup[r["subgroup"]].append(r)

        metrics = {
            "overall": {},
            "by_type": {},
            "by_group": {},
            "by_subgroup": {},
            "n_examples": len(self.records),
        }

        # 1) Overall Accuracy (Simple)
        total = len(self.records)
        overall_correct_count = sum(int(r["correct"]) for r in self.records)
        metrics["overall"]["accuracy"] = overall_correct_count / total if total else 0.0

        # 2) Per-Question-Type Metrics (Detailed)
        for qtype, records_for_type in by_type.items():
            n_type = len(records_for_type)
            if n_type == 0:
                continue

            preds_raw = [r["pred_raw"] for r in records_for_type]
            gts_raw = [r["gt_raw"] for r in records_for_type]
            scorer_type = self._get_scorer_type(qtype)

            qtype_metrics = {"n_examples": n_type}

            if scorer_type == "boolean":
                gts_binary = [self._normalize_to_binary(g) for g in gts_raw]
                preds_binary = [self._normalize_to_binary(p) for p in preds_raw]
                qtype_metrics.update(
                    self._calculate_boolean_metrics(gts_binary, preds_binary)
                )

            elif scorer_type == "numeric":
                gts_numeric = [self._normalize_to_float(g) for g in gts_raw]
                preds_numeric = [self._normalize_to_float(p) for p in preds_raw]
                qtype_metrics.update(
                    self._calculate_numeric_metrics(gts_numeric, preds_numeric)
                )

            elif scorer_type == "list":
                qtype_metrics.update(self._calculate_list_metrics(preds_raw, gts_raw))

            else:  # Default/Exact Match Scorer
                type_correct_count = sum(int(r["correct"]) for r in records_for_type)
                qtype_metrics["accuracy"] = (
                    type_correct_count / n_type if n_type else 0.0
                )

            metrics["by_type"][qtype] = qtype_metrics

        # 3) By-Group and By-Subgroup Metrics (Advanced Aggregation)
        for group, records_for_group in by_group.items():
            n_group = len(records_for_group)
            if n_group == 0:
                continue

            # Accumulate predictions and ground truths by type within the group
            group_preds_by_type = defaultdict(list)
            group_gts_by_type = defaultdict(list)
            group_correct_count = 0

            for r in records_for_group:
                scorer_type = self._get_scorer_type(r["type"])
                group_preds_by_type[scorer_type].append(r["pred_raw"])
                group_gts_by_type[scorer_type].append(r["gt_raw"])
                group_correct_count += int(r["correct"])

            group_metrics = {
                "overall_accuracy": group_correct_count / n_group,
                "n_examples": n_group,
                "type_metrics": {},
            }

            # Calculate metrics for each type present in the group
            if "boolean" in group_preds_by_type:
                gts_binary = [
                    self._normalize_to_binary(g) for g in group_gts_by_type["boolean"]
                ]
                preds_binary = [
                    self._normalize_to_binary(p) for p in group_preds_by_type["boolean"]
                ]
                group_metrics["type_metrics"]["boolean"] = (
                    self._calculate_boolean_metrics(gts_binary, preds_binary)
                )
                group_metrics["type_metrics"]["boolean"]["n_examples"] = len(gts_binary)

            if "numeric" in group_preds_by_type:
                gts_numeric = [
                    self._normalize_to_float(g) for g in group_gts_by_type["numeric"]
                ]
                preds_numeric = [
                    self._normalize_to_float(p) for p in group_preds_by_type["numeric"]
                ]
                group_metrics["type_metrics"]["numeric"] = (
                    self._calculate_numeric_metrics(gts_numeric, preds_numeric)
                )
                group_metrics["type_metrics"]["numeric"]["n_examples"] = len(
                    gts_numeric
                )

            if "list" in group_preds_by_type:
                group_metrics["type_metrics"]["list"] = self._calculate_list_metrics(
                    group_preds_by_type["list"], group_gts_by_type["list"]
                )
                group_metrics["type_metrics"]["list"]["n_examples"] = len(
                    group_gts_by_type["list"]
                )

            if "exact" in group_preds_by_type:
                # Calculate simple accuracy for exact match types within the group
                exact_correct = sum(
                    self._exact_scorer(p, g)
                    for p, g in zip(
                        group_preds_by_type["exact"], group_gts_by_type["exact"]
                    )
                )
                n_exact = len(group_gts_by_type["exact"])
                group_metrics["type_metrics"]["exact"] = {
                    "accuracy": exact_correct / n_exact if n_exact else 0.0,
                    "n_examples": n_exact,
                }

            metrics["by_group"][group] = group_metrics

        # Repeat the advanced aggregation logic for subgroups
        for subgroup, records_for_subgroup in by_subgroup.items():
            n_subgroup = len(records_for_subgroup)
            if n_subgroup == 0:
                continue

            subgroup_preds_by_type = defaultdict(list)
            subgroup_gts_by_type = defaultdict(list)
            subgroup_correct_count = 0

            for r in records_for_subgroup:
                scorer_type = self._get_scorer_type(r["type"])
                subgroup_preds_by_type[scorer_type].append(r["pred_raw"])
                subgroup_gts_by_type[scorer_type].append(r["gt_raw"])
                subgroup_correct_count += int(r["correct"])

            subgroup_metrics = {
                "overall_accuracy": subgroup_correct_count / n_subgroup,
                "n_examples": n_subgroup,
                "type_metrics": {},
            }

            if "boolean" in subgroup_preds_by_type:
                gts_binary = [
                    self._normalize_to_binary(g)
                    for g in subgroup_gts_by_type["boolean"]
                ]
                preds_binary = [
                    self._normalize_to_binary(p)
                    for p in subgroup_preds_by_type["boolean"]
                ]
                subgroup_metrics["type_metrics"]["boolean"] = (
                    self._calculate_boolean_metrics(gts_binary, preds_binary)
                )
                subgroup_metrics["type_metrics"]["boolean"]["n_examples"] = len(
                    gts_binary
                )

            if "numeric" in subgroup_preds_by_type:
                gts_numeric = [
                    self._normalize_to_float(g) for g in subgroup_gts_by_type["numeric"]
                ]
                preds_numeric = [
                    self._normalize_to_float(p)
                    for p in subgroup_preds_by_type["numeric"]
                ]
                subgroup_metrics["type_metrics"]["numeric"] = (
                    self._calculate_numeric_metrics(gts_numeric, preds_numeric)
                )
                subgroup_metrics["type_metrics"]["numeric"]["n_examples"] = len(
                    gts_numeric
                )

            if "list" in subgroup_preds_by_type:
                subgroup_metrics["type_metrics"]["list"] = self._calculate_list_metrics(
                    subgroup_preds_by_type["list"], subgroup_gts_by_type["list"]
                )
                subgroup_metrics["type_metrics"]["list"]["n_examples"] = len(
                    subgroup_gts_by_type["list"]
                )

            if "exact" in subgroup_preds_by_type:
                exact_correct = sum(
                    self._exact_scorer(p, g)
                    for p, g in zip(
                        subgroup_preds_by_type["exact"], subgroup_gts_by_type["exact"]
                    )
                )
                n_exact = len(subgroup_gts_by_type["exact"])
                subgroup_metrics["type_metrics"]["exact"] = {
                    "accuracy": exact_correct / n_exact if n_exact else 0.0,
                    "n_examples": n_exact,
                }

            metrics["by_subgroup"][subgroup] = subgroup_metrics

        # Optional: Calculate Macro-Averages across groups/types for overall summary
        # Example: Macro-average Balanced Accuracy for boolean questions across all groups
        # Example: Macro-average MAE for numeric questions across all groups
        # Example: Macro-average Set-F1 for list questions across all groups
        # This would involve iterating through metrics['by_group'] and averaging the relevant type_metrics
        # metrics["overall"]["macro_avg_balanced_accuracy"] = ...
        # metrics["overall"]["macro_avg_mae"] = ...
        # metrics["overall"]["macro_avg_set_f1"] = ...

        return metrics


# Example Usage (assuming data_obj has the required attributes)
# evaluator = CLEGREvaluator()
# data_obj = ... # Your data object instance
# llm_output = "..." # The prediction string
# is_correct = evaluator(data_obj, llm_output)
# ... repeat for all examples ...
# final_metrics = evaluator.compute_metrics()
# print(final_metrics)
