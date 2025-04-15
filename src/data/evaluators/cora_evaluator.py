from src.data.evaluators.evaluator import DatasetEvaluator

class CoraEvaluator(DatasetEvaluator):
    def __init__(self):
        super().__init__()
        self.class_names = [
            "theory", "reinforcement learning", "genetic algorithms",
            "neural networks", "probabilistic methods", "case based",
            "rule learning"
        ]
        self.class_to_label = {c: i for i, c in enumerate(self.class_names)}
        self.class_to_label["None"] = len(self.class_names)

    def match_prediction(self, prediction: str, ground_truths: list[str]) -> str:
        p = prediction.strip()
        for truth in ground_truths:
            if p.startswith(truth):
                return truth
        return "None"

    def __call__(self, data_obj: str, llm_output: str) -> int:
        """
        Process one example:
          pred_str: raw LLM output (string)
          data_obj:   the pyg data object
        Returns the predicted label index.
        """
        gt_str = data_obj.label
        if isinstance(gt_str, list):
            gt_str = gt_str[0]
            
        self.add_raw(llm_output, gt_str)
        
        matched = self.match_prediction(llm_output, self.class_names)
        p_lbl = self.class_to_label[matched]
        g_lbl = self.class_to_label[gt_str]

        # register for later metric computation
        self.add(p_lbl, g_lbl)
        return p_lbl
