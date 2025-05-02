from transformers import AutoTokenizer
from src.data.evaluators.evaluator import DatasetEvaluator

class ArxivEvaluator(DatasetEvaluator):
    def __init__(self):
        super().__init__()
        self.class_to_label = {0: 'Arxiv CS.NA', 1: 'Arxiv CS.MM', 2: 'Arxiv CS.LO', 3: 'Arxiv CS.CY', 4: 'Arxiv CS.CR', 5: 'Arxiv CS.DC', 6: 'Arxiv CS.HC', 7: 'Arxiv CS.CE', 8: 'Arxiv CS.NI', 9: 'Arxiv CS.CC', 10: 'Arxiv CS.AI', 11: 'Arxiv CS.MA', 12: 'Arxiv CS.GL', 13: 'Arxiv CS.NE', 14: 'Arxiv CS.SC', 15: 'Arxiv CS.AR', 16: 'Arxiv CS.CV', 17: 'Arxiv CS.GR', 18: 'Arxiv CS.ET', 19: 'Arxiv CS.SY', 20: 'Arxiv CS.CG', 21: 'Arxiv CS.OH', 22: 'Arxiv CS.PL', 23: 'Arxiv CS.SE', 24: 'Arxiv CS.LG', 25: 'Arxiv CS.SD', 26: 'Arxiv CS.SI', 27: 'Arxiv CS.RO', 28: 'Arxiv CS.IT', 29: 'Arxiv CS.PF', 30: 'Arxiv CS.CL', 31: 'Arxiv CS.IR', 32: 'Arxiv CS.MS', 33: 'Arxiv CS.FL', 34: 'Arxiv CS.DS', 35: 'Arxiv CS.OS', 36: 'Arxiv CS.GT', 37: 'Arxiv CS.DB', 38: 'Arxiv CS.DL', 39: 'Arxiv CS.DM'}
        self.class_names = list(self.class_to_label.values())
        self.class_to_label["None"] = len(self.class_names)

    def match_prediction(self, prediction: str, ground_truths: list[str]) -> str:
        p = prediction.strip()
        for truth in ground_truths:
            if p.startswith(truth):
                return truth
        return "None"
    
    def max_class_toklen(self, llm_tokenizer: AutoTokenizer) -> int:
        # Tokenize each class name separately
        tokenized_class_names = [llm_tokenizer(name, add_special_tokens=False).input_ids for name in self.class_names]

        if self._max_class_toklen is None:
            self._max_class_toklen = max(len(class_name_toks) for class_name_toks in tokenized_class_names)

            # Print all class names with their token length
            for class_name, class_name_toks in zip(self.class_names, tokenized_class_names):
                print(f"{class_name}: {len(class_name_toks)}")
                

        return self._max_class_toklen
    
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
