from transformers import AutoTokenizer
from .base_modifier import Modifier

class ContextModifier(Modifier):
    def __init__(self, replacement: str, to_modify="context"):
        self.replacement = replacement
        self.to_modify = to_modify

    def __call__(self, question_inputs, context_inputs, graph_embs, tokenizer: AutoTokenizer):
        # we only use the context ids
        replacement_id = tokenizer(self.replacement, add_special_tokens=False)["input_ids"][0]
        
        inputs = context_inputs if self.to_modify == "context" else question_inputs
        
        # Replace each id in context input ids with the replacement id using list comprehension
        new_input_ids = [[replacement_id] * len(input) for input in inputs["input_ids"]]
            
        inputs["input_ids"] = new_input_ids
        
        if self.to_modify == "context":
            context_inputs = inputs
        else:
            question_inputs = inputs
            
        return question_inputs, context_inputs, graph_embs