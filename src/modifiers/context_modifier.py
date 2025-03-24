from transformers import AutoTokenizer
from .base_modifier import Modifier

class ContextModifier(Modifier):
    def __init__(self, replacement: str):
        self.replacement = replacement

    def __call__(self, question_inputs, context_inputs, graph_embs, tokenizer: AutoTokenizer):
        # we only use the context ids
        replacement_id = tokenizer(self.replacement, add_special_tokens=False)["input_ids"][0]
        
        # replace each id in context input ids with the replacement ids
        # Replace each id in context input ids with the replacement id using list comprehension
        new_context_input_ids = [[replacement_id] * len(context_input) for context_input in context_inputs["input_ids"]]
            
        context_inputs["input_ids"] = new_context_input_ids
        
        return question_inputs, context_inputs, graph_embs