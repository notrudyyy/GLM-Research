
class Modifier:
    def __call__(self, question_inputs, context_inputs, graph_embs, tokenizer):
        raise NotImplementedError("Modifier must implement __call__ method")