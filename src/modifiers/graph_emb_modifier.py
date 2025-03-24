from transformers import AutoTokenizer
from .base_modifier import Modifier
import torch

class GraphEmbModifier(Modifier):
    def __init__(self, emb_idx: int = -1):
        self.emb_idx = emb_idx
    
    def __call__(self, question_inputs, context_inputs, graph_embs, tokenizer: AutoTokenizer):
        device = graph_embs[0].device
        random_emb = torch.randn(graph_embs[0].shape)
        
        if self.emb_idx == -1 or self.emb_idx >= len(graph_embs) or self.emb_idx < 0:
            graph_embs = [random_emb for _ in graph_embs]
        else:
            graph_embs[self.emb_idx] = random_emb
            
        # set device 
        graph_embs = [emb.to(device) for emb in graph_embs]
            
        return question_inputs, context_inputs, graph_embs