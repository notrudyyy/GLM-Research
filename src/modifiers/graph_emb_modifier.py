from transformers import AutoTokenizer
from .base_modifier import Modifier
import torch

class GraphEmbModifier(Modifier):
    def __init__(self, emb_idx: int = -1):
        self.emb_idx = emb_idx
    
    def __call__(self, question_inputs, context_inputs, graph_embs_list, tokenizer: AutoTokenizer):
        new_graph_embs = []
        for graph_embs in graph_embs_list:
            device = graph_embs.device
            random_emb = torch.randn(graph_embs[0].shape)
            # graph_embs is a tensor
            
            # replace the graph embedding with a random tensor
            if self.emb_idx >= 0 and self.emb_idx < len(graph_embs):
                graph_embs[self.emb_idx] = random_emb.to(device)
            else:
                # replace each graph embedding with a random tensor
                graph_embs = torch.stack([random_emb.to(device) for _ in range(len(graph_embs))])
            new_graph_embs.append(graph_embs)
            
        return question_inputs, context_inputs, new_graph_embs