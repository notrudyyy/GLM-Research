from transformers import AutoTokenizer

from .base_modifier import Modifier
import torch

class GraphEmbModifier(Modifier):
    def __init__(self, llm, filler=None, emb_idx: int = -1):
        self.llm_emb = llm.word_embedding
        self.emb_idx = emb_idx
        self.filler = filler
    
    def __call__(self, question_inputs, context_inputs, graph_embs_list, tokenizer: AutoTokenizer):
        new_graph_embs = []
        device = graph_embs_list[0].device
        # if self.filler is not None:
        #     # Convert the filler word to an embedding
        filler_inputs = tokenizer(self.filler, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
        with torch.no_grad():
            filler_emb = self.llm_emb(filler_inputs)

        if filler_emb.dim() == 2:
            # If the filler embedding is a sequence, take the mean
            filler_emb = torch.mean(filler_emb, dim=0)

        
        for graph_embs in graph_embs_list:
            device = graph_embs.device

            # replace the graph embedding with a random tensor
            if self.emb_idx >= 0 and self.emb_idx < len(graph_embs):
                graph_embs[self.emb_idx] = filler_emb
            else:
                # replace each graph embedding with a random tensor
                graph_embs = torch.stack([filler_emb for _ in range(len(graph_embs))])
            new_graph_embs.append(graph_embs)
            
        return question_inputs, context_inputs, new_graph_embs