import torch

from typing import Callable
from transformers import AutoModelForCausalLM, AutoTokenizer
from .modality_encoder import ModalityEncoder
from torch_geometric.data import Data

class GraphLinearEncoder(ModalityEncoder):
    def __init__(
        self,
        llm_model: AutoModelForCausalLM,
        llm_tokenizer: AutoTokenizer,
        gnn_model: Callable[[Data, int], torch.Tensor],
        llm_hdim: int,
        n_gnn_toks: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.gnn_model = gnn_model
        self.llm_embedder = llm_model.get_input_embeddings()
        self.llm_tokenizer = llm_tokenizer
        self.projector = torch.nn.LazyLinear(llm_hdim*n_gnn_toks)
        self.llm_hdim = llm_hdim
        self.n_gnn_toks = n_gnn_toks
        self.device = device
        self.space_tokid = self.llm_tokenizer.encode(" ", add_special_tokens=False)[0]
        self.space_embedding = self.llm_embedder(torch.tensor(self.space_tokid, device=self.device)).detach()
        
    def load_projector(self, path: str) -> None:
        self.projector.load_state_dict(torch.load(path))
    
    def forward(self, modality_dict, **kwargs) -> None:
        graph_data = kwargs["graph_data"].to(self.device)
        instance_id = kwargs["instance_id"]
        graph_embedding = self.gnn_model(graph_data, instance_id)
        projected_embedding: torch.Tensor = self.projector(graph_embedding)
        projected_embedding = projected_embedding.view(-1, self.llm_hdim)
    
        modality_dict["GNN"] = {}
        total_num_gnn_toks = projected_embedding.size(0)
        if total_num_gnn_toks > 1:
            modality_dict["GNN"]["tokens"] = torch.tensor(([-1, self.space_tokid]*total_num_gnn_toks)[:-1]).to(self.device)
            interleaved_embeddings = []

            for i in range(total_num_gnn_toks):
                interleaved_embeddings.append(projected_embedding[i])
                if i < total_num_gnn_toks - 1:
                    interleaved_embeddings.append(self.space_embedding)

            modality_dict["GNN"]["embeddings"] = torch.stack(interleaved_embeddings)
        else:
            modality_dict["GNN"]["tokens"] = torch.tensor([-1]).to(self.device)
            modality_dict["GNN"]["embeddings"] = projected_embedding