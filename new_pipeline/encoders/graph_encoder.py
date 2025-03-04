import torch

from typing import Callable
from transformers import AutoModelForCausalLM
from modality_encoder import ModalityEncoder
from torch_geometric.data import Data

class GraphLinearEncoder(ModalityEncoder):
    def __init__(
        self,
        llm_model: AutoModelForCausalLM,
        gnn_model: Callable[[Data, int], torch.Tensor],
        llm_hdim: int,
        n_gnn_toks: int,
    ) -> None:
        super(GraphLinearEncoder, ModalityEncoder).__init__()
        self.gnn_model = gnn_model
        self.llm_embedder = llm_model.get_input_embeddings()
        self.projector = torch.nn.LazyLinear(llm_hdim*n_gnn_toks)
        self.llm_hdim = llm_hdim
        self.n_gnn_toks = n_gnn_toks
    
    def forward(self, modality_dict, **kwargs) -> None:
        graph_data = kwargs["graph_data"]
        llm_tokenizer = kwargs["llm_tokenizer"]
        instance_id = kwargs["instance_id"]
        with torch.no_grad():
            graph_embedding = self.gnn_model(graph_data, instance_id)
        projected_embedding: torch.Tensor = self.projector(graph_embedding)
        projected_embedding = projected_embedding.view(-1, self.llm_hdim)
    
        modality_dict["GNN"] = {}
        total_num_gnn_toks = projected_embedding.size(0)
        if total_num_gnn_toks > 1:
            space_tokid = llm_tokenizer.encode(" ", add_special_tokens=False)
            modality_dict["GNN"]["tokens"] = torch.tensor(([-1, space_tokid]*total_num_gnn_toks)[:-1])

            space_embedding = self.llm_embedder(torch.tensor(space_tokid, device=projected_embedding.device))

            interleaved_embeddings = []

            for i in range(total_num_gnn_toks):
                interleaved_embeddings.append(projected_embedding[i])
                if i < total_num_gnn_toks - 1:
                    interleaved_embeddings.append(space_embedding)

            modality_dict["GNN"]["embeddings"] = torch.stack(interleaved_embeddings)
        else:
            modality_dict["GNN"]["tokens"] = torch.tensor([-1])
            modality_dict["GNN"]["embeddings"] = projected_embedding