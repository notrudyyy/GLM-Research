import torch

from .gnn import GNN
from transformers import PreTrainedModel

class GLM(torch.nn.Module):
    def __init__(
        self,
        gnn: GNN,
        gnn_hdim: int,
        llm: PreTrainedModel,
        llm_hdim: int,
        gnn_token_id: int,
        disable_attn: bool = False,
    ) -> None:
        super(GLM, self).__init__()

        self.gnn = gnn
        self.llm = llm
        self.embedding = llm.get_input_embeddings()
        self.projector = torch.nn.Linear(gnn_hdim * 4, llm_hdim)
        self.gnn_token_id = gnn_token_id
        self.disable_attn = disable_attn
    
    def forward(self, gnn_data, llm_data, output_attentions=False):
        self.gnn.requires_grad_(False)
        self.llm.requires_grad_(False)
        self.embedding.requires_grad_(False)

        gnn_lhs = self.gnn.hidden_state(gnn_data)
        gnn_tokens = self.projector(gnn_lhs)

        inputs_embeds = self.embedding(llm_data["input_ids"])
        try:
            inputs_embeds[llm_data["input_ids"] == self.gnn_token_id] = gnn_tokens
        except:
            pass

        attention_mask = llm_data["attention_mask"]
        last_tok_pos = attention_mask.sum(dim=1) - 1

        batch_size, seq_len = attention_mask.shape
        pos_indices = torch.arange(seq_len, device=attention_mask.device).expand(
            batch_size, -1
        )

        mask = pos_indices < last_tok_pos.unsqueeze(1)

        llm_data["labels"] = llm_data["input_ids"].clone()
        del llm_data["input_ids"]
        llm_data["labels"][mask] = -100
        llm_data["inputs_embeds"] = inputs_embeds

        if self.disable_attn:
            llm_data["attention_mask"][:] = 0

        return self.llm(**llm_data, output_attentions=output_attentions)