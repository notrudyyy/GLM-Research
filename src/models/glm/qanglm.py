import json
import torch
import torch.nn.functional as F
import lightning as pl
from typing import Optional
from torch_geometric.data import Batch, Data

from src.models.glm.base import BaseGLM
from src.models.llm.llm_wrapper import LLM
from src.models import GraphSAGE

class QANGLM(BaseGLM):
    """Question-Aware Node-tokenized Graph-LM (QAN-GLM)"""
    def __init__(
        self,
        llm: LLM,
        projector_out_channels: int,
        use_lora: bool = False,
        n_gnn_toks: int = 5,
        pretrain_path: str = None,
        top_k: int = 5,
        embed_dim: int = 512,
        contra_dim: int = 128,
    ):
        # load GNN
        dataset_name = pretrain_path.split("pretrain_")[1].split("_seed_")[0]
        with open(f"src/g_ret_params.json", "r") as f:
            params = json.load(f)[dataset_name]
        gnn = GraphSAGE(**params).to(llm.device)
        super().__init__(llm, gnn, use_lora, projector_out_channels, n_gnn_toks)

    
        # dims and hyperparams
        self.top_k = n_gnn_toks
        self.d = params.get('hidden_channels', embed_dim)
        self.D_lm = projector_out_channels

    def prepare_projector(self):
        # question embedder
        self.mlp_q = torch.nn.Sequential(
            torch.nn.Linear(self.D_lm, self.d),
            torch.nn.ReLU(),
            torch.nn.Linear(self.d, self.d)
        ).to(self.llm.device)

        # scoring matrix
        self.W_p = torch.nn.Parameter(torch.randn(self.d, self.d, device=self.llm.device))

        # node-token projector (MLP_g)
        self.mlp_g = torch.nn.Sequential(
            torch.nn.Linear(self.d, self.D_lm),
            torch.nn.Unflatten(-1, (self.n_gnn_toks, self.D_lm))
        ).to(self.llm.device)

        # contrastive head
        # self.contra_head = torch.nn.Sequential(
        #     torch.nn.Linear(self.D_lm, self.contra_dim),
        #     torch.nn.ReLU(),
        #     torch.nn.Linear(self.contra_dim, self.contra_dim)
        # ).to(self.llm.device)

    def encode_graph(self, data: Data):
        return self.gnn(
            data.x, data.edge_index, batch=data.batch, edge_attr=data.edge_attr
        )  # [N_total, d]

    def forward(
        self,
        data: Batch,
        graph_data: Optional[Data] = None,
    ):
        # 1. encode nodes
        data = data.to(self.llm.device)
        if graph_data is not None:
            node_feats = self.encode_graph(graph_data)
        else:
            node_feats = self.encode_graph(data)

        # 2. question embedding
        # embed text tokens and mean-pool
        text_embs = self.llm.embed_tokens(data.question)  # [B, L, D_lm]
        u = text_embs.mean(dim=1)  # [B, D_lm]
        q = self.mlp_q(u)          # [B, d]

        # 3. compute scores per node and select top-k
        # assume node_feats batched: [B*N, d]
        B = data.batch.max().item() + 1
        d = q.size(-1)
        # reshape node_feats to [B, N_i, d]
        # here we gather via mask
        # ... simplified: use torch_geometric utilities
        node_feats_padded = node_feats.view(B, -1, d)
        scores = torch.einsum('bnd,df,bd->bn', node_feats_padded, self.W_p, q)
        topk = torch.topk(scores, k=self.top_k, dim=1).indices  # [B, K]

        # 4. gather and project selected nodes
        batch_idx = torch.arange(B, device=scores.device)[:, None]
        selected = node_feats_padded[batch_idx, topk]  # [B, K, d]
        g_tokens = self.mlp_g(selected)               # [B, K, D_lm]

        # 5. prepare LLM inputs and compute CE loss
        xs = [g_tokens[b] for b in range(B)]
        con = self._build_context(data)
        inputs_embeds, attention_mask, label_ids = \
            self.llm._get_embeds(data.question, con, xs, data.label)
        with self.llm.autocast_context:
            out = self.llm_generator(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=label_ids,
                output_hidden_states=True
            )
        # pooled LLM hidden state (last token)
        h_pool = out.hidden_states[-1][:, -1, :]
        ce_loss = out.loss

        return ce_loss, h_pool

    def _build_context(self, data: Batch):
        # similar to GRetriever context builder
        con = []
        context = data.context if hasattr(data, 'context') else None
        for i in range(len(data.question)):
            temp = ''
            if context is not None:
                if isinstance(context, dict):
                    for k, v in context.items(): temp += f"{k}: {v[i]}\n"
                else:
                    temp = context
            con.append(temp)
        return con

class GRetrieverLightningModule(pl.LightningModule):
    def __init__(
        self,
        model,
        lr=1e-3,
        scheduler_step_size=10,
        scheduler_gamma=0.1,
        graph_data=None,
    ):
        super().__init__()
        # Save hyperparameters for logging and checkpointing
        self.save_hyperparameters(ignore=["model", "graph_data"])
        self.model = model
        self.strict_loading = (
            False  # Set to False because we only care about the projector
        )
        # Graph data moved to device if provided
        self.graph_data = (
            graph_data.to(self.model.llm.device) if graph_data is not None else None
        )

    def forward(self, batch):
        return self.model(batch, self.graph_data)

    def training_step(self, batch, batch_idx):
        loss = self(batch)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self(batch)
        self.log("val_loss", loss, batch_size=1, sync_dist=True)
        return loss

    def configure_optimizers(self):
        # Optimizer on trainable parameters
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.hparams.lr,
        )
        # StepLR scheduler
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=self.hparams.scheduler_step_size,
            gamma=self.hparams.scheduler_gamma,
        )
        # Return both optimizer and scheduler
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",  # call every epoch
                "monitor": "val_loss",  # for ReduceLROnPlateau (not used here)
            },
        }

    def state_dict(self):
        # Don't save the llm, it is not being trained
        return {
            k: v
            for k, v in super().state_dict().items()
            if "gnn" in k or "mlp" in k or "W_p" in k
        }
