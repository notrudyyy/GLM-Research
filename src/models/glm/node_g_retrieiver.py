import json
from absl import logging
import os
from typing import Optional
import torch
import lightning as pl

from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch


from src.models import GraphSAGE
from src.modifiers import Modifier
from src.models.glm.base import BaseGLM
from src.models.llm.llm_wrapper import LLM

import torch
import torch.nn as nn


class CrossAttentionMH(nn.Module):
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1, dtype=None):
        super().__init__()
        # batch_first=True so we can pass [B, seq, H] directly
        self.mha = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
            dtype=dtype,
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim, dtype=dtype)

    def forward(self, x_proj, x_batch, question_embeds, question_mask):
        # 1) densify
        x_dense, node_mask = to_dense_batch(x_proj, x_batch)
        # 2) prepare masks
        key_padding_mask = question_mask == 0  # mask for question keys/values
        # 3) multi-head cross-attn
        attn_out, _ = self.mha(
            query=x_dense,
            key=question_embeds,
            value=question_embeds,
            key_padding_mask=key_padding_mask,
        )  # [B, N_pad, H]

        logging.debug(f"Attn out dtype: {attn_out.dtype}")
        logging.debug(f"X_dense dtype: {x_dense.dtype}")

        out = self.norm(x_dense + self.dropout(attn_out))
        # 4) mask padded-node outputs
        out = out.masked_fill(~node_mask.unsqueeze(-1), 0.0)
        # 5) undensify
        return [out[i, node_mask[i]] for i in range(out.size(0))]


class NodeGRetriever(BaseGLM):
    r"""The G-Retriever model from the `"G-Retriever: Retrieval-Augmented
    Generation for Textual Graph Understanding and Question Answering"
    <https://arxiv.org/abs/2402.07630>`_ paper.

    Args:
        llm (LLM): The LLM to use.
        gnn (torch.nn.Module): The GNN to use.
        use_lora (bool, optional): If set to :obj:`True`, will use LORA from
            :obj:`peft` for training the LLM, see
            `here <https://huggingface.co/docs/peft/en/index>`_ for details.
            (default: :obj:`False`)
        mlp_out_channels (int, optional): The size of each graph embedding
            after projection. (default: :obj:`4096`)
        mlp_out_tokens (int, optional): Number of LLM prefix tokens to
            reserve for GNN output. (default: :obj:`1`)

    .. warning::
        This module has been tested with the following HuggingFace models

        * :obj:`llm_to_use="meta-llama/Llama-2-7b-chat-hf"`
        * :obj:`llm_to_use="google/gemma-7b"`

        and may not work with other models. See other models at `HuggingFace
        Models <https://huggingface.co/models>`_ and let us know if you
        encounter any issues.

    .. note::
        For an example of using :class:`GRetriever`, see
        `examples/llm/g_retriever.py <https://github.com/pyg-team/
        pytorch_geometric/blob/master/examples/llm/g_retriever.py>`_.
    """

    def __init__(
        self,
        llm: LLM,
        projector_out_channels: int,
        use_lora: bool = False,
        n_gnn_toks: int = 1,
        pretrain_path: str = None,
    ) -> None:

        dataset_name = pretrain_path.split("pretrain_")[1].split("_seed_")[0]
        with open(f"src/g_ret_params.json", "r") as f:
            try:
                param_dict = json.load(f)[dataset_name]
                if param_dict["task_level"] == "node_classification":
                    raise ValueError(
                        "Node classification is not supported by this version of G-Retriever."
                    )
                else:
                    param_dict["task_level"] = "node_classification"
            except KeyError:
                raise KeyError(f"Dataset {dataset_name} not found in g_ret_params.json")

        gnn = GraphSAGE(**param_dict).to(llm.device)

        super().__init__(llm, gnn, use_lora, projector_out_channels, n_gnn_toks)

        self.prepare_projector()

        # self.mlp_hidden_channels = self.gnn.out_channels
        # self.mlp_out_channels = projector_out_channels
        # self.mlp_out_tokens = n_gnn_toks

    def prepare_projector(self):
        projector_in_channels = self.gnn.convs[-1].out_channels

        # mha

        self.projector = torch.nn.Sequential(
            torch.nn.Linear(
                projector_in_channels, self.projector_out_channels  # * self.n_gnn_toks
            ),
            torch.nn.ReLU(),
            # torch.nn.Unflatten(-1, (self.n_gnn_toks, self.projector_out_channels)),
        ).to(self.llm.device)

        self.cross_attn = CrossAttentionMH(
            hidden_dim=self.projector_out_channels,
            num_heads=4,
            dropout=0.1,
            dtype=torch.bfloat16,
        ).to(self.llm.device)
        # set dtype to llm dtype

    def encode_graph(self, data):
        return self.gnn(
            data.x, data.edge_index, batch=data.batch, edge_attr=data.edge_attr
        )

    def forward(
        self,
        data: Batch,
        graph_data=None,
    ):
        self.llm.eval()

        context = data.context if hasattr(data, "context") else None

        logging.debug(data)

        (
            question_embeds,
            attention_mask,
            label_input_ids,
        ) = self.llm._get_embeds(
            data.question
        )  # only question embeds

        logging.debug(f"Inputs embeds shape: {question_embeds.shape}")

        # get attention mask
        logging.debug(f"Attention mask shape: {attention_mask.shape}")

        if graph_data is not None:
            x = self.encode_graph(graph_data)
        else:
            x = self.encode_graph(data)
        logging.debug(f"Graph encoding shape: {x.shape}")
        # add a batch dimension
        # xs = [x]

        x_proj = self.projector(x)
        logging.debug(f"Graph projection shape: {x.shape}")

        # set proj dtype to llm dtype
        x_proj = x_proj.to(self.llm.dtype)

        # print dtypes
        logging.debug(f"X shape: {x.shape}, X dtype: {x.dtype}")
        logging.debug(f"X_proj shape: {x_proj.shape}, X_proj dtype: {x_proj.dtype}")
        logging.debug(
            f"Question embeds shape: {question_embeds.shape} , Question embeds dtype: {question_embeds.dtype}"
        )
        logging.debug(
            f"Attention mask shape: {attention_mask.shape}, Attention mask dtype: {attention_mask.dtype}"
        )
        # dtypes of models

        xs = self.cross_attn(x_proj, data.batch, question_embeds, attention_mask)

        logging.debug(f"XS shape: {xs[0].shape}, {xs[1].shape}, XS length: {len(xs)}")

        con = []
        for i in range(len(data.question)):
            tempcon = ""
            if context is not None:
                if type(context) == dict:
                    for key, value in context.items():
                        tempcon += key + ": " + value[i] + "\n"
                elif type(context) == str:
                    tempcon = context
            con.append(tempcon)

        # Handle questions without node features:
        # batch_unique = data.batch.unique()
        # if len(batch_unique) > 0:
        #     xs = [xs[0][data.batch == i] for i in batch_unique]
        # batch_size = len(data.question)
        # if len(batch_unique) < batch_size:
        #     xs = [xs[i] if i in batch_unique else None for i in range(batch_size)]

        # print(xs.shape)
        (
            inputs_embeds,
            attention_mask,
            label_input_ids,
        ) = self.llm._get_embeds(data.question, con, xs, data.label)

        with self.llm.autocast_context:
            outputs = self.llm_generator(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=label_input_ids,
            )

        return outputs.loss

    @torch.no_grad()
    def inference(
        self,
        data,
        max_out_tokens: int = 32,
        graph_data=None,
        modifier: Optional[Modifier] = None,
    ):
        self.llm.eval()

        # Extract optional fields if they exist.
        node_id = data.node_id if hasattr(data, "node_id") else None
        context = data.context if hasattr(data, "context") else None

        (
            question_embeds,
            attention_mask,
            label_input_ids,
        ) = self.llm._get_embeds(
            data.question
        )  # only question embeds

        # Encode the graph using the provided GNN.
        x = self.encode_graph(data)
        if node_id is not None:
            x = x[node_id]
        x = self.projector(x)
        xs = self.cross_attn(x, data.batch, question_embeds, attention_mask)
        # xs = [hi.squeeze(0) for hi in x.split(1, dim=0)]

        # Convert context dict to a string, if provided.
        # convert context to text from dict
        con = []
        for i in range(len(data.question)):
            tempcon = ""
            if context is not None:
                if type(context) == dict:
                    for key, value in context.items():
                        tempcon += key + ": " + value[i] + "\n"
                elif type(context) == str:
                    tempcon = context
            con.append(tempcon)
        # Ensure that the number of graph tokens aligns with the batch.
        batch_unique = data.batch.unique()
        if len(batch_unique) > 0:
            xs = [xs[0][data.batch == i] for i in batch_unique]
        # batch_size = len(question)
        # if len(batch_unique) < batch_size:
        #     xs = [xs[i] if i in batch_unique else None for i in range(batch_size)]

        # Get the inputs for the language model.
        inputs_embeds, attention_mask, _ = self.llm._get_embeds(
            data.question, con, xs, modifier=modifier
        )
        with self.llm.autocast_context:
            outputs = self.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_length=max_out_tokens,
                return_dict_in_generate=True,
            )
        return self.llm.tokenizer.batch_decode(outputs, skip_special_tokens=True)


class NodeGRetrieverLightningModule(pl.LightningModule):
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
            if "projector" in k or "gnn" in k or "cross_attn" in k
        }
