import torch
import lightning as pl

from absl import logging

from .lite import GLMLite
from .g_retriever import GRetriever
from .node_g_retrieiver import NodeGRetriever
from .teaglm import TEA_GLM
from .teaglm_modified import TEA_GLM_CLIP
from .llm_only import LLMOnly
from src.models.llm.llm_wrapper import LLM

mapper = {
    "glm-lite": GLMLite,
    "tea-glm": TEA_GLM,
    "g-retriever": GRetriever,
    "node-g-retriever": NodeGRetriever,
    "llm-only": LLMOnly,
    "tea-glm-clip": TEA_GLM_CLIP,
}

class GenericModel(pl.LightningModule):
    def __init__(
        self,
        model_name: str,
        lr: float = 1e-3,
        llm_kwargs: dict = {},
        glm_kwargs: dict = {},
    ):
        super().__init__()
        if model_name not in mapper:
            raise ValueError(f"Dataset '{model_name}' not found in mapper.")
        
        self.save_hyperparameters()
        
        llm = LLM(**llm_kwargs)
        self.model = mapper[model_name](
            llm=llm,
            projector_out_channels=llm.llm.config.n_embd,
            **glm_kwargs,
        )
        
        # Note that LLM already ensures that non-Lora params are frozen
        if model_name not in ["g-retriever", "node-g-retriever", "llm-only"]:
            for param in self.model.gnn.parameters():
                param.requires_grad = False
        
        self.lr = lr
        self.strict_loading = False  # Set to False because we only care about the projector
    
    def setup(self, stage: str = None):
        if hasattr(self.trainer.datamodule.dataset, "graph_data"):
            gd = self.trainer.datamodule.dataset.graph_data
            self.register_buffer("graph_data", gd, persistent=False)
        if stage == "test":
            self.evaluator = self.trainer.datamodule.evaluator
            self.max_tok_len = self.evaluator.max_class_toklen(self.model.llm.tokenizer)

    def forward(self, batch):
        return self.model(batch)

    def training_step(self, batch, batch_idx):
        loss = self(batch)
        self.log("train_loss", loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        loss = self(batch)
        self.log("val_loss", loss, sync_dist=True)
        return loss
    
    def on_test_start(self):
        self.evaluator.reset()

    def test_step(self, batch, batch_idx):
        out_seq = self.model.inference(
            batch, max_out_tokens=self.max_tok_len, graph_data=self.graph_data
        )[0]
        self.evaluator(batch, out_seq)

    def configure_optimizers(self):
        # Only parameters with requires_grad=True will be optimized.
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.lr
        )
        return optimizer

    def state_dict(self):
        # Don't save the llm//gnn, it is not being trained
        return {k: v for k, v in super().state_dict().items() if "projector" in k}