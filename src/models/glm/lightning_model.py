import torch
import lightning as pl

from .lite import GLMLite
from .g_retriever import GRetriever
from .node_g_retrieiver import NodeGRetriever
from .teaglm import TEA_GLM
from .teaglm_modified import TEA_GLM_CLIP
from .llm_only import LLMOnly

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
        graph_data: torch.Tensor = None,
        **model_kwargs
    ):
        if model_name not in mapper:
            raise ValueError(f"Dataset '{model_name}' not found in mapper.")
        
        super().__init__()
        
        self.model = mapper[model_name](**model_kwargs)
        
        self.lr = lr
        self.strict_loading = False  # Set to False because we only care about the projector
        
        if graph_data is not None:
            self.register_buffer(
                name="graph_data",
                tensor=graph_data,
                persistent=False,
            )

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

    def configure_optimizers(self):
        # Only parameters with requires_grad=True will be optimized.
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.lr
        )
        return optimizer

    def state_dict(self):
        # Don't save the llm//gnn, it is not being trained
        return {k: v for k, v in super().state_dict().items() if "projector" in k}