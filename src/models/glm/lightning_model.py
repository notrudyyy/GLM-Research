import torch
import lightning as pl

from torch_geometric.data import Data

from .lite import GLMLite
from .g_retriever import GRetriever
from .node_g_retrieiver import NodeGRetriever
from .teaglm import TEA_GLM
from .teaglm_modified import TEA_GLM_CLIP
from .llm_only import LLMOnly
from src.models.llm.llm_wrapper import LLM
import src.models.llm.lora as litgptlora
from transformers import AutoTokenizer
from src.models.llm.llm_wrapper import PADDING_SIDE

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
        trainer_ckpt_path=None
    ):
        super().__init__()
        if model_name not in mapper:
            raise ValueError(f"Dataset '{model_name}' not found in mapper.")
        
        self.save_hyperparameters()
        self.model_name = model_name
        self.llm_kwargs = llm_kwargs
        self.glm_kwargs = glm_kwargs
        
        self.lr = lr
        self.strict_loading = False  # Set to False because we only care about the projector
        self.trainer_ckpt_path = trainer_ckpt_path
        self.model = None
        self.llm = None
    
    def _apply(self, fn, recurse=True):
        super(GenericModel, self)._apply(fn, recurse)
        if hasattr(self, 'graph_data'):
            for key, val in list(self.graph_data.items()):
                if isinstance(val, torch.Tensor):
                    self.graph_data[key] = getattr(self, f"gd_{key}")
        
        self.llm.word_embedding = self.llm.llm.model.transformer.wte
        # Re-initialize template parts after model weights are moved
        self.llm._initialize_template_parts()
        return self
    
    def configure_model(self):
        if self.model is not None:
            return
        self.llm = LLM(**self.llm_kwargs)
        self.llm.llm.trainer_setup(trainer_ckpt=self.trainer_ckpt_path)
        litgptlora.mark_only_lora_as_trainable(self.llm.llm)
        self.llm.tokenizer = AutoTokenizer.from_pretrained(
            self.llm.model_name,
            use_fast=False,
        )

        if self.llm.tokenizer.pad_token_id is None:
            self.llm.tokenizer.pad_token_id = self.llm.tokenizer.eos_token_id

        self.llm.tokenizer.padding_side = PADDING_SIDE
        self.llm.word_embedding = self.llm.llm.model.transformer.wte

        self.llm._initialize_template_parts()

        pad_embed = self.llm.word_embedding(torch.tensor(self.llm.tokenizer.pad_token_id)).unsqueeze(0)
        self.llm.register_buffer('pad_embeds', pad_embed)
        self.model = mapper[self.model_name](
            llm=self.llm,
            projector_out_channels=self.llm.llm.config.n_embd,
            **self.glm_kwargs,
        )
    
    def setup(self, stage: str = None):
        # Setup graph data to prevent expensive copiess
        self.graph_data = {}
        if hasattr(self.trainer.datamodule.dataset, "graph_data") and self.trainer.datamodule.dataset.graph_data is not None:
            gd = self.trainer.datamodule.dataset.graph_data
            dict_gd = gd.to_dict()
            for key, val in dict_gd.items():
                if type(val) is torch.Tensor:
                    self.register_buffer(
                        f"gd_{key}",
                        tensor=val,
                        persistent=False,
                    )
                    self.graph_data[key] = getattr(self, f"gd_{key}")
                else:
                    self.graph_data[key] = val
        else:
            for key, val in self.graph_data.items():
                if type(val) is torch.Tensor:
                    delattr(self, f"gd_{key}")
            delattr(self, "graph_data")
        
        # If evaluating, store evaluator and get max_tok_len
        if stage == "test":
            self.evaluator = self.trainer.datamodule.evaluator
            self.max_tok_len = self.evaluator.max_class_toklen(self.model.llm.tokenizer)

    def forward(self, batch):
        if hasattr(self, "graph_data"):
            return self.model(batch, Data.from_dict(self.graph_data))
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
        # Note that LLM already ensures that non-Lora params are frozen
        gnn_requires_grad = True
        if self.model_name not in ["g-retriever", "node-g-retriever", "llm-only"]:
            gnn_requires_grad = False
        for param in self.model.gnn.parameters():
            param.requires_grad = gnn_requires_grad
        # Only parameters with requires_grad=True will be optimized.
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.trainer.model.parameters()), lr=self.lr
        )
        return optimizer

    def state_dict(self):
        # Don't save the llm//gnn, it is not being trained
        if self.model_name not in ["g-retriever", "node-g-retriever", "llm-only"]:
            return {k: v for k, v in super().state_dict().items() if "projector" in k}
        return {k: v for k, v in super().state_dict().items() if "projector" in k or "gnn" in k}