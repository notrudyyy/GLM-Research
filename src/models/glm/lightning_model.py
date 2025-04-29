import os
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
import src.models.llm.litgpt.lora as litgptlora
from transformers import AutoTokenizer
from src.models.llm.llm_wrapper import PADDING_SIDE

from absl import flags
FLAGS = flags.FLAGS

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
        self.llm = LLM(**self.llm_kwargs)
        litgptlora.mark_only_lora_as_trainable(self.llm.llm)
        self.model = mapper[self.model_name](
            llm=self.llm,
            projector_out_channels=self.llm.llm.config.n_embd,
            **self.glm_kwargs,
        )
        self.hasconfigured = False
        self._cached_graph_data = None    

    def reset_parameters(self):
        if not any(p.is_meta for p in self.model.parameters()):
            self.model.reset_parameters()

    def configure_model(self):
        if self.hasconfigured:
            return
        self.hasconfigured = True
        path = os.path.join(
            "checkpoints/",
            self.llm.model_name,
            "lit_model.pth"
        )
        state_dict = torch.load(path, map_location=self.device, mmap=True, weights_only=False)
        self.llm.llm.load_state_dict(state_dict, strict=False, assign=True)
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
        if hasattr(self.model, "gnn") and hasattr(self.model, "pretrain_path"):
            state_dict = torch.load(
                f"{self.model.pretrain_path}_{self.model.llm_name}_model.pth", weights_only=False
            )
            self.model.gnn.load_state_dict(state_dict, strict=False)
        self.model.EOS_TOKEN_ID = -100
        if self.model.model_name == "microsoft/Phi-3.5-mini-instruct":
            end_token = "<|end|>"
            end_token_id = self.model.tokenizer.encode(end_token, add_special_tokens=False)[0]
            self.model.EOS_TOKEN_ID = end_token_id
        self.model.LLM_EOS_TOKEN_ID = self.llm.tokenizer.eos_token_id
        self.model.word_embedding = self.llm.word_embedding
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
    def on_test_start(self):
        self.evaluator = self.trainer.datamodule.evaluator
        self.max_tok_len = self.evaluator.max_class_toklen(self.model.llm.tokenizer)
        self.evaluator.reset()

    def forward(self, batch):
        if hasattr(self, "graph_data"):
            if self._cached_graph_data is None:
                self._cached_graph_data = Data.from_dict(self.graph_data).to(self.device)
            return self.model(batch, self._cached_graph_data)
        else:
            return self.model(batch)

    def training_step(self, batch, batch_idx):
        loss = self(batch)
        self.log("train_loss", loss, batch_size=FLAGS.batch_size)
        return loss
    
    def validation_step(self, batch, batch_idx):
        loss = self(batch)
        self.log("val_loss", loss, sync_dist=True, batch_size=FLAGS.batch_size)
        return loss
    
    def test_step(self, batch, batch_idx):
        if hasattr(self, "graph_data"):
            if self._cached_graph_data is None:
                self._cached_graph_data = Data.from_dict(self.graph_data).to(self.device)
            out_seq = self.model.inference(
                batch,
                max_out_tokens=self.max_tok_len,
                graph_data=self._cached_graph_data
            )[0]
        else:
            out_seq = self.model.inference(
                batch,
                max_out_tokens=self.max_tok_len,
                graph_data=None
            )[0]
        self.evaluator(batch, out_seq)

    def configure_optimizers(self):
        # Note that LLM already ensures that non-Lora params are frozen
        if self.model_name in ["g-retriever", "node-g-retriever"]:
            for param in self.model.gnn.parameters():
                param.requires_grad = True
        # Only parameters with requires_grad=True will be optimized.
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.trainer.model.parameters()), lr=self.lr
        )
        return optimizer

    def state_dict(self):
        # Don't save the llm//gnn, it is not being trained
        if self.model_name not in ["g-retriever", "node-g-retriever", "llm-only"]:
            return {k: v for k, v in super().state_dict().items() if "projector" in k}
        if self.model_name == "llm-only":
            return {}
        return {k: v for k, v in super().state_dict().items() if "projector" in k or "gnn" in k}