import json
import torch
import pytorch_lightning as pl

from typing import Literal
from torch_geometric.data import Data

from src.data.base import BaseDataset
from src.pretrain.base_trainer import GNNTrainer
from src.models import GraphSAGE

# Import TEA-GLM modules
from ._teaglm.dataloader import NodeNegativeLoader
from ._teaglm.loss.contrastive_loss import ContrastiveLoss, GraceLoss
from ._teaglm.get_pc import get_pc

llm_name_map = json.load(open("src/llm_name_map.json", "r"))

class TEAGLMTrainer(GNNTrainer, pl.LightningModule):
    def __init__(
        self,
        dataset: BaseDataset,
        task_level: Literal["node", "graph"],
        FLAGS,
    ):
        super().__init__(
            model=None,
            dataset=None,
            task_level=task_level,
            FLAGS=FLAGS,
            param_dict=None
        )
        # Hyperparameters
        self.num_epochs = 70 if task_level == "node" else 1
        self.num_layers = 2
        self.num_negs = 0
        self.patience = 10
        self.fan_out = [25, 10]  # list corresponding to each layer
        self.batch_size = 512
        self.log_every = 20
        self.eval_every = 50
        self.lr = 0.002
        self.dropout = 0.5
        self.drop_edge_rate_1 = 0.3
        self.drop_edge_rate_2 = 0.4
        self.drop_feature_rate_1 = 0.0
        self.drop_feature_rate_2 = 0.1
        self.tau = 0.4
        self.use_tp = True
        self.self_tp = False
        self.gnn_type = 'sage'
        self.datasets_root = "datasets/teaglm/"

        # Seed everything
        self._seed_everything(FLAGS.seed)

        # Prepare dataset
        if task_level == "node":
            data_list = dataset.graph_data
        else:
            data_list = dataset

        if task_level == "graph":
            for g in data_list:
                g.x = g.x.float()
            self.train_id = torch.cat([g.x for g in data_list], dim=0)
        else:
            dataset.x = dataset.x.float()
            self.train_id = dataset.x
            data_list = [dataset]

        self.dataset = [Data(x=g.x, edge_index=g.edge_index) for g in data_list]

        llm_name = llm_name_map[FLAGS.llm_model_name]
        llm_str, all_pc = get_pc(llm_name, datasets_root=self.datasets_root)
        self.llm_str = llm_str
        self.register_buffer('all_principal_component', all_pc.float())

        num_node_features = self.train_id.shape[1]
        param_dict = {
            "in_channels": num_node_features,
            "hidden_channels": self.all_principal_component.size(1) // 2,
            "out_channels": self.all_principal_component.size(1),
            "n_layers": self.num_layers,
            "num_proj_hidden": self.all_principal_component.size(1),
            "dropout": self.dropout,
            "edge_dim": None,
            "gnn_type": self.gnn_type
        }
        self.model = GraphSAGE(**param_dict)

        if self.use_tp:
            self.criterion = ContrastiveLoss(self.tau, self_tp=self.self_tp)
        else:
            self.criterion = GraceLoss(self.tau)

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        return self.model(x, edge_index, batch=batch, edge_attr=edge_attr)

    def train_dataloader(self):
        def loader_iter():
            for g in self.dataset:
                loader = NodeNegativeLoader(
                    g,
                    batch_size=self.batch_size,
                    shuffle=True,
                    neg_ratio=self.num_negs,
                    num_neighbors=self.fan_out,
                    mask_feat_ratio_1=self.drop_feature_rate_1,
                    mask_feat_ratio_2=self.drop_feature_rate_2,
                    drop_edge_ratio_1=self.drop_edge_rate_1,
                    drop_edge_ratio_2=self.drop_edge_rate_2,
                )
                for batch in loader:
                    yield batch
        return loader_iter()

    def training_step(self, batch, batch_idx):
        ori_graph, view_1, view_2 = batch
        z1 = self.model(view_1.x, view_1.edge_index)[view_1.node_label_index]
        z2 = self.model(view_2.x, view_2.edge_index)[view_2.node_label_index]
        proj_z1 = self.model.projection(z1)
        proj_z2 = self.model.projection(z2)
        pc = (self.all_principal_component[ori_graph.raw_nodes]
              if self.self_tp else self.all_principal_component)

        if self.use_tp:
            loss, ins_loss, con_loss = self.criterion(z1, z2, proj_z1, proj_z2, pc)
            self.log('train_loss', loss, on_step=True, on_epoch=True)
            self.log('train_instance_loss', ins_loss, on_step=True, on_epoch=True)
            self.log('train_contrastive_loss', con_loss, on_step=True, on_epoch=True)
        else:
            loss = self.criterion(proj_z1, proj_z2)
            self.log('train_loss', loss, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        ori_graph, view_1, view_2 = batch
        z1 = self.model(view_1.x, view_1.edge_index)[view_1.node_label_index]
        z2 = self.model(view_2.x, view_2.edge_index)[view_2.node_label_index]
        proj_z1 = self.model.projection(z1)
        proj_z2 = self.model.projection(z2)
        pc = (self.all_principal_component[ori_graph.raw_nodes]
              if self.self_tp else self.all_principal_component)

        if self.use_tp:
            loss, ins_loss, con_loss = self.criterion(z1, z2, proj_z1, proj_z2, pc)
            self.log('val_loss', loss, on_step=False, on_epoch=True)
        else:
            loss = self.criterion(proj_z1, proj_z2)
            self.log('val_loss', loss, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.lr)
