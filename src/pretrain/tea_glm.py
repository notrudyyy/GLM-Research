import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from tqdm import tqdm
from typing import Literal
from torch_geometric.data import Data

from src.data.base import BaseDataset
from src.pretrain.base_trainer import GNNTrainer
from src.models import GraphSAGE

# Import TEA-GLM modules
from ._teaglm.dataloader import NodeNegativeLoader
from ._teaglm.loss.contrastive_loss import ContrastiveLoss, GraceLoss
from ._teaglm.get_pc import get_pc

class TEAGLMTrainer(GNNTrainer):
    def __init__(
        self,
        dataset: BaseDataset,
        device: torch.device,
        task_level: Literal["node_classification", "graph_classification"],
        FLAGS,
    ):
        
        # Hardcoded TEA-GLM hyperparameters (defaults)
        self.num_epochs = 70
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

        self.FLAGS = FLAGS
        
        # Set seed and prepare data
        self.seed_everything(self.FLAGS.seed)
        # Ensure dataset features are floats (as in TEA-GLM)
        self.dataset = dataset.graph_data
        # print the class of dataset
        
        self.dataset.x = self.dataset.x.type(torch.float)
        # Here, train_id is just set to dataset.x
        self.train_id = self.dataset.x

        # Move data to device (assumes dataset has attributes 'x' and 'edge_index')
        self.dataset = self.dataset.to(device, 'x', 'edge_index')


        # Get principal components and llm string from TEA-GLM's get_pc
        llm_name = self.FLAGS.llm_model_name
        llm_str, all_principal_component = get_pc(llm_name, datasets_root=self.datasets_root)
        self.llm_str = llm_str
        self.all_principal_component = all_principal_component.to(device, dtype=torch.float)

        # Initialize the GraphSAGE model (overriding the model passed in)
        num_node_features = self.dataset.x.shape[1]
        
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
        
        
        model = GraphSAGE(**param_dict).to(device, dtype=torch.float)

        super().__init__(model, self.dataset, device, task_level, FLAGS, param_dict)
        
        self.params_path = f"{self.save_name}_{self.llm_str}_model_params.json"
        self.model_path = f"{self.save_name}_{self.llm_str}_model.pth"
        
        # Set up loss criterion (ContrastiveLoss or GraceLoss)
        if self.use_tp:
            self.criterion = ContrastiveLoss(self.tau, self_tp=self.self_tp).to(device)
        else:
            self.criterion = GraceLoss(self.tau).to(device)
            
        # Set up optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        # Early stopping counters
        self.best_loss = float('inf')
        self.no_increase = 0

    def seed_everything(self, seed: int):
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True

    def train(self, loader=None, optimizer=None):
        # Note: loader and optimizer are not used as they are instantiated internally.
        for epoch in range(self.num_epochs):
            print(f"Epoch {epoch}")
            total_mean_loss, total_mean_instance_loss, total_mean_contrastive_loss = self.train_epoch()
            if total_mean_loss < self.best_loss:
                self.best_loss = total_mean_loss
                self.no_increase = 0
                self.save()
            else:
                self.no_increase += 1
                if self.no_increase > self.patience:
                    print("Early stopping triggered.")
                    break

    def train_epoch(self):
        train_loader = NodeNegativeLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            neg_ratio=self.num_negs,
            num_neighbors=self.fan_out,
            mask_feat_ratio_1=self.drop_feature_rate_1,
            mask_feat_ratio_2=self.drop_feature_rate_2,
            drop_edge_ratio_1=self.drop_edge_rate_1,
            drop_edge_ratio_2=self.drop_edge_rate_2,
        )
        self.model.train()
        total_loss = 0
        total_ins_loss = 0
        total_con_loss = 0

        pbar = tqdm(total=len(train_loader))
        for step, (ori_graph, view_1, view_2) in enumerate(train_loader):
            ori_graph, view_1, view_2 = (
                ori_graph.to(self.device),
                view_1.to(self.device),
                view_2.to(self.device),
            )
            self.optimizer.zero_grad()

            # Forward pass through model and projection head
            z1 = self.model(view_1.x, view_1.edge_index)[view_1.node_label_index]
            z2 = self.model(view_2.x, view_2.edge_index)[view_2.node_label_index]
            proj_z1 = self.model.projection(z1)
            proj_z2 = self.model.projection(z2)

            # Use self_tp flag to decide principal component selection
            if self.self_tp:
                principal_component = self.all_principal_component[ori_graph.raw_nodes]
            else:
                principal_component = self.all_principal_component

            if self.use_tp:
                loss, ins_loss, contrast_loss = self.criterion(z1, z2, proj_z1, proj_z2, principal_component)
                total_ins_loss += ins_loss * proj_z1.shape[0]
                total_con_loss += contrast_loss * proj_z1.shape[0]
                total_loss += (ins_loss + contrast_loss) * proj_z1.shape[0]
            else:
                loss = self.criterion(proj_z1, proj_z2)
                total_loss += loss.data.item() * proj_z1.shape[0]

            loss.backward()
            self.optimizer.step()

            if step % self.log_every == 0:
                if self.use_tp:
                    print("Step {:05d} | Loss {:.4f} | Instance Loss {:.4f} | Contrastive Loss {:.4f}".format(
                        step, loss.item(), ins_loss, contrast_loss))
                else:
                    print("Step {:05d} | Loss {:.4f}".format(step, loss.item()))
            pbar.update()
        pbar.close()

        total_mean_loss = total_loss / self.train_id.shape[0]
        total_mean_instance_loss = total_ins_loss / self.train_id.shape[0]
        total_mean_contrastive_loss = total_con_loss / self.train_id.shape[0]

        return total_mean_loss, total_mean_instance_loss, total_mean_contrastive_loss

    def evaluate(self, loader=None):
        test_loader = NodeNegativeLoader(
            self.dataset,
            batch_size=512,
            shuffle=False,
            neg_ratio=0,
            num_neighbors=[-1],
            mask_feat_ratio_1=self.drop_feature_rate_1,
            mask_feat_ratio_2=self.drop_feature_rate_2,
            drop_edge_ratio_1=self.drop_edge_rate_1,
            drop_edge_ratio_2=self.drop_edge_rate_2,
        )
        self.model.eval()
        total_loss = 0
        total_ins_loss = 0
        total_con_loss = 0

        pbar = tqdm(total=len(test_loader))
        for ori_graph, view_1, view_2 in test_loader:
            ori_graph, view_1, view_2 = (
                ori_graph.to(self.device),
                view_1.to(self.device),
                view_2.to(self.device),
            )
            z1 = self.model(view_1.x, view_1.edge_index)[view_1.node_label_index]
            z2 = self.model(view_2.x, view_2.edge_index)[view_2.node_label_index]
            proj_z1 = self.model.projection(z1)
            proj_z2 = self.model.projection(z2)

            if self.self_tp:
                principal_component = self.all_principal_component[ori_graph.raw_nodes]
            else:
                principal_component = self.all_principal_component

            if self.use_tp:
                loss, ins_loss, contrast_loss = self.criterion(z1, z2, proj_z1, proj_z2, principal_component)
                total_ins_loss += ins_loss * proj_z1.shape[0]
                total_con_loss += contrast_loss * proj_z1.shape[0]
                total_loss += (ins_loss + contrast_loss) * proj_z1.shape[0]
            else:
                loss = self.criterion(proj_z1, proj_z2)
                total_loss += loss.data.item() * proj_z1.shape[0]
            pbar.update()
        pbar.close()

        # Use dataset.num_nodes if available; otherwise, infer from data
        num_nodes = self.dataset.num_nodes if hasattr(self.dataset, "num_nodes") else self.train_id.shape[0]
        total_mean_loss = total_loss / num_nodes
        total_mean_instance_loss = total_ins_loss / num_nodes
        total_mean_contrastive_loss = total_con_loss / num_nodes

        print(f"Mean Test Loss: {total_mean_loss}")
        print(f"Mean Test Instance Loss: {total_mean_instance_loss}")
        print(f"Mean Test Contrastive Loss: {total_mean_contrastive_loss}")

        return total_mean_loss, total_mean_instance_loss, total_mean_contrastive_loss

    def evaluate_transfer(self, loader=None):
        self.model.eval()
        self.classifier.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data in loader:
                data = data.to(self.device)
                batch = data.batch if self.task_level == "graph_classification" and hasattr(data, "batch") else None
                x = self.model(data.x, data.edge_index, batch=batch, edge_attr=data.edge_attr if hasattr(data, "edge_attr") else None)
                logits = self.classifier(x)
                # softmax
                logits = F.softmax(logits, dim=-1)
                pred = logits.argmax(dim=1)
                correct += pred.eq(data.y).sum().item()
                if self.task_level == "graph_classification":
                    total += data.num_graphs
                else:
                    total += data.num_nodes
        return correct / total