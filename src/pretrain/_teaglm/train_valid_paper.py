import os
import torch
import pickle

import pytorch_lightning as pl
import torch.nn.functional as F

from pytorch_lightning import Trainer
from torch_geometric.loader import DataLoader

from src.models import GraphSAGE

from .get_pc import get_pc
from .dataloader import NodeNegativeLoader
from .loss.contrastive_loss import ContrastiveLoss, GraceLoss

class GNNContrastiveModule(pl.LightningModule):
    def __init__(self, args, dataset, fans_out, pc, train_id):
        super().__init__()
        self.args = args
        self.dataset = dataset if isinstance(dataset, list) else [dataset]
        self.fans_out = fans_out
        self.all_principal_component = pc
        self.train_id = train_id
        # model
        num_feats = train_id.shape[1]
        self.model = GraphSAGE(
            num_feats,
            hidden_channels=pc.size(1)//2,
            out_channels=pc.size(1),
            n_layers=len(fans_out),
            num_proj_hidden=pc.size(1),
            activation=F.relu,
            dropout=args.dropout,
            edge_dim=None,
            gnn_type=args.gnn_type
        )
        # criterion
        if args.use_tp:
            self.criterion = ContrastiveLoss(args.tau, self_tp=args.self_tp)
        else:
            self.criterion = GraceLoss(args.tau)

    def forward(self, x, edge_index):
        return self.model(x, edge_index)

    def train_dataloader(self):
        # wrap each graph loader into a single DataLoader
        # flatten all batches into one stream
        all_batches = []
        for g in self.dataset:
            loader = NodeNegativeLoader(
                g,
                batch_size=self.args.batch_size,
                shuffle=True,
                neg_ratio=self.args.num_negs,
                num_neighbors=self.fans_out,
                mask_feat_ratio_1=self.args.drop_feature_rate_1,
                mask_feat_ratio_2=self.args.drop_feature_rate_2,
                drop_edge_ratio_1=self.args.drop_edge_rate_1,
                drop_edge_ratio_2=self.args.drop_edge_rate_2,
            )
            for batch in loader:
                all_batches.append(batch)
        return DataLoader(all_batches, batch_size=None)

    def training_step(self, batch, batch_idx):
        ori, v1, v2 = batch
        z1 = self.model(v1.x, v1.edge_index)[v1.node_label_index]
        z2 = self.model(v2.x, v2.edge_index)[v2.node_label_index]
        proj_z1 = self.model.projection(z1)
        proj_z2 = self.model.projection(z2)
        pc = (self.all_principal_component[ori.raw_nodes]
              if self.args.self_tp else self.all_principal_component)
        if self.args.use_tp:
            loss, ins, con = self.criterion(z1, z2, proj_z1, proj_z2, pc)
            self.log('train_loss', loss, prog_bar=True)
        else:
            loss = self.criterion(proj_z1, proj_z2)
            self.log('train_loss', loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(
            self.model.parameters(), lr=self.args.lr
        )

    def test_dataloader(self):
        all_batches = []
        for g in self.dataset:
            loader = NodeNegativeLoader(
                g,
                batch_size=512,
                shuffle=False,
                neg_ratio=0,
                num_neighbors=[-1],
                mask_feat_ratio_1=self.args.drop_feature_rate_1,
                mask_feat_ratio_2=self.args.drop_feature_rate_2,
                drop_edge_ratio_1=self.args.drop_edge_rate_1,
                drop_edge_ratio_2=self.args.drop_edge_rate_2,
            )
            for batch in loader:
                all_batches.append(batch)
        return DataLoader(all_batches, batch_size=None)

    def test_step(self, batch, batch_idx):
        ori, v1, v2 = batch
        z1 = self.model(v1.x, v1.edge_index)[v1.node_label_index]
        z2 = self.model(v2.x, v2.edge_index)[v2.node_label_index]
        proj_z1 = self.model.projection(z1)
        proj_z2 = self.model.projection(z2)
        pc = (self.all_principal_component[ori.raw_nodes]
              if self.args.self_tp else self.all_principal_component)
        if self.args.use_tp:
            loss, ins, con = self.criterion(z1, z2, proj_z1, proj_z2, pc)
        else:
            loss = self.criterion(proj_z1, proj_z2)
        self.log('test_loss', loss, on_epoch=True)
        return loss

def run(seed, data, dataset_name, llm_name,
        gpu=0, num_epochs=70, num_layers=2, num_negs=0, patience=10,
        fan_out='25,10', batch_size=512, log_every=20, eval_every=50,
        lr=0.002, dropout=0.5, num_workers=0, lazy_load=True,
        use_tp=True, self_tp=False, drop_edge_rate_1=0.3, drop_edge_rate_2=0.4,
        drop_feature_rate_1=0.0, drop_feature_rate_2=0.1, tau=0.4,
        gnn_type='sage', models_root='../../../models/', datasets_root='../../../datasets/'):
    fans_out = [int(i) for i in fan_out.split(',')]
    assert len(fans_out) == num_layers
    device = 'cuda' if gpu != 0 and torch.cuda.is_available() else 'cpu'

    if isinstance(data, list):
        for g in data:
            g.x = g.x.float()
        train_id = torch.cat([g.x for g in data])
    else:
        data.x = data.x.float()
        train_id = data.x
        data = [data]

    llm_str, all_pc = get_pc(llm_name, datasets_root=datasets_root)
    all_pc = all_pc.to(dtype=torch.float)

    # args namespace
    args = type('Args', (), dict(
        batch_size=batch_size,
        num_negs=num_negs,
        drop_edge_rate_1=drop_edge_rate_1,
        drop_edge_rate_2=drop_edge_rate_2,
        drop_feature_rate_1=drop_feature_rate_1,
        drop_feature_rate_2=drop_feature_rate_2,
        use_tp=use_tp,
        self_tp=self_tp,
        lr=lr,
        dropout=dropout,
        gnn_type=gnn_type,
        tau=tau
    ))()

    lightning_module = GNNContrastiveModule(
        args, data, fans_out, all_pc, train_id
    )

    model_save_path = os.path.join(models_root, 'teaglm/')
    os.makedirs(model_save_path, exist_ok=True)

    trainer = Trainer(
        max_epochs=num_epochs,
        gpus=(1 if device=='cuda' else 0),
        enable_progress_bar=True
    )
    trainer.fit(lightning_module)
    trainer.test(lightning_module)

    ckpt_path = os.path.join(
        model_save_path,
        f'GraphSAGE_{dataset_name}_{llm_str}_seed_{seed}.pth'
    )
    torch.save(lightning_module.model.state_dict(), ckpt_path)

    with open(os.path.join(model_save_path, f'GraphSAGE_{dataset_name}_{llm_str}_seed_{seed}_model_params.pkl'), "wb") as f:
        params = {
            "in_channels": train_id.shape[1],
            "hidden_channels": all_pc.size(1) // 2,
            "out_channels": all_pc.size(1),
            "n_layers": len(fans_out),
            "num_proj_hidden": all_pc.size(1),
            "activation": F.relu,
            "dropout": dropout,
            "edge_dim": None,
            "gnn_type": gnn_type
        }
        pickle.dump(params, f)

if __name__ == '__main__':
    pass
