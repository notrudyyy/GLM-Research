import torch
import argparse
import numpy as np
from tqdm import tqdm
import pickle
import random
import os
import torch.nn.functional as F
from .model import GraphSAGE
from .dataloader import NodeNegativeLoader
from .loss.contrastive_loss import ContrastiveLoss, GraceLoss
from .get_pc import get_pc
from torch_geometric.data import Data

def seed_everything(seed: int):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def train(args, data, model, optimizer, criterion, device, fans_out, all_principal_component, train_id):
    train_loader = NodeNegativeLoader(
        data,
        batch_size=args.batch_size,
        shuffle=True,
        neg_ratio=args.num_negs,
        num_neighbors=fans_out,
        mask_feat_ratio_1=args.drop_feature_rate_1,
        mask_feat_ratio_2=args.drop_feature_rate_2,
        drop_edge_ratio_1=args.drop_edge_rate_1,
        drop_edge_ratio_2=args.drop_edge_rate_2,
    )
    model.train()
    total_loss = 0
    total_ins_loss = 0
    total_con_loss = 0

    pbar = tqdm(total=len(train_loader))
    for step, (ori_graph, view_1, view_2) in enumerate(train_loader):
        ori_graph, view_1, view_2 = ori_graph.to(device), view_1.to(device), view_2.to(device)

        optimizer.zero_grad()

        z1 = model(view_1.x, view_1.edge_index)[view_1.node_label_index]
        z2 = model(view_2.x, view_2.edge_index)[view_2.node_label_index]

        proj_z1 = model.projection(z1)
        proj_z2 = model.projection(z2)

        # proj_z1 = z1
        # proj_z2 = z2

        if args.self_tp:
            principal_component = all_principal_component[ori_graph.raw_nodes]
        else:
            principal_component = all_principal_component

        if args.use_tp:
            # loss, ins_loss, align_loss, contrast_loss = criterion(z1, z2, proj_z1, proj_z2, principal_component)
            loss, ins_loss, contrast_loss = criterion(z1, z2, proj_z1, proj_z2, principal_component)
            total_ins_loss += ins_loss * proj_z1.shape[0]
            total_con_loss += contrast_loss * proj_z1.shape[0]
            total_loss += (ins_loss + contrast_loss) * proj_z1.shape[0]
        else:
            loss = criterion(proj_z1, proj_z2)
            total_loss += loss.data.item() * proj_z1.shape[0]

        loss.backward()
        optimizer.step()

        if step % args.log_every == 0:
            if args.use_tp:
                print('Step {:05d} | Loss {:.4f} | Instance Loss {:.4f} | Contrastive Loss {:.4f}'.format(step, loss.item(), ins_loss, contrast_loss))
            else:  
                print('Step {:05d} | Loss {:.4f}'.format(step, loss.item()))
        pbar.update()
    pbar.close()
    total_mean_loss = total_loss / train_id.shape[0]
    total_mean_instance_loss = total_ins_loss / train_id.shape[0]
    total_mean_contrastive_loss = total_con_loss / train_id.shape[0]

    return total_mean_loss, total_mean_instance_loss, total_mean_contrastive_loss


@torch.no_grad()
def test(args, test_data, num_nodes, model, criterion, device, all_principal_component):
    test_loader = NodeNegativeLoader(
        test_data,
        batch_size=512,
        shuffle=False,
        neg_ratio=0,
        num_neighbors=[-1],
        mask_feat_ratio_1=args.drop_feature_rate_1,
        mask_feat_ratio_2=args.drop_feature_rate_2,
        drop_edge_ratio_1=args.drop_edge_rate_1,
        drop_edge_ratio_2=args.drop_edge_rate_2,
    )

    model.eval()
    total_loss = 0
    total_ins_loss = 0
    total_con_loss = 0

    pbar = tqdm(total=len(test_loader))
    for ori_graph, view_1, view_2 in test_loader:
        ori_graph, view_1, view_2 = ori_graph.to(device), view_1.to(device), view_2.to(device)

        z1 = model(view_1.x, view_1.edge_index)[view_1.node_label_index]
        z2 = model(view_2.x, view_2.edge_index)[view_2.node_label_index]

        proj_z1 = model.projection(z1)
        proj_z2 = model.projection(z2)

        if args.self_tp:
            principal_component = all_principal_component[ori_graph.raw_nodes]
        else:
            principal_component = all_principal_component

        if args.use_tp:
            loss, ins_loss, contrast_loss = criterion(z1, z2, proj_z1, proj_z2, principal_component)
            total_ins_loss += ins_loss * proj_z1.shape[0]
            total_con_loss += contrast_loss * proj_z1.shape[0]
            total_loss += (ins_loss + contrast_loss) * proj_z1.shape[0]
        else:
            loss = criterion(proj_z1, proj_z2)
            total_loss += loss.data.item() * proj_z1.shape[0]
        pbar.update()
    pbar.close()

    total_mean_loss = total_loss / num_nodes
    total_mean_instance_loss = total_ins_loss / num_nodes
    total_mean_contrastive_loss = total_con_loss / num_nodes

    print(f"Mean Test Loss: {total_mean_loss}\nMean Test Instance Loss: {total_mean_instance_loss}\nMean Test Contrastive Loss: {total_mean_contrastive_loss}")

    return total_mean_loss, total_mean_instance_loss, total_mean_contrastive_loss


def run(
    # Required parameters (no default values)
    seed: int,
    data: Data,
    dataset_name: str,
    llm_name: str,
    # Optional parameters with default values
    gpu: int = 0,
    num_epochs: int = 70,
    num_layers: int = 2,
    num_negs: int = 0,
    patience: int = 10,
    fan_out: str = '25,10',
    batch_size: int = 512,
    log_every: int = 20,
    eval_every: int = 50,
    lr: float = 0.002,
    dropout: float = 0.5,
    num_workers: int = 0,
    lazy_load: bool = True,
    use_tp: bool = True,
    self_tp: bool = False,
    drop_edge_rate_1: int = 0.3,
    drop_edge_rate_2: int = 0.4,
    drop_feature_rate_1: int = 0.0,
    drop_feature_rate_2: int = 0.1,
    tau: int = 0.4,
    gnn_type: str = 'sage',
    models_root: str = "../../../models/",
    datasets_root: str = "../../../datasets/"
) -> None:
    fans_out = [int(i) for i in fan_out.split(',')]
    assert len(fans_out) == num_layers

    if gpu >= 0:
        device = torch.device(f'cuda:{gpu}')
    else:
        device = torch.device('cpu')

    model_save_path = os.path.join(models_root, 'teaglm/')
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path)

    print("Node Unsupervised")

    data.x = data.x.type(torch.bfloat16)
    train_id = data.x

    print(f"Seed {seed}")
    seed_everything(seed)

    data = data.to(device, 'x', 'edge_index')

    llm_str, all_principal_component = get_pc(llm_name, datasets_root=datasets_root)
    all_principal_component = all_principal_component.to(device, dtype=torch.bfloat16)

    num_node_features = data.x.shape[1]
    print(num_node_features)
    model = GraphSAGE(
        num_node_features,
        hidden_channels=all_principal_component.size(1),
        out_channels=all_principal_component.size(1)//2,
        n_layers=num_layers,
        num_proj_hidden=all_principal_component.size(1)//2,
        activation=F.relu,
        dropout=dropout,
        edge_dim=None,
        gnn_type=gnn_type
    ).to(device)
    model = model.to(dtype=torch.bfloat16)
    print(model)

    if use_tp:
        criterion = ContrastiveLoss(tau, self_tp=self_tp).to(device)
    else:
        criterion = GraceLoss(tau).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Create args-like object for train function compatibility
    args = type('Args', (), {
        'batch_size': batch_size,
        'num_workers': num_workers,
        'log_every': log_every,
        'eval_every': eval_every,
        'drop_edge_rate_1': drop_edge_rate_1,
        'drop_edge_rate_2': drop_edge_rate_2,
        'drop_feature_rate_1': drop_feature_rate_1,
        'drop_feature_rate_2': drop_feature_rate_2,
        'num_negs': num_negs,
        'lazy_load': lazy_load,
        'use_tp': use_tp,
        'self_tp': self_tp
    })
    
    no_increase = 0
    best_loss = 1000000000
    for epoch in range(num_epochs):
        print(f"Epoch {epoch}")
        total_mean_loss, total_mean_instance_loss, total_mean_contrastive_loss = train(
            args, data, model, optimizer, criterion, device, fans_out, all_principal_component, train_id
        )
        if total_mean_loss < best_loss:
            best_loss = total_mean_loss
            no_increase = 0
            torch.save(model.state_dict(), os.path.join(model_save_path, f'GraphSAGE_{dataset_name}_{llm_str}_seed_{seed}.pth'))
        else:
            no_increase += 1
            if no_increase > patience:
                break
    with open(os.path.join(model_save_path, f'GraphSAGE_{dataset_name}_{llm_str}_seed_{seed}_model_params.pkl'), "wb") as f:
        params = {
            "in_channels": num_node_features,
            "hidden_channels": all_principal_component.size(1),
            "out_channels": all_principal_component.size(1)//2,
            "n_layers": num_layers,
            "num_proj_hidden": all_principal_component.size(1)//2,
            "activation": F.relu,
            "dropout": dropout,
            "edge_dim": None,
            "gnn_type": gnn_type
        }
        
        pickle.dump(params, f)

if __name__ == '__main__':
    pass