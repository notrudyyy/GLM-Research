import json
from absl import logging, flags
from sklearn.model_selection import train_test_split
import torch
from torch_geometric.datasets import MoleculeNet, Planetoid
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.loader import DataLoader, ClusterData, ClusterLoader
import os

from src.flags import data_flags

FLAGS = flags.FLAGS


def load_dataset(name, root):
    if name in data_flags.MOLECULE_NET_DATASETS:
        dataset = MoleculeNet(
            root=os.path.join(root, name), name=name
        )
        FLAGS.task = "graph"
    elif name in data_flags.NODE_CLASSIFICATION_DATASETS:
        if name == "Arxiv":
            dataset = PygNodePropPredDataset(name="ogbn-arxiv", root=os.path.join(root, "ogbn-arxiv"))
        else:
            dataset = Planetoid(root=os.path.join(root, name), name=name)
        FLAGS.task = "node"
    else:
        raise ValueError(f"Dataset {name} not found.")
    
    logging.info(f"Dataset: {name}")
    
    return dataset

def load_prompt_dataset():
    with open("src/data/prompts.json", "r") as f:
        return json.load(f)

def _split_node_classification_dataset(dataset, val_ratio=0.1, test_ratio=0.1):
    data = dataset[0]
    data.train_mask = data.val_mask = data.test_mask = None
    
    labels = data.y.numpy()
    
    train_idx, test_idx, train_labels, test_labels = train_test_split(
        range(len(labels)), labels, test_size=test_ratio, stratify=labels
    )
    
    effective_val_ratio = val_ratio / (1 - test_ratio)
    
    train_idx, val_idx, train_labels, val_labels = train_test_split(
        train_idx, train_labels, test_size=effective_val_ratio, stratify=train_labels
    )
    
    data.train_mask = torch.zeros(len(labels), dtype=torch.bool)
    data.train_mask[train_idx] = True
    
    data.val_mask = torch.zeros(len(labels), dtype=torch.bool)
    data.val_mask[val_idx] = True
    
    data.test_mask = torch.zeros(len(labels), dtype=torch.bool)
    data.test_mask[test_idx] = True
    
    train_data = data.subgraph(data.train_mask)
    val_data = data.subgraph(data.val_mask)
    test_data = data.subgraph(data.test_mask)
    
    # Dataset info
    logging.info(f"Number of training samples: {data.train_mask.sum().item()}")
    logging.info(f"Number of validation samples: {data.val_mask.sum().item()}") 
    logging.info(f"Number of test samples: {data.test_mask.sum().item()}")
    
    logging.debug(f"Train data: {train_data}")
    logging.debug(f"Val data: {val_data}")
    logging.debug(f"Test data: {test_data}")
    
    
    
    return train_data, val_data, test_data
    
    

def split_dataset(dataset, val_ratio=0.1, test_ratio=0.1):
    # check if it is an instance of torch_geometric.datasets.Planetoid
    if FLAGS.dataset in data_flags.NODE_CLASSIFICATION_DATASETS:
        logging.info("Using Planetoid dataset")
        return _split_node_classification_dataset(dataset, val_ratio, test_ratio)
    
    # split the dataset into train, val, test
    indices = torch.randperm(len(dataset)).tolist()
    train_dataset = dataset[indices[: int((1 - val_ratio - test_ratio) * len(dataset))]]
    val_dataset = dataset[indices[int((1 - val_ratio - test_ratio) * len(dataset)) : int((1 - test_ratio) * len(dataset))]]
    test_dataset = dataset[indices[int((1 - test_ratio) * len(dataset)) :]]
    
    # Dataset info
    logging.info(f"Number of training samples: {len(train_dataset)}")
    logging.info(f"Number of validation samples: {len(val_dataset)}")
    logging.info(f"Number of test samples: {len(test_dataset)}")
    
       # example of dataset
    logging.debug(train_dataset[0])
    logging.debug(train_dataset[0].x.dtype)
    logging.debug(train_dataset[0].edge_index.dtype)
    logging.debug(train_dataset[0].y.dtype)
    
    return train_dataset, val_dataset, test_dataset

def _get_node_classification_loaders(train_data, val_data, test_data, batch_size=32):
    cluster_train_data = ClusterData(train_data, num_parts=FLAGS.num_train_parts, recursive=False, log=False)
    train_loader = ClusterLoader(cluster_train_data, batch_size=batch_size, shuffle=True)

    if val_data.num_nodes == 0:
        val_loader = None
        test_loader = None
        return train_loader, val_loader, test_loader
    
    total_num_nodes = 0
    for step, sub_data in enumerate(train_loader):
        print(f'Step {step + 1}:')
        print('=======')
        print(f'Number of nodes in the current batch: {sub_data.num_nodes}')
        print(sub_data)
        print()
        total_num_nodes += sub_data.num_nodes

    cluster_val_data = ClusterData(val_data, num_parts=FLAGS.num_val_parts, recursive=False, log=False)
    val_loader = ClusterLoader(cluster_val_data, batch_size=batch_size, shuffle=False)

    cluster_test_data = ClusterData(test_data, num_parts=FLAGS.num_test_parts, recursive=False, log=False)
    test_loader = ClusterLoader(cluster_test_data, batch_size=batch_size, shuffle=False)

    logging.info(f"Train: {len(train_loader)}, Val: {len(val_loader)}, Test: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader

def get_loaders(train_dataset, val_dataset, test_dataset, batch_size=32):
    if FLAGS.dataset in data_flags.NODE_CLASSIFICATION_DATASETS:
        return _get_node_classification_loaders(train_dataset, val_dataset, test_dataset, batch_size)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    logging.info(f"Train: {len(train_loader)}, Val: {len(val_loader)}, Test: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader