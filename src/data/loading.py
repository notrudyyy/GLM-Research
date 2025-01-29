import json
import torch
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
import os

def load_dataset(name, root):
    dataset = MoleculeNet(
        root=os.path.join(root, name), name=name
    )
    
    return dataset

def load_question_dataset():
    with open("data/questions.json", "r") as f:
        return json.load(f)

def split_dataset(dataset, val_ratio=0.1, test_ratio=0.1):
    # split the dataset into train, val, test
    indices = torch.randperm(len(dataset)).tolist()
    train_dataset = dataset[indices[: int((1 - val_ratio - test_ratio) * len(dataset))]]
    val_dataset = dataset[indices[int((1 - val_ratio - test_ratio) * len(dataset)) : int((1 - test_ratio) * len(dataset))]]
    test_dataset = dataset[indices[int((1 - test_ratio) * len(dataset)) :]]
    
    return train_dataset, val_dataset, test_dataset

def get_loaders(train_dataset, val_dataset, test_dataset, batch_size=32):
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader