import os
import torch

torch.set_float32_matmul_precision('high')

import numpy as np
from new_new_pipeline.models import GLMLite, GLMLiteLightningModule
from new_new_pipeline.datasets import CoraDataset, CoraDatasetCollator
from torch_geometric.loader import DataLoader
import pytorch_lightning as pl
from torch_geometric.nn.nlp.llm import LLM

def main(_):
    # Set the root directory where your raw and processed data are (update as needed)
    root = "datasets"

    # For a fresh run, force reload the dataset
    try:
        dataset = CoraDataset(root=root)
    except AssertionError as error:
        print("Error during processing:", error)
        print("Make sure that the raw data exists at the expected location:")
        print(os.path.join(root, "cora_raw"))
        return

    # Check that the processed files exist
    graph_file = dataset.processed_paths[0]
    data_list_file = dataset.processed_paths[1]
    if os.path.exists(graph_file) and os.path.exists(data_list_file):
        print("Processing successful.")
    else:
        print("Processing failed: Processed files not found.")
        return

    print(dataset)

    # Print some information from the processed graph data and the first sample in the data list
    print("Graph data summary:")
    print(" - Number of nodes:", dataset.graph_data.num_nodes)
    print(" - Number of edges:", dataset.graph_data.edge_index.shape[1])

    try:
        first_sample = dataset[0]
        print("\nFirst data sample from data list:")
        print(" - id:", first_sample.id)
        print(" - question:", first_sample.question)
        print(" - label:", first_sample.label)
        print(" - context:", first_sample.context)
    except Exception as e:
        print("Error accessing data list items:", e)
        
    # create train, val, test split
    train_ratio = 0.6
    val_ratio = 0.2
    test_ratio = 1 - train_ratio - val_ratio
    
    num_samples = len(dataset)
    indices = np.random.permutation(num_samples)

    train_split = int(num_samples * train_ratio)
    val_split = int(num_samples * (train_ratio + val_ratio))

    train_indices = indices[:train_split]
    val_indices = indices[train_split:val_split]
    test_indices = indices[val_split:]
    
    train_dataset = [dataset[i] for i in train_indices]
    val_dataset = [dataset[i] for i in val_indices]
    test_dataset = [dataset[i] for i in test_indices]
    
    print("\nSplit dataset sizes:")
    print(" - Train dataset:", len(train_dataset))
    print(" - Validation dataset:", len(val_dataset))
    print(" - Test dataset:", len(test_dataset))
    
    # create data loaders
    batch_size = 2
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=CoraDatasetCollator(),
        num_workers=10,
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    print("\nData loaders created.")
    
    # Initialize the model
    llm = LLM(
        model_name="microsoft/Phi-3.5-mini-instruct",
        num_params=2,
    )
    glm = GLMLite(
        llm=llm,
        gnn_in_channels=dataset.graph_data.x.shape[1],
        gnn_hidden_channels=64,
        gnn_out_channels=len(dataset.graph_data.y.unique()),
        gnn_num_layers=1,
        projector_out_channels=llm.llm.config.hidden_size,
    )

    model = GLMLiteLightningModule(model=glm, lr=1e-3)

    # Freeze LLM parameters.
    for param in model.model.llm.parameters():
        param.requires_grad = False

    # Optionally freeze GNN parameters.
    # for param in model.gnn.parameters():
    #     param.requires_grad = False
    
    trainer = pl.Trainer(max_epochs=3, log_every_n_steps=1, accelerator="gpu", devices=1, strategy="fsdp")
    trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader)

main("hi")