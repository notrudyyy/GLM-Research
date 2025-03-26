#!/usr/bin/env python
import torch
import torch.nn as nn
from torch_geometric.data import DataLoader

from absl import app, flags, logging

# Import the model from a dummy path (change the path accordingly)
from src.pretrain.base_trainer import GNNTrainer
from src.pretrain import get_trainer
from src.data import get_dataset

# ABSL flags for hyperparameters and configuration
flags.DEFINE_string("method", "glm-lite", "Method to use for training")
flags.DEFINE_string(
    "dataset",
    "cora",
    "Dataset name. Use 'cora' for node classification or e.g., 'mutag' for graph classification",
)
flags.DEFINE_string(
    "target_dataset", "pubmed", "Target dataset for zero-shot transfer evaluation."
)
flags.DEFINE_string(
    "llm_model_name", "microsoft/Phi-3.5-mini-instruct", "Name of the LLM model to use."
)
flags.DEFINE_string("save_dir", "models", "Directory to save the model checkpoints")
flags.DEFINE_integer("num_layers", 3, "Number of layers in the GNN")
flags.DEFINE_integer("hidden_dim", 500, "Hidden dimension for GAT layers")
flags.DEFINE_integer(
    "output_dim", 500, "Output dimension from the GAT before the classification head"
)
flags.DEFINE_integer("num_heads", 4, "Number of attention heads for GAT layers")
flags.DEFINE_float("lr", 0.001, "Learning rate")
flags.DEFINE_float("weight_decay", 5e-4, "Weight decay")
flags.DEFINE_integer("epochs", 150, "Number of training epochs")
flags.DEFINE_integer("batch_size", 32, "Batch size")
flags.DEFINE_integer("seed", 0, "Random seed")
flags.DEFINE_bool("inference_only", False, "Whether to only run inference")

FLAGS = flags.FLAGS

class Classifier(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super(Classifier, self).__init__()
        self.linear = nn.Linear(in_dim, num_classes)
    
    def forward(self, x):
        return self.linear(x)


def main(_argv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Using device: %s", device)

    # Load dataset
    # TODO: add a loading mechanism for different datasets
    dataset = get_dataset(dataset_name=FLAGS.dataset)(root="datasets")

    split = dataset.split(seed=FLAGS.seed)

    # For node classification, use the indices to create masks, while for graph classification, use the indices to create different datasets
    if dataset.type == "node_classification":
        # initialise masks
        train_mask = torch.zeros((dataset.graph_data.num_nodes,), dtype=torch.bool)
        test_mask = torch.zeros((dataset.graph_data.num_nodes,), dtype=torch.bool)
        val_mask = torch.zeros((dataset.graph_data.num_nodes,), dtype=torch.bool)

        # set the masks
        train_mask[split["train"]] = True
        test_mask[split["test"]] = True
        val_mask[split["val"]] = True

        dataset.train_mask = train_mask
        dataset.test_mask = test_mask
        dataset.val_mask = val_mask
        dataset.graph_data.train_mask = train_mask
        dataset.graph_data.test_mask = test_mask
        dataset.graph_data.val_mask = val_mask

        train_dataset = [dataset.graph_data]
        test_dataset = [dataset.graph_data]
        val_dataset = [dataset.graph_data]

    else:
        # graph classification
        train_dataset = dataset[split["train"]]
        test_dataset = dataset[split["test"]]
        val_dataset = dataset[split["val"]]

    train_loader = DataLoader(train_dataset, batch_size=FLAGS.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=FLAGS.batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=FLAGS.batch_size, shuffle=False)

    # Define the trainer
    # TODO: add more trainers

    trainer: GNNTrainer = get_trainer(FLAGS.method)(
        dataset=dataset,
        device=device,
        task_level=dataset.type,
        FLAGS=FLAGS,
    )

    # Train the model
    trainer.load()
    
        
    # test on source
    test_acc = trainer.evaluate(test_loader)
    logging.info(f"Source test accuracy: {test_acc}")
        
    # load the target dataset
    target_dataset = get_dataset(dataset_name=FLAGS.target_dataset)(root="datasets")
    target_split = target_dataset.split(seed=FLAGS.seed)
    
    train_mask = torch.zeros((target_dataset.graph_data.num_nodes,), dtype=torch.bool)
    train_mask[target_split["train"]] = True
    test_mask = torch.zeros((target_dataset.graph_data.num_nodes,), dtype=torch.bool)
    test_mask[target_split["test"]] = True
    
    target_train_dataset = [target_dataset.graph_data]
    target_test_dataset = [target_dataset.graph_data]
    target_train_loader = DataLoader(target_train_dataset, batch_size=FLAGS.batch_size, shuffle=True)
    target_test_loader = DataLoader(target_test_dataset, batch_size=FLAGS.batch_size, shuffle=False)

    # check if trainer has a classifier
    logging.info("Adding a classifier for transfer evaluation. This will replace the existing classifier, if any.")
    in_dim = FLAGS.output_dim if FLAGS.method == "glm-lite" else trainer.model.n_classes
    trainer.classifier = Classifier(in_dim=in_dim, num_classes=target_dataset.graph_data.y.max().item() + 1).to(device)
    print("new classifier added")
    print(trainer.classifier)
    
    # train the classifier for a few epochs to adapt to the target dataset

    # freeze the GNN
    for param in trainer.model.parameters():
        param.requires_grad = False
        
    optimizer = torch.optim.Adam(trainer.classifier.parameters(), lr=FLAGS.lr, weight_decay=FLAGS.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    
    for epoch in range(150):
        trainer.model.eval()
        trainer.classifier.train()
        total_loss = 0
        for data in target_train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            # For graph classification, use batch info; for node classification, pass None
            batch = data.batch if trainer.task_level == "graph_classification" and hasattr(data, "batch") else None
            x = trainer.model(data.x, data.edge_index, batch=batch, edge_attr=data.edge_attr if hasattr(data, "edge_attr") else None)
            logits = trainer.classifier(x)

            # mask if node classification
            if trainer.task_level == "node_classification":
                mask = train_mask
                logits = logits[mask]
                data.y = data.y[mask]

            loss = criterion(logits, data.y)
            loss.backward()
            optimizer.step()

            # For loss averaging, count by number of examples (nodes or graphs)
            if trainer.task_level == "graph_classification":
                total_loss += loss.item() * data.num_graphs
            else:
                total_loss += loss.item()

        total_loss = total_loss if trainer.task_level == "node_classification" else total_loss / len(target_test_loader)
        logging.info(f"Epoch: {epoch}, Loss: {total_loss}")
                                        
    # Evaluate the model
    test_acc = trainer.evaluate_transfer(target_test_loader)
    logging.info(f"Transfer test accuracy: {test_acc}")


if __name__ == "__main__":
    app.run(main)
