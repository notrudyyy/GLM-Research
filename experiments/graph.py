import torch
import torch.nn.functional as F
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool, GATv2Conv
from absl import app, flags, logging
from sklearn.metrics import roc_auc_score


# Define the GNN model
class GNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_heads=4):
        super(GNN, self).__init__()
        self.conv1 = GATv2Conv(input_dim, hidden_dim, heads=num_heads, edge_dim=3)
        self.conv2 = GATv2Conv(
            hidden_dim * num_heads, hidden_dim, heads=num_heads, edge_dim=3
        )
        self.conv3 = GATv2Conv(
            hidden_dim * num_heads, hidden_dim, heads=num_heads, edge_dim=3
        )

        self.fc = torch.nn.Linear(hidden_dim * num_heads, output_dim)

    def forward(self, data, return_attentions=False):
        attention_weights = []
        if return_attentions:
            x, edge_index, edge_attr, batch = (
                data.x,
                data.edge_index,
                data.edge_attr,
                data.batch,
            )
            x, att = self.conv1(
                x, edge_index, edge_attr=edge_attr, return_attention_weights=True
            )
            attention_weights.append(att)
            x = F.gelu(x)
            x, att = self.conv2(
                x, edge_index, edge_attr=edge_attr, return_attention_weights=True
            )
            attention_weights.append(att)
            x = F.gelu(x)
            x, att = self.conv3(
                x, edge_index, edge_attr=edge_attr, return_attention_weights=True
            )
            attention_weights.append(att)
            x = F.gelu(x)
            x = global_mean_pool(x, batch)
            
            return x, attention_weights

        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv2(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv3(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = global_mean_pool(x, batch)  # Global pooling over nodes
        x = self.fc(x)
        return x

    def hidden_state(self, data):
        """
        Returns the hidden state of the model, which is the output of the last GAT layer.
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv2(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv3(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = global_mean_pool(x, batch)
        return x


# Training function
def train(model, train_loader, optimizer, device):
    model.train()
    total_loss = 0
    for batch_idx, data in enumerate(train_loader):
        data = data.to(device)
        # convert x to float
        data.x = data.x.float()
        optimizer.zero_grad()
        out = model(data)
        # Check for batch size mismatch
        if out.shape[0] != data.y.shape[0]:
            print(f"Batch mismatch at batch {batch_idx}:")
            print(f"Output shape: {out.shape}, Target shape: {data.y.shape}")
            print(f"Data: {data}")
            break  # Stop training to debug further
        loss = F.cross_entropy(out, data.y.squeeze().long())
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


# Evaluation function
def evaluate(model, loader, device):
    model.eval()
    labels = []
    preds = []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            data.x = data.x.float()
            out = model(data)
            pred = out.argmax(dim=1)

            labels.append(data.y.squeeze().cpu())
            preds.append(pred.cpu())

    labels = torch.cat(labels, dim=0)
    preds = torch.cat(preds, dim=0)

    roc_auc = roc_auc_score(labels, preds)
    return roc_auc


# Main function
def main(_):
    # seed
    torch.manual_seed(0)

    # Load the BBBP dataset
    logging.info("Loading dataset...")
    path = FLAGS.dataset_root + "/" + FLAGS.dataset
    dataset = MoleculeNet(root=path, name=FLAGS.dataset)

    # check class distribution
    print(dataset.data.y.unique(return_counts=True))

    # Dataset splits
    logging.info("Splitting dataset...")

    # split the dataset into train, val, test
    indices = torch.randperm(len(dataset)).tolist()
    train_dataset = dataset[indices[: int(0.8 * len(dataset))]]
    val_dataset = dataset[indices[int(0.8 * len(dataset)) : int(0.9 * len(dataset))]]
    test_dataset = dataset[indices[int(0.9 * len(dataset)) :]]

    # example of dataset
    print(train_dataset[0])
    # print dtypes
    print(train_dataset[0].x.dtype)
    print(train_dataset[0].edge_index.dtype)
    print(train_dataset[0].y.dtype)

    train_loader = DataLoader(
        train_dataset, batch_size=FLAGS.batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(val_dataset, batch_size=FLAGS.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=FLAGS.batch_size, shuffle=False)

    # Setup device
    device = torch.device(
        "cuda" if FLAGS.use_cuda and torch.cuda.is_available() else "cpu"
    )
    logging.info(f"Using device: {device}")

    # Initialize model, optimizer
    logging.info("Initializing model and optimizer...")
    model = GNN(
        input_dim=dataset.num_node_features, hidden_dim=FLAGS.hidden_dim, output_dim=2
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=FLAGS.learning_rate)

    if FLAGS.infer:
        # Load the best model
        model.load_state_dict(torch.load(f"saved_models/gnn_{FLAGS.dataset}.pth"))
        test_acc = evaluate(model, test_loader, device)
        logging.info(f"Test AUC: {test_acc:.4f}")
        return

    # Training loop
    logging.info("Starting training...")
    best_val_auc = 0
    for epoch in range(1, FLAGS.num_epochs + 1):
        loss = train(model, train_loader, optimizer, device)
        if epoch % 10 == 0:
            val_acc = evaluate(model, val_loader, device)
            logging.info(
                f"Epoch {epoch:02d}: Loss = {loss:.4f}, Validation AUC = {val_acc:.4f}"
            )
            if val_acc > best_val_auc:
                best_val_auc = val_acc
                logging.info(f"Best validation AUC so far. Saving model...")
                # save the model
                torch.save(model.state_dict(), "models/gnn.pth")

    # load the best model
    model = GNN(
        input_dim=dataset.num_node_features, hidden_dim=FLAGS.hidden_dim, output_dim=2
    ).to(device)
    model.load_state_dict(torch.load("models/gnn.pth"))

    # Test the model
    test_acc = evaluate(model, test_loader, device)
    logging.info(f"Final Test AUC: {test_acc:.4f}")


if __name__ == "__main__":
    # Define command-line flags
    FLAGS = flags.FLAGS
    flags.DEFINE_string("dataset", "BBBP", "Name of the dataset to use.")
    flags.DEFINE_string(
        "dataset_root", f"/scratch/akshit.sinha", "Root directory for the dataset."
    )
    flags.DEFINE_integer("hidden_dim", 128, "Hidden dimension of the GNN model.")
    flags.DEFINE_float("learning_rate", 0.0001, "Learning rate for the optimizer.")
    flags.DEFINE_integer("batch_size", 32, "Batch size for training and evaluation.")
    flags.DEFINE_integer("num_epochs", 1000, "Number of training epochs.")
    flags.DEFINE_bool("use_cuda", True, "Use GPU if available.")
    flags.DEFINE_bool("infer", False, "Infer the model.")

    app.run(main)
