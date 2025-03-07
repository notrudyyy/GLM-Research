import os
import torch
import pickle
import torch.nn.functional as F

from typing import Literal, Callable
from torch_geometric import seed_everything
from sklearn.metrics import accuracy_score, roc_auc_score
from torch_geometric.nn import global_mean_pool, GATv2Conv
from torch_geometric.data import Data

class GNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_heads, task_level: Literal["node", "graph"], tok_per_node: bool):
        super(GNN, self).__init__()
        self.conv1 = GATv2Conv(input_dim, hidden_dim, heads=num_heads, edge_dim=3)
        self.conv2 = GATv2Conv(
            hidden_dim * num_heads, hidden_dim, heads=num_heads, edge_dim=3
        )
        self.conv3 = GATv2Conv(
            hidden_dim * num_heads, hidden_dim, heads=num_heads, edge_dim=3
        )
        self.fc = torch.nn.Linear(hidden_dim * num_heads, output_dim)
        self.task_level = task_level
        self.tok_per_node = tok_per_node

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
            if self.task_level == "graph":
                x = global_mean_pool(x, batch)
            
            return x, attention_weights

        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv2(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv3(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        if self.task_level == "graph":
            x = global_mean_pool(x, batch)
        x = self.fc(x)
        return x

    def hidden_state(self, data):
        """
        Returns the hidden states of the model, which is the output of the last GAT layer.
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv2(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv3(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        if self.task_level == "graph" and not self.tok_per_node:
            x = global_mean_pool(x, batch)
        return x

def eval_criteria(y_true, y_pred, task_level):
    if task_level == "node":
        return {"metric": "accuracy", "score": accuracy_score(y_true, y_pred)}
    elif task_level == "graph":
        return {"metric": "roc_auc", "score": roc_auc_score(y_true, y_pred)}
    else:
        raise ValueError(f"Task {task_level} not recognized.")

def _one_step_train(model, train_loader, optimizer, device):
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

def evaluate_gnn(model, loader, task_level, device):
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

    score = eval_criteria(labels, preds, task_level)
    return score

def train_gat_classification(
    seed: int,
    dataset: dict,
    in_dim: int,
    h_dim: int,
    out_dim: int,
    n_epochs: int,
    lr: float,
    n_heads: int = 4,
    models_root: str = "../../models/",
    gpu: int = 0,
    tok_per_node: bool = True
) -> None:
    """
    :param tok_per_node: Whether to generate a GNN token per node when task_level is "graph" (Default: `True`)
    """
    input_data = dataset.get("input_data", None)
    input_dataloaders = dataset.get("input_dataloaders", None)
    task_level = dataset["task_level"]
    dataset_name = dataset["dataset_name"]

    if gpu >= 0:
        device = torch.device('cuda:%d' % gpu)
    else:
        device = torch.device('cpu')
    
    model = GNN(
        input_dim=in_dim,
        hidden_dim=h_dim,
        output_dim=out_dim,
        num_heads=n_heads,
        task_level=task_level,
        tok_per_node=tok_per_node
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model_save_path = os.path.join(models_root, 'gat/')
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path)

    seed_everything(seed)

    if input_dataloaders:
        best_val_score = 0.0
        for epoch in range(1, n_epochs+1):
            loss = _one_step_train(model, input_dataloaders[0], optimizer, device)
            if epoch % 10 == 0:
                val_score = evaluate_gnn(model, input_dataloaders[1], task_level, device)
                print(f"Epoch {epoch:02d}: Loss = {loss:.4f}, {val_score['metric']} = {val_score['score']:.4f}")
                if val_score['score'] > best_val_score:
                    best_val_score = val_score['score']
                    print(f"Best {val_score['metric']} so far. Saving model...")
                    # save the model
                    torch.save(model.state_dict(), os.path.join(model_save_path, f"GAT_{dataset_name}_seed_{seed}.pth"))
        
        print("Training complete.")
        # load the best model
        model.load_state_dict(torch.load(os.path.join(model_save_path, f"GAT_{dataset_name}_seed_{seed}.pth")), weights_only=True)
        # evaluate the model
        test_score = evaluate_gnn(model, input_dataloaders[2], task_level, device)
        print(f"Final {test_score['metric']}: {test_score['score']}")
    else:
        criterion = torch.nn.CrossEntropyLoss()

        input_data = input_data.to(device)

        def train():
            model.train()
            optimizer.zero_grad()  # Clear gradients.
            out = model(input_data)  # Perform a single forward pass.
            loss = criterion(out[input_data.train_mask], input_data.y[input_data.train_mask])  # Compute the loss solely based on the training nodes.
            loss.backward()  # Derive gradients.
            optimizer.step()  # Update parameters based on gradients.
            return loss

        def test(mask):
            model.eval()
            out = model(input_data)
            pred = out.argmax(dim=1)  # Use the class with highest probability.
            correct = pred[mask] == input_data.y[mask]  # Check against ground-truth labels.
            acc = int(correct.sum()) / int(mask.sum())  # Derive ratio of correct predictions.
            return acc

        best_val_acc = 0.0
        for epoch in range(1, n_epochs+1):
            loss = train()
            val_acc = test(input_data.val_mask)
            print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Val: {val_acc:.4f}')
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                print("Best validation acc so far. Saving model...")
                # save the model
                torch.save(
                    model.state_dict(),
                    os.path.join(model_save_path, f"GAT_{dataset_name}_seed_{seed}.pth")
                )
        
        def test(mask):
            model.eval()
            out = model(input_data)
            pred = out.argmax(dim=1)
            if task_level == "node":
                return {"metric": "accuracy", "score": accuracy_score(input_data.y[mask].numpy(force=True), pred[mask].numpy(force=True))}
            elif task_level == "graph":
                return {"metric": "roc_auc", "score": roc_auc_score(input_data.y[mask].numpy(force=True), pred[mask].numpy(force=True))}

        # load the best model
        model.load_state_dict(torch.load(os.path.join(model_save_path, f"GAT_{dataset_name}_seed_{seed}.pth"), weights_only=True))
        # evaluate the model
        test_score = test(input_data.test_mask)
        print(f"Final {test_score['metric']}: {test_score['score']}")
    
    with open(os.path.join(model_save_path, f"GAT_{dataset_name}_seed_{seed}_model_params.pkl"), "wb") as f:
        params = {
            "input_dim": in_dim,
            "hidden_dim": h_dim,
            "output_dim": out_dim,
            "num_heads": n_heads,
            "task_level": task_level,
            "tok_per_node": tok_per_node,
        }
        
        pickle.dump(params, f)

def load_gat_classification(
    seed: int,
    dataset: dict,
    models_root: str = "../../models/",
    gpu: int = 0,
) -> Callable[[Data, int], torch.Tensor]:
    dataset_name = dataset["dataset_name"]

    model_save_path = os.path.join(models_root, 'gat/')

    with open(os.path.join(model_save_path, f"GAT_{dataset_name}_seed_{seed}_model_params.pkl"), "rb") as f:
        params = pickle.load(f)
    
    if gpu >= 0:
        device = torch.device('cuda:%d' % gpu)
    else:
        device = torch.device('cpu')
    
    model = GNN(**params).to(device)

    model.load_state_dict(torch.load(os.path.join(model_save_path, f"GAT_{dataset_name}_seed_{seed}.pth"), weights_only=True))

    def get_embed(data: Data, instance_id: int):
        model.eval()
        out = model(data)
        if model.task_level == "graph":
            return out
        return out[instance_id]
    
    return get_embed