import torch
from torch import nn
from torch.nn import functional as F
from src.pretrain.base_trainer import GNNTrainer
from src.models import GAT
from absl import logging

# Define a separate classification head (linear layer)
class Classifier(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super(Classifier, self).__init__()
        self.linear = nn.Linear(in_dim, num_classes)
    
    def forward(self, x):
        return self.linear(x)

class GLMLiteGNNTrainer(GNNTrainer):
    def __init__(
        self,
        dataset,
        device,
        task_level,
        FLAGS
    ):
        
        param_dict = {
            "num_layers": FLAGS.num_layers,
            "input_dim": dataset.num_node_features,
            "hidden_dim": FLAGS.hidden_dim,
            "output_dim": FLAGS.output_dim,
            "num_heads": FLAGS.num_heads,
            "task_level": task_level,
            "edge_dim": dataset.num_edge_features if hasattr(dataset, "num_edge_features") and dataset.num_edge_features > 0 else None
        }
        
        model = GAT(**param_dict).to(device)
        
        super().__init__(model, dataset, device, task_level, FLAGS, param_dict)
        
        self.classifier = Classifier(in_dim=FLAGS.output_dim, num_classes=dataset.graph_data.y.max().item() + 1).to(device)
        print(self.classifier)
        self.optimizer = torch.optim.Adam(
            list(self.model.parameters()) + list(self.classifier.parameters()),
            lr=FLAGS.lr,
            weight_decay=FLAGS.weight_decay,
        )
        self.criterion = torch.nn.CrossEntropyLoss()

    def _train_one_step(self, loader):
        self.model.train()
        self.classifier.train()
        total_loss = 0
        for data in loader:
            data = data.to(self.device)
            self.optimizer.zero_grad()
            # For graph classification, use batch info; for node classification, pass None
            batch = data.batch if self.task_level == "graph_classification" and hasattr(data, "batch") else None
            x = self.model(data.x, data.edge_index, batch=batch, edge_attr=data.edge_attr if hasattr(data, "edge_attr") else None)
            logits = self.classifier(x)
            
            # mask if node classification
            if self.task_level == "node_classification":
                mask = self.dataset.train_mask if hasattr(self.dataset, "train_mask") else None
                logits = logits[mask]
                data.y = data.y[mask]
                
            loss = F.cross_entropy(logits, data.y)
            loss.backward()
            self.optimizer.step()

            # For loss averaging, count by number of examples (nodes or graphs)
            if self.task_level == "graph_classification":
                total_loss += loss.item() * data.num_graphs
            else:
                total_loss += loss.item()
        
        return total_loss if self.task_level == "node_classification" else total_loss / len(loader)

    def evaluate(self, loader):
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
    
    def train(self, train_loader, eval_loader):
        best_val_acc = 0
        for epoch in range(1, self.FLAGS.epochs + 1):
            loss = self._train_one_step(train_loader)
            acc = self.evaluate(eval_loader)
            logging.info(f"Epoch {epoch:02d}, Loss: {loss:.4f}, Accuracy: {acc:.4f}")
            
            if acc > best_val_acc:
                best_val_acc = acc

                # TODO: add saving mechanism
                logging.info("Saving model...")
                self.save()
        
        # load the best model
        self.load()
        acc = self.evaluate(eval_loader)
        logging.info(f"FInal accuracy: {acc:.4f}")
        
    def load(self):
        super().load()
        # load the classifier
        self.classifier.load_state_dict(torch.load(self.model_path.replace("_model.pth", "_classifier.pth"), weights_only=False))
        
    def evaluate_transfer(self, loader=None):
        return self.evaluate(loader)