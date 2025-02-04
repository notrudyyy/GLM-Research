import torch
import torch.nn.functional as F

from torch_geometric.nn import global_mean_pool, GATv2Conv
from absl import flags

from src.flags import model_flags

FLAGS = flags.FLAGS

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
        self.task_level = FLAGS.task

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
        return x
    