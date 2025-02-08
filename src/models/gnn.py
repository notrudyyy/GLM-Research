import torch
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, global_mean_pool

class GNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, conv_layer, num_heads=4, task_level="node", dropout=0.0, activation=F.gelu, edge_dim=3):
        super(GNN, self).__init__()
        self.task_level = task_level
        self.num_layers = num_layers
        self.convs = torch.nn.ModuleList()
        self.dropout = dropout
        self.activation = activation
        
        # First layer
        if conv_layer == GATv2Conv:
            self.convs.append(conv_layer(input_dim, hidden_dim, heads=num_heads, edge_dim=edge_dim))
        else:
            self.convs.append(conv_layer(input_dim, hidden_dim))
        
        # Hidden layers
        for _ in range(num_layers - 1):
            if conv_layer == GATv2Conv:
                self.convs.append(conv_layer(hidden_dim * num_heads, hidden_dim, heads=num_heads, edge_dim=edge_dim))
            else:
                self.convs.append(conv_layer(hidden_dim, hidden_dim))
        
        # Fully connected output layer
        self.fc = torch.nn.Linear(hidden_dim * (num_heads if conv_layer == GATv2Conv else 1), output_dim)
    
    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, getattr(data, 'edge_attr', None), data.batch
        for conv in self.convs:
            if edge_attr is None or conv.__class__ == GCNConv:
                x = conv(x, edge_index)
            else:
                x = conv(x, edge_index, edge_attr=edge_attr)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        if self.task_level == "graph":
            x = global_mean_pool(x, batch)
        
        x = self.fc(x)
        return x

    def hidden_state(self, data):
        """Returns the hidden states from the last GNN layer."""
        x, edge_index, edge_attr = data.x, data.edge_index, getattr(data, 'edge_attr', None)
        for conv in self.convs:
            if edge_attr is None or conv.__class__ == GCNConv:
                x = conv(x, edge_index)
            else:
                x = conv(x, edge_index, edge_attr=edge_attr)
            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        return [1], [x], data.y.flatten()

class GAT(GNN):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, num_heads=4, task_level="node", dropout=0.0, activation=F.gelu):
        super(GAT, self).__init__(
            input_dim, hidden_dim, output_dim, num_layers, GATv2Conv, num_heads, task_level, dropout, activation
        )

class GCN(GNN):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, task_level="node", dropout=0.0, activation=F.relu):
        super(GCN, self).__init__(
            input_dim, hidden_dim, output_dim, num_layers, GCNConv, num_heads=1, task_level=task_level, dropout=dropout, activation=activation
        )

def get_gnn_model(model_name, **kwargs):
    r"""
    Returns the GNN model specified by the model name.
    
    Args:
        model_name (str): Name of the GNN model.
        possible kwargs:
            input_dim (int): Dimension of the input features.
            hidden_dim (int): Dimension of the hidden layers.
            output_dim (int): Dimension of the output features.
            num_layers (int): Number of layers in the GNN.
            num_heads (int): Number of attention heads (only for GAT).
            task_level (str): Level of the task (node or graph).
            dropout (float): Dropout probability.
            activation (torch.nn.Module): Activation function.
    """
    models = {
        "GAT": GAT,
        "GCN": GCN,
    }
    if model_name not in models:
        raise ValueError(f"Unknown model name: {model_name}. Available models: {list(models.keys())}")
    return models[model_name](**kwargs)