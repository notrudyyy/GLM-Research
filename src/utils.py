
import os
import random
from absl import flags
import numpy as np
import torch
import torch_geometric

from src.models.gnn import GNN
from src.flags import data_flags

FLAGS = flags.FLAGS


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  
    torch.cuda.manual_seed(seed)  
    torch.cuda.manual_seed_all(seed)  
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.enabled = True   
    torch.backends.cudnn.deterministic = True  
    torch.backends.cudnn.benchmark = False 
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    print(f'CUBLAS_WORKSPACE_CONFIG: {os.environ["CUBLAS_WORKSPACE_CONFIG"]}') # You can print it out to see if the value has been set successfully
    torch.use_deterministic_algorithms(True) 
    
def get_k_hop_neighbours(data, node_idx, k):
    r"""Get k-hop neighbours of each node in a graph using pyg k hop subgraph function.
    Args:
        data (torch_geometric.data.Data): The graph data object.
        node_idx (torch.Tensor): The node indices for which to compute the neighbours.
        k (int): The number of hops.
    Returns:
        torch.Tensor: The k-hop neighbour indices.
    """
    return torch_geometric.utils.k_hop_subgraph(node_idx, k, data.edge_index, relabel_nodes=True)

def get_graph_representations_for_nodes(model: GNN, data, node_idx):
    r"""Get the graph representations for the k-hop neighbours of each node in a graph.
    Args:
        model (torch.nn.Module): The model to use for the forward pass.
        data (torch_geometric.data.Data): The graph data object.
        node_idx (torch.Tensor): The node indices for which to compute the embeddings.
    Returns:
        torch.Tensor: The graph representations for nodes.
    """
    node_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    node_mask[node_idx] = True
    
    out = model.hidden_state(data)
    return out[node_mask]

def set_task_level(dataset_name):
    r"""Set the task level for the dataset.
    Args:
        dataset_name (str): The name of the dataset.
    Returns:
        str: The task level.
    """
    if dataset_name in FLAGS.NODE_CLASSIFICATION_DATASETS:
        return 'node'
    else:
        return 'graph'