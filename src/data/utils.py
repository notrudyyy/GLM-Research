import torch
import numpy as np
from torch_geometric.data import Data, Dataset

def permute_graph_data(data: Data, seed: int = None) -> Data:
    """
    Given a PyG Data object representing a graph, permute the node indices based on a seed.
    
    The function:
      - Reorders node features (data.x) according to a random permutation.
      - If data.pos (or any other node attribute) exists, it reorders it similarly.
      - Updates data.edge_index so that the edge connectivity reflects the new node order.
      - Stores a permutation map (attribute 'permutation') in the returned Data object that maps
        original node indices to the new indices.
    
    Args:
        data (Data): A PyG Data object.
        seed (int, optional): Seed for random permutation. Defaults to None.
        
    Returns:
        Data: A new Data object with permuted node indices and a 'permutation' attribute.
    """
    # Determine the number of nodes.
    if hasattr(data, 'num_nodes') and data.num_nodes is not None:
        n_nodes = data.num_nodes
    elif hasattr(data, 'x') and data.x is not None:
        n_nodes = data.x.size(0)
    else:
        raise ValueError("The data object does not have 'num_nodes' or 'x' attribute.")
    
    # Create a local random generator with the given seed.
    rng = np.random.RandomState(seed)
    perm_np = rng.permutation(n_nodes)  # permutation to reorder node features
    perm = torch.from_numpy(perm_np).to(torch.long)
    
    # Compute the inverse permutation: if perm[i] == j then inv_perm[j] == i.
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(n_nodes)
    
    # Clone the data to avoid modifying the original.
    new_data = data.clone()
    
    # Permute node features if present.
    if hasattr(new_data, 'x') and new_data.x is not None:
        new_data.x = new_data.x[perm]
    
    # Permute node positions if present.
    if hasattr(new_data, 'pos') and new_data.pos is not None:
        new_data.pos = new_data.pos[perm]
    
    # (Optionally, permute other node-level attributes similarly if needed.)
    # For example:
    # if hasattr(new_data, 'node_labels') and new_data.node_labels is not None:
    #     new_data.node_labels = new_data.node_labels[perm]
    
    # Update edge indices.
    # The original edge_index uses original node indices.
    # After permutation, node i in the original data is now at position inv_perm[i].
    if hasattr(new_data, 'edge_index') and new_data.edge_index is not None:
        new_data.edge_index = inv_perm[new_data.edge_index]
    
    # Ensure num_nodes is correctly set.
    new_data.num_nodes = n_nodes
    
    # Store the permutation map (mapping from original node index -> new index)
    new_data.permutation = inv_perm
    
    return new_data

class PermutedDataset(Dataset):
    """
    A custom PyG Dataset that holds a list of Data objects.
    """
    def __init__(self, data_list, transform=None, pre_transform=None):
        """
        Args:
            data_list (list): List of PyG Data objects.
            transform (callable, optional): A function/transform that takes in a Data object and returns a transformed version.
            pre_transform (callable, optional): A function/transform that takes in a Data object and returns a transformed version.
        """
        # The root argument is not used since we are constructing the dataset from a list.
        super(PermutedDataset, self).__init__(None, transform, pre_transform)
        self.data_list = data_list

    def len(self):
        return len(self.data_list)

    def get(self, idx):
        return self.data_list[idx]

def permute_dataset(dataset, seed: int = None):
    """
    Given a dataset (an iterable of PyG Data objects), return a new dataset
    (a PyG Dataset) where each Data object has its node indices permuted according to the seed.
    Each Data object will have a 'permutation' attribute storing the permutation map.
    
    Args:
        dataset (iterable): A dataset of PyG Data objects.
        seed (int, optional): Seed for permutation.
        
    Returns:
        PermutedDataset: A new PyG Dataset with the permuted Data objects.
    """
    permuted_data_list = [permute_graph_data(data, seed) for data in dataset]
    return PermutedDataset(permuted_data_list)

# --------------------------
# Auxiliary functions for testing
# --------------------------

def create_dummy_dataset(num_graphs: int = 5, min_nodes: int = 4, max_nodes: int = 10):
    """
    Create a dummy dataset of PyG Data objects.
    
    For each graph:
      - The node features 'x' are a tensor of shape [num_nodes, 1] containing the original node indices.
      - The edge_index is created as a simple chain connecting nodes 0->1, 1->2, etc. (bidirectional)
    
    Args:
        num_graphs (int): Number of graphs in the dataset.
        min_nodes (int): Minimum number of nodes per graph.
        max_nodes (int): Maximum number of nodes per graph.
        
    Returns:
        PermutedDataset: A PyG Dataset containing the dummy Data objects.
    """
    data_list = []
    for i in range(num_graphs):
        # Random number of nodes for this graph.
        n_nodes = np.random.randint(min_nodes, max_nodes + 1)
        # Create node features: simply the node indices (for easy checking).
        x = torch.arange(n_nodes, dtype=torch.float).unsqueeze(1)
        
        # Create a simple chain graph edge_index: 0->1, 1->2, ... (bidirectional)
        if n_nodes > 1:
            row = torch.arange(n_nodes - 1)
            col = torch.arange(1, n_nodes)
            edge_index = torch.stack([torch.cat([row, col]), torch.cat([col, row])], dim=0)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        
        data = Data(x=x, edge_index=edge_index, num_nodes=n_nodes)
        data_list.append(data)
    
    # Return a PyG Dataset containing the dummy data.
    return PermutedDataset(data_list)

def test_permute_graph_data():
    """
    Test the permutation function on a single Data object.
    
    This function creates a dummy graph, applies the permutation, and checks:
      - That the node features in the permuted data are indeed a permutation of the original.
      - That the edge indices have been updated correctly.
      - That the stored permutation map correctly maps original indices to new indices.
    """
    # Create a simple dummy graph.
    n_nodes = 6
    x = torch.arange(n_nodes, dtype=torch.float).unsqueeze(1)  # Shape: [n_nodes, 1]
    
    # Create a chain graph (bidirectional).
    row = torch.arange(n_nodes - 1)
    col = torch.arange(1, n_nodes)
    edge_index = torch.stack([torch.cat([row, col]), torch.cat([col, row])], dim=0)
    data = Data(x=x, edge_index=edge_index, num_nodes=n_nodes)
    
    # Choose a seed and permute.
    seed = 42
    permuted_data = permute_graph_data(data, seed)
    
    # Check that permuted_data.x is a permutation of data.x.
    original_nodes = data.x.squeeze().tolist()
    permuted_nodes = permuted_data.x.squeeze().tolist()
    if sorted(original_nodes) != sorted(permuted_nodes):
        raise AssertionError("Permuted node features do not match original node values.")
    else:
        print("Node features permuted correctly.")
    
    # Recompute the permutation and inverse permutation.
    rng = np.random.RandomState(seed)
    perm_np = rng.permutation(n_nodes)
    perm = torch.from_numpy(perm_np).to(torch.long)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(n_nodes)
    
    # Check that the stored permutation map is the inverse permutation.
    if not torch.equal(permuted_data.permutation, inv_perm):
        raise AssertionError("Stored permutation map is not correct.")
    else:
        print("Permutation map stored correctly.")
    
    # For each edge in the original edge_index, the new edge index should be (inv_perm[u], inv_perm[v])
    expected_edge_index = inv_perm[data.edge_index]
    if not torch.equal(expected_edge_index, permuted_data.edge_index):
        raise AssertionError("Edge indices were not updated correctly.")
    else:
        print("Edge indices updated correctly.")

def test_permute_dataset():
    """
    Test the permute_dataset function on a dummy dataset.
    
    This function:
      - Creates a dummy dataset.
      - Permutes it using a fixed seed.
      - Checks for each graph that the node features have been permuted correctly and that
        a valid permutation map is stored.
    """
    seed = 123
    # Create a dummy dataset (a PyG Dataset) using the helper function.
    dataset = create_dummy_dataset(num_graphs=3, min_nodes=5, max_nodes=8)
    
    permuted_dataset = permute_dataset(dataset, seed)
    
    for idx in range(len(dataset)):
        orig_data = dataset.get(idx)
        perm_data = permuted_dataset.get(idx)
        orig_nodes = orig_data.x.squeeze().tolist()
        perm_nodes = perm_data.x.squeeze().tolist()
        if sorted(orig_nodes) != sorted(perm_nodes):
            raise AssertionError(f"Graph {idx}: Permuted node features do not match original.")
        # Check that the permutation attribute exists and is valid.
        if not hasattr(perm_data, 'permutation'):
            raise AssertionError(f"Graph {idx}: Permutation map not stored.")
        else:
            # Recompute the expected inverse permutation.
            n_nodes = orig_data.num_nodes
            rng = np.random.RandomState(seed)
            perm_np = rng.permutation(n_nodes)
            perm = torch.from_numpy(perm_np).to(torch.long)
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(n_nodes)
            if not torch.equal(perm_data.permutation, inv_perm):
                raise AssertionError(f"Graph {idx}: Stored permutation map is incorrect.")
            else:
                print(f"Graph {idx}: Permutation map verified.")
    
    print("All graphs in the dataset have been permuted correctly with valid permutation maps.")

# --------------------------
# Example usage:
# --------------------------

if __name__ == "__main__":
    print("Testing single graph permutation:")
    test_permute_graph_data()
    
    print("\nTesting dataset permutation:")
    test_permute_dataset()
