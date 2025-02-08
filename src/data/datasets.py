import os
from csv import reader
import torch
from torch_geometric.data import DataLoader
from torch_geometric.utils import k_hop_subgraph
from src.models.gnn import GNN


def find_node_id(id, node_ids):
    r"""
    Find the node id in the list of node ids.

    Args:
        id (int): The node id to find.
        node_ids (torch.Tensor): The list of node ids.

    Returns:
        int: The index of the node id in the list of node ids.
    """

    # binary search
    sorted_node_ids, indices = node_ids.sort()

    left = 0
    right = len(sorted_node_ids) - 1

    while left <= right:
        mid = (left + right) // 2

        if sorted_node_ids[mid] == id:
            return indices[mid].item()
        elif sorted_node_ids[mid] < id:
            left = mid + 1
        else:
            right = mid - 1

    return -1


class MiscDataLoader:
    def __init__(self, dataset_root: str):
        pass

    def get_extra_info(self, node_id: int) -> dict:
        pass


class ArxivLoader(MiscDataLoader):
    def __init__(self, dataset_root: str, gnn: GNN, gnn_data_loader, type="train"):
        data_path = os.path.join(dataset_root, "arxiv", "titleabs.tsv")
        self.gnn = gnn
        self.gnn_loader = gnn_data_loader # data loader for the GNN
        with open(data_path) as f:
            self.node_data = {}

            csv_reader = reader(f, delimiter="\t")
            for node_id, title, abstract in csv_reader:
                self.node_data[int(node_id)] = {
                    "<TITLE>": title,
                    "<ABSTRACT>": abstract,
                }
        
        self._preprocess_batches_for_nodes()
        
    def _preprocess_batches_for_nodes(self):
        self.batches = list(self.gnn_loader)  # Store batches for index-based access
        node_to_batch_idx = {}

        # Iterate over all batches and map node IDs to batch indices
        for idx, batch in enumerate(self.batches):
            node_ids = batch.node_id.tolist()  # Convert tensor to list for fast processing
            for node_id in node_ids:
                node_to_batch_idx[node_id] = idx  # Map node ID to batch index

        # Assign batch index to node_data using dictionary lookup
        for node_id in self.node_data.keys():
            self.node_data[node_id]["batch_idx"] = node_to_batch_idx.get(node_id, None)

    def get_batch_for_node(self, node_id: int):
        batch_idx = self.node_data.get(node_id, {}).get("batch_idx", None)
        if batch_idx is None:
            return None  # Node not found in any batch
        return self.batches[batch_idx]
    
    def get_k_hop_neighbours(self, node_id: int, k: int):
        batch = self.get_batch_for_node(node_id)
        if batch is None:
            return None  # Node not found in any batch
        
        # use torch geometric to get k-hop neighbours
        neighbour_ids, _, _, _ = k_hop_subgraph(node_id, k, batch.edge_index, relabel_nodes=False)
        
        return neighbour_ids

    def get_neighbour_representation(self, node_id: int, k: int):
        neighbours = self.get_k_hop_neighbours(node_id, k)
        batch = self.get_batch_for_node(node_id)
        
        # run the GNN on the batch, and get the node embeddings for the neighbours
        with torch.no_grad():
            node_embeddings = self.gnn(batch)
            neighbour_embeddings = node_embeddings[neighbours]
        
        # create a dict and return it
        neighbour_data = {}
        for idx, neighbour_id in enumerate(neighbours):
            neighbour_data[neighbour_id] = neighbour_embeddings[idx]
        
        self.node_data[node_id]["graph_representation"] = neighbour_data
            
    def __call__(self, node_id: int) -> dict:
        self.get_neighbour_representation(node_id, 1)
        return self.node_data[node_id]


MOLECULE_NET_DATASETS = {
    "BACE": {
        "strings": ["No", "Yes"],
        "labels": [0, 1],
        "loader": None,
    },
    "BBBP": {
        "strings": ["No", "Yes"],
        "labels": [0, 1],
        "loader": None,
    },
    "ClinTox": {
        "strings": ["No", "Yes"],
        "labels": [0, 1],
        "loader": None,
    },
    "HIV": {
        "strings": ["No", "Yes"],
        "labels": [0, 1],
        "loader": None,
    },
    "SIDER": {
        "strings": ["No", "Yes"],
        "labels": [0, 1],
        "loader": None,
    },
    "Tox21": {
        "strings": ["No", "Yes"],
        "labels": [0, 1],
        "loader": None,
    },
    "ToxCast": {
        "strings": ["No", "Yes"],
        "labels": [0, 1],
        "loader": None,
    },
}

NODE_CLASSIFICATION_DATASETS = {
    "Cora": {
        "strings": ["a", "b", "c"],
        "labels": [0, 1, 2],
        "loader": None,
    },
    "CiteSeer": {
        "strings": ["a", "b", "c"],
        "labels": [0, 1, 2],
        "loader": None,
    },
    "PubMed": {
        "strings": ["a", "b", "c"],
        "labels": [0, 1, 2],
        "loader": None,
    },
    "Arxiv": {
        "strings": [
            "NA",
            "MM",
            "LO",
            "CY",
            "CR",
            "DC",
            "HC",
            "CE",
            "NI",
            "CC",
            "AI",
            "MA",
            "GL",
            "NE",
            "SC",
            "AR",
            "CV",
            "GR",
            "ET",
            "SY",
            "CG",
            "OH",
            "PL",
            "SE",
            "LG",
            "SD",
            "SI",
            "RO",
            "IT",
            "PF",
            "CL",
            "IR",
            "MS",
            "FL",
            "DS",
            "OS",
            "GT",
            "DB",
            "DL",
            "DM",
        ],
        "labels": [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            28,
            29,
            30,
            31,
            32,
            33,
            34,
            35,
            36,
            37,
            38,
            39,
        ],
        "loader": "ArxivLoader",
    },
}
