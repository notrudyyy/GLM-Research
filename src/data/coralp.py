import os
from typing import Any, List, Dict, Tuple

import numpy as np
import torch
from torch_geometric.data.data import BaseData
from torch_geometric.data.dataset import Dataset
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid

from src.data.base import BaseDataset

class CoraLinkPredictionDataset(BaseDataset):
    def __init__(
        self,
        root: str,
        transform=None,
        force_reload: bool = False,
        preprocessor_llm: Any = None,
    ):
        super().__init__(
            dataset_name="cora_link_prediction",
            root=root,
            transform=transform,
            force_reload=force_reload,
        )
        
        self.type = "link_prediction"
        self.preprocessor_llm = preprocessor_llm
        
        # Load processed data
        self.load(self.processed_paths[1])
        self.graph_data = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def processed_file_names(self) -> List[str]:
        return ["graph_data.pt", "data_list.pt"]

    def process(self):
        # Check raw data exists
        raw_root = self.root.replace("cora_link_prediction", "cora")
        raw_path = os.path.join(raw_root, "cora_raw")
        assert os.path.exists(raw_path), f"Raw data not found at {raw_path}"
        
        # Load graph using Planetoid
        dataset = Planetoid(
            root=os.path.join(raw_root, "cora_pyg"),
            name="Cora",
            transform=self.transform,
        )
        graph: Dataset | BaseData = dataset[0]

        # Retrieve original paper IDs from the raw content file
        path = os.path.join(raw_root, "cora_raw", "cora.content")
        idx_features_labels = np.genfromtxt(path, dtype=np.dtype(str))
        original_ids = idx_features_labels[:, 0]  # paper IDs

        # Duplicate groups from original preprocessing
        duplicate_groups = [
            [137, 2144],
            [283, 1260],
            [366, 1127, 1995],
            [503, 574, 2348],
            [995, 1338, 2102, 2103],
            [709, 1897],
            [950, 1495],
            [1020, 2076],
            [1040, 1719, 1720],
            [1033, 1586],
            [1031, 2205],
        ]

        # Remove all but the first node from each duplicate group
        nodes_to_remove = [node for group in duplicate_groups for node in group[1:]]
        mask = torch.ones(graph.num_nodes, dtype=torch.bool)
        mask[nodes_to_remove] = False

        # Filter edges so that only those connecting kept nodes remain
        edge_mask = mask[graph.edge_index[0]] & mask[graph.edge_index[1]]
        graph.edge_index = graph.edge_index[:, edge_mask]

        # Create new indices mapping after removal
        new_indices = -torch.ones(graph.num_nodes, dtype=torch.long)
        new_indices[mask] = torch.arange(mask.sum())
        graph.edge_index = new_indices[graph.edge_index]

        # Update node features and other attributes based on the mask
        graph.x = graph.x[mask]
        graph.y = graph.y[mask]
        graph.train_mask = graph.train_mask[mask]
        graph.val_mask = graph.val_mask[mask]
        graph.test_mask = graph.test_mask[mask]
        graph.num_nodes = int(mask.sum())
        
        # Optionally, perform PCA if features exceed 500 dimensions
        if graph.x.shape[1] > 500:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=500)
            new_x = pca.fit_transform(graph.x)
            graph.x = torch.tensor(new_x).to(torch.float)
            
        # Save processed graph data
        torch.save(graph, self.processed_paths[0])

        # Build a mapping of new node index to original id and extraction text.
        # We follow the same order as in the original dataset processing.
        node_texts: List[Dict[str, str]] = []
        # Read extraction file mapping (id -> filename part)
        pid_filename = {}
        with open(os.path.join(raw_root, "cora_raw/mccallum/cora/papers")) as f:
            lines = f.readlines()
        for line in lines:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue
            pid = parts[0]
            fn_parts = parts[1].split(":", 1)
            if len(fn_parts) == 2:
                pid_filename[pid] = fn_parts[0] + "_" + fn_parts[1]
            else:
                pid_filename[pid] = fn_parts[0]
        
        # For every original id (in order), if the node is kept then extract title/abstract
        current_idx = 0
        for i in range(len(original_ids)):
            if not mask[i]:
                continue
            original_id = original_ids[i]
            title = "No available title"
            abstract = "No available abstract"
            if original_id in pid_filename:
                fn = pid_filename[original_id]
                extract_path = os.path.join(raw_root, "cora_raw", "mccallum", "cora", "extractions", fn)
                try:
                    with open(extract_path) as f:
                        lines = f.read().splitlines()
                        for line in lines:
                            if line.startswith("Title:"):
                                title = line[6:].strip()
                            elif line.startswith("Abstract:"):
                                abstract = line[9:].strip()
                except FileNotFoundError:
                    pass
            node_texts.append({"Title": title, "Abstract": abstract})
            current_idx += 1
        
        # Create link prediction examples
        # We form positive examples from existing edges and negative examples from randomly sampled node pairs.
        # For positive examples, we only consider each undirected edge once (i.e. i < j).
        pos_pairs: List[Tuple[int, int]] = []
        edge_index = graph.edge_index
        # Assuming graph.edge_index is a 2 x num_edges tensor.
        for u, v in edge_index.t().tolist():
            if u < v:
                pos_pairs.append((u, v))
        
        # Build a set for quick lookup of positive pairs (both directions)
        pos_set = set(pos_pairs)
        pos_set |= {(v, u) for u, v in pos_pairs}

        num_pos = len(pos_pairs)
        neg_pairs: List[Tuple[int, int]] = []
        num_nodes = graph.num_nodes
        rng = np.random.RandomState(seed=42)
        # Generate as many negative examples as positive examples
        while len(neg_pairs) < num_pos:
            u = int(rng.randint(0, num_nodes))
            v = int(rng.randint(0, num_nodes))
            if u == v:
                continue
            if (u, v) in pos_set or (v, u) in pos_set:
                continue
            # Avoid duplicate negatives
            if (u, v) in neg_pairs or (v, u) in neg_pairs:
                continue
            neg_pairs.append((u, v))

        # Define the question for link prediction.
        QUESTION = ("Answer the following question: Does there exist a citation relation between the two papers? Please answer 'yes' or 'no'. Answer: ")

        data_list = []
        # Process positive examples
        for u, v in pos_pairs:
            context = {
                "Title_1": node_texts[u]["Title"],
                "Abstract_1": node_texts[u]["Abstract"],
                "Title_2": node_texts[v]["Title"],
                "Abstract_2": node_texts[v]["Abstract"],
            }
            # Retrieve the embeddings from the graph features
            embedding1 = graph.x[u]
            embedding2 = graph.x[v]
            data_list.append(
                Data(
                    id=f"{u}_{v}",
                    question=QUESTION,
                    context=context,
                    label="yes",
                    node_id=(u, v)
                )
            )
        # Process negative examples
        for u, v in neg_pairs:
            context = {
                "Title_1": node_texts[u]["Title"],
                "Abstract_1": node_texts[u]["Abstract"],
                "Title_2": node_texts[v]["Title"],
                "Abstract_2": node_texts[v]["Abstract"],
            }
            embedding1 = graph.x[u]
            embedding2 = graph.x[v]
            data_list.append(
                Data(
                    id=f"{u}_{v}",
                    question=QUESTION,
                    context=context,
                    label="no",
                    node_id=(u, v)
                )
            )
        
        # Save the link prediction data list
        self.save(data_list, self.processed_paths[1])
        
    def split(self, seed, split_ratio: List[float] = [0.6, 0.2, 0.2]):
        num_samples = len(self)
        indices = np.random.RandomState(seed).permutation(num_samples)

        train_split = int(num_samples * split_ratio[0])
        val_split = int(num_samples * (split_ratio[0] + split_ratio[1]))

        train_indices = indices[:train_split]
        val_indices = indices[train_split:val_split]
        test_indices = indices[val_split:]

        return {
            "train": train_indices,
            "val": val_indices,
            "test": test_indices,
        }
    
    def get(self, idx):
        # Get the base data object and add full graph data for reference.
        data = super().get(idx)
        data.x = self.graph_data.x
        data.edge_index = self.graph_data.edge_index
        data.y = self.graph_data.y
        return data
