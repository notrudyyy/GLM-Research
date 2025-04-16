import os
import numpy as np
import torch
from torch_geometric.data import Data
from src.data.base import BaseDataset
import json
import pickle

class PubMedDataset(BaseDataset):
    def __init__(self, root: str, transform=None, force_reload: bool = False, preprocessor_llm: any = None):
        super().__init__(
            dataset_name="pubmed",
            root=root,
            transform=transform,
            force_reload=force_reload,
        )
        self.type = "node"
        self.preprocessor_llm = preprocessor_llm

        # load processed data list and graph data
        self.load(self.processed_paths[1])
        self.graph_data = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def processed_file_names(self) -> list:
        return ["graph_data.pt", "data_list.pt"]

    def process(self):
        # Ensure the raw folder exists
        raw_path = os.path.join(self.root, "pubmed_raw")
        assert os.path.exists(raw_path), f"Raw data not found at {raw_path}"

        # File paths for node and edge files
        node_file_path = os.path.join(raw_path, "data", "Pubmed-Diabetes.NODE.paper.tab")
        edge_file_path = os.path.join(raw_path, "data", "Pubmed-Diabetes.DIRECTED.cites.tab")

        # These numbers are known for the dataset
        n_nodes = 19717  
        n_features = 500  
        data_X = np.zeros((n_nodes, n_features), dtype="float32")
        data_Y = [None] * n_nodes
        data_pubid = [None] * n_nodes
        data_edges = []
        paper_to_index = {}
        feature_to_index = {}
        
        # Parse nodes
        with open(node_file_path, "r") as f:
            # Skip header lines
            f.readline()
            f.readline()
            k = 0
            for i, line in enumerate(f.readlines()):
                items = line.strip().split('\t')
                paper_id = items[0]
                data_pubid[i] = paper_id
                paper_to_index[paper_id] = i

                # Labels in raw data are 1,2,3; convert to 0,1,2
                label = int(items[1].split('=')[-1]) - 1  
                data_Y[i] = label

                features = items[2:-1]
                for feature in features:
                    parts = feature.split('=')
                    fname = parts[0]
                    fvalue = float(parts[1])
                    if fname not in feature_to_index:
                        feature_to_index[fname] = k
                        k += 1
                    data_X[i, feature_to_index[fname]] = fvalue

        # Parse edges (build undirected graph)
        with open(edge_file_path, "r") as f:
            f.readline()
            f.readline()
            for line in f.readlines():
                items = line.strip().split('\t')
                tail = items[1].split(':')[-1]
                head = items[3].split(':')[-1]
                if tail in paper_to_index and head in paper_to_index:
                    idx_tail = paper_to_index[tail]
                    idx_head = paper_to_index[head]
                    # add both directions for an undirected graph if not self-loop
                    if tail != head:
                        data_edges.append((idx_head, idx_tail))
                        data_edges.append((idx_tail, idx_head))

        # Create the graph Data object
        graph = Data()
        graph.x = torch.tensor(data_X)
        graph.y = torch.tensor(data_Y)
        if len(data_edges) > 0:
            edge_index = torch.tensor(data_edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        graph.edge_index = edge_index
        graph.num_nodes = n_nodes
        
        # pca features to 500 if greater
        if graph.x.shape[1] > 500:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=500)
            new_x = pca.fit_transform(graph.x)
            graph.x = torch.tensor(new_x).to(torch.float)

        # Save the processed graph data
        torch.save(graph, self.processed_paths[0])

        # Get raw text features from pubmed.json (assumed to be in pubmed_raw)
        pubmed_json_path = os.path.join(raw_path, "pubmed.json")
        if os.path.exists(pubmed_json_path):
            with open(pubmed_json_path, "r") as f:
                pubmed_entries = json.load(f)
            # Build mapping from PMID to text context using the list of entries
            pubmed_text = {}
            for entry in pubmed_entries:
                pmid = entry.get("PMID", "")
                title = entry.get("TI", "").strip()
                abstract = entry.get("AB", "").strip()
                pubmed_text[pmid] = {
                    "Title": title if title else "No available title",
                    "Abstract": abstract if abstract else "No available abstract"
                }
        else:
            pubmed_text = {}

        # Define class names (order corresponds to labels 0, 1, 2)
        class_names = [
            "Diabetes Mellitus Experimental",
            "Diabetes Mellitus Type 1",
            "Diabetes Mellitus Type 2"
        ]

        QUESTION = (
            "Answer the following question: Which category does this paper belong to? "
            "Please only output the most likely answer from the following categories directly and nothing else: " +
            ", ".join(class_names) + ".\nAnswer: "
        )

        # Build the data list (each element will be used for LLM prompting)
        data_list = []
        for i in range(n_nodes):
            pubid = data_pubid[i]
            context = pubmed_text.get(pubid, {"Title": "No available title", "Abstract": "No available abstract"})
            label = class_names[data_Y[i]] if data_Y[i] is not None else "None"
            data_list.append(
                Data(
                    id=pubid,
                    question=QUESTION,
                    context=context,
                    label=label,
                    node_id=i
                )
            )

        # Save the processed data list
        self.save(data_list, self.processed_paths[1])

    def split(self, seed: int, split_ratio: list = [0.6, 0.2, 0.2]):
        num_samples = len(self)
        indices = np.random.RandomState(seed).permutation(num_samples)
        train_split = int(num_samples * split_ratio[0])
        val_split = int(num_samples * (split_ratio[0] + split_ratio[1]))
        train_indices = indices[:train_split]
        val_indices = indices[train_split:val_split]
        test_indices = indices[val_split:]
        return {"train": train_indices, "val": val_indices, "test": test_indices}

    def get(self, idx: int):
        data = super().get(idx)
        data.x = self.graph_data.x
        data.edge_index = self.graph_data.edge_index
        data.y = self.graph_data.y
        return data
