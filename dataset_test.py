import os
import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.loader import DataLoader
from torch_geometric.datasets import Planetoid

# --- Dataset classes as defined ---


class BaseDataset(InMemoryDataset):
    def __init__(
        self,
        dataset_name: str,
        root: str,
        transform=None,
        force_reload: bool = False,
    ):
        self.dataset_name = dataset_name
        self.transform = transform
        super().__init__(os.path.join(root, dataset_name), force_reload=force_reload)

    def process(self):
        raise NotImplementedError


class CoraDataset(BaseDataset):
    def __init__(
        self,
        root: str,
        transform=None,
        force_reload: bool = False,
        preprocessor_llm: any = None,
    ):
        # Note: passing split to the parent is not used in BaseDataset,
        # but we include it for potential future use.
        super().__init__(
            dataset_name="cora",
            root=root,
            transform=transform,
            force_reload=force_reload,
        )

        self.preprocessor_llm = preprocessor_llm

        # Load processed data list and graph data.
        self.load(self.processed_paths[1])
        self.graph_data = torch.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        return ["graph_data.pt", "data_list.pt"]

    def process(self):
        # Ensure raw data is present
        raw_path = os.path.join(self.root, "cora_raw")
        assert os.path.exists(raw_path), f"Raw data not found at {raw_path}"

        # Load Planetoid dataset (which downloads/loads the Cora data)
        dataset = Planetoid(
            root=os.path.join(self.root, "cora_pyg"),
            name="Cora",
            transform=self.transform,
        )
        graph = dataset[0]

        # Get the original paper IDs from the raw content file
        content_path = os.path.join(self.root, "cora_raw", "cora.content")
        idx_features_labels = np.genfromtxt(content_path, dtype=np.dtype(str))
        original_ids = idx_features_labels[:, 0]

        # Duplicate groups as identified in the original preprocessing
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

        # Mark duplicate nodes (keep the first in each group)
        nodes_to_remove = [node for group in duplicate_groups for node in group[1:]]
        mask = torch.ones(graph.num_nodes, dtype=torch.bool)
        mask[nodes_to_remove] = False

        # Filter edges using the mask
        edge_mask = mask[graph.edge_index[0]] & mask[graph.edge_index[1]]
        graph.edge_index = graph.edge_index[:, edge_mask]

        # Create a new index mapping for remaining nodes
        new_indices = -torch.ones(graph.num_nodes, dtype=torch.long)
        new_indices[mask] = torch.arange(mask.sum())
        graph.edge_index = new_indices[graph.edge_index]

        # Update node features, labels, and masks accordingly
        graph.x = graph.x[mask]
        graph.y = graph.y[mask]
        graph.train_mask = graph.train_mask[mask]
        graph.val_mask = graph.val_mask[mask]
        graph.test_mask = graph.test_mask[mask]
        graph.num_nodes = mask.sum()

        # Save the processed graph data
        torch.save(graph, self.processed_paths[0])
        common_y = graph.y

        # Load raw text features from the papers file
        papers_path = os.path.join(self.root, "cora_raw", "mccallum", "cora", "papers")
        with open(papers_path, "r") as f:
            lines = f.readlines()

        pid_filename = {}
        for line in lines:
            parts = line.split("\t")
            pid = parts[0]
            fn_parts = parts[1].split(":", 1)
            pid_filename[pid] = (
                fn_parts[0] + "_" + fn_parts[1] if len(fn_parts) == 2 else fn_parts[0]
            )

        class_names = [
            "theory",
            "reinforcement learning",
            "genetic algorithms",
            "neural networks",
            "probabilistic methods",
            "case based",
            "rule learning",
        ]

        data_list = []
        QUESTION = (
            "Answer the following question: Which subcategory does this paper belong to? "
            "Please only output the most likely answer from the following subcategories and nothing else: "
            "theory, reinforcement learning, genetic algorithms, neural networks, probabilistic methods, case based, rule learning.\nAnswer: "
        )

        current_idx = 0
        for i in range(len(original_ids)):
            if not mask[i]:
                continue

            original_id = original_ids[i]
            try:
                if original_id in pid_filename:
                    fn = pid_filename[original_id]
                    extraction_path = os.path.join(
                        self.root, "cora_raw", "mccallum", "cora", "extractions", fn
                    )
                    with open(extraction_path, "r") as f:
                        lines = f.read().splitlines()
                        title = ""
                        abstract = ""
                        for line in lines:
                            if "Title:" in line:
                                title = line[7:]
                            if "Abstract:" in line:
                                abstract = line[10:]
                        context = {"Title": title, "Abstract": abstract}
                        data_list.append(
                            Data(
                                id=original_id,
                                question=QUESTION,
                                context=context,
                                label=class_names[common_y[current_idx].item()],
                            )
                        )
                else:
                    data_list.append(
                        Data(
                            id=original_id,
                            question=QUESTION,
                            context={
                                "Title": "No available title",
                                "Abstract": "No available abstract",
                            },
                            label=class_names[common_y[current_idx].item()],
                        )
                    )
                current_idx += 1
            except FileNotFoundError:
                data_list.append(
                    Data(
                        id=original_id,
                        question=QUESTION,
                        context={
                            "Title": "No available title",
                            "Abstract": "No available abstract",
                        },
                        label=class_names[common_y[current_idx].item()],
                    )
                )
                current_idx += 1

        # Save the data list containing text features and labels
        self.save(data_list, self.processed_paths[1])


# --- Self-contained test script ---


def main():
    # Set the root directory where your raw and processed data are (update as needed)
    root = "datasets"

    # For a fresh run, force reload the dataset
    try:
        dataset = CoraDataset(root=root, force_reload=True)
    except AssertionError as error:
        print("Error during processing:", error)
        print("Make sure that the raw data exists at the expected location:")
        print(os.path.join(root, "cora_raw"))
        return

    # Check that the processed files exist
    graph_file = dataset.processed_paths[0]
    data_list_file = dataset.processed_paths[1]
    if os.path.exists(graph_file) and os.path.exists(data_list_file):
        print("Processing successful.")
    else:
        print("Processing failed: Processed files not found.")
        return

    print(dataset)

    # Print some information from the processed graph data and the first sample in the data list
    print("Graph data summary:")
    print(" - Number of nodes:", dataset.graph_data.num_nodes)
    print(" - Number of edges:", dataset.graph_data.edge_index.shape[1])

    try:
        first_sample = dataset[0]
        print("\nFirst data sample from data list:")
        print(" - id:", first_sample.id)
        print(" - question:", first_sample.question)
        print(" - label:", first_sample.label)
        print(" - context:", first_sample.context)
    except Exception as e:
        print("Error accessing data list items:", e)
        
    # create train, val, test split
    train_ratio = 0.6
    val_ratio = 0.2
    test_ratio = 1 - train_ratio - val_ratio
    
    num_samples = len(dataset)
    indices = np.random.permutation(num_samples)

    train_split = int(num_samples * train_ratio)
    val_split = int(num_samples * (train_ratio + val_ratio))

    train_indices = indices[:train_split]
    val_indices = indices[train_split:val_split]
    test_indices = indices[val_split:]
    
    train_dataset = [dataset[i] for i in train_indices]
    val_dataset = [dataset[i] for i in val_indices]
    test_dataset = [dataset[i] for i in test_indices]
    
    print("\nSplit dataset sizes:")
    print(" - Train dataset:", len(train_dataset))
    print(" - Validation dataset:", len(val_dataset))
    print(" - Test dataset:", len(test_dataset))
    
    # create data loaders
    batch_size = 4
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print("\nData loaders created.")
    
    # Example: Iterate over the first batch of the train loader
    for batch in train_loader:
        print("\nFirst batch from train loader:")
        print(" - Batch size:", len(batch))
        print(" - Sample IDs:", batch.id)
        print(" - Sample questions:", batch.question)
        print(" - Sample context:", batch.context)
        print(" - Sample labels:", batch.label)
        break

if __name__ == "__main__":
    main()
