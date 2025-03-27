import os
import json
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from src.data.base import BaseDataset

class ExplaGraphsDataset(BaseDataset):
    def __init__(self, root: str, transform=None, force_reload: bool = False, preprocessor_llm: any = None):
        root = os.path.join('/scratch/akshit.sinha', root)
        self.prompt = ("Question: Do argument 1 and argument 2 support or counter each other? "
                       "Answer in one word in the form of 'support' or 'counter'.\n\nAnswer:")
        super().__init__(
            dataset_name="expla_graphs",
            root=root,
            transform=transform,
            force_reload=force_reload,
        )
        self.preprocessor_llm = preprocessor_llm
        self.graph_type = "Explanation Graph"
        
        # Load processed data list (will trigger process() if not already done)
        self.load(self.processed_paths[0])

    @property
    def processed_file_names(self) -> list:
        # We save the processed in-memory list of examples.
        return ["data_list.pt"]

    def process(self):
        # Define the raw data folder
        raw_path = os.path.join(self.root, "expla_graphs_raw")
        assert os.path.exists(raw_path), f"Raw data not found at {raw_path}"

        # Load the text file (train_dev.tsv) containing the arguments and labels
        text_path = os.path.join(raw_path, "train_dev.tsv")
        text_df = pd.read_csv(text_path, sep='\t')

        data_list = []
        # Process each sample in the dataset
        for index, row in text_df.iterrows():
            # Load the pre-saved graph for the current example
            graph_path = os.path.join(raw_path, "graphs", f"{index}.pt")
            graph = torch.load(graph_path)
            
            # Compose the LLM question using the provided prompt and arguments
            question = f"Argument 1: {row['arg1']}\nArgument 2: {row['arg2']}\n{self.prompt}"
            
            # Read nodes and edges CSV files and create a combined description string
            nodes_path = os.path.join(raw_path, "nodes", f"{index}.csv")
            edges_path = os.path.join(raw_path, "edges", f"{index}.csv")
            nodes = pd.read_csv(nodes_path)
            edges = pd.read_csv(edges_path)
            desc = nodes.to_csv(index=False) + "\n" + edges.to_csv(index=False)
            
            
            # Create a Data object that contains all the necessary information for the example
            data_item = Data(
                id=index,
                label=row['label'],
                context=desc,
                x=graph.x,
                edge_index=graph.edge_index,
                edge_attr=graph.edge_attr,
                num_nodes=graph.num_nodes,
                question=question,
            )
            data_list.append(data_item)

        # Save the processed data list to disk
        print(f"Saving {len(data_list)} examples to {self.processed_paths[0]}")
        self.save(data_list, self.processed_paths[0])

    def split(self, seed: int, split_ratio: list = [0.6, 0.2, 0.2]):
        """
        Splits the dataset indices into training, validation, and test sets.
        """
        num_samples = len(self._data_list)
        rng = np.random.RandomState(seed)
        indices = rng.permutation(num_samples)
        train_split = int(num_samples * split_ratio[0])
        val_split = int(num_samples * (split_ratio[0] + split_ratio[1]))
        train_indices = indices[:train_split].tolist()
        val_indices = indices[train_split:val_split].tolist()
        test_indices = indices[val_split:].tolist()
        return {"train": train_indices, "val": val_indices, "test": test_indices}

# Example usage
if __name__ == "__main__":
    # Set the root folder where 'expla_graphs_raw' is located.
    dataset = ExplaGraphsDataset(root="datasets", force_reload=True)
    
    # Print a sample prompt and data entry
    print(dataset.prompt)
    sample_data = dataset.get(0)
    for key, value in sample_data.items():
        print(f"{key}: {value}")
    
    # Get and print the split indices
    split_ids = dataset.split(seed=42)
    for split, indices in split_ids.items():
        print(f"# {split}: {len(indices)}")