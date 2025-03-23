from .cora import CoraDataset
from .pubmed import PubMedDataset

from .collators import NodeDataLoaderCollator

def get_dataset(dataset_name: str, root: str):
    mapper = {
        "cora": CoraDataset,
        "pubmed": PubMedDataset,
    }
    
    if dataset_name not in mapper:
        raise ValueError(f"Dataset '{dataset_name}' not found in mapper.")
    
    return mapper[dataset_name](root=root)