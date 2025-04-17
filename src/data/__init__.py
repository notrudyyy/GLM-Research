from .cora import CoraDataset
from .pubmed import PubMedDataset
from .expla_graphs import ExplaGraphsDataset
from .web_qsp import WebQSPDataset, CWQDataset
from .coralp import CoraLinkPredictionDataset
from .computers import ComputersDataset
from .clegr import CLEGRFactsDataset, CLEGRReasoningDataset

from .collators import NodeDataLoaderCollator

def get_dataset(dataset_name: str):
    mapper = {
        "cora": CoraDataset,
        "pubmed": PubMedDataset,
        "expla_graphs": ExplaGraphsDataset,
        "cwq": CWQDataset,
        "web_qsp": WebQSPDataset,
        "cora-lp": CoraLinkPredictionDataset,
        "clegr-facts": CLEGRFactsDataset,
        "clegr-reasoning": CLEGRReasoningDataset,
        "computers": ComputersDataset,
    }
    
    if dataset_name not in mapper:
        raise ValueError(f"Dataset '{dataset_name}' not found in mapper.")
    
    return mapper[dataset_name]