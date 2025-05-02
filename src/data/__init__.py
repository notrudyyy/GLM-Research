from .cora import CoraDataset
from .pubmed import PubMedDataset
from .expla_graphs import ExplaGraphsDataset
from .web_qsp import WebQuestionsDataset, ComplexWebQuestionsDataset
from .coralp import CoraLinkPredictionDataset
from .computers import ComputersDataset
from .clegr import (
    CLEGRFactsDataset,
    CLEGRReasoningDataset,
    TinyCLEGRFactsDataset,
    LargeCLEGRFactsDataset,
    TinyCLEGRReasoningDataset,
    LargeCLEGRReasoningDataset,
)
from .history import HistoryDataset
from .photo import PhotoDataset
from .arxiv import ArxivDataset

from .collators import NodeDataLoaderCollator


def get_dataset(dataset_name: str):
    mapper = {
        "cora": CoraDataset,
        "arxiv": ArxivDataset,
        "pubmed": PubMedDataset,
        "expla_graphs": ExplaGraphsDataset,
        "cwq": ComplexWebQuestionsDataset,
        "web-qsp": WebQuestionsDataset,
        "cora-lp": CoraLinkPredictionDataset,
        "clegr-facts": CLEGRFactsDataset,
        "clegr-reasoning": CLEGRReasoningDataset,
        "computers": ComputersDataset,
        "history": HistoryDataset,
        "photo": PhotoDataset,
        "tiny-clegr-facts": TinyCLEGRFactsDataset,
        "tiny-clegr-reasoning": TinyCLEGRReasoningDataset,
        "large-clegr-facts": LargeCLEGRFactsDataset,
        "large-clegr-reasoning": LargeCLEGRReasoningDataset,
    }

    if dataset_name not in mapper:
        raise ValueError(f"Dataset '{dataset_name}' not found in mapper.")

    return mapper[dataset_name]
