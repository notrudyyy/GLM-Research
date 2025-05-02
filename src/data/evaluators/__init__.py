from .evaluator import DatasetEvaluator
from .cora_evaluator import CoraEvaluator
from .pubmed_evaluator import PubMedEvaluator
from .expla_evaluator import ExplaGraphsEvaluator
from .clegr_evaluator import CLEGREvaluator
from .computers_evaluator import ComputersEvaluator
from .history_evaluator import HistoryEvaluator
from .photo_evaluator import PhotoEvaluator
from .web_qsp_evaluator import WebQSPEvaluator
from .arxiv_evaluator import ArxivEvaluator

def get_evaluator(dataset_name: str) -> DatasetEvaluator:
    mapper = {
        "cora": CoraEvaluator,
        "arxiv": ArxivEvaluator,
        "pubmed": PubMedEvaluator,
        "expla_graphs": ExplaGraphsEvaluator,
        "clegr-facts": CLEGREvaluator,
        "clegr-reasoning": CLEGREvaluator,
        "computers": ComputersEvaluator,
        "history": HistoryEvaluator,
        "photo": PhotoEvaluator,
        "tiny-clegr-facts": CLEGREvaluator,
        "tiny-clegr-reasoning": CLEGREvaluator,
        "large-clegr-facts": CLEGREvaluator,
        "large-clegr-reasoning": CLEGREvaluator,
        "web-qsp": WebQSPEvaluator,
    }

    if dataset_name not in mapper:
        raise ValueError(f"Dataset '{dataset_name}' not found in mapper.")

    return mapper[dataset_name]()
