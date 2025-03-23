from .evaluator import DatasetEvaluator
from .cora_evaluator import CoraEvaluator
from .pubmed_evaluator import PubMedEvaluator

def get_evaluator(dataset_name: str) -> DatasetEvaluator:
    mapper = {
        "cora": CoraEvaluator,
        "pubmed": PubMedEvaluator,
    }

    if dataset_name not in mapper:
        raise ValueError(f"Dataset '{dataset_name}' not found in mapper.")

    return mapper[dataset_name]()