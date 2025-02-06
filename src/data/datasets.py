import os
from csv import reader

class MiscDataLoader:
    def __init__(self, dataset_root: str):
        pass

    def get_extra_info(self, node_id: int) -> dict:
        pass

class ArxivLoader(MiscDataLoader):
    def __init__(self, dataset_root: str):
        data_path = os.path.join(dataset_root, "arxiv", "titleabs.tsv")
        with open(data_path) as f:
            self.node_data = {}

            csv_reader = reader(f, delimiter='\t')
            for node_id, title, abstract in csv_reader:
                self.node_data[int(node_id)] = {
                    "<TITLE>": title,
                    "<ABSTRACT>": abstract,
                }
    
    def __call__(self, node_id: int) -> dict:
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
        "labels": [0,1,2],
        "loader": None,
    },
    "CiteSeer": {
        "strings": ["a", "b", "c"],
        "labels": [0,1,2],
        "loader": None,
    },
    "PubMed": {
        "strings": ["a", "b", "c"],
        "labels": [0,1,2],
        "loader": None,
    },
    "Arxiv": {
        "strings": ["a", "b", "c"],
        "labels": [0,1,2],
        "loader": ArxivLoader,
    },
}