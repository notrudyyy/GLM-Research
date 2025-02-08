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

            csv_reader = reader(f, delimiter="\t")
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
        "labels": [0, 1, 2],
        "loader": None,
    },
    "CiteSeer": {
        "strings": ["a", "b", "c"],
        "labels": [0, 1, 2],
        "loader": None,
    },
    "PubMed": {
        "strings": ["a", "b", "c"],
        "labels": [0, 1, 2],
        "loader": None,
    },
    "Arxiv": {
        "strings": [
            "NA",
            "MM",
            "LO",
            "CY",
            "CR",
            "DC",
            "HC",
            "CE",
            "NI",
            "CC",
            "AI",
            "MA",
            "GL",
            "NE",
            "SC",
            "AR",
            "CV",
            "GR",
            "ET",
            "SY",
            "CG",
            "OH",
            "PL",
            "SE",
            "LG",
            "SD",
            "SI",
            "RO",
            "IT",
            "PF",
            "CL",
            "IR",
            "MS",
            "FL",
            "DS",
            "OS",
            "GT",
            "DB",
            "DL",
            "DM",
        ],
        "labels": [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            28,
            29,
            30,
            31,
            32,
            33,
            34,
            35,
            36,
            37,
            38,
            39,
        ],
        "loader": "ArxivLoader",
    },
}
