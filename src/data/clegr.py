import os
import pickle
from typing import Any

import torch
from torch_geometric.data import Data
from tqdm import tqdm
from torch_geometric.io import fs

from src.data.base import BaseDataset
from src.data.gqa.generate import generate_pyg_dataset, filter_question_forms
from src.data.gqa.args import get_args

from transformers import AutoTokenizer, AutoModel


class CLEGRFactsDataset(BaseDataset):
    def __init__(
        self,
        root: str,
        transform=None,
        force_reload: bool = False,
        size: str = "small",
    ):
        self.draw_dir = os.path.join(root, "clegr-facts", "drawings")
        prefix = size+"-" if size != "small" else ""
        self.size = size
        super().__init__(
            dataset_name=prefix + "clegr-facts",
            root=root,
            transform=transform,
            force_reload=force_reload,
        )
        self.type = "graph"
        # Load processed data

        # map dataset to cpu for start
        path = self.processed_paths[0]
        out = fs.torch_load(path, map_location="cpu")
        assert isinstance(out, tuple)
        assert len(out) == 2 or len(out) == 3
        if len(out) == 2:  # Backward compatibility.
            data, self.slices = out
        else:
            data, self.slices, data_cls = out

        if not isinstance(data, dict):  # Backward compatibility.
            self.data = data
        else:
            self.data = data_cls.from_dict(data)

    @property
    def processed_file_names(self) -> list[str]:
        return ["data_list.pt", "mappers.pkl"]

    def process(self):
        args = get_args()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_name = "bert-base-uncased"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

        # set to device
        self.model = self.model.to(self.device)

        setattr(args, "group", "FactBased")

        if self.size == "small":
            setattr(args, "small", True)
        elif self.size == "tiny":
            setattr(args, "tiny", True)
        elif self.size == "large":
            print("Using large dataset")

        forms_to_use = filter_question_forms(args)
        dataset, feature_mappers = generate_pyg_dataset(
            args=args, forms_to_use=forms_to_use, output_dir=self.draw_dir
        )

        print("Dataset loaded")
        print(len(dataset))
        print(dataset[0])

        data_list = []
        question_prefix = "Above is the representation of a synthetic subway network. All stations and lines are completely fictional. Keep in mind that the subway network is not real. All information necessary to answer the question is present in the above representation. The question is: "

        for data in tqdm(dataset):
            new_data = data.clone()
            node_features = self.embed_sentences(data.node_texts)
            edge_attr = self.embed_sentences(data.edge_texts)

            new_question = question_prefix + data.question
            new_data.question = new_question

            new_data.x = node_features
            new_data.edge_attr = edge_attr
            data_list.append(new_data)

        print("Data list created")

        # Save the dataset
        self.save(
            data_list,
            self.processed_paths[0],
        )
        # Save the mappers
        with open(self.processed_paths[1], "wb") as f:
            pickle.dump(feature_mappers, f)
        
    def split(self, seed, split_ratio = (0.6, 0.2, 0.2)):
        train_size = int(len(self) * split_ratio[0])
        val_size = int(len(self) * split_ratio[1])
        test_size = len(self) - train_size - val_size

        num_samples = len(self)

        # give first train_size samples to train, next val_size samples to val, and rest to test

        train_indices = list(range(0, train_size))
        val_indices = list(range(train_size, train_size + val_size))
        test_indices = list(range(train_size + val_size, num_samples))

        return {
            "train": train_indices,
            "val": val_indices,
            "test": test_indices,
        }

    def embed_sentences(self, sentences):
        inputs = self.tokenizer(
            sentences, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            last_hidden_state = (
                outputs.last_hidden_state
            )  # (batch_size, seq_len, hidden_size)

        # Mean pooling (ignoring padding)
        attention_mask = inputs["attention_mask"].unsqueeze(
            -1
        )  # (batch_size, seq_len, 1)
        masked_hidden = last_hidden_state * attention_mask
        sum_hidden = masked_hidden.sum(dim=1)
        lengths = attention_mask.sum(dim=1)  # (batch_size, 1)
        embedding = sum_hidden / lengths  # (batch_size, hidden_size)

        return embedding  # Tensor of shape (batch_size, hidden_size)


class CLEGRReasoningDataset(BaseDataset):
    def __init__(
        self,
        root: str,
        transform=None,
        force_reload: bool = False,
        size: str = "small",
    ):
        self.draw_dir = os.path.join(root, "clegr-reasoning", "drawings")
        prefix = size+"-" if size != "small" else ""
        self.size = size
        super().__init__(
            dataset_name=prefix + "clegr-reasoning",
            root=root,
            transform=transform,
            force_reload=force_reload,
        )
        self.type = "graph"
        # Load processed data

        # map dataset to cpu for start
        path = self.processed_paths[0]
        out = fs.torch_load(path, map_location="cpu")
        assert isinstance(out, tuple)
        assert len(out) == 2 or len(out) == 3
        if len(out) == 2:  # Backward compatibility.
            data, self.slices = out
        else:
            data, self.slices, data_cls = out

        if not isinstance(data, dict):  # Backward compatibility.
            self.data = data
        else:
            self.data = data_cls.from_dict(data)

    @property
    def processed_file_names(self) -> list[str]:
        return ["data_list.pt", "mappers.pkl"]

    def process(self):
        args = get_args()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model_name = "bert-base-uncased"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

        # set to device
        self.model = self.model.to(self.device)

        setattr(args, "group", "ReasoningBased")

        if self.size == "small":
            setattr(args, "small", True)
        elif self.size == "tiny":
            setattr(args, "tiny", True)
        elif self.size == "large":
            print("Using large dataset")

        forms_to_use = filter_question_forms(args)
        dataset, feature_mappers = generate_pyg_dataset(
            args=args, forms_to_use=forms_to_use, output_dir=self.draw_dir
        )

        print("Dataset loaded")
        print(len(dataset))
        print(dataset[0])

        data_list = []

        for data in tqdm(dataset):
            new_data = data.clone()
            node_features = self.embed_sentences(data.node_texts)
            edge_attr = self.embed_sentences(data.edge_texts)

            # new_question = data.question + question_suffix
            # new_data.question = new_question

            new_data.x = node_features
            new_data.edge_attr = edge_attr
            data_list.append(new_data)

        print("Data list created")

        # Save the dataset
        self.save(
            data_list,
            self.processed_paths[0],
        )
        # Save the mappers
        with open(self.processed_paths[1], "wb") as f:
            pickle.dump(feature_mappers, f)

    def split(self, seed, split_ratio=(0.6, 0.2, 0.2)):
        train_size = int(len(self) * split_ratio[0])
        val_size = int(len(self) * split_ratio[1])
        test_size = len(self) - train_size - val_size

        num_samples = len(self)

        # give first train_size samples to train, next val_size samples to val, and rest to test

        train_indices = list(range(0, train_size))
        val_indices = list(range(train_size, train_size + val_size))
        test_indices = list(range(train_size + val_size, num_samples))

        return {
            "train": train_indices,
            "val": val_indices,
            "test": test_indices,
        }

    def embed_sentences(self, sentences):
        inputs = self.tokenizer(
            sentences, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            last_hidden_state = (
                outputs.last_hidden_state
            )  # (batch_size, seq_len, hidden_size)

        # Mean pooling (ignoring padding)
        attention_mask = inputs["attention_mask"].unsqueeze(
            -1
        )  # (batch_size, seq_len, 1)
        masked_hidden = last_hidden_state * attention_mask
        sum_hidden = masked_hidden.sum(dim=1)
        lengths = attention_mask.sum(dim=1)  # (batch_size, 1)
        embedding = sum_hidden / lengths  # (batch_size, hidden_size)

        return embedding  # Tensor of shape (batch_size, hidden_size)


# diff size datasets
class TinyCLEGRFactsDataset(CLEGRFactsDataset):
    def __init__(self, root: str, transform=None, force_reload: bool = False):
        super().__init__(
            root=root, transform=transform, force_reload=force_reload, size="tiny"
        )


class LargeCLEGRFactsDataset(CLEGRFactsDataset):
    def __init__(self, root: str, transform=None, force_reload: bool = False):
        super().__init__(
            root=root, transform=transform, force_reload=force_reload, size="large"
        )


class TinyCLEGRReasoningDataset(CLEGRReasoningDataset):
    def __init__(self, root: str, transform=None, force_reload: bool = False):
        super().__init__(
            root=root, transform=transform, force_reload=force_reload, size="tiny"
        )


class LargeCLEGRReasoningDataset(CLEGRReasoningDataset):
    def __init__(self, root: str, transform=None, force_reload: bool = False):
        super().__init__(
            root=root, transform=transform, force_reload=force_reload, size="large"
        )
