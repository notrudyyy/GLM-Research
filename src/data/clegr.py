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
    ):
        self.draw_dir = os.path.join(root, 'clegr-facts', 'drawings')
        super().__init__(
            dataset_name="clegr-facts",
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
        
        
        setattr(args, "group", "NodePropertyAlignment")
        forms_to_use = filter_question_forms(args)
        dataset, feature_mappers = generate_pyg_dataset(
            args=args,
            forms_to_use=forms_to_use,
            output_dir=self.draw_dir
        )
        
        print("Dataset loaded")
        print(len(dataset))
        print(dataset[0])
        
        
        feature_mappers['node']['disabled_access'] = {'does not have': 0, 'has': 1}
        feature_mappers['node']['has_rail'] = {'does not have': 0, 'has': 1}

        feature_mappers['line']['has_aircon'] = {'does not have': 0, 'has': 1}

        self.reverse_map_node = {}
        self.reverse_map_edge = {}
        for cls in feature_mappers['node']:
            self.reverse_map_node[cls] = {}
            for it in feature_mappers['node'][cls].items():
                self.reverse_map_node[cls][it[1]] = it[0]
            idx = len(self.reverse_map_node[cls])
            self.reverse_map_node[cls][idx] = "not available"

        for cls in feature_mappers['line']:
            self.reverse_map_edge[cls] = {}
            for it in feature_mappers['line'][cls].items():
                self.reverse_map_edge[cls][it[1]] = it[0]
            idx = len(self.reverse_map_edge[cls])
            self.reverse_map_edge[cls][idx] = "not available"
        
        data_list = []
        
        question_suffix = " Answer in one word.\n\nAnswer: "
            
        for data in tqdm(dataset):
            new_data = data.clone()            
            node_features = self.node_text_embed(data.x)
            edge_attr = self.edge_text_embed(data.edge_attr)
            
            new_question = data.question + question_suffix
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
    
    def node_sentence(self, x):
        # Convert feature indices to strings using vectorized indexing
        access = [self.reverse_map_node["disabled_access"][i] for i in x[:, 0].tolist()]
        rail = [self.reverse_map_node["has_rail"][i] for i in x[:, 1].tolist()]
        arch = [self.reverse_map_node["architecture"][i] for i in x[:, 2].tolist()]
        clean = [self.reverse_map_node["cleanliness"][i] for i in x[:, 3].tolist()]
        music = [self.reverse_map_node["music"][i] for i in x[:, 4].tolist()]
        size = [self.reverse_map_node["size"][i] for i in x[:, 5].tolist()]

        # Use list comprehension with zip for formatting
        node_sent = [
            f"This station {a} disabled access, {r} rail, architecture is {ar}, cleanliness is {c}, music is {m}, size is {s}."
            for a, r, ar, c, m, s in zip(access, rail, arch, clean, music, size)
        ]

        return node_sent

    
    def edge_sentence(self, x):
        color = [self.reverse_map_edge["color"][i] for i in x[:, 0].tolist()]
        stroke = [self.reverse_map_edge["stroke"][i] for i in x[:, 1].tolist()]
        aircon = [self.reverse_map_edge["has_aircon"][i] for i in x[:, 2].tolist()]
        built = [self.reverse_map_edge["built"][i] for i in x[:, 3].tolist()]

        edge_sent = [
            f"This edge is part of a line which is {c} in color, {s} strokes, built in {b}, {a} air conditioning"
            for c, s, b, a in zip(color, stroke, built, aircon)
        ]

        return edge_sent

    def embed_sentences(self, sentences):
        inputs = self.tokenizer(
            sentences,
            return_tensors='pt',
            padding=True,
            truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            last_hidden_state = outputs.last_hidden_state  # (batch_size, seq_len, hidden_size)

        # Mean pooling (ignoring padding)
        attention_mask = inputs['attention_mask'].unsqueeze(-1)  # (batch_size, seq_len, 1)
        masked_hidden = last_hidden_state * attention_mask
        sum_hidden = masked_hidden.sum(dim=1)
        lengths = attention_mask.sum(dim=1)  # (batch_size, 1)
        embedding = sum_hidden / lengths  # (batch_size, hidden_size)

        return embedding  # Tensor of shape (batch_size, hidden_size)

    
    def node_text_embed(self, x):
        sentences = self.node_sentence(x)
        embeddings = self.embed_sentences(sentences)
        return embeddings

    def edge_text_embed(self, x):
        sentences = self.edge_sentence(x)
        embeddings = self.embed_sentences(sentences)
        return embeddings

class CLEGRReasoningDataset(BaseDataset):
    def __init__(
        self,
        root: str,
        transform=None,
        force_reload: bool = False,
    ):
        self.draw_dir = os.path.join(root, 'clegr-reasoning', 'drawings')
        super().__init__(
            dataset_name="clegr-reasoning",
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
        
        
        setattr(args, "group", "GraphAwareness")
        forms_to_use = filter_question_forms(args)
        dataset, feature_mappers = generate_pyg_dataset(
            args=args,
            forms_to_use=forms_to_use,
            output_dir=self.draw_dir
        )
        
        print("Dataset loaded")
        print(len(dataset))
        print(dataset[0])
        
        
        feature_mappers['node']['disabled_access'] = {'does not have': 0, 'has': 1}
        feature_mappers['node']['has_rail'] = {'does not have': 0, 'has': 1}

        feature_mappers['line']['has_aircon'] = {'does not have': 0, 'has': 1}

        self.reverse_map_node = {}
        self.reverse_map_edge = {}
        for cls in feature_mappers['node']:
            self.reverse_map_node[cls] = {}
            for it in feature_mappers['node'][cls].items():
                self.reverse_map_node[cls][it[1]] = it[0]
            idx = len(self.reverse_map_node[cls])
            self.reverse_map_node[cls][idx] = "not available"

        for cls in feature_mappers['line']:
            self.reverse_map_edge[cls] = {}
            for it in feature_mappers['line'][cls].items():
                self.reverse_map_edge[cls][it[1]] = it[0]
            idx = len(self.reverse_map_edge[cls])
            self.reverse_map_edge[cls][idx] = "not available"
        
        data_list = []
        
        question_suffix = " Answer directly, do not provide reasoning.\n\nAnswer: "
            
        for data in tqdm(dataset):
            new_data = data.clone()            
            node_features = self.node_text_embed(data.x)
            edge_attr = self.edge_text_embed(data.edge_attr)
            
            new_question = data.question + question_suffix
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
    
    def node_sentence(self, x):
        # Convert feature indices to strings using vectorized indexing
        access = [self.reverse_map_node["disabled_access"][i] for i in x[:, 0].tolist()]
        rail = [self.reverse_map_node["has_rail"][i] for i in x[:, 1].tolist()]
        arch = [self.reverse_map_node["architecture"][i] for i in x[:, 2].tolist()]
        clean = [self.reverse_map_node["cleanliness"][i] for i in x[:, 3].tolist()]
        music = [self.reverse_map_node["music"][i] for i in x[:, 4].tolist()]
        size = [self.reverse_map_node["size"][i] for i in x[:, 5].tolist()]

        # Use list comprehension with zip for formatting
        node_sent = [
            f"This station {a} disabled access, {r} rail, architecture is {ar}, cleanliness is {c}, music is {m}, size is {s}."
            for a, r, ar, c, m, s in zip(access, rail, arch, clean, music, size)
        ]

        return node_sent

    def edge_sentence(self, x):
        color = [self.reverse_map_edge["color"][i] for i in x[:, 0].tolist()]
        stroke = [self.reverse_map_edge["stroke"][i] for i in x[:, 1].tolist()]
        aircon = [self.reverse_map_edge["has_aircon"][i] for i in x[:, 2].tolist()]
        built = [self.reverse_map_edge["built"][i] for i in x[:, 3].tolist()]

        edge_sent = [
            f"This edge is part of a line which is {c} in color, {s} strokes, built in {b}, {a} air conditioning"
            for c, s, b, a in zip(color, stroke, built, aircon)
        ]

        return edge_sent

    def embed_sentences(self, sentences):
        inputs = self.tokenizer(
            sentences,
            return_tensors='pt',
            padding=True,
            truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            last_hidden_state = outputs.last_hidden_state  # (batch_size, seq_len, hidden_size)

        # Mean pooling (ignoring padding)
        attention_mask = inputs['attention_mask'].unsqueeze(-1)  # (batch_size, seq_len, 1)
        masked_hidden = last_hidden_state * attention_mask
        sum_hidden = masked_hidden.sum(dim=1)
        lengths = attention_mask.sum(dim=1)  # (batch_size, 1)
        embedding = sum_hidden / lengths  # (batch_size, hidden_size)

        return embedding  # Tensor of shape (batch_size, hidden_size)

    
    def node_text_embed(self, x):
        sentences = self.node_sentence(x)
        embeddings = self.embed_sentences(sentences)
        return embeddings

    def edge_text_embed(self, x):
        sentences = self.edge_sentence(x)
        embeddings = self.embed_sentences(sentences)
        return embeddings