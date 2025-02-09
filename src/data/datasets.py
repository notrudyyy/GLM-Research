from absl import logging
import os
import copy
import pandas as pd
import torch
import codecs
from csv import reader
from typing import Literal
from transformers import AutoTokenizer
from src.models.gnn import GNN
from torch_geometric.utils import k_hop_subgraph
from src.data.dataset_info import MOLECULE_NET_DATASETS, NODE_CLASSIFICATION_DATASETS



class MiscDataLoader:
    def __init__(self, dataset_root: str):
        pass

    def get_extra_info(self, node_id: int) -> dict:
        pass


class ArxivLoader(MiscDataLoader):
    def __init__(
        self,
        gnn: GNN,
        split_idx: dict,
        gnn_data_loader: torch.utils.data.DataLoader,
        tokenizer: AutoTokenizer,
        dataset_root: str,
        prompt_template: str,
        mode: Literal["train", "test"],
        device: torch.device,
    ) -> None:
        self.tokenizer = tokenizer
        self.prompt_template = prompt_template
        self.mode = mode
        self.device = device

        data_path = os.path.join(dataset_root, "arxiv", "titleabs.tsv")
        self.gnn = gnn
        self.gnn_loader = gnn_data_loader  # data loader for the GNN
        df = pd.read_csv(
            data_path, sep="\t", header=None, names=["node_id", "title", "abstract"]
        ).dropna()

        self.node_data = {}

        for node_id, title, abstract in df.values:
            self.node_data[node_id] = {"<TITLE>": title, "<ABSTRACT>": abstract}

        del df

        self._preprocess_batches_for_nodes()

        ## set splits
        self.train_idx = split_idx["train"]
        self.val_idx = split_idx["valid"]
        self.test_idx = split_idx["test"]
        
        # sample 1000 as train and 1000 as val
        # self.train_idx = self.train_idx[:1000]
        # self.val_idx = self.val_idx[:1000]
        # self.test_idx = self.test_idx[:1000]
            
        self.required_idx = self.train_idx if self.mode == "train" else self.val_idx

        logging.debug(f"{self.train_idx[0], self.val_idx[0], self.test_idx[0]}")

        dataset_utils = NODE_CLASSIFICATION_DATASETS["Arxiv"]

        string_toks = self.tokenizer(
            dataset_utils["strings"],
            add_special_tokens=False,
        )["input_ids"]

        self.label_toks = self.tokenizer(
            dataset_utils["strings"],
            return_tensors="pt",
            padding=True,
        )
        self.label_toksmask = self.label_toks["attention_mask"]
        self.label_toks = self.label_toks["input_ids"]

        self.max_label_toklen = max(len(string_tok) for string_tok in string_toks)
        self.label_to_strings = {
            label: dataset_utils["strings"][i]
            for i, label in enumerate(dataset_utils["labels"])
        }
        self.labels: torch.Tensor = torch.tensor(dataset_utils["labels"])
        
        # cache the node labels
        self.node_labels = {}
        for idx, batch in enumerate(self.gnn_loader):
            for node_id, label in zip(batch.node_id, batch.y):
                self.node_labels[node_id] = label

    def _preprocess_batches_for_nodes(self):
        self.batches = list(self.gnn_loader)  # Store batches for index-based access
        node_to_batch_idx = {}

        # Iterate over all batches and map node IDs to batch indices
        for idx, batch in enumerate(self.batches):
            node_ids = (
                batch.node_id.tolist()
            )  # Convert tensor to list for fast processing
            for node_id in node_ids:
                node_to_batch_idx[node_id] = idx  # Map node ID to batch index

        # Assign batch index to node_data using dictionary lookup
        for node_id in self.node_data.keys():
            self.node_data[node_id]["batch_idx"] = node_to_batch_idx.get(node_id, None)

    def get_batch_for_node(self, node_id: int):
        batch_idx = self.node_data.get(node_id, {}).get("batch_idx", None)
        if batch_idx is None:
            return None  # Node not found in any batch
        return self.batches[batch_idx]

    def get_k_hop_neighbours(self, node_id: int, k: int):
        batch = self.get_batch_for_node(node_id)
        if batch is None:
            return None  # Node not found in any batch

        # use torch geometric to get k-hop neighbours
        neighbour_ids, _, _, _ = k_hop_subgraph(
            node_id, k, batch.edge_index, relabel_nodes=False
        )

        return neighbour_ids
    
    def get_label(self, node_id: int):
        return self.node_labels[node_id]

    @torch.no_grad
    def get_neighbour_representation(self, node_id: int, k: int):
        if "graph_rep" in self.node_data[node_id]:
            return

        neighbours = self.get_k_hop_neighbours(node_id, k)
        batch = self.get_batch_for_node(node_id)

        # run the GNN on the batch, and get the node embeddings for the neighbours
        node_embeddings = self.gnn(batch)
        neighbour_embeddings = node_embeddings[neighbours]

        # create a dict and return it
        neighbour_data = {}
        for idx, neighbour_id in enumerate(neighbours):
            neighbour_data[neighbour_id] = neighbour_embeddings[idx]

        self.node_data[node_id]["graph_rep"] = neighbour_data

    @torch.no_grad
    def __call__(self):
        for node_id in self.required_idx:
            node_id = node_id.item()
            try:
                node_label = self.get_label(node_id)
            except KeyError:
                continue
            
            print(node_id, node_label)
            self.get_neighbour_representation(node_id, 1)

            prompt = copy.deepcopy(self.prompt_template)

            prompt = prompt.replace("<TITLE>", self.node_data[node_id]["<TITLE>"])
            prompt = prompt.replace(
                "<ABSTRACT>", self.node_data[node_id]["<ABSTRACT>"]
            )

            prompt = prompt.replace(
                "<GNN>", "<GNN>" * len(self.node_data[node_id]["graph_rep"])
            )
            if self.mode == "train":
                prompt += self.label_to_strings[node_label]

            gnn_features = []
            for neighbor_id in self.node_data[node_id]["graph_rep"]:
                gnn_features.append(
                    self.node_data[node_id]["graph_rep"][neighbor_id]
                )
            gnn_features = torch.stack(gnn_features, dim=0)

            llm_data = self.tokenizer(prompt, return_tensors="pt")
            llm_data["gnn_features"] = gnn_features
            if self.mode == "test":
                llm_data["min_new_tokens"] = self.max_label_toklen
                llm_data["max_new_tokens"] = self.max_label_toklen
                llm_data["output_logits"] = True
                llm_data["return_dict_in_generate"] = True
                yield llm_data.to(self.device), node_label

            yield llm_data.to(self.device)

    def __len__(self):
        return len(self.gnn_loader)

    @torch.no_grad
    def decode(self, logits: torch.Tensor):
        probs = logits.log_softmax(dim=2)
        probs = probs[
            :, torch.arange(probs.size(1)).reshape(probs.size(1), 1), self.label_toks.T
        ].permute(0, 2, 1)
        probs = probs * self.label_toksmask.unsqueeze(0)
        perplexities = torch.exp(
            (-1 / torch.sum(self.label_toksmask, dim=1)) * torch.sum(probs, dim=2)
        )
        preds = torch.argmin(perplexities, 1)
        return self.labels[preds].numpy(force=True).tolist()


def get_dataloader(
    gnn: GNN,
    dataset: str,
    gnn_data_loader: torch.utils.data.DataLoader,
    tokenizer: AutoTokenizer,
    dataset_root: str,
    prompt_template: str,
    mode: Literal["train", "test"],
    device: torch.device,
    split_idx = None,
):
    if dataset == "Arxiv":
        return ArxivLoader(
            gnn=gnn,
            split_idx=split_idx,
            gnn_data_loader=gnn_data_loader,
            tokenizer=tokenizer,
            dataset_root=dataset_root,
            prompt_template=prompt_template,
            mode=mode,
            device=device,
        )
    else:
        raise NotImplementedError
