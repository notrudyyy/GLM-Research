# Code adapted from the G-Retriever paper: https://arxiv.org/abs/2402.07630
from typing import Any, Dict, List, Tuple, no_type_check

import numpy as np
import pandas as pd
import json
import torch
from torch import Tensor
from tqdm import tqdm
from datasets import load_dataset

from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.nn.nlp import SentenceTransformer

from src.data.base import BaseDataset


@no_type_check
def retrieval_via_pcst(
    data: Data,
    q_emb: Tensor,
    textual_nodes: Any,
    textual_edges: Any,
    topk: int = 3,
    topk_e: int = 3,
    cost_e: float = 0.5,
) -> Tuple[Data, str]:
    c = 0.01

    from pcst_fast import pcst_fast

    root = -1
    num_clusters = 1
    pruning = "gw"
    verbosity_level = 0
    if topk > 0:
        n_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, data.x)
        topk = min(topk, data.num_nodes)
        _, topk_n_indices = torch.topk(n_prizes, topk, largest=True)

        n_prizes = torch.zeros_like(n_prizes)
        n_prizes[topk_n_indices] = torch.arange(topk, 0, -1).float()
    else:
        n_prizes = torch.zeros(data.num_nodes)

    if topk_e > 0:
        e_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, data.edge_attr)
        topk_e = min(topk_e, e_prizes.unique().size(0))

        topk_e_values, _ = torch.topk(e_prizes.unique(), topk_e, largest=True)
        e_prizes[e_prizes < topk_e_values[-1]] = 0.0
        last_topk_e_value = topk_e
        for k in range(topk_e):
            indices = e_prizes == topk_e_values[k]
            value = min((topk_e - k) / sum(indices), last_topk_e_value - c)
            e_prizes[indices] = value
            last_topk_e_value = value * (1 - c)
        # reduce the cost of the edges such that at least one edge is selected
        cost_e = min(cost_e, e_prizes.max().item() * (1 - c / 2))
    else:
        e_prizes = torch.zeros(data.num_edges)

    costs = []
    edges = []
    virtual_n_prizes = []
    virtual_edges = []
    virtual_costs = []
    mapping_n = {}
    mapping_e = {}
    for i, (src, dst) in enumerate(data.edge_index.t().numpy()):
        prize_e = e_prizes[i]
        if prize_e <= cost_e:
            mapping_e[len(edges)] = i
            edges.append((src, dst))
            costs.append(cost_e - prize_e)
        else:
            virtual_node_id = data.num_nodes + len(virtual_n_prizes)
            mapping_n[virtual_node_id] = i
            virtual_edges.append((src, virtual_node_id))
            virtual_edges.append((virtual_node_id, dst))
            virtual_costs.append(0)
            virtual_costs.append(0)
            virtual_n_prizes.append(prize_e - cost_e)

    prizes = np.concatenate([n_prizes, np.array(virtual_n_prizes)])
    num_edges = len(edges)
    if len(virtual_costs) > 0:
        costs = np.array(costs + virtual_costs)
        edges = np.array(edges + virtual_edges)

    vertices, edges = pcst_fast(
        edges, prizes, costs, root, num_clusters, pruning, verbosity_level
    )

    selected_nodes = vertices[vertices < data.num_nodes]
    selected_edges = [mapping_e[e] for e in edges if e < num_edges]
    virtual_vertices = vertices[vertices >= data.num_nodes]
    if len(virtual_vertices) > 0:
        virtual_vertices = vertices[vertices >= data.num_nodes]
        virtual_edges = [mapping_n[i] for i in virtual_vertices]
        selected_edges = np.array(selected_edges + virtual_edges)

    edge_index = data.edge_index[:, selected_edges]
    selected_nodes = np.unique(
        np.concatenate([selected_nodes, edge_index[0].numpy(), edge_index[1].numpy()])
    )

    n = textual_nodes.iloc[selected_nodes]
    e = textual_edges.iloc[selected_edges]
    desc = (
        n.to_csv(index=False)
        + "\n"
        + e.to_csv(index=False, columns=["src", "edge_attr", "dst"])
    )

    mapping = {n: i for i, n in enumerate(selected_nodes.tolist())}
    src = [mapping[i] for i in edge_index[0].tolist()]
    dst = [mapping[i] for i in edge_index[1].tolist()]

    data = Data(
        x=data.x[selected_nodes],
        edge_index=torch.tensor([src, dst]),
        edge_attr=data.edge_attr[selected_edges],
    )

    return data, desc


class KGQADataset(BaseDataset):
    def __init__(self, dataset_name: str, root: str, use_pcst: bool = True, **kwargs):
        self.use_pcst = use_pcst
        super().__init__(dataset_name, root, **kwargs)
        # load the dataset
        self.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        # override to include saved split indices
        return ["data.pt", "split_indices.json"]

    def process(self):
        if self.dataset_name == "cwq":
            dataset_name = "rmanluo/RoG-cwq"
        elif self.dataset_name == "web-qsp":
            dataset_name = "rmanluo/RoG-webqsp"
        else:
            raise ValueError(
                f"Dataset {self.dataset_name} not supported. "
                "Please use 'cwq' or 'web-qsp'."
            )

        hf_ds = load_dataset(dataset_name)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = (
            SentenceTransformer("sentence-transformers/all-roberta-large-v1")
            .to(device)
            .eval()
        )

        all_data = []
        split_indices = {"train": [], "val": [], "test": []}
        idx = 0

        for split_name in ["train", "validation", "test"]:
            ds = hf_ds[split_name]
            questions = [ex["question"] for ex in ds]
            q_embs = model.encode(
                questions, batch_size=256, output_device="cpu", show_progress_bar=False
            )

            for i, ex in enumerate(tqdm(ds, desc=f"Processing {split_name}")):
                raw_nodes = {}
                raw_edges = []
                for h, r, t in ex["graph"]:
                    h, t = h.lower(), t.lower()
                    if h not in raw_nodes:
                        raw_nodes[h] = len(raw_nodes)
                    if t not in raw_nodes:
                        raw_nodes[t] = len(raw_nodes)
                    raw_edges.append(
                        {"src": raw_nodes[h], "edge_attr": r, "dst": raw_nodes[t]}
                    )

                nodes_df = pd.DataFrame(
                    [{"node_id": v, "node_attr": k} for k, v in raw_nodes.items()],
                    columns=["node_id", "node_attr"],
                ).fillna("")
                edges_df = pd.DataFrame(raw_edges, columns=["src", "edge_attr", "dst"])

                x = model.encode(
                    nodes_df.node_attr.tolist(),
                    batch_size=256,
                    output_device="cpu",
                    show_progress_bar=False,
                )
                edge_attr = model.encode(
                    edges_df.edge_attr.tolist(),
                    batch_size=256,
                    output_device="cpu",
                    show_progress_bar=False,
                )
                edge_index = torch.tensor(
                    [edges_df.src.tolist(), edges_df.dst.tolist()], dtype=torch.long
                )

                data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
                if self.use_pcst and x.shape[0] and edge_index.numel() > 0:
                    data, desc = retrieval_via_pcst(
                        data,
                        q_embs[i],
                        nodes_df,
                        edges_df,
                        topk=3,
                        topk_e=5,
                        cost_e=0.5,
                    )
                else:
                    desc = (
                        nodes_df.to_csv(index=False)
                        + "\n"
                        + edges_df.to_csv(
                            index=False, columns=["src", "edge_attr", "dst"]
                        )
                    )

                data.question = f"Question: {ex['question']}\nAnswer: "
                data.label = "|".join(ex["answer"]).lower()
                data.context = desc

                all_data.append(data)
                key = "val" if split_name == "validation" else split_name
                split_indices[key].append(idx)
                idx += 1

        # save concatenated graph data
        data, slices = self.collate(all_data)
        torch.save((data, slices), self.processed_paths[0])

        # save HF-based split indices
        with open(self.processed_paths[1], "w") as f:
            json.dump(split_indices, f)

    def split(self, seed: int = None, split_ratio: tuple = (0.6, 0.2, 0.2)):
        if seed is None:
            # load and return the HF-defined train/val/test
            with open(self.processed_paths[1], "r") as f:
                splits = json.load(f)
            return {k: [int(i) for i in v] for k, v in splits.items()}
        # otherwise fallback to random split in BaseDataset
        return super().split(seed, split_ratio)


class ComplexWebQuestionsDataset(KGQADataset):
    def __init__(
        self,
        root: str,
        transform=None,
        force_reload: bool = False,
    ) -> None:
        super().__init__(
            dataset_name="cwq",
            root=root,
            force_reload=force_reload,
            transform=transform,
        )


class WebQuestionsDataset(KGQADataset):
    def __init__(
        self,
        root: str,
        transform=None,
        force_reload: bool = False,
    ) -> None:
        super().__init__(
            dataset_name="web-qsp",
            root=root,
            force_reload=force_reload,
            transform=transform,
        )
