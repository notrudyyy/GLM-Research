# Code adapted from the G-Retriever paper: https://arxiv.org/abs/2402.07630
from typing import Any, Dict, List, Tuple, no_type_check

import numpy as np
import json
import torch
from torch import Tensor
from tqdm import tqdm
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from torch_geometric.data import Data
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from torch_geometric.data import Data

from src.data.base import BaseDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    dev = "cpu"
    data.to(dev)

    from pcst_fast import pcst_fast

    root = -1
    num_clusters = 1
    pruning = "gw"
    verbosity_level = 0
    if topk > 0:
        q_emb = q_emb.to("cpu")
        x=data.x.to("cpu")
        n_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, x)
        topk = min(topk, data.num_nodes)
        _, topk_n_indices = torch.topk(n_prizes, topk, largest=True)

        n_prizes = torch.zeros_like(n_prizes)
        n_prizes[topk_n_indices] = torch.arange(topk, 0, -1).float()
    else:
        n_prizes = torch.zeros(data.num_nodes)

    if topk_e > 0:
        q_emb = q_emb.to("cpu")
        edge_attr=data.edge_attr.to("cpu")
        e_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, edge_attr)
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
    for i, (src, dst) in enumerate(data.edge_index.t().cpu().numpy()):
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
    
    # Build Node lines: keep the original ID and its textual name
    node_lines = [f"{node_id},{textual_nodes[node_id]}"
                  for node_id in selected_nodes]

    # Build Edge lines: use the stored raw src/dst IDs and the edge attribute
    edge_lines = [
        f"{textual_edges['src'][ei]},{textual_edges['attr'][ei]},{textual_edges['dst'][ei]}"
        for ei in selected_edges
    ]

    # Compose a proper CSV-style description
    desc = (
        "Nodes:\n"
        "node_id,node_attr\n"
        + "\n".join(node_lines)
        + "\n\n"
        "Edges:\n"
        "src,edge_attr,dst\n"
        + "\n".join(edge_lines)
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

COUNT = 1

class RawExampleDataset(Dataset):
    def __init__(self, hf_ds):
        self.items = []
        for split in ["train", "validation", "test"]:
            for ex in tqdm(hf_ds[split]):
                self.items.append((split, ex))
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        return self.items[idx]

class KGQADataset(BaseDataset):
    def __init__(self, dataset_name: str, root: str, use_pcst: bool = True, **kwargs):
        self.use_pcst = use_pcst
        self.type = "graph"
        super().__init__(dataset_name, root, **kwargs)
        # load the dataset
        self.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        # override to include saved split indices
        return ["data_list.pt", "split_indices.json"]

    def process(self):
        # 1. Map to HF repo names
        if self.dataset_name == "cwq":
            repo = "rmanluo/RoG-cwq"
        elif self.dataset_name == "web-qsp":
            repo = "rmanluo/RoG-webqsp"
        else:
            raise ValueError(f"Dataset {self.dataset_name} not supported. Use 'cwq' or 'web-qsp'.")

        # 2. Load HF dataset
        hf_ds = load_dataset(repo)

        # 3. Initialize model on GPU
        
        model = SentenceTransformer("sentence-transformers/all-roberta-large-v1")
        model = model.to(device).eval()

        # 4. Gather global vocab of node & edge attributes
        print("Gathering unique node & edge attributes...")
        unique_nodes = set()
        unique_edges = set()
        for split in ["train", "validation", "test"]:

            for ex in tqdm(hf_ds[split]):
                for h, r, t in ex["graph"]:
                    h_l, t_l = h.lower(), t.lower()
                    unique_nodes.add(h_l)
                    unique_nodes.add(t_l)
                    unique_edges.add(r)
                    
        # 5. Pre-encode all unique attrs on GPU
        print(f"Encoding {len(unique_nodes)} unique node strings...")
        node_keys = list(unique_nodes)
        node_embs = model.encode(
            node_keys,
            batch_size=4096,
            output_device="cuda",
            show_progress_bar=True,
        )
        node_embs = torch.tensor(node_embs, device=device)
        node_emb_cache = {k: node_embs[i] for i, k in enumerate(node_keys)}

        print(f"Encoding {len(unique_edges)} unique edge strings...")
        edge_keys = list(unique_edges)
        edge_embs = model.encode(
            edge_keys,
            batch_size=4096,
            output_device="cuda",
            show_progress_bar=True,
        )
        edge_embs = torch.tensor(edge_embs, device=device)
        edge_emb_cache = {k: edge_embs[i] for i, k in enumerate(edge_keys)}

        # 6. Prepare raw dataset for parallel processing
        raw_dataset = RawExampleDataset(hf_ds)
        loader = DataLoader(
            raw_dataset,
            batch_size=1,
            num_workers=20,
            collate_fn=lambda batch: batch[0],
        )

        all_data = []
        split_indices = {"train": [], "val": [], "test": []}
        idx = 0

        # 7. Build graphs in parallel threads
        print("Building graph objects and embeddings...")
        for split, ex in tqdm(loader, total=len(raw_dataset)):
            try:
                # Graph node indexing
                raw_nodes = {}
                src_list, dst_list, edge_attr_list = [], [], []

                for h, r, t in ex["graph"]:
                    h_l, t_l = h.lower(), t.lower()
                    if h_l not in raw_nodes:
                        raw_nodes[h_l] = len(raw_nodes)
                    if t_l not in raw_nodes:
                        raw_nodes[t_l] = len(raw_nodes)
                    src_list.append(raw_nodes[h_l])
                    dst_list.append(raw_nodes[t_l])
                    edge_attr_list.append(edge_emb_cache[r])

                # Assemble tensors
                x = torch.stack([node_emb_cache[n] for n in raw_nodes.keys()])
                x = x.to(device)
                edge_index = torch.tensor([src_list, dst_list], dtype=torch.long, device=device)
                edge_attr = torch.stack(edge_attr_list)

                data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr).to(device)

                question = torch.tensor(model.encode([ex["question"]], output_device="cuda")[0])

                # Optional PCST retrieval
                if self.use_pcst and x.size(0) > 0 and edge_index.numel() > 0:
                    data, desc = retrieval_via_pcst(
                        data,
                        question,
                        list(raw_nodes.keys()),
                        {"src": src_list, "dst": dst_list, "attr": [r for _,r,_ in ex["graph"]]},
                        topk=3,
                        topk_e=5,
                        cost_e=0.5,
                    )
                else:
                    # Fallback description: simple CSV‐style strings
                    node_lines = [f"{i},{n}" for n,i in raw_nodes.items()]
                    edge_lines = [f"{s},{r},{d}" for (s,r,d) in zip(src_list, [r for _,r,_ in ex["graph"]], dst_list)]
                    desc = "node_id,node_attr\n" + "\n".join(node_lines) + "\n\nsrc,edge_attr,dst\n" + "\n".join(edge_lines)

                # Question, label, context
                data.question = f"Question: {ex['question']}\nAnswer: "
                data.label = "|".join(ex["answer"]).lower()
                data.context = desc

                all_data.append(data)

                key = "val" if split == "validation" else split
                split_indices[key].append(idx)
                idx += 1
            except Exception as e:
                print(e)
                continue

        self.save(
            all_data,
            self.processed_paths[0]
        )

        with open(self.processed_paths[1], "w") as f:
            json.dump(split_indices, f)

        print("Done.")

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
