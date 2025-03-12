import os
import torch
import pickle

import numpy as np
import torch_geometric.transforms as T

from collections import Counter
from torch_geometric import seed_everything
from torch_geometric.datasets import Planetoid

from .cora_evaluator import CoraEvaluator

def get_processed_cora(
    seed: int,
    use_abstract: bool,
    datasets_root: str = "../../datasets/",
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    force_reprocess: bool = False,
) -> dict:
    """
    Returns processed Cora dataset with:
    1. Graph data as torch_geometric Data object
    2. Node features (title + abstract) as dictionary
    After removing duplicate nodes.
    """
    cache_path = os.path.join(datasets_root, "cora_processed_data/")
    if not force_reprocess and os.path.exists(cache_path):
        with open(os.path.join(cache_path, "cora_processed.pkl"), "rb") as f:
            data, nodes_features = pickle.load(f)
    else:
        os.makedirs(cache_path, exist_ok=True)
        # Load Cora dataset
        dataset = Planetoid(
            os.path.join(datasets_root, 'cora_pyg_data/'),
            'Cora',
            transform=T.NormalizeFeatures(),
            split="random",
            num_train_per_class=232,
            num_test=542,
            num_val=542
        )
        data = dataset[0]
        
        # First, let's get the original paper IDs
        path = os.path.join(datasets_root, 'cora_raw_data/cora.content')
        idx_features_labels = np.genfromtxt(path, dtype=np.dtype(str))
        original_ids = idx_features_labels[:, 0]  # First column contains the paper IDs
        
        # These are the groups of duplicate nodes identified in the original preprocessing
        duplicate_groups = [
            [137,2144], [283,1260], [366,1127,1995], [503,574,2348], 
            [995,1338,2102,2103], [709,1897], [950,1495], [1020,2076],
            [1040,1719,1720], [1033,1586], [1031,2205]
        ]
        
        # Keep only the first node from each duplicate group
        nodes_to_remove = [node for group in duplicate_groups for node in group[1:]]
        mask = torch.ones(data.num_nodes, dtype=torch.bool)
        mask[nodes_to_remove] = False
        
        # Update graph data
        edge_mask = mask[data.edge_index[0]] & mask[data.edge_index[1]]
        data.edge_index = data.edge_index[:, edge_mask]
        
        # Create new node mapping after removal
        new_indices = -torch.ones(data.num_nodes, dtype=torch.long)
        new_indices[mask] = torch.arange(mask.sum())
        
        # Update edge indices
        data.edge_index = new_indices[data.edge_index]
        
        # Update node features, labels, and masks
        data.x = data.x[mask]
        data.y = data.y[mask]
        data.train_mask = data.train_mask[mask]
        data.val_mask = data.val_mask[mask]
        data.test_mask = data.test_mask[mask]
        data.num_nodes = mask.sum()
        
        # Get raw text features
        with open(os.path.join(datasets_root, 'cora_raw_data/mccallum/cora/papers')) as f:
            lines = f.readlines()
        
        pid_filename = {}
        for line in lines:
            pid = line.split('\t')[0]
            fn = line.split('\t')[1].split(':', 1)
            pid_filename[pid] = fn[0] + '_' + fn[1] if len(fn) == 2 else fn[0]
        
        class_names = [
            "theory", "reinforcement learning", "genetic algorithms",
            "neural networks", "probabilistic methods", "case based",
            "rule learning"
        ]

        # Read titles and abstracts
        nodes_features = {}
        current_idx = 0
        
        for i in range(len(original_ids)):
            if not mask[i]:
                continue
                
            original_id = original_ids[i]
            try:
                if original_id in pid_filename:
                    fn = pid_filename[original_id]
                    with open(os.path.join(datasets_root, f'cora_raw_data/mccallum/cora/extractions/{fn}')) as f:
                        lines = f.read().splitlines()
                        title = ''
                        abstract = ''
                        for line in lines:
                            if 'Title:' in line:
                                title = line[7:]
                            if 'Abstract:' in line:
                                abstract = line[10:]
                        nodes_features[current_idx] = {
                            'title': title,
                            'abstract': abstract,
                            'original_id': original_id,
                            'class': class_names[data.y[current_idx]]
                        }
                else:
                    nodes_features[current_idx] = {
                        'title': '',
                        'abstract': '',
                        'original_id': original_id,
                        'class': class_names[data.y[current_idx]]
                    }
                current_idx += 1
            except:
                # Handle missing files
                nodes_features[current_idx] = {
                    'title': '',
                    'abstract': '',
                    'original_id': original_id,
                    'class': class_names[data.y[current_idx]]
                }
                current_idx += 1
        with open(os.path.join(cache_path, "cora_processed.pkl"), "wb") as f:
            pickle.dump((data, nodes_features), f)

    seed_everything(seed=seed)

    num_train = int(train_frac*data.num_nodes)
    num_val = int(val_frac*data.num_nodes)
    
    data.train_mask.fill_(False)
    data.val_mask.fill_(False)
    data.test_mask.fill_(False)

    remaining = (~data.train_mask).nonzero(as_tuple=False).view(-1)
    remaining = remaining[torch.randperm(remaining.size(0))]

    data.train_mask[remaining[:num_train]] = True
    data.val_mask[remaining[num_train:num_train + num_val]] = True
    data.test_mask[remaining[num_train + num_val:]] = True

    def get_template(**kwargs) -> str:
        node_id = kwargs["instance_id"]
        node_features = kwargs["instances_features"][node_id]
        llm_tokenizer = kwargs["llm_tokenizer"]

        title = node_features["title"]
        abstract = node_features["abstract"]
        
        if not title.strip():
            title = "No title available"
        if not abstract.strip():
            abstract = "No abstract available"
        
        # Truncate title to 100 tokens
        title_tokens = llm_tokenizer.encode(title, add_special_tokens=False)
        if len(title_tokens) > 100:
            title = llm_tokenizer.decode(title_tokens[:100], skip_special_tokens=True)
        
        # Truncate abstract to 600 tokens
        abstract_tokens = llm_tokenizer.encode(abstract, add_special_tokens=False)
        if len(abstract_tokens) > 600:
            abstract = llm_tokenizer.decode(abstract_tokens[:600], skip_special_tokens=True)

        modalities = {
            "graph": {
                "GNN": "<GNN>"
            },
            "text": {
                "TITLE": title,
            },
        }
        if use_abstract:
            template = "Given the representation of a paper: {GNN} with the following information:\nTitle: {TITLE}\nAbstract: {ABSTRACT}\nanswer the question: Which subcategory does this paper belong to? Please only output the most likely answer from the following subcategories and nothing else: theory, reinforcement learning, genetic algorithms, neural networks, probabilistic methods, case based, rule learning.\nAnswer: "
            modalities["text"]["ABSTRACT"] = abstract
        else:
            template = "Given the representation of a paper: {GNN} with the following information:\nTitle: {TITLE}\nanswer the question: Which subcategory does this paper belong to? Please only output the most likely answer from the following subcategories and nothing else: theory, reinforcement learning, genetic algorithms, neural networks, probabilistic methods, case based, rule learning.\nAnswer: "
        
        return {
            "template": template,
            "modalities": modalities,
            "answer": node_features["class"]
        }

    return {
        "input_data": data,
        "instances_features": nodes_features,
        "dataset_name": "cora_cls",
        "task_level": "node",
        "get_template": get_template,
        "evaluator": CoraEvaluator(),
    }

def check_data_quality(graph_data, text_features):
    """
    Performs comprehensive quality checks on the processed Cora dataset.
    Returns a dictionary containing various quality metrics.
    """
    quality_report = {}
    
    # Graph statistics
    quality_report['num_nodes'] = graph_data.num_nodes
    quality_report['num_edges'] = graph_data.edge_index.shape[1]
    quality_report['num_features'] = graph_data.x.shape[1]
    quality_report['num_classes'] = len(torch.unique(graph_data.y))
    
    # Check for isolated nodes
    degree = torch.zeros(graph_data.num_nodes)
    degree = torch.bincount(graph_data.edge_index[0], minlength=graph_data.num_nodes)
    quality_report['num_isolated_nodes'] = int((degree == 0).sum())
    quality_report['avg_degree'] = float(degree.float().mean())
    
    # Text feature statistics
    missing_titles = sum(1 for node in text_features.values() if not node['title'])
    missing_abstracts = sum(1 for node in text_features.values() if not node['abstract'])
    
    quality_report['missing_titles'] = missing_titles
    quality_report['missing_abstracts'] = missing_abstracts
    quality_report['complete_records'] = sum(1 for node in text_features.values() 
                                           if node['title'] and node['abstract'])
    
    # Text length statistics
    title_lengths = [len(node['title'].split()) for node in text_features.values() if node['title']]
    abstract_lengths = [len(node['abstract'].split()) for node in text_features.values() if node['abstract']]
    
    if title_lengths:
        quality_report['avg_title_length'] = sum(title_lengths) / len(title_lengths)
        quality_report['min_title_length'] = min(title_lengths)
        quality_report['max_title_length'] = max(title_lengths)
    
    if abstract_lengths:
        quality_report['avg_abstract_length'] = sum(abstract_lengths) / len(abstract_lengths)
        quality_report['min_abstract_length'] = min(abstract_lengths)
        quality_report['max_abstract_length'] = max(abstract_lengths)
    
    # Class distribution
    class_dist = Counter(graph_data.y.tolist())
    quality_report['class_distribution'] = class_dist
    
    return quality_report

def print_quality_report(report):
    """
    Prints the quality report in a readable format.
    """
    print("\n=== Cora Dataset Quality Report ===")
    
    print("\nGraph Statistics:")
    print(f"Number of nodes: {report['num_nodes']}")
    print(f"Number of edges: {report['num_edges']}")
    print(f"Number of node features: {report['num_features']}")
    print(f"Number of classes: {report['num_classes']}")
    print(f"Isolated nodes: {report['num_isolated_nodes']}")
    print(f"Average node degree: {report['avg_degree']:.2f}")
    
    print("\nText Feature Coverage:")
    print(f"Missing titles: {report['missing_titles']} ({report['missing_titles']/report['num_nodes']*100:.1f}%)")
    print(f"Missing abstracts: {report['missing_abstracts']} ({report['missing_abstracts']/report['num_nodes']*100:.1f}%)")
    print(f"Complete records: {report['complete_records']} ({report['complete_records']/report['num_nodes']*100:.1f}%)")
    
    if 'avg_title_length' in report:
        print("\nTitle Statistics:")
        print(f"Average length (words): {report['avg_title_length']:.1f}")
        print(f"Length range: {report['min_title_length']} - {report['max_title_length']} words")
    
    if 'avg_abstract_length' in report:
        print("\nAbstract Statistics:")
        print(f"Average length (words): {report['avg_abstract_length']:.1f}")
        print(f"Length range: {report['min_abstract_length']} - {report['max_abstract_length']} words")
    
    print("\nClass Distribution:")
    total = sum(report['class_distribution'].values())
    for class_id, count in sorted(report['class_distribution'].items()):
        print(f"Class {class_id}: {count} nodes ({count/total*100:.1f}%)")

if __name__ == "__main__":
    data = get_processed_cora()
    graph_data, text_features = data["input_data"], data["node_features"]
    quality_report = check_data_quality(graph_data, text_features)
    print_quality_report(quality_report)