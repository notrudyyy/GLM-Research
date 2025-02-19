import torch
from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as T
import numpy as np
from collections import Counter

def get_processed_cora():
    """
    Returns processed Cora dataset with:
    1. Graph data as torch_geometric Data object
    2. Node features (title + abstract) as dictionary
    After removing duplicate nodes.
    """
    # Load Cora dataset
    dataset = Planetoid('./cora_data', 'Cora', transform=T.NormalizeFeatures(), split="random", num_train_per_class=232, num_test=542, num_val=542)
    data = dataset[0]
    
    # First, let's get the original paper IDs
    path = './Cora/cora'
    idx_features_labels = np.genfromtxt("{}.content".format(path), dtype=np.dtype(str))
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
    with open('./Cora/mccallum/cora/papers') as f:
        lines = f.readlines()
    
    pid_filename = {}
    for line in lines:
        pid = line.split('\t')[0]
        fn = line.split('\t')[1].split(':', 1)
        pid_filename[pid] = fn[0] + '_' + fn[1] if len(fn) == 2 else fn[0]
    
    # Read titles and abstracts
    node_features = {}
    current_idx = 0
    
    for i in range(len(original_ids)):
        if not mask[i]:
            continue
            
        original_id = original_ids[i]
        try:
            if original_id in pid_filename:
                fn = pid_filename[original_id]
                with open(f'./Cora/mccallum/cora/extractions/{fn}') as f:
                    lines = f.read().splitlines()
                    title = ''
                    abstract = ''
                    for line in lines:
                        if 'Title:' in line:
                            title = line[7:]
                        if 'Abstract:' in line:
                            abstract = line[10:]
                    node_features[current_idx] = {
                        'title': title,
                        'abstract': abstract,
                        'original_id': original_id
                    }
            else:
                node_features[current_idx] = {
                    'title': '',
                    'abstract': '',
                    'original_id': original_id
                }
            current_idx += 1
        except:
            # Handle missing files
            node_features[current_idx] = {
                'title': '',
                'abstract': '',
                'original_id': original_id
            }
            current_idx += 1
    
    return data, node_features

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
    graph_data, text_features = get_processed_cora()
    quality_report = check_data_quality(graph_data, text_features)
    print_quality_report(quality_report)