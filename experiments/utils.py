import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
import torch
import os


# 1. Visualize Attention Scores
def visualize_attention(edge_index, att_scores, input_dir, threshold=0.5, layer=None, sample_id=None):
    """
    Visualizes attention scores on a graph.
    Edges with scores below the threshold are displayed thinner and lighter.

    Args:
        edge_index (torch.Tensor): Edge index tensor of shape [2, num_edges].
        att_scores (torch.Tensor): Attention scores tensor of shape [num_edges, num_heads].
        input_dir (str): Directory to save the plot if `save_plot=True`.
        threshold (float): Threshold for significant edges.
        layer (int): Layer number for labeling the plot (optional).
        save_plot (bool): Whether to save the plot in the given directory.

    Returns:
        None
    """
    G = nx.DiGraph()  # Use directed graph if applicable
    att_scores_mean = att_scores.mean(dim=1).detach().cpu().numpy()  # Average across heads
    edge_index = edge_index.cpu().numpy()
    
    for (src, tgt), score in zip(edge_index.T, att_scores_mean):
        color = 'blue' if score > threshold else 'lightgrey'
        weight = 2.0 if score > threshold else 0.5
        G.add_edge(src, tgt, weight=weight, color=color, score=score)

    pos = nx.spring_layout(G)
    colors = nx.get_edge_attributes(G, 'color').values()
    widths = nx.get_edge_attributes(G, 'weight').values()

    plt.figure(figsize=(10, 7))
    nx.draw(
        G, pos, with_labels=True, node_size=500, edge_color=colors, width=list(widths),
        alpha=0.7, font_weight='bold'
    )
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels={(src, tgt): f'{score:.2f}' for src, tgt, score in G.edges(data='score')}
    )
    title = f"Attention Visualization for Layer {layer}" if layer else "Attention Visualization"
    plt.title(title, fontsize=14)

    if input_dir:
        os.makedirs(input_dir, exist_ok=True)
        plt.savefig(os.path.join(input_dir, f"attention_sample_{sample_id}_layer_{layer}.png"))
    plt.close()


# 2. Head-wise Comparison
def plot_headwise_comparison(att_scores, layer=None, sample_id=None, input_dir=None):
    """
    Plots attention scores for each head to analyze head-wise differences.

    Args:
        att_scores (torch.Tensor): Attention scores tensor of shape [num_edges, num_heads].
        layer (int): Layer number for labeling the plot (optional).
        input_dir (str): Directory to save the plot if `save_plot=True`.
        save_plot (bool): Whether to save the plot in the given directory.

    Returns:
        None
    """
    att_scores = att_scores.detach().cpu().numpy()  # Convert to numpy
    num_heads = att_scores.shape[1]

    plt.figure(figsize=(10, 6))
    for head in range(num_heads):
        sns.kdeplot(att_scores[:, head], label=f"Head {head + 1}", fill=True, alpha=0.5)

    title = f"Head-wise Attention Comparison for Layer {layer}" if layer else "Head-wise Attention Comparison"
    plt.title(title, fontsize=14)
    plt.xlabel("Attention Score")
    plt.ylabel("Density")
    plt.legend()

    if input_dir:
        os.makedirs(input_dir, exist_ok=True)
        plt.savefig(os.path.join(input_dir, f"headwise_comparison_sample_{sample_id}_layer_{layer}.png"))
    plt.close()


# 3. Visualize Score Heatmaps Layer-wise
def plot_attention_heatmap(att_scores, layer=None, sample_id=None, input_dir=None):
    """
    Plots a heatmap of attention scores across edges and heads.

    Args:
        att_scores (torch.Tensor): Attention scores tensor of shape [num_edges, num_heads].
        layer (int): Layer number for labeling the plot (optional).
        input_dir (str): Directory to save the plot if `save_plot=True`.
        save_plot (bool): Whether to save the plot in the given directory.

    Returns:
        None
    """
    att_scores = att_scores.detach().cpu().numpy()

    plt.figure(figsize=(12, 6))
    sns.heatmap(att_scores, cmap="viridis", annot=False, cbar=True)
    title = f"Attention Heatmap for Layer {layer}" if layer else "Attention Heatmap"
    plt.title(title, fontsize=14)
    plt.xlabel("Heads")
    plt.ylabel("Edges")

    if input_dir:
        os.makedirs(input_dir, exist_ok=True)
        plt.savefig(os.path.join(input_dir, f"attention_heatmap_sample_{sample_id}_layer_{layer}.png"))
    plt.close()

def plot_mean_attn_heatmap(att_scores, sample_id=None, input_dir=None):
    """
    Plots a heatmap of mean attention scores across heads and layers.
    
    Args:
        att_scores (list): List of tuples (edge_index, att_scores) for each layer. att_scores is a tensor of shape [num_edges, num_heads].
        sample_id (int): Sample ID for labeling the plot.
        input_dir (str): Directory to save the plot.
    
    Returns:
        None
    """
    att_scores = torch.stack([att for _, att in att_scores], dim=0).mean(dim=0).detach().cpu().numpy()

    plt.figure(figsize=(12, 6))
    sns.heatmap(att_scores, cmap="viridis", annot=False, cbar=True)
    plt.title("Mean Attention Heatmap", fontsize=14)
    plt.xlabel("Heads")
    plt.ylabel("Edges")

    if input_dir:
        os.makedirs(input_dir, exist_ok=True)
        plt.savefig(os.path.join(input_dir, f"mean_attention_heatmap_sample_{sample_id}.png"))
    plt.close()
        

def export_attention_to_graphml(edge_index, attention_weights, input_dir, graph_name="attention_graph.graphml"):
    """
    Adds mean attention scores and per-head scores for each layer as edge properties in a NetworkX graph and exports to GraphML.

    Args:
        edge_index (torch.Tensor): Common edge index tensor of shape [2, num_edges].
        attention_weights (list): List of tuples (edge_index, att_scores) for each layer.
        input_dir (str): Directory to save the GraphML file.
        graph_name (str): Name of the GraphML file to save.

    Returns:
        None
    """
    # Convert edge index to numpy for processing
    edge_index_np = edge_index.cpu().numpy()

    # Initialize a directed graph and add edges
    G = nx.DiGraph()  # Use DiGraph for directed graphs, or nx.Graph() for undirected graphs
    for src, tgt in edge_index_np.T:
        G.add_edge(src, tgt)
        

    attns = []
    # Add mean and per-head attention scores for each layer as edge properties
    for layer_idx, (_, att_scores) in enumerate(attention_weights):
        att_scores_np = att_scores.detach().cpu().numpy()  # Convert to numpy
        att_scores_mean = att_scores_np.mean(axis=1)  # Compute mean attention across heads
        attns.append(att_scores_mean)
        num_heads = att_scores_np.shape[1]

        for (src, tgt), att_mean, att_heads in zip(edge_index_np.T, att_scores_mean, att_scores_np):
            # Add layer-specific mean attention as an edge attribute
            G[src][tgt][f"layer_{layer_idx+1}_mean_attention"] = att_mean

            # Add per-head attention scores as attributes
            for head_idx, att_score in enumerate(att_heads):
                G[src][tgt][f"layer_{layer_idx+1}_head_{head_idx+1}_attention"] = att_score
    
    # get the mean attention scores for each edge
    attns = torch.tensor(attns).mean(dim=0)
    attns = attns.detach().cpu().numpy()
    # Add mean attention scores for each edge
    for (src, tgt), attn in zip(edge_index_np.T, attns):
        G[src][tgt]["mean_attention"] = attn

    # Save the graph to a GraphML file
    os.makedirs(input_dir, exist_ok=True)
    output_path = os.path.join(input_dir, graph_name)
    nx.write_graphml(G, output_path)

    print(f"Graph exported successfully to {output_path}.")
