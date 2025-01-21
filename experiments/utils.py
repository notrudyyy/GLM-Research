import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
import torch
import os
import numpy as np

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

def compute_attention_scores(attention_outputs, token_id, output_dir, gnn_tokens=(0,0)):
    """
    Computes attention scores for a specific token ID and saves heatmaps as images.

    Parameters:
        attention_outputs (numpy.ndarray): Attention outputs of shape [num_layers, num_heads, num_tokens, num_tokens].
        token_id (int): The token index to compute attention scores for.
        output_dir (str): Directory where the plots will be saved.
        gnn_tokens (tuple): Tuple of start and end token indices for the GNN tokens.
    Returns:
        dict: A dictionary containing:
              - 'token_attention': [num_layers, num_heads] matrix of attention scores for the token.
              - 'avg_across_heads': [num_layers] array, average attention to the token across heads.
              - 'avg_across_layers': [num_heads] array, average attention to the token across layers.
    """
    num_layers, num_heads, num_tokens, _ = attention_outputs.shape
    if token_id >= num_tokens:
        raise ValueError(f"token_id {token_id} is out of bounds for num_tokens {num_tokens}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract attention scores for the token across all layers and heads
    token_attention = attention_outputs[:, :, :, token_id]  # Shape: [num_layers, num_heads, num_tokens]
    token_attention_mean = np.mean(token_attention, axis=-1)  # Shape: [num_layers, num_heads] (mean of attention given to the token)

    # Compute averages
    avg_across_heads = np.mean(token_attention_mean, axis=1)  # Shape: [num_layers]
    avg_across_layers = np.mean(token_attention_mean, axis=0)  # Shape: [num_heads]
    
    if gnn_tokens != (0,0):
        gnn_id_start, gnn_id_end = gnn_tokens
    
    if token_id >= gnn_id_start and token_id <= gnn_id_end:
        token_id = f"{token_id}-gnn-{token_id - gnn_id_start}"
    else:
        token_id = f"{token_id}-text"

    # Plot heatmap of attention scores
    plt.figure(figsize=(12, 6))
    sns.heatmap(token_attention_mean, annot=False, cmap="coolwarm", cbar=True, vmin=0, vmax=1)
    plt.title(f"Attention Given to Token {token_id}")
    plt.xlabel("Heads")
    plt.ylabel("Layers")
    heatmap_path = os.path.join(output_dir, f"token_{token_id}_attention_heatmap.png")
    plt.savefig(heatmap_path)
    plt.close()

    # Plot averages across heads
    plt.figure(figsize=(8, 4))
    plt.plot(avg_across_heads, marker='o')
    plt.title(f"Average Attention Across Heads for Token {token_id}")
    plt.xlabel("Layers")
    plt.ylabel("Average Attention")
    plt.grid()
    avg_heads_path = os.path.join(output_dir, f"token_{token_id}_avg_across_heads.png")
    plt.savefig(avg_heads_path)
    plt.close()

    # Plot averages across layers
    plt.figure(figsize=(8, 4))
    plt.plot(avg_across_layers, marker='o')
    plt.title(f"Average Attention Across Layers for Token {token_id}")
    plt.xlabel("Heads")
    plt.ylabel("Average Attention")
    plt.grid()
    avg_layers_path = os.path.join(output_dir, f"token_{token_id}_avg_across_layers.png")
    plt.savefig(avg_layers_path)
    plt.close()

    return {
        "token_attention": token_attention_mean,
        "avg_across_heads": avg_across_heads,
        "avg_across_layers": avg_across_layers,
        "overall_attention": np.mean(avg_across_layers)
    }