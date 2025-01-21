import os
import gc
import torch
import seaborn as sns
import matplotlib.pyplot as plt

from tqdm import tqdm


def plot_embeddings(embeddings, labels=None, save_path=None):
    """
    Plots the embeddings in 2D using PCA and saves the plot to a file.

    Parameters:
        embeddings (np.ndarray): The embeddings to plot.
        labels (np.ndarray or None): The labels for each embedding.
        save_path (str or None): Path to save the plot. If None, displays the plot interactively.
    """

    # Import PCA
    from sklearn.decomposition import PCA
    
    
    # if squeeze needed
    if embeddings.shape[0] == 1:
        embeddings = embeddings.squeeze(0)
    
    print("Embeddings shape:")
    print(embeddings.shape)

    # Reduce dimensionality to 2D
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)

    # Create plot
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=labels, cmap="tab10")
    if labels is not None:
        plt.colorbar(scatter)
    plt.title("PCA Visualization of Embeddings")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
    else:
        plt.show()

    plt.close()
    
# Function to plot attentions for one layer
def plot_attention_layer(attn_matrix, layer_name="Layer", save_path=None):
    """
    Plots the attention matrix for a given layer with multiple attention heads.

    Parameters:
        attn_matrix (np.ndarray): The attention matrix of shape (num_samples, num_heads, seq_len, seq_len).
        layer_name (str): Name of the layer (used in the title of the plots).
        save_path (str or None): Path to save the plots. If None, displays the plots interactively.
    """
    # Validate input shape
    assert len(attn_matrix.shape) == 4, "Expected attn_matrix shape: (num_samples, num_heads, seq_len, seq_len)"
    num_samples, num_heads, seq_len, _ = attn_matrix.shape
    assert seq_len == attn_matrix.shape[3], "Last two dimensions must be square (seq_len, seq_len)"
    
    if save_path:
        save_path = os.path.join(save_path, layer_name)

    # Create plots
    for sample_idx in range(num_samples):
        for head_idx in range(num_heads):
            plt.figure(figsize=(10, 8))
            sns.heatmap(
                attn_matrix[sample_idx, head_idx],
                cmap="coolwarm",
                cbar=True,
                square=True,
                vmin=0,
                vmax=1,
                cbar_kws={"shrink": 0.8},
            )
            plt.title(f"{layer_name} - Sample {sample_idx}, Head {head_idx}", fontsize=14)
            plt.xlabel("Token Index")
            plt.ylabel("Token Index")

            if save_path:
                os.makedirs(save_path, exist_ok=True)
                plot_filename = f"{save_path}/sample{sample_idx}_head{head_idx}.png"
                plt.savefig(plot_filename, dpi=300)
            else:
                plt.show()

            plt.close()

def analyze_attention(
    attention_weights, # (layers, heads, seqlen, seqlen)
    gnn_token_mask,
    text_token_mask,
    layer_indices,
    history,
):
    if history is None:
        history = {
            'mean_gnn_to_text': [],
            'mean_text_to_text': [],
            # 'max_gnn_to_text': [],
            # 'max_text_to_text': []
        }

    if layer_indices == "all":
        layer_indices = list(range(attention_weights.size(0)))
    elif layer_indices == "last":
        layer_indices = -1
    
    history["mean_gnn_to_text"].append(torch.mean(attention_weights[layer_indices, :, -1][..., gnn_token_mask]).item())
    history["mean_text_to_text"].append(torch.mean(attention_weights[layer_indices, :, -1][..., text_token_mask]).item())
    # history["max_gnn_to_text"].append(torch.max(attention_weights[layer_indices, :, -1][..., gnn_token_mask]).item())
    # history["max_text_to_text"].append(torch.max(attention_weights[layer_indices, :, -1][..., text_token_mask]).item())

    return history

def plot_attention_patterns(history, save_path):
    plt.clf()
    plt.xlabel("Tokens generated")
    plt.ylabel("Average attention")
    for key in history.keys():
        plt.plot(list(range(len(history[key]))), history[key], label=" ".join(k.capitalize() for k in key.split("_")))
    plt.legend()
    plt.savefig(save_path, dpi=300)

def generate_and_analyze(model, gnn_data, initial_llm_data, tokenizer, max_tokens=128):
    history = None
    current_data = initial_llm_data.copy()
    
    for _ in tqdm(range(max_tokens)):
        with torch.no_grad():
            outputs = model(gnn_data, current_data.copy(), return_attentions=True)
        
        # Get the next token
        next_token = outputs.logits[:, -1, :].argmax(dim=-1)
        
        # Get GNN and text token indices
        gnn_token_idxs = torch.argwhere(current_data['input_ids'].flatten() == len(tokenizer)-1).flatten()
        text_token_idxs = torch.argwhere(current_data['input_ids'].flatten() != len(tokenizer)-1).flatten()
        
        # Analyze attention patterns
        history = analyze_attention(
            attention_weights=torch.stack(outputs.attentions).squeeze(1),
            gnn_token_mask=gnn_token_idxs,
            text_token_mask=text_token_idxs,
            layer_indices="last",
            history=history
        )
        
        # Update the input ids and attention mask
        current_data['input_ids'] = torch.cat([current_data['input_ids'], next_token.unsqueeze(0)], dim=1)
        current_data['attention_mask'] = torch.cat([
            current_data['attention_mask'],
            torch.ones((1, 1), device=current_data['attention_mask'].device)
        ], dim=1)

        # Stop if we generate an EOS token
        if next_token.item() == tokenizer.eos_token_id:
            break

        gc.collect()
        torch.cuda.empty_cache()
    
    return history, current_data

# To plot per head each of the 6
def plot_tokenwise_averages(attentions, gnn_token_idxs, text_token_idxs):
    text2gnn = {head_idx:{"avg":[], "std":[]} for head_idx in range(attentions[0].shape[1])}
    gnn2text = {head_idx:{"avg":[], "std":[]} for head_idx in range(attentions[0].shape[1])}
    text2text = {head_idx:{"avg":[], "std":[]} for head_idx in range(attentions[0].shape[1])}
    text2text_noself = {head_idx:{"avg":[], "std":[]} for head_idx in range(attentions[0].shape[1])}
    gnn2gnn = {head_idx:{"avg":[], "std":[]} for head_idx in range(attentions[0].shape[1])}
    gnn2gnn_noself = {head_idx:{"avg":[], "std":[]} for head_idx in range(attentions[0].shape[1])}

    text2text_non_diag_elems = [i for i in range(text_token_idxs.shape[0]*text_token_idxs.shape[0]) if i%(text_token_idxs.shape[0]+1)!=0]
    gnn2gnn_non_diag_elems = [i for i in range(gnn_token_idxs.shape[0]*gnn_token_idxs.shape[0]) if i%(gnn_token_idxs.shape[0]+1)!=0]

    for layer_attention in attentions:
        for head_idx in range(layer_attention.shape[1]):
            text2gnn_vals = layer_attention[0, head_idx, text_token_idxs][:, gnn_token_idxs]
            text2gnn[head_idx]["avg"].append(torch.mean(text2gnn_vals))
            text2gnn[head_idx]["std"].append(torch.std(text2gnn_vals))

            gnn2text_vals = layer_attention[0, head_idx, gnn_token_idxs][:, text_token_idxs]
            gnn2text[head_idx]["avg"].append(torch.mean(gnn2text_vals))
            gnn2text[head_idx]["std"].append(torch.std(gnn2text_vals))

            text2text_vals = layer_attention[0, head_idx, text_token_idxs][:, text_token_idxs]
            text2text[head_idx]["avg"].append(torch.mean(text2text_vals))
            text2text[head_idx]["std"].append(torch.std(text2text_vals))

            gnn2gnn_vals = layer_attention[0, head_idx, gnn_token_idxs][:, gnn_token_idxs]
            gnn2gnn[head_idx]["avg"].append(torch.mean(gnn2gnn_vals))
            gnn2gnn[head_idx]["std"].append(torch.std(gnn2gnn_vals))

            text2text_noself_vals = text2text_vals.flatten()[text2text_non_diag_elems]
            text2text_noself[head_idx]["avg"].append(torch.mean(text2text_noself_vals))
            text2text_noself[head_idx]["std"].append(torch.std(text2text_noself_vals))

            gnn2gnn_noself_vals = gnn2gnn_vals.flatten()[gnn2gnn_non_diag_elems]
            gnn2gnn_noself[head_idx]["avg"].append(torch.mean(gnn2gnn_noself_vals))
            gnn2gnn_noself[head_idx]["std"].append(torch.std(gnn2gnn_noself_vals))

    attention_data = {
        'text2gnn': text2gnn,
        'gnn2text': gnn2text,
        'text2text': text2text,
        'text2text_noself': text2text_noself,
        'gnn2gnn': gnn2gnn,
        'gnn2gnn_noself': gnn2gnn_noself
    }

    # Plot all attention patterns for each head
    num_heads = len(text2gnn.keys())
    num_rows = (num_heads + 2) // 3  # Calculate number of rows needed
    plt.figure(figsize=(20, 6 * num_rows))

    colors = {
        'text2gnn': '#1f77b4',
        'gnn2text': '#ff7f0e',
        'text2text': '#2ca02c',
        'text2text_noself': '#d62728',
        'gnn2gnn': '#9467bd',
        'gnn2gnn_noself': '#8c564b'
    }

    for head_idx in range(num_heads):
        plt.subplot(num_rows, 3, head_idx + 1)
        
        for pattern in attention_data.keys():
            # Convert to numpy for plotting
            avg_values = torch.stack(attention_data[pattern][head_idx]['avg']).numpy(force=True)
            std_values = torch.stack(attention_data[pattern][head_idx]['std']).numpy(force=True)
            x = range(len(avg_values))
            
            # Plot average line
            line = plt.plot(x, avg_values, label=pattern, color=colors[pattern])[0]
            
            # Fill between average ± standard deviation
            plt.fill_between(x, 
                           avg_values - std_values, 
                           avg_values + std_values, 
                           alpha=0.1,
                           color=line.get_color())
        
        plt.title(f'Head {head_idx}')
        plt.xlabel('Layer Index')
        plt.ylabel('Attention Value')
        if head_idx == 0:  # Only show legend for first subplot to avoid clutter
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
    plt.suptitle('Attention Patterns Across Heads', y=1.02, fontsize=16)
    plt.tight_layout()
    plt.savefig("../logs_and_plots/plots/tokvstok_attns_all.png", 
                bbox_inches='tight', 
                dpi=300)
    plt.close()



# To plot each head for each of the 6
# def plot_tokenwise_averages(attentions, gnn_token_idxs, text_token_idxs):
#     text2gnn = {head_idx:{"avg":[], "std":[]} for head_idx in range(attentions[0].shape[1])}
#     gnn2text = {head_idx:{"avg":[], "std":[]} for head_idx in range(attentions[0].shape[1])}
#     text2text = {head_idx:{"avg":[], "std":[]} for head_idx in range(attentions[0].shape[1])}
#     text2text_noself = {head_idx:{"avg":[], "std":[]} for head_idx in range(attentions[0].shape[1])}
#     gnn2gnn = {head_idx:{"avg":[], "std":[]} for head_idx in range(attentions[0].shape[1])}
#     gnn2gnn_noself = {head_idx:{"avg":[], "std":[]} for head_idx in range(attentions[0].shape[1])}

#     text2text_non_diag_elems = [i for i in range(text_token_idxs.shape[0]*text_token_idxs.shape[0]) if i%(text_token_idxs.shape[0]+1)!=0]
#     gnn2gnn_non_diag_elems = [i for i in range(gnn_token_idxs.shape[0]*gnn_token_idxs.shape[0]) if i%(gnn_token_idxs.shape[0]+1)!=0]

#     for layer_attention in attentions:
#         for head_idx in range(layer_attention.shape[1]):
#             # Calculate mean and std for text2gnn
#             text2gnn_vals = layer_attention[0, head_idx, text_token_idxs][:, gnn_token_idxs]
#             text2gnn[head_idx]["avg"].append(torch.mean(text2gnn_vals))
#             text2gnn[head_idx]["std"].append(torch.std(text2gnn_vals))

#             # Calculate mean and std for gnn2text
#             gnn2text_vals = layer_attention[0, head_idx, gnn_token_idxs][:, text_token_idxs]
#             gnn2text[head_idx]["avg"].append(torch.mean(gnn2text_vals))
#             gnn2text[head_idx]["std"].append(torch.std(gnn2text_vals))

#             # Calculate mean and std for text2text
#             text2text_vals = layer_attention[0, head_idx, text_token_idxs][:, text_token_idxs]
#             text2text[head_idx]["avg"].append(torch.mean(text2text_vals))
#             text2text[head_idx]["std"].append(torch.std(text2text_vals))

#             # Calculate mean and std for gnn2gnn
#             gnn2gnn_vals = layer_attention[0, head_idx, gnn_token_idxs][:, gnn_token_idxs]
#             gnn2gnn[head_idx]["avg"].append(torch.mean(gnn2gnn_vals))
#             gnn2gnn[head_idx]["std"].append(torch.std(gnn2gnn_vals))

#             # Calculate mean and std for text2text_noself
#             text2text_noself_vals = text2text_vals.flatten()[text2text_non_diag_elems]
#             text2text_noself[head_idx]["avg"].append(torch.mean(text2text_noself_vals))
#             text2text_noself[head_idx]["std"].append(torch.std(text2text_noself_vals))

#             # Calculate mean and std for gnn2gnn_noself
#             gnn2gnn_noself_vals = gnn2gnn_vals.flatten()[gnn2gnn_non_diag_elems]
#             gnn2gnn_noself[head_idx]["avg"].append(torch.mean(gnn2gnn_noself_vals))
#             gnn2gnn_noself[head_idx]["std"].append(torch.std(gnn2gnn_noself_vals))

#     attention_data = {
#         'text2gnn': text2gnn,
#         'gnn2text': gnn2text,
#         'text2text': text2text,
#         'text2text_noself': text2text_noself,
#         'gnn2gnn': gnn2gnn,
#         'gnn2gnn_noself': gnn2gnn_noself
#     }

#     def plot_attention_type(data_dict, attention_type, num_heads):
#         num_rows = (num_heads + 2) // 3  # Calculate number of rows needed
#         plt.figure(figsize=(15, 5 * num_rows))
        
#         for head_idx in range(num_heads):
#             plt.subplot(num_rows, 3, head_idx + 1)
            
#             # Convert to numpy for plotting
#             avg_values = torch.stack(data_dict[attention_type][head_idx]['avg']).numpy(force=True)
#             std_values = torch.stack(data_dict[attention_type][head_idx]['std']).numpy(force=True)
#             x = range(len(avg_values))
            
#             # Plot average line
#             sns.lineplot(x=x, y=avg_values, label='Average')
            
#             # Fill between average ± standard deviation
#             plt.fill_between(x, 
#                            avg_values - std_values, 
#                            avg_values + std_values, 
#                            alpha=0.2,
#                            label='±1 std dev')
            
#             plt.title(f'Head {head_idx}')
#             plt.xlabel('Layer Index')
#             plt.ylabel('Attention Value')
#             plt.legend()
        
#         plt.suptitle(f'{attention_type} Attention Pattern', y=1.02, fontsize=16)
#         plt.tight_layout()
#         plt.savefig(f"../logs_and_plots/plots/tokvstok_attns_{attention_type}.png", 
#                     bbox_inches='tight')
#         plt.close()

#     # Plot each attention type separately
#     num_heads = len(text2gnn.keys())
#     for attention_type in attention_data.keys():
#         plot_attention_type(attention_data, attention_type, num_heads)

# Example Usage
# attn_matrix = np.random.rand(1, 32, 141, 141)  # Dummy data
# plot_attention_layer(attn_matrix, layer_name="Layer 1")
