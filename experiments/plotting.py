import os
import torch
import seaborn as sns
import matplotlib.pyplot as plt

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
                plot_filename = f"{save_path}_sample{sample_idx}_head{head_idx}.png"
                plt.savefig(plot_filename, dpi=300)
            else:
                plt.show()

            plt.close()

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
