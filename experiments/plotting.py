import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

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

# Example Usage
# attn_matrix = np.random.rand(1, 32, 141, 141)  # Dummy data
# plot_attention_layer(attn_matrix, layer_name="Layer 1")
