import os
import json
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

BASE_DIR = "explanations/microsoft/Phi-3.5-mini-instruct/cora/"
MAX_TOKENS = 14  # Only first 14 tokens


'''
Plotting per class, per example, per bos and graph token, 
average attention received,
which is averaged across (seq_len - token_position)
'''

def load_and_compute_token_attn(base_dir):

    class_to_token_attn = defaultdict(list)

    for class_name in os.listdir(BASE_DIR):
        class_dir = os.path.join(BASE_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue
        
        for fname in os.listdir(class_dir):
            if fname.endswith(".json"):
                with open(os.path.join(class_dir, fname)) as f:
                    data = json.load(f)
                    attn = data.get("attention")
                    if not attn:
                        continue

                    # Create a MAX_TOKENS x MAX_TOKENS matrix.
                    # If the attention in the file is stored as a list of lists in lower triangular form,
                    # we pad each row to MAX_TOKENS length.
                    attn_tensor = torch.zeros((MAX_TOKENS, MAX_TOKENS))
                    for i, row in enumerate(attn[:MAX_TOKENS]):
                        length = min(len(row), MAX_TOKENS)
                        attn_tensor[i, :length] = torch.tensor(row[:length])
                    
                    # For each token position j, average the column values from row j to MAX_TOKENS-1.
                    token_avg = []
                    for j in range(MAX_TOKENS):
                        # Only consider rows j to MAX_TOKENS-1 (since it's lower-triangular)
                        if MAX_TOKENS - j > 0:
                            col_sum = attn_tensor[j:MAX_TOKENS, j].sum().item()
                            avg_val = col_sum / (MAX_TOKENS - j)
                        else:
                            avg_val = 0.0
                        token_avg.append(avg_val)

                    # Append the computed 14-value vector for this example.
                    class_to_token_attn[class_name].append(token_avg)
    return class_to_token_attn

def plot_token_attn_heatmaps(class_to_token_attn):
    """
    Plot a heatmap per class where:
      - x-axis: token positions 1 to 14
      - y-axis: example index (each row is one example's computed token averages)
    """
    os.makedirs("explanation_plots", exist_ok=True)
    for class_name, attn_vectors in class_to_token_attn.items():
        if not attn_vectors:
            continue
        
        # Convert list of vectors into a tensor (or 2D array); shape: (num_examples, 14)
        matrix = torch.tensor(attn_vectors)  # Each row is an example, columns are token positions
        
        plt.figure(figsize=(max(6, matrix.shape[0] / 2), 6))
        # Create a heatmap; note: x-axis tokens (1-14) and y-axis each example row.
        sns.heatmap(matrix.numpy(), cmap="viridis", xticklabels=list(range(1, MAX_TOKENS+1)),
                    yticklabels=range(1, matrix.shape[0] + 1))
        plt.title(f"Avg Received Token Attention - Class '{class_name}'")
        plt.xlabel("Token Position (1-14)")
        plt.ylabel("Example Index")
        plt.tight_layout()
        plt.savefig(f"explanation_plots/token_received_attn_{class_name}.png")
        plt.close()

if __name__ == "__main__":
    print("Loading JSON files and computing average received attention per token...")
    token_attn_data = load_and_compute_token_attn(BASE_DIR)
    print("Plotting heatmaps for each class...")
    plot_token_attn_heatmaps(token_attn_data)
    print("Done! Check the 'explanation_plots/' directory for the heatmaps.")
