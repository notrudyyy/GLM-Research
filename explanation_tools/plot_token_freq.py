import os
import json
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict, Counter

# Base directory where your JSON files are stored (organized by class)
BASE_DIR = "explanations/microsoft/Phi-3.5-mini-instruct/cora/"

def load_token_frequencies(base_dir):
    """
    For each JSON file in each class folder:
      - Load the "prob_lens" field (a dictionary with keys like "layer_0", "layer_1", …).
      - For each layer (iterated in sorted order):
          • Skip BOS tokens (indices 0-3).
          • For tokens at positions 4 to 13 (graph tokens), update the graph counter.
          • For tokens at positions 14 onward (text tokens), update the text counter.
    Returns two dictionaries (one per class) mapping class names to their graph and text token counters.
    """
    class_graph_counter = defaultdict(Counter)
    class_text_counter = defaultdict(Counter)
    
    for class_name in os.listdir(base_dir):
        class_dir = os.path.join(base_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if not fname.endswith(".json"):
                continue
            file_path = os.path.join(class_dir, fname)
            with open(file_path) as f:
                data = json.load(f)
                prob_lens = data.get("prob_lens", {})
                if not isinstance(prob_lens, dict):
                    continue

                # Sort layers by their numeric index extracted from keys like "layer_0", "layer_1", etc.
                sorted_layers = sorted(prob_lens.items(), key=lambda kv: int(kv[0].split('_')[-1]))
                for layer_key, token_list in sorted_layers:
                    # token_list is expected to be a list of pairs: [token, probability_value]
                    for idx, token_info in enumerate(token_list):
                        # Ignore BOS tokens (indices 0 to 3)
                        if idx < 4:
                            continue
                        token_str = token_info[0]  # The token string is the first element.
                        if 4 <= idx < 14:
                            # Graph tokens: indices 4 to 13 (10 tokens)
                            class_graph_counter[class_name][token_str] += 1
                        elif idx >= 14:
                            # Text tokens: all tokens from index 14 onward
                            class_text_counter[class_name][token_str] += 1
    return class_graph_counter, class_text_counter

def plot_top20_token_freq(class_graph_counter, class_text_counter):
    """
    For each class:
      - Extract the top 20 tokens (by frequency) from the graph and text counters.
      - For rank 1 to 20, display two bars:
          • One for the graph token frequency
          • One for the text token frequency.
      - Annotate each bar with its token (rotated for readability).
    Saves the plot for each class in the "plots" directory.
    """
    os.makedirs("explanation_plots", exist_ok=True)
    num_ranks = 20
    for class_name in class_graph_counter.keys():
        graph_counter = class_graph_counter[class_name]
        text_counter = class_text_counter[class_name]
        
        # Get top 20 tokens for both graph and text categories.
        top_graph = graph_counter.most_common(num_ranks)
        top_text = text_counter.most_common(num_ranks)
        
        # Pad with empty strings and zeros if less than 20 tokens exist.
        graph_tokens = [token for token, freq in top_graph] + [""] * (num_ranks - len(top_graph))
        graph_freqs  = [freq  for token, freq in top_graph] + [0] * (num_ranks - len(top_graph))
        text_tokens  = [token for token, freq in top_text] + [""] * (num_ranks - len(top_text))
        text_freqs   = [freq  for token, freq in top_text] + [0] * (num_ranks - len(top_text))
        
        ranks = np.arange(1, num_ranks + 1)
        bar_width = 0.35
        
        plt.figure(figsize=(14, 6))
        # Plot grouped bars: left bar for graph tokens, right bar for text tokens.
        plt.bar(ranks - bar_width/2, graph_freqs, width=bar_width, label='Graph Tokens', color='skyblue')
        plt.bar(ranks + bar_width/2, text_freqs, width=bar_width, label='Text Tokens', color='salmon')
        plt.xlabel("Rank")
        plt.ylabel("Frequency")
        plt.title(f"Top 20 Token Frequencies (Graph vs Text) - Class '{class_name}'")
        plt.xticks(ranks, ranks)
        plt.legend()
        
        # Annotate bars with token strings.
        for i, (gtoken, gfreq) in enumerate(zip(graph_tokens, graph_freqs)):
            if gtoken:
                plt.text(ranks[i] - bar_width/2, gfreq + 0.5, gtoken, ha='center', va='bottom', fontsize=9, rotation=90)
        for i, (ttoken, tfreq) in enumerate(zip(text_tokens, text_freqs)):
            if ttoken:
                plt.text(ranks[i] + bar_width/2, tfreq + 0.5, ttoken, ha='center', va='bottom', fontsize=9, rotation=90)
        
        plt.tight_layout()
        plt.savefig(f"explanation_plots/top20_tokens_{class_name}.png")
        plt.close()

if __name__ == "__main__":
    print("Processing token frequencies...")
    graph_counter, text_counter = load_token_frequencies(BASE_DIR)
    print("Plotting top 20 token frequency charts (Graph vs Text) for each class...")
    plot_top20_token_freq(graph_counter, text_counter)
    print("Done! Check the 'explanation_plots/' directory for the generated plots.")
