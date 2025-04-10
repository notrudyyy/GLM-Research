import os
import json
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# Set the base directory and expected number of layers.
BASE_DIR = "explanations/microsoft/Phi-3.5-mini-instruct/cora/"
NUM_LAYERS = 32

def load_layerwise_probs(base_dir):
    """
    For each JSON file in each class folder:
      - Read the "prob_lens" field (which is a dictionary with keys like "layer_0", "layer_1", ...).
      - For each layer, extract the list of token probability pairs.
      - Compute:
            graph_avg  = mean(probabilities for tokens 5 to 14)   (indices 4 to 13)
            text_avg   = mean(probabilities for tokens 15 onward)   (index 14 onward)
      - Only use files that have exactly NUM_LAYERS (32) layers and at least 14 tokens per layer.
      
    Returns:
        Dictionary mapping class_name to a list of examples,
        where each example is a list of 32 pairs [graph_avg, text_avg] (ordered by layer number).
    """
    class_layerwise = defaultdict(list)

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

                # Sort layers using numeric order extracted from keys like "layer_0", "layer_1", ...
                sorted_layers = sorted(prob_lens.items(), key=lambda kv: int(kv[0].split('_')[-1]))
                # Only proceed if we have exactly NUM_LAYERS layers.
                if len(sorted_layers) < NUM_LAYERS:
                    continue

                file_layer_probs = []
                valid_file = True
                # Process only first NUM_LAYERS layers.
                for i in range(NUM_LAYERS):
                    layer_key, token_list = sorted_layers[i]
                    # Each token_list should be a list of pairs like [token_str, probability_value]
                    if len(token_list) < 14:
                        valid_file = False
                        break
                    # Extract only the probability values (assuming the second element of each pair is the probability)
                    try:
                        probs = [float(token_info[1]) for token_info in token_list]
                    except (IndexError, ValueError):
                        valid_file = False
                        break

                    # Compute average probabilities:
                    graph_avg = np.mean(probs[4:14])  # tokens 5-14 (indices 4 to 13)
                    # Ensure there are text tokens beyond index 13.
                    text_avg = np.mean(probs[14:]) if len(probs) > 14 else np.nan

                    file_layer_probs.append([graph_avg, text_avg])
                if valid_file and len(file_layer_probs) == NUM_LAYERS:
                    class_layerwise[class_name].append(file_layer_probs)
    return class_layerwise

def plot_layerwise_prob_comparison(class_layerwise):
    """
    For each class, average the per-layer [graph_avg, text_avg] probabilities over all examples.
    Then plot a grouped bar chart for the 32 layers,
    where each layer shows two bars (one for graph tokens and one for text tokens).
    """
    os.makedirs("explanation_plots", exist_ok=True)
    for class_name, examples in class_layerwise.items():
        # Convert list of examples to a numpy array with shape: (num_examples, NUM_LAYERS, 2)
        arr = np.array(examples)
        # Average over examples for each layer: resulting in shape (NUM_LAYERS, 2)
        avg_layerwise = np.mean(arr, axis=0)
        layers = np.arange(NUM_LAYERS)
        graph_avgs = avg_layerwise[:, 0]
        text_avgs = avg_layerwise[:, 1]

        bar_width = 0.4
        plt.figure(figsize=(12, 6))
        plt.bar(layers - bar_width/2, graph_avgs, width=bar_width, label='Graph Tokens Avg', alpha=0.8)
        plt.bar(layers + bar_width/2, text_avgs, width=bar_width, label='Text Tokens Avg', alpha=0.8)
        plt.xlabel("Layer")
        plt.ylabel("Average Probability")
        plt.title(f"Layerwise Graph vs Text Token Probabilities - Class '{class_name}'")
        plt.xticks(layers, layers + 1)  # Display layer numbers 1 to 32
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.tight_layout()
        plt.savefig(f"explanation_plots/probabilities_layerwise_{class_name}.png")
        plt.close()

if __name__ == "__main__":
    print("Loading and processing layerwise probabilities...")
    class_layerwise = load_layerwise_probs(BASE_DIR)
    print("Plotting layerwise probability comparisons...")
    plot_layerwise_prob_comparison(class_layerwise)
    print("Done! Check the 'explanation_plots/' directory for the generated plots.")
