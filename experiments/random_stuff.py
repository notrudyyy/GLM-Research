import json
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load data from JSON file
with open("/home/akshit.sinha/multimodal_explainability/logs_and_plots/logs/attentions_Llama-2-7b-chat-hf_bace.json", "r") as f:
    data = json.load(f)

# Extract attention values
layers = list(range(len(data["layerwise"])))
types = ['average', 'max']
categories = ['graph', 'text']

# Create a 2D array for the heatmap: rows = layers, cols = (type, category)
heatmap_data = np.zeros((len(layers), len(types) * len(categories)))

for layer in layers:
    heatmap_data[layer, 0] = data["layerwise"][str(layer)]["average"]["graph"]
    heatmap_data[layer, 1] = data["layerwise"][str(layer)]["average"]["text"]
    heatmap_data[layer, 2] = data["layerwise"][str(layer)]["max"]["graph"]
    heatmap_data[layer, 3] = data["layerwise"][str(layer)]["max"]["text"]

# Plot heatmap
plt.figure(figsize=(10, 6))

# log scale
log_data = np.log(heatmap_data + 1e-6)

sns.heatmap(
    log_data,
    annot=heatmap_data,
    fmt=".4f",
    cmap="YlGnBu",
    xticklabels=[f"{t}-{c}" for t in types for c in categories],
    yticklabels=[f"Layer {i}" for i in layers],
    cbar=False
)
plt.title("Heatmap of Attention Values - Llama")
plt.xlabel("Type (Category)")
plt.ylabel("Layer")
plt.tight_layout()
plt.savefig('temp_llama.png')

heads = list(range(len(data["headwise"])))
heatmap_data_heads = np.zeros((len(heads), len(types) * len(categories)))
# 12 heads, 4 columns (avg-graph, avg-text, max-graph, max-text)

for head in heads:
    heatmap_data_heads[head, 0] = data["headwise"][str(head)]["average"]["graph"]
    heatmap_data_heads[head, 1] = data["headwise"][str(head)]["average"]["text"]
    heatmap_data_heads[head, 2] = data["headwise"][str(head)]["max"]["graph"]
    heatmap_data_heads[head, 3] = data["headwise"][str(head)]["max"]["text"]

# Plot heatmap
plt.figure(figsize=(10, 6))

# log scale
log_data = np.log(heatmap_data_heads + 1e-6)

sns.heatmap(
    log_data,
    annot=heatmap_data_heads,
    fmt=".4f",
    cmap="YlGnBu",
    xticklabels=[f"{t}-{c}" for t in types for c in categories],
    yticklabels=[f"Head {i}" for i in layers],
    cbar=False
)

plt.title("Heatmap of Attention Values - Llama")
plt.xlabel("Type (Category)")
plt.ylabel("Head")
plt.tight_layout()
plt.savefig('temp_heads_llama.png')
