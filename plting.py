import json
import os
import matplotlib.pyplot as plt
import seaborn as sns

file_name = "attentions/bace/attention_scores_seed_0_random_filler.json"

# Load the JSON file
with open(file_name, "r") as f:
    data = json.load(f)

# Extract sample indices and attention values
samples = list(data.keys())
graph_attn = [data[s]["mean_graph_token_attn"] for s in samples]
text_attn = [data[s]["mean_text_token_attn"] for s in samples]

# Convert sample indices to integers for proper sorting
samples = list(map(int, samples))

# Set Seaborn style
sns.set_theme(style="whitegrid")
plt.figure(figsize=(10, 5))

# Plot the data
plt.plot(samples, graph_attn, marker="o", linestyle="-", label="Graph Token Attention", color="royalblue")
plt.plot(samples, text_attn, marker="s", linestyle="--", label="Text Token Attention", color="crimson")
plt.ylim(0, 1)
# Labels and title
plt.xlabel("Sample Index", fontsize=12)
plt.ylabel("Mean Attention Score", fontsize=12)
plt.title("Mean Graph vs. Text Token Attention", fontsize=14)
plt.legend()

# Beautify the plot
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
sns.despine()
plt.grid(True, linestyle="--", alpha=0.6)

# Show the plot
plt.savefig(f"plts/{os.path.basename(file_name).replace('.json', '.png')}")
