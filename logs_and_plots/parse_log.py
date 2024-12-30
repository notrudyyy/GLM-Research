import matplotlib.pyplot as plt

# Parse the data
epochs = []
losses = []
val_aucs = []

# Parse each line
with open("llama_bbbp_pernode_0to30.txt", "r") as f:
    for line in f.read().split('\n'):
        parts = line.split(',')
        epoch = int(parts[0].split()[1][:-1])
        loss = float(parts[0].split('=')[1])
        val_auc = float(parts[1].split('=')[1])
        
        epochs.append(epoch)
        losses.append(loss)
        val_aucs.append(val_auc)

# Create the plot
plt.figure(figsize=(12, 6))

# Plot both metrics
plt.plot(epochs, losses, 'b-', label='Training Loss')
plt.plot(epochs, val_aucs, 'r-', label='Validation AUC')

# Add labels and title
plt.xlabel('Epoch')
plt.ylabel('Value')
plt.title('Projector For Llama+BBBP with tokens per node')
plt.legend()

# Add grid for better readability
plt.grid(True, linestyle='--', alpha=0.7)

# Ensure a tight layout
plt.tight_layout()

# Show the plot
plt.savefig("llama_bbbp_pernode.png")