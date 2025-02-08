from absl import flags

FLAGS = flags.FLAGS

# Model selection
flags.DEFINE_enum("model", "GLM", ["GNN", "GLM"], "Model to train.")
flags.DEFINE_string("llm", "meta-llama/Llama-2-7b-chat-hf", "LLM to use.")

# Model architecture
flags.DEFINE_enum("gnn", "GCN", ["GAT", "GCN"], "GNN layer to use.")
flags.DEFINE_integer("hidden_dim", 128, "Hidden dimension of the GNN model.")
flags.DEFINE_integer("num_layers", 3, "Number of GNN layers.")
flags.DEFINE_integer("num_heads", 1, "Number of attention heads.")

# task level
flags.DEFINE_enum("task", "graph", ["node", "graph"], "Task to train the model on.")
