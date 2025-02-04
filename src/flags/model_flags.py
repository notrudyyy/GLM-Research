from absl import flags

FLAGS = flags.FLAGS

# Model selection
flags.DEFINE_enum("model", "GLM", ["GNN", "GLM"], "Model to train.")
flags.DEFINE_string("llm", "meta-llama/Llama-2-7b-chat-hf", "LLM to use.")

# Model architecture
flags.DEFINE_integer("hidden_dim", 128, "Hidden dimension of the GNN model.")

# task level
flags.DEFINE_enum("task", "graph", ["node", "graph"], "Task to train the model on.")
