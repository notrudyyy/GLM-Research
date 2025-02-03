from absl import flags

FLAGS = flags.FLAGS

# Hyperparameters
flags.DEFINE_float("learning_rate", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("batch_size", 1, "Batch size for training and evaluation.")
flags.DEFINE_integer("num_epochs", 30, "Number of training epochs.")

# Checkpointing and warm starts
flags.DEFINE_string("warmstart", "", "Continues the training with an earlier checkpoint.")
flags.DEFINE_bool("save_model", True, "Set false to only do testing.")
flags.DEFINE_string("save_dir", "saved_models", "Directory to save models.")