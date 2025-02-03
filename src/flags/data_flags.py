from absl import flags

FLAGS = flags.FLAGS

# Dataset flags
flags.DEFINE_string("dataset", "BACE", "Name of the dataset to use.")
flags.DEFINE_string("dataset_root", "/scratch/akshit.sinha/", "Root directory for the dataset.")

# HuggingFace cache directory
flags.DEFINE_string("hfcache", "/scratch/akshit.sinha/hfcache", "Cache directory for HuggingFace.")

# Data splits
flags.DEFINE_float("val_ratio", 0.1, "Validation ratio.")
flags.DEFINE_float("test_ratio", 0.1, "Test ratio.")
