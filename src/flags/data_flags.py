from absl import flags

FLAGS = flags.FLAGS

# Dataset flags
flags.DEFINE_string("dataset", "BACE", "Name of the dataset to use.")
flags.DEFINE_string("dataset_root", "/scratch/akshit.sinha/", "Root directory for the dataset.")

# HuggingFace cache directory
flags.DEFINE_string("hfcache", "/scratch/akshit.sinha/hfcache", "Cache directory for HuggingFace.")

# Batching
flags.DEFINE_integer("batch_size", 32, "Batch size for training and evaluation.")
flags.DEFINE_integer("num_train_parts", 32, "Number of partitions for partitioning the graph. Num_parts/batch_size is the number of graphs in a batch.")
flags.DEFINE_integer("num_val_parts", 32, "Number of partitions for partitioning the graph. Num_parts/batch_size is the number of graphs in a batch.")
flags.DEFINE_integer("num_test_parts", 32, "Number of partitions for partitioning the graph. Num_parts/batch_size is the number of graphs in a batch.")

# Data splits
flags.DEFINE_float("val_ratio", 0.1, "Validation ratio.")
flags.DEFINE_float("test_ratio", 0.1, "Test ratio.")

flags.DEFINE_list("NODE_CLASSIFICATION_DATASETS", ["Cora", "CiteSeer", "PubMed", "Arxiv"], "List of node classification datasets.")
flags.DEFINE_list("MOLECULE_NET_DATASETS", ["BACE", "BBBP", "ClinTox", "HIV", "SIDER", "Tox21", "ToxCast"], "List of molecule net datasets.")
