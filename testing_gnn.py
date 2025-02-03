import os
import torch
from torch_geometric import seed_everything
from absl import app, logging, flags

from src.logger import Logger
from src.models import GNN
from src.data.loading import get_loaders, load_dataset, split_dataset
from src.train_utils.gnn_training import evaluate_gnn
from src.flags import *

FLAGS = flags.FLAGS

def main(_):
    # seed
    seed_everything(FLAGS.seed)
    logging.set_verbosity(FLAGS.verbose)
    os.environ["HF_HOME"] = FLAGS.hfcache

    # set up logger
    test_logger = Logger(FLAGS, f"run_{FLAGS.model}")

    # Load the dataset for the GNN
    logging.info(f"Loading dataset {FLAGS.dataset}...")
    dataset = load_dataset(FLAGS.dataset, FLAGS.dataset_root)

    # Dataset splits
    logging.info("Splitting dataset...")
    train_dataset, val_dataset, test_dataset = split_dataset(dataset, val_ratio=FLAGS.val_ratio, test_ratio=FLAGS.test_ratio)
    # Dataset info
    logging.info(f"Dataset: {FLAGS.dataset}")
    # logging.info(f"Number of training samples: {len(train_dataset)}")
    # logging.info(f"Number of validation samples: {len(val_dataset)}")
    logging.info(f"Number of test samples: {len(test_dataset)}")

    logging.info(f"Using model: {FLAGS.model}")

    # example of dataset
    logging.debug(train_dataset[0])
    logging.debug(train_dataset[0].x.dtype)
    logging.debug(train_dataset[0].edge_index.dtype)
    logging.debug(train_dataset[0].y.dtype)

    # Data loaders
    logging.info("Creating data loaders...")
    _, _, test_loader = get_loaders(
        train_dataset, val_dataset, test_dataset, batch_size=FLAGS.batch_size
    )

    # Setup device
    device = torch.device(
        "cuda" if FLAGS.use_cuda and torch.cuda.is_available() else "cpu"
    )
    logging.info(f"Using device: {device}")
    
     # Load the GNN
    logging.info("Initializing GNN model...")
    gnn_model = GNN(
        input_dim=dataset.num_node_features,
        hidden_dim=FLAGS.hidden_dim,
        output_dim=2,
    ).to(device)
    assert (
        FLAGS.batch_size > 1
    ), "Please select a batch size greater than 1 for GNN usage."
    # load the best model
    gnn_model.load_state_dict(
        torch.load(f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/gnn_{FLAGS.seed}.pth")
    )
    # evaluate the model
    test_acc = evaluate_gnn(gnn_model, test_loader, device)
    logging.info(f"Final Test AUC: {test_acc:.4f}")
    test_logger.log_result(FLAGS.seed, "gnn", FLAGS.llm, {"test_auc": test_acc})
    
if __name__ == "__main__":
    app.run(main)