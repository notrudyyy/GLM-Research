import os
import torch
from torch_geometric import seed_everything
from absl import app, logging, flags

from src.models import get_gnn_model
from src.logger import Logger
from src.data.loading import get_loaders, load_dataset, split_dataset
from src.train_utils.gnn_training import evaluate_gnn
from src.flags import *
from src.utils import set_task_level

FLAGS = flags.FLAGS

def check_validity():
    if FLAGS.model != "GNN":
        logging.warning("Model not supported. Switching to GNN.")
        FLAGS.model = "GNN"
    

def main(_):
    check_validity()
    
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
    logging.info(f"Initializing {FLAGS.gnn} model...")
    gnn_model = get_gnn_model(
        FLAGS.gnn,
        input_dim=dataset.num_features,
        hidden_dim=FLAGS.hidden_dim,
        output_dim=dataset.num_classes,
        num_layers=FLAGS.num_layers,
        dropout=FLAGS.dropout,
        task_level=set_task_level(FLAGS.dataset),
    ).to(device)
    assert (
        FLAGS.batch_size > 1
    ), "Please select a batch size greater than 1 for GNN usage."
    # load the best model
    gnn_model.load_state_dict(
        torch.load(f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/{FLAGS.gnn}_{FLAGS.seed}.pth")
    )
    # evaluate the model
    test_score = evaluate_gnn(gnn_model, test_loader, device)
    logging.info(f"Final {test_score['metric']}: {test_score['score']}")
    test_logger.log_result(FLAGS.seed, "gnn", FLAGS.llm, {test_score['metric']: test_score['score']})
    
if __name__ == "__main__":
    app.run(main)