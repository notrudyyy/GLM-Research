import os
import torch
from torch_geometric import seed_everything
from absl import app, logging, flags

from src.models import GNN, GLM, load_llm
from src.data.loading import get_loaders, load_dataset, load_question_dataset, split_dataset
from src.train_utils.glm_training import evaluate_glm, train_glm
from src.logger import Logger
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
    
    # load the GNN
    logging.info("Initializing GNN model...")
    gnn_model = GNN(
        input_dim=dataset.num_node_features,
        hidden_dim=FLAGS.hidden_dim,
        output_dim=2,
    ).to(device)
    try:
        gnn_model.load_state_dict(
            torch.load(f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/gnn_{FLAGS.seed}.pth")
        )
    except FileNotFoundError:
        logging.error("GNN model not found. Please train the GNN model first.")
        return

    # Load the LLM
    logging.info("Initializing LLM model...")
    llm_model, llm_tokenizer = load_llm(FLAGS.llm)
    llm_prompt = f"Given the representation of a molecule:<GNN>, answer the following question.\nQuestion: {load_question_dataset()[FLAGS.dataset]}\n"

    # Initialize model, optimizer
    logging.info("Initializing GLM model and optimizer...")
    model = GLM(
        gnn_model,
        FLAGS.hidden_dim,
        llm_model,
        llm_model.config.hidden_size,
        len(llm_tokenizer) - 1,
    ).to(device)

    # evaluate the model
    try:
        model.projector.load_state_dict(
            torch.load(
                f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/{os.path.basename(FLAGS.llm)}_projector_{FLAGS.seed}.pth"
            )
        )
    except FileNotFoundError:
        logging.error("GLM model not found. Please train the GLM model first.")
        return
    
    test_acc = evaluate_glm(model, test_loader, llm_prompt, llm_tokenizer, device)
    logging.info(f"Final Test AUC: {test_acc:.4f}")

    test_logger.log_result(FLAGS.seed, "glm", FLAGS.llm, {"test_auc": test_acc})
