import os
import torch
from torch_geometric import seed_everything
from absl import app, logging, flags

from src.data.utils import permute_dataset
from src.models import get_gnn_model, GLM, load_llm
from src.data.loading import get_loaders, load_dataset, load_prompt_dataset, split_dataset
from src.train_utils.glm_training import evaluate_glm
from src.logger import Logger
from src.flags import *
from src.utils import set_task_level

FLAGS = flags.FLAGS

def check_validity():
    if FLAGS.model != "GLM":
        logging.warning("Model not supported. Switching to GLM.")
        FLAGS.model = "GLM"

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
    
    if FLAGS.permute_graph_seed != -1:
        logging.info("Permuting graph tokens...")
        # permute each graph in the test set
        test_dataset = permute_dataset(test_dataset, FLAGS.permute_graph_seed)

    logging.info(f"Using model: {FLAGS.model}")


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
    try:
        gnn_model.load_state_dict(
            torch.load(f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/{FLAGS.gnn}_{FLAGS.seed}.pth")
        )
    except FileNotFoundError:
        logging.error("GNN model not found. Please train the GNN model first.")
        return

    # Load the LLM
    logging.info("Initializing LLM model...")
    llm_model, llm_tokenizer = load_llm(FLAGS.llm)
    llm_prompt = load_prompt_dataset()[FLAGS.dataset]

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
    
    test_score = evaluate_glm(model, FLAGS.dataset, test_loader, llm_prompt, llm_tokenizer, device, FLAGS.dataset_root)
    logging.info(f"Final {test_score['metric']}: {test_score['score']}")

    test_logger.log_result(FLAGS.seed, "glm", FLAGS.llm, {test_score['metric']: test_score['score']})

if __name__ == "__main__":
    app.run(main)