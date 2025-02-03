import os
import torch
from torch_geometric import seed_everything
from absl import app, flags, logging
from tqdm import tqdm


from src.models.llm import load_llm
from src.data.loading import (
    get_loaders,
    load_dataset,
    load_question_dataset,
    split_dataset,
)
from src.models.gnn import GNN
from src.models.glm import GLM
from src.train_utils.gnn_training import train_gnn, evaluate_gnn
from src.train_utils.glm_training import train_glm, evaluate_glm
from src.utils import set_random_seed, set_task_level

# Define command-line flags
FLAGS = flags.FLAGS
flags.DEFINE_string("llm", "meta-llama/Llama-2-7b-chat-hf", "LLM to use.")
flags.DEFINE_enum("model", "GLM", ["GNN", "GLM"], "Model to train.")
flags.DEFINE_string(
    "hfcache", "/scratch/akshit.sinha/hfcache", "Cache directory for HuggingFace."
)
flags.DEFINE_string("dataset", "BACE", "Name of the dataset to use.")
flags.DEFINE_string(
    "dataset_root", f"/scratch/akshit.sinha/", "Root directory for the dataset."
)
flags.DEFINE_string("warmstart", f"", "Continues the training with earlier chkpt.")
flags.DEFINE_integer("hidden_dim", 128, "Hidden dimension of the GNN model.")
flags.DEFINE_float("learning_rate", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("batch_size", 1, "Batch size for training and evaluation.")
flags.DEFINE_integer("num_epochs", 30, "Number of training epochs.")
flags.DEFINE_bool("use_cuda", True, "Use GPU if available.")
flags.DEFINE_bool("save_model", True, "Set false to only do testing.")
flags.DEFINE_integer("seed", 0, "Seed for reproducibility.")
flags.DEFINE_string("save_dir", "saved_models", "Directory to save models.")
flags.DEFINE_string("verbose", "info", "Verbosity of logging.")

flags.DEFINE_float("val_ratio", 0.1, "Validation ratio.")
flags.DEFINE_float("test_ratio", 0.1, "Test ratio.")

def run_gnn(dataset, train_loader, val_loader, test_loader, device, FLAGS):
    # Load the GNN
    logging.info("Initializing GNN model...")
    gnn_model = GNN(
        input_dim=dataset.num_node_features,
        hidden_dim=FLAGS.hidden_dim,
        output_dim=2,
    ).to(device)
    optimizer = torch.optim.Adam(gnn_model.parameters(), lr=FLAGS.learning_rate)
    assert (
        FLAGS.batch_size > 1
    ), "Please select a batch size greater than 1 for GNN training."
    train_gnn(gnn_model, train_loader, val_loader, optimizer, device, FLAGS)
    logging.info("Training complete.")
    # load the best model
    gnn_model.load_state_dict(torch.load(f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/gnn_{FLAGS.seed}.pth"))
    # evaluate the model
    test_acc = evaluate_gnn(gnn_model, test_loader, device)
    logging.info(f"Final Test AUC: {test_acc:.4f}")


def run_glm(dataset, train_loader, val_loader, test_loader, device, FLAGS):
    # load the GNN
    logging.info("Initializing GNN model...")
    gnn_model = GNN(
        input_dim=dataset.num_node_features,
        hidden_dim=FLAGS.hidden_dim,
        output_dim=2,
        task_level=set_task_level(FLAGS.dataset),
    ).to(device)
    try:
        gnn_model.load_state_dict(torch.load(f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/gnn_{FLAGS.seed}.pth"))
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
    optimizer = torch.optim.Adam(model.projector.parameters(), lr=FLAGS.learning_rate)

    if FLAGS.warmstart != "":
        model.projector.load_state_dict(torch.load(FLAGS.warmstart))

    # Train the model
    train_glm(
        model,
        train_loader,
        val_loader,
        llm_prompt,
        llm_tokenizer,
        optimizer,
        device,
        FLAGS,
    )
    logging.info("Training complete.")
    # evaluate the model
    model.projector.load_state_dict(
        torch.load(
            f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/{os.path.basename(FLAGS.llm)}_projector_{FLAGS.seed}.pth"
        )
    )
    test_acc = evaluate_glm(model, test_loader, llm_prompt, llm_tokenizer, device)
    logging.info(f"Final Test AUC: {test_acc:.4f}")


# Main function
def main(_):
    # seed
    # set_random_seed(FLAGS.seed)
    seed_everything(FLAGS.seed)
    logging.set_verbosity(FLAGS.verbose)
    os.environ["HF_HOME"] = FLAGS.hfcache

    # Load the dataset for the GNN
    logging.info(f"Loading dataset {FLAGS.dataset}...")
    dataset = load_dataset(FLAGS.dataset, FLAGS.dataset_root)

    # Dataset splits
    logging.info("Splitting dataset...")
    train_dataset, val_dataset, test_dataset = split_dataset(dataset, val_ratio=FLAGS.val_ratio, test_ratio=FLAGS.test_ratio)

    # Dataset info
    logging.info(f"Dataset: {FLAGS.dataset}")
    logging.info(f"Number of training samples: {len(train_dataset)}")
    logging.info(f"Number of validation samples: {len(val_dataset)}")
    logging.info(f"Number of test samples: {len(test_dataset)}")

    logging.info(f"Using model: {FLAGS.model}")

    # example of dataset
    logging.debug(train_dataset[0])
    logging.debug(train_dataset[0].x.dtype)
    logging.debug(train_dataset[0].edge_index.dtype)
    logging.debug(train_dataset[0].y.dtype)

    # Data loaders
    logging.info("Creating data loaders...")
    train_loader, val_loader, test_loader = get_loaders(
        train_dataset, val_dataset, test_dataset, batch_size=FLAGS.batch_size
    )

    # Setup device
    device = torch.device(
        "cuda" if FLAGS.use_cuda and torch.cuda.is_available() else "cpu"
    )
    logging.info(f"Using device: {device}")

    if FLAGS.model == "GNN":
        run_gnn(dataset, train_loader, val_loader, test_loader, device, FLAGS)

    if FLAGS.model == "GLM":
        run_glm(dataset, train_loader, val_loader, test_loader, device, FLAGS)


if __name__ == "__main__":
    app.run(main)
