import csv
import json
import os
from typing import Optional
import torch
import lightning as pl
from torch_geometric.loader import DataLoader
from absl import app, flags, logging
from tqdm import tqdm

# Import project modules

from src.modifiers import Modifier, ContextModifier, GraphEmbModifier
from src.data.evaluators import DatasetEvaluator, get_evaluator
from src.models.glm.base import BaseGLM
from src.models import get_glm, get_glm_lightning_module
from src.data import get_dataset
from src.models.llm.llm_wrapper import LLM
from src.utils import remove_hook_from_module, load_llm_params

# Define command-line flags
FLAGS = flags.FLAGS

# Flags for model checkpoint and dataset selection
flags.DEFINE_string("method", "tea-glm", "Method used for training.")
flags.DEFINE_string(
    "source_dataset",
    "cora",
    "Dataset used for training (used for checkpoint path formatting).",
)
flags.DEFINE_string(
    "target_dataset", "pubmed", "Target dataset for zero-shot transfer evaluation."
)
flags.DEFINE_string("target_root", "datasets", "Root directory for target dataset.")
flags.DEFINE_string(
    "save_dir", "models", "Directory where the model checkpoints are saved."
)
flags.DEFINE_integer("seed", 0, "Random seed for dataset splitting (if applicable).")
flags.DEFINE_float("lr", 1e-3, "Learning rate (for model initialization).")
flags.DEFINE_integer("batch_size", 2, "Batch size for DataLoader.")
flags.DEFINE_integer("num_workers", 10, "Number of worker processes for DataLoader.")
flags.DEFINE_string(
    "accelerator",
    "gpu",
    "Accelerator type for PyTorch Lightning (e.g., 'gpu' or 'cpu').",
)
flags.DEFINE_string(
    "strategy",
    "ddp",
    "Training strategy (e.g., 'ddp', 'fsdp'). Currently, only 'ddp' is implemented.",
)
flags.DEFINE_string("llm_model_name", "phi-3.5", "Name of the LLM model to use.")
flags.DEFINE_string(
    "llm_params_file",
    "src/llm_params.json",
    "Path to JSON file containing LLM parameters mapping.",
)
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens to pass to the LLM.")
flags.DEFINE_string(
    "logging_level", "INFO", "Logging level: DEBUG, INFO, WARNING, ERROR, or CRITICAL."
)
flags.DEFINE_integer("max_samples", -1, "Maximum number of samples to evaluate (-1 for all).")

llm_name_map = json.load(open("src/llm_name_map.json", "r"))


def load_target_dataset(root: str, dataset_name: str):
    """
    Loads and verifies the target dataset.

    Args:
        root (str): Root directory containing the dataset folder.
        dataset_name (str): Name of the target dataset.

    Returns:
        dataset: The loaded dataset.

    Raises:
        FileNotFoundError: If processed dataset files are missing.
    """
    # For illustration we are reusing the CoraDataset.
    # If your target dataset is different, import and use the appropriate dataset class.
    dataset = get_dataset(dataset_name)(root=root)

    # Check that the processed files exist (assuming two processed files as in training)
    graph_file = dataset.processed_paths[0]
    data_list_file = dataset.processed_paths[1]
    if not (os.path.exists(graph_file) and os.path.exists(data_list_file)):
        logging.error(
            "Processing failed: Processed files not found for target dataset '%s'.",
            dataset_name,
        )
        raise FileNotFoundError(
            "Processed dataset files are missing for target dataset."
        )

    logging.info("Target dataset '%s' loaded successfully.", dataset_name)
    return dataset


def split_dataset(dataset, seed: int):
    """
    Splits the dataset into train, validation, and test subsets.
    For zero-shot transfer, only the test split is used.
    """
    split = dataset.split(seed=seed)
    test_dataset = [dataset[i] for i in split["test"]]
    logging.info("Target dataset split: %d samples for testing.", len(test_dataset))
    return test_dataset


def create_test_dataloader(test_dataset):
    test_loader = DataLoader(test_dataset, shuffle=False)
    logging.info("Test DataLoader created.")
    return test_loader


def evaluate(model: BaseGLM, loader, evaluator: DatasetEvaluator):
    model.eval()
    # preds = []
    # gts = []
    max_tok_len = evaluator.max_class_toklen(model.llm.tokenizer)

    num_samples = (
        min(len(loader.dataset), FLAGS.max_samples)
        if FLAGS.max_samples > 0
        else len(loader.dataset)
    )
    logging.info("Evaluating on %d samples", num_samples)

    with torch.no_grad():
        for i, data in tqdm(enumerate(loader), desc="Evaluating", total=num_samples):

            # break if max_samples is reached
            if i >= num_samples:
                break

            data = data.to(model.llm.device)
            out_seq = model.inference(data, max_out_tokens=max_tok_len)[0]
            evaluator(data, out_seq)

    metrics = evaluator.compute_metrics()

    evaluator.log_raw()

    return metrics


def load_glm_for_zero_shot():
    """
    Initializes the GLM in the same way as during training.

    Returns:
        A Lightning module wrapping the GLM.
    """
    # Load the LLM parameters mapping from file.
    llm_params = load_llm_params(FLAGS.llm_params_file)
    if FLAGS.llm_model_name not in llm_params:
        logging.error(
            "LLM model name '%s' not found in parameters mapping.", FLAGS.llm_model_name
        )
        raise ValueError(
            f"LLM model name '{FLAGS.llm_model_name}' not found in parameters mapping."
        )
    llm_num_params = llm_params[FLAGS.llm_model_name]
    logging.info(
        "Using LLM model '%s' with %s parameters.", FLAGS.llm_model_name, llm_num_params
    )

    # Initialize LLM with specified parameters.
    llm = LLM(
        model_name=llm_name_map[FLAGS.llm_model_name],
        num_params=llm_num_params,
    )
    remove_hook_from_module(llm, recurse=True)

    # Use the source dataset for constructing the pretrain path.
    pretrain_path = f"{FLAGS.save_dir}/{FLAGS.method}/pretrain_{FLAGS.source_dataset}_seed_{FLAGS.seed}"

    # Initialize GLM.
    glm = get_glm(method=FLAGS.method)(
        llm=llm,
        projector_out_channels=llm.llm.config.hidden_size,
        n_gnn_toks=FLAGS.n_gnn_toks,
        pretrain_path=pretrain_path,
    )

    # Freeze LLM and GNN parameters.
    for param in glm.llm.parameters():
        param.requires_grad = False
    for param in glm.gnn.parameters():
        param.requires_grad = False

    # Wrap the model in a Lightning module.
    lightning_module = get_glm_lightning_module(method=FLAGS.method)(
        model=glm, lr=FLAGS.lr
    )
    logging.info("GLM initialized and wrapped in Lightning module successfully.")
    return lightning_module


def main(argv):
    del argv  # Unused

    # Set logging level.
    numeric_level = getattr(logging, FLAGS.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError("Invalid log level: %s" % FLAGS.logging_level)
    logging.set_verbosity(numeric_level)

    # Load target dataset for zero-shot evaluation.
    try:
        target_dataset = load_target_dataset(
            root=FLAGS.target_root, dataset_name=FLAGS.target_dataset
        )
    except Exception as e:
        logging.error("Failed to load target dataset: %s", e)
        return

    test_dataset = split_dataset(target_dataset, FLAGS.seed)
    test_loader = create_test_dataloader(test_dataset)

    # Construct the checkpoint path using the source dataset name and seed.
    checkpoint_path = os.path.join(
        FLAGS.save_dir,
        FLAGS.method,
        f"projector_{FLAGS.llm_model_name}_{FLAGS.source_dataset}_seed_{FLAGS.seed}.ckpt",
    )
    if not os.path.exists(checkpoint_path):
        logging.error("Checkpoint not found at %s", checkpoint_path)
        return

    # Initialize the GLM the same way as during training.
    lightning_module = load_glm_for_zero_shot()

    # Load the checkpoint weights into the Lightning module.
    model_module = type(lightning_module).load_from_checkpoint(
        checkpoint_path,
        lr=FLAGS.lr,
        model=lightning_module.model,  # Pass the initialized underlying GLM model.
    )
    logging.info("Loaded pretrained model from %s", checkpoint_path)

    # Initialize evaluator. Change evaluator if your target dataset requires a different one.
    evaluator = get_evaluator(dataset_name=FLAGS.target_dataset)

    # modifier = GraphEmbModifier()
    # modifier = ContextModifier("abcd")

    # Evaluate the model on the target dataset (zero-shot).
    metrics = evaluate(model_module.model, test_loader, evaluator)
    logging.info(
        "Zero-shot transfer test accuracy on dataset '%s':",
        FLAGS.target_dataset
    )
    # log each metric separately
    for metric, value in metrics.items():
        logging.info(str(metric) + ": " + str(value))



if __name__ == "__main__":
    app.run(main)
