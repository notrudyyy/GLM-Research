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
from src.utils import initialize_model, load_dataset, split_dataset, create_dataloaders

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
    "dataset",
    "cora",
    "Dataset used for training (used for checkpoint path formatting).",
)
flags.DEFINE_string(
    "target_dataset", "pubmed", "Target dataset for zero-shot transfer evaluation."
)
flags.DEFINE_string("root", "datasets", "Root directory for target dataset.")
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
flags.DEFINE_integer(
    "max_samples", -1, "Maximum number of samples to evaluate (-1 for all)."
)

llm_name_map = json.load(open("src/llm_name_map.json", "r"))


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


def main(argv):
    del argv  # Unused
    
    # set the dataset flag to be the source dataset
    FLAGS.dataset = FLAGS.source_dataset
    
    # Set logging level.
    numeric_level = getattr(logging, FLAGS.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError("Invalid log level: %s" % FLAGS.logging_level)
    logging.set_verbosity(numeric_level)

    # Load target dataset for zero-shot evaluation.
    try:
        target_dataset = load_dataset(
            root=FLAGS.root, dataset=FLAGS.target_dataset
        )
    except Exception as e:
        logging.error("Failed to load target dataset: %s", e)
        return

    _, _, test_dataset = split_dataset(
        target_dataset, seed=FLAGS.seed
    )  # Use the same seed for reproducibility.

    _, _, test_loader = create_dataloaders(
        train_dataset=None,
        val_dataset=None,
        test_dataset=test_dataset,
        batch_size=1,
        num_workers=FLAGS.num_workers,
    )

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
    lightning_module = initialize_model(
        lr=FLAGS.lr,
        graph_data=target_dataset.graph_data,
    )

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
        "Zero-shot transfer test accuracy on dataset '%s':", FLAGS.target_dataset
    )
    # log each metric separately
    for metric, value in metrics.items():
        logging.info(str(metric) + ": " + str(value))


if __name__ == "__main__":
    app.run(main)
