import csv
import os
from typing import Optional
import torch
import lightning as pl
import wandb
from lightning.pytorch.loggers import WandbLogger
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from absl import app, flags, logging

# Import project modules
from src.data.evaluators import get_evaluator
from src.data.evaluators.evaluator import DatasetEvaluator
from src.data.evaluators.cora_evaluator import CoraEvaluator
from src.models.llm.llm_wrapper import LLM
from src.models.glm.base import BaseGLM
from src.models import get_glm, get_glm_lightning_module
from src.utils import load_dataset, split_dataset, initialize_model, create_dataloaders
from src.modifiers import Modifier, ContextModifier, GraphEmbModifier

# from pytorch_lightning.strategies import DDPStrategy
from lightning.pytorch.strategies import DDPStrategy

# Define command-line flags
FLAGS = flags.FLAGS

flags.DEFINE_string("method", "tea-glm", "Method to use for training.")
flags.DEFINE_string("root", "datasets", "Root directory for raw and processed data.")
flags.DEFINE_string("dataset", "cora", "The dataset to use.")
flags.DEFINE_integer("seed", 0, "The random seed.")
flags.DEFINE_float("lr", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("batch_size", 2, "Batch size for training and evaluation.")
flags.DEFINE_bool(
    "use_lightning", True, "Whether to use PyTorch Lightning for training."
)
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
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens to pass to the LLM.")
flags.DEFINE_string(
    "llm_model_name", "phi-3.5", "Name of the LLM model to use."
)
flags.DEFINE_string(
    "llm_params_file",
    "src/llm_params.json",
    "Path to JSON file containing LLM parameters mapping.",
)
flags.DEFINE_string(
    "logging_level", "INFO", "Logging level: DEBUG, INFO, WARNING, ERROR, or CRITICAL."
)
flags.DEFINE_string("save_dir", "models", "Directory to save the model checkpoints.")
flags.DEFINE_integer("trial", 0, "Trial number for logging and saving purposes.")

flags.DEFINE_string(
    "modifier",
    "graph",
    "Modifier to use for the model. Options: 'graph', 'context'.",
)

flags.DEFINE_float(
    "modify_fraction", 1.0, "Fraction of tokens or embeddings to modify."
)
flags.DEFINE_integer("max_samples", -1, "Maximum number of samples to evaluate.")

# scheduler and gradient clipping flags
flags.DEFINE_integer("scheduler_step_size", 3, "Step size for StepLR scheduler.")
flags.DEFINE_float("scheduler_gamma", 0.1, "Decay factor for StepLR scheduler.")
flags.DEFINE_float("gradient_clip_val", 1.0, "Value for gradient clipping.")


# wandb-related flags
flags.DEFINE_bool("use_wandb", True, "Enable Weights & Biases logging.")
flags.DEFINE_string("wandb_project", "filler-tok-exp", "wandb project name.")
flags.DEFINE_string("wandb_entity", None, "wandb team or user name.")
flags.DEFINE_enum(
    "wandb_mode", "online", ["online", "offline", "disabled"], "wandb mode."
)

def get_random_filler_word(trial):
    words = {
        0: "abcd",
        1: "banana",
        2: "cherry",
        3: "date",
        4: "elderberry",
        5: "fig",
        6: "grape",
        7: "honeydew",
        8: "kiwi",
        9: "lemon",
    }
    return words.get(trial, "default_filler")

def evaluate(model: BaseGLM, loader, evaluator: DatasetEvaluator, modifier: Modifier = None, graph_data=None):
    model.eval()
    graph_data = graph_data.to(model.llm.device) if graph_data else None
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
            out_seq = model.inference(data, max_out_tokens=max_tok_len, modifier=modifier, graph_data=graph_data)[0]
            evaluator(data, out_seq)

    metrics = evaluator.compute_metrics()

    evaluator.log_raw()

    return metrics


def main(argv):
    del argv

    numeric_level = getattr(logging, FLAGS.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError("Invalid log level: %s" % FLAGS.logging_level)
    logging.set_verbosity(numeric_level)

    # Initialize WandbLogger if enabled
    wandb_logger = None
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled":
        wandb_logger = WandbLogger(
            project=FLAGS.wandb_project,
            entity=FLAGS.wandb_entity,
            name=f"{FLAGS.method}_{FLAGS.dataset}_{FLAGS.llm_model_name}_seed{FLAGS.seed}_trial{FLAGS.trial}_{FLAGS.modifier}_frac_{FLAGS.modify_fraction}",
            config=FLAGS.flag_values_dict(),
            log_model=True,
            save_dir=FLAGS.save_dir,
            mode=FLAGS.wandb_mode,
        )

    torch.set_float32_matmul_precision("high")

    try:
        dataset = load_dataset(FLAGS.root)
    except Exception as e:
        logging.error("Failed to load dataset: %s", e)
        return

    logging.info("Dataset details: %s", dataset)
    try:
        logging.info(
            "Graph data summary: %d nodes, %d edges",
            dataset.graph_data.num_nodes,
            dataset.graph_data.edge_index.shape[1],
        )
    except Exception as e:
        pass

    try:
        first_sample = dataset[0]
        logging.info(
            "First sample - id: %s, question: %s, label: %s, context: %s",
            first_sample.id,
            first_sample.question,
            first_sample.label,
            first_sample.context,
        )
    except Exception as e:
        logging.error("Error accessing data list items: %s", e)

    train_dataset, val_dataset, test_dataset = split_dataset(dataset, FLAGS.seed)
    _, _, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset, FLAGS.batch_size, FLAGS.num_workers
    )

    model = initialize_model(FLAGS.lr, dataset.graph_data)

    model = get_glm_lightning_module(FLAGS.method).load_from_checkpoint(
        f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt",
        model=model.model,
        lr=FLAGS.lr,
        graph_data=dataset.graph_data,
        scheduler_step_size=FLAGS.scheduler_step_size,
        scheduler_gamma=FLAGS.scheduler_gamma,
    )

    evaluator = get_evaluator(FLAGS.dataset)

    if FLAGS.modifier == "context":
        modifier = ContextModifier(
            filler=get_random_filler_word(FLAGS.trial),
            fraction=FLAGS.modify_fraction,
        )
    elif FLAGS.modifier == "graph":
        modifier = GraphEmbModifier(
            llm=model.model.llm,
            filler=get_random_filler_word(FLAGS.trial),
            fraction=FLAGS.modify_fraction,
        )
    else:
        logging.error("Invalid modifier type: %s", FLAGS.modifier)
        modifier = None
    
    if FLAGS.modify_fraction == 0:
        modifier = None
    logging.info("Using modifier: %s", modifier)

    metrics = evaluate(model.model, test_loader, evaluator, modifier=modifier, graph_data=dataset.graph_data)
    
    # Log final metric and finish wandb run
    for key, value in metrics.items():
        logging.info(f"{key}: {value}")

    # Log final metric and finish wandb run
    if wandb_logger is not None:
        wandb_logger.log_metrics(metrics)
        wandb.finish()

if __name__ == "__main__":
    app.run(main)
