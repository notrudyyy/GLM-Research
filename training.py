import os
import torch
import lightning as pl
from absl import app, flags, logging
import wandb
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.strategies import DDPStrategy, FSDPStrategy

# Import project modules
from src.models import GenericModel
from src.utils import (
    load_dataset,
    initialize_model,
)

from src.models.llm.litgpt.model import Block as TransformerLayer

# Define command-line flags
FLAGS = flags.FLAGS

flags.DEFINE_string("method", "g-retriever", "Method to use for training.")
flags.DEFINE_string("root", "datasets", "Root directory for raw and processed data.")
flags.DEFINE_string("dataset", "clegr-reasoning", "The dataset to use.")
flags.DEFINE_integer("num_gpus", 1, "Number of GPUs for training.")
flags.DEFINE_integer("num_nodes", 1, "Number of nodes beind used for training.")
flags.DEFINE_integer("seed", 0, "The random seed.")
flags.DEFINE_integer("batch_size", 32, "Batch size for the training DataLoader.")
flags.DEFINE_float("lr", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("epochs", 50, "Number of epochs for training with Lightning.")
flags.DEFINE_integer(
    "manual_epochs", 5, "Number of epochs for manual training (if not using Lightning)."
)
flags.DEFINE_bool(
    "use_lightning", True, "Whether to use PyTorch Lightning for training."
)
flags.DEFINE_integer("num_workers", 10, "Number of worker processes for DataLoader.")
flags.DEFINE_float("train_ratio", 0.6, "Proportion of the dataset to use for training.")
flags.DEFINE_float("val_ratio", 0.2, "Proportion of the dataset to use for validation.")
flags.DEFINE_string(
    "accelerator",
    "gpu",
    "Accelerator type for PyTorch Lightning (e.g., 'gpu' or 'cpu').",
)
flags.DEFINE_string("strategy", "ddp", "Training strategy (e.g., 'ddp', 'fsdp').")
flags.DEFINE_integer("gnn_hidden_channels", 64, "Number of hidden channels in the GNN.")
flags.DEFINE_integer("gnn_num_layers", 2, "Number of layers in the GNN.")
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens to pass to the LLM.")
flags.DEFINE_string("llm_model_name", "phi-3.5", "Name of the LLM model to use.")
flags.DEFINE_string(
    "llm_params_file",
    "src/llm_params.json",
    "Path to JSON file containing LLM parameters mapping.",
)
flags.DEFINE_string(
    "logging_level", "INFO", "Logging level: DEBUG, INFO, WARNING, ERROR, or CRITICAL."
)
flags.DEFINE_string("save_dir", "models", "Directory to save the model checkpoints.")
flags.DEFINE_bool("evaluate", False, "Whether to only evaluate the model.")
flags.DEFINE_integer("max_samples", -1, "Maximum number of samples to test on.")
flags.DEFINE_bool("use_lora", False, "Whether to use lora to tune the LLM.")
flags.DEFINE_bool("force_reload", False, "Whether to force reload the dataset.")

# wandb-related flags
flags.DEFINE_bool("use_wandb", True, "Enable Weights & Biases logging.")
flags.DEFINE_string("wandb_project", "training-glms", "wandb project name.")
flags.DEFINE_string("wandb_entity", None, "wandb team or user name.")
flags.DEFINE_enum(
    "wandb_mode", "online", ["online", "offline", "disabled"], "wandb mode."
)


def train_with_lightning(
    dataset, wandb_logger: WandbLogger = None
):
    if FLAGS.use_lora == True:
        global TransformerLayer
        from src.models.llm.litgpt.lora import Block
        TransformerLayer = Block
    """Trains the model using PyTorch Lightning, with optional wandb logging."""
    if FLAGS.strategy == "ddp":
        strategy = DDPStrategy()
    else:
        raise NotImplementedError("Not yet implemented, sorry!")
        strategy = FSDPStrategy(
            auto_wrap_policy={TransformerLayer}
        )

    checkpoint_callback = ModelCheckpoint(
        dirpath=f"{FLAGS.save_dir}/{FLAGS.method}/",
        filename=f"projector_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}",
        monitor="val_loss",
    )

    ckpt_path = os.path.join(
        FLAGS.save_dir,
        FLAGS.method,
        f"projector_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt",
    )
    if os.path.exists(ckpt_path):
        logging.error(
            "Checkpoint already exists at %s; exiting to avoid overwrite.", ckpt_path
        )
        raise FileExistsError(f"Checkpoint exists: {ckpt_path}")

    trainer = pl.Trainer(
        max_epochs=FLAGS.epochs,
        log_every_n_steps=100,
        accelerator=FLAGS.accelerator,
        devices=FLAGS.num_gpus,
        num_nodes=FLAGS.num_nodes,
        strategy=strategy,
        callbacks=[checkpoint_callback],
        logger=wandb_logger,
        check_val_every_n_epoch=1,
    )
    with trainer.init_module(empty_init=True):
        model = initialize_model(FLAGS.lr)
    trainer.fit(model=model, datamodule=dataset)
    trainer.print(torch.cuda.memory_summary())
    logging.info("Training with Lightning completed.")

def test_with_lightning(dataset):
    trainer = pl.Trainer(
        devices=1,
        num_nodes=1,
        limit_test_batches=1.0 if FLAGS.max_samples == -1 else FLAGS.max_samples,
    )
    with trainer.init_module():
        try:
            trainer.test(datamodule=dataset, ckpt_path=f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt")
        except Exception as e:
            if FLAGS.method == "llm-only":
                model = initialize_model(FLAGS.lr)
                logging.info("Loading LLM only model. No checkpoint found.")
                trainer.test(datamodule=dataset, model=model)
            else:
                logging.error("Error loading model checkpoint: %s", e)
                return
    dataset.evaluator.log_raw()
    metrics = dataset.evaluator.compute_metrics()
    return metrics


def main(argv):
    """Main function to run the training process."""
    del argv  # Unused.

    pl.seed_everything(FLAGS.seed, workers=True)

    # Set logging level
    numeric_level = getattr(logging, FLAGS.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError("Invalid log level: %s" % FLAGS.logging_level)
    logging.set_verbosity(numeric_level)

    torch.set_float32_matmul_precision("high")

    # Initialize WandbLogger if enabled
    wandb_logger = None
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled":
        wandb_logger = WandbLogger(
            project=FLAGS.wandb_project,
            entity=FLAGS.wandb_entity,
            name=f"{FLAGS.method}_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}",
            config=FLAGS.flag_values_dict(),
            log_model=True,
            save_dir=FLAGS.save_dir,
            mode=FLAGS.wandb_mode,
        )

    # Load dataset
    try:
        dataset = load_dataset(FLAGS.root, FLAGS.seed)
    except Exception as e:
        logging.error("Failed to load dataset: %s", e)
        return

    # Train
    if not FLAGS.evaluate and FLAGS.method != "llm-only":
        if FLAGS.use_lightning:
            train_with_lightning(dataset, wandb_logger)
    else:
        # Evaluate
        metrics = test_with_lightning(dataset)

        # metrics is a dict, log it with absl
        for key, value in metrics.items():
            logging.info(f"{key}: {value}")

    # Log final metric and finish wandb run
    if wandb_logger is not None:
        if FLAGS.evaluate or FLAGS.method == "llm-only":
            wandb_logger.log_metrics(metrics)
        wandb.finish()


if __name__ == "__main__":
    app.run(main)
