import os
import torch
import torch.distributed as dist
import lightning as pl
from tqdm import tqdm
from absl import app, flags, logging
import wandb
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.strategies import DDPStrategy

# Import project modules
from src.data.evaluators import get_evaluator, DatasetEvaluator
from src.models import get_glm_lightning_module
from src.models.glm.base import BaseGLM
from src.utils import (
    load_dataset,
    split_dataset,
    create_dataloaders,
    initialize_model,
)

# Define command-line flags
FLAGS = flags.FLAGS

flags.DEFINE_string("method", "g-retriever", "Method to use for training.")
flags.DEFINE_string("root", "datasets", "Root directory for raw and processed data.")
flags.DEFINE_string("dataset", "clegr-reasoning", "The dataset to use.")
flags.DEFINE_integer("num_gpus", 1, "Number of GPUs for training (per node).")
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
flags.DEFINE_string("strategy", "ddp", "Training strategy (e.g., 'ddp', 'fsdp', 'auto').")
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

# wandb-related flags
flags.DEFINE_bool("use_wandb", True, "Enable Weights & Biases logging.")
flags.DEFINE_string("wandb_project", "training-glms", "wandb project name.")
flags.DEFINE_string("wandb_entity", None, "wandb team or user name.")
flags.DEFINE_enum(
    "wandb_mode", "online", ["online", "offline", "disabled"], "wandb mode."
)


def train_with_lightning(
    model, train_loader, val_loader, epochs: int, wandb_logger: WandbLogger = None
):
    """Trains the model using PyTorch Lightning, with optional wandb logging."""
    # Determine strategy based on flags
    strategy = None
    effective_devices = "auto" # Default to auto
    if FLAGS.strategy.lower() == "ddp" and FLAGS.num_gpus > 1 and FLAGS.accelerator == "gpu":
        strategy = DDPStrategy(find_unused_parameters=False) # find_unused_parameters might need tuning
        logging.info(f"Using DDP strategy with {FLAGS.num_gpus} GPUs per node.")
        # --- MODIFICATION: Let DDP manage devices ---
        # When using DDP strategy under SLURM/torchrun, each process targets one device typically.
        # 'auto' lets Lightning figure this out based on local rank and env vars.
        effective_devices = FLAGS.num_gpus
        # Alternatively, explicitly set devices=1 if each process handles one GPU
        # effective_devices = 1
        # -------------------------------------------
    elif FLAGS.num_gpus == 1 and FLAGS.accelerator == "gpu":
         logging.info("Using single GPU.")
         strategy = "auto" # Let PL handle single device
         effective_devices = 1 # Explicitly request 1 device
    elif FLAGS.accelerator == "cpu":
        logging.info("Using CPU.")
        strategy = "auto"
        effective_devices = "auto" # Usually 1 for CPU
    else:
        logging.warning(f"Strategy '{FLAGS.strategy}' or device configuration might be suboptimal (num_gpus={FLAGS.num_gpus}, accelerator={FLAGS.accelerator}). Using 'auto' strategy and devices.")
        strategy = "auto"
        effective_devices = "auto"

    checkpoint_callback = ModelCheckpoint(
        dirpath=f"{FLAGS.save_dir}/{FLAGS.method}/",
        filename=f"projector_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}",
        monitor="val_loss",
        save_top_k=1,
        mode="min",
    )

    # Checkpoint path check is implicitly handled by ModelCheckpoint saving logic
    # If needed, add a check specifically on rank 0 before starting trainer.fit()

    trainer = pl.Trainer(
        max_epochs=epochs,
        log_every_n_steps=100,
        accelerator=FLAGS.accelerator,
        devices=effective_devices,
        num_nodes=1,
        strategy=strategy,
        callbacks=[checkpoint_callback],
        logger=wandb_logger,
    )
    trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    logging.info("Training with Lightning completed.")
    # Return the path to the best checkpoint saved
    return checkpoint_callback.best_model_path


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
    """Main function to run the training process."""
    del argv  # Unused.

    # --- Get Rank ---
    # Determine the rank of the current process. SLURM_PROCID is standard for srun.
    # Fallback to RANK for other launchers like torchrun, default to 0 if none set.
    global_rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", 0)))
    local_rank = int(os.environ.get("SLURM_LOCALID", os.environ.get("LOCAL_RANK", 0)))
    world_size = int(os.environ.get("SLURM_NTASKS", os.environ.get("WORLD_SIZE", 1)))

    # --- Basic Setup (All Ranks) ---
    # Set logging level
    numeric_level = getattr(logging, FLAGS.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError("Invalid log level: %s" % FLAGS.logging_level)
    logging.set_verbosity(numeric_level)
    logging.info(f"Rank {global_rank}/{world_size} (Local Rank {local_rank}) initializing.")

    torch.set_float32_matmul_precision("high")
    pl.seed_everything(FLAGS.seed, workers=True) # Seed everything for reproducibility


    # --- Initialize WandbLogger (Rank 0 Only) ---
    wandb_logger = None
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled" and global_rank == 0:
        logging.info("Initializing WandB Logger on Rank 0.")
        wandb_logger = WandbLogger(
            project=FLAGS.wandb_project,
            entity=FLAGS.wandb_entity,
            name=f"{FLAGS.method}_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}",
            config=FLAGS.flag_values_dict(),
            log_model=True,
            save_dir=FLAGS.save_dir,
            mode=FLAGS.wandb_mode,
        )
    else:
        logging.info(f"WandB logging disabled or not Rank 0 (Rank {global_rank}).")

    # --- Load Dataset (All Ranks) ---
    try:
        # Ensure dataset loading/processing is safe for multiple processes if it involves disk writes
        # Ideally, process once and load, or use locks if necessary during processing.
        # Assuming get_dataset handles this appropriately or dataset is pre-processed.
        logging.info(f"Rank {global_rank}: Loading dataset '{FLAGS.dataset}' from root '{FLAGS.root}'.")
        dataset = load_dataset(FLAGS.root)
        logging.info(f"Rank {global_rank}: Dataset loaded.")
    except Exception as e:
        logging.error(f"Rank {global_rank}: Failed to load dataset: {e}")
        # Optionally: Use dist.barrier() here and exit if any rank fails
        return

    # Log dataset details (Rank 0 Only)
    if global_rank == 0:
        logging.info("Dataset details: %s", dataset)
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

    # --- Split Dataset and Create Loaders (All Ranks) ---
    logging.info(f"Rank {global_rank}: Splitting dataset.")
    train_dataset, val_dataset, test_dataset = split_dataset(dataset, FLAGS.seed)
    logging.info(f"Rank {global_rank}: Creating dataloaders.")
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset, FLAGS.batch_size, FLAGS.num_workers
    )
    logging.info(f"Rank {global_rank}: Dataloaders created.")


    # --- Initialize Model (All Ranks) ---
    # Each rank needs the model structure. Weights will be synchronized by DDP.
    logging.info(f"Rank {global_rank}: Initializing model.")
    try:
        model = initialize_model(FLAGS.lr) # Returns the LightningModule
        logging.info(f"Rank {global_rank}: Model initialized.")
    except Exception as e:
        logging.error(f"Rank {global_rank}: Failed to initialize model: {e}")
        return # Exit if model initialization fails

    # --- Training ---
    best_ckpt_path = None
    if not FLAGS.evaluate and FLAGS.method != "llm-only":
        if FLAGS.use_lightning:
            logging.info(f"Rank {global_rank}: Starting training with PyTorch Lightning.")
            best_ckpt_path = train_with_lightning( # Returns best ckpt path from rank 0 perspective
                model, train_loader, val_loader, FLAGS.epochs, wandb_logger
            )
            logging.info(f"Rank {global_rank}: Training finished. Best checkpoint path (reported by rank 0): {best_ckpt_path}")
        else:
            logging.warning("Manual training loop (non-Lightning) is not implemented with DDP support.")
            # Manual training would require manual DDP setup (DistributedDataParallel wrapper, sampler, etc.)

    # --- Evaluation ---
    # Evaluation should typically run only on Rank 0 after training or if --evaluate is set.
    if FLAGS.evaluate or (not FLAGS.evaluate and FLAGS.method != "llm-only"): # Evaluate if flag set OR after training (excluding llm-only if not trained)
        
        # Barrier to ensure all processes finish training before evaluation starts
        if dist.is_available() and dist.is_initialized():
            logging.info(f"Rank {global_rank}: Waiting at barrier before evaluation.")
            dist.barrier()
            logging.info(f"Rank {global_rank}: Passed barrier.")

        if global_rank == 0:
            logging.info("Rank 0 starting evaluation.")
            
            # Determine checkpoint path for evaluation
            eval_ckpt_path = None
            if FLAGS.evaluate: # If only evaluating, use the standard name
                eval_ckpt_path = os.path.join(
                    FLAGS.save_dir,
                    FLAGS.method,
                    f"projector_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt",
                )
            elif best_ckpt_path: # If training just finished, use the best path found
                eval_ckpt_path = best_ckpt_path
            # else: LLM-only case or training didn't produce a path

            # Load model for evaluation
            model_to_evaluate = None
            if FLAGS.method == "llm-only":
                logging.info("Evaluating LLM-only model. Initializing fresh model.")
                model_to_evaluate = initialize_model(FLAGS.lr) # Initialize a fresh PL module
            elif eval_ckpt_path and os.path.exists(eval_ckpt_path):
                 logging.info(f"Loading checkpoint for evaluation: {eval_ckpt_path}")
                 try:
                     # Initialize the base nn.Module structure first
                     base_glm = initialize_model(FLAGS.lr).model
                     # Load the LightningModule from checkpoint
                     model_to_evaluate = get_glm_lightning_module(FLAGS.method).load_from_checkpoint(
                         eval_ckpt_path,
                         model=base_glm, # Pass the initialized base model structure
                         lr=FLAGS.lr,    # Pass other necessary args for PL module init
                         # map_location=f'cuda:{local_rank}' # Load directly to the designated rank's GPU
                         map_location='cpu' # Load to CPU first, then move
                     )
                     logging.info(f"Successfully loaded checkpoint from {eval_ckpt_path}")
                 except Exception as e:
                     logging.error(f"Error loading model checkpoint {eval_ckpt_path}: {e}")
                     # Potentially try loading just the base model if checkpoint fails severely
                     model_to_evaluate = initialize_model(FLAGS.lr)
                     logging.warning("Falling back to freshly initialized model due to checkpoint loading error.")
            else:
                 logging.warning(f"Checkpoint path '{eval_ckpt_path}' not found or not specified. Evaluating with freshly initialized model.")
                 model_to_evaluate = initialize_model(FLAGS.lr) # Fallback: initialize fresh model

            # Ensure model is on the correct device (local_rank's GPU or CPU)
            eval_device = f'cuda:{local_rank}' if FLAGS.accelerator == 'gpu' and torch.cuda.is_available() else 'cpu'
            model_to_evaluate.to(eval_device)
            logging.info(f"Evaluation model placed on device: {eval_device}")

            # Perform Evaluation
            evaluator = get_evaluator(FLAGS.dataset)
            # Pass the underlying nn.Module (model_to_evaluate.model) to the evaluate function
            metrics = evaluate(model_to_evaluate.model, test_loader, evaluator)

            # Log metrics (Abseil and WandB)
            logging.info("--- Evaluation Metrics ---")
            for key, value in metrics.items():
                logging.info(f"{key}: {value}")
            logging.info("--------------------------")

            if wandb_logger is not None:
                logging.info("Logging metrics to WandB.")
                wandb_logger.log_metrics(metrics) # Log metrics dictionary

        else:
             logging.info(f"Rank {global_rank}: Skipping evaluation.")


    # --- Finalize WandB (Rank 0 Only) ---
    if wandb_logger is not None and global_rank == 0:
        logging.info("Finishing WandB run on Rank 0.")
        wandb.finish()

    logging.info(f"Rank {global_rank}: Script execution finished.")


if __name__ == "__main__":
    app.run(main)
