import json
import os
import torch
import lightning as pl
from torch_geometric.loader import DataLoader
from src.models.llm.llm_wrapper import LLM
from tqdm import tqdm
from absl import app, flags, logging

# Import project modules
from src.data.evaluators.evaluator import DatasetEvaluator
from src.data.evaluators import get_evaluator
from src.models.glm.base import BaseGLM
from src.models import get_glm, get_glm_lightning_module
from src.data import CoraDataset, NodeDataLoaderCollator, get_dataset
from src.utils import remove_hook_from_module, load_llm_params, TimeModelCheckpoint

# Add FSDP imports
from lightning.pytorch.strategies import DDPStrategy, FSDPStrategy
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

# Define command-line flags
FLAGS = flags.FLAGS

flags.DEFINE_string("method", "g-retriever", "Method to use for training.")
flags.DEFINE_string("root", "datasets", "Root directory for raw and processed data.")
flags.DEFINE_string("dataset", "clegr-reasoning", "The dataset to use.")
flags.DEFINE_integer("num_gpus", 1, "For multi-gpu training.")
flags.DEFINE_integer("seed", 0, "The random seed.")
flags.DEFINE_integer("batch_size", 32, "Batch size for the training DataLoader.")
flags.DEFINE_float("lr", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("epochs", 30, "Number of epochs for training with Lightning.")
flags.DEFINE_integer(
    "manual_epochs", 5, "Number of epochs for manual training (if not using Lightning)."
)
flags.DEFINE_bool(
    "use_lightning", True, "Whether to use PyTorch Lightning for training."
)
flags.DEFINE_integer("num_workers", 10, "Number of worker processes for DataLoader.")
flags.DEFINE_float("train_ratio", 0.6, "Proportion of the dataset to use for training.")
flags.DEFINE_float(
    "val_ratio",
    0.2,
    "Proportion of the dataset to use for validation (test_ratio is computed as the remainder).",
)
flags.DEFINE_string(
    "accelerator",
    "gpu",
    "Accelerator type for PyTorch Lightning (e.g., 'gpu' or 'cpu').",
)
flags.DEFINE_string(
    "strategy",
    "ddp",
    "Training strategy (e.g., 'ddp', 'fsdp'). 'fsdp' enables Fully Sharded Data Parallel training.",
)
flags.DEFINE_integer("gnn_hidden_channels", 64, "Number of hidden channels in the GNN.")
flags.DEFINE_integer("gnn_num_layers", 2, "Number of layers in the GNN.")
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens to pass to the LLM.")
flags.DEFINE_string(
    "llm_model_name", "microsoft/Phi-3.5-mini-instruct", "Name of the LLM model to use."
)
flags.DEFINE_string(
    "llm_params_file",
    "src/llm_params.json",
    "Path to JSON file containing LLM parameters mapping.",
)
flags.DEFINE_string(
    "logging_level", "INFO", "Logging level: DEBUG, INFO, WARNING, ERROR, or CRITICAL."
)
flags.DEFINE_string("save_dir", "models", "Directory to save the model checkpoints")
flags.DEFINE_bool("evaluate_only", False, "Whether to only evaluate the model.")
flags.DEFINE_string(
    "precision", "bf16-mixed", "Precision to use for training (e.g., '32', 'bf16-mixed')."
)
flags.DEFINE_bool(
    "activation_checkpointing", False, "Whether to use activation checkpointing with FSDP."
)


def load_dataset(root: str) -> CoraDataset:
    """Loads and verifies the dataset.

    Args:
        root (str): Root directory for the dataset.

    Returns:
        CoraDataset: The loaded dataset.

    Raises:
        AssertionError: If processing fails.
    """
    try:
        dataset = get_dataset(FLAGS.dataset)(root=root)
    except AssertionError as error:
        logging.error("Error during processing: %s", error)
        logging.error(
            "Ensure that the raw data exists at the expected location: %s",
            os.path.join(root, "cora_raw"),
        )
        raise

    logging.info("Dataset processing successful.")
    return dataset


def split_dataset(dataset, seed: int):
    """Splits the dataset into train, validation, and test subsets.

    Args:
        dataset: The complete dataset.
        seed: The random seed.

    Returns:
        tuple: train_dataset, val_dataset, test_dataset.
    """
    split = dataset.split(seed=seed)
    train_dataset = [dataset[i] for i in split["train"]]
    val_dataset = [dataset[i] for i in split["val"]]
    test_dataset = [dataset[i] for i in split["test"]]

    logging.info(
        "Dataset split into train: %d, validation: %d, test: %d samples.",
        len(train_dataset),
        len(val_dataset),
        len(test_dataset),
    )

    return train_dataset, val_dataset, test_dataset


def create_dataloaders(
    train_dataset, val_dataset, test_dataset, batch_size: int, num_workers: int
):
    """Creates DataLoader objects for training, validation, and testing.

    Args:
        train_dataset: Training dataset.
        val_dataset: Validation dataset.
        test_dataset: Test dataset.
        batch_size (int): Batch size for training.
        num_workers (int): Number of workers for the DataLoader.

    Returns:
        tuple: train_loader, val_loader, test_loader.
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=NodeDataLoaderCollator() if FLAGS.dataset in ["cora", "pubmed", "cora-lp"] else None,
        num_workers=num_workers,
    )
    val_loader = DataLoader(val_dataset, num_workers=num_workers, shuffle=False, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, num_workers=num_workers, shuffle=False)
    logging.info("Data loaders created.")
    return train_loader, val_loader, test_loader


def get_transformer_layer_class(model_name):
    """Identify the transformer layer class for the given model.
    
    Args:
        model_name (str): Name of the LLM model.
        
    Returns:
        class: The transformer layer class or None if not identified.
    """
    model_name_lower = model_name.lower()
    
    if "phi" in model_name_lower:
        try:
            from transformers.models.phi.modeling_phi import PhiDecoderLayer
            return PhiDecoderLayer
        except ImportError:
            logging.warning("Could not import PhiDecoderLayer")
    elif "llama" in model_name_lower:
        try:
            from transformers.models.llama.modeling_llama import LlamaDecoderLayer
            return LlamaDecoderLayer
        except ImportError:
            logging.warning("Could not import LlamaDecoderLayer")
    elif "mistral" in model_name_lower:
        try:
            from transformers.models.mistral.modeling_mistral import MistralDecoderLayer
            return MistralDecoderLayer
        except ImportError:
            logging.warning("Could not import MistralDecoderLayer")
    # Add more model types as needed
    
    logging.warning(f"Could not identify transformer layer class for model: {model_name}")
    return None


def initialize_model(lr: float) -> pl.LightningModule:
    """Initializes the model and Lightning module.

    Args:
        lr (float): Learning rate for training.

    Returns:
        pl.LightningModule: The initialized Lightning module.

    Raises:
        ValueError: If the LLM model name is not found in the parameters dictionary.
    """
    # Load the LLM parameters mapping from file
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

    # Initialize LLM with specified parameters from flags
    llm = LLM(
        model_name=FLAGS.llm_model_name,
        num_params=llm_num_params,
    )
    remove_hook_from_module(llm, recurse=True)

    glm = get_glm(method=FLAGS.method)(
        llm=llm,
        projector_out_channels=llm.llm.config.hidden_size,
        n_gnn_toks=FLAGS.n_gnn_toks,
        pretrain_path=f"{FLAGS.save_dir}/{FLAGS.method}/pretrain_{FLAGS.dataset}_seed_{FLAGS.seed}",
    )

    # Freeze LLM parameters.
    for param in glm.llm.parameters():
        param.requires_grad = False
    if FLAGS.method not in ["g-retriever", "node-g-retriever", "llm-only"]:
        for param in glm.gnn.parameters():
            param.requires_grad = False

    model = get_glm_lightning_module(method=FLAGS.method)(model=glm, lr=lr)
    logging.info("Model initialized successfully.")
    
    # print all parameters that are being trained
    print("Parameters being trained:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name)

    # check if the model subclasses lightning module correctly
    assert isinstance(
        model, pl.LightningModule
    ), f"Model does not subclass LightningModule: {type(model).__name__}"

    logging.info("Model initialized and LLM parameters frozen.")
    return model


def check_fsdp_compatibility(model):
    """Checks if the model structure is compatible with FSDP.
    
    Args:
        model: The model to check.
    """
    if FLAGS.strategy.lower() != "fsdp":
        return
        
    transformer_layer_class = get_transformer_layer_class(FLAGS.llm_model_name)
    if transformer_layer_class is None:
        logging.warning("No transformer layer class identified for FSDP auto-wrapping.")
        return
        
    # Check if we've identified transformer layers in the model
    transformer_found = False
    for _, module in model.named_modules():
        if isinstance(module, transformer_layer_class):
            transformer_found = True
            break
            
    if not transformer_found:
        logging.warning("Could not find any transformer layers in the model. FSDP auto-wrapping might not work efficiently.")
    else:
        logging.info(f"Found transformer layers of type {transformer_layer_class.__name__} for FSDP auto-wrapping.")


def train_with_lightning(model, train_loader, val_loader, epochs: int):
    """Trains the model using PyTorch Lightning.

    Args:
        model: The Lightning module.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        epochs (int): Number of epochs to train.
    """
    strategy = FLAGS.strategy.lower()
    
    if strategy == "ddp":
        strategy = DDPStrategy()
    elif strategy == "fsdp":
        transformer_layer_cls = get_transformer_layer_class(FLAGS.llm_model_name)
        
        auto_wrap_policy = None
        if transformer_layer_cls:
            logging.info(f"Using transformer auto-wrap policy with {transformer_layer_cls.__name__}")
            auto_wrap_policy = transformer_auto_wrap_policy(
                transformer_layer_cls=transformer_layer_cls,
            )
        
        activation_checkpointing_set = transformer_layer_cls if FLAGS.activation_checkpointing and transformer_layer_cls else None
        if activation_checkpointing_set:
            logging.info(f"Enabling activation checkpointing for {transformer_layer_cls.__name__}")
        
        strategy = FSDPStrategy(
            auto_wrap_policy=auto_wrap_policy,
            activation_checkpointing=activation_checkpointing_set,
            cpu_offload=False,
            limit_all_gathers=True,
            precision=FLAGS.precision,
            sharding_strategy="FULL_SHARD",  # Most memory-efficient strategy
        )
        logging.info("Using FSDP strategy with auto-wrapped transformer layers.")
    else:
        logging.warning("Unknown strategy: %s. Using DDP instead.", FLAGS.strategy)
        strategy = DDPStrategy()

    checkpoint_callback = TimeModelCheckpoint(
        dirpath=f"{FLAGS.save_dir}/{FLAGS.method}/",
        filename=f"projector_{FLAGS.dataset}_seed_{FLAGS.seed}",
        monitor="val_loss",
        enable_version_counter=True,
    )

    early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=1e-3, patience=3, verbose=False, mode="min", strict=True)

    trainer = pl.Trainer(
        max_epochs=epochs,
        log_every_n_steps=200,
        accelerator=FLAGS.accelerator,
        devices=FLAGS.num_gpus,
        strategy=strategy,
        callbacks=[checkpoint_callback, early_stop_callback],
        precision=FLAGS.precision,
    )
    trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    logging.info("Training with Lightning completed.")

    # load the best model
    new_name = checkpoint_callback.best_model_path.split('.ckpt--')[0]+".ckpt"
    os.rename(checkpoint_callback.best_model_path, new_name)

def train_manually(model, glm, train_loader, lr: float, manual_epochs: int):
    """Trains the model manually without Lightning.

    Args:
        model: The Lightning module (used for inference if needed).
        glm: The underlying GLMLite model.
        train_loader: DataLoader for training data.
        lr (float): Learning rate for the optimizer.
        manual_epochs (int): Number of manual training epochs.
    """
    optimizer = torch.optim.AdamW(
        [param for param in glm.parameters() if param.requires_grad], lr=lr
    )
    device = next(
        glm.parameters()
    ).device  # Assuming model parameters are on the same device

    for epoch in range(manual_epochs):
        logging.info("Starting epoch %d/%d", epoch + 1, manual_epochs)
        for batch in tqdm(train_loader):
            optimizer.zero_grad()
            batch = batch.to(device)
            loss = glm(batch)
            loss.backward()
            optimizer.step()
    logging.info("Manual training completed.")


def evaluate(model: BaseGLM, loader, evaluator: DatasetEvaluator):
    model.eval()
    max_tok_len = evaluator.max_class_toklen(model.llm.tokenizer)
    with torch.no_grad():
        for data in tqdm(loader):
            data = data.to(model.llm.device)
            out_seq = model.inference(data, max_out_tokens=max_tok_len)[0]
            evaluator(data, out_seq)

    accuracy = evaluator.compute_metrics()
    
    return accuracy

def run_inference(model: BaseGLM, test_loader, evaluator: DatasetEvaluator, num_samples: int = 5):
    model.eval()
    results = []
    count = 0

    # Obtain maximum token length using evaluator utility.
    max_tok_len = evaluator.max_class_toklen(model.llm.tokenizer)

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(model.llm.device)
            # Use model.inference to generate outputs.
            out_seq = model.inference(batch, max_out_tokens=max_tok_len)
            # Here, assuming that batch.label exists and that out_seq is a list or tensor of outputs.
            label = batch.label if hasattr(batch, 'label') else "N/A"

            # Append the results in JSON-friendly format.
            results.append({
                "question": batch.question[0],
                "label": batch.label[0],
                "context": batch.context[0],
                "prediction": out_seq[0],
                "ground_truth": label[0]
            })
            count += 1
            if count >= num_samples:
                break

    # Print the results in JSON format.
    print(json.dumps(results, indent=2))

def main(argv):
    """Main function to run the training process."""
    if FLAGS.num_gpus > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(f"cuda:{local_rank}")

    del argv  # Unused.

    # Set logging level from flag
    numeric_level = getattr(logging, FLAGS.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError("Invalid log level: %s" % FLAGS.logging_level)
    logging.set_verbosity(numeric_level)

    # Set matmul precision for torch
    torch.set_float32_matmul_precision("high")

    # Load dataset
    try:
        dataset = load_dataset(FLAGS.root)
    except Exception as e:
        logging.error("Failed to load dataset: %s", e)
        return

    # Log dataset info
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

    # Split dataset into train, validation, and test subsets
    train_dataset, val_dataset, test_dataset = split_dataset(dataset, FLAGS.seed)

    # Create data loaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset, FLAGS.batch_size, FLAGS.num_workers
    )

    # Initialize model and Lightning module
    model = initialize_model(FLAGS.lr)
    
    # Check FSDP compatibility if using FSDP strategy
    if FLAGS.strategy.lower() == "fsdp":
        check_fsdp_compatibility(model.model)

    if not FLAGS.evaluate_only:
        # Train the model
        if FLAGS.use_lightning:
            train_with_lightning(model, train_loader, val_loader, FLAGS.epochs)
        else:
            # For manual training, use the underlying GLMLite model from the Lightning module.
            train_manually(
                model, model.model, train_loader, FLAGS.lr, FLAGS.manual_epochs
            )

    # Evaluate the model
    try:
        model = get_glm_lightning_module(FLAGS.method).load_from_checkpoint(
            f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt",
            model=model.model,
            lr=FLAGS.lr,
        )
    except Exception as e:
        if FLAGS.method == "llm-only":
            logging.info("LLM Model only, no checkpoint to load.")
        else:
            logging.error("Error loading model checkpoint: %s", e)
            return
        
    evaluator = get_evaluator(FLAGS.dataset)

    # run_inference(model.model, test_loader, evaluator, num_samples=5)

    test_accuracy = evaluate(model.model, test_loader, evaluator)
    logging.info("Test accuracy: %.4f", test_accuracy)


if __name__ == "__main__":
    app.run(main)