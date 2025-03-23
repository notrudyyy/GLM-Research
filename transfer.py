import os
import torch
import lightning as pl
from torch_geometric.loader import DataLoader
from absl import app, flags, logging
from tqdm import tqdm

# Import project modules
from src.data.evaluators.evaluator import DatasetEvaluator
from src.data.evaluators.cora_evaluator import CoraEvaluator  # adjust if a different evaluator is needed
from src.models.glm.base import BaseGLM
from src.models import get_glm, get_glm_lightning_module
from src.data import CoraDataset, NodeDataLoaderCollator
from src.models.llm.llm_wrapper import LLM
from src.utils import remove_hook_from_module, load_llm_params

# Define command-line flags
FLAGS = flags.FLAGS

# Flags for model checkpoint and dataset selection
flags.DEFINE_string("method", "glm-lite", "Method used for training.")
flags.DEFINE_string("source_dataset", "cora", "Dataset used for training (used for checkpoint path formatting).")
flags.DEFINE_string("target_dataset", "citeseer", "Target dataset for zero-shot transfer evaluation.")
flags.DEFINE_string("target_root", "datasets", "Root directory for target dataset.")
flags.DEFINE_string("save_dir", "models", "Directory where the model checkpoints are saved.")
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
flags.DEFINE_string(
    "llm_model_name", "microsoft/Phi-3.5-mini-instruct", "Name of the LLM model to use."
)
flags.DEFINE_string(
    "llm_params_file",
    "src/llm_params.json",
    "Path to JSON file containing LLM parameters mapping.",
)
flags.DEFINE_integer("n_gnn_toks", 1, "Number of GNN tokens to pass to the LLM.")
flags.DEFINE_string("logging_level", "INFO", "Logging level: DEBUG, INFO, WARNING, ERROR, or CRITICAL.")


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
    dataset = CoraDataset(root=os.path.join(root, dataset_name))
    
    # Check that the processed files exist (assuming two processed files as in training)
    graph_file = dataset.processed_paths[0]
    data_list_file = dataset.processed_paths[1]
    if not (os.path.exists(graph_file) and os.path.exists(data_list_file)):
        logging.error("Processing failed: Processed files not found for target dataset '%s'.", dataset_name)
        raise FileNotFoundError("Processed dataset files are missing for target dataset.")
    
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


def create_test_dataloader(test_dataset, batch_size: int, num_workers: int):
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=NodeDataLoaderCollator(),
        num_workers=num_workers,
    )
    logging.info("Test DataLoader created.")
    return test_loader


def evaluate(model: BaseGLM, loader, evaluator: DatasetEvaluator):
    """
    Evaluates the model using the provided DataLoader and evaluator.
    
    Args:
        model (BaseGLM): The underlying model.
        loader: DataLoader for the test dataset.
        evaluator (DatasetEvaluator): Evaluator to compute performance.
    
    Returns:
        accuracy: Evaluation metric (e.g., accuracy).
    """
    model.eval()
    preds = []
    gts = []
    max_tok_len = evaluator.max_class_toklen(model.llm.tokenizer)
    with torch.no_grad():
        for data in tqdm(loader):
            data = data.to(model.llm.device)
            out_seq = model.inference(data, max_out_tokens=max_tok_len)
            label = data.label
            preds.extend(out_seq)
            gts.extend(label)

    accuracy = evaluator(preds, gts)
    for p, g in zip(evaluator.preds, evaluator.gts):
        logging.info("Prediction: %s, Ground truth: %s", p, g)
    return accuracy


def load_glm_for_zero_shot():
    """
    Initializes the GLM in the same way as during training.
    
    Returns:
        A Lightning module wrapping the GLM.
    """
    # Load the LLM parameters mapping from file.
    llm_params = load_llm_params(FLAGS.llm_params_file)
    if FLAGS.llm_model_name not in llm_params:
        logging.error("LLM model name '%s' not found in parameters mapping.", FLAGS.llm_model_name)
        raise ValueError(f"LLM model name '{FLAGS.llm_model_name}' not found in parameters mapping.")
    llm_num_params = llm_params[FLAGS.llm_model_name]
    logging.info("Using LLM model '%s' with %s parameters.", FLAGS.llm_model_name, llm_num_params)

    # Initialize LLM with specified parameters.
    llm = LLM(
        model_name=FLAGS.llm_model_name,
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
    lightning_module = get_glm_lightning_module(method=FLAGS.method)(model=glm, lr=FLAGS.lr)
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
        target_dataset = load_target_dataset(FLAGS.target_root, FLAGS.target_dataset)
    except Exception as e:
        logging.error("Failed to load target dataset: %s", e)
        return

    test_dataset = split_dataset(target_dataset, FLAGS.seed)
    test_loader = create_test_dataloader(test_dataset, FLAGS.batch_size, FLAGS.num_workers)

    # Construct the checkpoint path using the source dataset name and seed.
    checkpoint_path = os.path.join(
        FLAGS.save_dir,
        FLAGS.method,
        f"projector_{FLAGS.source_dataset}_seed_{FLAGS.seed}.ckpt"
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
    evaluator = CoraEvaluator()

    # Evaluate the model on the target dataset (zero-shot).
    test_accuracy = evaluate(model_module.model, test_loader, evaluator)
    logging.info("Zero-shot transfer test accuracy on dataset '%s': %.4f", FLAGS.target_dataset, test_accuracy)


if __name__ == "__main__":
    app.run(main)
