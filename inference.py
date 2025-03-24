import os
import json
import torch
import lightning as pl
from src.models.llm.llm_wrapper import LLM 
from torch_geometric.loader import DataLoader
from src.data.evaluators.cora_evaluator import CoraEvaluator
from src.data.evaluators.evaluator import DatasetEvaluator
from src.models.glm.base import BaseGLM
from src.models import get_glm, get_glm_lightning_module
from src.data import CoraDataset, NodeDataLoaderCollator
from src.utils import remove_hook_from_module, load_llm_params
from absl import app, flags, logging

FLAGS = flags.FLAGS

# You can reuse or set appropriate flags as needed
flags.DEFINE_string("method", "glm-lite", "Method to use for training.")
flags.DEFINE_string("dataset", "cora", "Dataset name.")
flags.DEFINE_string("root", "datasets", "Root directory for raw and processed data.")
flags.DEFINE_string("llm_model_name", "microsoft/Phi-3.5-mini-instruct", "Name of the LLM model to use.")
flags.DEFINE_string("llm_params_file", "src/llm_params.json", "Path to JSON file containing LLM parameters mapping.")
flags.DEFINE_string("logging_level", "INFO", "Logging level.")
flags.DEFINE_string("save_dir", "models", "Directory to save the model checkpoints")
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens.")
flags.DEFINE_integer("seed", 0, "Random seed for splitting the dataset.")

def load_dataset(root: str) -> CoraDataset:
    try:
        dataset = CoraDataset(root=root)
    except Exception as e:
        logging.error("Error loading dataset: %s", e)
        raise

    # Check for processed files
    for path in dataset.processed_paths:
        if not os.path.exists(path):
            logging.error("Processed file not found: %s", path)
            raise FileNotFoundError("Processed dataset file missing.")

    logging.info("Dataset loaded successfully.")
    return dataset

def split_dataset(dataset):
    split = dataset.split(seed=FLAGS.seed)
    train_dataset = [dataset[i] for i in split["train"]]
    val_dataset = [dataset[i] for i in split["val"]]
    test_dataset = [dataset[i] for i in split["test"]]

    logging.info("Dataset split: %d train, %d validation, %d test samples.",
                 len(train_dataset), len(val_dataset), len(test_dataset))
    return train_dataset, val_dataset, test_dataset

def create_test_dataloader(test_dataset):
    # We create a DataLoader for the test dataset.
    # Note: We use a batch size of 1 to easily process individual samples.
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=NodeDataLoaderCollator())
    return test_loader

def initialize_model(lr: float = 1e-3) -> pl.LightningModule:
    # Load LLM parameters from file
    llm_params = load_llm_params(FLAGS.llm_params_file)
    if FLAGS.llm_model_name not in llm_params:
        logging.error("LLM model name '%s' not found in parameters mapping.", FLAGS.llm_model_name)
        raise ValueError(f"LLM model name '{FLAGS.llm_model_name}' not found in parameters mapping.")

    llm_num_params = llm_params[FLAGS.llm_model_name]
    logging.info("Using LLM model '%s' with %s parameters.", FLAGS.llm_model_name, llm_num_params)

    # Initialize LLM and remove hooks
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

    # Freeze LLM parameters (for inference)
    for param in glm.llm.parameters():
        param.requires_grad = False

    model = get_glm_lightning_module(method=FLAGS.method).load_from_checkpoint(
        f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt",
        model=glm,
        lr=lr,
    )
    logging.info("Model initialized successfully.")
    return model

def run_inference(model: BaseGLM, test_loader, evaluator: DatasetEvaluator, num_samples: int = 5):
    model.eval()
    results = []
    count = 0

    # Obtain maximum token length using evaluator utility.
    # (Assuming evaluator.max_class_toklen accepts a tokenizer and returns the max token length.)
    max_tok_len = evaluator.max_class_toklen(model.llm.tokenizer)

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(model.llm.device)
            # Use model.inference to generate outputs.
            out_seq = model.inference(batch, max_out_tokens=max_tok_len)
            # Here, assuming that batch.label exists and that out_seq is a list or tensor of outputs.
            # You might need to adjust if the data structure differs.
            label = batch.label if hasattr(batch, 'label') else "N/A"

            # Append the results in JSON-friendly format.
            results.append({
                "prediction": out_seq[0],
                "ground_truth": label[0]
            })
            count += 1
            if count >= num_samples:
                break

    # Print the results in JSON format.
    print(json.dumps(results, indent=2))

def main(argv):
    del argv
    logging.set_verbosity(FLAGS.logging_level)

    # Load dataset and create test dataset and loader.
    dataset = load_dataset(FLAGS.root)
    _, _, test_dataset = split_dataset(dataset)
    test_loader = create_test_dataloader(test_dataset)

    # Initialize model (for now without checkpoint loading; add that later as needed)
    model = initialize_model()

    # Create an evaluator instance. Replace with your actual evaluator if needed.
    evaluator = CoraEvaluator()

    # Run inference on first 5 test samples and print outputs in JSON.
    run_inference(model.model, test_loader, evaluator, num_samples=5)

if __name__ == "__main__":
    app.run(main)
