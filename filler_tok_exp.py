import csv
import os
from typing import Optional
import torch
import lightning as pl
import wandb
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
from src.data import CoraDataset, NodeDataLoaderCollator, get_dataset
from src.utils import remove_hook_from_module, load_llm_params, TimeModelCheckpoint
from src.modifiers import Modifier, ContextModifier, GraphEmbModifier

# from pytorch_lightning.strategies import DDPStrategy
from lightning.pytorch.strategies import DDPStrategy

# Define command-line flags
FLAGS = flags.FLAGS

flags.DEFINE_string("method", "tea-glm", "Method to use for training.")
flags.DEFINE_string("root", "datasets", "Root directory for raw and processed data.")
flags.DEFINE_string("dataset", "pubmed", "The dataset to use.")
flags.DEFINE_integer("seed", 42, "The random seed.")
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

# wandb-related flags
flags.DEFINE_bool("use_wandb", True, "Enable Weights & Biases logging.")
flags.DEFINE_string("wandb_project", "filler-tok-exp", "wandb project name.")
flags.DEFINE_string("wandb_entity", None, "wandb team or user name.")
flags.DEFINE_enum(
    "wandb_mode", "online", ["online", "offline", "disabled"], "wandb mode."
)


def load_dataset(root: str) -> CoraDataset:
    try:
        dataset = get_dataset(FLAGS.dataset)(root=root)
    except AssertionError as error:
        logging.error("Error during processing: %s", error)
    logging.info("Dataset processing successful.")
    return dataset


def split_dataset(dataset, seed: int):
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


def create_dataloaders(
    train_dataset, val_dataset, test_dataset, batch_size: int, num_workers: int
):
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=NodeDataLoaderCollator(),
        num_workers=num_workers,
    )
    val_loader = DataLoader(val_dataset, shuffle=False)
    test_loader = DataLoader(test_dataset, shuffle=False)
    logging.info("Data loaders created.")
    return train_loader, val_loader, test_loader


def initialize_model(lr: float) -> pl.LightningModule:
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

    llm = LLM(model_name=FLAGS.llm_model_name, num_params=llm_num_params)
    remove_hook_from_module(llm, recurse=True)

    glm = get_glm(method=FLAGS.method)(
        llm=llm,
        projector_out_channels=llm.llm.config.hidden_size,
        n_gnn_toks=FLAGS.n_gnn_toks,
        pretrain_path=f"{FLAGS.save_dir}/{FLAGS.method}/pretrain_{FLAGS.dataset}_seed_{FLAGS.seed}",
    )

    for param in glm.llm.parameters():
        param.requires_grad = False
    for param in glm.gnn.parameters():
        param.requires_grad = False

    model = get_glm_lightning_module(method=FLAGS.method)(model=glm, lr=lr)
    logging.info("Model initialized successfully.")

    assert isinstance(
        model, pl.LightningModule
    ), f"Model does not subclass LightningModule: {type(model).__name__}"
    logging.info("Model initialized and LLM parameters frozen.")
    return model


def evaluate(
    model: BaseGLM,
    loader,
    evaluator: DatasetEvaluator,
    modifier: Optional[Modifier] = None,
):
    model.eval()
    preds = []
    gts = []
    max_tok_len = evaluator.max_class_toklen(model.llm.tokenizer)

    count= 0
    with torch.no_grad():
        for data in tqdm(loader):
            if count > 1000:
                break
            data = data.to(model.llm.device)
            out_seq = model.inference(
                data, max_out_tokens=max_tok_len, modifier=modifier
            )
            label = data.label
            preds.extend(out_seq)
            gts.extend(label)
            
            count += 1

    accuracy = evaluator(preds, gts)

    # Log to wandb
    if wandb.run is not None:
        wandb.log(
            {
                "accuracy": accuracy,
            }
        )

    # Save to CSV
    os.makedirs("logs", exist_ok=True)
    with open("logs/default_output.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(["Ground Truth", "Prediction"])
        for gt, pred in zip(evaluator.gts, evaluator.preds):
            writer.writerow([gt, pred])

    if wandb.run is not None:
        wandb.save("logs/default_output.csv")

    return accuracy


def main(argv):
    del argv

    numeric_level = getattr(logging, FLAGS.logging_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError("Invalid log level: %s" % FLAGS.logging_level)
    logging.set_verbosity(numeric_level)

    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled":
        wandb.init(
            project=FLAGS.wandb_project,
            entity=FLAGS.wandb_entity,
            config=FLAGS.flag_values_dict(),
            mode=FLAGS.wandb_mode,
            name=f"{FLAGS.method}_{FLAGS.dataset}_{FLAGS.llm_model_name}_seed{FLAGS.seed}_trial{FLAGS.trial}_{FLAGS.modifier}_frac_{FLAGS.modify_fraction}",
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

    model = initialize_model(FLAGS.lr)

    model = get_glm_lightning_module(FLAGS.method).load_from_checkpoint(
        f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt",
        model=model.model,
        lr=FLAGS.lr,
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

    test_accuracy = evaluate(model.model, test_loader, evaluator, modifier=modifier)
    logging.info("Test accuracy with modifier: %.4f", test_accuracy)

    if FLAGS.use_wandb and wandb.run is not None:
        wandb.finish()


if __name__ == "__main__":
    app.run(main)
