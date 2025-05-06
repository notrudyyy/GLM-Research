import os
import json
import random
import logging
from typing import Dict, Tuple, Any

import torch
import numpy as np
from torch import nn, optim
from torch.utils.data import TensorDataset, DataLoader as TorchDataLoader
from sklearn.metrics import accuracy_score, classification_report

from absl import app, flags, logging as absl_logging
from tqdm import tqdm

# Import WandbLogger for logging
from pytorch_lightning.loggers import WandbLogger
import wandb

# Import Optuna for hyperparameter optimization
import optuna

from src.utils import get_glm_lightning_module, initialize_model, load_dataset
from src.data import get_dataset
from src.data.cora import CoraDataset
from src.data.pubmed import PubMedDataset
from src.data.expla_graphs import ExplaGraphsDataset
from src.models import GraphSAGE

# -----------------------------
# Flags Configuration
# -----------------------------
FLAGS = flags.FLAGS

flags.DEFINE_string("method", "tea-glm", "Method to use for training.")
# flags.DEFINE_string("root", "datasets", "Root directory for raw and processed data.")
flags.DEFINE_string("root", os.path.expandvars("/home/$USER/multimodal_explainability/datasets"), "Root directory for datasets.")
flags.DEFINE_string("dataset", "cora", "The dataset to use.")
flags.DEFINE_integer("num_gpus", 1, "Number of GPUs for training.")
flags.DEFINE_integer("seed", 0, "The random seed for model & data split.")
flags.DEFINE_integer("trial", 0, "Trial number for the linear probe run.")
flags.DEFINE_integer("batch_size", 32, "Batch size for the training DataLoader (for GNN training).")
flags.DEFINE_float("lr", 1e-3, "Learning rate for the optimizer (for GNN training).")
flags.DEFINE_integer("epochs", 10, "Number of epochs for training with Lightning (for GNN training).")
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

# scheduler and gradient clipping flags
flags.DEFINE_integer("scheduler_step_size", 3, "Step size for StepLR scheduler.")
flags.DEFINE_float("scheduler_gamma", 0.1, "Decay factor for StepLR scheduler.")
flags.DEFINE_float("gradient_clip_val", 1.0, "Value for gradient clipping.")

# wandb-related flags
flags.DEFINE_bool("use_wandb", False, "Enable Weights & Biases logging.")
flags.DEFINE_string("wandb_project", "probing-glms", "wandb project name.")
flags.DEFINE_string("wandb_entity", None, "wandb team or user name.")
flags.DEFINE_enum(
    "wandb_mode", "online", ["online", "offline", "disabled"], "wandb mode."
)

# Optuna flags
flags.DEFINE_bool("use_optuna", True, "Enable Optuna for hyperparameter optimization.")
flags.DEFINE_integer("optuna_n_trials", 10, "Number of Optuna trials.")


# -----------------------------
# Utility Functions
# -----------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model(dataset):
    model = initialize_model(FLAGS.lr, graph_data=dataset.graph_data)
    model = get_glm_lightning_module(FLAGS.method).load_from_checkpoint(
        f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt",
        model=model.model,
        lr=FLAGS.lr,
        graph_data=dataset.graph_data,
        scheduler_step_size=FLAGS.scheduler_step_size,
        scheduler_gamma=FLAGS.scheduler_gamma,
    )

    encoder = model.model.gnn
    projector = model.model.projector

    return encoder, projector


# -----------------------------
# Feature Extraction
# -----------------------------
def extract_features(
    encoder: GraphSAGE, projector: nn.Module, data: Any, device: torch.device
) -> torch.Tensor:
    data = data.to(device)
    emb = encoder(data.x, data.edge_index, batch=data.batch)
    if hasattr(data, "node_id"):
        emb = emb[data.node_id]
    proj = projector(emb)
    feat = proj.mean(dim=0).mean(dim=0)
    return feat.cpu().detach()


def build_feature_matrix(
    encoder: GraphSAGE,
    projector: nn.Module,
    dataset: Any,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
    feats, labels = [], []

    all_labels = set()
    for graph in dataset:
        lbl = graph.label
        if isinstance(lbl, (list, tuple)):
            lbl = lbl[0]
        key: str = str(lbl).lower().strip()
        all_labels.add(key)

    class_map = {key: i for i, key in enumerate(sorted(all_labels))}
    absl_logging.info("Class mapping: %s", class_map)

    if hasattr(dataset, "graph_data"):
        embs = encoder(dataset.graph_data.x, dataset.graph_data.edge_index)
        for node in dataset:
            node_id = node.node_id
            feat = projector(embs[node_id]).mean(dim=0).mean(dim=0)
            feats.append(feat)
            labels.append(class_map[node.label])
    else:
        raise ValueError("Dataset does not have graph data.")

    X = torch.stack(feats)
    y = torch.tensor(labels, dtype=torch.long)
    return X, y, class_map


# -----------------------------
# Training & Evaluation
# -----------------------------
def train_linear_probe(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    lr: float,
    epochs: int,
    device: torch.device,
    wandb_logger: WandbLogger = None,
) -> nn.Module:
    num_classes = y_train.max().item() + 1
    absl_logging.info("Number of classes: %d", num_classes)

    model = nn.Linear(X_train.size(1), num_classes).to(device)
    absl_logging.info("Linear Probe Model: %s", model)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loader = TorchDataLoader(
        TensorDataset(X_train.detach(), y_train.detach()), batch_size=32, shuffle=True  # Increased batch size for linear probe
    )

    model.train()
    for epoch in tqdm(range(1, epochs + 1)):
        total, loss_sum = 0, 0.0
        for Xb, yb in loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total += Xb.size(0)
            loss_sum += loss.item() * Xb.size(0)
        avg_loss = loss_sum / total
        absl_logging.info("Epoch %d/%d - Linear Probe Loss: %.4f", epoch, epochs, avg_loss)
        if wandb_logger:
            wandb_logger.log_metrics({"linear_probe_train_loss": avg_loss}, step=epoch)
    return model


def evaluate(
    model: nn.Module,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    class_map: Dict[str, int],
    wandb_logger: WandbLogger = None,
) -> float:  # Return accuracy for Optuna
    model.eval()
    with torch.no_grad():
        logits = model(X_test)
        preds = torch.argmax(logits, dim=1)
    acc = accuracy_score(y_test.numpy(), preds.cpu().numpy())
    absl_logging.info("Test Accuracy: %.4f", acc)
    if wandb_logger:
        wandb_logger.log_metrics({"linear_probe_test_accuracy": acc})

    report_dict = classification_report(
        y_test.numpy(),
        preds.cpu().numpy(),
        target_names=[k for k in sorted(class_map, key=lambda x: class_map[x])],
        output_dict=True,
    )
    overall_metrics = report_dict["macro avg"]
    if wandb_logger:
        wandb_logger.log_metrics(
            {
                "linear_probe_precision": overall_metrics.get("precision"),
                "linear_probe_recall": overall_metrics.get("recall"),
                "linear_probe_f1": overall_metrics.get("f1-score"),
            }
        )

    absl_logging.info(
        "Linear Probe Classification Report:\n%s",
        classification_report(
            y_test.numpy(),
            preds.cpu().numpy(),
            target_names=[k for k in sorted(class_map, key=lambda x: class_map[x])],
        ),
    )
    return acc


def objective(trial: optuna.Trial, X_train, y_train, X_test, y_test, class_map, device, wandb_logger):
    # Suggest hyperparameters
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    epochs = trial.suggest_int("epochs", 5, 20)

    # Train the linear probe with suggested hyperparameters
    probe = train_linear_probe(X_train, y_train, lr, epochs, device, wandb_logger)

    # Evaluate the probe and return the accuracy
    accuracy = evaluate(probe, X_test, y_test, class_map, wandb_logger)
    return accuracy


# -----------------------------
# Main Entry Point
# -----------------------------
def main(argv):  # pylint: disable=unused-argument
    absl_logging.set_verbosity(absl_logging.INFO)

    # Initialize WandbLogger if enabled
    wandb_logger = None
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled":
        run_name = f"probe_{FLAGS.method}_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}_trial_{FLAGS.trial}"
        wandb_logger = WandbLogger(
            project=FLAGS.wandb_project,
            entity=FLAGS.wandb_entity,
            name=run_name,
            config=FLAGS.flag_values_dict(),
            log_model=False,  # Don't log the linear probe model itself
            save_dir=FLAGS.save_dir,
            mode=FLAGS.wandb_mode,
        )

    # Reproducibility for model loading and data split
    set_seed(FLAGS.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load dataset
    dataset = load_dataset(FLAGS.root)

    # Load models
    encoder, projector = load_model(dataset)

    # Features & labels
    X, y, class_map = build_feature_matrix(encoder, projector, dataset, device)

    # Data split based on seed (fixed across trials)
    split = dataset.split(FLAGS.seed)
    train_idx, test_idx = split["train"], split["test"]
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    absl_logging.info("Train size: %d, Test size: %d", len(X_train), len(X_test))

    # Log trial info and reseed for trial-specific randomness
    absl_logging.info("Running trial: %d", FLAGS.trial)
    set_seed(FLAGS.seed + FLAGS.trial)

    if FLAGS.use_optuna:
        absl_logging.info("Using Optuna for hyperparameter optimization.")
        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: objective(
                trial, X_train, y_train, X_test, y_test, class_map, device, wandb_logger
            ),
            n_trials=FLAGS.optuna_n_trials,
        )

        absl_logging.info("Optuna study finished.")
        absl_logging.info("Best trial:")
        trial = study.best_trial
        absl_logging.info(f"  Value: {trial.value}")
        absl_logging.info("  Params: ")
        for key, value in trial.params.items():
            absl_logging.info(f"    {key}: {value}")

        # Train and evaluate with the best hyperparameters
        best_probe = train_linear_probe(
            X_train,
            y_train,
            trial.params["lr"],
            trial.params["epochs"],
            device,
            wandb_logger,
        )
        evaluate(best_probe, X_test, y_test, class_map=class_map, wandb_logger=wandb_logger)

    else:
        absl_logging.info("Training and evaluating with fixed hyperparameters.")
        # Train & evaluate with fixed learning rate and epochs
        probe = train_linear_probe(
            X_train,
            y_train,
            FLAGS.lr,
            FLAGS.epochs,
            device,
            wandb_logger,
        )
        evaluate(probe, X_test, y_test, class_map=class_map, wandb_logger=wandb_logger)

    if FLAGS.use_wandb and wandb.run is not None:
        wandb.finish()

if __name__ == "__main__":
    app.run(main)