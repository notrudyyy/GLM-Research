#!/usr/bin/env python3
import os
import json
import torch
import random
import numpy as np
from absl import app, flags, logging
from torch_geometric.loader import DataLoader
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader as TorchDataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Import datasets.
from src.data import get_dataset
from src.data.cora import CoraDataset
from src.data.pubmed import PubMedDataset
from src.data.expla_graphs import ExplaGraphsDataset
from src.data.computers import ComputersDataset

# Import GraphSAGE from your model repository.
from src.models import GraphSAGE
from src.models import GAT # for g-ret

# -----------------------------
# Flags configuration
# -----------------------------
FLAGS = flags.FLAGS
flags.DEFINE_string("hf_cache", "./hf_cache/", "HF cache directory.")
flags.DEFINE_string("datasets_root", "./datasets/", "Datasets root.")
flags.DEFINE_integer("batch_size", 1, "Batch size for loading the dataset.")
# Choose dataset: "cora", "pubmed", or "expla_graphs".
flags.DEFINE_string("dataset", "cora", "Dataset name. [cora, pubmed, expla_graphs]")
flags.DEFINE_integer("seed", 0, "Random seed.")  # Options: 0, 42, 1918, 2004, 2024, etc.

# New flags for saving directories, method, model variant, and wandb.
flags.DEFINE_string("save_dir", "models", "Directory for saved models.")
flags.DEFINE_string("method", "tea-glm", "Method name.")
flags.DEFINE_string("model_variant", "Phi-3.5-mini-instruct", "Pretrain model variant. Options: 'Meta-Llama-3-8B-Instruct', 'Phi-3.5-mini-instruct'")
flags.DEFINE_bool("use_wandb", False, "Enable Weights & Biases logging.")
flags.DEFINE_string("wandb_project", "projector_probing", "wandb project name.")
flags.DEFINE_string("wandb_entity", None, "wandb team or user name.")
flags.DEFINE_enum("wandb_mode", "online", ["online", "offline", "disabled"], "wandb mode.")
flags.DEFINE_integer("trial", 1, "Trial number for run naming.")
flags.DEFINE_string("probe_save_dir", "models/probes", "Place where you want to save the probe.")
flags.DEFINE_string("gret_config_path","src/g_ret_params.json","the g-ret params are stored here to load the graph encoder")
# Model configuration.
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens to use.")
flags.DEFINE_integer("projector_out_channels", 3072, "Output channels for the projector (per token).")
flags.DEFINE_integer("gpu", 0, "GPU index to use. Set to -1 for CPU.")
flags.DEFINE_float("lr", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("epochs", 10, "Number of epochs for training the classifier probe.")

# -----------------------------
# Load the graph encoder using the pretrain path from flags.
# -----------------------------


def load_graph_encoder_gret(device):
    with open(FLAGS.gret_config_path, 'r') as f:
        all_gnn_configs = json.load(f)
    
    gnn_params_from_json = all_gnn_configs[FLAGS.dataset]
    logging.info(f"[g-retriever] Loaded GNN parameters for dataset '{FLAGS.dataset}': {gnn_params_from_json}")
    
    # Map parameters from JSON to GAT constructor arguments
    mapped_params = {
        'num_layers': gnn_params_from_json.get("num_layers"),
        'input_dim': gnn_params_from_json.get("input_dim"),
        'hidden_dim': gnn_params_from_json.get("hidden_dim"),
        'output_dim': gnn_params_from_json.get("output_dim"),
        'num_heads': gnn_params_from_json.get("num_heads"),
        'task_level': gnn_params_from_json.get("task_level"),
    }
    
    # Initialize GAT model with mapped parameters and move to specified device
    gnn = GAT(**mapped_params).to(device)
    gnn.out_channels = mapped_params["output_dim"]  # Adjust out_channels attribute
    
    # Determine model variant suffix for checkpoint path
    variant_lower = FLAGS.model_variant.lower()
    suffix = ""
    if "llama" in variant_lower:
        suffix = "llama-8b"
    elif "phi" in variant_lower:
        suffix = "phi-3.5"
    else:
        logging.warning(f"[g-retriever] Model variant '{FLAGS.model_variant}' not explicitly handled for projector path suffix. Using default.")
    
    method_dir = FLAGS.method
    if suffix:
        projector_checkpoint_path = f"{FLAGS.save_dir}/{method_dir}/projector_{suffix}_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt"  # TODO: Add suffix if trained later for llama
    else:
        projector_checkpoint_path = f"{FLAGS.save_dir}/{method_dir}/projector_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt"
    
    logging.info(f"[g-retriever] Loading GNN state dict from projector checkpoint: {projector_checkpoint_path}")

    # Load full checkpoint and extract GNN state dictionary
    full_checkpoint = torch.load(projector_checkpoint_path, map_location=device)
    main_state_dict = full_checkpoint['state_dict']
    gnn_prefix = "model.gnn."
    gnn_state_dict = {}

    for k, v in main_state_dict.items():
        if k.startswith(gnn_prefix):
            # Remove the prefix and store the state
            gnn_state_dict[k[len(gnn_prefix):]] = v

    # Load GNN state dictionary into the model
    logging.info(f"[g-retriever] Found and extracted GNN state dict keys with prefix '{gnn_prefix}'. Loading states...")
    gnn.load_state_dict(gnn_state_dict)
    logging.info("[g-retriever] Successfully loaded graph encoder state dict.")
    
    return gnn


def load_graph_encoder(device):
    # Build path including model variant.
    pretrain_path = f"{FLAGS.save_dir}/{FLAGS.method}/pretrain_{FLAGS.dataset}_seed_{FLAGS.seed}_{FLAGS.model_variant}"
    # Expect filenames like: pretrain_{dataset}_seed_{seed}_{model_variant}_model_params.json
    params_file = f"{pretrain_path}_model_params.json"
    print('params from file:',params_file)
    with open(params_file, 'r') as f:
        params = json.load(f)
    logging.info("Graph encoder parameters: %s", params)
    gnn = GraphSAGE(**params).to(device)
    # Expect checkpoint file: pretrain_{dataset}_seed_{seed}_{model_variant}_model.pth
    checkpoint_file = f"{pretrain_path}_model.pth"
    state_dict = torch.load(checkpoint_file, map_location=device)
    gnn.load_state_dict(state_dict)
    gnn.out_channels = params["out_channels"]
    logging.info("Loaded graph encoder checkpoint from %s", checkpoint_file)
    return gnn

# -----------------------------
# Create the projector and load its checkpoint using flags.
# -----------------------------
def create_projector(gnn, device):
    projector_in_channels = gnn.out_channels
    projector = nn.Sequential(
        nn.Linear(projector_in_channels, FLAGS.n_gnn_toks * FLAGS.projector_out_channels),
        nn.Unflatten(-1, (FLAGS.n_gnn_toks, FLAGS.projector_out_channels))
    ).to(device)

    variant_lower = FLAGS.model_variant.lower()
    if "llama" in variant_lower:
        suffix = "llama-8b"
    elif "phi" in variant_lower:
        suffix = "phi-3.5"
    else:
        suffix = ""
    
    if suffix:
        checkpoint_path = f"{FLAGS.save_dir}/{FLAGS.method}/projector_{suffix}_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt" #TODO add suffix if taken from scratch 
    else:
        checkpoint_path = f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt"
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if 'state_dict' in checkpoint:
        proj_state = checkpoint['state_dict']
    else:
        proj_state = checkpoint
    projector.load_state_dict(proj_state, strict=False) # strict shifted from false to true for g-ret
    logging.info("Loaded projector checkpoint from %s", checkpoint_path)
    return projector

# -----------------------------
# Extract features by passing graph data through the encoder and projector.
# -----------------------------
def extract_features(gnn, projector, data, device):
    data = data.to(device)
    print('data.x shape',data.x.shape)
    
    x = gnn(data.x, data.edge_index, batch=data.batch)
    if hasattr(data, "node_id"):
        x = x[data.node_id]
    proj_out = projector(x)
    feature = proj_out.mean(dim=0).mean(dim=0)
    return feature

# -----------------------------
# Main script: extract features, train a linear classifier probe, evaluate, and log via wandb
# -----------------------------
def main(argv):
    del argv
    torch.manual_seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    random.seed(FLAGS.seed)
    os.environ["HF_HOME"] = FLAGS.hf_cache
    device = torch.device(f"cuda:{FLAGS.gpu}" if torch.cuda.is_available() and FLAGS.gpu >= 0 else "cpu")

    # Initialize wandb if enabled.
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled":
        import wandb
        wandb.init(
            project=FLAGS.wandb_project,
            entity=FLAGS.wandb_entity,
            mode=FLAGS.wandb_mode,
            name=f"trial_{FLAGS.trial}"
        )


    if FLAGS.dataset == "pubmed":
        logging.info("Loading processed PubMed dataset.")
        dataset = PubMedDataset(root=FLAGS.datasets_root)
    elif FLAGS.dataset == "cora":
        logging.info("Loading processed Cora dataset.")
        dataset = CoraDataset(root=FLAGS.datasets_root)
    elif FLAGS.dataset == "expla_graphs":
        logging.info("Loading processed ExplaGraphs dataset.")
        dataset = ExplaGraphsDataset(root=FLAGS.datasets_root)
    elif FLAGS.dataset == 'computers':
        logging.info("Loading processed Computers dataset.")
        dataset = ComputersDataset(root=FLAGS.datasets_root)

    else:
        logging.info("Loading dataset using get_dataset.")
        dataset = get_dataset(FLAGS.dataset)(root=FLAGS.datasets_root)


    if FLAGS.dataset == "pubmed":
        class_mapping = {
            "diabetes mellitus experimental": 0,
            "diabetes mellitus type 1": 1,
            "diabetes mellitus type 2": 2
        }
    elif FLAGS.dataset == "cora":
        class_mapping = {
            "case based": 0,
            "probabilistic methods": 1,
            "rule learning": 2,
            "reinforcement learning": 3,
            "neural networks": 4,
            "theory": 5,
            "genetic algorithms": 6
        }
    elif FLAGS.dataset =='computers':
        class_mapping = {
            "computer accessories and peripherals":0,
            "tablet accessories":1,
            "laptop accessories":2,
            "computers and tablets":3,
            "computer components":4,
            "data storage":5,
            "networking products":6,
            "monitors":7,
            "servers":8,
            "tablet replacement parts":9
        }
    else:
        logging.error("No class mapping defined for dataset %s", FLAGS.dataset)
        return

    # Load graph encoder and projector.
    if FLAGS.method == 'g-retriever':
        print('Using g-ret')
        gnn = load_graph_encoder_gret(device)
    else: 
        gnn = load_graph_encoder(device)
    projector = create_projector(gnn, device)

    # Extract features and labels.
    all_features = []
    all_labels = []
    logging.info("Extracting features for all samples...")
    print('projector',projector)
    print('gnn',gnn)
    for idx in range(len(dataset)):
        data = dataset[idx]
        feature = extract_features(gnn, projector, data, device)
        all_features.append(feature.cpu().detach())
        label_raw = data.label[0] if isinstance(data.label, (list, tuple)) else data.label
        label_str = str(label_raw).lower().strip()
        if label_str not in class_mapping:
            logging.error("Label '%s' not found in class mapping.", label_str)
            continue
        label_int = class_mapping[label_str]
        all_labels.append(label_int)

    all_features = torch.stack(all_features)
    all_labels = torch.tensor(all_labels, dtype=torch.long)
    logging.info("Features shape: %s, Labels shape: %s", all_features.shape, all_labels.shape)

    # Split into training and test sets (80/20 split).
    num_samples = all_features.size(0)
    indices = list(range(num_samples))
    random.shuffle(indices)
    split = int(0.8 * num_samples)
    train_indices, test_indices = indices[:split], indices[split:]
    train_features = all_features[train_indices]
    train_labels = all_labels[train_indices]
    test_features = all_features[test_indices]
    test_labels = all_labels[test_indices]
    train_dataset = TensorDataset(train_features, train_labels)
    test_dataset = TensorDataset(test_features, test_labels)
    train_loader = TorchDataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = TorchDataLoader(test_dataset, batch_size=32, shuffle=False)

    # -----------------------------
    # Train a linear classifier probe.
    # -----------------------------
    input_dim = FLAGS.projector_out_channels
    num_classes = len(class_mapping)
    classifier = nn.Linear(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(classifier.parameters(), lr=FLAGS.lr)

    logging.info("Training linear classifier probe for %d epochs...", FLAGS.epochs)
    loss_progression = []
    classifier.train()
    for epoch in range(FLAGS.epochs):
        running_loss = 0.0
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            outputs = classifier(batch_features)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_features.size(0)
        epoch_loss = running_loss / len(train_dataset)
        loss_progression.append(epoch_loss)
        logging.info("Epoch [%d/%d] - Loss: %.4f", epoch + 1, FLAGS.epochs, epoch_loss)

    # -----------------------------
    # Evaluate the classifier on the test set.
    # -----------------------------
    classifier.eval()
    all_preds = []
    all_true = []
    with torch.no_grad():
        for batch_features, batch_labels in test_loader:
            batch_features = batch_features.to(device)
            outputs = classifier(batch_features)
            _, preds = torch.max(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(batch_labels.numpy())
    acc = accuracy_score(all_true, all_preds)
    int_to_label = {v: k for k, v in class_mapping.items()}
    report = classification_report(
        all_true,
        all_preds,
        target_names=[int_to_label[i] for i in range(len(int_to_label))],
        output_dict=True
    )
    conf_matrix = confusion_matrix(all_true, all_preds)

    logging.info("Test Accuracy: %.4f", acc)
    logging.info("Classification Report:\n%s", json.dumps(report, indent=4))
    logging.info("Confusion Matrix:\n%s", conf_matrix)

    # -----------------------------
    # Save the classifier probe and probe results.
    # -----------------------------
    classifier_save_path = f"{FLAGS.probe_save_dir}/{FLAGS.method}/projector_multiclass_probe_{FLAGS.dataset}_seed_{FLAGS.seed}.pt"
    os.makedirs(os.path.dirname(classifier_save_path), exist_ok=True)
    torch.save(classifier.state_dict(), classifier_save_path)
    logging.info("Classifier probe saved to %s", classifier_save_path)

    probe_results = {
        "loss_progression": loss_progression,
        "test_accuracy": acc,
        "classification_report": report,
        "confusion_matrix": conf_matrix.tolist()
    }
    results_path = f"{FLAGS.probe_save_dir}/{FLAGS.method}/probe_results_{FLAGS.dataset}_seed_{FLAGS.seed}.json"
    with open(results_path, "w") as f:
        json.dump(probe_results, f, indent=4)
    logging.info("Probe results saved to %s", results_path)

    # Log the JSON results to wandb if enabled.
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled":
        import wandb
        if wandb.run is not None:
            wandb.save(results_path)

if __name__ == "__main__":
    app.run(main)
