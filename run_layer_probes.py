#!/usr/bin/env python3
import os
import json
import torch
import random
import numpy as np
from absl import app, flags, logging
from torch_geometric.loader import DataLoader
from torch.utils.data import TensorDataset 
import logging 
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Optional WandB import.
try:
    import wandb
except ImportError:
    wandb = None
    logging.warning("wandb not installed. WandB logging will be skipped.")

# Import your modules.
from src.data import get_dataset
from src.data.cora import CoraDataset
from src.data.pubmed import PubMedDataset
from src.models.llm.llm_wrapper import LLM  # LLM wrapper model
from explanation_tools.hooked_glm import HookedGLM, Phi3Adapter
from src.models import get_glm, get_glm_lightning_module
from src.utils import load_llm_params, remove_hook_from_module

# -----------------------------
# Flags configuration.
# -----------------------------
FLAGS = flags.FLAGS
flags.DEFINE_string("hf_cache", "./hf_cache/", "HF cache directory.")
flags.DEFINE_string("datasets_root", "./datasets/", "Datasets root.")
flags.DEFINE_integer("batch_size", 4, "Batch size for processing training samples.")
flags.DEFINE_string("llm_model_name", "microsoft/Phi-3.5-mini-instruct", "LLM model name.")
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens to use.")
flags.DEFINE_string("save_dir", "models", "Directory where model checkpoints are saved.")
flags.DEFINE_string("method", "tea-glm", "Method to use for GLM. [glm-lite, tea-glm, g-retriever]")
flags.DEFINE_string("dataset", "pubmed", "Dataset name. [cora, pubmed, expla_graphs]")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_integer("gpu", 0, "GPU index to use. Set to -1 for CPU.")
flags.DEFINE_float("lr", 1e-3, "Learning rate for the probe optimizer.")
flags.DEFINE_integer("epochs", 10, "Number of epochs for training each probe.")
flags.DEFINE_bool("use_wandb", False, "Enable Weights & Biases logging.")
flags.DEFINE_string("wandb_project", "wandb_layer_probes", "wandb project name.")
flags.DEFINE_string("wandb_entity", None, "wandb team or user name.")
flags.DEFINE_enum("wandb_mode", "online", ["online", "offline", "disabled"], "wandb mode.")
flags.DEFINE_integer("trial", 1, "Trial number for run naming.")
flags.DEFINE_string("probe_save_dir", "probes", "Directory to save probe checkpoints and results.")
flags.DEFINE_string(
    "llm_params_file",
    "src/llm_params.json",
    "Path to JSON file containing LLM parameters mapping.",
)


# -----------------------------
# Function: Train a probe given features and labels.
# -----------------------------
def train_probe_for_layer(features, labels, epochs, lr, device, layer_key=""):
    
    features = features.float()
    input_dim = features.shape[1]
    num_classes = int(labels.max().item() + 1)  # assuming labels are 0-indexed
    probe = nn.Linear(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(probe.parameters(), lr=lr)

    logging.info("Training probe for %s: input dim=%d, num_classes=%d, total samples (train+test)=%d", 
                 layer_key, input_dim, num_classes, features.size(0))

    # Create an 80/20 train-test split.
    N = features.size(0)
    indices = torch.randperm(N)
    split = int(0.8 * N)
    train_idx, test_idx = indices[:split], indices[split:]
    train_feats = features[train_idx]
    train_labels = labels[train_idx]
    test_feats = features[test_idx]
    test_labels = labels[test_idx]

    train_dataset = TensorDataset(train_feats, train_labels)
    test_dataset = TensorDataset(test_feats, test_labels)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False)

    loss_progression = []
    for epoch in range(epochs):
        probe.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            outputs = probe(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_x.size(0)
        epoch_loss = running_loss / len(train_dataset)
        loss_progression.append(epoch_loss)
        logging.info("Layer %s, Epoch [%d/%d]: Loss = %.4f", layer_key, epoch + 1, epochs, epoch_loss)

    # Evaluate the probe.
    probe.eval()
    all_preds = []
    all_true = []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            outputs = probe(batch_x)
            _, preds = torch.max(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(batch_y.numpy())
    test_acc = accuracy_score(all_true, all_preds)
    report = classification_report(all_true, all_preds, output_dict=True)
    conf_matrix = confusion_matrix(all_true, all_preds).tolist()

    logging.info("Layer %s: Completed training probe. Final Test Accuracy = %.4f", layer_key, test_acc)
    results = {
        "loss_progression": loss_progression,
        "test_accuracy": test_acc,
        "classification_report": report,
        "confusion_matrix": conf_matrix,
    }
    return probe, results


# -----------------------------
# Main function.
# -----------------------------
def main(argv):
    del argv
    # Set random seeds.
    torch.manual_seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    random.seed(FLAGS.seed)
    os.environ["HF_HOME"] = FLAGS.hf_cache
    device = torch.device(f"cuda:{FLAGS.gpu}" if torch.cuda.is_available() and FLAGS.gpu >= 0 else "cpu")

    # Initialize WandB if enabled.
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled" and wandb is not None:
        wandb.init(
            project=FLAGS.wandb_project,
            entity=FLAGS.wandb_entity,
            config=FLAGS.flag_values_dict(),
            mode=FLAGS.wandb_mode,
            name=f"{FLAGS.method}_{FLAGS.dataset}_seed{FLAGS.seed}_trial{FLAGS.trial}"
        )

    # Load dataset (we assume the training set is the entire dataset for probing).
    if FLAGS.dataset == "cora":
        logging.info("Loading processed Cora dataset.")
        dataset = CoraDataset(root=FLAGS.datasets_root)
    elif FLAGS.dataset == "pubmed":
        logging.info("Loading processed PubMed dataset.")
        dataset = PubMedDataset(root=FLAGS.datasets_root)
    else:
        logging.info("Loading dataset using get_dataset.")
        dataset = get_dataset(FLAGS.dataset)(root=FLAGS.datasets_root)
    data_loader = DataLoader(dataset, batch_size=FLAGS.batch_size, shuffle=False)

    
    llm_params = load_llm_params(FLAGS.llm_params_file)
    # if FLAGS.llm_model_name not in llm_params:
    #     logging.error("LLM model name '%s' not found in parameters mapping.", FLAGS.llm_model_name)
    #     raise ValueError(f"LLM model name '{FLAGS.llm_model_name}' not found in parameters mapping.")
    llm_num_params = llm_params['phi-3.5']
    logging.info("Using LLM model '%s' with %s parameters.", FLAGS.llm_model_name, llm_num_params)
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
    # Freeze LLM and GNN parameters.
    for param in glm.llm.parameters():
        param.requires_grad = False
    for param in glm.gnn.parameters():
        param.requires_grad = False
    model = get_glm_lightning_module(method=FLAGS.method)(model=glm, lr=FLAGS.lr)

    # ---- Cache hook outputs for all training samples ----
    # We will run the transformer with the projector outputs as inputs.
    # We assume that the GLM returns graph embeddings from which we can obtain inputs for the LLM.
    hooked_glm = HookedGLM(
        llm_model=model.model.llm.llm,
        tokenizer=model.model.llm.tokenizer,
        adapter_cls=Phi3Adapter,
        device=device
    )
    hooked_glm.eval()

    # Prepare a cache dictionary for each layer. Keys: "layer_0", ...; values: list of tensors.
    hook_cache = {}
    label_list = []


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
    else:
        logging.error("No class mapping defined for dataset %s", FLAGS.dataset)
        return
    # Process training samples in batches.
    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)
            # --- Compute Graph Embedding ---
            graph_emb = glm.encode_graph(batch)
            if hasattr(batch, "node_id"):
                graph_emb = graph_emb[batch.node_id]
            graph_emb = glm.projector(graph_emb)  # Expected shape: [B, n_gnn_toks, d_model]
            # We assume that the LLM will receive an input embedding that is (at least) longer than n_gnn_toks.
            # For this example, assume the projector outputs are padded (or integrated) into a sequence.
            # Here, we use the projector outputs directly as inputs.
            # If necessary, you can pad or concatenate with dummy tokens.
            inputs_embeds = graph_emb  # shape: [B, seq_len, d_model] where seq_len == n_gnn_toks.
            # Pass through the hooked transformer.
            # The hooked_glm is expected to run the transformer and record activations in hook_cache.
            inputs_embeds = inputs_embeds.to(model.model.llm.llm.dtype)
            _ = hooked_glm({"inputs_embeds": inputs_embeds}, output_attentions=False)
            # The hooked_glm.hook_outputs is a dict with keys "layer_0", "layer_1", ... each of shape [B, seq_len, d_model].
            # Process the outputs for each layer.
            for key, h in hooked_glm.hook_outputs.items():
                # If the hook output is a tuple, take the first element.
                if isinstance(h, tuple):
                    h = h[0]
                if key not in hook_cache:
                    hook_cache[key] = []
                hook_cache[key].append(h.detach().cpu())
            
                if hasattr(batch, "label"):
                    # If batch.label is a list of strings, map them to integers.
                    if isinstance(batch.label, list):
                        try:
                            int_labels = [class_mapping[label.lower().strip()] for label in batch.label]
                        except KeyError as e:
                            logging.error("Label mapping not found for: %s", e)
                            continue
                        label_tensor = torch.tensor(int_labels)
                        label_list.append(label_tensor.cpu())
                    elif isinstance(batch.label, torch.Tensor):
                        label_list.append(batch.label.detach().cpu())

            

    # Concatenate labels from all batches.
    if not label_list:
        logging.error("No labels found in the dataset.")
        return
    all_labels = torch.cat(label_list, dim=0)  # shape: [N]

    # Ensure the probe save directory exists.
    os.makedirs(FLAGS.probe_save_dir, exist_ok=True)

    # ---- For Each Layer: Process Cached Activations, Train Probe, Save Results ----

    sorted_layer_keys = sorted(
        [k for k in hook_cache.keys() if k.startswith("layer_")],
        key=lambda k: int(k.split('_')[1])
    )

    for layer_key in sorted_layer_keys:
        # Stack activations for this layer.
        # Expected shape: [N, seq_len, d_model]
        layer_tensor = torch.cat(hook_cache[layer_key], dim=0)
        # Efficiently delete the list for this layer from hook_cache (optional).
        del hook_cache[layer_key]

        # Flatten each sample from [10, d_model] to [10*d_model]
        N, T, D = layer_tensor.shape # [2693,10,3072]
  
        selected_flat = layer_tensor.view(N, T * D)

        # Free memory for layer_tensor and selected if needed.
        del layer_tensor

        # Train the probe on these features.
        logging.info("Training probe for %s with features of shape %s", layer_key, selected_flat.shape)
        probe, results = train_probe_for_layer(selected_flat, all_labels, epochs=FLAGS.epochs, lr=FLAGS.lr, device=device)

        # # Save probe state and training results.
        # probe_path = os.path.join(FLAGS.probe_save_dir, f"probe_{FLAGS.dataset}_{layer_key}_seed_{FLAGS.seed}.pt")
        # torch.save(probe.state_dict(), probe_path)
        # logging.info("Probe for %s saved to %s", layer_key, probe_path)

        results_path = os.path.join(FLAGS.probe_save_dir, f"probe_results_{FLAGS.dataset}_{layer_key}_seed_{FLAGS.seed}.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=4)
        logging.info("Probe results for %s saved to %s", layer_key, results_path)

        # Optionally log to WandB.
        if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled" and wandb is not None and wandb.run is not None:
            wandb.save(results_path)

        # Free the selected_flat tensor to release memory.
        del selected_flat

    if FLAGS.use_wandb and wandb is not None:
        wandb.finish()

if __name__ == "__main__":
    app.run(main)
