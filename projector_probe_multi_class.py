#!/usr/bin/env python3
import os
import json
import torch
import random
import numpy as np
from absl import app, flags, logging
# Removed: from torch_geometric.loader import DataLoader (will use TorchDataLoader from torch.utils.data)
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader as TorchDataLoader # Renamed to avoid conflict
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from src import utils # Import the utils module

# Import GraphSAGE from your model repository.
from src.models import GraphSAGE
from src.models import GAT # for g-ret

# -----------------------------
# Flags configuration
# -----------------------------
FLAGS = flags.FLAGS
flags.DEFINE_string("hf_cache", "./hf_cache/", "HF cache directory.")
flags.DEFINE_string("datasets_root", "./datasets/", "Datasets root.")
# flags.DEFINE_integer("batch_size", 1, "Batch size for loading the dataset.") # Less relevant now for feature extraction
flags.DEFINE_integer("probe_batch_size", 32, "Batch size for training/evaluating the probe.") # New flag for probe
flags.DEFINE_string("dataset", "cora", "Dataset name. [cora, pubmed, expla_graphs, computers]")
flags.DEFINE_integer("seed", 0, "Random seed.")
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
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens to use.")
flags.DEFINE_integer("projector_out_channels", 3072, "Output channels for the projector (per token).")
flags.DEFINE_integer("gpu", 0, "GPU index to use. Set to -1 for CPU.")
flags.DEFINE_float("lr", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("epochs", 10, "Number of epochs for training the classifier probe.")
# Add num_workers potentially needed by utils.create_dataloaders if you use it later
# flags.DEFINE_integer("num_workers", 0, "Number of workers for dataloaders.")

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
    
    gnn.eval()
    
    return gnn


def load_graph_encoder(device):
    # Build path including model variant.
    pretrain_path = f"{FLAGS.save_dir}/{FLAGS.method}/pretrain_{FLAGS.dataset}_seed_{FLAGS.seed}_{FLAGS.model_variant}"
    # Expect filenames like: pretrain_{dataset}_seed_{seed}_{model_variant}_model_params.json
    params_file = f"{pretrain_path}_model_params.json"
    print('params from file:',params_file)
    if not os.path.exists(params_file):
        raise FileNotFoundError(f"Parameters file not found: {params_file}")
    with open(params_file, 'r') as f:
        params = json.load(f)
    logging.info("Graph encoder parameters: %s", params)
    gnn = GraphSAGE(**params).to(device)
    # Expect checkpoint file: pretrain_{dataset}_seed_{seed}_{model_variant}_model.pth
    checkpoint_file = f"{pretrain_path}_model.pth"
    if not os.path.exists(checkpoint_file):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_file}")

    state_dict = torch.load(checkpoint_file, map_location=device)
    gnn.load_state_dict(state_dict)
    gnn.out_channels = params["out_channels"]
    logging.info("Loaded graph encoder checkpoint from %s", checkpoint_file)
    gnn.eval() # Set GNN to evaluation mode after loading
    return gnn

# -----------------------------
# Create the projector and load its checkpoint using flags.
# -----------------------------

def create_projector(gnn, device):

    if FLAGS.method == 'tea-glm-clip':
        
        projector_in_channels = gnn.out_channels
        projector = torch.nn.Sequential(
            torch.nn.Linear(
                projector_in_channels, FLAGS.projector_out_channels * FLAGS.n_gnn_toks
            ),
            torch.nn.ReLU(), # Added ReLU activation
            torch.nn.LayerNorm(FLAGS.projector_out_channels * FLAGS.n_gnn_toks), # Added LayerNorm
            torch.nn.Unflatten(-1, (FLAGS.n_gnn_toks, FLAGS.projector_out_channels)),
        
        ).to(device)

    else:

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
# Extract features function
# -----------------------------
def extract_features(gnn, projector, data, device):
    data = data.to(device)

    with torch.no_grad(): # Ensure no gradients are computed during feature extraction
        x = gnn(data.x, data.edge_index, batch=data.batch if hasattr(data, 'batch') else None)
        if hasattr(data, "node_id"): # Handle node classification tasks
            x = x[data.node_id]
        # Ensure x is 2D [num_nodes_or_graphs, feature_dim] before projector
        if x.dim() == 1:
             x = x.unsqueeze(0) # Add batch dim if needed

        proj_out = projector(x) # Shape: [batch_size, n_gnn_toks, projector_out_channels]

        # Aggregation: Average over tokens and batch (if batch exists)
        # If batch_size is 1 (common in node classification probing), dim 0 is the node dim
        if proj_out.shape[0] > 1 : # If there's a batch dimension
            feature = proj_out.mean(dim=1).mean(dim=0) # Avg over tokens, then avg over batch
        else: # If batch_size is 1 or no batch dim (single graph/node set)
             feature = proj_out.mean(dim=1).squeeze(0) # Avg over tokens, remove batch dim 0

        # Ensure the output feature is 1D
        if feature.dim() != 1:
             logging.warning(f"Feature extraction resulted in unexpected shape: {feature.shape}. Applying additional mean().")
             feature = feature.mean(dim=0) # Force to 1D if something went wrong

    return feature.cpu() # Return feature on CPU


# -----------------------------
# Function to process a list of data objects and extract features/labels
# -----------------------------
def process_split(gnn, projector, data_list, class_mapping, device, split_name=""):
    all_features = []
    all_labels = []
    logging.info(f"Extracting features for {split_name} split...")
    for data in data_list:
        feature = extract_features(gnn, projector, data, device)
        all_features.append(feature) # Feature is already on CPU

        # Handle labels (ensure consistency)
        label_raw = data.label[0] if isinstance(data.label, (list, tuple)) else data.label
        # Check if label_raw is a tensor, extract value if necessary
        if isinstance(label_raw, torch.Tensor):
            if label_raw.numel() == 1:
                label_raw = label_raw.item()
            else:
                 # Handle multi-label or unexpected tensor format
                 logging.error(f"Unexpected label format in data: {label_raw}")
                 # Decide how to handle this: skip, take first, error out?
                 continue # Skipping for now

        # Convert to string and map
        label_str = str(label_raw).lower().strip()
        if label_str not in class_mapping:
            logging.error(f"Label '{label_str}' (raw: {label_raw}) not found in class mapping for {split_name} split.")
            # Decide handling: skip or assign default?
            continue # Skipping for now
        label_int = class_mapping[label_str]
        all_labels.append(label_int)

    if not all_features: # Handle case where no features were extracted (e.g., all labels failed)
         logging.error(f"No features extracted for {split_name} split. Check label mapping and data.")
         # Depending on desired behavior, return empty tensors or raise error
         return torch.empty((0, FLAGS.projector_out_channels)), torch.empty((0,), dtype=torch.long)


    # Stack features and convert labels to tensor
    try:
        all_features_tensor = torch.stack(all_features)
    except RuntimeError as e:
        logging.error(f"Error stacking features for {split_name}. Individual feature shapes might be inconsistent.")
        # Log shapes for debugging
        for i, f in enumerate(all_features):
            logging.error(f"Feature {i} shape: {f.shape}")
        raise e

    all_labels_tensor = torch.tensor(all_labels, dtype=torch.long)
    logging.info(f"{split_name} Features shape: {all_features_tensor.shape}, Labels shape: {all_labels_tensor.shape}")
    return all_features_tensor, all_labels_tensor


# -----------------------------
# Main script
# -----------------------------
def main(argv):
    del argv
    torch.manual_seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)
    random.seed(FLAGS.seed)
    os.environ["HF_HOME"] = FLAGS.hf_cache
    device = torch.device(f"cuda:{FLAGS.gpu}" if torch.cuda.is_available() and FLAGS.gpu >= 0 else "cpu")
    logging.info(f"Using device: {device}")

    # Initialize wandb if enabled.
    wandb = None
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled":
        try:
            import wandb
            wandb.init(
                project=FLAGS.wandb_project,
                entity=FLAGS.wandb_entity,
                mode=FLAGS.wandb_mode,
                name=f"{FLAGS.dataset}_{FLAGS.method}_probe_seed{FLAGS.seed}_trial{FLAGS.trial}", # More descriptive name
                config=FLAGS # Log flags
            )
            logging.info("Wandb initialized.")
        except ImportError:
            logging.warning("wandb not installed, disabling wandb logging.")
            FLAGS.use_wandb = False


    # --- Use utils to load dataset ---
    logging.info(f"Loading dataset '{FLAGS.dataset}' using utils...")
    # Assuming utils.load_dataset uses FLAGS.dataset and returns the correct dataset object
    # Make sure the dataset object returned by utils.load_dataset has a .split() method
    # And that indexing dataset[i] works as expected by utils.split_dataset
    try:
        # If utils.load_dataset is defined as shown in the prompt
        # It seems to internally use get_dataset(FLAGS.dataset)(root=root)
        # So, this should work if `utils.py` is correctly imported and structured.
        dataset = utils.load_dataset(root=FLAGS.datasets_root)
    except Exception as e:
        logging.error(f"Failed to load dataset using utils.load_dataset: {e}")
        # Fallback to original loading logic if utils fails? Or just raise error.
        raise e # Raising error is usually better

    # Define class mapping (remains the same)
    if FLAGS.dataset == "pubmed":
        class_mapping = {
            "diabetes mellitus experimental": 0,
            "diabetes mellitus type 1": 1,
            "diabetes mellitus type 2": 2
        }
    elif FLAGS.dataset == "cora":
        class_mapping = {
            "case based": 0, "probabilistic methods": 1, "rule learning": 2,
            "reinforcement learning": 3, "neural networks": 4, "theory": 5,
            "genetic algorithms": 6
        }
    elif FLAGS.dataset == 'computers':
        class_mapping = {
            "computer accessories and peripherals":0, "tablet accessories":1,
            "laptop accessories":2, "computers and tablets":3,
            "computer components":4, "data storage":5, "networking products":6,
            "monitors":7, "servers":8, "tablet replacement parts":9
        }
    # Add ExplaGraphs mapping if needed
    elif FLAGS.dataset == "expla_graphs":
         logging.warning("Class mapping for ExplaGraphs not defined in this script. Please add.")
         raise ValueError("Class mapping for ExplaGraphs is required.")
    else:
        logging.error("No class mapping defined for dataset %s", FLAGS.dataset)
        return # Or raise error


    # --- Use utils to split dataset ---
    logging.info("Splitting dataset using utils...")
    try:
        # utils.split_dataset returns lists of dataset items (graphs/nodes)
        train_data_list, val_data_list, test_data_list = utils.split_dataset(dataset, seed=FLAGS.seed)
        # We need train and test for the probe as per original code. Val could be used later.
    except Exception as e:
        logging.error(f"Failed to split dataset using utils.split_dataset: {e}")
        raise e

    # Load graph encoder and projector (after dataset loading/splitting)
    logging.info("Loading graph encoder and projector...")
    if FLAGS.method == 'g-retriever':
        print('Using g-ret') # Keep user feedback
        gnn = load_graph_encoder_gret(device)
    else:
        gnn = load_graph_encoder(device)
    projector = create_projector(gnn, device)

    # Freeze GNN and Projector parameters
    for param in gnn.parameters():
        param.requires_grad = False
    for param in projector.parameters():
        param.requires_grad = False
    gnn.eval()
    projector.eval()


    # --- Extract features SEPARATELY for train and test splits ---
    train_features, train_labels = process_split(gnn, projector, train_data_list, class_mapping, device, "Train")
    test_features, test_labels = process_split(gnn, projector, test_data_list, class_mapping, device, "Test")
    # val_features, val_labels = process_split(gnn, projector, val_data_list, class_mapping, device, "Validation")


    # --- Create DataLoaders for the PROBE using extracted features ---
    # Check if features were successfully extracted
    if train_features.nelement() == 0 or test_features.nelement() == 0:
         logging.error("Feature extraction resulted in empty tensors for train or test split. Cannot proceed.")
         return

    train_dataset_probe = TensorDataset(train_features, train_labels)
    test_dataset_probe = TensorDataset(test_features, test_labels)

    train_loader = TorchDataLoader(train_dataset_probe, batch_size=FLAGS.probe_batch_size, shuffle=True)
    test_loader = TorchDataLoader(test_dataset_probe, batch_size=FLAGS.probe_batch_size, shuffle=False)
    logging.info("Created DataLoaders for probe training and evaluation.")

    # -----------------------------
    # Train a linear classifier probe.
    # -----------------------------
    input_dim = FLAGS.projector_out_channels # Input dim is the dimension of the extracted features
    num_classes = len(class_mapping)
    classifier = nn.Linear(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(classifier.parameters(), lr=FLAGS.lr)

    logging.info("Training linear classifier probe for %d epochs...", FLAGS.epochs)
    loss_progression = []
    best_test_acc = 0.0

    for epoch in range(FLAGS.epochs):
        classifier.train() # Set classifier to train mode
        running_loss = 0.0
        total_samples = 0
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()
            outputs = classifier(batch_features)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * batch_features.size(0)
            total_samples += batch_features.size(0)

        epoch_loss = running_loss / total_samples
        loss_progression.append(epoch_loss)
        logging.info("Epoch [%d/%d] - Train Loss: %.4f", epoch + 1, FLAGS.epochs, epoch_loss)
        if wandb and wandb.run:
            wandb.log({"epoch": epoch + 1, "train_loss": epoch_loss})

        # --- Evaluate on the test set after each epoch (optional, but good practice) ---
        classifier.eval() # Set classifier to eval mode
        all_preds_epoch = []
        all_true_epoch = []
        with torch.no_grad():
            for batch_features, batch_labels in test_loader:
                batch_features = batch_features.to(device)
                outputs = classifier(batch_features)
                _, preds = torch.max(outputs, dim=1)
                all_preds_epoch.extend(preds.cpu().numpy())
                all_true_epoch.extend(batch_labels.numpy()) # Labels are already on CPU from TensorDataset

        epoch_acc = accuracy_score(all_true_epoch, all_preds_epoch)
        logging.info("Epoch [%d/%d] - Test Accuracy: %.4f", epoch + 1, FLAGS.epochs, epoch_acc)
        if wandb and wandb.run:
             wandb.log({"epoch": epoch + 1, "test_accuracy": epoch_acc})

        # Save the best model based on test accuracy
        if epoch_acc > best_test_acc:
             best_test_acc = epoch_acc
             # Save the classifier state dict for the best epoch
             best_classifier_state_path = f"{FLAGS.probe_save_dir}/{FLAGS.method}/best_projector_multiclass_probe_{FLAGS.dataset}_seed_{FLAGS.seed}.pt"
             os.makedirs(os.path.dirname(best_classifier_state_path), exist_ok=True)
             torch.save(classifier.state_dict(), best_classifier_state_path)
             logging.info(f"Saved best classifier state at epoch {epoch + 1} with accuracy {best_test_acc:.4f} to {best_classifier_state_path}")


    # -----------------------------
    # Final Evaluation using the last epoch's model (or reload best model)
    # -----------------------------
    logging.info("Performing final evaluation on the test set...")

    classifier.eval()
    all_preds_final = []
    all_true_final = []
    with torch.no_grad():
        for batch_features, batch_labels in test_loader:
            batch_features = batch_features.to(device)
            outputs = classifier(batch_features)
            _, preds = torch.max(outputs, dim=1)
            all_preds_final.extend(preds.cpu().numpy())
            all_true_final.extend(batch_labels.numpy())

    final_acc = accuracy_score(all_true_final, all_preds_final)
    int_to_label = {v: k for k, v in class_mapping.items()}
    # Handle potential missing labels in predictions if some classes weren't predicted
    target_names = [int_to_label.get(i, f"unknown_{i}") for i in sorted(list(set(all_true_final) | set(all_preds_final)))]
    # Ensure labels arg matches the range of classes present
    labels_present = sorted(list(set(all_true_final) | set(all_preds_final)))

    final_report = classification_report(
        all_true_final,
        all_preds_final,
        labels=labels_present, # Use only labels that appear in true or preds
        target_names=target_names, # Ensure this aligns with labels_present
        output_dict=True,
        zero_division=0 # Avoid warnings if a class has no support
    )
    final_conf_matrix = confusion_matrix(all_true_final, all_preds_final, labels=labels_present) # Use same labels

    logging.info("Final Test Accuracy: %.4f", final_acc)
    logging.info("Final Classification Report:\n%s", json.dumps(final_report, indent=4))
    logging.info("Final Confusion Matrix:\n%s", final_conf_matrix)


    # -----------------------------
    # Save the final classifier probe and results.
    # -----------------------------
    final_classifier_save_path = f"{FLAGS.probe_save_dir}/{FLAGS.method}/final_projector_multiclass_probe_{FLAGS.dataset}_seed_{FLAGS.seed}.pt"
    os.makedirs(os.path.dirname(final_classifier_save_path), exist_ok=True)
    torch.save(classifier.state_dict(), final_classifier_save_path)
    logging.info("Final classifier probe saved to %s", final_classifier_save_path)

    probe_results = {
        "flags": FLAGS.flag_values_dict(), # Log configuration
        "loss_progression": loss_progression,
        "final_test_accuracy": final_acc,
        "best_test_accuracy": best_test_acc, # Log best accuracy achieved during training
        "final_classification_report": final_report,
        "final_confusion_matrix": final_conf_matrix.tolist(),
        "class_mapping": class_mapping,
        "int_to_label": int_to_label,
    }
    results_path = f"{FLAGS.probe_save_dir}/{FLAGS.method}/final_probe_results_{FLAGS.dataset}_seed_{FLAGS.seed}.json"
    with open(results_path, "w") as f:
        # Use a custom encoder for numpy types if necessary, but tolist() should handle conf_matrix
        json.dump(probe_results, f, indent=4)
    logging.info("Final probe results saved to %s", results_path)

    # Log the final results and artifacts to wandb if enabled.
    if wandb and wandb.run:
        wandb.summary["final_test_accuracy"] = final_acc
        wandb.summary["best_test_accuracy"] = best_test_acc
        # Log report dictionary (wandb can handle dicts)
        wandb.log({"final_classification_report": final_report})
        # Log confusion matrix as image (optional but nice)
        try:
            wandb.log({"final_confusion_matrix": wandb.plot.confusion_matrix(
                probs=None, # Don't need probabilities
                y_true=all_true_final,
                preds=all_preds_final,
                class_names=target_names # Use names aligned with labels_present
                )})
        except Exception as e:
            logging.warning(f"Could not log confusion matrix to wandb: {e}")
            # Log the raw matrix as JSON instead
            wandb.log({"final_confusion_matrix_raw": final_conf_matrix.tolist()})

        # Save the results JSON and model file as artifacts
        wandb.save(results_path)
        wandb.save(final_classifier_save_path)
        if os.path.exists(best_classifier_state_path):
             wandb.save(best_classifier_state_path)
        wandb.finish() # End the wandb run


if __name__ == "__main__":
    app.run(main)