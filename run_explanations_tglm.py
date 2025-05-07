# -*- coding: utf-8 -*-
import os
import json
import torch
import numpy as np
from types import SimpleNamespace
import dataclasses
from absl import app, flags, logging
# Correct DataLoader import
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from typing import Type

# Import project modules
from src.utils import (load_dataset, split_dataset, initialize_model,
                       load_llm_params, remove_hook_from_module)
from src.data import get_dataset
from src.models.llm.llm_wrapper import LLM, BOS, EOS_USER
# Import explanation tools
from explanation_tools.hooked_glm import HookedGLM, LLMAdapter, Phi3Adapter, LLaMAAdapter
from explanation_tools.glm_lens import compute_decoded_prob_lens
# Import model loading utilities
from src.models import get_glm_lightning_module

# WandB import
try:
    import wandb
except ImportError:
    wandb = None
    logging.warning("wandb not installed. WandB logging will be skipped.")

# Flags configuration
FLAGS = flags.FLAGS
flags.DEFINE_string("method", "tea-glm", "Method used during training.")
flags.DEFINE_string("dataset", "cora", "Dataset name used during training.")
flags.DEFINE_string("llm_model_name", "phi-3.5", "LLM model name identifier.")
flags.DEFINE_integer("seed", 0, "Random seed used during training.")
flags.DEFINE_string("save_dir", "models", "Base directory for trained models.")
flags.DEFINE_string("datasets_root", os.path.expandvars("/scratch/$USER/datasets"), "Root directory for datasets.")
flags.DEFINE_string("llm_params_file", "src/llm_params.json", "Path to LLM parameters file.")
flags.DEFINE_float("lr", 1e-4, "Learning rate used during training.")
flags.DEFINE_integer("scheduler_step_size", 3, "Scheduler step size.")
flags.DEFINE_float("scheduler_gamma", 0.1, "Scheduler gamma.")
flags.DEFINE_integer("gnn_hidden_channels", 64, "GNN hidden channels.")
flags.DEFINE_integer("gnn_num_layers", 2, "GNN number of layers.")
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens.")
flags.DEFINE_string("hf_cache", "./hf_cache/", "HuggingFace cache directory.")
flags.DEFINE_integer("gpu", 0, "GPU index (-1 for CPU).")
flags.DEFINE_integer("num_examples", 1, "Total examples to analyze.")
flags.DEFINE_integer("start_example", 0, "Skip first N examples.")
flags.DEFINE_bool("use_wandb", False, "Enable WandB logging.")
flags.DEFINE_string("wandb_project", "glm-explanations", "WandB project.")
flags.DEFINE_string("wandb_entity", None, "WandB entity.")
flags.DEFINE_enum("wandb_mode", "online", ["online", "offline", "disabled"], "WandB mode.")
flags.DEFINE_integer("trial", 1, "WandB trial number.")
flags.DEFINE_string("modifier", "default", "WandB modifier.")
flags.DEFINE_float("modify_fraction", 1.0, "WandB modification fraction.")

def preprocess_context(context, batch_size):
    """Preprocess the context to a list of strings."""
    if context is None:
        return None
    if isinstance(context, list) and len(context) == batch_size and all(isinstance(x, str) for x in context):
        return context
    if isinstance(context, torch.Tensor):
        return [str(c.item()) if c.numel() == 1 else str(c.tolist()) for c in context]
    if isinstance(context, dict):
        processed = []
        for i in range(batch_size):
            parts = []
            for key, val in context.items():
                current_val = val[i] if isinstance(val, (list, torch.Tensor)) and len(val) > i else val
                if isinstance(current_val, torch.Tensor):
                    current_val_str = str(current_val.item()) if current_val.numel() == 1 else str(current_val.tolist())
                else:
                    current_val_str = str(current_val)
                parts.append(f"{key}: {current_val_str}")
            processed.append("\n".join(parts))
        return processed
    if isinstance(context, str):
        return [context] * batch_size
    if isinstance(context, list):
        return [str(c) for c in context]
    else:
        return [str(context)] * batch_size

def load_and_extract_model(checkpoint_path, device, dataset_for_init=None):
    """Loads the GLM from checkpoint and extracts key components."""
    graph_data_arg = {}
    if dataset_for_init and hasattr(dataset_for_init, 'graph_data'):
        graph_data_arg['graph_data'] = dataset_for_init.graph_data

    logging.info("Initializing model structure...")
    init_model_wrapper = initialize_model(FLAGS.lr, **graph_data_arg)
    logging.info("Model structure initialized.")

    if not os.path.exists(checkpoint_path):
        logging.warning(f"Checkpoint not found at: {checkpoint_path}")
        alt_filename = os.path.basename(checkpoint_path).replace("projector__", "projector_")
        alt_checkpoint_path = os.path.join(os.path.dirname(checkpoint_path), alt_filename)
        if os.path.exists(alt_checkpoint_path):
            logging.warning(f"Trying alternative checkpoint path: {alt_checkpoint_path}")
            checkpoint_path = alt_checkpoint_path
        else:
            logging.error(f"Alternative checkpoint also not found: {alt_checkpoint_path}")
            raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path} or {alt_checkpoint_path}")

    logging.info(f"Loading model weights from checkpoint: {checkpoint_path}")
    loaded_model_wrapper = get_glm_lightning_module(method=FLAGS.method).load_from_checkpoint(
        checkpoint_path,
        model=init_model_wrapper.model,
        lr=FLAGS.lr,
        graph_data=graph_data_arg.get('graph_data'),
        scheduler_step_size=FLAGS.scheduler_step_size,
        scheduler_gamma=FLAGS.scheduler_gamma,
        map_location=device
    )
    logging.info("Model weights loaded.")
    loaded_model_wrapper.eval()

    glm_model = loaded_model_wrapper.model
    llm_wrapper = glm_model.llm
    core_llm_model = llm_wrapper.llm
    tokenizer = llm_wrapper.tokenizer

    logging.info("Extracted GLM, LLM Wrapper, Core LLM, and Tokenizer.")
    print('GLM, LLM Wrapper, Core LLM, Tokenizer loaded and extracted.')
    return loaded_model_wrapper, llm_wrapper, core_llm_model, tokenizer

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().numpy().tolist()
        if dataclasses.is_dataclass(obj):
            return dataclasses.asdict(obj)
        if isinstance(obj, SimpleNamespace):
            return vars(obj)
        if isinstance(obj, bytes):
            return obj.decode('utf-8', errors='ignore')
        return super(NpEncoder, self).default(obj)

def get_adapter_cls(llm_model_name: str) -> Type[LLMAdapter]:
    """Selects the appropriate LLMAdapter based on the model name."""
    model_name_lower = llm_model_name.lower()
    if "phi-3" in model_name_lower:
        logging.info("Using Phi3Adapter.")
        return Phi3Adapter
    elif "llama" in model_name_lower:
        logging.info("Using LLaMAAdapter.")
        return LLaMAAdapter
    else:
        logging.warning(f"No specific adapter found for '{llm_model_name}'. Defaulting to LLaMAAdapter.")
        return Phi3Adapter
    
# def process_graph_data(batch, model_wrapper, dataset, device, i):
#     """
#     Process graph data and extract the relevant embeddings for the current example.
#     Simplified function that follows the TEA_GLM model's approach to handling node embeddings.
    
#     Args:
#         batch: The current batch from the dataloader
#         model_wrapper: The model wrapper containing the graph encoder and projector
#         dataset: The full dataset
#         device: The device to use for computation
#         i: The index of the current example
        
#     Returns:
#         xs: List of token embeddings for the current example node
#     """
#     xs = None
    
#     try:
#         # Extract node_id from batch (this follows TEA_GLM model's approach)
#         node_id = getattr(batch, 'node_id', None)
#         logging.info(f"Node ID from batch: {node_id}")
        
#         # Check if the dataset has graph data that should be used
#         graph_input = None
#         if hasattr(dataset, 'graph_data'):
#             logging.info("Using graph data from dataset")
#             graph_input = dataset.graph_data.to(device)
#         else:
#             logging.info("Using graph data from batch")
#             graph_input = batch
            
#         with torch.no_grad():
#             # Encode the graph
#             graph_emb = model_wrapper.model.encode_graph(graph_input)
#             logging.info(f"Graph embeddings shape: {graph_emb.shape}")
            
#             # Filter based on node_id (following TEA_GLM approach)
#             if node_id is not None:
#                 graph_emb = graph_emb[node_id]
#                 logging.info(f"Node-filtered embeddings shape: {graph_emb.shape}")
            
#             # Project the embeddings
#             projected_emb = model_wrapper.model.projector(graph_emb)
#             logging.info(f"Projected embeddings shape: {projected_emb.shape}")
            
#             # Handle list node_id case as in the TEA_GLM class
#             if isinstance(node_id, list):
#                 projected_emb = projected_emb.view(1, -1, projected_emb.shape[-1])
#                 logging.info("Reshaped embeddings for list node_id")
                
#             # Split into token embeddings
#             xs = [hi.squeeze(0) for hi in projected_emb.split(1, dim=0)]
#             logging.info(f"Created {len(xs)} token embeddings")
            
#             # Ensure embeddings match model's dtype
#             if xs and len(xs) > 0:
#                 param = next(model_wrapper.model.llm.llm.parameters(), None)
#                 if param is not None:
#                     model_dtype = param.dtype
#                     xs = [x.to(model_dtype) for x in xs]
#                     logging.info(f"Converted embeddings to model dtype: {model_dtype}")
                
#     except Exception as e:
#         logging.error(f"Error processing graph data for example {i}: {e}", exc_info=True)
#         xs = None
        
#     return xs

def process_graph_data(batch, model_wrapper, dataset, device, i):
    """
    Process graph data and extract the relevant embeddings for the current example.
    This updated function handles datasets where graph data might be an attribute of 
    the 'dataset' object (i.e., dataset.graph_data) or directly within the 'batch' 
    object (i.e., batch.x, batch.edge_index), common for datasets like
    "web-qsp", "clegr-facts", and "clegr-reasoning".

    Args:
        batch: The current batch from the dataloader. For some datasets, this
               object itself contains graph structure (e.g., .x, .edge_index).
        model_wrapper: The model wrapper containing the graph encoder and projector.
                       Expected to have model_wrapper.model.encode_graph(graph_input)
                       and model_wrapper.model.projector(embeddings).
        dataset: The full dataset object. May have a 'graph_data' attribute.
        device: The torch device to use for computation (e.g., 'cuda', 'cpu').
        i: The index of the current example (primarily for logging purposes).
        
    Returns:
        xs: A list containing one tensor of token embeddings for the current example node(s).
            The tensor shape is typically (sequence_length, embedding_dimension).
            Returns None if an error occurs during processing.
    """
    xs = None  # Initialize to None; will be returned in case of errors
    
    try:
        # Extract node_id from batch (consistent with TEA_GLM model's approach)
        node_id = getattr(batch, 'node_id', None)
        
        # If node_id is a tensor, it's good practice to move it to CPU for indexing,
        # as indexing operations are often more straightforward or required on CPU.
        if isinstance(node_id, torch.Tensor):
            node_id_for_indexing = node_id.cpu()
        else:
            node_id_for_indexing = node_id # Can be int, list, or None
            
        logging.info(f"Example {i}: Node ID from batch: {node_id_for_indexing} (original type: {type(node_id)})")
        
        # Determine the source of graph data
        graph_input_candidate = None
        source_description = ""

        # Priority 1: Use dataset.graph_data if available and not None
        if hasattr(dataset, 'graph_data') and dataset.graph_data is not None:
            logging.info(f"Example {i}: Using graph data from dataset.graph_data.")
            graph_input_candidate = dataset.graph_data
            source_description = "dataset.graph_data"
        # Priority 2: Use batch if it has .x and .edge_index (for datasets like web-qsp)
        elif hasattr(batch, 'x') and hasattr(batch, 'edge_index'):
            logging.info(f"Example {i}: Using graph data from batch object (batch.x and batch.edge_index exist).")
            graph_input_candidate = batch
            source_description = "batch object with x/edge_index"
        else:
            # Fallback: If no specific graph data source is identified,
            # attempt to use the raw batch object as graph input.
            # This maintains compatibility with the original function's implicit else case.
            logging.info(f"Example {i}: No dataset.graph_data found, and batch does not explicitly show .x/.edge_index. "
                         f"Attempting to use the raw batch as graph input.")
            graph_input_candidate = batch
            source_description = "raw batch object (fallback)"

        graph_input = None
        if graph_input_candidate is not None:
            if hasattr(graph_input_candidate, 'to') and callable(getattr(graph_input_candidate, 'to')):
                graph_input = graph_input_candidate.to(device)
                logging.info(f"Example {i}: Moved {source_description} (type: {type(graph_input_candidate)}) to device '{device}'.")
            else:
                graph_input = graph_input_candidate # Assume already on device or doesn't need moving
                logging.warning(f"Example {i}: {source_description} (type: {type(graph_input_candidate)}) "
                                f"has no .to() method. Using as is. Ensure it's on the correct device.")
        
        if graph_input is None:
            # This condition implies graph_input_candidate was None.
            raise ValueError(f"Example {i}: Graph input source is None. Cannot proceed with graph encoding.")

        with torch.no_grad(): # Ensure no gradients are computed during inference/embedding extraction
            # Encode the graph
            graph_emb = model_wrapper.model.encode_graph(graph_input)
            logging.info(f"Example {i}: Raw graph embeddings shape: {graph_emb.shape}")
            
            # Filter based on node_id (following TEA_GLM approach)
            if node_id_for_indexing is not None:
                # Perform indexing using the (potentially CPU-bound) node_id_for_indexing
                current_node_embeddings = graph_emb[node_id_for_indexing]
                
                # If a single node was selected (e.g., node_id is int),
                # current_node_embeddings might be 1D. Unsqueeze to make it 2D (1, features).
                if current_node_embeddings.dim() == 1:
                    current_node_embeddings = current_node_embeddings.unsqueeze(0)
                
                graph_emb = current_node_embeddings # Update graph_emb to the filtered embeddings
                logging.info(f"Example {i}: Node-filtered embeddings shape: {graph_emb.shape}")
            else:
                logging.info(f"Example {i}: No node_id provided or node_id is invalid for filtering. Using all graph embeddings.")
            
            # Project the embeddings
            projected_emb = model_wrapper.model.projector(graph_emb)
            logging.info(f"Example {i}: Projected embeddings shape: {projected_emb.shape}")
            
            # Handle specific reshaping if node_id was a list (as in TEA_GLM class)
            # This typically means treating embeddings of multiple nodes as a single sequence for the LLM.
            if isinstance(node_id, list): # Check original node_id type
                # If projected_emb is 2D (e.g., [num_nodes_in_list, proj_dim]),
                # unsqueeze it to make it 3D (1, num_nodes_in_list, proj_dim)
                # This treats all nodes from the list as one sequence for this example.
                if projected_emb.dim() == 2:
                    projected_emb = projected_emb.unsqueeze(0)
                    logging.info(f"Example {i}: Reshaped projected_emb for list node_id to: {projected_emb.shape}")
                elif projected_emb.dim() == 3 and projected_emb.shape[0] == 1:
                    logging.info(f"Example {i}: projected_emb for list node_id already in suitable shape: {projected_emb.shape}")
                else:
                    # This case indicates an unexpected shape for 'projected_emb' when node_id is a list.
                    # The original TEA_GLM code used `projected_emb.view(1, -1, projected_emb.shape[-1])`.
                    # If the current shape is not (num_nodes, dim) or (1, num_nodes, dim), this view might behave unexpectedly
                    # or the projector's output format for list node_ids needs clarification.
                    # For now, we log a warning. If the projector returns e.g. (N, P_tok, P_dim),
                    # view(1, -1, P_dim) would make it (1, N*P_tok, P_dim).
                    # The unsqueeze(0) handles the (N,D) -> (1,N,D) case.
                    logging.warning(f"Example {i}: projected_emb shape is {projected_emb.shape} for list node_id. "
                                    "Review if this shape is expected before split, or adjust projector output/reshaping logic.")

            # Split into token embeddings.
            # Assumes projected_emb is (num_examples_here_usually_1, num_tokens_in_sequence, hidden_dim).
            # .split(1, dim=0) creates a list of tensors, each [1, num_tokens, hidden_dim].
            # .squeeze(0) removes the leading dimension, resulting in [num_tokens, hidden_dim].
            xs = [hi.squeeze(0) for hi in projected_emb.split(1, dim=0)]
            logging.info(f"Example {i}: Created {len(xs)} token embedding sequence(s). Each of shape ~ (seq_len, embed_dim).")
            
            # Ensure embeddings match the language model's expected dtype
            if xs and len(xs) > 0:
                # Infer model dtype from one of its parameters
                llm_param = next(model_wrapper.model.llm.llm.parameters(), None)
                if llm_param is not None:
                    model_dtype = llm_param.dtype
                    xs = [x.to(model_dtype) for x in xs]
                    logging.info(f"Example {i}: Converted token embeddings to model dtype: {model_dtype}")
                else:
                    logging.warning(f"Example {i}: Could not determine model dtype from LLM parameters. Embeddings dtype not changed.")
            
    except Exception as e:
        logging.error(f"Error processing graph data for example {i}: {e}", exc_info=True)
        xs = None # Explicitly set xs to None on any exception
            
    return xs


def debug_dataloader(loader, max_samples=5):
    """Debug function to check if dataloader contains batches and print first few samples"""
    try:
        print(f"Dataloader length: {len(loader)}")
        print(f"Dataset length: {len(loader.dataset)}")
        
        # Try to get the first batch
        for i, batch in enumerate(loader):
            print(f"Batch {i} shape/keys: {batch}")
            if hasattr(batch, 'question'):
                print(f"  Question: {batch.question}")
            if hasattr(batch, 'context'):
                print(f"  Context: {batch.context}")
            if i >= max_samples - 1:
                break
        print("Successfully loaded batches from dataloader")
        return True
    except Exception as e:
        print(f"Error examining dataloader: {e}")
        return False

def convert_inputs_to_model_dtype(inputs_embeds, attention_mask, core_llm_model):
    """Convert input tensors to the same dtype as the model weights."""
    # Find model's dtype by checking a parameter
    param = next(core_llm_model.parameters(), None)
    if param is not None:
        model_dtype = param.dtype
        logging.info(f"Model's parameter dtype: {model_dtype}")
        # Convert inputs to model's dtype
        inputs_embeds = inputs_embeds.to(model_dtype)
        logging.info(f"Converted inputs_embeds to dtype: {inputs_embeds.dtype}")
    return inputs_embeds, attention_mask

def main(argv):
    del argv  # Unused
    logging.set_verbosity(logging.INFO)

    # Setup
    os.environ["HF_HOME"] = FLAGS.hf_cache
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled" and wandb is not None:
        wandb.init(
            project=FLAGS.wandb_project,
            entity=FLAGS.wandb_entity,
            config=FLAGS.flag_values_dict(),
            mode=FLAGS.wandb_mode,
            name=f"{FLAGS.method}_{FLAGS.dataset}_seed{FLAGS.seed}_trial{FLAGS.trial}_{FLAGS.modifier}_frac_{FLAGS.modify_fraction}_explanations_general",
        )
        logging.info("WandB initialized.")
    else:
        logging.info("WandB disabled or not installed.")

    device = torch.device(f"cuda:{FLAGS.gpu}" if torch.cuda.is_available() and FLAGS.gpu >= 0 else "cpu")
    logging.info(f"Using device: {device}")

    # Data Loading and Preparation
    logging.info("Loading dataset...")
    dataset = load_dataset(root=FLAGS.datasets_root, dataset=FLAGS.dataset)
    logging.info(f"Dataset loaded: {dataset}")
    if not dataset or len(dataset) == 0:
        logging.error("Failed to load dataset or dataset is empty.")
        return

    # Debug dataset
    logging.info("Dataset details:")
    try:
        first_sample = dataset[0]
        logging.info(f"First sample example:")
        for key, value in vars(first_sample).items():
            if not key.startswith('_'):
                logging.info(f"  {key}: {value}")
    except Exception as e:
        logging.error(f"Error accessing dataset items: {e}")

    # Split dataset and create DataLoader
    logging.info("Splitting dataset...")
    train_dataset_list, val_dataset_list, test_dataset_list = split_dataset(dataset, seed=FLAGS.seed)
    
    logging.info(f"Train set size: {len(train_dataset_list)}")
    logging.info(f"Val set size: {len(val_dataset_list)}")
    logging.info(f"Test set size: {len(test_dataset_list)}")
    
    if not test_dataset_list or len(test_dataset_list) == 0:
        logging.error("Test dataset is empty after splitting.")
        return
        
    # Create and debug dataloader
    logging.info("Creating DataLoader for the test set (batch_size=1)...")
    test_loader = DataLoader(test_dataset_list, batch_size=1, shuffle=False, num_workers=0)
    
    # Debug the dataloader
    if not debug_dataloader(test_loader, max_samples=1):
        logging.error("Test dataloader debugging failed! Check your dataset and dataloader.")
        return
    
    # Load Model
    checkpoint_filename = f"projector__{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt"
    checkpoint_path = os.path.join(FLAGS.save_dir, FLAGS.method, checkpoint_filename)
    logging.info(f"Attempting to load model for method '{FLAGS.method}' and dataset '{FLAGS.dataset}'...")
    try:
        model_wrapper, llm_wrapper, core_llm_model, tokenizer = load_and_extract_model(
            checkpoint_path, device, dataset_for_init=dataset
        )
    except FileNotFoundError as e:
        logging.error(f"Model loading failed: {e}")
        return

    # Determine dataset style and get adapter class
    AdapterClass = get_adapter_cls(FLAGS.llm_model_name)

    # Main Processing Loop
    logging.info(f"Starting explanation process for {FLAGS.num_examples} examples from the test set...")
    examples_processed = 0
    base_save_dir = os.path.join(os.path.expandvars("/scratch/$USER/explanations2"), FLAGS.method, FLAGS.llm_model_name, FLAGS.dataset, f"seed_{FLAGS.seed}")

    os.makedirs(base_save_dir, exist_ok=True)
    logging.info(f"Saving explanations to: {base_save_dir}")

    for i, batch in enumerate(test_loader):
        if i < FLAGS.start_example:
            continue
        if examples_processed >= FLAGS.num_examples:
            logging.info(f"Reached target number of examples ({FLAGS.num_examples}). Stopping.")
            break

        logging.info(f"\n--- Processing Example - Test Loader Index: {i} (Processing count: {examples_processed + 1}/{FLAGS.num_examples}) ---")
        batch = batch.to(device)

        question = getattr(batch, 'question', None)
        if question is None:
             logging.warning(f"Skipping example {i}: 'question' attribute not found in batch.")
             continue
        raw_context = getattr(batch, 'context', None)
        preprocessed_context = preprocess_context(raw_context, batch_size=1)

        logging.info(f"Question: {question}")
        logging.info(f"Context: {preprocessed_context}")

        # Process graph data without k-hop subgraph
        xs = process_graph_data(batch, model_wrapper, dataset, device, i)

        # Inference & Tokenize Prediction
        generated_seq = "N/A"
        predicted_token_ids = None
        try:
            with torch.no_grad():
                 q_list = question if isinstance(question, list) else [question]
                 # Assuming inference returns a list of strings
                 generated_outputs = llm_wrapper.inference(
                     question=q_list, context=preprocessed_context, embedding=xs, max_tokens=20
                 )
                 if generated_outputs:
                      generated_seq = generated_outputs[0]
                 logging.info(f"Generated output: {generated_seq}")

                 # Tokenize the generated sequence for prob lens
                 if generated_seq and generated_seq != "N/A":
                     tokenized_output = tokenizer(
                         generated_seq,
                         return_tensors="pt",
                         add_special_tokens=False,
                         padding=False,
                         truncation=True
                     )
                     predicted_token_ids = tokenized_output['input_ids'][0].to(device)
                     if predicted_token_ids.numel() == 0:
                         logging.warning(f"Tokenization of generated sequence resulted in empty tensor for example {i}.")
                         predicted_token_ids = None
                     else:
                         logging.info(f"Tokenized generated sequence for prob lens. Shape: {predicted_token_ids.shape}")

        except Exception as e:
             logging.error(f"Error during inference or tokenization for example {i}: {e}", exc_info=True)
             predicted_token_ids = None

        # Build Embeddings for Hooking
        inputs_embeds, attention_mask = None, None
        try:
            with torch.no_grad():
                 q_list = question if isinstance(question, list) else [question]
                 inputs_embeds, attention_mask, _ = llm_wrapper._get_embeds(q_list, preprocessed_context, xs)
                 llm_data = {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}
                 logging.info(f"Prepared LLM inputs: embeds shape: {inputs_embeds.shape}, mask shape: {attention_mask.shape}")
        except Exception as e:
             logging.error(f"Error preparing LLM inputs for hooking for example {i}: {e}", exc_info=True)
             logging.warning(f"Skipping explanation for example {i} due to input preparation error.")
             continue

        # Hooked Model Run & Analysis
        prob_lens = {}
        combined_attention = None
        hooked_glm_model = None

        try:
            hooked_glm_model = HookedGLM(llm_model=core_llm_model, tokenizer=tokenizer, adapter_cls=AdapterClass, device=device)
            hooked_glm_model.eval()

            inputs_embeds, attention_mask = convert_inputs_to_model_dtype(inputs_embeds, attention_mask, core_llm_model)
            llm_data = {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}

            with torch.no_grad():
                _ = hooked_glm_model(llm_data, output_attentions=True)
            logging.info("Ran hooked model.")

            # Compute Probability Lens
            if predicted_token_ids is None:
                logging.warning(f"Predicted token IDs not available for example {i}. Skipping prob lens.")
            else:
                try:
                    decoded_dict_probs = compute_decoded_prob_lens(
                        hooked_glm_model.hook_outputs, hooked_glm_model.adapter, tokenizer,
                        target_token_ids=predicted_token_ids
                    )
                    for layer, batch_tokens in decoded_dict_probs.items():
                        prob_lens[layer] = batch_tokens[0] if batch_tokens else []
                    logging.info(f"Computed probability lens for {len(prob_lens)} layers using predicted tokens.")
                except Exception as prob_lens_err:
                    logging.error(f"Error during probability lens computation for example {i}: {prob_lens_err}", exc_info=True)
                    prob_lens = {}

            # Process Attention Maps
            attn_list = []
            for key, hook_output in hooked_glm_model.hook_outputs.items():
                if not key.startswith("layer_"): continue
                attn = None
                
                if isinstance(hook_output, tuple) and len(hook_output) > 1:
                    potential_attn = hook_output[1]
                    if isinstance(potential_attn, torch.Tensor) and potential_attn.ndim >= 3 and potential_attn.shape[-1] == potential_attn.shape[-2]:
                         attn = potential_attn
                elif isinstance(hook_output, torch.Tensor) and hook_output.ndim >= 3 and hook_output.shape[-1] == hook_output.shape[-2]:
                     attn = hook_output

                if attn is None: continue
                attn = attn.detach()
                if attn.ndim == 4:
                    if attn.shape[0] != 1: logging.warning(f"Attention batch size > 1 for {key}?")
                    attn = attn[0].mean(dim=0)
                elif attn.ndim == 3:
                    if attn.shape[0] != 1: logging.warning(f"Attention batch size > 1 for {key}?")
                    attn = attn[0]
                else:
                    logging.warning(f"Unexpected attention tensor ndim ({attn.ndim}) for {key}. Skipping.")
                    continue
                if attn.shape[0] != attn.shape[1]:
                    logging.warning(f"Attention tensor not square ({attn.shape}) for {key}. Skipping.")
                    continue
                attn_list.append(torch.tril(attn))

            if attn_list:
                avg_attn = torch.stack(attn_list, dim=0).mean(dim=0)
                processed_attn = []
                lower_tri_list = avg_attn.cpu().tolist()
                for row_idx, row in enumerate(lower_tri_list):
                    processed_attn.append(row[:row_idx+1])
                combined_attention = processed_attn
                logging.info("Processed attention maps.")
            else:
                logging.warning(f"No valid attention tensors found across layers for example {i}.")

        except Exception as e:
            logging.error(f"Error during hooked run or analysis for example {i}: {e}", exc_info=True)

        finally:
             # Clean up hooks
             if hooked_glm_model is not None and hasattr(hooked_glm_model, 'adapter') and hasattr(hooked_glm_model.adapter, 'llm_model'):
                  try:
                      remove_hook_from_module(hooked_glm_model.adapter.llm_model)
                      logging.debug(f"Removed hooks for example {i}")
                  except Exception as cleanup_err:
                      logging.error(f"Error cleaning up hooks for example {i}: {cleanup_err}")
             elif hooked_glm_model is None:
                 logging.warning("Hooked model was not initialized, skipping hook removal.")
             else:
                 logging.warning("Could not access llm_model via adapter for hook removal.")


        # --- MODIFIED: Save Results (including prob lens) ---
        output_data = {
            "example_index": i,
            "question": question[0] if isinstance(question, list) else question,
            "context": preprocessed_context[0] if preprocessed_context else None,
            "predicted_response": generated_seq,
            "prob_lens": prob_lens, 
            "attention": combined_attention
        }
        json_file_path = os.path.join(base_save_dir, f"explanation_{i}.json")
        try:
            with open(json_file_path, "w") as f:
                json.dump(output_data, f, indent=2, cls=NpEncoder)
            logging.info(f"Saved explanation JSON to {json_file_path}")
            if wandb.run is not None:
                try:
                     wandb_log_data = {f"explanation_data/example_{k}": v for k, v in output_data.items()}
                     # Ensure prob_lens data is suitable for direct logging (might be large/nested)
                     # Consider logging summary stats or saving as separate artifact if too large.
                     # For now, log directly.
                     wandb.log(wandb_log_data, step=i)
                     wandb.save(json_file_path, base_path=base_save_dir)
                except Exception as wandb_err:
                     logging.warning(f"Failed to log example {i} to WandB: {wandb_err}")

        except TypeError as e:
            logging.error(f"Error serializing JSON for example {i}: {e}. Data structure might contain unsupported types.")
            print("Problematic data keys:", output_data.keys())
            logging.warning("Skipping saving this example due to serialization error.")
        except Exception as e:
             logging.error(f"Error saving file for example {i}: {e}", exc_info=True)


        examples_processed += 1

    # --- End Main Loop ---
    logging.info(f"Finished processing. Total examples analyzed: {examples_processed}")
    if wandb.run is not None:
        wandb.finish()

if __name__ == "__main__":
    app.run(main)