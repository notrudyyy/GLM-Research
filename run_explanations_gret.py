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
from typing import Type, List, Dict, Any, Union, Optional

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
flags.DEFINE_string("method", "g-retriever", "Method used during training.")
flags.DEFINE_string("dataset", "clegr-reasoning", "Dataset name used during training.")
flags.DEFINE_string("llm_model_name", "phi-3.5", "LLM model name identifier.")
flags.DEFINE_integer("seed", 0, "Random seed used during training.")
flags.DEFINE_string("save_dir", "models", "Base directory for trained models.")
flags.DEFINE_string("datasets_root", os.path.expandvars("/home/$USER/multimodal_explainability/datasets"), "Root directory for datasets.")
flags.DEFINE_string("llm_params_file", "src/llm_params.json", "Path to LLM parameters file.")
flags.DEFINE_float("lr", 1e-4, "Learning rate used during training.")
flags.DEFINE_integer("scheduler_step_size", 3, "Scheduler step size.")
flags.DEFINE_float("scheduler_gamma", 0.1, "Scheduler gamma.")
flags.DEFINE_integer("gnn_hidden_channels", 64, "GNN hidden channels.")
flags.DEFINE_integer("gnn_num_layers", 2, "GNN number of layers.")
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens.")
flags.DEFINE_string("hf_cache", "./hf_cache/", "HuggingFace cache directory.")
flags.DEFINE_integer("gpu", 0, "GPU index (-1 for CPU).")
flags.DEFINE_integer("num_examples", 2, "Total examples to analyze.")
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
    """Loads the G-Retriever model from checkpoint and extracts key components."""
    graph_data_arg = {}
    if dataset_for_init and hasattr(dataset_for_init, 'graph_data'):
        graph_data_arg['graph_data'] = dataset_for_init.graph_data

    logging.info("Initializing model structure...")
    init_model_wrapper = initialize_model(FLAGS.lr, **graph_data_arg)
    logging.info("Model structure initialized.")

    if not os.path.exists(checkpoint_path):
        logging.warning(f"Checkpoint not found at: {checkpoint_path}")
        alt_filename = os.path.basename(checkpoint_path).replace("projector_", "projector__")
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
        logging.warning(f"No specific adapter found for '{llm_model_name}'. Defaulting to Phi3Adapter.")
        return Phi3Adapter
    
def process_graph_data_for_g_retriever(batch, model_wrapper, device):
    """
    Process graph data specifically for G-Retriever models, handling edge attributes.

    Args:
        batch: The current batch from the dataloader (should be a torch_geometric.data.Batch object)
        model_wrapper: The model wrapper containing the graph encoder and projector
        device: The device to use for computation

    Returns:
        xs: List of token embeddings for the current example
    """
    xs = None

    try:
        # Move batch to device
        batch = batch.to(device)

        with torch.no_grad():
            # Encode the graph using the G-Retriever model
            graph_emb = model_wrapper.model.encode_graph(batch)
            logging.info(f"Graph embeddings shape: {graph_emb.shape}")

            # Apply node_id filtering if present
            if hasattr(batch, 'node_id') and batch.node_id is not None:
                graph_emb = graph_emb[batch.node_id]
                logging.info(f"Node-filtered embeddings shape: {graph_emb.shape}")

            # Project the graph embeddings
            projected_emb = model_wrapper.model.projector(graph_emb)
            logging.info(f"Projected embeddings shape: {projected_emb.shape}")

            # Split into token embeddings (list of Tensors)
            xs = [hi.squeeze(0) for hi in projected_emb.split(1, dim=0)]
            logging.info(f"Created {len(xs)} token embeddings")

            # Match dtype to LLM's expected dtype
            param = next(model_wrapper.model.llm.llm.parameters(), None)
            if param is not None and xs:
                model_dtype = param.dtype
                xs = [x.to(model_dtype) for x in xs]
                logging.info(f"Converted embeddings to model dtype: {model_dtype}")

            # Handle batch size alignment if number of graph batches < number of questions
            batch_unique = batch.batch.unique()
            batch_size = len(getattr(batch, 'question', [1]))  # Default to 1 if no 'question'
            if len(batch_unique) < batch_size:
                logging.info(f"Aligning batch size: {len(batch_unique)} unique batches for {batch_size} questions")
                xs = [xs[i] if i in batch_unique else None for i in range(batch_size)]

    except Exception as e:
        logging.error(f"Error processing graph data for G-Retriever: {e}", exc_info=True)
        xs = None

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

def process_attention_maps(hook_outputs):
    """Process and combine attention maps from model hook outputs."""
    attn_list = []
    
    for key, hook_output in hook_outputs.items():
        if not key.startswith("layer_"):
            continue
            
        attn = None
        # Handle tuple outputs (common in newer transformer implementations)
        if isinstance(hook_output, tuple):
            for elem in hook_output:
                if isinstance(elem, torch.Tensor) and elem.ndim == 4 and (elem.shape[2] == elem.shape[3]):
                    attn = elem
                    break
        # Handle direct tensor outputs
        elif isinstance(hook_output, torch.Tensor):
            attn = hook_output
            
        if attn is None:
            continue
            
        # Process attention tensor based on its dimensionality
        if attn.ndim == 4:  # [batch, heads, seq, seq]
            attn = attn[0].mean(dim=0)  # Average over attention heads
        elif attn.ndim == 3:  # [heads, seq, seq] or [batch, seq, seq]
            attn = attn.mean(dim=0)  # Average over first dimension
            
        # Skip if attention matrix isn't square (unexpected)
        if attn.shape[0] != attn.shape[1]:
            continue
            
        # Get lower triangular part (causal attention)
        lower_tri_attn = torch.tril(attn)
        attn_list.append(lower_tri_attn)
    
    # Combine attention maps across layers
    if attn_list:
        avg_attn = torch.stack(attn_list, dim=0).mean(dim=0)
        processed_attn = []
        lower_tri_list = avg_attn.cpu().tolist()
        for i, row in enumerate(lower_tri_list):
            processed_attn.append(row[:i+1])
        return processed_attn
    
    return None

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
            name=f"{FLAGS.method}_{FLAGS.dataset}_seed{FLAGS.seed}_trial{FLAGS.trial}_{FLAGS.modifier}_frac_{FLAGS.modify_fraction}_explanations",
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

    # # Split dataset and create DataLoader
    # logging.info("Splitting dataset...")
    # train_dataset_list, val_dataset_list, test_dataset_list = split_dataset(dataset, seed=FLAGS.seed)
    
    # logging.info(f"Train set size: {len(train_dataset_list)}")
    # logging.info(f"Val set size: {len(val_dataset_list)}")
    # logging.info(f"Test set size: {len(test_dataset_list)}")
    
    # if not test_dataset_list or len(test_dataset_list) == 0:
    #     logging.error("Test dataset is empty after splitting.")
    #     return
        
    # # Create and debug dataloader
    # logging.info("Creating DataLoader for the test set (batch_size=1)...")
    # test_loader = DataLoader(test_dataset_list, batch_size=1, shuffle=False, num_workers=0)
    
    # # Debug the dataloader
    # if not debug_dataloader(test_loader, max_samples=1):
    #     logging.error("Test dataloader debugging failed! Check your dataset and dataloader.")
    #     return
    # Split dataset and keep only the test split
    logging.info("Splitting dataset to extract test set only...")
    _, _, test_dataset_list = split_dataset(dataset, seed=FLAGS.seed)

    # Truncate the test set to the specified number of examples
    num_examples = FLAGS.num_examples
    test_dataset_list = test_dataset_list[:num_examples]

    # Log test set info
    logging.info(f"Using only {len(test_dataset_list)} examples from the test set.")

    if not test_dataset_list or len(test_dataset_list) == 0:
        logging.error("Test dataset is empty after slicing.")
        return

    # Create and debug dataloader
    logging.info("Creating DataLoader for the test set (batch_size=1)...")
    test_loader = DataLoader(test_dataset_list, batch_size=1, shuffle=False, num_workers=0)

    # Debug the dataloader
    if not debug_dataloader(test_loader, max_samples=1):
        logging.error("Test dataloader debugging failed! Check your dataset and dataloader.")
        return



    # Load Model - Use the correct checkpoint filename format for G-Retriever
    checkpoint_filename = f"projector_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt"
    checkpoint_path = os.path.join(FLAGS.save_dir, FLAGS.method, checkpoint_filename)
    logging.info(f"Attempting to load G-Retriever model from: {checkpoint_path}")
    
    try:
        model_wrapper, llm_wrapper, core_llm_model, tokenizer = load_and_extract_model(
            checkpoint_path, device, dataset_for_init=dataset
        )
    except FileNotFoundError as e:
        logging.error(f"Model loading failed: {e}")
        return

    # Determine adapter class based on LLM
    AdapterClass = get_adapter_cls(FLAGS.llm_model_name)

    # Create output directory
    base_save_dir = os.path.join("explanations", FLAGS.llm_model_name, FLAGS.dataset)
    os.makedirs(base_save_dir, exist_ok=True)
    logging.info(f"Saving explanations to: {base_save_dir}")

    # Process examples
    logging.info(f"Processing 'g-retriever' on '{FLAGS.dataset}' dataset.")
    examples_processed = 0
    
    for i, batch in enumerate(test_loader):
        if i < FLAGS.start_example:
            continue
        if examples_processed >= FLAGS.num_examples:
            logging.info(f"Reached target number of examples ({FLAGS.num_examples}). Stopping.")
            break

        logging.info(f"\n--- Processing Example {i} ({examples_processed + 1}/{FLAGS.num_examples}) ---")
        batch = batch.to(device)
        
        # Extract data from batch
        question = getattr(batch, 'question', None)
        if question is None:
            logging.warning(f"Skipping example {i}: 'question' attribute not found in batch.")
            continue
            
        raw_context = getattr(batch, 'context', None)
        preprocessed_context = preprocess_context(raw_context, batch_size=1)
        
        logging.info(f"Question: {question}")
        logging.info(f"Context: {preprocessed_context}")
        
        # Process graph data with G-Retriever specific handling
        xs = process_graph_data_for_g_retriever(batch, model_wrapper, device)
        if xs is None:
            logging.warning(f"Failed to process graph data for example {i}. Skipping.")
            continue
        
        # Generate response
        generated_seq = "N/A"
        try:
            with torch.no_grad():
                # Format question as list if needed
                q_list = question if isinstance(question, list) else [question]
                
                # Generate response
                generated_outputs = llm_wrapper.inference(
                    question=q_list, 
                    context=preprocessed_context, 
                    embedding=xs, 
                    max_tokens=10
                )
                generated_seq = generated_outputs[0] if generated_outputs else "N/A"
                logging.info(f"Generated output: {generated_seq}")
                
                # Tokenize the generated sequence for probability lens
                predicted_token_ids = None
                if generated_seq and generated_seq != "N/A":
                    tokenized_output = tokenizer(
                        generated_seq,
                        return_tensors="pt",
                        add_special_tokens=False,
                        padding=False,
                        truncation=True
                    )
                    predicted_token_ids = tokenized_output['input_ids'][0].to(device)
                    
        except Exception as e:
            logging.error(f"Error during inference for example {i}: {e}", exc_info=True)
            predicted_token_ids = None
        
        # Build embeddings for hooking
        try:
            with torch.no_grad():
                q_list = question if isinstance(question, list) else [question]
                inputs_embeds, attention_mask, _ = llm_wrapper._get_embeds(q_list, preprocessed_context, xs)
                llm_data = {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}
                logging.info(f"inputs_embeds shape: {inputs_embeds.shape}, attention_mask shape: {attention_mask.shape}")
        except Exception as e:
            logging.error(f"Error preparing LLM inputs for example {i}: {e}", exc_info=True)
            continue
        
        # Initialize hooked model
        prob_lens = {}
        combined_attention = None
        hooked_glm_model = None
        
        try:
            # Initialize hooked model
            hooked_glm_model = HookedGLM(
                llm_model=core_llm_model,
                tokenizer=tokenizer,
                adapter_cls=AdapterClass,
                device=device
            )
            hooked_glm_model.eval()
            
            # Convert inputs to correct dtype
            inputs_embeds, attention_mask = convert_inputs_to_model_dtype(inputs_embeds, attention_mask, core_llm_model)
            llm_data = {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}
            
            # Run forward pass with hooks to capture internal states
            with torch.no_grad():
                _ = hooked_glm_model(llm_data, output_attentions=True)
            logging.info("Ran hooked model successfully")
            
            # Compute probability lens if token IDs available
            if predicted_token_ids is not None:
                try:
                    decoded_dict_probs = compute_decoded_prob_lens(
                        hooked_glm_model.hook_outputs,
                        hooked_glm_model.adapter,
                        tokenizer,
                        target_token_ids=predicted_token_ids
                    )
                    for layer, batch_tokens in decoded_dict_probs.items():
                        prob_lens[layer] = batch_tokens[0] if batch_tokens else []
                    logging.info(f"Computed probability lens for {len(prob_lens)} layers")
                except Exception as prob_lens_err:
                    logging.error(f"Error during probability lens computation: {prob_lens_err}", exc_info=True)
                    prob_lens = {}
            
            # Process attention maps
            combined_attention = process_attention_maps(hooked_glm_model.hook_outputs)
            if combined_attention:
                logging.info("Processed attention maps successfully")
            else:
                logging.warning("No valid attention tensors found")
                
        except Exception as e:
            logging.error(f"Error during hooked model processing for example {i}: {e}", exc_info=True)
        
        finally:
            # Clean up hooks
            if hooked_glm_model is not None and hasattr(hooked_glm_model, 'adapter') and hasattr(hooked_glm_model.adapter, 'llm_model'):
                try:
                    remove_hook_from_module(hooked_glm_model.adapter.llm_model)
                    logging.debug(f"Removed hooks for example {i}")
                except Exception as cleanup_err:
                    logging.error(f"Error cleaning up hooks: {cleanup_err}")
        
        # Prepare and save output
        output_data = {
            "example_index": i,
            "question": question[0] if isinstance(question, list) else question,
            "context": preprocessed_context[0] if preprocessed_context else None,
            "ground_truth": getattr(batch, 'label', ["N/A"])[0] if hasattr(batch, 'label') else "N/A",
            "predicted_response": generated_seq,
            "prob_lens": prob_lens,
            "attention": combined_attention
        }
        
        # Save to file
        json_file_path = os.path.join(base_save_dir, f"example_{i}.json")
        try:
            with open(json_file_path, "w") as f:
                json.dump(output_data, f, indent=2, cls=NpEncoder)
            logging.info(f"Saved explanation JSON to {json_file_path}")
            
            # Log to WandB if enabled
            if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled" and wandb is not None and wandb.run is not None:
                try:
                    # Log key metrics
                    wandb_log_data = {
                        f"example_{i}/question": output_data["question"],
                        f"example_{i}/predicted_response": output_data["predicted_response"],
                        f"example_{i}/ground_truth": output_data["ground_truth"]
                    }
                    wandb.log(wandb_log_data, step=i)
                    wandb.save(json_file_path, base_path=base_save_dir)
                except Exception as wandb_err:
                    logging.warning(f"Failed to log example {i} to WandB: {wandb_err}")
                    
        except TypeError as e:
            logging.error(f"Error serializing JSON for example {i}: {e}")
            logging.warning("Skipping saving this example due to serialization error.")
        except Exception as e:
            logging.error(f"Error saving file for example {i}: {e}", exc_info=True)
        
        examples_processed += 1
    
    logging.info(f"Finished processing. Total examples analyzed: {examples_processed}")
    if wandb is not None and wandb.run is not None:
        wandb.finish()

if __name__ == "__main__":
    app.run(main)