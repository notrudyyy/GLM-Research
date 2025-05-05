import os
import json
import torch
import numpy as np
from types import SimpleNamespace
from absl import app, flags, logging
from torch_geometric.loader import DataLoader
import lightning as pl
import dataclasses

# Import project modules.
from src.data import get_dataset
from src.data.cora import CoraDataset
from src.data.pubmed import PubMedDataset
from src.models.llm.llm_wrapper import LLM, BOS, EOS_USER
from explanation_tools.hooked_glm import HookedGLM, Phi3Adapter #TODO add the llama adapter & add get final norm for llama adapter
from explanation_tools.glm_lens import compute_decoded_prob_lens
from src.models import get_glm, get_glm_lightning_module
from src.utils import initialize_model


# WandB import.
try:
    import wandb
except ImportError:
    wandb = None
    logging.warning("wandb not installed. WandB logging will be skipped.")


# Flags configuration (Keeping flags from the original explanation script)
FLAGS = flags.FLAGS
flags.DEFINE_string("hf_cache", "./hf_cache/", "HF cache directory.")
datasets_root = os.path.expandvars("/home/$USER/multimodal_explainability/datasets")
flags.DEFINE_string("datasets_root", datasets_root, "Datasets root.")
flags.DEFINE_integer("batch_size", 1, "Batch size.")
flags.DEFINE_string("llm_model_name", "phi-3.5", "LLM model name.")
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens to use (relevant for model init).") # Kept, might be needed by initialize_model
flags.DEFINE_string("save_dir", "models", "Directory where model checkpoints are saved.")
flags.DEFINE_string("method", "tea-glm", "Method used for the GLM checkpoint. [glm-lite, tea-glm, g-retriever]")
flags.DEFINE_string("dataset", "cora", "Dataset name. [cora, pubmed, history, photo, computers, complex-web-questions, clegr-reasoning, clegr-facts]")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_integer("gpu", 0, "GPU index to use. Set to -1 for CPU.")
flags.DEFINE_integer("num_examples", 2, "Number of examples to run lens for.")
flags.DEFINE_integer("start_example", 0, "Starting example index to process")
flags.DEFINE_string("class_to_select", "theory", "Class to select for examples (classification mode).")
flags.DEFINE_string("class_list", "", "Comma-separated list of class names to process (classification mode). Overrides class_to_select.")
flags.DEFINE_float("lr", 1e-3, "Learning rate (needed for loading).") 
flags.DEFINE_string(
    "llm_params_file",
    "src/llm_params.json",
    "Path to JSON file containing LLM parameters mapping (relevant for model init).",
)

flags.DEFINE_integer("scheduler_step_size", 3, "Step size for StepLR scheduler.")
flags.DEFINE_float("scheduler_gamma", 0.1, "Decay factor for StepLR scheduler.")
flags.DEFINE_float("gradient_clip_val", 1.0, "Value for gradient clipping.")

flags.DEFINE_bool("use_wandb", False, "Enable Weights & Biases logging.")
flags.DEFINE_string("wandb_project", "glm-explanations", "wandb project name.") 
flags.DEFINE_string("wandb_entity", None, "wandb team or user name.")
flags.DEFINE_enum("wandb_mode", "online", ["online", "offline", "disabled"], "wandb mode.")
flags.DEFINE_integer("trial", 1, "Trial number for run naming.") 
flags.DEFINE_string("modifier", "default", "Modifier description for run naming.") 
flags.DEFINE_float("modify_fraction", 1.0, "Modification fraction for run naming.") 

# --- Patched LLM._encode_inputs ---
def patched_encode_inputs(self, question: list, context: list = None) -> tuple:
    batch_size = len(question)
    questions = self.tokenizer(question, add_special_tokens=False)
    if context is not None:
        context = self.tokenizer(context, add_special_tokens=False)
    eos_user_tokens = self.tokenizer(EOS_USER, add_special_tokens=False)

    # Get the device from the embedding layer's weights.
    device = self.word_embedding.weight.device

    bos_token = self.tokenizer(BOS, add_special_tokens=False, return_tensors='pt').input_ids[0].to(device)
    bos_embeds = self.word_embedding(bos_token)

    pad_token = torch.tensor(self.tokenizer.pad_token_id, device=device)
    pad_embeds = self.word_embedding(pad_token).unsqueeze(0)

    return (batch_size, questions, context, eos_user_tokens, bos_embeds, pad_embeds)

LLM._encode_inputs = patched_encode_inputs
# --- End Patched LLM._encode_inputs ---

# --- preprocess_context function (Keep as is from original) ---
def preprocess_context(context, batch_size):
    """Preprocess the context to a list of strings."""
    if context is None:
        return None
    if isinstance(context, dict):
        processed = []
        for i in range(batch_size):
            parts = []
            for key, val in context.items():
                if isinstance(val, list) and len(val) > i:
                    parts.append(f"{key}: {val[i]}")
                else:
                    parts.append(f"{key}: {val}")
            processed.append("\n".join(parts))
        return processed
    if isinstance(context, list) and all(isinstance(x, str) for x in context):
        return context
    return [str(context)] * batch_size
# --- End preprocess_context ---

def load_and_extract_model(checkpoint_path, device, dataset_for_init=None):
    graph_data_arg = {}
    if dataset_for_init and hasattr(dataset_for_init, 'graph_data'):
         graph_data_arg['graph_data'] = dataset_for_init.graph_data

    init_model_wrapper = initialize_model(FLAGS.lr, **graph_data_arg)
    loaded_model_wrapper = get_glm_lightning_module(method=FLAGS.method).load_from_checkpoint(
        checkpoint_path,
        model=init_model_wrapper.model,
        lr=FLAGS.lr,              
        graph_data=graph_data_arg.get('graph_data'),
        scheduler_step_size=FLAGS.scheduler_step_size,
        map_location=device
    )
    loaded_model_wrapper = loaded_model_wrapper.to(device, dtype=torch.float)
    logging.info("Model loaded from checkpoint %s", checkpoint_path)

    glm_model = loaded_model_wrapper.model
    print('glm_loaded')
    llm_wrapper = glm_model.llm  
    print('llm_wrapper_loaded')        
    core_llm_model = llm_wrapper.llm   
    print('core_llm_model loaded')  
    tokenizer = llm_wrapper.tokenizer    
    print('tokenizer loaded')

    # Return the main model object (for encode_graph, projector) and extracted LLM parts
    return loaded_model_wrapper, llm_wrapper, core_llm_model, tokenizer
# --- End load_and_extract_model ---


def main(argv):
    del argv
    os.environ["HF_HOME"] = FLAGS.hf_cache

    # Initialize wandb if enabled.
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled" and wandb is not None:
        wandb.init(
            project=FLAGS.wandb_project,
            entity=FLAGS.wandb_entity,
            config=FLAGS.flag_values_dict(),
            mode=FLAGS.wandb_mode,
            name=f"{FLAGS.method}_{FLAGS.dataset}_seed{FLAGS.seed}_trial{FLAGS.trial}_{FLAGS.modifier}_frac_{FLAGS.modify_fraction}_explanations",
        )

    device = torch.device(f"cuda:{FLAGS.gpu}" if torch.cuda.is_available() and FLAGS.gpu >= 0 else "cpu")
    logging.info(f"Using device: {device}")

    # Load dataset.
    dataset_cls = get_dataset(FLAGS.dataset)
    dataset = dataset_cls(root=FLAGS.datasets_root)
    test_loader = DataLoader(dataset, batch_size=FLAGS.batch_size, shuffle=False)


    # --- Branch 1: 'g-retriever' on 'clegr-reasoning' ---
    if FLAGS.method == "g-retriever" and FLAGS.dataset == "clegr-reasoning":
        logging.info("Processing 'clegr-reasoning' dataset without class filtering.")
        examples = []
        for i, data in enumerate(test_loader):
            if i < FLAGS.start_example:
                continue
            if len(examples) < FLAGS.num_examples:
                logging.info("Sample found at index %d", i)
                 # Ensure data is usable later, convert to SimpleNamespace or keep as PyG Data
                # Using SimpleNamespace to match original code's access patterns
                examples.append((i, SimpleNamespace(**{k: v for k, v in data})))
                
            
            else:
                break

        if not examples:
            logging.error("No test examples found after index %d", FLAGS.start_example)
            return

        base_save_dir = os.path.join("explanations", FLAGS.llm_model_name, FLAGS.dataset)
        os.makedirs(base_save_dir, exist_ok=True)

        # --- Load Model and Extract Components (Branch 1) ---
        checkpoint_path = f"{FLAGS.save_dir}/{FLAGS.method}/projector__{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt" #
        # Pass the dataset object if graph_data needs to be available during initialization
        model, llm_wrapper, core_llm_model, tokenizer = load_and_extract_model(checkpoint_path, device, dataset_for_init=dataset)
        model.eval() # Set model to evaluation mode

        # --- Process each example (Branch 1) ---
        for match_index, test_example in examples:
            # Access data assuming test_example is SimpleNamespace from PyG Data
            store = test_example # Keep naming consistent with original
            question = store.question # Assumes 'question' attribute exists
            raw_context = getattr(store, 'context', None) # Use getattr for optional context
            preprocessed_context = preprocess_context(raw_context, len(question)) # Assumes question is list-like

            # Get node features and edge index from dataset.graph_data
            graph_data = SimpleNamespace(
                x=dataset.graph_data.x[node_id].to(device),
                edge_index=dataset.graph_data.edge_index.to(device),
                batch=torch.zeros(len(node_id), dtype=torch.long, device=device)
            )
            # Handle edge attributes if using g-retriever method
            if FLAGS.method == "g-retriever":
                if hasattr(dataset.graph_data, 'edge_attr') and dataset.graph_data.edge_attr is not None:
                    # Get edge attributes from the full graph
                    graph_data.edge_attr = dataset.graph_data.edge_attr.to(device)

            # # --- Compute Graph Embedding ---
            # # Recreate graph data structure if needed, or use stored object directly
            # # Assuming test_example holds necessary graph attributes (x, edge_index, batch)
            # graph_data = store # Use the SimpleNamespace directly
            # graph_data.x = graph_data.x.to(device)
            # graph_data.edge_index = graph_data.edge_index.to(device)
            # # Handle batch attribute carefully - DataLoader creates it, ensure it's correct
            # if hasattr(graph_data, 'batch') and graph_data.batch is not None:
            #      graph_data.batch = graph_data.batch.to(device)
            # else: # Create a dummy batch if missing (for single graphs)
            #      graph_data.batch = torch.zeros(graph_data.x.size(0), dtype=torch.long, device=device)

            # if FLAGS.method == "g-retriever" and hasattr(graph_data, "edge_attr") and graph_data.edge_attr is not None:
            #      graph_data.edge_attr = graph_data.edge_attr.to(device)

            with torch.no_grad():
                graph_emb = model.model.encode_graph(graph_data) # Use the main model method
                if hasattr(graph_data, "node_id"):
                    graph_emb = graph_emb[graph_data.node_id]
                graph_emb = model.model.projector(graph_emb)    # Use the main model method
                xs = [hi.squeeze(0) for hi in graph_emb.split(1, dim=0)] # Keep original splitting

            # --- Inference: Generate Response ---
            with torch.no_grad():
                generated_seq = llm_wrapper.inference( 
                    question=question,
                    context=preprocessed_context,
                    embedding=xs,
                    max_tokens=10 # Keep max_tokens low as in original
                )
                logging.info("Generated output: %s", generated_seq)

            # --- Build Embeddings for Hooking ---
            with torch.no_grad():
                inputs_embeds, attention_mask, _ = llm_wrapper._get_embeds(question, preprocessed_context, xs) # Use extracted llm_wrapper
            llm_data = {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}
            logging.info("inputs_embeds shape: %s, attention_mask shape: %s", inputs_embeds.shape, attention_mask.shape)

            # --- Hooked Model: Obtain Logit Lens and Attention ---
            hooked_glm_model = HookedGLM(
                llm_model=core_llm_model, 
                tokenizer=tokenizer,      
                adapter_cls=Phi3Adapter,  
                device=device
            )
            hooked_glm_model.eval()
            with torch.no_grad():
                # Pass llm_data containing pre-computed embeddings
                _ = hooked_glm_model(llm_data, output_attentions=True)

            # --- Compute Probability Lens ---
            target_token_ids = getattr(store, "input_ids", None) or getattr(store, "inputs_ids", None)
            if target_token_ids is None:
                 logging.warning(f"Target token IDs ('input_ids' or 'inputs_ids') not found in example {match_index}. Skipping prob lens computation.")
                 prob_lens = {} # Assign empty dict if IDs are missing
            else:
                # target_token_ids = target_token_ids.to(device) 
                decoded_dict_probs = compute_decoded_prob_lens(
                    hooked_glm_model.hook_outputs,
                    hooked_glm_model.adapter,
                    tokenizer, # Use extracted tokenizer
                    target_token_ids=target_token_ids
                )
                prob_lens = {}
                for layer, batch_tokens in decoded_dict_probs.items():
                    # For batch size 1, extract the first element.
                    tokens = batch_tokens[0]
                    prob_lens[layer] = tokens

            # --- Process and Average Attention Maps Across Layers ---
            attn_list = []
            for key, hook_output in hooked_glm_model.hook_outputs.items():
                 if not key.startswith("layer_"):
                     continue
                 attn = None
                 if isinstance(hook_output, tuple):
                     for elem in hook_output:
                         # Check for typical attention tensor shape (batch, heads, seq, seq) or (batch, seq, seq)
                         if isinstance(elem, torch.Tensor) and elem.ndim >= 3 and elem.shape[-1] == elem.shape[-2]:
                             attn = elem
                             break
                 elif isinstance(hook_output, torch.Tensor) and hook_output.ndim >=3 and hook_output.shape[-1] == hook_output.shape[-2]:
                     attn = hook_output

                 if attn is None: continue

                 # Process attention: take first batch element, average heads if present
                 if attn.ndim == 4: # (batch, heads, seq_len, seq_len)
                     attn = attn[0].mean(dim=0)  # Avg heads -> (seq_len, seq_len)
                 elif attn.ndim == 3: # (batch, seq_len, seq_len)
                     attn = attn[0] # Take first batch -> (seq_len, seq_len)
                 else: continue # Skip if not expected shape

                 # Ensure square matrix
                 if attn.shape[0] != attn.shape[1]: continue

                 lower_tri_attn = torch.tril(attn) # Apply causal mask
                 attn_list.append(lower_tri_attn)


            if attn_list:
                avg_attn = torch.stack(attn_list, dim=0).mean(dim=0)
                processed_attn = []
                # Ensure avg_attn is detached and moved to CPU before converting to list
                lower_tri_list = avg_attn.detach().cpu().tolist()
                for i, row in enumerate(lower_tri_list):
                    processed_attn.append(row[:i+1]) # Keep only lower triangle
                combined_attention = processed_attn
            else:
                logging.warning(f"No valid attention tensors found for example {match_index}.")
                combined_attention = None # Set to None if no attention was processed

            # --- Prepare JSON Output for this Example ---
            output_data = {
                "ground_truth": getattr(store, "label", "N/A"), # Use getattr for safety
                "predicted_response": generated_seq,
                "prob_lens": prob_lens,
                "attention": combined_attention
            }

            json_file_path = os.path.join(base_save_dir, f"example_{match_index}.json")
            try:
                with open(json_file_path, "w") as f:
                    # Use a custom encoder to handle potential non-serializable types if needed
                    json.dump(output_data, f, indent=2)
                logging.info("Saved JSON output to %s", json_file_path)
                if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled" and wandb is not None and wandb.run is not None:
                    wandb.save(json_file_path)
            except TypeError as e:
                logging.error(f"Error serializing JSON for example {match_index}: {e}")
                logging.warning("Skipping saving this example due to serialization error.")

    # --- Branch 2: Classification Mode (Else) ---
    else:
        logging.info("Processing in classification mode.")
        # Determine which classes to process.
        if FLAGS.class_list:
            classes_to_run = [cls.strip() for cls in FLAGS.class_list.split(',') if cls.strip()]
        else:
            classes_to_run = [FLAGS.class_to_select]

        # --- Load Model and Extract Components (Branch 2) ---
        checkpoint_path = f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt"
        model, llm_wrapper, core_llm_model, tokenizer = load_and_extract_model(checkpoint_path, device, dataset_for_init=dataset)
        model.eval()

        for cur_class in classes_to_run:
            logging.info("Processing class: %s", cur_class)
            examples = []
            match_count = 0
            processed_indices = set() # Track processed indices to avoid duplicates if dataloader yields them

            for i, data in enumerate(test_loader):
                 # Ensure data has a label attribute before accessing
                 current_label = getattr(data, 'label', None)
                 if current_label is None: continue

                 # Handle label being a list or tensor
                 label_to_check = current_label[0] if isinstance(current_label, (list, torch.Tensor)) else current_label

                 if label_to_check == cur_class and i not in processed_indices:
                     match_count += 1
                     if match_count <= FLAGS.start_example: # Skip until start_example (use <= because match_count starts at 1)
                         processed_indices.add(i)
                         continue
                     if len(examples) < FLAGS.num_examples: # Collect num_examples
                         logging.info("Sample found for class '%s' at matching index %d (loader index %d)", cur_class, match_count, i)
                         # Convert PyG Data to SimpleNamespace
                         examples.append((match_count, SimpleNamespace(**{k: v for k, v in data})))
                         processed_indices.add(i)
                     else: # Stop collecting for this class once num_examples is reached
                          break # Exit inner loop once enough examples are found for the class


            if not examples:
                logging.warning("No test examples found for class %s starting after matching index %d", cur_class, FLAGS.start_example)
                continue # Skip to the next class

            base_save_dir = os.path.join("explanations", FLAGS.llm_model_name, FLAGS.dataset, cur_class)
            os.makedirs(base_save_dir, exist_ok=True)

            # --- Process each example (Branch 2) ---
            for match_index, test_example in examples:
                store = test_example
                question = store.question
                raw_context = getattr(store, 'context', None)
                preprocessed_context = preprocess_context(raw_context, len(question))
                print('Preprocessed context',preprocessed_context)

                node_id = store.node_id.to(device)

                # Get node features and edge index from dataset.graph_data
                graph_data = SimpleNamespace(
                    x=dataset.graph_data.x[node_id].to(device),
                    edge_index=dataset.graph_data.edge_index.to(device),
                    batch=torch.zeros(len(node_id), dtype=torch.long, device=device)
                )
                # Handle edge attributes if using g-retriever method
                if FLAGS.method == "g-retriever":
                    if hasattr(dataset.graph_data, 'edge_attr') and dataset.graph_data.edge_attr is not None:
                        # Get edge attributes from the full graph
                        graph_data.edge_attr = dataset.graph_data.edge_attr.to(device)

                # # --- Compute Graph Embedding ---
                # graph_data = store
                # print('graph data',graph_data)
                # graph_data.x = graph_data.x.to(device)
                # graph_data.edge_index = graph_data.edge_index.to(device)
                # if hasattr(graph_data, 'batch') and graph_data.batch is not None:
                #     graph_data.batch = graph_data.batch.to(device)
                # else:
                #     graph_data.batch = torch.zeros(graph_data.x.size(0), dtype=torch.long, device=device)

                # if FLAGS.method == "g-retriever" and hasattr(graph_data, "edge_attr") and graph_data.edge_attr is not None:
                #     graph_data.edge_attr = graph_data.edge_attr.to(device)

                with torch.no_grad():
                    graph_emb = model.model.encode_graph(graph_data)
                    if hasattr(graph_data, "node_id"):
                        graph_emb = graph_emb[graph_data.node_id]
                    graph_emb = model.model.projector(graph_emb)
                    xs = [hi.squeeze(0) for hi in graph_emb.split(1, dim=0)]

                # --- Inference: Generate Response ---
                with torch.no_grad():
                    generated_seq = llm_wrapper.inference( # Use extracted llm_wrapper
                        question=question,
                        context=preprocessed_context,
                        embedding=xs,
                        max_tokens=10
                    )
                    logging.info("Generated output: %s", generated_seq)

                # --- Build Embeddings for Hooking ---
                with torch.no_grad():
                    inputs_embeds, attention_mask, _ = llm_wrapper._get_embeds(question, preprocessed_context, xs) # Use extracted llm_wrapper
                llm_data = {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}
                logging.info("inputs_embeds shape: %s, attention_mask shape: %s", inputs_embeds.shape, attention_mask.shape)

                # --- Hooked Model: Obtain Logit Lens and Attention ---
                hooked_glm_model = HookedGLM(
                    llm_model=core_llm_model, # Use extracted core_llm_model
                    tokenizer=tokenizer,      # Use extracted tokenizer
                    adapter_cls=Phi3Adapter,  # Use appropriate adapter
                    device=device
                )
                hooked_glm_model.eval()
                with torch.no_grad():
                    _ = hooked_glm_model(llm_data, output_attentions=True)

                # --- Compute Probability Lens ---
                target_token_ids = getattr(store, "input_ids", None) or getattr(store, "inputs_ids", None)
                if target_token_ids is None:
                    logging.warning(f"Target token IDs ('input_ids' or 'inputs_ids') not found in example {match_index} for class {cur_class}. Skipping prob lens computation.")
                    prob_lens = {}
                else:
                    # target_token_ids = target_token_ids.to(device) # Uncomment if needed
                    decoded_dict_probs = compute_decoded_prob_lens(
                        hooked_glm_model.hook_outputs,
                        hooked_glm_model.adapter,
                        tokenizer, # Use extracted tokenizer
                        target_token_ids=target_token_ids
                    )
                    prob_lens = {}
                    for layer, batch_tokens in decoded_dict_probs.items():
                        tokens = batch_tokens[0]
                        prob_lens[layer] = tokens

                # --- Process and Average Attention Maps Across Layers ---
                # (Keep the attention processing logic as is from original)
                attn_list = []
                for key, hook_output in hooked_glm_model.hook_outputs.items():
                    # ... (rest of attention processing logic remains the same)
                     if not key.startswith("layer_"): continue
                     attn = None
                     if isinstance(hook_output, tuple):
                         for elem in hook_output:
                             if isinstance(elem, torch.Tensor) and elem.ndim >= 3 and elem.shape[-1] == elem.shape[-2]:
                                 attn = elem; break
                     elif isinstance(hook_output, torch.Tensor) and hook_output.ndim >=3 and hook_output.shape[-1] == hook_output.shape[-2]:
                         attn = hook_output
                     if attn is None: continue
                     if attn.ndim == 4: attn = attn[0].mean(dim=0)
                     elif attn.ndim == 3: attn = attn[0]
                     else: continue
                     if attn.shape[0] != attn.shape[1]: continue
                     lower_tri_attn = torch.tril(attn)
                     attn_list.append(lower_tri_attn)

                if attn_list:
                    avg_attn = torch.stack(attn_list, dim=0).mean(dim=0)
                    processed_attn = []
                    lower_tri_list = avg_attn.detach().cpu().tolist()
                    for i, row in enumerate(lower_tri_list):
                        processed_attn.append(row[:i+1])
                    combined_attention = processed_attn
                else:
                    logging.warning(f"No valid attention tensors found for example {match_index} in class {cur_class}.")
                    combined_attention = None

                # --- Prepare JSON Output for this Example ---
                output_data = {
                    "ground_truth": getattr(store, "label", "N/A"),
                    "predicted_response": generated_seq,
                    "prob_lens": prob_lens,
                    "attention": combined_attention
                }

                json_file_path = os.path.join(base_save_dir, f"example_{match_index}.json")
                try:
                    with open(json_file_path, "w") as f:
                        json.dump(output_data, f, indent=2)
                    logging.info("Saved JSON output to %s", json_file_path)
                    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled" and wandb is not None and wandb.run is not None:
                        wandb.save(json_file_path)
                except TypeError as e:
                    logging.error(f"Error serializing JSON for example {match_index} in class {cur_class}: {e}")
                    logging.warning("Skipping saving this example due to serialization error.")

    # Finalize wandb run if used
    if wandb_logger := wandb.run:
        wandb_logger.finish()

if __name__ == "__main__":
    app.run(main)