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
from src.models.llm.llm_wrapper import LLM, BOS, EOS_USER, PAD_TOKEN_ID, PADDING_SIDE
from explanation_tools.hooked_glm import HookedGLM, Phi3Adapter
from explanation_tools.glm_lens import compute_decoded_prob_lens
from src.models import get_glm, get_glm_lightning_module
from src.utils import load_llm_params, remove_hook_from_module
# WandB import.
try:
    import wandb
except ImportError:
    wandb = None
    logging.warning("wandb not installed. WandB logging will be skipped.")

# Flags configuration.
FLAGS = flags.FLAGS
flags.DEFINE_string("hf_cache", "./hf_cache/", "HF cache directory.")
flags.DEFINE_string("datasets_root", "./datasets/", "Datasets root.")
flags.DEFINE_integer("batch_size", 1, "Batch size.")
flags.DEFINE_string("llm_model_name", "microsoft/Phi-3.5-mini-instruct", "LLM model name.")
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens to use.")
flags.DEFINE_string("save_dir", "models", "Directory where model checkpoints are saved.")
flags.DEFINE_string("method", "g-retriever", "Method to use for GLM. [glm-lite, tea-glm, g-retriever]")
flags.DEFINE_string("dataset", "clegr-reasoning", "Dataset name. [cora, pubmed, expla_graphs, clegr-reasoning]")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_integer("gpu", 0, "GPU index to use. Set to -1 for CPU.")
flags.DEFINE_integer("num_examples", 6, "Number of examples to run lens for.")
flags.DEFINE_integer("start_example", 0, "Starting example index to process")
# The following classification-related flags are maintained for other modes but will not be used with clegr.
flags.DEFINE_string("class_to_select", "case based", "Class to select for examples.")
flags.DEFINE_string("class_list", "", "Comma-separated list of class names to process. Overrides class_to_select if provided.")
flags.DEFINE_float("lr", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_string(
    "llm_params_file",
    "src/llm_params.json",
    "Path to JSON file containing LLM parameters mapping.",
)
flags.DEFINE_bool("use_wandb", False, "Enable Weights & Biases logging.")
flags.DEFINE_string("wandb_project", "glm-proj", "wandb project name.")
flags.DEFINE_string("wandb_entity", None, "wandb team or user name.")
flags.DEFINE_enum("wandb_mode", "online", ["online", "offline", "disabled"], "wandb mode.")
flags.DEFINE_integer("trial", 1, "Trial number for run naming.")
flags.DEFINE_string("modifier", "default", "Modifier description for run naming.")
flags.DEFINE_float("modify_fraction", 1.0, "Modification fraction for run naming.")

def initialize_model(lr: float) -> pl.LightningModule:
    """Initializes the model and Lightning module."""
    llm_params = load_llm_params(FLAGS.llm_params_file)
    if FLAGS.llm_model_name not in llm_params:
        logging.error("LLM model name '%s' not found in parameters mapping.", FLAGS.llm_model_name)
        raise ValueError(f"LLM model name '{FLAGS.llm_model_name}' not found in parameters mapping.")
    llm_num_params = llm_params[FLAGS.llm_model_name]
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
    model = get_glm_lightning_module(method=FLAGS.method)(model=glm, lr=lr)

    logging.info("Model initialized successfully.")
    return model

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
    
    # Load dataset.
    if FLAGS.dataset == 'pubmed':
        logging.info("Loading processed PubMed dataset.")
        dataset = PubMedDataset(root=FLAGS.datasets_root)
    elif FLAGS.dataset == 'cora':
        logging.info("Loading processed Cora dataset.")
        dataset = CoraDataset(root=FLAGS.datasets_root)
    else:
        logging.info("Loading dataset using get_dataset.")
        dataset = get_dataset(FLAGS.dataset)(root=FLAGS.datasets_root)
    
    test_loader = DataLoader(dataset, batch_size=FLAGS.batch_size, shuffle=False)

    # For 'g-retriever' method on the 'clegr' dataset, we no longer filter by class.
    if FLAGS.method == "g-retriever" and FLAGS.dataset == "clegr-reasoning":
        logging.info("Processing 'clegr-reasoning' dataset without class filtering.")
        examples = []
        for i, data in enumerate(test_loader):
            if i < FLAGS.start_example:
                continue
            if len(examples) < FLAGS.num_examples:
                logging.info("Sample found at index %d", i)
                examples.append((i, SimpleNamespace(**data.__dict__)))
            else:
                break

        if not examples:
            logging.error("No test examples found after index %d", FLAGS.start_example)
            return

        base_save_dir = os.path.join("explanations", FLAGS.llm_model_name, FLAGS.dataset)
        os.makedirs(base_save_dir, exist_ok=True)

        # Load the model once.
        model = initialize_model(FLAGS.lr)
        checkpoint_path = f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt"
        model = get_glm_lightning_module(method=FLAGS.method).load_from_checkpoint(
            checkpoint_path,
            model=model.model,
            lr=FLAGS.lr,
            map_location=device
        )
        model = model.to(device, dtype=torch.float)
        logging.info("Model loaded from checkpoint %s", checkpoint_path)

        # Process each example.
        for match_index, test_example in examples:
            store = test_example._store
            question = store.get("question")
            raw_context = store.get("context")
            preprocessed_context = preprocess_context(raw_context, len(question))
            
            # --- Compute Graph Embedding ---
            graph_data = SimpleNamespace(**store)
            graph_data.x = graph_data.x.to(device)
            graph_data.edge_index = graph_data.edge_index.to(device)
            graph_data.batch = graph_data.batch.to(device)
            if FLAGS.method == "g-retriever" and hasattr(graph_data, "edge_attr"):
                graph_data.edge_attr = graph_data.edge_attr.to(device)
            
            graph_emb = model.model.encode_graph(graph_data)
            if hasattr(graph_data, "node_id"):
                graph_emb = graph_emb[graph_data.node_id]
            graph_emb = model.model.projector(graph_emb)
            xs = [hi.squeeze(0) for hi in graph_emb.split(1, dim=0)]
            
            # --- Inference: Generate Response ---
            with torch.no_grad():
                generated_seq = model.model.llm.inference(
                    question=question,
                    context=preprocessed_context,
                    embedding=xs,
                    max_tokens=10
                )
                logging.info("Generated output: %s", generated_seq)
            
            # --- Build Embeddings for Hooking ---
            with torch.no_grad():
                inputs_embeds, attention_mask, _ = model.model.llm._get_embeds(question, preprocessed_context, xs)
            llm_data = {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}
            logging.info("inputs_embeds shape: %s, attention_mask shape: %s", inputs_embeds.shape, attention_mask.shape)
            
            # --- Hooked Model: Obtain Logit Lens and Attention ---
            hooked_glm_model = HookedGLM(
                llm_model=model.model.llm.llm,
                tokenizer=model.model.llm.tokenizer,
                adapter_cls=Phi3Adapter,
                device=device
            )
            hooked_glm_model.eval()
            with torch.no_grad():
                _ = hooked_glm_model(llm_data, output_attentions=True)
            
            # --- Compute Probability Lens ---
            target_token_ids = store.get("input_ids") or store.get("inputs_ids")
            decoded_dict_probs = compute_decoded_prob_lens(
                hooked_glm_model.hook_outputs,
                hooked_glm_model.adapter,
                model.model.llm.tokenizer,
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
                        if isinstance(elem, torch.Tensor) and elem.ndim == 4 and (elem.shape[2] == elem.shape[3]):
                            attn = elem
                            break
                elif isinstance(hook_output, torch.Tensor):
                    attn = hook_output
                if attn is None:
                    continue
                if attn.ndim == 4:
                    attn = attn[0].mean(dim=0)  # shape: (seq_len, seq_len)
                elif attn.ndim == 3:
                    attn = attn.mean(dim=0)  # shape: (seq_len, seq_len)
                if attn.shape[0] != attn.shape[1]:
                    continue
                lower_tri_attn = torch.tril(attn)
                attn_list.append(lower_tri_attn)
            
            if attn_list:
                avg_attn = torch.stack(attn_list, dim=0).mean(dim=0)
                processed_attn = []
                lower_tri_list = avg_attn.cpu().tolist()
                for i, row in enumerate(lower_tri_list):
                    processed_attn.append(row[:i+1])
                combined_attention = processed_attn
            else:
                combined_attention = None
            
            # --- Prepare JSON Output for this Example ---
            output_data = {
                "ground_truth": store.get("label", "N/A"),
                "predicted_response": generated_seq,
                "prob_lens": prob_lens,
                "attention": combined_attention
            }
            
            json_file_path = os.path.join(base_save_dir, f"example_{match_index}.json")
            with open(json_file_path, "w") as f: 
                json.dump(output_data, f, indent=2)
            logging.info("Saved JSON output to %s", json_file_path)
            
            if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled" and wandb is not None and wandb.run is not None:
                wandb.save(json_file_path)
    else:
        # Existing code path for classification-based tasks remains unchanged.
        logging.info("Processing in classification mode.")
        # Determine which classes to process.
        if FLAGS.class_list:
            classes_to_run = [cls.strip() for cls in FLAGS.class_list.split(',') if cls.strip()]
        else:
            classes_to_run = [FLAGS.class_to_select]

        # Load the model once.
        model = initialize_model(FLAGS.lr)
        checkpoint_path = f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt"
        model = get_glm_lightning_module(method=FLAGS.method).load_from_checkpoint(
            checkpoint_path,
            model=model.model,
            lr=FLAGS.lr,
            map_location=device
        )
        model = model.to(device, dtype=torch.float)
        logging.info("Model loaded from checkpoint %s", checkpoint_path)

        for cur_class in classes_to_run:
            logging.info("Processing class: %s", cur_class)
            examples = []
            match_count = 0
            for i, data in enumerate(test_loader):
                if data.label[0] == cur_class:
                    match_count += 1
                    if match_count < FLAGS.start_example:
                        continue
                    if match_count < FLAGS.start_example + FLAGS.num_examples:
                        logging.info("Sample found at matching index %d (test_loader index %d)", match_count, i)
                        examples.append((match_count, SimpleNamespace(**data.__dict__)))
                    if match_count >= FLAGS.start_example + FLAGS.num_examples:
                        break

            if not examples:
                logging.error("No test examples found for class %s after matching index %d", cur_class, FLAGS.start_example)
                continue

            base_save_dir = os.path.join("explanations", FLAGS.llm_model_name, FLAGS.dataset, cur_class)
            os.makedirs(base_save_dir, exist_ok=True)

            for match_index, test_example in examples:
                store = test_example._store
                question = store.get("question")
                raw_context = store.get("context")
                preprocessed_context = preprocess_context(raw_context, len(question))
                
                graph_data = SimpleNamespace(**store)
                graph_data.x = graph_data.x.to(device)
                graph_data.edge_index = graph_data.edge_index.to(device)
                graph_data.batch = graph_data.batch.to(device)
                if FLAGS.method == "g-retriever" and hasattr(graph_data, "edge_attr"):
                    graph_data.edge_attr = graph_data.edge_attr.to(device)
                
                graph_emb = model.model.encode_graph(graph_data)
                if hasattr(graph_data, "node_id"):
                    graph_emb = graph_emb[graph_data.node_id]
                graph_emb = model.model.projector(graph_emb)
                xs = [hi.squeeze(0) for hi in graph_emb.split(1, dim=0)]
                
                with torch.no_grad():
                    generated_seq = model.model.llm.inference(
                        question=question,
                        context=preprocessed_context,
                        embedding=xs,
                        max_tokens=10
                    )
                    logging.info("Generated output: %s", generated_seq)
                
                with torch.no_grad():
                    inputs_embeds, attention_mask, _ = model.model.llm._get_embeds(question, preprocessed_context, xs)
                llm_data = {"inputs_embeds": inputs_embeds, "attention_mask": attention_mask}
                logging.info("inputs_embeds shape: %s, attention_mask shape: %s", inputs_embeds.shape, attention_mask.shape)
                
                hooked_glm_model = HookedGLM(
                    llm_model=model.model.llm.llm,
                    tokenizer=model.model.llm.tokenizer,
                    adapter_cls=Phi3Adapter,
                    device=device
                )
                hooked_glm_model.eval()
                with torch.no_grad():
                    _ = hooked_glm_model(llm_data, output_attentions=True)
                
                target_token_ids = store.get("input_ids") or store.get("inputs_ids")
                decoded_dict_probs = compute_decoded_prob_lens(
                    hooked_glm_model.hook_outputs,
                    hooked_glm_model.adapter,
                    model.model.llm.tokenizer,
                    target_token_ids=target_token_ids
                )
                prob_lens = {}
                for layer, batch_tokens in decoded_dict_probs.items():
                    tokens = batch_tokens[0]
                    prob_lens[layer] = tokens
                
                attn_list = []
                for key, hook_output in hooked_glm_model.hook_outputs.items():
                    if not key.startswith("layer_"):
                        continue
                    attn = None
                    if isinstance(hook_output, tuple):
                        for elem in hook_output:
                            if isinstance(elem, torch.Tensor) and elem.ndim == 4 and (elem.shape[2] == elem.shape[3]):
                                attn = elem
                                break
                    elif isinstance(hook_output, torch.Tensor):
                        attn = hook_output
                    if attn is None:
                        continue
                    if attn.ndim == 4:
                        attn = attn[0].mean(dim=0)
                    elif attn.ndim == 3:
                        attn = attn.mean(dim=0)
                    if attn.shape[0] != attn.shape[1]:
                        continue
                    lower_tri_attn = torch.tril(attn)
                    attn_list.append(lower_tri_attn)
                
                if attn_list:
                    avg_attn = torch.stack(attn_list, dim=0).mean(dim=0)
                    processed_attn = []
                    lower_tri_list = avg_attn.cpu().tolist()
                    for i, row in enumerate(lower_tri_list):
                        processed_attn.append(row[:i+1])
                    combined_attention = processed_attn
                else:
                    combined_attention = None
                
                output_data = {
                    "ground_truth": store.get("label", "N/A"),
                    "predicted_response": generated_seq,
                    "prob_lens": prob_lens,
                    "attention": combined_attention
                }
                
                json_file_path = os.path.join(base_save_dir, f"example_{match_index}.json")
                with open(json_file_path, "w") as f: 
                    json.dump(output_data, f, indent=2)
                logging.info("Saved JSON output to %s", json_file_path)
                
                if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled" and wandb is not None and wandb.run is not None:
                    wandb.save(json_file_path)

if __name__ == "__main__":
    app.run(main)
