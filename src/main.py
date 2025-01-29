import os
import torch
import torch.nn.functional as F
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from torch_geometric import seed_everything
from absl import app, flags, logging
import json

from transformers import PreTrainedModel, AutoModelForCausalLM, AutoTokenizer

# from plotting import generate_and_analyze, plot_attention_patterns, plot_embeddings, plot_attention_layer
# from utils import (
#     plot_attention_heatmap,
#     visualize_attention,
#     plot_headwise_comparison,
#     export_attention_to_graphml,
#     plot_mean_attn_heatmap,
#     compute_attention_scores,
# )

from gnn import GNN
from glm import GLM
from data.loading import load_dataset, split_dataset, get_loaders
from evaluation import evaluate_glm, evaluate_gnn
from attn_utils import AttentionUtils, plot_multi_sample_stats

FLAGS = flags.FLAGS
flags.DEFINE_string("llm", "meta-llama/Llama-2-7b-chat-hf", "LLM to use.")
flags.DEFINE_string("dataset", "BACE", "Name of the dataset to use.")
flags.DEFINE_string(
    "dataset_root", f"/scratch/akshit.sinha/", "Root directory for the dataset."
)
flags.DEFINE_string(
    "hfcache", "/scratch/akshit.sinha/hfcache", "Cache directory for HuggingFace."
)
flags.DEFINE_integer("hidden_dim", 128, "Hidden dimension of the GNN model.")
flags.DEFINE_float("learning_rate", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("batch_size", 1, "Batch size for training and evaluation.")
flags.DEFINE_integer("num_epochs", 10, "Number of training epochs.")
flags.DEFINE_bool("use_cuda", True, "Use GPU if available.")
flags.DEFINE_bool("vis_input_embs", False, "Visualize input embeddings.")
flags.DEFINE_multi_enum(
    "model", "GLM", ["GNN", "LLM", "GLM"], "Model to train and evaluate."
)
flags.DEFINE_integer("num_test_samples", 10, "Number of test samples to evaluate.")
flags.DEFINE_bool("return_attentions", False, "Return attentions from the model.")
flags.DEFINE_bool("extract_history", False, "Extract history from the model.")
flags.DEFINE_bool("print_token_data", False, "Print token data.")
flags.DEFINE_enum(
    "verbose", "info", ["debug", "info", "warning", "error"], "Verbosity level."
)
flags.DEFINE_enum(
    "task", "test_model", ["test_model", "analyze_attention"], "Task to perform."
)

dataset_questions = {
    "BBBP": "In general, molecules that passively diffuse across the brain blood barrier have the molecular weight less than 500, with a LogP of 2-4, and no more than five hydrogen bond donors or acceptors. Can this molecule pass brain blood barrier?",
    "BACE": "The assay tests whether the molecule can bind to the BACE1 protein. BACE1 is an aspartic-acid protease important in the pathogenesis of Alzheimer's disease, and in the formation of myelin sheaths. BACE1 is a member of family of aspartic proteases. Same as other aspartic proteases, BACE1 is a bilobal enzyme, each lobe contributing a catalytic Asp residue, with an extended active site cleft localized between the two lobes of the molecule. Is this molecule effective to the assay?",
}


def test(model, gnn_data, llm_data=None, llm_tokenizer=None):
    if llm_data is not None:
        outputs = model(gnn_data, llm_data)
    else:
        outputs = model(gnn_data)

    return outputs


def main(_):
    # seed
    seed_everything(0)
    logging.set_verbosity(FLAGS.verbose)
    os.environ["HF_HOME"] = FLAGS.hfcache

    # Load the dataset for the GNN
    logging.info(f"Loading dataset {FLAGS.dataset}...")
    dataset = load_dataset(FLAGS.dataset, FLAGS.dataset_root)

    # Dataset splits
    logging.info("Splitting dataset...")
    train_dataset, val_dataset, test_dataset = split_dataset(dataset)

    # Dataset info
    logging.info(f"Dataset: {FLAGS.dataset}")
    logging.info(f"Number of training samples: {len(train_dataset)}")
    logging.info(f"Number of validation samples: {len(val_dataset)}")
    logging.info(f"Number of test samples: {len(test_dataset)}")

    logging.info(f"Using model: {FLAGS.model}")

    # example of dataset
    logging.debug(train_dataset[0])
    # logging.debug(train_dataset[0].x)
    # logging.debug(train_dataset[0].y)
    # logging.debug dtypes
    logging.debug(train_dataset[0].x.dtype)
    logging.debug(train_dataset[0].edge_index.dtype)
    logging.debug(train_dataset[0].y.dtype)

    # Data loaders
    logging.info("Creating data loaders...")
    _, _, test_loader = get_loaders(
        train_dataset, val_dataset, test_dataset, batch_size=FLAGS.batch_size
    )

    # Setup device
    device = torch.device(
        "cuda" if FLAGS.use_cuda and torch.cuda.is_available() else "cpu"
    )
    logging.info(f"Using device: {device}")

    # Load the GNN
    logging.info("Initializing GNN model...")
    gnn_model = GNN(
        input_dim=dataset.num_node_features, hidden_dim=FLAGS.hidden_dim, output_dim=2
    ).to(device)
    gnn_model.load_state_dict(torch.load(f"../saved_models/gnn_{FLAGS.dataset}.pth"))

    if FLAGS.model == ["GNN"] and FLAGS.task == "test_model":
        score = evaluate_gnn(gnn_model, test_loader, device)
        logging.info(f"Test ROC-AUC: {score}")

    if FLAGS.model == ["GLM"]:
        # Load the LLM
        logging.info("Initializing LLM model...")
        llm_model = AutoModelForCausalLM.from_pretrained(FLAGS.llm)
        llm_tokenizer = AutoTokenizer.from_pretrained(FLAGS.llm)
        llm_tokenizer.pad_token = llm_tokenizer.eos_token

        llm_tokenizer.add_special_tokens({"additional_special_tokens": ["<GNN>"]})
        llm_model.resize_token_embeddings(len(llm_tokenizer))

        llm_prompt = f"Given the representation of a molecule:<GNN>, answer the following question.\nQuestion: {dataset_questions[FLAGS.dataset]}\n"

        # Initialize model, optimizer
        logging.info("Initializing GLM model and optimizer...")
        model = GLM(
            gnn_model,
            FLAGS.hidden_dim,
            llm_model,
            llm_model.config.hidden_size,
            len(llm_tokenizer) - 1,
        ).to(device)

        # load the best model
        model.projector.load_state_dict(
            torch.load(
                f"../saved_models/{os.path.basename(FLAGS.llm)}_projector_pernode_nospace_{FLAGS.dataset.lower()}.pth",
                map_location="cuda",
            )
        )

        if FLAGS.task == "test_model":
            score = evaluate_glm(
                model,
                test_loader,
                llm_prompt,
                llm_tokenizer,
                device,
                llm_name=FLAGS.llm,
            )
            logging.info(f"Test ROC-AUC: {score}")

    attn_utils = AttentionUtils(logging, FLAGS)

    # load a sample from the dataset
    attn_array_list = []
    attn_array_list_pos = []
    attn_array_list_neg = []
    
    gnn_tokens_list = []
    gnn_tokens_list_pos = []
    gnn_tokens_list_neg = []
    
    mean_gnn_token_attns = {}
    
    for i, gnn_data in enumerate(test_loader):
        mean_gnn_token_attns[i] = {}
        if i == FLAGS.num_test_samples:
            break

        gnn_data = gnn_data.to(device)
        gnn_data.x = gnn_data.x.float()
        logging.debug(f"Class label: {gnn_data.y}")
        
        _, gnn_attn = gnn_model(gnn_data, return_attentions=True)
        
        logging.info(f"Num GNN Attention layers: {len(gnn_attn)}")
        logging.info(f"GNN Attention shape: {gnn_attn[0].shape}")
        
        exit()
        
        attn_array, gnn_tokens = attn_utils.get_attention_statistics(
            model, gnn_data, llm_prompt, llm_tokenizer, device
        )
        
        if gnn_data.y == 1:
            attn_array_list_pos.append(attn_array)
            gnn_tokens_list_pos.append(gnn_tokens)
        else:
            attn_array_list_neg.append(attn_array)
            gnn_tokens_list_neg.append(gnn_tokens)
            
        
        attn_array_list.append(attn_array)
        gnn_tokens_list.append(gnn_tokens)
        
        # create a list of numbers from gnn_tokens[0] to gnn_tokens[1], which are the min and max indices of the tokens
        list_of_gnn_tokens = list(range(gnn_tokens[0], gnn_tokens[1]))
        logging.debug(f"Tokens: {list_of_gnn_tokens}")
        
        mean_gnn_attention_per_token = attn_utils.get_mean_attention_for_tokens(attn_array, list_of_gnn_tokens)
        mean_gnn_token_attns[i] = mean_gnn_attention_per_token
           
    plot_multi_sample_stats(attn_array_list, gnn_tokens_list, FLAGS.dataset)
    plot_multi_sample_stats(attn_array_list_pos, gnn_tokens_list_pos, f"{FLAGS.dataset}_positive")
    plot_multi_sample_stats(attn_array_list_neg, gnn_tokens_list_neg, f"{FLAGS.dataset}_negative")
    


if __name__ == "__main__":
    app.run(main)
