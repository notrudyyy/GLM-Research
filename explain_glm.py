import json
import os
import torch
from torch_geometric import seed_everything
from absl import app, logging, flags

from src.data.utils import permute_dataset
from src.explanation.attention import AttentionExplainer
from src.explanation.utils import aggregate_graph_and_text_attentions
from src.models import GNN, GLM, load_llm
from src.data.loading import get_loaders, load_dataset, load_question_dataset, split_dataset
from src.flags import *

FLAGS = flags.FLAGS

def check_validity():
    if FLAGS.model != "GLM":
        logging.warning("Model not supported. Switching to GLM.")
        FLAGS.model = "GLM"

def main(_):
    check_validity()
    
    # seed
    seed_everything(FLAGS.seed)
    logging.set_verbosity(FLAGS.verbose)
    os.environ["HF_HOME"] = FLAGS.hfcache

    # Load the dataset for the GNN
    logging.info(f"Loading dataset {FLAGS.dataset}...")
    dataset = load_dataset(FLAGS.dataset, FLAGS.dataset_root)

    # Dataset splits
    logging.info("Splitting dataset...")
    train_dataset, val_dataset, test_dataset = split_dataset(dataset, val_ratio=FLAGS.val_ratio, test_ratio=FLAGS.test_ratio)

    logging.info(f"Using model: {FLAGS.model}")


    # Data loaders
    logging.info("Creating data loaders...")
    _, _, test_loader = get_loaders(
        train_dataset, val_dataset, test_dataset, batch_size=FLAGS.batch_size
    )
    
    if FLAGS.permute_graph_seed != -1:
        logging.info("Permuting graph tokens...")
        # permute each graph in the test set
        test_dataset = permute_dataset(test_dataset, FLAGS.permute_graph_seed)

    # Setup device
    device = torch.device(
        "cuda" if FLAGS.use_cuda and torch.cuda.is_available() else "cpu"
    )
    logging.info(f"Using device: {device}")
    
    # load the GNN
    logging.info("Initializing GNN model...")
    gnn_model = GNN(
        input_dim=dataset.num_node_features,
        hidden_dim=FLAGS.hidden_dim,
        output_dim=dataset.num_classes,
    ).to(device)
    try:
        gnn_model.load_state_dict(
            torch.load(f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/gnn_{FLAGS.seed}.pth")
        )
    except FileNotFoundError:
        logging.error("GNN model not found. Please train the GNN model first.")
        return

    # Load the LLM
    logging.info("Initializing LLM model...")
    llm_model, llm_tokenizer = load_llm(FLAGS.llm)
    llm_prompt = f"Given the representation of a molecule:<GNN>, answer the following question.\nQuestion: {load_question_dataset()[FLAGS.dataset]}\n"

    # Initialize model, optimizer
    logging.info("Initializing GLM model and optimizer...")
    model = GLM(
        gnn_model,
        FLAGS.hidden_dim,
        llm_model,
        llm_model.config.hidden_size,
        len(llm_tokenizer) - 1,
    ).to(device)

    # evaluate the model
    try:
        model.projector.load_state_dict(
            torch.load(
                f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/{os.path.basename(FLAGS.llm)}_projector_{FLAGS.seed}.pth"
            )
        )
    except FileNotFoundError:
        logging.error("GLM model not found. Please train the GLM model first.")
        return
    
    explainer = AttentionExplainer(model, device)
    attention_dict = {}
    for i in range(FLAGS.num_samples):
        gnn_data = test_dataset[i]
    
        attention_scores, gnn_start_tok_idx, gnn_end_tok_idx = explainer.explain(gnn_data, llm_prompt, llm_tokenizer, os.path.basename(FLAGS.llm))
        mean_graph_token_attn, mean_text_token_attn = aggregate_graph_and_text_attentions(attention_scores, gnn_start_tok_idx, gnn_end_tok_idx)
        # save attention scores and token details as a json file
        attention_dict[i] = {
            "attention_scores": attention_scores.cpu().detach().numpy().tolist(),
            "gnn_start_tok_idx": gnn_start_tok_idx,
            "gnn_end_tok_idx": gnn_end_tok_idx,
            "mean_graph_token_attn": mean_graph_token_attn,
            "mean_text_token_attn": mean_text_token_attn
        }
    filename = f"attentions/{FLAGS.dataset.lower()}/attention_scores_seed_{FLAGS.seed}"
    if FLAGS.permute_graph_seed != -1:
        filename += f"_permuted_{FLAGS.permute_graph_seed}"
    filename += ".json"
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w") as f:
        json.dump(attention_dict, f, indent=4)
    
    logging.info(f"Attention scores saved to {filename}")
if __name__ == "__main__":
    app.run(main)