import os

os.environ["HF_HOME"] = "/scratch/anirudh.vempati/hfcache"

import gc
import torch
import torch.nn.functional as F
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from torch_geometric import seed_everything
from absl import app, flags, logging
import json

from transformers import PreTrainedModel, AutoModelForCausalLM, AutoTokenizer

from graph import GNN
from plotting import generate_and_analyze, plot_attention_patterns, plot_embeddings, plot_attention_layer
from utils import (
    plot_attention_heatmap,
    visualize_attention,
    plot_headwise_comparison,
    export_attention_to_graphml,
    plot_mean_attn_heatmap,
    compute_attention_scores,
)

# Define command-line flags
FLAGS = flags.FLAGS
flags.DEFINE_string("llm", "meta-llama/Llama-2-7b-chat-hf", "LLM to use.")
flags.DEFINE_string("dataset", "BACE", "Name of the dataset to use.")
flags.DEFINE_string(
    "dataset_root", f"/scratch/akshit.sinha/", "Root directory for the dataset."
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

dataset_questions = {
    "BBBP": "In general, molecules that passively diffuse across the brain blood barrier have the molecular weight less than 500, with a LogP of 2-4, and no more than five hydrogen bond donors or acceptors. Can this molecule pass brain blood barrier?",
    "BACE": "The assay tests whether the molecule can bind to the BACE1 protein. BACE1 is an aspartic-acid protease important in the pathogenesis of Alzheimer's disease, and in the formation of myelin sheaths. BACE1 is a member of family of aspartic proteases. Same as other aspartic proteases, BACE1 is a bilobal enzyme, each lobe contributing a catalytic Asp residue, with an extended active site cleft localized between the two lobes of the molecule. Is this molecule effective to the assay?",
}


class NewGNN(GNN):
    def hidden_state(self, data):
        """
        Returns the hidden states of the model, which is the output of the last GAT layer.
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv2(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv3(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        return x


class GLM(torch.nn.Module):
    def __init__(
        self,
        gnn: GNN,
        gnn_hdim: int,
        llm: PreTrainedModel,
        llm_hdim: int,
        gnn_token_id: int,
    ) -> None:
        super(GLM, self).__init__()

        self.gnn = gnn
        self.llm = llm
        self.embedding = llm.get_input_embeddings()
        self.projector = torch.nn.Linear(gnn_hdim * 4, llm_hdim)
        self.gnn_token_id = gnn_token_id

    def forward(self, gnn_data, llm_data, return_attentions=False, id="0"):
        self.gnn.requires_grad_(False)
        self.llm.requires_grad_(False)
        self.embedding.requires_grad_(False)

        gnn_lhs = self.gnn.hidden_state(gnn_data)
        gnn_tokens = self.projector(gnn_lhs)

        inputs_embeds = self.embedding(llm_data["input_ids"])
        inputs_embeds[llm_data["input_ids"] == self.gnn_token_id] = gnn_tokens

        if FLAGS.vis_input_embs:
            labels = torch.zeros_like(llm_data["input_ids"])
            labels[llm_data["input_ids"] == self.gnn_token_id] = 1

            labels = labels.cpu().detach().numpy()
            plot_embeddings(
                inputs_embeds.cpu().detach().numpy(),
                labels,
                save_path=f"../logs_and_plots/plots/embeddings/gnn_input_embs_{id}.png",
            )

        attention_mask = llm_data["attention_mask"]
        last_tok_pos = attention_mask.sum(dim=1) - 1

        batch_size, seq_len = attention_mask.shape
        pos_indices = torch.arange(seq_len, device=attention_mask.device).expand(
            batch_size, -1
        )

        mask = pos_indices < last_tok_pos.unsqueeze(1)

        llm_data["labels"] = llm_data["input_ids"].clone()
        del llm_data["input_ids"]
        llm_data["labels"][mask] = -100
        llm_data["inputs_embeds"] = inputs_embeds

        return self.llm(**llm_data, output_attentions=return_attentions)


def analyze_gnn_attention(attention_weights, sample_id):
    input_dir = f"../logs_and_plots/plots/gnn/{FLAGS.dataset.lower()}"

    logging.info(f"Analyzing attention for sample {sample_id}...")

    # for i, layer in enumerate(attention_weights):

    #     visualize_attention(
    #         edge_index=layer[0],
    #         att_scores=layer[1],
    #         input_dir=input_dir,
    #         threshold=0.5,
    #         layer=i,
    #         sample_id=sample_id,
    #     )

    #     plot_headwise_comparison(
    #         att_scores=layer[1], layer=i, sample_id=sample_id, input_dir=input_dir
    #     )

    #     plot_attention_heatmap(
    #         att_scores=layer[1],
    #         input_dir=input_dir,
    #         layer=i,
    #         sample_id=sample_id,
    #     )

    plot_mean_attn_heatmap(
        att_scores=attention_weights,
        input_dir=input_dir,
        sample_id=sample_id,
    )

    export_attention_to_graphml(
        edge_index=attention_weights[0][0],
        attention_weights=attention_weights,
        input_dir=input_dir,
        graph_name=f"attn_sample_{sample_id}.graphml",
    )

def get_avg_attention(attentions, gnn_toks):
    """
    Calculate the average attention weights across both layers and heads for GNN tokens and test tokens, normalized by the number of tokens of each type.
    
    Args:
    attentions: tensor of shape (num_layers, num_heads, num_tokens, num_tokens)
    gnn_toks: tuple of min and max token ids for GNN tokens
    
    Returns:
    avg_attns: list of average attention weights for GNN tokens and test tokens
    """
    gnn_start, gnn_end = gnn_toks
    
    print(attentions.shape)
    
    layer_attns_dict = {}
    for i, layer in enumerate(range(attentions.shape[0])):
        layer_attns = attentions[layer, :, :, :]
        gnn_attns = layer_attns[:, :, gnn_start:gnn_end+1]
        text_attns = layer_attns[:, :, :gnn_start]
        print(f"Graph:",gnn_attns.shape)
        
        print(layer_attns[:, :, gnn_end+1:].shape)
        
        text_attns = torch.cat([text_attns, layer_attns[:, :, gnn_end+1:]], dim=2)
        print(f"Text:",text_attns.shape)
        
        # gnn attns: (num_heads, num_gnn_tokens, num_tokens)
        # text attns: (num_heads, num_text_tokens, num_tokens)
        # get the average/max of the attention given to each type by all other tokens for each head
        
        layer_attns_dict[i] = {}
        
        layer_attns_dict[i]['average'] = {
            "graph": (gnn_attns.sum() / gnn_attns.numel()).item(),
            "text": (text_attns.sum() / text_attns.numel()).item()
        }
        
        layer_attns_dict[i]['max'] = {
            "graph": gnn_attns.max(dim=2)[0].mean().item(),
            "text": text_attns.max(dim=2)[0].mean().item()
        }
        
    head_attns_dict = {}
    for i, head in enumerate(range(attentions.size(1))):
        head_attns = attentions[:, head, :, :]
        gnn_attns = head_attns[:, :, gnn_start:gnn_end+1]
        text_attns = head_attns[:, :, :gnn_start]
        text_attns = torch.cat([text_attns, head_attns[:, :, gnn_end+1:]], dim=2)

        head_attns_dict[i] = {}

        head_attns_dict[i]['average'] = {
            "graph": (gnn_attns.sum() / gnn_attns.numel()).item(), 
            "text": (text_attns.sum() / text_attns.numel()).item()
        }
        head_attns_dict[i]['max'] = {
            "graph": gnn_attns.max(dim=2)[0].mean().item(),
            "text": text_attns.max(dim=2)[0].mean().item()
        }
    
    # log the attention weights
    if "/" in FLAGS.llm:
        FLAGS.llm = FLAGS.llm.split("/")[-1]

    log_file_path = f"../logs_and_plots/logs/attentions_{FLAGS.llm}_{FLAGS.dataset.lower()}.json"
    
    with open(log_file_path, 'w') as f:
        attns = {
            'layerwise': layer_attns_dict,
            'headwise': head_attns_dict
        }
        
        json.dump(attns, f, indent=4)

# Main function
def main(_):
    # seed
    seed_everything(0)

    # Load the dataset for the GNN
    logging.info(f"Loading dataset {FLAGS.dataset}...")
    dataset = MoleculeNet(
        root=os.path.join(FLAGS.dataset_root, FLAGS.dataset), name=FLAGS.dataset
    )

    logging.info(f"Using model: {FLAGS.model}")

    # Dataset splits
    logging.info("Splitting dataset...")

    # split the dataset into train, val, test
    indices = torch.randperm(len(dataset)).tolist()
    train_dataset = dataset[indices[: int(0.8 * len(dataset))]]
    val_dataset = dataset[indices[int(0.8 * len(dataset)) : int(0.9 * len(dataset))]]
    test_dataset = dataset[indices[int(0.9 * len(dataset)) :]]

    # example of dataset
    print(train_dataset[0])
    # print(train_dataset[0].x)
    # print(train_dataset[0].y)
    # print dtypes
    print(train_dataset[0].x.dtype)
    print(train_dataset[0].edge_index.dtype)
    print(train_dataset[0].y.dtype)

    train_loader = DataLoader(
        train_dataset, batch_size=FLAGS.batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(val_dataset, batch_size=FLAGS.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=FLAGS.batch_size, shuffle=False)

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
                map_location='cuda'
            )
        )

    # load a sample from the dataset
    for i, gnn_data in enumerate(test_loader):

        if i == FLAGS.num_test_samples:
            break

        gnn_data = gnn_data.to(device)
        gnn_data.x = gnn_data.x.float()
        print(gnn_data)

        if FLAGS.model == ["GNN"]:
            if FLAGS.return_attentions:
                outputs, attn_weights = gnn_model(gnn_data, return_attentions=True)
                print(
                    len(attn_weights[0]),
                    attn_weights[0][0].shape,
                    attn_weights[0][1].shape,
                )
                analyze_gnn_attention(attn_weights, i)
            else:
                outputs = gnn_model(gnn_data)

        else:
            print(f"Using model: {FLAGS.model}")
            temp = llm_prompt.split("<GNN>")
            prompt = temp[0] + "<GNN>" * (gnn_data.x.size(0)) + temp[1]
            print(prompt)
            llm_data = llm_tokenizer(prompt, return_tensors="pt").to(device)
            total_toks = len(llm_data['input_ids'].flatten())
            logging.info(f"Total tokens: {total_toks}")
            # To print token number vs token
            gnn_tokens = []
            for tokid, token in enumerate(llm_data["input_ids"].flatten()):
                if FLAGS.print_token_data:
                    print(f"{tokid} : {llm_tokenizer.decode(token)}")
                if llm_tokenizer.decode(token) == "<GNN>":
                    gnn_tokens.append(tokid)
                
            print(gnn_tokens)
            # get the min and max token ids
            gnn_tokens = (min(gnn_tokens), max(gnn_tokens))
            print(gnn_tokens)
            if FLAGS.return_attentions:
                outputs = model(
                    gnn_data, llm_data, return_attentions=True, id=str(i)
                )
                attn_weights = outputs.attentions
                # remove batch dimension
                attn_weights = [layer.squeeze(0) for layer in attn_weights]
                # stack and shift to cpu
                attn_weights = torch.stack(attn_weights)
                print(attn_weights.shape)
                
                # get_avg_attention(attn_weights, gnn_tokens)
                
                # for j in range(len(outputs.attentions)):
                #     plot_attention_layer(outputs.attentions[j].cpu().detach().numpy(), save_path=f"../logs_and_plots/plots/layer_attns/{FLAGS.dataset.lower()}", layer_name=f"layer_{j}")
                
                mean_attns = {}
                for j in range(gnn_tokens[0], gnn_tokens[1]+1):
                    attn_info = compute_attention_scores(attn_weights, j, output_dir=f"../logs_and_plots/plots/token_attns/{FLAGS.dataset.lower()}", gnn_tokens=gnn_tokens)
                    mean_attns[j - gnn_tokens[0]] = attn_info
                
                with open(f"../logs_and_plots/logs/mean_attns_graph_tokens_{FLAGS.llm}_{FLAGS.dataset.lower()}.json", 'w') as f:
                    json.dump(mean_attns, f, indent=4)
                
            else:
                outputs = model(gnn_data, llm_data, id=str(i))

            if FLAGS.extract_history:
                history, current_data = generate_and_analyze(
                    model, gnn_data, llm_data, llm_tokenizer
                )
                print(llm_tokenizer.decode(current_data["input_ids"].squeeze()))
                plot_attention_patterns(
                    history,
                    save_path=f"../logs_and_plots/plots/attention/genplot_{i}_last_layer.png",
                )


if __name__ == "__main__":
    app.run(main)
