import os

os.environ["HF_HOME"] = "/scratch/anirudh.vempati/hfcache"

import gc
import torch
import torch.nn.functional as F
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from torch_geometric import seed_everything
from absl import app, flags, logging
from sklearn.metrics import roc_auc_score

from transformers import PreTrainedModel, AutoModelForCausalLM, AutoTokenizer

from graph import GNN
from plotting import plot_attention_layer, plot_tokenwise_averages

from tqdm import tqdm

# Define command-line flags
FLAGS = flags.FLAGS
flags.DEFINE_string("llm", "meta-llama/Llama-2-7b-chat-hf", "LLM to use.")
flags.DEFINE_string("dataset", "BBBP", "Name of the dataset to use.")
flags.DEFINE_string("dataset_root", f"/scratch/akshit.sinha/", "Root directory for the dataset.")
flags.DEFINE_integer("hidden_dim", 128, "Hidden dimension of the GNN model.")
flags.DEFINE_float("learning_rate", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("batch_size", 1, "Batch size for training and evaluation.")
flags.DEFINE_integer("num_epochs", 10, "Number of training epochs.")
flags.DEFINE_bool("use_cuda", True, "Use GPU if available.")

dataset_questions = {
    "BBBP" : "In general, molecules that passively diffuse across the brain blood barrier have the molecular weight less than 500, with a LogP of 2-4, and no more than five hydrogen bond donors or acceptors. Can this molecule pass brain blood barrier?",
    "BACE" : "The assay tests whether the molecule can bind to the BACE1 protein. BACE1 is an aspartic-acid protease important in the pathogenesis of Alzheimer's disease, and in the formation of myelin sheaths. BACE1 is a member of family of aspartic proteases. Same as other aspartic proteases, BACE1 is a bilobal enzyme, each lobe contributing a catalytic Asp residue, with an extended active site cleft localized between the two lobes of the molecule. Is this molecule effective to the assay?"
}

class NewGNN(GNN):
    def hidden_state(self, data):
        '''
        Returns the hidden states of the model, which is the output of the last GAT layer.
        '''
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
        self.projector = torch.nn.Linear(gnn_hdim*4, llm_hdim)
        self.gnn_token_id = gnn_token_id
    
    def forward(self, gnn_data, llm_data, return_attentions=False):
        self.gnn.requires_grad_(False)
        self.llm.requires_grad_(False)
        self.embedding.requires_grad_(False)

        gnn_lhs = self.gnn.hidden_state(gnn_data)
        gnn_tokens = self.projector(gnn_lhs)

        inputs_embeds = self.embedding(llm_data["input_ids"])
        inputs_embeds[llm_data["input_ids"] == self.gnn_token_id] = gnn_tokens

        attention_mask = llm_data["attention_mask"]
        last_tok_pos = attention_mask.sum(dim=1) - 1

        batch_size, seq_len = attention_mask.shape
        pos_indices = torch.arange(seq_len, device=attention_mask.device).expand(batch_size, -1)

        mask = pos_indices < last_tok_pos.unsqueeze(1)

        llm_data["labels"] = llm_data["input_ids"].clone()
        del llm_data["input_ids"]
        llm_data["labels"][mask] = -100
        llm_data["inputs_embeds"] = inputs_embeds

        return self.llm(**llm_data, output_attentions=return_attentions)

# Main function
def main(_):
    # seed
    seed_everything(0)
    
    # Load the dataset for the GNN
    logging.info(f"Loading dataset {FLAGS.dataset}...")
    dataset = MoleculeNet(root=os.path.join(FLAGS.dataset_root, FLAGS.dataset), name=FLAGS.dataset)

    # Dataset splits
    logging.info("Splitting dataset...")
    
    # split the dataset into train, val, test
    indices = torch.randperm(len(dataset)).tolist()
    train_dataset = dataset[indices[:int(0.8 * len(dataset))]]
    val_dataset = dataset[indices[int(0.8 * len(dataset)):int(0.9 * len(dataset))]]
    test_dataset = dataset[indices[int(0.9 * len(dataset)):]]
    
    # example of dataset
    print(train_dataset[0])
    # print(train_dataset[0].x)
    # print(train_dataset[0].y)
    # print dtypes
    print(train_dataset[0].x.dtype)
    print(train_dataset[0].edge_index.dtype)
    print(train_dataset[0].y.dtype)

    train_loader = DataLoader(train_dataset, batch_size=FLAGS.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=FLAGS.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=FLAGS.batch_size, shuffle=False)

    # Setup device
    device = torch.device("cuda:2" if FLAGS.use_cuda and torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # Load the GNN
    logging.info("Initializing GNN model...")
    gnn_model = GNN(input_dim=dataset.num_node_features, hidden_dim=FLAGS.hidden_dim, output_dim=2).to(device)
    gnn_model.load_state_dict(torch.load(f"../saved_models/gnn_{FLAGS.dataset}.pth"))

    # Load the LLM
    logging.info("Initializing LLM model...")
    llm_model = AutoModelForCausalLM.from_pretrained(FLAGS.llm)
    llm_tokenizer = AutoTokenizer.from_pretrained(FLAGS.llm)
    llm_tokenizer.pad_token = llm_tokenizer.eos_token

    llm_tokenizer.add_special_tokens({"additional_special_tokens": ["<GNN>"]})
    llm_model.resize_token_embeddings(len(llm_tokenizer))

    llm_prompt = f"Given the representation of a molecule: <GNN>, answer the following question.\nQuestion: {dataset_questions[FLAGS.dataset]}\n"

    # Initialize model, optimizer
    logging.info("Initializing GLM model and optimizer...")
    model = GLM(gnn_model, FLAGS.hidden_dim, llm_model, llm_model.config.hidden_size, len(llm_tokenizer)-1).to(device)
                
    # load the best model
    model.projector.load_state_dict(torch.load(f"../saved_models/{os.path.basename(FLAGS.llm)}_projector_pernode_{FLAGS.dataset.lower()}_30.pth"))
    
    # load a sample from the dataset
    gnn_data = next(iter(train_loader)).to(device)
    gnn_data.x = gnn_data.x.float()
    print(gnn_data)
    
    temp = llm_prompt.split("<GNN>")
    prompt = temp[0] + "<GNN> "*(gnn_data.x.size(0)-1) + "<GNN>" + temp[1]
    print(prompt)
    llm_data = llm_tokenizer(prompt, return_tensors="pt", padding=True).to(device)
    
    # To print token number vs token
    # for tokid, token in enumerate(llm_data["input_ids"].flatten()):
    #     print(f"{tokid} : {llm_tokenizer.decode(token)}")
    
    # inference
    outputs = model(gnn_data, llm_data.copy(), return_attentions=True)
    
    logging.info(len(outputs.attentions))
    logging.info(outputs.attentions[-1].shape)
    
    for layer_idx, layer_attention in enumerate(outputs.attentions):
        plot_attention_layer(layer_attention.detach().cpu().numpy(), layer_name=f"Layer {layer_idx}", save_path=f"../logs_and_plots/plots/attns/llama_bbbp_{layer_idx}_layer/")
    
    gnn_token_idxs = torch.argwhere(llm_data["input_ids"].flatten() == len(llm_tokenizer)-1).flatten()
    text_token_idxs = torch.argwhere(llm_data["input_ids"].flatten() != len(llm_tokenizer)-1).flatten()
    print(gnn_token_idxs.shape)
    plot_tokenwise_averages(outputs.attentions, gnn_token_idxs, text_token_idxs)

if __name__ == "__main__":
    app.run(main)
