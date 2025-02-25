import os
os.environ["HF_HOME"] = "/scratch/anirudh.vempati/hfcache"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2"

import torch
import pickle
import argparse

import numpy as np

from tqdm import tqdm
from preprocess import get_processed_cora
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch_geometric import seed_everything
from torch_geometric.nn import GATv2Conv

from torch_geometric.nn.conv import SAGEConv
from torch_geometric.data import Data
from torch import Tensor
from torch_geometric.nn.dense.linear import Linear
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool, GlobalAttention, Set2Set

NUM_GRAPH_TOKENS = 5

class SAGEConv(SAGEConv):
    def __init__(self, in_channels, out_channels: int, aggr = "mean", normalize: bool = False, root_weight: bool = True, project: bool = False, bias: bool = True, edge_dim=None, **kwargs):
        super().__init__(in_channels, out_channels, aggr, normalize, root_weight, project, bias, **kwargs)
        if edge_dim is not None:
            print("use edge")
            self.lin_edge = Linear(edge_dim, in_channels, bias=False,
                                   weight_initializer='glorot')
            self.lin_edge.reset_parameters()
        else:
            self.lin_edge = None
            print("not use edge")

    def forward(self, x, edge_index, edge_attr=None, size=None):

        if isinstance(x, Tensor):
            x = (x, x)

        if self.project and hasattr(self, 'lin'):
            x = (self.lin(x[0]).relu(), x[1])

        if self.lin_edge is not None and edge_attr is not None:
            edge_attr = self.lin_edge(edge_attr)

        # propagate_type: (x: OptPairTensor)
        out = self.propagate(edge_index, x=x, size=size)
        out = self.lin_l(out)

        x_r = x[1]
        if self.root_weight and x_r is not None:
            out = out + self.lin_r(x_r)

        if self.normalize:
            out = F.normalize(out, p=2., dim=-1)

        return out
    
    def message(self, x_j, edge_attr=None):
        if edge_attr is not None:
            return x_j + edge_attr
        else:
            return x_j

class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, n_layers, num_proj_hidden, activation, dropout, graph_pooling='sum', edge_dim=None, gnn_type='sage'):
        super().__init__()

        self.n_layers = n_layers
        self.n_hidden = hidden_channels
        self.n_classes = out_channels
        self.convs = torch.nn.ModuleList()
        if gnn_type == 'sage':
            gnn_conv = SAGEConv
        # elif gnn_type == "gat":
        #     gnn_conv = GATConv
        # elif gnn_type == 'gcn':
        #     gnn_conv = GCNConv

        if n_layers > 1:
            self.convs.append(gnn_conv(in_channels, hidden_channels))
            for i in range(1, n_layers - 1):
                self.convs.append(gnn_conv(hidden_channels, hidden_channels))
            self.convs.append(gnn_conv(hidden_channels, out_channels))
        else:
            self.convs.append(gnn_conv(in_channels, out_channels))

        # non-linear layer for contrastive loss
        self.fc1 = torch.nn.Linear(out_channels, num_proj_hidden)
        self.fc2 = torch.nn.Linear(num_proj_hidden, out_channels)

        self.dropout = dropout
        self.activation = activation

        #Different kind of graph pooling
        if graph_pooling == "sum":
            self.pool = global_add_pool
        elif graph_pooling == "mean":
            self.pool = global_mean_pool
        elif graph_pooling == "max":
            self.pool = global_max_pool
        # elif graph_pooling == "attention":
        #     if self.JK == "concat":
        #         self.pool = GlobalAttention(gate_nn = torch.nn.Linear((self.num_layer + 1) * emb_dim, 1))
        #     else:
        #         self.pool = GlobalAttention(gate_nn = torch.nn.Linear(emb_dim, 1))
        # elif graph_pooling[:-1] == "set2set":
        #     set2set_iter = int(graph_pooling[-1])
        #     if self.JK == "concat":
        #         self.pool = Set2Set((self.num_layer + 1) * emb_dim, set2set_iter)
        #     else:
        #         self.pool = Set2Set(emb_dim, set2set_iter)

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        for i, conv in enumerate(self.convs):
            # x = conv(x, edge_index, edge_attr=edge_attr)
            x = conv(x, edge_index)

            if i < len(self.convs) - 1:
                x = self.activation(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        if batch is not None:
            x = self.pool(x, batch)

        return x

    @torch.no_grad()
    def inference(self, x_all, subgraph_loader, device):
        pbar = tqdm(total=len(subgraph_loader.dataset) * len(self.convs))
        pbar.set_description('Evaluating')

        # Compute representations of nodes layer by layer, using *all*
        # available edges. This leads to faster computation in contrast to
        # immediately computing the final representations of each batch:
        for i, conv in enumerate(self.convs):
            xs = []
            for batch in subgraph_loader:
                x = x_all[batch.n_id.to(x_all.device)].to(device)
                x = conv(x, batch.edge_index.to(device))
                if i < len(self.convs) - 1:
                    x = x.relu_()
                xs.append(x[:batch.batch_size].cpu())
                pbar.update(batch.batch_size)
            x_all = torch.cat(xs, dim=0)
        pbar.close()
        return x_all
    
    def projection(self, z: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.fc1(z))
        return self.fc2(z)

class GAT(torch.nn.Module):
    def __init__(self, input_dim, output_dim, hidden_channels, heads=4):
        super(GAT, self).__init__()
        self.conv1 = GATv2Conv(input_dim, hidden_channels, heads=heads, dropout=0.6)
        self.conv2 = GATv2Conv(hidden_channels * heads, hidden_channels, heads=heads, dropout=0.6)
        self.fc = torch.nn.Linear(hidden_channels * heads, output_dim)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index, edge_attr=data.edge_attr)
        x = torch.nn.functional.gelu(x)
        x = self.conv2(x, edge_index, edge_attr=data.edge_attr)
        x = torch.nn.functional.gelu(x)
        x = self.fc(x)
        return x

    def hidden_state(self, data):
        """Returns the hidden state of the model."""
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index, edge_attr=data.edge_attr)
        x = torch.nn.functional.gelu(x)
        x = self.conv2(x, edge_index, edge_attr=data.edge_attr)
        x = torch.nn.functional.gelu(x)
        return x

def calculate_max_token_length(llm_tokenizer):
    """
    Calculates the maximum number of tokens needed for class names.
    Returns the length of the longest class name in tokens.
    """
    class_names = [
        "theory",
        "reinforcement learning",
        "genetic algorithms",
        "neural networks",
        "probabilistic methods",
        "case based",
        "rule learning"
    ]
    
    # Tokenize each class name and store the lengths
    token_lengths = []
    print("Token lengths for each class:")
    for class_name in class_names:
        tokens = llm_tokenizer.encode(class_name, add_special_tokens=False)
        token_lengths.append(len(tokens))
        print(f"{class_name}: {len(tokens)} tokens - {tokens}")
    
    max_length = max(token_lengths)
    print(f"\nMaximum token length: {max_length}")
    
    return max_length

def prepare_llm_data(node_id, node_features, llm_prompt, llm_tokenizer, device='cuda', class_names=None, label=None):
    """Prepares tokenized input for the LLM with truncation limits and optional label preparation."""
    title = node_features[node_id]['title']
    abstract = node_features[node_id]['abstract']
    
    if not title.strip():
        title = "No title available"
    if not abstract.strip():
        abstract = "No abstract available"
    
    # Truncate title to 100 tokens
    title_tokens = llm_tokenizer.encode(title, add_special_tokens=False)
    if len(title_tokens) > 100:
        title = llm_tokenizer.decode(title_tokens[:100], skip_special_tokens=True)
    
    # Truncate abstract to 600 tokens
    abstract_tokens = llm_tokenizer.encode(abstract, add_special_tokens=False)
    if len(abstract_tokens) > 600:
        abstract = llm_tokenizer.decode(abstract_tokens[:600], skip_special_tokens=True)
    
    formatted_prompt = llm_prompt.replace("<TITLE>", title).replace("<ABSTRACT>", abstract)
        
    # If training with labels
    if class_names is not None and label is not None:
        # Get the correct class name
        class_name = class_names[label]
        # Tokenize the full sequence (prompt + answer)
        full_sequence = formatted_prompt + class_name
        tokenized = llm_tokenizer(
            full_sequence,
            padding=True,
            truncation=True,
            max_length=1024,
            return_tensors="pt"
        )
        
        # Create labels: -100 for prompt tokens, actual token ids for class name
        labels = torch.full_like(tokenized['input_ids'], -100)
        class_tokens = llm_tokenizer.encode(class_name, add_special_tokens=False)
        labels[0, -len(class_tokens):] = torch.tensor(class_tokens)
        
        tokenized['labels'] = labels
    else:
        # Tokenize input
        tokenized = llm_tokenizer(
            formatted_prompt,
            padding=True,
            truncation=True,
            max_length=1024,
            return_tensors="pt"
        )
    
    return {k: v.to(device) for k, v in tokenized.items()}

def prepare_batch_llm_data(node_ids, node_features, llm_prompt, llm_tokenizer, device='cuda', class_names=None, labels=None):
    """Prepares tokenized input for a batch of nodes with truncation limits and optional label preparation."""
    formatted_prompts = []
    for node_id in node_ids:
        title = node_features[node_id.item()]['title']
        abstract = node_features[node_id.item()]['abstract']
        
        if not title.strip():
            title = "No title available"
        if not abstract.strip():
            abstract = "No abstract available"
        
        # Truncate title to 100 tokens
        title_tokens = llm_tokenizer.encode(title, add_special_tokens=False)
        if len(title_tokens) > 100:
            title = llm_tokenizer.decode(title_tokens[:100], skip_special_tokens=True)
        
        # Truncate abstract to 600 tokens
        abstract_tokens = llm_tokenizer.encode(abstract, add_special_tokens=False)
        if len(abstract_tokens) > 600:
            abstract = llm_tokenizer.decode(abstract_tokens[:600], skip_special_tokens=True)
            
        formatted_prompt = llm_prompt.replace("<TITLE>", title).replace("<ABSTRACT>", abstract)
        formatted_prompts.append(formatted_prompt)
    
    # If training with labels
    if class_names is not None and labels is not None:
        # Get correct class names for batch
        batch_class_names = [class_names[label.item()] for label in labels]
        # Tokenize full sequences (prompts + answers)
        full_sequences = [p + c for p, c in zip(formatted_prompts, batch_class_names)]
        tokenized = llm_tokenizer(
            full_sequences,
            padding=True,
            truncation=True,
            max_length=1024,
            return_tensors="pt"
        )
        
        # Create labels: -100 for prompt tokens, actual token ids for class names
        batch_labels = torch.full_like(tokenized['input_ids'], -100)
        for i, class_name in enumerate(batch_class_names):
            class_tokens = llm_tokenizer.encode(class_name, add_special_tokens=False)
            batch_labels[i, -len(class_tokens):] = torch.tensor(class_tokens)
        
        tokenized['labels'] = batch_labels
    else:
        # Tokenize inputs
        tokenized = llm_tokenizer(
            formatted_prompts,
            padding=True,
            truncation=True,
            max_length=1024,
            return_tensors="pt"
        )
    
    return {k: v.to(device) for k, v in tokenized.items()}

def train_projector(llm_data, node_ids, projector, gnn_node_embeddings, llm_model, llm_model_wte, optimizer):
    """Training function for the projector."""
    projector.train()
    projector.requires_grad_(True)
    optimizer.zero_grad()
    
    llm_data["inputs_embeds"] = llm_model_wte(llm_data["input_ids"])
    
    # Replace GNN tokens with GNN node embeddings. projector outputs NUM_GRAPH_TOKENS * hidden_size, so have to split it into NUM_GRAPH_TOKENS parts
    
    proj_out = projector(gnn_node_embeddings[node_ids])
    proj_out = proj_out.view(-1, NUM_GRAPH_TOKENS, proj_out.shape[1] // NUM_GRAPH_TOKENS) # Split into NUM_GRAPH_TOKENS parts
    
    # reshape into (batch_size * num_tokens, hidden_size)
    proj_out = proj_out.view(-1, proj_out.shape[-1])

    mask = llm_data["input_ids"] == LLM_GNN_TOKEN_ID
    batch_idx, token_idx = mask.nonzero(as_tuple=True)
    llm_data["inputs_embeds"][batch_idx, token_idx] = proj_out # Replace GNN tokens with GNN node embeddings
    
    # llm_data["inputs_embeds"][llm_data["input_ids"] == LLM_GNN_TOKEN_ID] = projector(gnn_node_embeddings[node_ids])

    del llm_data["input_ids"]

    out = llm_model(**llm_data)
    out.loss.backward()
    optimizer.step()
    return out.loss

def test_projector(llm_data, node_ids, projector, gnn_node_embeddings, llm_model, llm_model_wte, llm_tokenizer, max_class_toklen):
    """Testing function for the projector."""
    projector.eval()
    projector.requires_grad_(False)

    llm_data["inputs_embeds"] = llm_model_wte(llm_data["input_ids"])
    
    proj_out = projector(gnn_node_embeddings[node_ids])
    proj_out = proj_out.view(-1, NUM_GRAPH_TOKENS, proj_out.shape[1] // NUM_GRAPH_TOKENS) # Split into NUM_GRAPH_TOKENS parts
    
    # reshape into (batch_size * num_tokens, hidden_size)
    proj_out = proj_out.view(-1, proj_out.shape[-1])

    mask = llm_data["input_ids"] == LLM_GNN_TOKEN_ID
    batch_idx, token_idx = mask.nonzero(as_tuple=True)
    llm_data["inputs_embeds"][batch_idx, token_idx] = proj_out # Replace GNN tokens with GNN node embeddings

    del llm_data["input_ids"]

    outputs = llm_model.generate(
        **llm_data,
        output_scores=True,
        return_dict_in_generate=True,
        max_new_tokens=max_class_toklen,
        min_new_tokens=max_class_toklen,
        num_beams=1,
        pad_token_id=llm_tokenizer.pad_token_id,
    )
    
    scores = torch.stack(outputs.scores, dim=1)
    
    class_names = [
        "theory", "reinforcement learning", "genetic algorithms",
        "neural networks", "probabilistic methods", "case based",
        "rule learning"
    ]
    
    class_perplexities = []
    for class_name in class_names:
        tokens = llm_tokenizer.encode(class_name, add_special_tokens=False)
        token_scores = scores[:, :len(tokens), :]
        token_probs = torch.softmax(token_scores, dim=-1)
        class_token_probs = torch.gather(token_probs, -1, 
            torch.tensor(tokens).unsqueeze(0).unsqueeze(-1).expand(token_scores.shape[0], -1, -1).to(token_probs.device))
        perplexity = -torch.mean(torch.log(class_token_probs))
        class_perplexities.append(perplexity.item())

    pred_idx = np.argmin(class_perplexities).item()
    return pred_idx

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", help="Seed for random state.", type=int, default=0)
    parser.add_argument("--llm_path", help="Path to a HuggingFace model.", type=str, default="openai-community/gpt2")
    args = parser.parse_args()

    # Constants
    SEED = args.seed
    LOAD_IF_SAVED = True

    GNN_HIDDEN_CHANNELS = 8
    GNN_NUM_ATTN_HEADS = 8
    GNN_OPTIM_LR = 0.005
    GNN_OPTIM_WT_DECAY = 5e-4
    GNN_OPTIM_NUM_EPOCHS = 300
    GNN_LOAD_PRETRAINED = True

    LLM_NAME = args.llm_path
    # openai-community/gpt2
    # microsoft/Phi-3.5-mini-instruct
    # meta-llama/Llama-3.2-1B
    
    PROJECTOR_OPTIM_LR = 0.001
    PROJECTOR_OPTIM_WT_DECAY = 5e-4
    PROJECTOR_OPTIM_BATCH_SIZE = 4
    PROJECTOR_OPTIM_NUM_EPOCHS = 60

    seed_everything(SEED)

    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if LOAD_IF_SAVED and os.path.isfile(f"cora_data_seed{SEED}.pkl"):
        with open(f"cora_data_seed{SEED}.pkl", "rb") as f:
            graph_data, node_features = pickle.load(f)
    else:
        graph_data, node_features = get_processed_cora()
        with open(f"cora_data_seed{SEED}.pkl", "wb") as f:
            pickle.dump((graph_data, node_features), f)

    graph_data = graph_data.to(device)

    # Initialize GNN
    # gnn_model = GAT(
    #     input_dim=graph_data.x.shape[1],
    #     output_dim=len(torch.unique(graph_data.y)),
    #     hidden_channels=GNN_HIDDEN_CHANNELS,
    #     heads=GNN_NUM_ATTN_HEADS
    # ).to(device)
    
    gnn_model = GraphSAGE(
            in_channels=graph_data.x.shape[1],
            hidden_channels=384,
            out_channels=768,
            n_layers=2,
            num_proj_hidden=768,
            activation=F.relu,
            dropout=0.5,
            edge_dim=None,
            gnn_type='sage'
        ).to(device)

    # Load pretrained GNN or train from scratch
    # if not LOAD_IF_SAVED or not os.path.isfile(f"../saved_models/cora_gnn_seed{SEED}.pth"):
        # optimizer = torch.optim.AdamW(
        #     gnn_model.parameters(),
        #     lr=GNN_OPTIM_LR,
        #     # weight_decay=GNN_OPTIM_WT_DECAY
        # )
        # criterion = torch.nn.CrossEntropyLoss()

        # def train():
        #     gnn_model.train()
        #     optimizer.zero_grad()  # Clear gradients.
        #     out = gnn_model(graph_data)  # Perform a single forward pass.
        #     loss = criterion(out[graph_data.train_mask], graph_data.y[graph_data.train_mask])  # Compute the loss solely based on the training nodes.
        #     loss.backward()  # Derive gradients.
        #     optimizer.step()  # Update parameters based on gradients.
        #     return loss

        # def test(mask):
        #     gnn_model.eval()
        #     out = gnn_model(graph_data)
            
        #     pred = out.argmax(dim=1)  # Use the class with highest probability.
        #     correct = pred[mask] == graph_data.y[mask]  # Check against ground-truth labels.
        #     acc = int(correct.sum()) / int(mask.sum())  # Derive ratio of correct predictions.
        #     return acc

        # best_val_acc = 0.0
        # for epoch in range(1, GNN_OPTIM_NUM_EPOCHS+1):
        #     loss = train()
        #     val_acc = test(graph_data.val_mask)
        #     print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Val: {val_acc:.4f}')
        #     if val_acc >= best_val_acc:
        #         best_val_acc = val_acc
        #         print("Best validation acc so far. Saving gnn_model...")
        #         # save the gnn_model
        #         torch.save(
        #             gnn_model.state_dict(),
        #             f"../saved_models/cora_gnn_seed{SEED}.pth",
        #         )

    def test(mask):
        gnn_model.eval()
        out = gnn_model(graph_data.x, graph_data.edge_index)
        
        pred = out.argmax(dim=1)  # Use the class with highest probability.
        correct = pred[mask] == graph_data.y[mask]  # Check against ground-truth labels.
        acc = int(correct.sum()) / int(mask.sum())  # Derive ratio of correct predictions.
        return acc

    gnn_model.load_state_dict(torch.load(f"../saved_models/cora_gnn_seed{SEED}.pth", weights_only=True))
    test_acc = test(graph_data.test_mask)
    print(f"GAT Final Test: {test_acc:.4f}")

    # Generate node embeddings
    gnn_model.eval()
    gnn_model.requires_grad_(False)
    with torch.no_grad():
        gnn_node_embeddings = gnn_model(graph_data.x, graph_data.edge_index)

    # Initialize LLM
    llm_model = AutoModelForCausalLM.from_pretrained(LLM_NAME, device_map="auto")
    llm_tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
    llm_tokenizer.pad_token = llm_tokenizer.eos_token

    if llm_tokenizer.pad_token is None:
        llm_tokenizer.add_special_tokens({"pad_token": "<PAD>"})

    llm_tokenizer.add_special_tokens({"additional_special_tokens": ["<GNN>"]})
    llm_model.resize_token_embeddings(len(llm_tokenizer))

    LLM_GNN_TOKEN_ID = len(llm_tokenizer)-1

    llm_prompt = f"Given the representation of a paper: {('<GNN>' * NUM_GRAPH_TOKENS)} and with the following information:\nTitle: <TITLE>\nanswer the question: Which subcategory does this paper belong to? Please directly give the most likely answer from the following subcategories: theory, reinforcement learning, genetic algorithms, neural networks, probabilistic methods, case based, rule learning.\nAnswer: "


    # Initialize projector
    projector = torch.nn.Linear(gnn_node_embeddings.shape[1], llm_model.config.hidden_size * NUM_GRAPH_TOKENS).to(device)
    
    llm_model_wte = llm_model.get_input_embeddings()
    max_class_name_toklen = calculate_max_token_length(llm_tokenizer)

    if not LOAD_IF_SAVED or not os.path.isfile(f"../saved_models/cora_projector_seed{SEED}_{os.path.basename(LLM_NAME).lower()}.pth"):
        llm_model.eval()
        llm_model.requires_grad_(False)

        optimizer = torch.optim.AdamW(
            projector.parameters(),
            lr=PROJECTOR_OPTIM_LR,
            # weight_decay=PROJECTOR_OPTIM_WT_DECAY
        )
        class_names = [
            "theory", "reinforcement learning", "genetic algorithms",
            "neural networks", "probabilistic methods", "case based",
            "rule learning"
        ]

        best_val_acc = 0.0

        # Training loop
        for epoch in range(1, PROJECTOR_OPTIM_NUM_EPOCHS+1):
            train_nodes = torch.argwhere(graph_data.train_mask).squeeze()
            num_train_batches = len(train_nodes) // PROJECTOR_OPTIM_BATCH_SIZE
            
            total_loss = 0
            for batch_idx in tqdm(range(num_train_batches), "Training"):
                start_idx = batch_idx * PROJECTOR_OPTIM_BATCH_SIZE
                end_idx = start_idx + PROJECTOR_OPTIM_BATCH_SIZE
                batch_nodes = train_nodes[start_idx:end_idx]
                batch_labels = graph_data.y[batch_nodes]
                
                batch_data = prepare_batch_llm_data(
                    batch_nodes, node_features, llm_prompt, llm_tokenizer, 
                    device, class_names=class_names, labels=batch_labels
                )
                
                loss = train_projector(
                    batch_data, batch_nodes, projector, gnn_node_embeddings,
                    llm_model, llm_model_wte, optimizer
                )
                total_loss += loss.item()
            
            # Evaluate on validation set
            val_nodes = torch.argwhere(graph_data.val_mask).squeeze()
            val_preds = []
            val_labels = []
            
            for val_node in tqdm(val_nodes, "Validating"):
                val_data = prepare_llm_data(
                    val_node.item(), node_features, llm_prompt, llm_tokenizer, device
                )
                pred = test_projector(
                    val_data, val_node.unsqueeze(0), projector, gnn_node_embeddings,
                    llm_model, llm_model_wte, llm_tokenizer, max_class_name_toklen
                )
                val_preds.append(pred)
                val_labels.append(graph_data.y[val_node].item())
            
            val_acc = sum(p == l for p, l in zip(val_preds, val_labels)) / len(val_preds)
            
            print(f'Epoch: {epoch:03d}, Loss: {total_loss/num_train_batches:.4f}, Val Acc: {val_acc:.4f}')
            
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                print("Best validation acc so far. Saving projector...")
                torch.save(
                    projector.state_dict(),
                    f"../saved_models/cora_projector_seed{SEED}_{os.path.basename(LLM_NAME).lower()}.pth",
                )

    # Load pretrained projector and evaluate
    projector.load_state_dict(torch.load(f"../saved_models/cora_projector_seed{SEED}_{os.path.basename(LLM_NAME).lower()}.pth", weights_only=True))
    
    # Final testing
    test_nodes = torch.argwhere(graph_data.test_mask).squeeze()
    test_preds = []
    test_labels = []

    for test_node in tqdm(test_nodes, "Testing"):
        test_data = prepare_llm_data(
            test_node.item(), node_features, llm_prompt, llm_tokenizer, device
        )
        pred = test_projector(
            test_data, test_node.unsqueeze(0), projector, gnn_node_embeddings,
            llm_model, llm_model_wte, llm_tokenizer, max_class_name_toklen
        )
        test_preds.append(pred)
        test_labels.append(graph_data.y[test_node].item())

    test_acc = sum(p == l for p, l in zip(test_preds, test_labels)) / len(test_preds)
    print(f'GLM Final Test: {test_acc:.4f}')