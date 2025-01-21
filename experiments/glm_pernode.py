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

from transformers import PreTrainedModel, AutoModelForCausalLM, AutoTokenizer, T5ForConditionalGeneration

from graph import GNN

from tqdm import tqdm

# Define command-line flags
FLAGS = flags.FLAGS
flags.DEFINE_string("llm", "meta-llama/Llama-2-7b-chat-hf", "LLM to use.")
flags.DEFINE_string("dataset", "BACE", "Name of the dataset to use.")
flags.DEFINE_string(
    "dataset_root", f"/scratch/akshit.sinha/", "Root directory for the dataset."
)
flags.DEFINE_string("warmstart", f"", "Continues the training with earlier chkpt.")
flags.DEFINE_integer("hidden_dim", 128, "Hidden dimension of the GNN model.")
flags.DEFINE_float("learning_rate", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("batch_size", 1, "Batch size for training and evaluation.")
flags.DEFINE_integer("num_epochs", 30, "Number of training epochs.")
flags.DEFINE_bool("use_cuda", True, "Use GPU if available.")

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
        gnn: NewGNN,
        gnn_hdim: int,
        llm: PreTrainedModel,
        llm_hdim: int,
        gnn_token_id: int,
        disable_attn: bool = False,
    ) -> None:
        super(GLM, self).__init__()

        self.gnn = gnn
        self.llm = llm
        self.embedding = llm.get_input_embeddings()
        self.projector = torch.nn.Linear(gnn_hdim * 4, llm_hdim)
        self.gnn_token_id = gnn_token_id
        self.disable_attn = disable_attn
    
    def forward(self, gnn_data, llm_data):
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
        pos_indices = torch.arange(seq_len, device=attention_mask.device).expand(
            batch_size, -1
        )

        mask = pos_indices < last_tok_pos.unsqueeze(1)

        llm_data["labels"] = llm_data["input_ids"].clone()
        del llm_data["input_ids"]
        llm_data["labels"][mask] = -100
        llm_data["inputs_embeds"] = inputs_embeds

        if self.disable_attn:
            llm_data["attention_mask"][:] = 0

        return self.llm(**llm_data)


# Training function
def train(model, gnn_train_loader, llm_prompt, llm_tokenizer, optimizer, device):
    model.train()
    total_loss = 0
    num_skip = 0

    for batch_idx, gnn_data in tqdm(
        enumerate(gnn_train_loader), desc="Training", total=len(gnn_train_loader)
    ):
        
        # if batch_idx > 5:
        #     exit()
        
        prompts = []
        skip_batch = False
        for batch_id, label in enumerate(gnn_data.y):
            temp = (llm_prompt + "Yes" if label == 1 else llm_prompt + "No").split(
                "<GNN>"
            )
            prompt = (
                temp[0]
                + "<GNN>" * torch.sum(gnn_data.batch == batch_id).item()
                + temp[1]
            )
            if torch.sum(gnn_data.batch == batch_id).item() == 0:
                skip_batch = True
            prompts.append(prompt)
        if skip_batch:
            num_skip += 1
            continue
        gnn_data = gnn_data.to(device)
        # convert x to float
        gnn_data.x = gnn_data.x.float()
        optimizer.zero_grad()
        out = model(
            gnn_data,
            llm_tokenizer(prompts, return_tensors="pt", padding=True).to(device),
        )
        
        # decode the output
        loss = out.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / (len(gnn_train_loader) - num_skip)


# Evaluation function
def evaluate(model, gnn_eval_loader, llm_prompt, llm_tokenizer, device):
    model.eval()
    labels = []
    preds = []
    
    print(llm_tokenizer(["No", "Yes"], return_tensors="pt")
        .to(device)["input_ids"])
    
    if "gpt" in FLAGS.llm:
        yesno = (
            llm_tokenizer(["No", "Yes"], return_tensors="pt")
            .to(device)["input_ids"].flatten()
        )
    else:
        yesno = (
            llm_tokenizer(["No", "Yes"], return_tensors="pt")
            .to(device)["input_ids"][:, 1]
            .flatten()
        )

    with torch.no_grad():
        for gnn_data in tqdm(
            gnn_eval_loader, desc="Validating", total=len(gnn_eval_loader)
        ):
            prompts = []
            for batch_id, label in enumerate(gnn_data.y):
                temp = llm_prompt.split("<GNN>")
                prompt = (
                    temp[0]
                    + "<GNN>" * torch.sum(gnn_data.batch == batch_id).item()
                    + temp[1]
                )
                prompts.append(prompt)
            gnn_data = gnn_data.to(device)
            gnn_data.x = gnn_data.x.float()
            llm_data = llm_tokenizer(prompts, return_tensors="pt", padding=True).to(
                device
            )
            out = model(gnn_data, llm_data)
            last_tok_pos = torch.sum(llm_data["attention_mask"], 1) - 1

            labels.extend(gnn_data.y.squeeze(1).cpu().tolist())
            
            # print(torch.sum(gnn_data.batch == batch_id).item(), out.logits[list(range(len(last_tok_pos))), last_tok_pos, yesno])

            if len(last_tok_pos) == 1:
                pred = out.logits[
                    list(range(len(last_tok_pos))), last_tok_pos, yesno
                ].argmax(dim=0)
                preds.append(pred.cpu())
            else:
                pred = out.logits[
                    list(range(len(last_tok_pos))), last_tok_pos, yesno
                ].argmax(dim=1)
                preds.extend(pred.cpu().tolist())
            gc.collect()
            torch.cuda.empty_cache()

    roc_auc = roc_auc_score(labels, preds)
    return roc_auc


# Main function
def main(_):
    # seed
    seed_everything(0)

    # Load the dataset for the GNN
    logging.info(f"Loading dataset {FLAGS.dataset}...")
    dataset = MoleculeNet(
        root=os.path.join(FLAGS.dataset_root, FLAGS.dataset), name=FLAGS.dataset
    )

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
    gnn_model = NewGNN(
        input_dim=dataset.num_node_features, hidden_dim=FLAGS.hidden_dim, output_dim=2
    ).to(device)
    gnn_model.load_state_dict(torch.load(f"../saved_models/gnn_{FLAGS.dataset}.pth"))

    # Load the LLM
    logging.info("Initializing LLM model...")
    if "t5" in FLAGS.llm:
        llm_model = T5ForConditionalGeneration.from_pretrained(FLAGS.llm)
    else:
        llm_model = AutoModelForCausalLM.from_pretrained(FLAGS.llm)
    llm_tokenizer = AutoTokenizer.from_pretrained(FLAGS.llm)
    llm_tokenizer.pad_token = llm_tokenizer.eos_token

    if llm_tokenizer.pad_token is None:
        llm_tokenizer.add_special_tokens({"pad_token": "<PAD>"})

    llm_tokenizer.add_special_tokens({"additional_special_tokens": ["<GNN>"]})
    llm_model.resize_token_embeddings(len(llm_tokenizer))

    logging.info(f"Using Padding Token: {llm_tokenizer.pad_token}")

    llm_prompt = f"Given the representation of a molecule: <GNN>, answer the following question.\nQuestion: {dataset_questions[FLAGS.dataset]}\n"

    # Initialize model, optimizer
    logging.info("Initializing GLM model and optimizer...")
    model = GLM(
        gnn_model,
        FLAGS.hidden_dim,
        llm_model,
        llm_model.config.hidden_size,
        len(llm_tokenizer) - 1,
    ).to(device)
    optimizer = torch.optim.Adam(model.projector.parameters(), lr=FLAGS.learning_rate)

    if FLAGS.warmstart != "":
        model.projector.load_state_dict(torch.load(FLAGS.warmstart))

    # Training loop
    logging.info("Starting training...")
    best_val_auc = 0
    for epoch in range(1, FLAGS.num_epochs + 1):
        loss = train(model, train_loader, llm_prompt, llm_tokenizer, optimizer, device)
        if epoch % 1 == 0:
            val_acc = evaluate(model, val_loader, llm_prompt, llm_tokenizer, device)
            logging.info(
                f"Epoch {epoch:02d}: Loss = {loss:.4f}, Validation AUC = {val_acc:.4f}"
            )
            if val_acc > best_val_auc:
                best_val_auc = val_acc
                logging.info(f"Best validation AUC so far. Saving model...")
                # save the model
                torch.save(
                    model.projector.state_dict(),
                    f"../saved_models/{os.path.basename(FLAGS.llm)}_projector_pernode_nospace_{FLAGS.dataset.lower()}.pth",
                )

    # load the best model
    model.projector.load_state_dict(
        torch.load(f"../saved_models/{os.path.basename(FLAGS.llm)}_projector_pernode_nospace_{FLAGS.dataset.lower()}.pth")
    )

    # Test the model
    test_acc = evaluate(model, test_loader, llm_prompt, llm_tokenizer, device)
    logging.info(f"Final Test AUC: {test_acc:.4f}")


if __name__ == "__main__":
    app.run(main)
