import os

os.environ["HF_HOME"] = "/scratch/anirudh.vempati/hfcache"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import gc
import copy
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
flags.DEFINE_string("llm", "openai-community/gpt2", "LLM to use.")
flags.DEFINE_string("dataset", "BACE", "Name of the dataset to use.")
flags.DEFINE_string(
    "dataset_root", f"/scratch/anirudh.vempati/", "Root directory for the dataset."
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
flags.DEFINE_integer("num_test_samples", 20, "Number of test samples to evaluate.")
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

    def forward(self, gnn_data, llm_data, explain_mask, return_attentions=False, id="0"):
        # Freeze GNN, LLM, and embeddings.
        self.gnn.requires_grad_(False)
        self.llm.requires_grad_(False)
        self.embedding.requires_grad_(False)

        gnn_lhs = self.gnn.hidden_state(gnn_data)
        gnn_tokens = self.projector(gnn_lhs)

        inputs_embeds = self.embedding(llm_data["input_ids"])
        # Instead of doing an in-place update:
        #   inputs_embeds[llm_data["input_ids"] == self.gnn_token_id] = gnn_tokens
        # use torch.where so the operation is differentiable.
        is_gnn = (llm_data["input_ids"] == self.gnn_token_id).unsqueeze(-1).to(inputs_embeds.dtype)
        inputs_embeds = torch.where(is_gnn.bool(), gnn_tokens, inputs_embeds)

        # Use the continuous mask (explain_mask) to scale the embeddings.
        if explain_mask is not None:
            first_token = torch.ones(1, device=inputs_embeds.device)
            mask_weights = torch.cat((first_token, explain_mask.squeeze()))
            inputs_embeds = inputs_embeds * mask_weights.unsqueeze(0).unsqueeze(-1)

            # For attention, create a hard mask.
            hard_mask = mask_weights > 0.5
            llm_data["attention_mask"] = torch.zeros_like(llm_data["attention_mask"])
            llm_data["attention_mask"][:, hard_mask] = 1

        # Set up labels and input embeddings as before.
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
    gnn_model.load_state_dict(torch.load(f"../saved_models/gnn_{FLAGS.dataset}.pth", map_location='cuda' if torch.cuda.is_available() else "cpu"))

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
                map_location='cuda' if torch.cuda.is_available() else "cpu"
            )
        )

    labels = []
    preds = []
    maskedprompts = []

    # load a sample from the dataset
    for i, gnn_data in enumerate(test_loader):

        if i == FLAGS.num_test_samples:
            break

        gnn_data = gnn_data.to(device)
        gnn_data.x = gnn_data.x.float()
        print(gnn_data)


        print(f"Using model: {FLAGS.model}")
        temp = llm_prompt.split("<GNN>")
        prompt = temp[0] + "<GNN>" * (gnn_data.x.size(0)) + temp[1]
        print(prompt)
        llm_data = llm_tokenizer(prompt, return_tensors="pt").to(device)
        total_toks = len(llm_data['input_ids'].flatten())
        logging.info(f"Total tokens: {total_toks}")

        with torch.no_grad():
            orig_probs_last = torch.softmax(model(
                gnn_data,
                copy.deepcopy(llm_data),
                torch.ones_like(llm_data["input_ids"][:, 1:])
            ).logits[0, -1], dim=0)

        # print("djs", llm_data["input_ids"].shape)
        mask_param = torch.randn_like(llm_data["input_ids"][:, 1:], dtype=torch.float32, requires_grad=True).to(device)
        # print("djs", mask_param.shape)
        optimizer = torch.optim.Adam([mask_param], lr=1)

        for epoch in range(20):
            # Compute the continuous mask from mask_param.
            optimizer.zero_grad()
            mask = torch.sigmoid(mask_param)

            perturbed_output = model(gnn_data, copy.deepcopy(llm_data), mask)
            pert_logits = perturbed_output.logits
            pert_logits_last = pert_logits[0, -1]

            # Compute the KL divergence between original and perturbed predictions.
            pert_log_probs = F.log_softmax(pert_logits_last, dim=-1)
            kl_loss = F.kl_div(pert_log_probs, orig_probs_last, reduction="batchmean")

            # Sparsity loss: encourage the mask values to be small.
            sparsity_loss = mask.sum() / mask.numel()

            # Total loss: prediction fidelity plus sparsity penalty.
            loss = kl_loss + 0.00001*sparsity_loss
            print("loss", loss)

            loss.backward()
            # Now, after backpropagation, the gradient on mask_param should be available.
            # print("mask_param.grad after backward:", mask_param.grad)
            optimizer.step()

        best_inputs = llm_data["input_ids"][:, torch.cat((torch.tensor([True]), (torch.sigmoid(mask_param) > 0.5).flatten()))]
        for num, tok in enumerate(best_inputs.flatten()):
            print(f"{num}: {llm_tokenizer.decode(tok)}")
        llm_data = llm_tokenizer(llm_tokenizer.decode(best_inputs.flatten()), return_tensors="pt").to(device)
        print(mask_param)
        pred = llm_tokenizer.decode(torch.argmax(model(gnn_data, llm_data, None).logits[0, -1], 0))
        print("pred:", pred)
        print("label:", gnn_data.y)
        preds.append(pred)
        labels.append(["No", "Yes"][int(gnn_data.y[0].item())])
        maskedprompts.append(llm_tokenizer.decode(best_inputs.flatten()))
    
    print(">>> pred:", preds)
    print(">>> labels:", labels)
    print(">>> accuracy:", torch.sum(torch.tensor([0 if i == "No" else 1 for i in preds]) == torch.tensor([0 if i == "No" else 1 for i in labels]))/len(preds))
    print(">>> prompts:", maskedprompts)

if __name__ == "__main__":
    app.run(main)
