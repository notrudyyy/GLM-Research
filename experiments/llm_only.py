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
from peft import LoraConfig, TaskType, get_peft_model, AutoPeftModelForCausalLM

from graph import GNN

from tqdm import tqdm

# Define command-line flags
FLAGS = flags.FLAGS
flags.DEFINE_string("llm", "meta-llama/Llama-2-7b-chat-hf", "LLM to use.")
flags.DEFINE_string("dataset", "BACE", "Name of the dataset to use.")
flags.DEFINE_string(
    "dataset_root", f"/scratch/anirudh.vempati/", "Root directory for the dataset."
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
                + gnn_data.smiles
                + temp[1]
            )
            if torch.sum(gnn_data.batch == batch_id).item() == 0:
                skip_batch = True
            prompts.append(prompt)
        if skip_batch:
            num_skip += 1
            continue
        
        optimizer.zero_grad()
        out = model(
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
                    + gnn_data.smiles
                    + temp[1]
                )
                prompts.append(prompt)
            llm_data = llm_tokenizer(prompts, return_tensors="pt", padding=True).to(
                device
            )
            out = model(llm_data)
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

    if FLAGS.warmstart != "":
        model = AutoPeftModelForCausalLM.from_pretrained(
            f"../saved_models/{os.path.basename(FLAGS.llm)}_projector_pernode_nospace_{FLAGS.dataset.lower()}/",
        )
    else:
        peft_config = LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, r=8, lora_alpha=32, lora_dropout=0.1)
        model = get_peft_model(model=llm_model, peft_config=peft_config)
    
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=FLAGS.learning_rate
    )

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
                model.save_pretrained(
                    f"../saved_models/{os.path.basename(FLAGS.llm)}_projector_pernode_nospace_{FLAGS.dataset.lower()}/",
                )

    # load the best model
    model = AutoPeftModelForCausalLM.from_pretrained(
        f"../saved_models/{os.path.basename(FLAGS.llm)}_projector_pernode_nospace_{FLAGS.dataset.lower()}.pth"
    )

    # Test the model
    test_acc = evaluate(model, test_loader, llm_prompt, llm_tokenizer, device)
    logging.info(f"Final Test AUC: {test_acc:.4f}")


if __name__ == "__main__":
    app.run(main)
