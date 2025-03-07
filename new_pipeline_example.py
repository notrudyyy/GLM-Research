import os

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ["HF_HOME"] = "/scratch/anirudh.vempati/hfcache/"

import torch
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer

from tqdm import tqdm
from sklearn.metrics import accuracy_score

from new_pipeline.datasets import get_processed_cora
from new_pipeline.gnn import train_gat_classification, load_gat_classification
from new_pipeline.encoders import GraphLinearEncoder, TextEncoder
from new_pipeline.dataloader import get_llm_dataloaders

# Hyperparameters
SEED = 42
USE_ABSTRACT = True
BATCH_SIZE = 4
GNN_H_DIM = 64
LLM_NAME = "microsoft/Phi-3.5-mini-instruct"
GNN_LR = 0.001
LLM_LR = 0.0001
N_GNN_EPOCHS = 100
N_LLM_EPOCHS = 5
N_GNN_TOKS = 8
GPU = 0
MODELS_ROOT = "./models/"
DATASETS_ROOT = "./datasets/"

# Set device
device = torch.device(f"cuda:{GPU}" if torch.cuda.is_available() and GPU >= 0 else "cpu")

# Prepare data
dataset = get_processed_cora(seed=SEED, use_abstract=USE_ABSTRACT, datasets_root=DATASETS_ROOT)

# Initialize LLM and tokenizer
llm_tokenizer = AutoTokenizer.from_pretrained(LLM_NAME, trust_remote_code=True, device_map="auto")
llm_model = AutoModelForCausalLM.from_pretrained(LLM_NAME, trust_remote_code=True, device_map="auto")

if llm_tokenizer.pad_token is None:
    llm_tokenizer.pad_token = llm_tokenizer.eos_token
    llm_model.config.pad_token_id = llm_model.config.eos_token_id

# Train GAT model
train_gat_classification(
    seed=SEED,
    dataset=dataset,
    in_dim=dataset["input_data"].x.shape[1],
    h_dim=GNN_H_DIM,
    out_dim=len(dataset["input_data"].y.unique()),
    n_epochs=N_GNN_EPOCHS,
    lr=GNN_LR,
    n_heads=4,
    gpu=GPU,
    models_root=MODELS_ROOT
)

# Load GAT embedding function
get_embed = load_gat_classification(seed=SEED, dataset=dataset, gpu=GPU, models_root=MODELS_ROOT)

# Prepare modality encoders
graph_linear_encoder = GraphLinearEncoder(
    llm_model=llm_model,
    llm_tokenizer=llm_tokenizer,
    gnn_model=get_embed,
    llm_hdim=llm_model.config.hidden_size,
    n_gnn_toks=N_GNN_TOKS,
    device=device
)

text_encoder = TextEncoder(llm_model=llm_model, llm_tokenizer=llm_tokenizer, device=device)

modality_encoders = {
    "graph": graph_linear_encoder,
    "text": text_encoder
}

# Prepare data loaders
train_loader, val_loader, test_loader = get_llm_dataloaders(
    modality_encoders=modality_encoders,
    dataset=dataset,
    batch_size=BATCH_SIZE,
    llm_tokenizer=llm_tokenizer,
    shuffle=True,
    drop_last=False
)

# Move model parts to device
for encoder in modality_encoders.values():
    encoder.to(device)

llm_model.to(device)
llm_model.eval()
llm_model.requires_grad_(False)
text_encoder.eval()
text_encoder.requires_grad_(False)

# Optimizer setup
optimizer = AdamW(graph_linear_encoder.projector.parameters(), lr=LLM_LR)

# Cora Evaluator setup
cora_evaluator = dataset["evaluator"]

# Projector save path
projector_save_path = os.path.join(MODELS_ROOT, 'projector/')
if not os.path.exists(projector_save_path):
    os.makedirs(projector_save_path)

best_val_accuracy = 0.0

# Training loop
def train_llm_epoch(llm_model, dataloader, optimizer, device, epoch):
    total_loss = 0
    for batch in tqdm(dataloader, f"Epoch {epoch} (Training)"):
        optimizer.zero_grad()
        inputs_embeds = batch.inputs_embeds.to(device)
        attention_mask = batch.attention_mask.to(device)
        labels = batch.labels_tensor.to(device)

        outputs = llm_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def evaluate_llm(llm_data_loader, llm_model, llm_tokenizer, cora_evaluator, device, epoch):
    all_preds = []
    all_gts = []

    with torch.no_grad():
        for batch in tqdm(llm_data_loader, f"Epoch {epoch} (Evaluating)"):
            inputs_embeds = batch.inputs_embeds.to(device)
            attention_mask = batch.attention_mask.to(device)

            outputs = llm_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask = attention_mask,
                max_new_tokens=cora_evaluator.max_class_toklen(llm_tokenizer) + 1,
                min_new_tokens=1,
                do_sample=True,
                temperature=0.7,
                pad_token_id=llm_tokenizer.pad_token_id,
                eos_token_id=llm_tokenizer.eos_token_id,
            )
            
            preds, gts = cora_evaluator(batch, outputs, llm_tokenizer)
            all_preds.extend(preds)
            all_gts.extend(gts)
    return accuracy_score(all_gts, all_preds)

for epoch in range(N_LLM_EPOCHS):
    train_loss = train_llm_epoch(llm_model, train_loader, optimizer, device, epoch)
    val_accuracy = evaluate_llm(val_loader, llm_model, llm_tokenizer, cora_evaluator, device, epoch)

    print(f"Epoch {epoch+1}: Train Loss = {train_loss:.4f}, Validation Accuracy = {val_accuracy:.4f}")

    # Save the best projector
    if val_accuracy >= best_val_accuracy:
        best_val_accuracy = val_accuracy
        print(f"Best validation accuracy so far. Saving projector...")
        torch.save(
            graph_linear_encoder.projector.state_dict(),
            os.path.join(projector_save_path, f"GAT_projector_{dataset['dataset_name']}_seed_{SEED}_{os.path.basename(LLM_NAME)}.pth")
        )

# Evaluate on test set
test_accuracy = evaluate_llm(test_loader, llm_model, llm_tokenizer, cora_evaluator, device)
print(f"Test Accuracy: {test_accuracy:.4f}")