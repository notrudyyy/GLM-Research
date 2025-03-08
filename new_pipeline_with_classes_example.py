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
from new_pipeline.trainers import load_trainer, Trainer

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
device = torch.device(
    f"cuda:{GPU}" if torch.cuda.is_available() and GPU >= 0 else "cpu"
)

# Prepare data
dataset = get_processed_cora(
    seed=SEED, use_abstract=USE_ABSTRACT, datasets_root=DATASETS_ROOT
)

trainer: Trainer = load_trainer("basic")(
    dataset=dataset,
    llm_name=LLM_NAME,
    device=device,
    args={
        "seed": SEED,
        "gpu": GPU,
        "models_root": MODELS_ROOT,
        "datasets_root": DATASETS_ROOT,
        "n_gnn_toks": N_GNN_TOKS,
    },
)

trainer.train_gnn()
trainer.prepare_modality_encoders()

# Prepare data loaders
train_loader, val_loader, test_loader = get_llm_dataloaders(
    modality_encoders=trainer.modality_encoders,
    dataset=dataset,
    batch_size=BATCH_SIZE,
    llm_tokenizer=trainer.llm_tokenizer,
    shuffle=True,
    drop_last=False,
)

trainer.train(train_loader, val_loader, test_loader, n_epochs=N_LLM_EPOCHS)

# Evaluate
trainer.evaluate(test_loader)
