import os
import torch
import pickle

from typing import Callable
from ._teaglm.model import GraphSAGE
from torch_geometric.data import Data
from ._teaglm.train_valid_paper import run

def train_teaglm_classification(
    seed: int,
    dataset: dict,
    llm_name: str,
    gpu: int = 0,
    models_root: str = "../../models/",
    datasets_root: str = "../../datasets/",
) -> None:
    input_data = dataset["input_data"]
    dataset_name = dataset["dataset_name"]

    run(
        seed=seed,
        data=input_data,
        dataset_name=dataset_name,
        llm_name=llm_name,
        gpu=gpu,
        models_root=models_root,
        datasets_root=datasets_root,
    )

def load_teaglm_classification(
    seed: int,
    dataset: dict,
    llm_str: str,
    models_root: str = "../../models/",
    gpu: int = 0,
) -> Callable[[Data, int], torch.Tensor]:
    dataset_name = dataset["dataset_name"]
    
    # convert full model name to short name
    if 'gpt2' in llm_str.lower():
        llm_str = 'gpt2'
    elif 'llama' in llm_str.lower():
        llm_str = 'llama'
    elif 'phi' in llm_str.lower():
        llm_str = 'phi'

    model_save_path = os.path.join(models_root, 'teaglm/')

    with open(os.path.join(model_save_path, f'GraphSAGE_{dataset_name}_{llm_str}_seed_{seed}_model_params.pkl'), "rb") as f:
        params = pickle.load(f)
    
    if gpu >= 0:
        device = torch.device('cuda:%d' % gpu)
    else:
        device = torch.device('cpu')
    
    model = GraphSAGE(**params).to(device)
    model = model.to(dtype=torch.bfloat16)

    model.load_state_dict(torch.load(os.path.join(model_save_path, f'GraphSAGE_{dataset_name}_{llm_str}_seed_{seed}.pth'), weights_only=True))

    def get_embed(data: Data, instance_id: int):
        model.eval()
        out = model(data.x, data.edge_index)
        return out[instance_id]

    return get_embed