import csv
import json
import os
import random
from typing import Optional
import torch
import lightning as pl
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from absl import app, flags, logging

# Import project modules
from src.data.evaluators import CoraEvaluator, DatasetEvaluator
from src.models.llm.llm_wrapper import LLM
from src.models.glm.base import BaseGLM
from src.models import get_glm, get_glm_lightning_module
from src.data import CoraDataset
from src.utils import remove_hook_from_module, load_llm_params
from src.modifiers import Modifier, ContextModifier, GraphEmbModifier

# from pytorch_lightning.strategies import DDPStrategy
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.strategies import DDPStrategy


# Define command-line flags
FLAGS = flags.FLAGS

flags.DEFINE_string("method", "tea-glm", "Method to use for training.")
flags.DEFINE_string("root", "datasets", "Root directory for raw and processed data.")
flags.DEFINE_string("dataset", "cora", "The dataset to use.")
flags.DEFINE_integer("seed", 0, "The random seed.")
flags.DEFINE_integer("batch_size", 2, "Batch size for the training DataLoader.")
flags.DEFINE_float("lr", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("epochs", 30, "Number of epochs for training with Lightning.")
flags.DEFINE_integer(
    "manual_epochs", 5, "Number of epochs for manual training (if not using Lightning)."
)
flags.DEFINE_bool(
    "use_lightning", True, "Whether to use PyTorch Lightning for training."
)
flags.DEFINE_integer("num_workers", 10, "Number of worker processes for DataLoader.")
flags.DEFINE_float("train_ratio", 0.6, "Proportion of the dataset to use for training.")
flags.DEFINE_float(
    "val_ratio",
    0.2,
    "Proportion of the dataset to use for validation (test_ratio is computed as the remainder).",
)
flags.DEFINE_string(
    "accelerator",
    "gpu",
    "Accelerator type for PyTorch Lightning (e.g., 'gpu' or 'cpu').",
)
flags.DEFINE_string(
    "strategy",
    "ddp",
    "Training strategy (e.g., 'ddp', 'fsdp'). Currently, only 'ddp' is implemented.",
)
flags.DEFINE_integer("gnn_hidden_channels", 64, "Number of hidden channels in the GNN.")
flags.DEFINE_integer("gnn_num_layers", 2, "Number of layers in the GNN.")
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens to pass to the LLM.")
flags.DEFINE_string(
    "llm_model_name", "microsoft/Phi-3.5-mini-instruct", "Name of the LLM model to use."
)
flags.DEFINE_string(
    "llm_params_file",
    "src/llm_params.json",
    "Path to JSON file containing LLM parameters mapping.",
)
flags.DEFINE_string(
    "logging_level", "INFO", "Logging level: DEBUG, INFO, WARNING, ERROR, or CRITICAL."
)
flags.DEFINE_string("save_dir", "models", "Directory to save the model checkpoints")


class ConfusedCoraDataset:
    def __init__(self, dataset):
        self.dataset = dataset
        self.samples_per_class = 35
        
        # split into class specific datasets
        self.class_datasets = {}
        for data in dataset:
            label = data.label
            if label not in self.class_datasets:
                self.class_datasets[label] = []
            self.class_datasets[label].append(data)
        
        # print stats
        for label, data in self.class_datasets.items():
            print(f"Class {label}: {len(data)} samples")
            
        self.datalist = []
        
        # take all pairs of classes and confuse them
        for class_a in self.class_datasets:
            for class_b in self.class_datasets:
                if class_a != class_b:
                    self.confuse(class_a, class_b)
            
        print(f"Confused dataset size: {len(self.datalist)}")        
            
    def confuse(self, class_a, class_b):
        r"""
        What we will do here is, we will create a new dataset, where the node id is from class A, but the context is from class B. this way, we can test which class the model follows
        """

        # get the class A and class B data
        class_a_data_list = self.class_datasets[class_a]
        class_b_data_list = self.class_datasets[class_b]
        
        # randomly sample samples_per_class samples from class A and class B
        sampled_class_a_data = random.sample(class_a_data_list, self.samples_per_class)
        sampled_class_b_data = random.sample(class_b_data_list, self.samples_per_class)
        
        # create a new sample, where the node id is from class A, but the context is from class B
        for sample_a, sample_b in tqdm(zip(sampled_class_a_data, sampled_class_b_data)):
            # create a new sample
            new_sample = Data(
                x=sample_a.x,
                edge_index=sample_a.edge_index,
                y=sample_a.y,
                node_id=sample_a.node_id,
                context=sample_b.context,
                question=sample_b.question,
                graph_label=sample_a.label,
                context_label=sample_b.label,
            )
            
            self.datalist.append(new_sample)
            
def run_inference(model: BaseGLM, test_loader, evaluator: DatasetEvaluator, num_samples: int = 5):
    model.eval()
    results = []
    count = 0

    # Obtain maximum token length using evaluator utility.
    # (Assuming evaluator.max_class_toklen accepts a tokenizer and returns the max token length.)
    max_tok_len = evaluator.max_class_toklen(model.llm.tokenizer)

    with torch.no_grad():
        for batch in tqdm(test_loader):
            batch = batch.to(model.llm.device)
            # Use model.inference to generate outputs.
            out_seq = model.inference(batch, max_out_tokens=max_tok_len)
            # Here, assuming that batch.label exists and that out_seq is a list or tensor of outputs.
            # You might need to adjust if the data structure differs.
            g_label = batch.graph_label[0]
            c_label = batch.context_label[0]

            # Append the results in JSON-friendly format.
            results.append({
                "prediction": out_seq[0],
                "graph_label": g_label,
                "context_label": c_label,
            })
            count += 1
            
    num_graph_followed = 0
    num_context_followed = 0
    num_neither = 0
    
    total_samples = len(results)
    
    for result in results:
        if result["prediction"].startswith(result["graph_label"]):
            num_graph_followed += 1
        elif result["prediction"].startswith(result["context_label"]):
            num_context_followed += 1
        else:
            num_neither += 1
            
    print(f"Followed graph label: {num_graph_followed / total_samples * 100:.2f}%")
    print(f"Followed context label: {num_context_followed / total_samples * 100:.2f}%")
    print(f"Followed neither: {num_neither / total_samples * 100:.2f}%")
            
def initialize_model(lr: float) -> pl.LightningModule:
    """Initializes the model and Lightning module.

    Args:
        lr (float): Learning rate for training.

    Returns:
        pl.LightningModule: The initialized Lightning module.

    Raises:
        ValueError: If the LLM model name is not found in the parameters dictionary.
    """
    # Load the LLM parameters mapping from file
    llm_params = load_llm_params(FLAGS.llm_params_file)
    if FLAGS.llm_model_name not in llm_params:
        logging.error(
            "LLM model name '%s' not found in parameters mapping.", FLAGS.llm_model_name
        )
        raise ValueError(
            f"LLM model name '{FLAGS.llm_model_name}' not found in parameters mapping."
        )

    llm_num_params = llm_params[FLAGS.llm_model_name]
    logging.info(
        "Using LLM model '%s' with %s parameters.", FLAGS.llm_model_name, llm_num_params
    )

    # Initialize LLM with specified parameters from flags
    llm = LLM(
        model_name=FLAGS.llm_model_name,
        num_params=llm_num_params,
    )
    remove_hook_from_module(llm, recurse=True)

    glm = get_glm(method=FLAGS.method)(
        llm=llm,
        projector_out_channels=llm.llm.config.hidden_size,
        n_gnn_toks=FLAGS.n_gnn_toks,
        pretrain_path=f"{FLAGS.save_dir}/{FLAGS.method}/pretrain_{FLAGS.dataset}_seed_{FLAGS.seed}",
    )

    # Freeze LLM parameters.
    for param in glm.llm.parameters():
        param.requires_grad = False
    for param in glm.gnn.parameters():
        param.requires_grad = False

    model = get_glm_lightning_module(method=FLAGS.method)(model=glm, lr=lr)
    logging.info("Model initialized successfully.")

    # check if the model subclasses lightning module correctly
    assert isinstance(
        model, pl.LightningModule
    ), f"Model does not subclass LightningModule: {type(model).__name__}"

    # print("Model's state_dict:")
    # for param_tensor in model.state_dict():
    #     print(param_tensor, "\t", model.state_dict()[param_tensor].size(), "\t", type(model.state_dict()[param_tensor]).__name__)
    # raise NotImplementedError

    logging.info("Model initialized and LLM parameters frozen.")
    return model
            
def main(argv):
    dataset = CoraDataset(root="datasets")
    test_idx = dataset.split(seed=0)["test"]
    
    test_dataset = dataset[test_idx]
    print(f"Test dataset size: {len(test_dataset)}")
    
    # get per label counts
    label_counts = {}
    for data in test_dataset:
        label = data.label
        if label not in label_counts:
            label_counts[label] = 0
        label_counts[label] += 1
        
    print(f"Label counts: {label_counts}")
    
    confused_dataset = ConfusedCoraDataset(test_dataset)
    
    dataloader = DataLoader(
        confused_dataset.datalist,
        batch_size=1,
        shuffle=True,
        num_workers=0,
    )
    
    # print the first 10 samples
    for i, data in enumerate(dataloader):
        if i == 1:
            break
        print(f"Sample {i}: {data}")
        
    model = initialize_model(FLAGS.lr)

    # Evaluate the model
    model = get_glm_lightning_module(FLAGS.method).load_from_checkpoint(
        f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt",
        model=model.model,
        lr=FLAGS.lr,
    )
    
    evaluator = CoraEvaluator()
    
    # run inference
    run_inference(model.model, dataloader, evaluator)
    
if __name__ == "__main__":
    app.run(main)