import gc
import os
import copy
import torch

from tqdm import tqdm
from absl import logging
from typing import Callable, Literal
from transformers import AutoTokenizer
from torch_geometric.data import Data

from src.data.datasets import MOLECULE_NET_DATASETS, NODE_CLASSIFICATION_DATASETS
from src.train_utils.criteria import eval_criteria

class GLMProcessor:
    def __init__(
        self,
        gnn: Callable[[Data], tuple[list[int], list[torch.Tensor], list[int]]],
        dataset: str,
        prompt_template: str,
        tokenizer: AutoTokenizer,
        device: torch.device,
        dataset_root: str,
    ):
        self.gnn = gnn
        self.prompt_template = prompt_template
        self.tokenizer = tokenizer
        self.device = device

        if dataset in MOLECULE_NET_DATASETS:
            dataset_utils = MOLECULE_NET_DATASETS[dataset]
        elif dataset in NODE_CLASSIFICATION_DATASETS:
            dataset_utils = NODE_CLASSIFICATION_DATASETS[dataset]
        else:
            raise ValueError

        string_toks = self.tokenizer(
            dataset_utils["strings"],
            add_special_tokens=False,
        )["input_ids"]

        self.label_toks = self.tokenizer(
            dataset_utils["strings"],
            return_tensors="pt",
            padding=True,
        )
        self.label_toksmask = self.label_toks["attention_mask"]
        self.label_toks = self.label_toks["input_ids"]
        
        self.max_label_toklen = max(len(string_tok) for string_tok in string_toks)
        self.label_to_strings = {label:dataset_utils["strings"][i] for i,label in enumerate(dataset_utils["labels"])}
        self.labels = torch.tensor(dataset_utils["labels"])
        self.loader = dataset_utils["loader"](dataset_root) if dataset_utils["loader"] else None
    
    @torch.no_grad
    def __call__(self, graph_data: Data, mode: Literal["train", "eval"]):
        prompts = []
        # returns tuple of lists of lengths B containing IDs, tensors of sizes (N_i, D), and labels
        gnn_data = self.gnn.hidden_state(graph_data)
        for id, features, label in zip(*gnn_data):
            prompt = copy.deepcopy(self.prompt_template)

            if self.loader:
                for loader_token, loader_data in self.loader(id):
                    prompt = prompt.replace(loader_token, loader_data)

            prompt = prompt.replace("<GNN>", "<GNN>"*features.size(0))
            if mode == "train":
                prompt += self.label_to_strings[label.item()]
            prompts.append(prompt)

        gnn_features = torch.cat(gnn_data[1], dim=0)
        llm_data = self.tokenizer(prompts, padding=True, return_tensors="pt")
        llm_data["gnn_features"]  = gnn_features
        if mode == "eval":
            llm_data["min_new_tokens"] = self.max_label_toklen
            llm_data["max_new_tokens"] = self.max_label_toklen
            llm_data["output_logits"] = True
            llm_data["return_dict_in_generate"] = True
            return llm_data.to(self.device), gnn_data[2]

        return llm_data.to(self.device)
    
    @torch.no_grad
    def decode(self, logits: torch.Tensor):
        probs = logits.log_softmax(dim=2)
        probs = probs[:, torch.arange(probs.size(1)).reshape(probs.size(1), 1), self.label_toks.T].permute(0,2,1)
        probs = probs * self.label_toksmask.unsqueeze(0)
        perplexities = torch.exp((-1/torch.sum(self.label_toksmask, dim=1)) * torch.sum(probs, dim=2))
        preds = torch.min(perplexities, 1)
        return self.labels[preds].numpy(force=True).tolist()

def _one_step_train(
    model, dataset, gnn_train_loader, llm_prompt, llm_tokenizer, optimizer, device, dataset_root
):
    processor = GLMProcessor(
        gnn=model.gnn,
        dataset=dataset,
        prompt_template=llm_prompt,
        tokenizer=llm_tokenizer,
        device=device,
        dataset_root=dataset_root,
    )

    model.train()
    total_loss = 0
    num_skip = 0

    for batch_idx, gnn_data in tqdm(
        enumerate(gnn_train_loader), desc="Training", total=len(gnn_train_loader)
    ):
        optimizer.zero_grad()
        gnn_data = gnn_data.to(device)
        gnn_data.x = gnn_data.x.float()
        out = model(processor(gnn_data, "train"))

        loss = out.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / (len(gnn_train_loader) - num_skip)

@torch.no_grad
def evaluate_glm(model, dataset, gnn_eval_loader, llm_prompt, llm_tokenizer, device, dataset_root):
    processor = GLMProcessor(
        gnn=model.gnn,
        dataset=dataset,
        prompt_template=llm_prompt,
        tokenizer=llm_tokenizer,
        device=device,
        dataset_root=dataset_root,
    )

    labels = []
    preds = []
    
    model.eval()

    for gnn_data in tqdm(
        gnn_eval_loader, desc="Validating", total=len(gnn_eval_loader)
    ):
        gnn_data = gnn_data.to(device)
        gnn_data.x = gnn_data.x.float()
        llm_data, label = processor(gnn_data, "eval")
        out = model(gnn_data, llm_data)

        logits = torch.stack(out.logits, dim=1)
        pred = processor.decode(logits)

        labels.extend(label)
        preds.extend(pred)

        gc.collect()
        torch.cuda.empty_cache()

    score = eval_criteria(labels, preds)
    return score


def train_glm(
    model,
    train_loader,
    val_loader,
    llm_prompt,
    llm_tokenizer,
    optimizer,
    device,
    FLAGS,
):
    # Training loop
    logging.info("Starting training...")
    best_val_score = 0.0
    for epoch in range(1, FLAGS.num_epochs + 1):
        loss = _one_step_train(
            model=model,
            dataset=FLAGS.dataset,
            gnn_train_loader=train_loader,
            llm_prompt=llm_prompt,
            llm_tokenizer=llm_tokenizer,
            optimizer=optimizer,
            device=device,
            dataset_root=FLAGS.dataset_root,
        )
        if epoch % FLAGS.eval_every == 0:
            val_score = evaluate_glm(model, val_loader, llm_prompt, llm_tokenizer, device, FLAGS.llm)
            logging.info(
                f"Epoch {epoch:02d}: Loss = {loss:.4f}, {val_score['metric']} = {val_score['score']:.4f}"
            )
            if val_score['score'] > best_val_score:
                best_val_score = val_score['score']
                logging.info(f"Best {val_score['metric']} so far. Saving model...")
                # save the model
                os.makedirs(f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}", exist_ok=True)
                torch.save(
                    model.projector.state_dict(),
                    f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/{os.path.basename(FLAGS.llm)}_projector_{FLAGS.seed}.pth",
                )
