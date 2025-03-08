import os
from sklearn.metrics import accuracy_score
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


class Trainer:
    def __init__(self, dataset, llm_name, device, args):
        self.dataset = dataset
        self.llm_name = llm_name
        self.device = device
        self.args = args

        self.llm_tokenizer = AutoTokenizer.from_pretrained(
            llm_name, trust_remote_code=True, device_map="auto"
        )
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            llm_name, trust_remote_code=True, device_map="auto"
        )

        if self.llm_tokenizer.pad_token is None:
            self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token
            self.llm_model.config.pad_token_id = self.llm_model.config.eos_token_id

        self.modality_encoders = None
        self.graph_linear_encoder = None
        self.text_encoder = None
        self.evaluator = None

    def train_gnn(self):
        pass

    def prepare_modality_encoders(self):
        pass

    def save_model(self, path):
        torch.save(
            self.graph_linear_encoder.projector.state_dict(),
            os.path.join(
                path,
                f"{self.args.method}_projector_{self.dataset['dataset_name']}_seed_{self.args.seed}_{os.path.basename(self.llm_name)}.pth",
            ),
        )

    def evaluate(self, dataloader):
        all_preds = []
        all_gts = []

        evaluator = self.dataset["evaluator"]

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                inputs_embeds = batch.inputs_embeds.to(self.device)
                attention_mask = batch.attention_mask.to(self.device)

                outputs = self.llm_model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    max_new_tokens=evaluator.max_class_toklen(self.llm_tokenizer) + 1,
                    min_new_tokens=1,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=self.llm_tokenizer.pad_token_id,
                    eos_token_id=self.llm_tokenizer.eos_token_id,
                )

            preds, gts = evaluator(batch, outputs, self.llm_tokenizer)
            all_preds.extend(preds)
            all_gts.extend(gts)
        return accuracy_score(all_gts, all_preds)

    def train(self, train_loader, val_loader, optim_fn):
        pass
