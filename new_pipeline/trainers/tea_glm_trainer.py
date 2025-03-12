import os
from tqdm import tqdm
from new_pipeline.encoders.graph_encoder import GraphLinearEncoder
from new_pipeline.encoders.text_encoder import TextEncoder
from new_pipeline.gnn.teaglm import (
    load_teaglm_classification,
    train_teaglm_classification,
)
from .trainer import Trainer


class TeaGLMTrainer(Trainer):
    def __init__(self, dataset, llm_name, device, args):
        super().__init__(dataset, llm_name, device, args)

    def train_gnn(self):
        train_teaglm_classification(
            seed=self.args.seed,
            dataset=self.dataset,
            llm_name=self.llm_name,
            gpu=self.args.gpu,
            models_root=self.args.models_root,
            datasets_root=self.args.datasets_root,
        )

    def prepare_modality_encoders(self):
        self.graph_linear_encoder = GraphLinearEncoder(
            llm_model=self.llm_model,
            llm_tokenizer=self.llm_tokenizer,
            gnn_model=load_teaglm_classification(
                seed=self.args.seed,
                dataset=self.dataset,
                gpu=self.args.gpu,
                models_root=self.args.models_root,
                llm_str=self.llm_name,
            ),
            llm_hdim=self.llm_model.config.hidden_size,
            n_gnn_toks=self.args.n_gnn_toks,
            device=self.device,
        )

        self.text_encoder = TextEncoder(
            llm_model=self.llm_model,
            llm_tokenizer=self.llm_tokenizer,
            device=self.device,
        )

        self.modality_encoders = {
            "graph": self.graph_linear_encoder,
            "text": self.text_encoder,
        }
        
        for encoder in self.modality_encoders.values():
            encoder.to(self.device)

        self.llm_model.to(self.device)
        self.llm_model.eval()
        self.llm_model.requires_grad_(False)
        self.text_encoder.eval()
        self.text_encoder.requires_grad_(False)

    def _one_step_train(self, dataloader, optimizer, epoch):
        total_loss = 0
        for batch in tqdm(dataloader, desc=f"Training: Epoch {epoch}"):
            optimizer.zero_grad()

            inputs_embeds = batch.inputs_embeds.to(self.device)
            attention_mask = batch.attention_mask.to(self.device)
            labels = batch.labels_tensor.to(self.device)

            outputs = self.llm_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
            )

            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        return total_loss / len(dataloader)

    def train(self, train_loader, val_loader, optim_fn):
        for encoder in self.modality_encoders.values():
            encoder.to(self.device)

        self.llm_model.to(self.device)
        self.llm_model.eval()
        self.llm_model.requires_grad_(False)
        self.text_encoder.eval()
        self.text_encoder.requires_grad_(False)

        optimizer = optim_fn(
            self.graph_linear_encoder.projector.parameters(), lr=self.args.llm_lr
        )

        projector_save_path = os.path.join(self.args.models_root, "projector/")
        if not os.path.exists(projector_save_path):
            os.makedirs(projector_save_path)

        best_val_accuracy = 0.0

        for epoch in range(self.args.n_llm_epochs):
            train_loss = self._one_step_train(train_loader, optimizer, epoch)
            val_accuracy = self.evaluate(val_loader)

            print(
                f"Epoch {epoch} | Train Loss: {train_loss} | Val Accuracy: {val_accuracy}"
            )

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                print("Saving model...")
                self.save_model(projector_save_path)
