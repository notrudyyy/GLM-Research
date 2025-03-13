import os
from tqdm import tqdm
from new_pipeline.encoders.graph_encoder import GraphLinearEncoder
from new_pipeline.encoders.text_encoder import TextEncoder
from new_pipeline.gnn import (
    load_gat_classification,
    train_gat_classification,
)
from .trainer import Trainer


class BasicTrainer(Trainer):
    def __init__(self, dataset, llm_name, device, args):
        super().__init__(dataset, llm_name, device, args)

    def train_gnn(self):
        train_gat_classification(
            seed=self.args.seed,
            dataset=self.dataset,
            in_dim=self.dataset["input_data"].x.shape[1],
            h_dim=self.args.gnn_h_dim,
            out_dim=len(self.dataset["input_data"].y.unique()),
            n_epochs=self.args.n_gnn_epochs,
            lr=self.args.gnn_lr,
            n_heads=self.args.n_heads,
            gpu=self.args.gpu,
            models_root=self.args.models_root,
        )

    def prepare_modality_encoders(self):
        self.graph_linear_encoder = GraphLinearEncoder(
            llm_model=self.llm_model,
            llm_tokenizer=self.llm_tokenizer,
            gnn_model=load_gat_classification(
                seed=self.args.seed,
                dataset=self.dataset,
                gpu=self.args.gpu,
                models_root=self.args.models_root,
            ),
            llm_hdim=self.llm_model.config.hidden_size,
            n_gnn_toks=self.args.n_gnn_toks,  # for base, we only project to 1 token (for now)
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

        self.graph_linear_encoder.projector.to(self.device)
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
        optimizer = optim_fn(
            self.graph_linear_encoder.projector.parameters(), lr=self.args.llm_lr
        )

        projector_save_path = os.path.join(self.args.models_root, "projector/")
        if not os.path.exists(projector_save_path):
            os.makedirs(projector_save_path)

        best_val_accuracy = 0.0

        # set to train mode
        self.graph_linear_encoder.projector.train()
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
