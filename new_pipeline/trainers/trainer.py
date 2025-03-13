import os
from sklearn.metrics import accuracy_score
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
import json

from new_pipeline.prompt_modifiers import PromptModifier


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
        self.evaluator = self.dataset["evaluator"]
        
    def get_model_layer_names(self):
        layer_names = []

        # # GNN layers
        # for key in self.graph_linear_encoder.gnn_model.state_dict().keys():
        #     print(key)

        # Projector layers
        for name, _ in self.graph_linear_encoder.projector.named_modules():
            layer_names.append(f"projector.{name}")

        # LLM layers
        for name, _ in self.llm_model.named_modules():
            layer_names.append(f"llm_model.{name}")

        return layer_names

    def train_gnn(self):
        pass

    def prepare_modality_encoders(self):
        pass

    def save_model(self, path):
        torch.save(
            self.graph_linear_encoder.projector.state_dict(),
            os.path.join(
                path,
                f"{self.args.method}_projector_{self.dataset['dataset_name']}_seed_{self.args.seed}_{os.path.basename(self.llm_name)}_n_gnn_toks_{self.args.n_gnn_toks}.pth",
            ),
        )

    # @torch.compile
    def generate(self, inputs_embeds):
        # Cache the embedding layer outside the loop.
        embedding_layer = self.llm_model.get_input_embeddings()

        # First forward pass with full input embeddings.
        outputs = self.llm_model(
            inputs_embeds=inputs_embeds,
            past_key_values=None,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        next_token_logits = outputs.logits[:, -1, :]
        next_token_id = next_token_logits.argmax(dim=-1, keepdim=True)

        generated_tokens = [next_token_id]

        # For subsequent iterations, only process the newly generated token.
        current_token_embedding = embedding_layer(next_token_id)

        # Loop from 1 to max tokens.
        for _ in range(1, self.evaluator.max_class_toklen(self.llm_tokenizer)):
            outputs = self.llm_model(
                inputs_embeds=current_token_embedding,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values
            next_token_logits = outputs.logits[:, -1, :]
            next_token_id = next_token_logits.argmax(dim=-1, keepdim=True)
            generated_tokens.append(next_token_id)

            # Get embedding for next token.
            current_token_embedding = embedding_layer(next_token_id)

        # Concatenate generated token ids.
        generated_sequence = torch.cat(generated_tokens, dim=1)
        return generated_sequence

    def evaluate(self, dataloader, prompt_modifier: PromptModifier = None):
        all_preds = []
        all_gts = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                if prompt_modifier is not None:
                    prompt_modifier(batch)
                
                inputs_embeds = batch.inputs_embeds.to(self.device)
                outputs = self.generate(inputs_embeds)

                preds, gts = self.evaluator(batch, outputs, self.llm_tokenizer)
                all_preds.extend(preds)
                all_gts.extend(gts)
            
            output_dir = os.path.join(self.args.output_dir, "predictions")
            os.makedirs(output_dir, exist_ok=True)
            output_file = os.path.join(output_dir, "preds_gts.json")

            with open(output_file, "w") as f:
                json.dump({"preds": self.evaluator.preds, "gts": self.evaluator.gts}, f, indent=4)
            
        return accuracy_score(all_gts, all_preds)

    def train(self, train_loader, val_loader, optim_fn):
        pass
