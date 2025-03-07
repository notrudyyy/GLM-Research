import re
import torch
import random
import dataclasses

from transformers import AutoTokenizer
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from .encoders.modality_encoder import ModalityEncoder

@dataclasses.dataclass
class LLMData:
    inputs_ids: torch.Tensor = None
    inputs_embeds: torch.Tensor = None
    labels_tensor: torch.Tensor = None
    token_modalities: torch.Tensor = None
    modality_ids: dict[str, int] = None
    attention_mask: torch.Tensor = None

class LLMDataLoader:
    def __init__(
        self,
        *,
        # Provide exactly one of the following:
        input_data: Data = None,
        input_dataloader: DataLoader = None,
        # When using input_data, node_mask must also be provided.
        node_mask: torch.Tensor = None,
        instances_features: dict[int, dict],
        get_template,
        modality_encoders: dict[str, ModalityEncoder],
        batch_size: int,
        llm_tokenizer: AutoTokenizer,
        train: bool,
        shuffle: bool,
        drop_last: bool,
    ):
        if (input_data is None and input_dataloader is None) or (input_data is not None and input_dataloader is not None):
            raise ValueError("Provide exactly one of input_data or input_dataloader.")
        if input_data is not None and node_mask is None:
            raise ValueError("When using input_data, node_mask must be provided.")

        self.input_data = input_data
        self.input_dataloader = input_dataloader
        self.node_mask = node_mask  # expected to be either a boolean mask or a list of instance indices
        self.instances_features = instances_features
        self.get_template = get_template
        self.modality_encoders = modality_encoders
        self.batch_size = batch_size
        self.llm_tokenizer = llm_tokenizer
        self.train = train
        self.shuffle = shuffle
        self.drop_last = drop_last

        if self.input_data is not None:
            if isinstance(self.node_mask, (list, tuple)):
                self.indices = list(self.node_mask)
            else:
                self.indices = torch.nonzero(self.node_mask, as_tuple=False).view(-1).tolist()
        else:
            self.indices = None

        # Chat template setup
        if not hasattr(self.llm_tokenizer, "chat_template") or not self.llm_tokenizer.chat_template:
            print("Tokenizer does not have a chat template. Assuming base model and setting chat template to empty.")
            self.llm_tokenizer.chat_template = "{% for message in messages %}{{ message['content'] }}{% endfor %}"

        placeholder_msg = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "{optim_str}"}
        ]

        template = self.llm_tokenizer.apply_chat_template(placeholder_msg, tokenize=False, add_generation_prompt=True)
        before_str, after_str = template.split("{optim_str}")

        # Obtain tokens and embeddings for the before and after parts using the text modality encoder.
        before_out = {"text": before_str}
        self.modality_encoders["text"](before_out)
        
        after_out = {"text": after_str}
        self.modality_encoders["text"](after_out)
        
        self.chat_before_ids = before_out["text"]["tokens"]
        self.chat_before_embeds = before_out["text"]["embeddings"].detach()
        self.chat_after_ids = after_out["text"]["tokens"]
        self.chat_after_embeds = after_out["text"]["embeddings"].detach()

        # Compute the pad token id and embedding once using the text modality encoder.
        pad_result = {"text": self.llm_tokenizer.pad_token}
        self.modality_encoders["text"](pad_result)
        self.pad_token_id = pad_result["text"]["tokens"][0]
        self.pad_embedding = pad_result["text"]["embeddings"].detach()
    
    def __len__(self):
        if self.input_data is not None:
            return len(list(range(0, len(self.indices), self.batch_size)))
        else:
            return len(self.input_dataloader)

    def __iter__(self):
        if self.input_data is not None:
            indices = self.indices.copy()
            if self.shuffle:
                random.shuffle(indices)
            for i in range(0, len(indices), self.batch_size):
                batch_indices = indices[i : i + self.batch_size]
                if self.drop_last and len(batch_indices) < self.batch_size:
                    continue
                yield self.process_batch(batch_indices, graph_data=self.input_data)
        else:
            batch_accum = []
            for instance in self.input_dataloader:
                batch_accum.append(instance)
                if len(batch_accum) == self.batch_size:
                    yield self.process_batch_dataloader(batch_accum)
                    batch_accum = []
            if batch_accum and not self.drop_last:
                yield self.process_batch_dataloader(batch_accum)

    def process_batch(self, batch_instance_ids, graph_data=None) -> LLMData:
        """
        Process a batch of instances.
        For each instance:
          - Generate the prompt template via get_template using instance_id.
          - For each modality, call its encoder. If the modality is "graph", pass graph_data as a named parameter.
          - Split the template into segments (plain text vs. placeholders) and obtain tokens/embeddings.
          - Process the answer text.
          - Merge tokens and embeddings in order.
          - Prepend and append the chat template tokens/embeddings.
          - Pad the batch appropriately.
        """
        batch_inputs_ids = []
        batch_inputs_embeds = []
        batch_labels = []
        batch_token_modalities = []
        
        # Create modality_ids mapping - dynamically assign IDs to modalities
        modalities = list(self.modality_encoders.keys()) + ["task", "answer"]
        # If chat tokens are available, add new modalities for them
        if self.chat_before_ids is not None:
            modalities += ["chat_before", "chat_after"]
        modality_ids = {modality: idx for idx, modality in enumerate(modalities)}

        for idx, instance_id in enumerate(batch_instance_ids):
            template = self.get_template(instance_id=instance_id, instances_features=self.instances_features, llm_tokenizer=self.llm_tokenizer)
            
            for modality, mod_dict in template["modalities"].items():
                if modality == "graph":
                    self.modality_encoders[modality](
                        mod_dict, 
                        instance_id=instance_id, 
                        graph_data=graph_data if not isinstance(graph_data, list) else graph_data[idx]
                    )
                else:
                    self.modality_encoders[modality](mod_dict)
            
            pattern = r"(\{[^}]+\})"
            segments = re.split(pattern, template["template"])
            merged_tokens = []
            merged_embeddings_list = []
            token_modalities = []

            for segment in segments:
                if re.fullmatch(pattern, segment):
                    key = segment.strip("{}")
                    found = False
                    for modality, mod_dict in template["modalities"].items():
                        if key in mod_dict:
                            segment_tokens = mod_dict[key]["tokens"]
                            merged_tokens.extend(segment_tokens)
                            merged_embeddings_list.append(mod_dict[key]["embeddings"])
                            # Add modality ID for each token in this segment.
                            token_modalities.extend([modality_ids[modality]] * len(segment_tokens))
                            found = True
                            break
                    if not found:
                        raise ValueError(f"Placeholder {segment} not found in any modality dictionaries.")
                else:
                    text_out = {"text": segment}
                    self.modality_encoders["text"](text_out)
                    segment_tokens = text_out["text"]["tokens"]
                    merged_tokens.extend(segment_tokens)
                    merged_embeddings_list.append(text_out["text"]["embeddings"])
                    # Add "task" modality ID for each token in this general text segment.
                    token_modalities.extend([modality_ids["task"]] * len(segment_tokens))

            answer_text = template["answer"]
            answer_out = {"text": answer_text}
            self.modality_encoders["text"](answer_out)
            if self.train:
                answer_tokens = answer_out["text"]["tokens"]
                merged_tokens.extend(answer_tokens)
                merged_embeddings_list.append(answer_out["text"]["embeddings"])
                prompt_length = len(merged_tokens) - len(answer_tokens)
                labels = [-100] * prompt_length + answer_tokens
                # Add answer modality ID for answer tokens.
                token_modalities.extend([modality_ids["answer"]] * len(answer_tokens))
            else:
                labels = answer_out["text"]["tokens"]
                del answer_out["text"]["embeddings"]

            # Prepend and append chat template tokens/embeddings
            if self.chat_before_ids is not None:
                merged_tokens = self.chat_before_ids + merged_tokens + self.chat_after_ids
                if self.train:
                    labels = [-100] * len(self.chat_before_ids) + labels + [-100] * len(self.chat_after_ids)
                else:
                    labels = [self.pad_token_id] * len(self.chat_before_ids) + labels + [self.pad_token_id] * len(self.chat_after_ids)
                merged_embeddings_list = [self.chat_before_embeds] + merged_embeddings_list + [self.chat_after_embeds]
                token_modalities = ([modality_ids["chat_before"]] * len(self.chat_before_ids)) + token_modalities + ([modality_ids["chat_after"]] * len(self.chat_after_ids))

            batch_inputs_ids.append(merged_tokens)
            instance_embeds = torch.cat(merged_embeddings_list, dim=0)
            batch_inputs_embeds.append(instance_embeds)
            batch_labels.append(labels)
            batch_token_modalities.append(token_modalities)

        max_len = max(len(ids) for ids in batch_inputs_ids)

        padded_ids = []
        padded_embeds = []
        padded_labels = []
        padded_token_modalities = []

        for ids, embeds, labels, token_mods in zip(batch_inputs_ids, batch_inputs_embeds, batch_labels, batch_token_modalities):
            pad_length = max_len - len(ids)
            if self.train:
                padded_ids.append(ids + [self.pad_token_id] * pad_length)
                pad_embeds = self.pad_embedding.repeat(pad_length, 1)
                padded_embeds.append(torch.cat([embeds, pad_embeds], dim=0))
                padded_labels.append(labels + [-100] * pad_length)
                # Use -1 as the modality ID for padding tokens
                padded_token_modalities.append(token_mods + [-1] * pad_length)
            else:
                padded_ids.append([self.pad_token_id] * pad_length + ids)
                pad_embeds = self.pad_embedding.repeat(pad_length, 1)
                padded_embeds.append(torch.cat([pad_embeds, embeds], dim=0))
                # Pad with pad_token_id during inference to allow decoding
                padded_labels.append([self.pad_token_id] * pad_length + labels)
                # Use -1 as the modality ID for padding tokens
                padded_token_modalities.append([-1] * pad_length + token_mods)

        inputs_ids = torch.tensor(padded_ids)
        inputs_embeds = torch.stack(padded_embeds)
        labels_tensor = torch.tensor(padded_labels)
        token_modalities_tensor = torch.tensor(padded_token_modalities)

        return LLMData(
            inputs_ids=inputs_ids, 
            inputs_embeds=inputs_embeds, 
            labels_tensor=labels_tensor,
            token_modalities=token_modalities_tensor,
            modality_ids=modality_ids,
            attention_mask=(inputs_ids != self.pad_token_id)
        )

    def process_batch_dataloader(self, batch_accum):
        """
        Process a batch from the input_dataloader.
        Assumes each instance has an attribute 'id' used as the instance identifier.
        The graph_data here is the batch of instances.
        """
        batch_ids = []
        for instance in batch_accum:
            batch_ids.append(instance.id)
        return self.process_batch(batch_ids, graph_data=batch_accum)

def get_llm_dataloaders(
    modality_encoders: dict[str, ModalityEncoder],
    dataset: dict,
    batch_size: int,
    llm_tokenizer: AutoTokenizer,
    shuffle: bool = True,
    drop_last: bool = False,
) -> tuple[LLMDataLoader, LLMDataLoader, LLMDataLoader]:
    # Exactly one of input_data or input_dataloaders must be provided.
    input_data = dataset.get("input_data", None)
    input_dataloaders = dataset.get("input_dataloaders", None)
    if (input_data is None and input_dataloaders is None) or (input_data is not None and input_dataloaders is not None):
        raise ValueError("Provide exactly one of input_data or input_dataloaders in the dataset.")

    if input_data is not None:
        train_loader = LLMDataLoader(
            input_data=input_data,
            node_mask=input_data.train_mask,
            instances_features=dataset["instances_features"],
            get_template=dataset["get_template"],
            modality_encoders=modality_encoders,
            batch_size=batch_size,
            llm_tokenizer=llm_tokenizer,
            train=True,
            shuffle=shuffle,
            drop_last=drop_last,
        )
        val_loader = LLMDataLoader(
            input_data=input_data,
            node_mask=input_data.val_mask,
            instances_features=dataset["instances_features"],
            get_template=dataset["get_template"],
            modality_encoders=modality_encoders,
            batch_size=1,
            llm_tokenizer=llm_tokenizer,
            train=False,
            shuffle=False,
            drop_last=drop_last,
        )
        test_loader = LLMDataLoader(
            input_data=input_data,
            node_mask=input_data.test_mask,
            instances_features=dataset["instances_features"],
            get_template=dataset["get_template"],
            modality_encoders=modality_encoders,
            batch_size=1,
            llm_tokenizer=llm_tokenizer,
            train=False,
            shuffle=False,
            drop_last=drop_last,
        )
    else:
        # In this mode, dataset["input_dataloaders"] is a tuple: (train_loader, val_loader, test_loader)
        train_loader = LLMDataLoader(
            input_dataloader=input_dataloaders[0],
            instances_features=dataset["instances_features"],
            get_template=dataset["get_template"],
            modality_encoders=modality_encoders,
            batch_size=batch_size,
            llm_tokenizer=llm_tokenizer,
            train=True,
            shuffle=shuffle,
            drop_last=drop_last,
        )
        val_loader = LLMDataLoader(
            input_dataloader=input_dataloaders[1],
            instances_features=dataset["instances_features"],
            get_template=dataset["get_template"],
            modality_encoders=modality_encoders,
            batch_size=1,
            llm_tokenizer=llm_tokenizer,
            train=False,
            shuffle=False,
            drop_last=drop_last,
        )
        test_loader = LLMDataLoader(
            input_dataloader=input_dataloaders[2],
            instances_features=dataset["instances_features"],
            get_template=dataset["get_template"],
            modality_encoders=modality_encoders,
            batch_size=1,
            llm_tokenizer=llm_tokenizer,
            train=False,
            shuffle=False,
            drop_last=drop_last,
        )

    return (train_loader, val_loader, test_loader)