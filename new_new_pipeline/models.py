from typing import Dict, List, Literal, Optional
import torch
import torch_geometric.nn.functional as F
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn import GATv2Conv
from torch_geometric.nn.nlp.llm import BOS, LLM, MAX_NEW_TOKENS
import pytorch_lightning as pl

class GNN(torch.nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        num_heads,
        task_level: Literal["node", "graph"],
        tok_per_node: bool,
    ):
        super(GNN, self).__init__()
        self.conv1 = GATv2Conv(input_dim, hidden_dim, heads=num_heads, edge_dim=3)
        self.conv2 = GATv2Conv(
            hidden_dim * num_heads, hidden_dim, heads=num_heads, edge_dim=3
        )
        self.conv3 = GATv2Conv(
            hidden_dim * num_heads, hidden_dim, heads=num_heads, edge_dim=3
        )
        self.fc = torch.nn.Linear(hidden_dim * num_heads, output_dim)
        self.task_level = task_level
        self.tok_per_node = tok_per_node
        self.hidden_channels = hidden_dim

    def forward(self, data, return_attentions=False):
        attention_weights = []
        if return_attentions:
            x, edge_index, edge_attr, batch = (
                data.x,
                data.edge_index,
                data.edge_attr,
                data.batch,
            )
            x, att = self.conv1(
                x, edge_index, edge_attr=edge_attr, return_attention_weights=True
            )
            attention_weights.append(att)
            x = F.gelu(x)
            x, att = self.conv2(
                x, edge_index, edge_attr=edge_attr, return_attention_weights=True
            )
            attention_weights.append(att)
            x = F.gelu(x)
            x, att = self.conv3(
                x, edge_index, edge_attr=edge_attr, return_attention_weights=True
            )
            attention_weights.append(att)
            x = F.gelu(x)
            if self.task_level == "graph":
                x = global_mean_pool(x, batch)

            return x, attention_weights

        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv2(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv3(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        if self.task_level == "graph":
            x = global_mean_pool(x, batch)
        x = self.fc(x)
        return x

    def hidden_state(self, data):
        """
        Returns the hidden states of the model, which is the output of the last GAT layer.
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv2(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        x = self.conv3(x, edge_index, edge_attr=data.edge_attr)
        x = F.gelu(x)
        if self.task_level == "graph" and not self.tok_per_node:
            x = global_mean_pool(x, batch)
        return x


class BaseGLM(torch.nn.Module):
    r"""
    Base class for all Graph Language Models (GLMs).

    Args:
        llm (LLM): The language model to use.
        gnn (torch.nn.Module): The graph neural network to use.
        use_lora (bool): Whether to use LORA or not.
        projector_out_channels (int): The number of output channels of the projector. Equal to the embedding size of the LLM.
        n_gnn_toks (int): The number of GNN tokens to use in the LLM prompt.
    """

    def __init__(
        self,
        llm: LLM,
        gnn: torch.nn.Module,
        use_lora: bool = False,
        projector_out_channels: int = 64,
        n_gnn_toks: int = 1,
    ) -> None:
        super().__init__()
        self.llm = llm
        self.word_embedding = self.llm.word_embedding
        self.llm_generator = llm.llm
        self.gnn = gnn
        self.use_lora = use_lora
        self.n_gnn_toks = n_gnn_toks
        self.projector_out_channels = projector_out_channels
        self.projector = None

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  llm={self.llm},\n"
            f"  gnn={self.gnn},\n"
            f")"
        )

    def _in_house_generate(self, inputs_embeds, attention_mask, max_length):
        # Cache the embedding layer outside the loop.
        embedding_layer = self.llm_generator.get_input_embeddings()

        # First forward pass with full input embeddings.
        outputs = self.llm_generator(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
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
        for _ in range(1, max_length):
            outputs = self.llm_generator(
                inputs_embeds=current_token_embedding,
                attention_mask=attention_mask,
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

    def generate(self, inputs_embeds, attention_mask, max_length, **kwargs):
        if "llama" in self.llm.model_name.lower():
            return self.llm_generator.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_length=max_length,
                **kwargs,
            )
        else:
            return self._in_house_generate(inputs_embeds, attention_mask, max_length)

    def prepare_projector(self):
        r"""
        Prepares the projector for the GNN.
        """

        raise NotImplementedError

    def prepare_prompt(
        self,
        question: List[str],
        context: Optional[Dict[str, str]] = None,
        graph_tokens: Optional[torch.Tensor] = None,
    ):
        r"""
        Prepares the prompt for the LLM.

        Args:
            question (List[str]): The question to answer.
            context (Optional[Dict[str, str]]): The context to use. Defaults to None.
            graph_tokens (Optional[torch.Tensor]): The graph tokens to use, shape (n_gnn_toks, projector_out_channels). Defaults to None.
        """

        raise NotImplementedError

    def encode_graph(self, x, edge_index, batch):
        r"""
        Encodes the graph into a single vector.

        Args:
            x (torch.Tensor): The node features.
            edge_index (torch.Tensor): The edge indices.
            batch (torch.Tensor): The batch vector.

        Returns:
            torch.Tensor: The encoded graph.
        """

        raise NotImplementedError

    def forward(
        self,
        question: List[str],
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        label: List[str],
        node_id: Optional[List[int]] = None,
        context: Optional[Dict[str, str]] = None,
    ):
        r"""
        Forward pass of the model.

        Args:
            question (List[str]): The question to answer.
            x (torch.Tensor): The node features.
            edge_index (torch.Tensor): The edge indices.
            batch (torch.Tensor): The batch vector.
            label (List[str]): The label to predict.
            node_id (Optional[List[int]]): The node IDs to use for the prediction. Defaults to None to use all nodes.
            context (Optional[Dict[str, str]]): The context to use. Defaults to None.
        """

        raise NotImplementedError

    def inference(
        self,
        question: List[str],
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        node_id: Optional[List[int]] = None,
        context: Optional[Dict[str, str]] = None,
        max_out_tokens: int = MAX_NEW_TOKENS,
    ):
        r"""
        Inference pass of the model.

        Args:
            question (List[str]): The question to answer.
            x (torch.Tensor): The node features.
            edge_index (torch.Tensor): The edge indices.
            batch (torch.Tensor): The batch vector.
            node_id (Optional[List[int]]): The node IDs to use for the prediction. Defaults to None to use all nodes.
            context (Optional[Dict[str, str]]): The context to use. Defaults to None.
            max_out_tokens (int): The maximum number of tokens to generate.
        """

        raise NotImplementedError


class GLMLite(BaseGLM):
    r"""
    A simple Graph Language Model (GLM) that uses a GNN to encode the graph.

    Args:
        llm (LLM): The language model to use.
        gnn (torch.nn.Module): The graph neural network to use.
        use_lora (bool): Whether to use LORA or not.
        projector_out_channels (int): The number of output channels of the projector.
        n_gnn_toks (int): The number of GNN tokens to use in the LLM prompt.
    """

    def __init__(
        self,
        llm: LLM,
        gnn_in_channels: int,
        gnn_hidden_channels: int,
        gnn_out_channels: int,
        gnn_num_layers: int,
        projector_out_channels: int,
        use_lora: bool = False,
        n_gnn_toks: int = 1,
    ) -> None:

        # create the gnn model. for GLMLite, we use a GAT
        gnn = GNN(
            input_dim=gnn_in_channels,
            hidden_dim=gnn_hidden_channels,
            output_dim=gnn_out_channels,
            num_heads=4,
            task_level="node",
            tok_per_node=False,
        )

        super().__init__(llm, gnn, use_lora, projector_out_channels, n_gnn_toks)

        self.prepare_projector()

    def prepare_projector(self):
        projector_in_channels = self.gnn.hidden_channels
        self.projector = torch.nn.Sequential(
            torch.nn.Linear(
                projector_in_channels, self.projector_out_channels * self.n_gnn_toks
            ),
            torch.nn.Unflatten(-1, (self.n_gnn_toks, self.projector_out_channels)),
        )

    def encode_graph(self, x, edge_index, batch):
        return self.gnn(x, edge_index, batch)

    def forward(
        self,
        question: List[str],
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        label: List[str],
        node_id: Optional[List[int]] = None,
        context: Optional[Dict[str, str]] = None,
    ):
        self.llm.eval()

        x = self.encode_graph(x, edge_index, batch)
        # filter based on node_id
        if node_id:
            x = x[node_id]
        x = self.projector(x)
        xs = x.split(1, dim=0)  # Split the tensor into n_gnn_toks tensors

        # convert context to text from dict
        con = ""
        if context:
            for key, value in context.items():
                con += key + ": " + value + "\n"

        # Handle questions without node features:
        batch_unique = batch.unique()
        batch_size = len(question)
        if len(batch_unique) < batch_size:
            xs = [xs[i] if i in batch_unique else None for i in range(batch_size)]

        (
            inputs_embeds,
            attention_mask,
            label_input_ids,
        ) = self.llm._get_embeds(question, con, xs, label)

        with self.llm.autocast_context:
            outputs = self.llm_generator(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=label_input_ids,
            )

        return outputs.loss

    def inference(
        self,
        question,
        x,
        edge_index,
        batch,
        node_id=None,
        context=None,
        max_out_tokens=MAX_NEW_TOKENS,
    ):
        self.llm.eval()

        x = self.encode_graph(x, edge_index, batch)
        # filter based on node_id
        if node_id:
            x = x[node_id]
        x = self.projector(x)
        xs = x.split(1, dim=0)

        # convert context to text from dict
        con = ""
        if context:
            for key, value in context.items():
                con += key + ": " + value + "\n"

        # Handle questions without node features:
        batch_unique = batch.unique()
        batch_size = len(question)
        if len(batch_unique) < batch_size:
            xs = [xs[i] if i in batch_unique else None for i in range(batch_size)]

        (
            inputs_embeds,
            attention_mask,
        ) = self.llm._get_embeds(question, con, xs)

        with self.llm.autocast_context:
            outputs = self.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_length=max_out_tokens,
                return_dict_in_generate=True,
            )

        return self.llm.tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True,
        )

class GLMLiteLightningModule(pl.LightningModule):
    def __init__(self, model, lr=1e-3):
        super().__init__()
        self.model = model
        self.lr = lr

    def forward(self, batch):
        node_id = None
        if "node_id" in batch:
            node_id = batch.node_id
        context = None
        if "context" in batch:
            context = batch.context
        return self.model(batch.question, batch.x, batch.edge_index, batch.batch, batch.label, node_id, context)

    def training_step(self, batch, batch_idx):
        loss = self(batch)
        self.log("train_loss", loss)
        return loss

    def configure_optimizers(self):
        # Only parameters with requires_grad=True will be optimized.
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.lr
        )
        return optimizer