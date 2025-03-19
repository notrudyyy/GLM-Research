from typing import Dict, List, Optional
import torch
from torch_geometric.nn.nlp.llm import BOS, LLM, MAX_NEW_TOKENS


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
        node_ids: Optional[List[int]] = None,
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
            node_ids (Optional[List[int]]): The node IDs to use for the prediction. Defaults to None to use all nodes.
            context (Optional[Dict[str, str]]): The context to use. Defaults to None.
        """

        raise NotImplementedError

    def inference(
        self,
        question: List[str],
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        node_ids: Optional[List[int]] = None,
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
            node_ids (Optional[List[int]]): The node IDs to use for the prediction. Defaults to None to use all nodes.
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
        gnn: torch.nn.Module,
        projector_out_channels: int,
        use_lora: bool = False,
        n_gnn_toks: int = 1,
    ) -> None:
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
        node_ids: Optional[List[int]] = None,
        context: Optional[Dict[str, str]] = None,
    ):
        x = self.encode_graph(x, edge_index, batch)
        # filter based on node_ids
        if node_ids:
            x = x[node_ids]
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
        node_ids=None,
        context=None,
        max_out_tokens=MAX_NEW_TOKENS,
    ):
        x = self.encode_graph(x, edge_index, batch)
        # filter based on node_ids
        if node_ids:
            x = x[node_ids]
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
            outputs = self.llm_generator.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_length=max_out_tokens,
                return_dict_in_generate=True,
            )

        return self.llm.tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True,
        )
