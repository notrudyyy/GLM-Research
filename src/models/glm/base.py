import os
import torch
from absl import logging
from src.modifiers import Modifier
from src.models.llm.llm_wrapper import LLM

class BaseGLM(torch.nn.Module):
    r"""
    Base class for all Graph Language Models (GLMs).

    Args:
        llm (LLM): The language model to use.
        gnn (torch.nn.Module): The graph neural network to use.
        use_lora (bool): Whether to use LORA or not.
        projector_out_channels (int): The number of output channels of the projector. Should equal the LLM embedding size.
        n_gnn_toks (int): The number of GNN tokens to use in the LLM prompt.
    """

    def __init__(
        self,
        llm: LLM,
        gnn: torch.nn.Module,
        projector_out_channels: int = 64,
        n_gnn_toks: int = 1,
    ) -> None:
        super().__init__()
        self.llm = llm
        self.llm_generator = self.llm.llm
        self.gnn = gnn
        self.n_gnn_toks = n_gnn_toks
        self.projector_out_channels = projector_out_channels
        self.projector = None
        self.llm_name = os.path.basename(llm.model_name)
        
    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  llm={self.llm},\n"
            f"  gnn={self.gnn},\n"
            f")"
        )

    def _in_house_generate(self, inputs_embeds, attention_mask, max_length):
        generated_sequence = self.llm_generator.embedded_generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_length,
            EOS_TOKEN_ID=self.EOS_TOKEN_ID,
            LLM_EOS_TOKEN_ID=self.LLM_EOS_TOKEN_ID,
        )
        logging.debug(f"Number of generated tokens: {generated_sequence.size(1)}")
        
        return generated_sequence

    def generate(self, inputs_embeds, attention_mask, max_length, **kwargs):
        # if "llama" in self.llm.model_name.lower():
        #     return self.llm_generator.generate(
        #         inputs_embeds=inputs_embeds,
        #         attention_mask=attention_mask,
        #         max_length=max_length,
        #         **kwargs,
        #     )
        # else:
        return self._in_house_generate(inputs_embeds.squeeze(0), attention_mask, max_length)

    def prepare_projector(self):
        r"""
        Prepares the projector for the GNN.
        This method should be implemented by subclasses.
        """
        raise NotImplementedError
    
    def load_projector(self, path):
        r"""
        Loads the projector from a file.
        """
        self.projector.load_state_dict(torch.load(path, weights_only=False))
        logging.info("Loaded projector from %s.", path)
        

    def encode_graph(self, data):
        r"""
        Encodes the graph into a single vector.
        
        Args:
            data (Batch): A torch_geometric Batch containing at least 'x', 'edge_index', and 'batch'.
            
        Returns:
            torch.Tensor: The encoded graph representation.
        """
        raise NotImplementedError

    def forward(self, data):
        r"""
        Forward pass of the model.

        Expected keys in the batch:
            - question: List[str]
            - x: torch.Tensor (node features)
            - edge_index: torch.Tensor
            - batch: torch.Tensor (node-to-graph mapping)
            - label: List[str]
            - node_id (optional): List[int]
            - context (optional): Dict[str, str]

        Args:
            data (Batch): A Batch object containing all necessary inputs.

        Returns:
            The model loss (or other training signal).
        """
        raise NotImplementedError

    def inference(self, data, max_out_tokens: int, graph_data = None, modifier: Modifier =None):
        r"""
        Inference pass of the model.

        Expected keys in the batch:
            - question: List[str]
            - x: torch.Tensor (node features)
            - edge_index: torch.Tensor
            - batch: torch.Tensor (node-to-graph mapping)
            - node_id (optional): List[int]
            - context (optional): Dict[str, str]

        Args:
            data (Batch): A Batch object containing the inference inputs.
            max_out_tokens (int): The maximum number of tokens to generate.

        Returns:
            The decoded output from the language model.
        """
        raise NotImplementedError
    
    def reset_parameters(self):
        if self.gnn is not None:
            if not any(p.is_meta for p in self.gnn.parameters()):
                self.gnn.reset_parameters()
        if not any(p.is_meta for p in self.projector.parameters()):
            self.projector.reset_parameters()
        if not any(p.is_meta for p in self.llm.parameters()):
            self.llm.reset_parameters()