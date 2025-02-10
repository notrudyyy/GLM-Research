import torch
from .base import BaseExplainer
from absl import logging

class AttentionExplainer(BaseExplainer):
    r"""
    Class for explaining the predictions of a GLM model using attention mechanism.
    
    Args:
        model (GLM): The GLM model to explain.
        data (Data): The data object used to explain the prediction.
        target (int): The target class to explain.
        features (list): The features to explain.
        reduce (str): The reduction method to use. Default is "max".
    """
    def __init__(self, model, device, reduction="max"):
        super().__init__(model, device)
        self.reduce = reduction
        
        # Map string reductions to torch functions
        if isinstance(reduction, str):
            reduction_map = {
                'mean': torch.mean,
                'sum': torch.sum,
                'max': torch.max
            }
            if reduction not in reduction_map:
                raise ValueError(f"Unsupported reduction method: {reduction}. Choose from 'mean', 'sum', 'max', or provide a custom function.")
            self.reduction = reduction_map[reduction]
            self.is_max = reduction == 'max'  # Special handling for max
        elif callable(reduction):
            self.reduction = reduction
            self.is_max = False  # Assume custom functions behave like mean/sum unless specified
        else:
            raise TypeError("Reduction must be either a string ('mean', 'sum', 'max') or a callable function.")
        
    def _preprocess(self, llm_prompt, gnn_data, llm_tokenizer):
        temp = llm_prompt.split("<GNN>")
        gnn_data.x = gnn_data.x.float()
        gnn_data = gnn_data.to(self.device)
        prompt = temp[0] + "<GNN>" * (gnn_data.x.size(0)) + temp[1]
        llm_data = llm_tokenizer(prompt, return_tensors="pt").to(self.device)
        total_toks = len(llm_data["input_ids"].flatten())
        logging.info(f"Total tokens: {total_toks}")
        
        # get token id for gnn token
        gnn_token_id = llm_tokenizer("<GNN>", return_tensors="pt")["input_ids"].flatten()[0]

        # convert all text tokens to random token
        # logging.info(f"Using filler token: random")
        # random_token = llm_tokenizer("random", return_tensors="pt")["input_ids"].flatten()[0]
        # llm_data["input_ids"][llm_data["input_ids"] != gnn_token_id] = random_token
        # logging.debug(f"Random token: {llm_tokenizer.decode(random_token)}")
        # logging.debug(llm_data["input_ids"])
        
        # To print token number vs token
        gnn_tokens = []
        for tokid, token in enumerate(llm_data["input_ids"].flatten()):
            logging.debug(f"{tokid} : {llm_tokenizer.decode(token)}")
            if llm_tokenizer.decode(token) == "<GNN>":
                gnn_tokens.append(tokid)
        # get the min and max token ids
        gnn_tokens = (min(gnn_tokens), max(gnn_tokens))

        return llm_data, gnn_tokens
    
    def _aggregate(self, tensor: torch.Tensor, dims) -> torch.Tensor:
        """
        Aggregates the tensor based on the initialized reduction method and dimensions.

        Args:
            tensor (torch.Tensor): Any tensor.
            dims (List[int]): List of dimensions to aggregate over.

        Returns:
            torch.Tensor: Aggregated tensor of shape depending on reduction dimensions.
        """
        if self.is_max:
            # For max, apply reduction step-by-step as it returns (values, indices)
            aggregated = tensor
            for dim in sorted(dims):
                aggregated, _ = aggregated.max(dim=dim)
            return aggregated
        else:
            # For mean, sum, or custom functions
            return self.reduction(tensor, dim=dims)
    
    def _agg_over_heads(self, attentions):
        r"""
        Aggregate the attention scores received by each token, over all heads.
        
        Args:
            attentions (torch.Tensor): The attention scores of shape (1, num_heads, num_tokens_from, num_tokens_to).
            
        Returns:
            torch.Tensor: The aggregated attention scores of shape (num_tokens_to, ).
        """
        # remove batch dimension
        attentions = attentions.squeeze(0)
        
        # # mean over tokens_from
        # attentions = attentions.mean(dim=1)
        
        # aggregate over heads
        attentions = self._aggregate(attentions, [0, 1])
        
        return attentions
        

    def explain(self, gnn_data, llm_prompt, llm_tokenizer, llm_name):
        r"""
        Explain the prediction of the given instance using attention mechanism.
        
        Args:
            gnn_data (Data): The data object used to explain the prediction.
            llm_prompt (str): The prompt to use for the LLM.
            llm_tokenizer (AutoTokenizer): The tokenizer for the LLM.
            llm_name (str): The name of the LLM.
            
        Returns:
            torch.Tensor: The attention score for each token.
        """
        llm_data, gnn_tokens = self._preprocess(llm_prompt, gnn_data, llm_tokenizer)
        
        graph_start_token_idx = gnn_tokens[0]
        graph_end_token_idx = gnn_tokens[1]
        
        self.model.eval()
        attentions = self.model(gnn_data, llm_data, output_attentions=True).attentions
        
        layer_attentions = []
        for layer in attentions:
            logging.debug(f"Layer: {layer.shape}")
            # aggregate over heads
            layer = self._agg_over_heads(layer)
            logging.debug(f"Layer after aggregation: {layer.shape}")
            layer_attentions.append(layer)
        
        # aggregate over layers
        attentions = torch.stack(layer_attentions)
        attentions = self._aggregate(attentions, [0])
        
        logging.debug(f"Final attentions: {attentions.shape}")
        
        return attentions, graph_start_token_idx, graph_end_token_idx