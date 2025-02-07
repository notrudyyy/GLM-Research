import torch


def aggregate_graph_and_text_attentions(attention_scores, graph_start_token_idx, graph_end_token_idx):
    """
    Aggregate the attention scores of the graph tokens and text tokens separately and return both.
    
    Args:
        attention (torch.Tensor): The attention scores of shape (num_tokens).
        graph_start_token_idx (int): The index of the start token of the GNN representation.
        graph_end_token_idx (int): The index of the end token of the GNN representation.
        
    Returns:
        Tuple[torch.Tensor, torch.Tensor]: The aggregated attention scores of the graph tokens and text tokens.
    """
    
    # aggregate the attention scores of the graph tokens
    graph_attention = attention_scores[graph_start_token_idx:graph_end_token_idx + 1]
    graph_attention = graph_attention.mean(dim=0)
    
    # aggregate the attention scores of the text tokens
    text_attention = torch.cat((attention_scores[:graph_start_token_idx], attention_scores[graph_end_token_idx + 1:]))
    text_attention = text_attention.mean(dim=0)
    
    return graph_attention.item(), text_attention.item()