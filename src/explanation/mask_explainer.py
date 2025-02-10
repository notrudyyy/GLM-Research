import torch
import torch.nn.functional as F

from .base import BaseExplainer

class PerturbationMaskingExplainer(BaseExplainer):
    r"""
    Perturbation-based masking explainer for GLMs. Given an input instance,
    the explainer learns a soft mask over the input tokens that minimizes
    the KL divergence between the original model prediction and the perturbed
    model prediction (where token embeddings are scaled by the mask). A sparsity
    penalty is added to encourage using as few tokens as possible.
    
    During training, the mask is soft (via a sigmoid activation), and at the end
    a hard mask is produced by thresholding at 0.5.
    
    Args:
        model (GLM): The GLM model to explain.
        device (torch.device): The device to run computations on.
        lr (float): Learning rate for mask optimization.
        num_steps (int): Number of gradient descent steps.
        sparsity_coef (float): Coefficient for the sparsity regularizer.
    """
    def __init__(self, model, device, lr=0.1, num_steps=100, sparsity_coef=0.01):
        super(PerturbationMaskingExplainer, self).__init__(model, device)
        self.lr = lr
        self.num_steps = num_steps
        self.sparsity_coef = sparsity_coef

    def explain(self, instance):
        """
        Learn a mask over the input tokens that minimizes the difference in
        prediction probabilities (measured via KL divergence) between the original
        instance and the masked instance, while also encouraging sparsity.
        
        The instance is expected to be a dictionary with at least the keys:
            - "input_ids": Tensor of token ids.
            - "attention_mask": Tensor of attention mask.
            - Optionally, "gnn_data": data for the GLM's GNN branch.
        
        Returns:
            final_mask (torch.Tensor): A tensor (of the same shape as input_ids)
              containing 0s and 1s indicating the selected tokens.
        """
        # Ensure model is in evaluation mode and on the proper device.
        self.model.eval()
        input_ids = instance["input_ids"].to(self.device)
        attention_mask = instance["attention_mask"].to(self.device)
        
        # We assume instance may contain additional info (e.g., "gnn_data")
        gnn_data = instance.get("gnn_data", None)
        
        # Compute original output distribution (we compare only the last token predictions)
        with torch.no_grad():
            original_output = self.model.forward(gnn_data, instance)
            # Assume output contains 'logits': (batch_size, seq_len, vocab_size)
            orig_logits = original_output.logits
            batch_size = orig_logits.size(0)
            # Use the last valid token (using attention_mask)
            last_token_indices = attention_mask.sum(dim=1) - 1
            orig_logits_last = orig_logits[torch.arange(batch_size), last_token_indices]
            orig_probs_last = F.softmax(orig_logits_last, dim=-1)
        
        # Initialize mask parameters (one per token) with shape (batch_size, seq_len)
        # We initialize with zeros so that sigmoid(0) = 0.5, a neutral starting point.
        mask_param = torch.zeros_like(input_ids, dtype=torch.float, requires_grad=True).to(self.device)
        optimizer = torch.optim.Adam([mask_param], lr=self.lr)

        # Run gradient descent to learn the mask.
        for step in range(self.num_steps):
            optimizer.zero_grad()
            # Compute the soft mask via a sigmoid (values in (0, 1)).
            mask = torch.sigmoid(mask_param)  # shape: (batch_size, seq_len)

            # Retrieve original embeddings for the input tokens.
            embeddings = self.model.embedding(input_ids)  # shape: (batch_size, seq_len, emb_dim)
            # Multiply token embeddings by their corresponding mask values.
            masked_embeddings = embeddings * mask.unsqueeze(-1)

            # Prepare a new dictionary for the LLM data.
            llm_data = dict(instance)  # shallow copy to avoid modifying original instance
            llm_data["inputs_embeds"] = masked_embeddings
            # Remove input_ids so that the model uses inputs_embeds instead.
            if "input_ids" in llm_data:
                del llm_data["input_ids"]

            # Forward pass with the masked embeddings.
            perturbed_output = self.model.forward(gnn_data, llm_data)
            pert_logits = perturbed_output.logits
            pert_logits_last = pert_logits[torch.arange(batch_size), last_token_indices]
            
            # Compute the KL divergence between original and perturbed predictions.
            # Note: F.kl_div expects log-probabilities for input, so we use log_softmax.
            pert_log_probs = F.log_softmax(pert_logits_last, dim=-1)
            kl_loss = F.kl_div(pert_log_probs, orig_probs_last, reduction="batchmean")
            
            # Sparsity loss: encourage the mask values to be small.
            # We use the mean value over tokens (can also use sum divided by token count).
            sparsity_loss = mask.mean()
            
            # Total loss: prediction fidelity plus sparsity penalty.
            loss = kl_loss + self.sparsity_coef * sparsity_loss
            loss.backward()
            optimizer.step()

        # After optimization, threshold the mask at 0.5 to get a binary (hard) mask.
        with torch.no_grad():
            final_mask = (torch.sigmoid(mask_param) > 0.5).float()
        return final_mask
