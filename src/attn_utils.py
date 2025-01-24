import pandas as pd
import torch
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def plot_attention_per_token(attn_array, save_path, gnn_tokens):
    """
    Plot the attention received by each token in the input sequence
    
    Args:
        attn_array (numpy.ndarray): Attention histogram of shape (num_layers, num_tokens)
        save_path (str): Path to save the plot
        gnn_tokens (tuple): Min and max token ids of GNN tokens
    """
    
    # plot for each layer
    
    # create a dataframe for creating a boxplot
    data = {"Layer": [], "Attention": [], "Type": []}
    for i, attn in enumerate(attn_array):
        for j, val in enumerate(attn):
            data["Layer"].append(i + 1)
            data["Attention"].append(val)
            data["Type"].append("Graph" if gnn_tokens[0] <= j <= gnn_tokens[1] else "Text")
            
    df = pd.DataFrame(data)
    
    print(df.head())
    
    # create a boxplot
    plt.figure(figsize=(20, 10))
    sns.boxplot(x="Layer", y="Attention", hue="Type", data=df)
    plt.title("Attention statistics")
    plt.savefig(save_path + "_avg_stats.png")
    
    # create subplots with 4 rows and corresponding number of columns
    fig, axs = plt.subplots(4, len(attn_array) // 4, figsize=(20, 20))
    
    for i, attn in enumerate(attn_array): 
        # color gnn tokens differently and choose pretty colors
        labels = ["Graph" if gnn_tokens[0] < i < gnn_tokens[1] else "Text" for i in range(len(attn))]
        attn = np.concatenate([[0], attn, [0]])
        labels = ["Text"] + labels + ["Text"]
        
        # plot the attention
        sns.barplot(x=np.arange(len(attn)), y=attn, ax=axs[i % 4, i // 4], hue=labels, dodge=False)
        axs[i % 4, i // 4].set_title(f"Layer {i + 1}")

        # remove x ticks
        axs[i % 4, i // 4].set_xticks([])
        
        if i % 4 == 0:
            axs[i // 4, i % 4].set_ylabel("Attention")

    plt.tight_layout()
    plt.savefig(save_path)
        
def plot_multi_sample_stats(attn_array_list, gnn_tokens_list, save_path):
    """
    Plot the attention statistics over multiple samples
    
    Args:
        attn_array_list (list): List of attention histograms of shape (num_layers, num_tokens)
        gnn_tokens_list (list): List of tuples containing min and max token ids of GNN tokens
        save_path (str): Path to save the plot
    """ 

    # create a dataframe for creating a boxplot
    data = {"Layer": [], "Attention": [], "Type": []}
    for i, attn_array in enumerate(attn_array_list):
        for j, attn in enumerate(attn_array):
            for k, val in enumerate(attn):
                data["Layer"].append(j + 1)
                data["Attention"].append(val)
                data["Type"].append("Graph" if gnn_tokens_list[i][0] <= k <= gnn_tokens_list[i][1] else "Text")
                
    df = pd.DataFrame(data)
    
    print(df.head())
    
    # create a boxplot
    plt.figure(figsize=(20, 10))
    sns.boxplot(x="Layer", y="Attention", hue="Type", data=df)
    plt.title("Attention statistics")
    plt.savefig(save_path + "_avg_stats.png")

class AttentionUtils:
    def __init__(self, logging, FLAGS):
        self.logging = logging
        self.FLAGS = FLAGS
        
    def attention_histogram(self, attentions):
        """
        Calculate the attention received by each token averaged over all heads
        
        Args:
            attentions (torch.tensor): Attention matrix of shape (batch, num_heads, num_tokens, num_tokens)
        
        Returns:
            numpy.ndarray: Attention histogram of shape (num_tokens, )
        """
        
        # remove the batch dimension
        attentions = attentions.squeeze(0)
        
        # average over all heads
        attn_avg_over_heads = attentions.mean(dim=0)
        self.logging.debug(attn_avg_over_heads.shape)
        
        # average over all tokens
        attn_avg_over_tokens = attn_avg_over_heads.mean(dim=0)
        self.logging.debug(attn_avg_over_tokens.shape)
        
        return attn_avg_over_tokens.cpu().detach().numpy()
        

    def get_attention_matrix(self, model, gnn_data, llm_data):
        outputs = model(gnn_data, llm_data, return_attentions=True)
        return outputs.attentions

    def graph_to_text_attention(self, attentions, gnn_tokens):
        """
        Calculate the attention given TO text tokens BY graph tokens for a given layer

        Args:
            attentions (torch.tensor): Attention matrix of shape (num_heads, num_nodes, num_nodes)
            gnn_tokens (tuple): Min and max token ids of GNN tokens

        Returns:
            torch.tensor: Attention weights from GNN tokens to text tokens
        """
        
        self.logging.debug(f"Attention shape: {attentions.shape}")

        # remove the batch dimension
        attentions = attentions.squeeze(0)
        
        self.logging.debug(f"Attention shape after squeeze: {attentions.shape}")

        # text tokens are present at positions 0 to gnn_tokens[0] - 1 and gnn_tokens[1] + 1 to end

        # calc attention on first half of text tokens
        graph_to_text_1 = attentions[:, gnn_tokens[0] + 1 : gnn_tokens[1] + 1, : gnn_tokens[0]]
        
        # calc attention on second half of text tokens
        graph_to_text_2 = attentions[:, gnn_tokens[0] + 1 : gnn_tokens[1] + 1, gnn_tokens[1] + 1 :]
        
        # combine and average
        graph_to_text = torch.cat([graph_to_text_1, graph_to_text_2], dim=2)
        self.logging.info(f"Graph to text attention shape: {graph_to_text.shape}")
        # shape will be (num_heads, num_gnn_nodes, num_text_tokens)
        
        # average over all heads
        attn_avg_over_heads = graph_to_text.mean(dim=0)
        
        self.logging.debug(f"Graph to text attention shape after averaging over heads: {attn_avg_over_heads.shape}")
        
        # average over all graph tokens
        attn_avg_over_tokens = attn_avg_over_heads.mean(dim=0)
        
        self.logging.debug(f"Graph to text attention shape after averaging over tokens: {attn_avg_over_tokens.shape}")
        
        # get the final average attention weight by averaging over all text tokens
        self.logging.debug(attn_avg_over_tokens)
        attn_avg_over_text = attn_avg_over_tokens.mean()
        
        self.logging.debug(f"Final average attention weight: {attn_avg_over_text}")
        
        return attn_avg_over_text
        
        
        
        
    
    def text_to_graph_attention(self, attentions, gnn_tokens):
        """
        Calculate the attention given TO graph nodes BY text tokens

        Args:
            attentions (torch.tensor): Attention matrix
            gnn_tokens (tuple): Min and max token ids of GNN tokens

        Returns:
            torch.tensor: Attention weights from text tokens to GNN nodes
        """
        # remove the batch dimension
        attentions = attentions.squeeze(0)
        
        self.logging.debug(f"Attention shape after squeeze: {attentions.shape}")
        
        # text tokens are present at positions 0 to gnn_tokens[0] - 1 and gnn_tokens[1] + 1 to end

        # calc attention on first half of text tokens
        text_to_graph_1 = attentions[:, : gnn_tokens[0], gnn_tokens[0] : gnn_tokens[1] + 1]
        
        # calc attention on second half of text tokens
        text_to_graph_2 = attentions[:, gnn_tokens[1] + 1 :, gnn_tokens[0] : gnn_tokens[1] + 1]
        
        # combine and average
        text_to_graph = torch.cat([text_to_graph_1, text_to_graph_2], dim=1)
        self.logging.info(f"Text to graph attention shape: {text_to_graph.shape}")
        
        # shape will be (num_heads, num_text_tokens, num_gnn_nodes)
        
        # average over all heads
        attn_avg_over_heads = text_to_graph.mean(dim=0)
        
        # average over all text tokens
        attn_avg_over_tokens = attn_avg_over_heads.mean(dim=0)
        self.logging.debug(attn_avg_over_tokens)
        # get the final average attention weight by averaging over all GNN nodes
        attn_avg_over_gnn = attn_avg_over_tokens.mean()
        
        self.logging.debug(f"Final average attention weight: {attn_avg_over_gnn}")
        
        return attn_avg_over_gnn
    
    def get_gnn_attentions(self, gnn_model, gnn_data):
        out, attn_weights = gnn_model(gnn_data, return_attentions=True)
        pass

    def get_attention_statistics(
        self, model, gnn_data, llm_prompt, llm_tokenizer, device
    ):
        def preprocess():
            temp = llm_prompt.split("<GNN>")
            prompt = temp[0] + "<GNN>" * (gnn_data.x.size(0)) + temp[1]
            llm_data = llm_tokenizer(prompt, return_tensors="pt").to(device)
            total_toks = len(llm_data["input_ids"].flatten())
            self.logging.info(f"Total tokens: {total_toks}")
            # To print token number vs token
            gnn_tokens = []
            for tokid, token in enumerate(llm_data["input_ids"].flatten()):
                if self.FLAGS.print_token_data:
                    print(f"{tokid} : {llm_tokenizer.decode(token)}")
                if llm_tokenizer.decode(token) == "<GNN>":
                    gnn_tokens.append(tokid)
            # get the min and max token ids
            gnn_tokens = (min(gnn_tokens), max(gnn_tokens))

            return llm_data, gnn_tokens

        llm_data, gnn_tokens = preprocess()

        # Get the attention matrix
        attentions = self.get_attention_matrix(model, gnn_data, llm_data)
        
        num_layers = len(attentions)
        
        attn_array = []
        for i in range(num_layers):
            attn_array.append(self.attention_histogram(attentions[i]))
        attn_array = np.array(attn_array)
                    

        # plot_attention_per_token(attn_array, "attention_histogram.png", gnn_tokens)
        
        return attn_array, gnn_tokens
    
    def get_mean_attention_for_tokens(self, attn_array, token_list):
        """
        Calculate the mean attention received by a list of tokens

        Args:
            attn_array (numpy.ndarray): Attention histogram of shape (num_layers, num_tokens)
            token_list (list): List of token ids
            
        Returns:
            numpy.ndarray: Mean attention received by the tokens of shape (num_tokens, )
        """
        
        return attn_array[:, token_list].mean(axis=1)