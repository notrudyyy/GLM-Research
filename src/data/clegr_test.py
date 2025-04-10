import torch
from absl import app
from src.models.llm.llm_wrapper import LLM
from src.data.clegr import CLEGRFactsDataset, CLEGRReasoningDataset

def main(_):
    dataset = CLEGRFactsDataset(root="datasets")
    print("Dataset loaded successfully.")
    print(f"Number of samples: {len(dataset)}")
    print(f"First sample: {dataset[0]}")
    print(dataset[0].x)

    path = "/home/akshit.sinha/multimodal_explainability/datasets/clegr-facts/processed/data_list_embed.pt"

    data = torch.load(path, map_location="cpu", weights_only=False)

    print(data[1]['x_embed'].shape)

    dataset = CLEGRReasoningDataset(root="datasets")
    print("Dataset loaded successfully.")
    print(f"Number of samples: {len(dataset)}")
    print(f"First sample: {dataset[0]}")
    print(dataset[0].x)

    path = "/home/akshit.sinha/multimodal_explainability/datasets/clegr-reasoning/processed/data_list_embed.pt"

    data = torch.load(path, map_location="cpu", weights_only=False)

    print(data[1]['x_embed'].shape)

if __name__ == "__main__":
    app.run(main)