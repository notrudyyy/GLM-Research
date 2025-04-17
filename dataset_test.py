import torch
from absl import app
from src.models.llm.llm_wrapper import LLM
from src.data.clegr import CLEGRFactsDataset, CLEGRReasoningDataset
from src.data.computers import ComputersDataset
from src.data.history import HistoryDataset
from src.data.photo import PhotoDataset
from src.data.collators import CLEGRNodeDataLoaderCollator
# from torch_geometric.loader import DataLoader
from torch.utils.data import DataLoader

def main(_):
    # llm = LLM(
    #     model_name="microsoft/Phi-3.5-mini-instruct",
    #     num_params=2,
    # )
    dataset = PhotoDataset(root="datasets", force_reload=True)
    print("Dataset loaded successfully.")
    print(f"Number of samples: {len(dataset)}")
    print(f"First sample: {dataset[0]}")
    print(dataset[0].x)
    # dataset = CLEGRFactsDataset(root="datasets")
    # print("Dataset loaded successfully.")
    # print(f"Number of samples: {len(dataset)}")
    # print(f"First sample: {dataset[0]}")
    

    # dataset.edge_text_embed(dataset[0].edge_attr)

    # tr_idx, _, _ = dataset.split(0)

    # train_loader = DataLoader(
    #     dataset,
    #     batch_size=2,
    #     shuffle=True,
    #     collate_fn=CLEGRNodeDataLoaderCollator(preprocessor_llm=llm),
    #     num_workers=10,
    # )

    # for batch in train_loader:
    #     print(batch)
    #     break


    # path = "/home/akshit.sinha/multimodal_explainability/datasets/clegr-facts/processed/data_list_embed.pt"

    # data = torch.load(path, map_location="cpu")

    # print(data[2]['x'].shape)

if __name__ == "__main__":
    app.run(main)