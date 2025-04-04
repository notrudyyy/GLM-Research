

from src.data.clegr import CLEGRDataset


if __name__ == "__main__":
    dataset = CLEGRDataset(root="datasets")
    print("Dataset loaded successfully.")
    print(f"Number of samples: {len(dataset)}")
    print(f"First sample: {dataset[0]}")