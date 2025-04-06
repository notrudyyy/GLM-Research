from absl import app
from src.data.clegr import CLEGRFactsDataset

def main(_):
    dataset = CLEGRFactsDataset(root="datasets")
    print("Dataset loaded successfully.")
    print(f"Number of samples: {len(dataset)}")
    print(f"First sample: {dataset[0]}")

if __name__ == "__main__":
    app.run(main)