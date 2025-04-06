from absl import app
from src.models.llm.llm_wrapper import LLM
from src.data.clegr import CLEGRFactsDataset

def main(_):
    llm = LLM(
        model_name="microsoft/Phi-3.5-mini-instruct",
        num_params=2,
    )
    dataset = CLEGRFactsDataset(root="datasets", preprocessor_llm=llm)
    print("Dataset loaded successfully.")
    print(f"Number of samples: {len(dataset)}")
    print(f"First sample: {dataset[0]}")
    print(dataset[0].x)

if __name__ == "__main__":
    app.run(main)