import json
import torch
from absl import logging, flags
import lightning as pl


# Import project modules
from src.data import get_datamodule
from src.data.evaluators.evaluator import DatasetEvaluator
from src.models.glm.base import BaseGLM
from src.models import GenericModel

FLAGS = flags.FLAGS

llm_name_map = json.load(open("src/llm_name_map.json", "r"))


### DATASET UTILITIES ###
def load_dataset(root: str, seed: int) -> pl.LightningDataModule:
    """Loads and verifies the dataset.

    Args:
        root (str): Root directory for the dataset.

    Returns:
        CoraDataset: The loaded dataset.

    Raises:
        AssertionError: If processing fails.
    """
    dataset_name = dataset if dataset else FLAGS.dataset
    try:
        dataset = get_datamodule(
            dataset_name=FLAGS.dataset,
            root=root,
            seed=seed,
            batch_size=FLAGS.batch_size,
            num_workers=FLAGS.num_workers,
            force_reload=FLAGS.force_reload,
        )
    except AssertionError as error:
        logging.error("Error during processing: %s", error)
        raise

    logging.info("Dataset processing successful.")
    return dataset

############ MODEL UTILITIES ###########


def initialize_model(lr: float) -> pl.LightningModule:
    """Initializes the model and Lightning module.

    Args:
        lr (float): Learning rate for training.

    Returns:
        pl.LightningModule: The initialized Lightning module.

    Raises:
        ValueError: If the LLM model name is not found in the parameters dictionary.
    """
    model = GenericModel(
        model_name=FLAGS.method,
        lr=lr,
        llm_kwargs=dict(
            model_name=llm_name_map[FLAGS.llm_model_name],
            use_lora=FLAGS.use_lora
        ),
        glm_kwargs=dict(
            n_gnn_toks=FLAGS.n_gnn_toks,
            pretrain_path=f"{FLAGS.save_dir}/{FLAGS.method}/pretrain_{FLAGS.dataset}_seed_{FLAGS.seed}",
        ),
    )

    logging.info("Model initialized successfully.")

    # print all parameters that are being trained
    print("Parameters being trained:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name)

    # check if the model subclasses lightning module correctly
    assert isinstance(
        model, pl.LightningModule
    ), f"Model does not subclass LightningModule: {type(model).__name__}"

    # print("Model's state_dict:")
    # for param_tensor in model.state_dict():
    #     print(param_tensor, "\t", model.state_dict()[param_tensor].size(), "\t", type(model.state_dict()[param_tensor]).__name__)
    # raise NotImplementedError

    logging.info("Model initialized and LLM parameters frozen.")
    return model


def run_inference(
    model: BaseGLM, test_loader, evaluator: DatasetEvaluator, num_samples: int = 5
):
    model.eval()
    results = []
    count = 0

    # Obtain maximum token length using evaluator utility.
    # (Assuming evaluator.max_class_toklen accepts a tokenizer and returns the max token length.)
    max_tok_len = evaluator.max_class_toklen(model.llm.tokenizer)

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(model.llm.device)
            # Use model.inference to generate outputs.
            out_seq = model.inference(batch, max_out_tokens=max_tok_len)
            # Here, assuming that batch.label exists and that out_seq is a list or tensor of outputs.
            # You might need to adjust if the data structure differs.
            label = batch.label if hasattr(batch, "label") else "N/A"

            # Append the results in JSON-friendly format.
            results.append(
                {
                    "question": batch.question[0],
                    "label": batch.label[0],
                    "context": batch.context[0],
                    "prediction": out_seq[0],
                    "ground_truth": label[0],
                }
            )
            count += 1
            if count >= num_samples:
                break

    # Print the results in JSON format.
    print(json.dumps(results, indent=2))