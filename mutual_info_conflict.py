import random
import torch
import wandb
import lightning as pl
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from absl import app, flags, logging
from lightning.pytorch.loggers import WandbLogger

# Import project modules
from src.data.evaluators import get_evaluator, DatasetEvaluator
from src.models.glm.base import BaseGLM
from src.models import get_glm_lightning_module
from src.data import get_dataset
from src.utils import initialize_model

# Define command-line flags
FLAGS = flags.FLAGS

flags.DEFINE_string("method", "tea-glm", "Method to use for training.")
flags.DEFINE_string("root", "datasets", "Root directory for raw and processed data.")
flags.DEFINE_string("dataset", "pubmed", "The dataset to use.")
flags.DEFINE_integer("seed", 0, "The random seed.")
flags.DEFINE_integer("batch_size", 2, "Batch size for the training DataLoader.")
flags.DEFINE_float("lr", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("epochs", 30, "Number of epochs for training with Lightning.")
flags.DEFINE_integer(
    "manual_epochs", 5, "Number of epochs for manual training (if not using Lightning)."
)
flags.DEFINE_bool(
    "use_lightning", True, "Whether to use PyTorch Lightning for training."
)
flags.DEFINE_integer("num_workers", 10, "Number of worker processes for DataLoader.")
flags.DEFINE_float("train_ratio", 0.6, "Proportion of the dataset to use for training.")
flags.DEFINE_float(
    "val_ratio",
    0.2,
    "Proportion of the dataset to use for validation (test_ratio is computed as the remainder).",
)
flags.DEFINE_string(
    "accelerator",
    "gpu",
    "Accelerator type for PyTorch Lightning (e.g., 'gpu' or 'cpu').",
)
flags.DEFINE_string(
    "strategy",
    "ddp",
    "Training strategy (e.g., 'ddp', 'fsdp'). Currently, only 'ddp' is implemented.",
)
flags.DEFINE_integer("gnn_hidden_channels", 64, "Number of hidden channels in the GNN.")
flags.DEFINE_integer("gnn_num_layers", 2, "Number of layers in the GNN.")
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens to pass to the LLM.")
flags.DEFINE_string("llm_model_name", "phi-3.5", "Name of the LLM model to use.")
flags.DEFINE_string(
    "llm_params_file",
    "src/llm_params.json",
    "Path to JSON file containing LLM parameters mapping.",
)
flags.DEFINE_string(
    "logging_level", "INFO", "Logging level: DEBUG, INFO, WARNING, ERROR, or CRITICAL."
)
flags.DEFINE_string("save_dir", "models", "Directory to save the model checkpoints")

flags.DEFINE_integer(
    "samples_per_class", 50, "Number of samples per class for confusion."
)

# scheduler and gradient clipping flags
flags.DEFINE_integer("scheduler_step_size", 3, "Step size for StepLR scheduler.")
flags.DEFINE_float("scheduler_gamma", 0.1, "Decay factor for StepLR scheduler.")
flags.DEFINE_float("gradient_clip_val", 1.0, "Value for gradient clipping.")

flags.DEFINE_bool("use_wandb", True, "Whether to use Weights & Biases logging.")
flags.DEFINE_string("wandb_project", "graph-context-following", "W&B project name.")
flags.DEFINE_string("wandb_entity", None, "W&B entity (team or username).")
flags.DEFINE_string("wandb_mode", "online", "W&B mode: online, offline, or disabled.")
flags.DEFINE_integer("trial", 0, "Trial number for the experiment.")


# ----------- Dataset Class ----------------
class ConfusedDataset:
    def __init__(self, dataset, samples_per_class=35):
        self.dataset = dataset
        self.class_datasets = self._split_by_class()

        self._print_class_stats()
        self.samples_per_class = min(samples_per_class, self._min_support())

        self.datalist = []
        self._confuse_all_class_pairs()
        print(f"Confused dataset size: {len(self.datalist)}")

    def _min_support(self):
        # return the minimum number of samples in any class
        return min(len(data) for data in self.class_datasets.values())

    def _split_by_class(self):
        class_data = {}
        for data in self.dataset:
            label = data.label
            if label not in class_data:
                class_data[label] = []
            class_data[label].append(data)
        return class_data

    def _print_class_stats(self):
        for label, data in self.class_datasets.items():
            print(f"Class {label}: {len(data)} samples")

    def _confuse_all_class_pairs(self):
        for class_a in self.class_datasets:
            for class_b in self.class_datasets:
                if class_a != class_b:
                    self._confuse(class_a, class_b)

    def _confuse(self, class_a, class_b):
        class_a_data_list = self.class_datasets[class_a]
        class_b_data_list = self.class_datasets[class_b]

        if (
            len(class_a_data_list) < self.samples_per_class
            or len(class_b_data_list) < self.samples_per_class
        ):
            print(
                f"Skipping class pair ({class_a}, {class_b}) due to insufficient samples."
            )
            return

        sampled_class_a_data = random.sample(class_a_data_list, self.samples_per_class)
        sampled_class_b_data = random.sample(class_b_data_list, self.samples_per_class)

        for sample_a, sample_b in tqdm(
            zip(sampled_class_a_data, sampled_class_b_data),
            total=self.samples_per_class,
            desc=f"Confusing {class_a} with {class_b}",
        ):
            new_sample = Data(
                node_id=sample_a.node_id,
                context=sample_b.context,
                question=sample_b.question,
                graph_label=sample_a.label,
                context_label=sample_b.label,
            )
            self.datalist.append(new_sample)


# ----------- Inference ----------------
def run_inference(
    model: BaseGLM,
    test_loader,
    evaluator: DatasetEvaluator,
    num_samples: int = 5,
    graph_data=None,
):
    model.eval()
    graph_data = graph_data.to(model.llm.device) if graph_data else None
    results = []

    max_tok_len = evaluator.max_class_toklen(model.llm.tokenizer)

    with torch.no_grad():
        for batch in tqdm(test_loader):
            batch = batch.to(model.llm.device)
            out_seq = model.inference(
                batch, max_out_tokens=max_tok_len, graph_data=graph_data
            )

            results.append(
                {
                    "prediction": out_seq[0],
                    "graph_label": batch.graph_label[0],
                    "context_label": batch.context_label[0],
                }
            )

    total = len(results)
    graph_followed = sum(r["prediction"].startswith(r["graph_label"]) for r in results)
    context_followed = sum(
        r["prediction"].startswith(r["context_label"]) for r in results
    )
    neither = total - graph_followed - context_followed

    graph_pct = graph_followed / total
    context_pct = context_followed / total
    neither_pct = neither / total

    print(f"Followed graph label: {graph_pct*100:.2f}%")
    print(f"Followed context label: {context_pct*100:.2f}%")
    print(f"Followed neither: {neither_pct*100:.2f}%")

    return {
        "graph_pct": graph_pct,
        "text_pct": context_pct,
        "neither_pct": neither_pct,
    }


# ----------- Main ----------------
def main(argv):
    # Initialize wandb if enabled

    wandb_logger = None
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled":
        wandb_logger = WandbLogger(
            project=FLAGS.wandb_project,
            entity=FLAGS.wandb_entity,
            name=f"{FLAGS.method}_{FLAGS.dataset}_{FLAGS.llm_model_name}_seed_{FLAGS.seed}_trial_{FLAGS.trial}",
            config=FLAGS.flag_values_dict(),
            log_model=True,
            save_dir=FLAGS.save_dir,
            mode=FLAGS.wandb_mode,
        )

    dataset = get_dataset(FLAGS.dataset)(root=FLAGS.root)
    test_idx = dataset.split(seed=FLAGS.seed)["test"]
    test_dataset = dataset[test_idx]

    print(f"Test dataset size: {len(test_dataset)}")
    confused_dataset = ConfusedDataset(
        test_dataset, samples_per_class=FLAGS.samples_per_class
    )

    dataloader = DataLoader(
        confused_dataset.datalist,
        batch_size=1,
        shuffle=True,
        num_workers=0,
    )

    model = initialize_model(FLAGS.lr, dataset.graph_data)

    model = get_glm_lightning_module(FLAGS.method).load_from_checkpoint(
        f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt",
        model=model.model,
        lr=FLAGS.lr,
        graph_data=dataset.graph_data,
        scheduler_step_size=FLAGS.scheduler_step_size,
        scheduler_gamma=FLAGS.scheduler_gamma,
    )

    evaluator = get_evaluator(FLAGS.dataset)
    metrics = run_inference(
        model.model, dataloader, evaluator, graph_data=dataset.graph_data
    )

    # Finish wandb run if initialized
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled":
        # log
        wandb_logger.log_metrics(metrics)

        wandb.finish()


if __name__ == "__main__":
    app.run(main)
