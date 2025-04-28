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

# ----------- Command-line flags ----------------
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
flags.DEFINE_string(
    "llm_model_name", "phi-3.5", "Name of the LLM model to use."
)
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
    "pairs_per_class", None, "Number of samples per class for confusion."
)


flags.DEFINE_bool("use_wandb", True, "Whether to use Weights & Biases logging.")
flags.DEFINE_string("wandb_project", "graph-context-following", "W&B project name.")
flags.DEFINE_string("wandb_entity", None, "W&B entity (team or username).")
flags.DEFINE_string("wandb_mode", "online", "W&B mode: online, offline, or disabled.")
flags.DEFINE_integer("trial", 0, "Trial number for the experiment.")


# ----------- GraphTextMatchingDataset ----------------
class GraphTextMatchingDataset(torch.utils.data.Dataset):
    """
    Generates a balanced set of positive (match) and negative (mismatch) graph-text pairs.
    Returns torch_geometric.data.Data objects with attributes:
      - x, edge_index, etc. (from original graph)
      - context: the paired text
      - match_label: 1 for match, 0 for mismatch
      - prompt: task instruction
    """
    def __init__(self, dataset, pairs_per_class=None, seed=None):
        if seed is not None:
            random.seed(seed)

        # split data by class label
        self.class_data = {}
        for item in dataset:
            self.class_data.setdefault(item.label, []).append(item)

        # determine pairs_per_class
        if pairs_per_class is None:
            counts = [len(v) for v in self.class_data.values()]
            self.pairs_per_class = min(counts) * 2
            print(f"pairs_per_class not set, using smallest class size: {self.pairs_per_class}")
        else:
            self.pairs_per_class = pairs_per_class

        # build balanced pairs
        self.pairs = []
        labels = list(self.class_data.keys())
        for cls in labels:
            members = self.class_data[cls]
            if len(members) < self.pairs_per_class:
                print(f"Skipping class {cls}: need ≥{self.pairs_per_class}, found {len(members)}")
                continue

            anchors = random.sample(members, self.pairs_per_class)
            # positive
            for anchor in anchors:
                data = Data(
                    node_id=anchor.node_id,
                    context=anchor.context or anchor.question,
                    match_label=1,
                    question="Does this graph embedding correspond to the given text description? Answer yes or no."
                )
                self.pairs.append(data)
            # negative
            other = [l for l in labels if l != cls]
            for anchor in anchors:
                neg_cls = random.choice(other)
                neg_item = random.choice(self.class_data[neg_cls])
                data = Data(
                    node_id=anchor.node_id,
                    context=neg_item.context or neg_item.question,
                    match_label=0,
                    question="Does this graph embedding correspond to the given text description? Answer yes or no."
                )
                self.pairs.append(data)

        random.shuffle(self.pairs)
        print(f"Total graph-text pairs: {len(self.pairs)} (equal pos & neg)")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]

# ----------- Inference ----------------
from sklearn.metrics import f1_score

def run_inference(
    model: BaseGLM,
    loader,
    evaluator: DatasetEvaluator = None,
    graph_data = None
):
    model.eval()
    results = []

    # assume evaluator can compute max token length for yes/no answers
    max_tok_len = 2

    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference"):
            batch = batch.to(model.llm.device)
            out = model.inference(
                batch,
                max_out_tokens=max_tok_len,
                graph_data=graph_data
            )
            print(out)
            pred = out[0].strip().lower().startswith("yes")
            true = bool(batch.match_label.item())
            results.append((pred, true))

    preds, trues = zip(*results)

    print(results)


    total = len(results)
    correct = sum(p == t for p, t in results)
    accuracy = correct / total if total else 0.0

    f1 = f1_score(trues, preds)

    print(f"Matching accuracy: {accuracy*100:.2f}%")
    print(f"F1 score: {f1:.4f}")
    return {"accuracy": accuracy, "f1": f1}

# ----------- Main ----------------
def main(argv):
    # W&B setup
    wandb_logger = None
    if FLAGS.use_wandb and FLAGS.wandb_mode != "disabled":
        wandb_logger = WandbLogger(
            project=FLAGS.wandb_project,
            entity=FLAGS.wandb_entity,
            name=f"{FLAGS.method}_{FLAGS.dataset}_{FLAGS.llm_model_name}_seed{FLAGS.seed}_trial{FLAGS.trial}",
            config=FLAGS.flag_values_dict(),
            mode=FLAGS.wandb_mode,
        )

    # load dataset
    full = get_dataset(FLAGS.dataset)(root=FLAGS.root)
    splits = full.split(seed=FLAGS.seed)
    test_idx = splits['test']
    test_ds = full[test_idx]
    print(f"Test set size: {len(test_ds)}")

    # create matching dataset
    match_ds = GraphTextMatchingDataset(
        test_ds,
        pairs_per_class=FLAGS.pairs_per_class,
        seed=FLAGS.seed
    )

    loader = DataLoader(
        match_ds,
        batch_size=1,
        shuffle=True,
        num_workers=FLAGS.num_workers
    )

    # initialize model
    base = initialize_model(FLAGS.lr, full.graph_data)
    lightning_mod = get_glm_lightning_module(FLAGS.method).load_from_checkpoint(
        f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.llm_model_name}_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt",
        model=base.model,
        lr=FLAGS.lr,
        graph_data=full.graph_data
    )

    metrics = run_inference(lightning_mod.model, loader, graph_data=full.graph_data)

    if wandb_logger:
        wandb_logger.log_metrics(metrics)
        wandb.finish()

if __name__ == "__main__":
    app.run(main)
