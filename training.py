import os
import torch
import lightning as pl
from torch_geometric.loader import DataLoader
from src.models.llm.llm_wrapper import LLM
from tqdm import tqdm
from absl import app, flags, logging
import wandb  # Added
from lightning.pytorch.loggers import WandbLogger  # Added
from lightning.pytorch.strategies import DDPStrategy

# Project modules
from src.data.evaluators.evaluator import DatasetEvaluator
from src.models.glm.base import BaseGLM
from src.models import get_glm, get_glm_lightning_module
from src.data import get_dataset, NodeDataLoaderCollator
from src.data.base import BaseDataset
from src.data.evaluators import get_evaluator
from src.utils import remove_hook_from_module, load_llm_params, TimeModelCheckpoint

# Flags
FLAGS = flags.FLAGS
flags.DEFINE_string("method", "glm-lite", "Method to use for training.")
flags.DEFINE_string("root", "datasets", "Root directory for raw and processed data.")
flags.DEFINE_string("dataset", "cora", "The dataset to use.")
flags.DEFINE_integer("num_gpus", 1, "For multi-gpu training.")
flags.DEFINE_integer("seed", 0, "The random seed.")
flags.DEFINE_integer("batch_size", 2, "Batch size for the training DataLoader.")
flags.DEFINE_float("lr", 1e-3, "Learning rate for the optimizer.")
flags.DEFINE_integer("epochs", 30, "Number of epochs for training with Lightning.")
flags.DEFINE_integer(
    "manual_epochs", 5, "Epochs for manual training (if not using Lightning)."
)
flags.DEFINE_bool(
    "use_lightning", True, "Whether to use PyTorch Lightning for training."
)
flags.DEFINE_integer("num_workers", 10, "Number of worker processes for DataLoader.")
flags.DEFINE_float("train_ratio", 0.6, "Proportion of the dataset to use for training.")
flags.DEFINE_float("val_ratio", 0.2, "Proportion of the dataset to use for validation.")
flags.DEFINE_string("accelerator", "gpu", "Accelerator type for PyTorch Lightning.")
flags.DEFINE_string("strategy", "ddp", "Training strategy (e.g., 'ddp', 'fsdp').")
flags.DEFINE_integer("gnn_hidden_channels", 64, "Hidden channels in the GNN.")
flags.DEFINE_integer("gnn_num_layers", 2, "Number of layers in the GNN.")
flags.DEFINE_integer("n_gnn_toks", 10, "Number of GNN tokens to pass to the LLM.")
flags.DEFINE_string(
    "llm_model_name", "microsoft/Phi-3.5-mini-instruct", "LLM model to use."
)
flags.DEFINE_string(
    "llm_params_file", "src/llm_params.json", "Path to LLM parameters JSON."
)
flags.DEFINE_string("logging_level", "INFO", "Logging level.")
flags.DEFINE_string("save_dir", "models", "Directory to save checkpoints.")
flags.DEFINE_bool("evaluate_only", False, "Whether to only evaluate the model.")
flags.DEFINE_string("ckpt_path", None, "Checkpoint path for evaluation.")


def load_dataset(root: str, dataset_name: str) -> BaseDataset:
    try:
        dataset = get_dataset(dataset_name=dataset_name)(root=root)
    except AssertionError as error:
        logging.error("Error during processing: %s", error)
        raise
    logging.info("Dataset processing successful.")
    return dataset


def split_dataset(dataset, seed: int):
    split = dataset.split(seed=seed)
    return ([dataset[i] for i in split[k]] for k in ["train", "val", "test"])


def create_dataloaders(
    train_dataset, val_dataset, test_dataset, batch_size, num_workers
):
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=NodeDataLoaderCollator(),
        num_workers=num_workers,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


def initialize_model(lr: float) -> pl.LightningModule:
    llm_params = load_llm_params(FLAGS.llm_params_file)
    if FLAGS.llm_model_name not in llm_params:
        raise ValueError(
            f"LLM model '{FLAGS.llm_model_name}' not found in parameter mapping."
        )
    llm = LLM(
        model_name=FLAGS.llm_model_name, num_params=llm_params[FLAGS.llm_model_name]
    )
    remove_hook_from_module(llm, recurse=True)
    glm = get_glm(method=FLAGS.method)(
        llm=llm,
        projector_out_channels=llm.llm.config.hidden_size,
        n_gnn_toks=FLAGS.n_gnn_toks,
        pretrain_path=f"{FLAGS.save_dir}/{FLAGS.method}/pretrain_{FLAGS.dataset}_seed_{FLAGS.seed}",
    )
    for param in glm.llm.parameters():
        param.requires_grad = False
    for param in glm.gnn.parameters():
        param.requires_grad = False
    model = get_glm_lightning_module(method=FLAGS.method)(model=glm, lr=lr)
    assert isinstance(model, pl.LightningModule)
    return model


def train_with_lightning(model, train_loader, val_loader, epochs: int, wandb_logger):
    strategy = DDPStrategy() if FLAGS.strategy.lower() == "ddp" else None
    checkpoint_callback = TimeModelCheckpoint(
        dirpath=f"{FLAGS.save_dir}/{FLAGS.method}/",
        filename=f"projector_{FLAGS.dataset}_seed_{FLAGS.seed}",
        monitor="val_loss",
        enable_version_counter=True,
    )
    trainer = pl.Trainer(
        max_epochs=epochs,
        log_every_n_steps=200,
        accelerator=FLAGS.accelerator,
        devices=FLAGS.num_gpus,
        strategy=strategy,
        callbacks=[checkpoint_callback],
        logger=wandb_logger,
    )
    if FLAGS.ckpt_path:
        trainer.fit(
            model=model,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
            ckpt_path=FLAGS.ckpt_path,
        )
    else:
        trainer.fit(
            model=model, train_dataloaders=train_loader, val_dataloaders=val_loader
        )


def train_manually(model, glm, train_loader, lr: float, manual_epochs: int):
    optimizer = torch.optim.AdamW(
        [p for p in glm.parameters() if p.requires_grad], lr=lr
    )
    device = next(glm.parameters()).device
    for epoch in range(manual_epochs):
        for batch in tqdm(train_loader):
            optimizer.zero_grad()
            batch = batch.to(device)
            loss = glm(batch)
            loss.backward()
            optimizer.step()


def evaluate(model: BaseGLM, loader, evaluator: DatasetEvaluator):
    model.eval()
    preds, gts = [], []
    max_tok_len = evaluator.max_class_toklen(model.llm.tokenizer)
    with torch.no_grad():
        for data in tqdm(loader):
            data = data.to(model.llm.device)
            out_seq = model.inference(data, max_out_tokens=max_tok_len)
            preds.extend(out_seq)
            gts.extend(data.label)
    acc = evaluator(preds, gts)
    for p, g in zip(evaluator.preds, evaluator.gts):
        logging.info("Prediction: %s, Ground truth: %s", p, g)
    return acc


def main(argv):
    if FLAGS.num_gpus > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(f"cuda:{local_rank}")

    del argv
    logging.set_verbosity(getattr(logging, FLAGS.logging_level.upper(), None))
    torch.set_float32_matmul_precision("high")

    # wandb init
    wandb_logger = WandbLogger(
        project="gnn-llm-training",
        name=f"{FLAGS.method}_{FLAGS.dataset}_seed_{FLAGS.seed}",
        config=FLAGS.flag_values_dict(),
        log_model=True,
        save_dir=FLAGS.save_dir,
    )

    try:
        dataset = load_dataset(FLAGS.root, FLAGS.dataset)
    except Exception as e:
        logging.error("Dataset load failed: %s", e)
        return

    train_dataset, val_dataset, test_dataset = split_dataset(dataset, FLAGS.seed)
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset, FLAGS.batch_size, FLAGS.num_workers
    )
    model = initialize_model(FLAGS.lr)

    if not FLAGS.evaluate_only:
        if FLAGS.use_lightning:
            train_with_lightning(
                model, train_loader, val_loader, FLAGS.epochs, wandb_logger
            )
        else:
            train_manually(
                model, model.model, train_loader, FLAGS.lr, FLAGS.manual_epochs
            )

    model = get_glm_lightning_module(FLAGS.method).load_from_checkpoint(
        f"{FLAGS.save_dir}/{FLAGS.method}/projector_{FLAGS.dataset}_seed_{FLAGS.seed}.ckpt",
        model=model.model,
        lr=FLAGS.lr,
    )

    evaluator = get_evaluator(FLAGS.dataset)
    test_acc = evaluate(model.model, test_loader, evaluator)
    logging.info("Test accuracy: %.4f", test_acc)

    if wandb.run:
        wandb.log({"test_accuracy": test_acc})
        wandb.finish()


if __name__ == "__main__":
    app.run(main)
