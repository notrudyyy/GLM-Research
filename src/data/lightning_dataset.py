from .cora import CoraDataset
from .pubmed import PubMedDataset
from .expla_graphs import ExplaGraphsDataset
from .web_qsp import WebQSPDataset, CWQDataset
from .coralp import CoraLinkPredictionDataset
from .computers import ComputersDataset
from .clegr import CLEGRFactsDataset, CLEGRReasoningDataset
from .history import HistoryDataset
from .photo import PhotoDataset

import pytorch_lightning as pl
from torch.utils.data import DataLoader

mapper = {
    "cora": CoraDataset,
    "pubmed": PubMedDataset,
    "expla_graphs": ExplaGraphsDataset,
    "cwq": CWQDataset,
    "web_qsp": WebQSPDataset,
    "cora-lp": CoraLinkPredictionDataset,
    "clegr-facts": CLEGRFactsDataset,
    "clegr-reasoning": CLEGRReasoningDataset,
    "computers": ComputersDataset,
    "history": HistoryDataset,
    "photo": PhotoDataset,
}

class GenericDataModule(pl.LightningDataModule):
    def __init__(
        self,
        dataset_name: str,
        root: str,
        batch_size: int,
        num_workers: int,
        force_reload: bool = False,
        **datamodule_kwargs,
    ):
        if dataset_name not in mapper:
            raise ValueError(f"Dataset '{dataset_name}' not found in mapper.")
        super().__init__()
        self.dataset_class = mapper[dataset_name]
        self.root = root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.force_reload = force_reload

        self.dataset_kwargs = dict(
            root=self.root,
            force_reload=self.force_reload,
            **datamodule_kwargs,
        )

    def prepare_data(self):
        # Called once on 1 GPU to download/process
        self.dataset_class(**self.dataset_kwargs)

    def setup(self, stage: str = None):
        # Called on every GPU
        if not hasattr(self, "dataset"):
            self.dataset_kwargs["force_reload"] = False
            self.dataset = self.dataset_class(**self.dataset_kwargs)
        if not hasattr(self, "splits"):
            self.splits = self.dataset.split()
        if stage == "fit":
            self.train_set = self.dataset[self.splits['train']]
        if stage == "test":
            self.val_set   = self.dataset[self.splits['val']]
        if stage == "predict":
            self.test_set  = self.dataset[self.splits['test']]

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=lambda batch: batch,  # PyG Data already batches via Batch.from_data_list
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=lambda batch: batch,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=lambda batch: batch,
        )