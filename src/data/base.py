from torch_geometric.data import InMemoryDataset

class BaseDataset(InMemoryDataset):
    def __init__(
        self,
        dataset_name: str,
        root: str,
        transform=None,
        force_reload: bool = False,
    ):
        self.root = f"{root}/{dataset_name}"
        self.dataset_name = dataset_name
        self.transform = transform

        super().__init__(self.root, force_reload=force_reload)

    def process(self):
        raise NotImplementedError
    
    def split(self, seed: int):
        raise NotImplementedError