from .lightning_dataset import GenericDataModule

def get_datamodule(
    dataset_name: str,
    root: str,
    batch_size: int,
    num_workers: int,
    force_reload: bool = False,
    **dataset_init_args,
):
    """
    Use `dataset_init_args` to pass in args to the dataset instance.
    """
    
    return GenericDataModule(
        dataset_name=dataset_name,
        root=root,
        batch_size=batch_size,
        num_workers=num_workers,
        force_reload=force_reload,
        **dataset_init_args,
    )