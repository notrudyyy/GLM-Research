import json
import os
import torch
from accelerate.hooks import AlignDevicesHook
from absl import logging
from lightning.pytorch.callbacks import ModelCheckpoint
from datetime import datetime

# https://github.com/Lightning-AI/pytorch-lightning/issues/19731
# https://github.com/Lightning-AI/pytorch-lightning/discussions/17878
def remove_hook_from_module(module: torch.nn.Module, recurse=False, hook_cls=AlignDevicesHook):

    if hasattr(module, "_hf_hook") and isinstance(module._hf_hook, hook_cls):
        module._hf_hook.detach_hook(module)
        delattr(module, "_hf_hook")

        if hasattr(module, "_old_forward"):
            module.forward = module._old_forward
            delattr(module, "_old_forward")

    if recurse:
        for child in module.children():
            remove_hook_from_module(child, recurse)

    return module

def load_llm_params(file_path: str) -> dict:
    """
    Loads the LLM parameters mapping from a JSON file.
    
    The JSON file should contain a dictionary mapping LLM model names to their
    respective number of parameters, e.g.:
    
        {
            "microsoft/Phi-3.5-mini-instruct": 2,
            "another/model-name": 4
        }
    
    Args:
        file_path (str): Path to the JSON file.
    
    Returns:
        dict: Mapping from LLM model names to number of parameters.
    
    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file content is not a valid dictionary.
        Exception: For other I/O related errors.
    """
    if not os.path.exists(file_path):
        logging.error("LLM parameters file not found: %s", file_path)
        raise FileNotFoundError(f"LLM parameters file not found: {file_path}")
    
    try:
        with open(file_path, "r") as f:
            llm_params = json.load(f)
    except Exception as e:
        logging.error("Error reading LLM parameters file %s: %s", file_path, e)
        raise

    if not isinstance(llm_params, dict):
        logging.error("Invalid LLM parameters format in file: %s", file_path)
        raise ValueError("Invalid format for LLM parameters; expected a dictionary.")
    
    logging.info("Loaded LLM parameters from %s", file_path)
    return llm_params

class TimeModelCheckpoint(ModelCheckpoint):
    def _save_checkpoint(self, trainer, filepath):
        filepath = filepath.split("/")
        filepath[-1] = filepath[-1]+datetime.now().strftime("--%Y-%m-%d--%H-%M-%S")
        filepath = "/".join(filepath)
        super()._save_checkpoint(trainer, filepath)