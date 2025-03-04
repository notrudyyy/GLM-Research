import torch

from dataloader import LLMData

class PromptModifier:
    def __init__(self, target_modalities: list[str]):
        self.target_modalities = target_modalities

    def __call__(
        self,
        llm_data: LLMData
    ) -> None:
        raise NotImplementedError()