from .basic_trainer import BasicTrainer
from .tea_glm_trainer import TeaGLMTrainer
from .trainer import Trainer

def load_trainer(trainer_name) -> Trainer:
    trainer_map = {
        "basic": BasicTrainer,
        "tea_glm": TeaGLMTrainer,
    }
    return trainer_map[trainer_name]