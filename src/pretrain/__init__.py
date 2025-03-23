from .glm_lite import GLMLiteGNNTrainer
from .tea_glm import TEAGLMTrainer
from .base_trainer import GNNTrainer

def get_trainer(method) -> GNNTrainer:
    mapper = {
        "glm-lite": GLMLiteGNNTrainer,
        "tea-glm": TEAGLMTrainer
    }
    return mapper[method]