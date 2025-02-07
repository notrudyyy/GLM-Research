from src.models.glm import GLM


class BaseExplainer:
    r"""
    Base class for all explainers. Explainers are used to explain the predictions of a GLM model.
    """

    def __init__(self, model, device):
        assert isinstance(model, GLM), "Model must be an instance of GLM."
        self.model = model
        self.device = device
        self.model.to(device)

    def explain(self, instance):
        raise NotImplementedError
