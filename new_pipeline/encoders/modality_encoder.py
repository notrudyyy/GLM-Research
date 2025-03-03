from torch.nn import Module

class ModalityEncoder(Module):
    def __init__(self, *args, **kwargs):
        super(ModalityEncoder, self).__init__(*args, **kwargs)
    
    def forward(self, modality_dict, **kwargs):
        raise NotImplementedError