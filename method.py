

class BaseMethod:
    def __init__(self, name):
        self.name = name
        self.gnn = None
        self.llm = None
        self.projector = None
    
    def create_input(self, data):
        raise NotImplementedError
        
    def train_gnn(self, data):
        raise NotImplementedError
    
    def train_llm(self, data):
        raise NotImplementedError
    
    def train_projector(self, data):
        raise NotImplementedError