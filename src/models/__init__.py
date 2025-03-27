from .gnn.gat import GAT
from .gnn.graph_sage import GraphSAGE
from .llm.llm_wrapper import LLM
from .glm.lite import GLMLite, GLMLiteLightningModule
from .glm.teaglm import TEA_GLM, TEA_GLM_LightningModule
from .glm.g_retriever import GRetriever, GRetrieverLightningModule

def get_glm(method):
    mapper = {
        "glm-lite": GLMLite,
        "tea-glm": TEA_GLM,
        "g-retriever": GRetriever,
    }
    return mapper[method]

def get_glm_lightning_module(method):
    mapper = {
        "glm-lite": GLMLiteLightningModule,
        "tea-glm": TEA_GLM_LightningModule,
        "g-retriever": GRetrieverLightningModule,
    }
    return mapper[method]