from .gnn.gat import GAT
from .gnn.graph_sage import GraphSAGE
from .llm.llm_wrapper import LLM
from .glm.lite import GLMLite, GLMLiteLightningModule
from .glm.teaglm import TEA_GLM, TEA_GLM_LightningModule
from .glm.g_retriever import GRetriever, GRetrieverLightningModule
from .glm.teaglm_modified import TEA_GLM_CLIP, TEA_GLM_CLIP_LightningModule
from .glm.node_g_retrieiver import NodeGRetriever, NodeGRetrieverLightningModule
from .glm.llm_only import LLMOnly, LLMOnlyLightningModule
from .glm.qanglm import QANGLM, QANGLMLightningModule

def get_glm(method):
    mapper = {
        "glm-lite": GLMLite,
        "tea-glm": TEA_GLM,
        "g-retriever": GRetriever,
        "node-g-retriever": NodeGRetriever,
        "llm-only": LLMOnly,
        "tea-glm-clip": TEA_GLM_CLIP,
        "qan-glm": QANGLM,
    }
    return mapper[method]

def get_glm_lightning_module(method):
    mapper = {
        "glm-lite": GLMLiteLightningModule,
        "tea-glm": TEA_GLM_LightningModule,
        "g-retriever": GRetrieverLightningModule,
        "node-g-retriever": NodeGRetrieverLightningModule,
        "llm-only": LLMOnlyLightningModule,
        "tea-glm-clip": TEA_GLM_CLIP_LightningModule,
        "qan-glm": QANGLMLightningModule,
    }
    return mapper[method]