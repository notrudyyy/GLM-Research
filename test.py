import torch
from src.models.llm.litgpt.api import LLM, OrigGPT
torch.set_float32_matmul_precision("high")
llm = LLM.load(
    model="microsoft/Phi-3.5-mini-instruct",
    init="pretrained",
    distribute=None,
    use_lora=False,
)
with torch.device("meta"):
    model = OrigGPT(llm.config)
checkpoint_path = str(llm.checkpoint_dir / "lit_model.pth")
state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
llm.model = model
model = llm
model.distribute(generate_strategy="tensor_parallel", precision="bf16-mixed")
# Set eval mode and no gradients
model.train()
model.requires_grad_(True)
output = model(
    input_ids=torch.tensor([[0,1,2,3,4,5,6,7]]).to(model.model.transformer.wte.weight.device),
    target_ids=torch.tensor([[0,1,2,3,4,5,6,7]]).to(model.model.transformer.wte.weight.device),
)
print(output)