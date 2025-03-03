# multimodal_explainability
Run `pip3 install -r requirements.txt` to instal PyG and requirements for LLM+GNN training.

# Structure
1. Dataset - Make a seperate loader for each dataset.
2. GNN Models - Make a seperate trainer for each model. Can have per task variants.
3. Modality Encoder - Make seperate modality projectors for each modality. Can have per task variants.
4. LLM Dataloader - Constructs the prompt by retrieving embeddings for each modality.
5. Prompt Modifier - Optionally modifies the prompt given the token to modality mapping.
6. Output Evaluator - Each dataset has it's own evaluator for output.