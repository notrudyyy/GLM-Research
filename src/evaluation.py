

# Evaluation function
import gc
from sklearn.metrics import roc_auc_score
import torch
from tqdm import tqdm

# Evaluation function
def evaluate_gnn(model, loader, device):
    model.eval()
    labels = []
    preds = []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            data.x = data.x.float()
            out = model(data)
            pred = out.argmax(dim=1)
            labels.append(data.y.squeeze().cpu())
            preds.append(pred.cpu())
    
    labels = torch.cat(labels, dim=0)
    preds = torch.cat(preds, dim=0)

    roc_auc = roc_auc_score(labels, preds)
    return roc_auc

def evaluate_glm(model, gnn_eval_loader, llm_prompt, llm_tokenizer, device, llm_name):
    model.eval()
    labels = []
    preds = []

    if "gpt" in llm_name:
        yesno = (
            llm_tokenizer(["No", "Yes"], return_tensors="pt")
            .to(device)["input_ids"].flatten()
        )
    else:
        yesno = (
            llm_tokenizer(["No", "Yes"], return_tensors="pt")
            .to(device)["input_ids"][:, 1]
            .flatten()
        )

    with torch.no_grad():
        for gnn_data in tqdm(
            gnn_eval_loader, desc="Validating", total=len(gnn_eval_loader)
        ):
            prompts = []
            for batch_id, label in enumerate(gnn_data.y):
                temp = llm_prompt.split("<GNN>")
                prompt = (
                    temp[0]
                    + "<GNN>" * torch.sum(gnn_data.batch == batch_id).item()
                    + temp[1]
                )
                prompts.append(prompt)
            gnn_data = gnn_data.to(device)
            gnn_data.x = gnn_data.x.float()
            llm_data = llm_tokenizer(prompts, return_tensors="pt", padding=True).to(
                device
            )
            out = model(gnn_data, llm_data)
            last_tok_pos = torch.sum(llm_data["attention_mask"], 1) - 1

            labels.extend(gnn_data.y.squeeze(1).cpu().tolist())

            if len(last_tok_pos) == 1:
                pred = out.logits[
                    list(range(len(last_tok_pos))), last_tok_pos, yesno
                ].argmax(dim=0)
                preds.append(pred.cpu())
            else:
                pred = out.logits[
                    list(range(len(last_tok_pos))), last_tok_pos, yesno
                ].argmax(dim=1)
                preds.extend(pred.cpu().tolist())
            gc.collect()
            torch.cuda.empty_cache()

    roc_auc = roc_auc_score(labels, preds)
    return roc_auc