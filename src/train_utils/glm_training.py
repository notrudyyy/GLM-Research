import gc
import os
import torch
from tqdm import tqdm
from absl import logging

from src.train_utils.criteria import eval_criteria


def _one_step_train(
    model, gnn_train_loader, llm_prompt, llm_tokenizer, optimizer, device
):
    model.train()
    total_loss = 0
    num_skip = 0

    for batch_idx, gnn_data in tqdm(
        enumerate(gnn_train_loader), desc="Training", total=len(gnn_train_loader)
    ):

        # if batch_idx > 5:
        #     exit()

        prompts = []
        skip_batch = False
        for batch_id, label in enumerate(gnn_data.y):
            temp = (llm_prompt + "Yes" if label == 1 else llm_prompt + "No").split(
                "<GNN>"
            )
            prompt = (
                temp[0]
                + "<GNN>" * torch.sum(gnn_data.batch == batch_id).item()
                + temp[1]
            )
            if torch.sum(gnn_data.batch == batch_id).item() == 0:
                skip_batch = True
            prompts.append(prompt)
        if skip_batch:
            num_skip += 1
            continue
        gnn_data = gnn_data.to(device)
        # convert x to float
        gnn_data.x = gnn_data.x.float()
        optimizer.zero_grad()
        out = model(
            gnn_data,
            llm_tokenizer(prompts, return_tensors="pt", padding=True).to(device),
        )

        # decode the output
        loss = out.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / (len(gnn_train_loader) - num_skip)


def evaluate_glm(model, gnn_eval_loader, llm_prompt, llm_tokenizer, device, llm_name):
    model.eval()
    labels = []
    preds = []

    if "gpt" in llm_name:
        yesno = (
            llm_tokenizer(["No", "Yes"], return_tensors="pt")
            .to(device)["input_ids"]
            .flatten()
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
            
            # get token id for gnn token
            gnn_token_id = llm_tokenizer("<GNN>", return_tensors="pt")["input_ids"].flatten()[0]

            # convert all text tokens to random token
            random_token = llm_tokenizer("goo", return_tensors="pt")["input_ids"].flatten()[0]
            llm_data["input_ids"][llm_data["input_ids"] == gnn_token_id] = random_token
            logging.debug(f"Random token: {llm_tokenizer.decode(random_token)}")
            logging.debug(llm_data["input_ids"])
            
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

    score = eval_criteria(labels, preds) 
    return score


def train_glm(
    model,
    train_loader,
    val_loader,
    llm_prompt,
    llm_tokenizer,
    optimizer,
    device,
    FLAGS,
):
    # Training loop
    logging.info("Starting training...")
    best_val_score = 0.0
    for epoch in range(1, FLAGS.num_epochs + 1):
        loss = _one_step_train(
            model, train_loader, llm_prompt, llm_tokenizer, optimizer, device
        )
        if epoch % 1 == 0:
            val_score = evaluate_glm(model, val_loader, llm_prompt, llm_tokenizer, device, FLAGS.llm)
            logging.info(
                f"Epoch {epoch:02d}: Loss = {loss:.4f}, {val_score['metric']} = {val_score:.4f}"
            )
            if val_score['score'] > best_val_score:
                best_val_score = val_score['score']
                logging.info(f"Best {val_score['metric']} so far. Saving model...")
                # save the model
                os.makedirs(f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}", exist_ok=True)
                torch.save(
                    model.projector.state_dict(),
                    f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/{os.path.basename(FLAGS.llm)}_projector_{FLAGS.seed}.pth",
                )
