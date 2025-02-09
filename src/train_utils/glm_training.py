import gc
import os
import torch

from tqdm import tqdm
from absl import logging
from src.data.datasets import get_dataloader
from src.train_utils.criteria import eval_criteria

def _one_step_train(
    model, dataset, gnn_train_loader, llm_prompt, llm_tokenizer, optimizer, device, dataset_root, split_idx=None
):
    processor = get_dataloader(
        gnn=model.gnn,
        gnn_data_loader=gnn_train_loader,
        dataset=dataset,
        prompt_template=llm_prompt,
        tokenizer=llm_tokenizer,
        device=device,
        dataset_root=dataset_root,
        mode="train",
        split_idx=split_idx
    )

    model.train()
    total_loss = 0.0

    llm_dataloader = processor()
    for batch_idx, llm_data in tqdm(enumerate(llm_dataloader), desc="Training", total=len(processor)):
        out = model(**llm_data)

        loss = out.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / (len(processor))

@torch.no_grad
def evaluate_glm(model, dataset, gnn_eval_loader, llm_prompt, llm_tokenizer, device, dataset_root):
    processor = get_dataloader(
        gnn=model.gnn,
        gnn_data_loader=gnn_eval_loader,
        dataset=dataset,
        prompt_template=llm_prompt,
        tokenizer=llm_tokenizer,
        device=device,
        dataset_root=dataset_root,
        mode="test"
    )

    labels = []
    preds = []
    
    model.eval()

    llm_dataloader = processor()
    for llm_data, label in tqdm(llm_dataloader, desc="Validating", total=len(gnn_eval_loader)):
        out = model(**llm_data)

        logits = torch.stack(out.logits, dim=1)
        pred = processor.decode(logits)

        labels.extend(label)
        preds.extend(pred)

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
    split_idx=None
):
    # Training loop
    logging.info("Starting training...")
    best_val_score = 0.0
    for epoch in range(1, FLAGS.num_epochs + 1):
        loss = _one_step_train(
            model=model,
            dataset=FLAGS.dataset,
            gnn_train_loader=train_loader,
            llm_prompt=llm_prompt,
            llm_tokenizer=llm_tokenizer,
            optimizer=optimizer,
            device=device,
            dataset_root=FLAGS.dataset_root,
            split_idx=split_idx
        )
        if epoch % FLAGS.eval_every == 0:
            val_score = evaluate_glm(model, val_loader, llm_prompt, llm_tokenizer, device, FLAGS.llm)
            logging.info(
                f"Epoch {epoch:02d}: Loss = {loss:.4f}, {val_score['metric']} = {val_score['score']:.4f}"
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
