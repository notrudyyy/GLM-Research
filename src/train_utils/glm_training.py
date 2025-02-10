import gc
import os
import torch

from tqdm import tqdm
from absl import logging
from src.data.datasets import get_dataloader
from src.train_utils.criteria import eval_criteria

def _one_step_train(
    model, llm_dataloader, optimizer, batch_size
):
    model.train()
    total_loss = 0.0

    for batch_idx, llm_data in tqdm(enumerate(llm_dataloader), desc="Training", total=batch_size):
        out = model(**llm_data)

        loss = out.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / batch_size

@torch.no_grad
def evaluate_glm(model, processor, llm_dataloader):
    labels = []
    preds = []
    
    model.eval()

    for llm_data, label in tqdm(llm_dataloader, desc="Validating", total=len(processor)):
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
    
    
    train_processor = get_dataloader(
        gnn=model.gnn,
        gnn_data_loader=train_loader,
        dataset=FLAGS.dataset,
        prompt_template=llm_prompt,
        tokenizer=llm_tokenizer,
        device=device,
        dataset_root=FLAGS.dataset_root,
        mode="train",
        split_idx=split_idx
        
    )
    train_loader = train_processor()
    batch_size = len(train_processor)

    eval_processor = get_dataloader(
        gnn=model.gnn,
        gnn_data_loader=val_loader,
        dataset=FLAGS.dataset,
        prompt_template=llm_prompt,
        tokenizer=llm_tokenizer,
        device=device,
        dataset_root=FLAGS.dataset_root,
        mode="test",
        split_idx=split_idx
    )
    
    val_loader = eval_processor()
    
    for epoch in range(1, FLAGS.num_epochs + 1):
        loss = _one_step_train(
            model=model,
            llm_dataloader=train_loader,
            optimizer=optimizer,
            batch_size=batch_size
        )
        if epoch % FLAGS.eval_every == 0:
            val_score = evaluate_glm(model, eval_processor, val_loader)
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
