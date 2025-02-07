import os
from absl import logging
import torch.nn.functional as F
import torch

from src.train_utils.criteria import eval_criteria


def _one_step_train(model, train_loader, optimizer, device):
    model.train()
    total_loss = 0
    for batch_idx, data in enumerate(train_loader):
        data = data.to(device)
        # convert x to float
        data.x = data.x.float()
        optimizer.zero_grad()
        out = F.log_softmax(model(data), dim=1)
        # Check for batch size mismatch
        if out.shape[0] != data.y.shape[0]:
            print(f"Batch mismatch at batch {batch_idx}:")
            print(f"Output shape: {out.shape}, Target shape: {data.y.shape}")
            print(f"Data: {data}")
            break  # Stop training to debug further
        loss = F.nll_loss(out, data.y.squeeze().long())
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


def evaluate_gnn(model, loader, device):
    model.eval()
    labels = []
    preds = []
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            data.x = data.x.float()
            out = model(data)
            # take log softmax
            out = F.log_softmax(out, dim=1)
            pred = out.argmax(dim=1)
            labels.append(data.y.squeeze().cpu())
            preds.append(pred.cpu())

    labels = torch.cat(labels, dim=0)
    preds = torch.cat(preds, dim=0)

    score = eval_criteria(labels, preds)
    return score


def train_gnn(model, train_loader, val_loader, optimizer, device, FLAGS):
    best_val_score = 0.0
    for epoch in range(1, FLAGS.num_epochs + 1):
        loss = _one_step_train(model, train_loader, optimizer, device)
        if epoch % FLAGS.eval_every == 0:
            val_score = evaluate_gnn(model, val_loader, device)
            logging.info(
                f"Epoch {epoch:02d}: Loss = {loss:.4f}, {val_score['metric']} = {val_score['score']:.4f}"
            )
            if val_score['score'] > best_val_score:
                best_val_score = val_score['score']
                logging.info(f"Best {val_score['metric']} so far. Saving model...")
                # save the model
                os.makedirs(f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}", exist_ok=True)
                torch.save(model.state_dict(), f"{FLAGS.save_dir}/{FLAGS.dataset.lower()}/{FLAGS.gnn}_{FLAGS.seed}.pth")
