"""Training and evaluation loop for the PyTorch sequence model.

Each training step follows the five steps of a PyTorch training loop: forward pass,
loss, backward pass, optimiser step, zero the gradients (Session 9 notebook, section 8).
The loss takes logits, not probabilities, because CrossEntropyLoss applies the softmax
itself (lecture 5, slide 25).
"""

import copy
import random

import numpy as np
import torch
import torch.nn as nn

from .metrics import classification_scores


def seed_all(seed: int = 0) -> None:
    """Fix the random seeds of Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(prefer_gpu: bool = True) -> torch.device:
    """CUDA if available, then Apple MPS, else CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_gpu and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(model, loader, criterion, optimizer, device, max_grad_norm: float = 1.0):
    """One pass over the training data. Returns the mean loss and the F1 of class 1.

    The training F1 is computed on the predictions made during the pass, with dropout
    active, so it is a rough indicator rather than an exact training score.
    """
    model.train()
    total_loss, n_samples = 0.0, 0
    all_labels, all_preds = [], []
    for sequences, lengths, labels in loader:
        sequences, labels = sequences.to(device), labels.to(device)

        logits = model(sequences, lengths)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        # Rescale large gradients: exploding gradients are a known RNN problem (lecture 17, slide 31).
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_loss += loss.item() * len(labels)
        n_samples += len(labels)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())

    return total_loss / n_samples, classification_scores(all_labels, all_preds)["f1"]


def evaluate(model, loader, criterion, device):
    """Mean loss, F1 of class 1 and the predicted probability of class 1 for every example."""
    model.eval()
    total_loss, n_samples = 0.0, 0
    all_labels, all_probs = [], []
    with torch.no_grad():
        for sequences, lengths, labels in loader:
            sequences, labels = sequences.to(device), labels.to(device)
            logits = model(sequences, lengths)
            total_loss += criterion(logits, labels).item() * len(labels)
            n_samples += len(labels)
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())

    probs = np.array(all_probs)
    preds = (probs >= 0.5).astype(int)
    return total_loss / n_samples, classification_scores(all_labels, preds)["f1"], probs


def predict_proba(model, loader, device) -> np.ndarray:
    """Probability of class 1 for a loader without labels (the Kaggle test set)."""
    model.eval()
    all_probs = []
    with torch.no_grad():
        for sequences, lengths in loader:
            logits = model(sequences.to(device), lengths)
            all_probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
    return np.array(all_probs)


def fit(
    model,
    train_loader,
    val_loader,
    device,
    max_epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 3,
    verbose: bool = True,
):
    """Train with AdamW, halve the learning rate when validation F1 stalls, stop early.

    Early stopping: training ends when the validation F1 has not improved for `patience`
    epochs, and the weights of the best epoch are restored. They are kept in memory only,
    so no weight file is written to disk.
    Returns the model (with its best weights) and a history dict with one value per epoch.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": [], "lr": []}
    best_f1, best_state, best_epoch, epochs_without_gain = -1.0, None, 0, 0

    for epoch in range(1, max_epochs + 1):
        train_loss, train_f1 = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_f1, _ = evaluate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_f1"].append(train_f1)
        history["val_f1"].append(val_f1)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        scheduler.step(val_f1)

        if verbose:
            print(
                f"epoch {epoch:2d} | train loss {train_loss:.4f} F1 {train_f1:.4f} "
                f"| val loss {val_loss:.4f} F1 {val_f1:.4f} | lr {history['lr'][-1]:.1e}"
            )

        if val_f1 > best_f1:
            best_f1, best_epoch, epochs_without_gain = val_f1, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= patience:
                if verbose:
                    print(f"early stop: no gain for {patience} epochs, best epoch {best_epoch}")
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_f1"] = best_f1
    return model, history
