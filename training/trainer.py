"""Generic training loop with early stopping (C4)."""

import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from config import MAX_EPOCHS, PATIENCE


def train_model(model, train_dataset, val_dataset, lr, batch_size=64,
                max_epochs=MAX_EPOCHS, patience=PATIENCE, device="cpu"):
    """
    C4: Full training loop with early stopping.
    Halts if val_loss does not improve for `patience` consecutive epochs.

    Returns dict with val_accuracy, val_loss, train_time_sec, stopped_epoch, history.
    """
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            drop_last=False)

    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    epochs_no_improve = 0
    history = []
    stopped_epoch = max_epochs

    start_time = time.time()

    for epoch in range(max_epochs):
        # --- Training phase ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch in train_loader:
            inputs, targets = batch[0].to(device), batch[1].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            train_correct += predicted.eq(targets).sum().item()
            train_total += targets.size(0)

        # --- Validation phase ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch in val_loader:
                inputs, targets = batch[0].to(device), batch[1].to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(targets).sum().item()
                val_total += targets.size(0)

        train_loss /= max(train_total, 1)
        val_loss /= max(val_total, 1)
        train_acc = train_correct / max(train_total, 1)
        val_acc = val_correct / max(val_total, 1)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

        # C4: Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                stopped_epoch = epoch + 1
                break

    train_time = time.time() - start_time

    return {
        "val_accuracy": val_acc,
        "val_loss": val_loss,
        "train_time_sec": train_time,
        "stopped_epoch": stopped_epoch,
        "history": history,
    }
