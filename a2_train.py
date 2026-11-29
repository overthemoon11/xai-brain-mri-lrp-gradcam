"""Fine-tune the 05_lrp.py VGG16 classifier with a held-out validation set.

Model selection uses the validation set only (highest val accuracy, ties -> lower val loss).
The test set is never touched here.
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from a2_common import CKPT, FIG, OUT, SEED, CNNModel, device, get_datasets, set_seed

EPOCHS = 12
BATCH = 16
LR = 1e-5            # same learning rate as 05_lrp.py


def run_epoch(model, loader, train, criterion, optimizer, scaler):
    model.train(train)
    tot_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            tot_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return tot_loss / n, correct / n


def main():
    set_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    train_ds, val_ds, _ = get_datasets()
    g = torch.Generator().manual_seed(SEED)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                                               num_workers=4, generator=g, pin_memory=True,
                                               persistent_workers=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2,
                                             persistent_workers=True)

    model = CNNModel(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)
    print("train/val sizes:", len(train_ds), len(val_ds), flush=True)
    hist, best = [], (-1, float("inf"))
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        tl, ta = run_epoch(model, train_loader, True, criterion, optimizer, scaler)
        vl, va = run_epoch(model, val_loader, False, criterion, optimizer, scaler)
        hist.append(dict(epoch=ep, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va))
        flag = ""
        if (va, -vl) > (best[0], -best[1]):
            best = (va, vl)
            torch.save({"model": model.state_dict(), "epoch": ep, "val_acc": va, "val_loss": vl,
                        "config": dict(epochs=EPOCHS, batch=BATCH, lr=LR, seed=SEED)}, CKPT)
            flag = "  <- saved"
        print(f"epoch {ep:2d} | train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f}"
              f" | {time.time() - t0:.0f}s{flag}", flush=True)
    h = pd.DataFrame(hist)
    h.to_csv(OUT / "training_history.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(h.epoch, h.train_loss, "o-", label="train")
    ax[0].plot(h.epoch, h.val_loss, "s-", label="validation")
    ax[0].set(xlabel="epoch", ylabel="cross-entropy loss", title="Loss")
    ax[1].plot(h.epoch, h.train_acc, "o-", label="train")
    ax[1].plot(h.epoch, h.val_acc, "s-", label="validation")
    ax[1].set(xlabel="epoch", ylabel="accuracy", title="Accuracy")
    for a in ax:
        a.grid(alpha=.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png", dpi=200)
    print("best val acc %.4f (loss %.4f); total %.0fs" % (best[0], best[1], time.time() - t0))


if __name__ == "__main__":   # guard required: DataLoader workers re-import this file on Windows
    main()
