"""Fine-tune a pretrained CNN on a MedMNIST dataset.

Example:
    python -m src.train --arch resnet18 --epochs 15
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from src.data import get_loaders
from src.metrics import compute_metrics, predict
from src.model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(loader, num_classes):
    """Inverse-frequency weights to handle class imbalance (PneumoniaMNIST is about 3:1)."""
    counts = torch.zeros(num_classes)
    for _, y in loader:
        counts += torch.bincount(y, minlength=num_classes)
    return counts.sum() / (num_classes * counts.clamp(min=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pneumoniamnist")
    ap.add_argument("--arch", default="resnet18",
                    choices=["resnet18", "mobilenet_v3_small", "efficientnet_b0"])
    ap.add_argument("--size", type=int, default=128, help="MedMNIST resolution: 28, 64, 128 or 224")
    ap.add_argument("--img-size", type=int, default=224, help="input size fed to the network")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--fake-data", action="store_true", help="smoke test without downloads")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dl, val_dl, test_dl, names = get_loaders(
        args.dataset, args.size, args.img_size, args.batch_size, fake=args.fake_data)
    model = build_model(args.arch, len(names), pretrained=not args.no_pretrained).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights(train_dl, len(names)).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    run_dir = os.path.join(args.out, f"{args.dataset}_{args.arch}")
    os.makedirs(run_dir, exist_ok=True)
    best_auc, bad_epochs, history = -1.0, 0, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        scheduler.step()

        val = compute_metrics(*predict(model, val_dl, device))
        train_loss = total / len(train_dl.dataset)
        history.append({"epoch": epoch, "train_loss": train_loss, **val})
        print(f"epoch {epoch:02d} | loss {train_loss:.4f} | val acc {val['accuracy']:.4f} "
              f"| val auc {val['auc']:.4f} | {time.time() - t0:.0f}s")

        score = val["auc"] if not np.isnan(val["auc"]) else val["accuracy"]
        if score > best_auc:
            best_auc, bad_epochs = score, 0
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("early stopping")
                break

    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))
    test = compute_metrics(*predict(model, test_dl, device))
    print("test:", json.dumps({k: v for k, v in test.items() if k != "confusion_matrix"}, indent=2))
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump({"args": vars(args), "classes": names, "test": test, "history": history}, f, indent=2)


if __name__ == "__main__":
    main()
