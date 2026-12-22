"""Evaluation metrics for binary and multi-class classification."""
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1)
        probs.append(p.cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def compute_metrics(probs, labels):
    preds = probs.argmax(1)
    out = {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro")),
    }
    try:
        if probs.shape[1] == 2:
            out["auc"] = float(roc_auc_score(labels, probs[:, 1]))
        else:
            out["auc"] = float(roc_auc_score(labels, probs, multi_class="ovr"))
    except ValueError:  # only one class present, e.g. in a tiny smoke test
        out["auc"] = float("nan")
    if probs.shape[1] == 2:
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        out["sensitivity"] = float(tp / max(tp + fn, 1))
        out["specificity"] = float(tn / max(tn + fp, 1))
    out["confusion_matrix"] = confusion_matrix(labels, preds).tolist()
    return out
