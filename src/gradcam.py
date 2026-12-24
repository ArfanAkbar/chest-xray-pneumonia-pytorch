"""Grad-CAM heatmaps showing which image regions drove each prediction.

Example:
    python -m src.gradcam --arch resnet18 --n 8
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data import IMAGENET_MEAN, IMAGENET_STD, get_loaders
from src.model import build_model, last_conv_layer


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = self.grads = None
        layer.register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self.acts = output
        output.register_hook(lambda g: setattr(self, "grads", g))

    def __call__(self, x, target=None):
        self.model.eval()
        logits = self.model(x)
        target = logits.argmax(1) if target is None else target
        self.model.zero_grad()
        logits.gather(1, target.view(-1, 1)).sum().backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam - cam.amin(dim=(2, 3), keepdim=True)
        cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp(min=1e-8)
        return cam.squeeze(1).detach(), torch.softmax(logits, 1).detach()


def denormalize(x):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pneumoniamnist")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--fake-data", action="store_true")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, test_dl, names = get_loaders(args.dataset, args.size, args.img_size,
                                       batch_size=args.n, fake=args.fake_data)
    run_dir = os.path.join(args.out, f"{args.dataset}_{args.arch}")
    model = build_model(args.arch, len(names), pretrained=False).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))

    x, y = next(iter(test_dl))
    cam, probs = GradCAM(model, last_conv_layer(model, args.arch))(x.to(device))

    fig, axes = plt.subplots(2, args.n, figsize=(2.2 * args.n, 4.6))
    for i in range(args.n):
        img = denormalize(x[i])
        pred = int(probs[i].argmax())
        axes[0, i].imshow(img)
        axes[0, i].set_title(f"true: {names[int(y[i])]}", fontsize=8)
        axes[1, i].imshow(img)
        axes[1, i].imshow(cam[i].cpu().numpy(), cmap="jet", alpha=0.4)
        axes[1, i].set_title(f"pred: {names[pred]} ({probs[i, pred]:.2f})", fontsize=8)
        for ax in axes[:, i]:
            ax.axis("off")
    plt.tight_layout()
    path = os.path.join(run_dir, "gradcam.png")
    plt.savefig(path, dpi=150)
    print("saved", path)


if __name__ == "__main__":
    main()
