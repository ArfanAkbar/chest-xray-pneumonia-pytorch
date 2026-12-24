"""Fast checks that run without downloading data or weights: pytest -q"""
import subprocess
import sys

import torch

from src.gradcam import GradCAM
from src.model import build_model, last_conv_layer


def test_models_forward():
    for arch in ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]:
        m = build_model(arch, num_classes=2, pretrained=False)
        assert m(torch.randn(2, 3, 64, 64)).shape == (2, 2)


def test_gradcam_shape():
    m = build_model("resnet18", 2, pretrained=False)
    cam, probs = GradCAM(m, last_conv_layer(m, "resnet18"))(torch.randn(2, 3, 64, 64))
    assert cam.shape == (2, 64, 64)
    assert torch.allclose(probs.sum(1), torch.ones(2))


def test_training_pipeline(tmp_path):
    cmd = [sys.executable, "-m", "src.train", "--fake-data", "--no-pretrained",
           "--epochs", "1", "--img-size", "64", "--out", str(tmp_path)]
    subprocess.run(cmd, check=True)
    assert (tmp_path / "pneumoniamnist_resnet18" / "results.json").exists()
