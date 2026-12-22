"""Model builders: ImageNet-pretrained backbones with a new classification head."""
import torch.nn as nn
from torchvision import models


def build_model(arch="resnet18", num_classes=2, pretrained=True):
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    return m


def last_conv_layer(model, arch):
    """The layer Grad-CAM attaches to."""
    if arch == "resnet18":
        return model.layer4[-1]
    return model.features[-1]
