"""Data loading for MedMNIST datasets (default: PneumoniaMNIST chest X-rays)."""
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(train: bool, img_size: int):
    """Grayscale X-rays are repeated to 3 channels so ImageNet-pretrained backbones can be used."""
    ops = [transforms.Resize((img_size, img_size))]
    if train:
        ops += [
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        ]
    ops += [
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(ops)


class FakeMedDataset(Dataset):
    """Random images and labels, used for smoke tests without downloading data."""

    def __init__(self, n=64, num_classes=2, img_size=64):
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(n, 3, img_size, img_size, generator=g)
        self.y = torch.randint(0, num_classes, (n,), generator=g)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class _SqueezeLabels(Dataset):
    """MedMNIST returns labels shaped (1,); this returns a plain integer."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, int(y[0])


def get_class_names(dataset: str):
    from medmnist import INFO

    labels = INFO[dataset]["label"]
    return [labels[str(i)] for i in range(len(labels))]


def get_loaders(dataset="pneumoniamnist", size=128, img_size=224, batch_size=64,
                num_workers=2, data_dir="./data", fake=False):
    """Return train, val and test loaders plus the list of class names."""
    if fake:
        names = ["normal", "pneumonia"]
        mk = lambda n: DataLoader(FakeMedDataset(n, 2, img_size), batch_size=batch_size)
        return mk(64), mk(32), mk(32), names

    import os
    import medmnist
    from medmnist import INFO

    os.makedirs(data_dir, exist_ok=True)
    cls = getattr(medmnist, INFO[dataset]["python_class"])
    loaders = []
    for split in ["train", "val", "test"]:
        ds = cls(split=split, transform=build_transforms(split == "train", img_size),
                 download=True, size=size, root=data_dir)
        loaders.append(DataLoader(_SqueezeLabels(ds), batch_size=batch_size,
                                  shuffle=(split == "train"), num_workers=num_workers))
    return (*loaders, get_class_names(dataset))
