"""CNN architectures for MNIST and CIFAR-10."""

from __future__ import annotations

import torch
from torch import nn


def make_model(dataset_name: str) -> nn.Sequential:
    """Create the project's CNN classifier (outputs raw logits).

    MNIST matches BadNets' small CNN and experiments/mnist_baseline.py exactly.
    CIFAR-10 uses a lightweight 3-block Conv+BN+ReLU+MaxPool CNN suited for [0, 1] inputs.
    """
    name = dataset_name.lower()
    if name == "mnist":
        return nn.Sequential(
            nn.Conv2d(1, 16, 5), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(16, 32, 5), nn.ReLU(), nn.AvgPool2d(2),
            nn.Flatten(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10),
        )
    if name == "cifar10":
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(2048, 256), nn.ReLU(), nn.Linear(256, 10),
        )
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def get_last_conv_and_relu(model: nn.Sequential) -> tuple[int, nn.Conv2d, nn.Module]:
    """Return (conv_idx, conv_module, relu_module) for the last Conv2d block."""
    last_conv_idx = -1
    for i, module in enumerate(model):
        if isinstance(module, nn.Conv2d):
            last_conv_idx = i
    if last_conv_idx < 0:
        raise ValueError("Model does not contain any Conv2d layer.")
    relu_module: nn.Module = model[last_conv_idx]
    for j in range(last_conv_idx + 1, len(model)):
        if isinstance(model[j], nn.ReLU):
            relu_module = model[j]
            break
    return last_conv_idx, model[last_conv_idx], relu_module


def load_checkpoint(
    dataset_name: str,
    checkpoint_path: str | torch.PathLike,
    device: torch.device,
) -> nn.Sequential:
    model = make_model(dataset_name).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model
