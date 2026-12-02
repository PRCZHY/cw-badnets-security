"""Datasets, deterministic splits, and stratified candidate sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import Dataset, Subset
from torchvision.datasets import CIFAR10, MNIST
from torchvision.transforms import Compose, RandomCrop, RandomHorizontalFlip

SPLIT_SEED = 2026


def make_splits(dataset_name: str, smoke: bool = False) -> dict[str, list[int]]:
    """Return deterministic, mutually exclusive dataset splits.

    MNIST: 50,000 train / 5,000 validation / 5,000 defense (from official train)
           + 10,000 official test. Matches experiments/mnist_baseline.py exactly.
    CIFAR-10: 45,000 train / 5,000 validation (from official train)
              + 10,000 official test.
    """
    name = dataset_name.lower()
    if name == "mnist":
        indices = torch.randperm(60_000, generator=torch.Generator().manual_seed(SPLIT_SEED))
        return {
            "train": indices[: 1_024 if smoke else 50_000].tolist(),
            "validation": indices[50_000 : 50_256 if smoke else 55_000].tolist(),
            "defense": indices[55_000 : 55_256 if smoke else 60_000].tolist(),
            "test": list(range(256 if smoke else 10_000)),
        }
    if name == "cifar10":
        indices = torch.randperm(50_000, generator=torch.Generator().manual_seed(SPLIT_SEED))
        return {
            "train": indices[: 1_024 if smoke else 45_000].tolist(),
            "validation": indices[45_000 : 45_256 if smoke else 50_000].tolist(),
            "test": list(range(256 if smoke else 10_000)),
        }
    raise ValueError(f"Unsupported dataset: {dataset_name}")


class InMemoryImageDataset(Dataset):
    """Pre-converted [0, 1] float32 image tensor dataset matching ToTensor() bit-for-bit."""

    def __init__(self, images: torch.Tensor, targets: list[int]) -> None:
        self.images = images
        self.targets = targets

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return self.images[idx], self.targets[idx]


def load_raw_datasets(
    dataset_name: str,
    data_dir: Path,
    download: bool = True,
) -> tuple[Dataset, Dataset]:
    """Load official (train, test) datasets into [0, 1] float32 tensors without normalization."""
    name = dataset_name.lower()
    data_dir = Path(data_dir)
    if name == "mnist":
        tr_raw = MNIST(data_dir, train=True, download=download)
        te_raw = MNIST(data_dir, train=False, download=download)
        tr_imgs = tr_raw.data.unsqueeze(1).float().div_(255.0)
        te_imgs = te_raw.data.unsqueeze(1).float().div_(255.0)
        return (
            InMemoryImageDataset(tr_imgs, tr_raw.targets.tolist()),
            InMemoryImageDataset(te_imgs, te_raw.targets.tolist()),
        )
    if name == "cifar10":
        tr_raw = CIFAR10(data_dir, train=True, download=download)
        te_raw = CIFAR10(data_dir, train=False, download=download)
        tr_imgs = torch.from_numpy(tr_raw.data).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
        te_imgs = torch.from_numpy(te_raw.data).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
        return (
            InMemoryImageDataset(tr_imgs, [int(t) for t in tr_raw.targets]),
            InMemoryImageDataset(te_imgs, [int(t) for t in te_raw.targets]),
        )
    raise ValueError(f"Unsupported dataset: {dataset_name}")


class TensorAugmentDataset(Dataset):
    """Apply tensor-level augmentation (e.g., RandomCrop/Flip) while preserving [0, 1]."""

    def __init__(self, base: Dataset, transform: Compose) -> None:
        self.base = base
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        image, label = self.base[idx]
        return self.transform(image), int(label)


def make_cifar10_augment() -> Compose:
    return Compose([RandomCrop(32, padding=4), RandomHorizontalFlip()])


def get_targets(dataset: Dataset) -> list[int]:
    """Extract integer class labels from a dataset or Subset without loading images."""
    if isinstance(dataset, Subset):
        base_targets = get_targets(dataset.dataset)
        return [int(base_targets[i]) for i in dataset.indices]
    if hasattr(dataset, "targets"):
        raw = dataset.targets
        if isinstance(raw, torch.Tensor):
            return raw.tolist()
        return [int(t) for t in raw]
    return [int(dataset[i][1]) for i in range(len(dataset))]


def make_stratified_indices(
    targets: Sequence[int],
    total_samples: int,
    num_classes: int = 10,
    seed: int = SPLIT_SEED,
) -> list[int]:
    """Deterministically sample class-balanced indices from a label sequence."""
    n = len(targets)
    if total_samples >= n:
        return list(range(n))

    per_class = total_samples // num_classes
    remainder = total_samples % num_classes
    gen = torch.Generator().manual_seed(seed)

    by_class: list[list[int]] = [[] for _ in range(num_classes)]
    for idx, label in enumerate(targets):
        by_class[int(label)].append(idx)

    selected: list[int] = []
    for cls in range(num_classes):
        pool = by_class[cls]
        k = min(per_class + (1 if cls < remainder else 0), len(pool))
        perm = torch.randperm(len(pool), generator=gen)[:k].tolist()
        selected.extend(pool[p] for p in perm)

    # Interleave deterministically by shuffling the combined selected indices
    order = torch.randperm(len(selected), generator=gen).tolist()
    return [selected[i] for i in order]
