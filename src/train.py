"""Unified classifier training and evaluation loop."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .models import make_model
from .utils import (
    atomic_torch_save,
    env_metadata,
    load_json,
    make_loader,
    save_json,
    set_seed,
)


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 10,
    detailed: bool = False,
) -> dict[str, Any]:
    """Evaluate loss, accuracy, and optionally per-class accuracy & confusion matrix."""
    model.eval()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0
    cm = torch.zeros((num_classes, num_classes), dtype=torch.long) if detailed else None

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        preds = logits.argmax(dim=1)
        bs = labels.numel()
        total += bs
        total_loss += loss.detach() * bs
        correct += (preds == labels).sum()
        if cm is not None:
            for t, p in zip(labels.cpu().tolist(), preds.cpu().tolist()):
                cm[t, p] += 1

    result: dict[str, Any] = {
        "samples": total,
        "correct": int(correct.item()),
        "loss": float(total_loss.item() / max(total, 1)),
        "accuracy": float(correct.item() / max(total, 1)),
    }
    if cm is not None:
        per_class = {}
        for c in range(num_classes):
            row_sum = int(cm[c].sum().item())
            per_class[str(c)] = float(cm[c, c].item() / row_sum) if row_sum > 0 else 0.0
        result["per_class_accuracy"] = per_class
        result["confusion_matrix"] = cm.tolist()
    return result


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, Any]:
    model.train()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        bs = labels.numel()
        total += bs
        total_loss += loss.detach() * bs
        correct += (logits.detach().argmax(dim=1) == labels).sum()
    return {
        "samples": total,
        "correct": int(correct.item()),
        "loss": float(total_loss.item() / max(total, 1)),
        "accuracy": float(correct.item() / max(total, 1)),
    }


def train_model(
    dataset_name: str,
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    run_dir: Path,
    seed: int = 0,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 0.001,
    weight_decay: float = 0.0,
    device: torch.device | None = None,
    extra_config: dict[str, Any] | None = None,
    splits: dict[str, Any] | None = None,
    val_score_fn: Callable[[nn.Module, dict[str, Any]], tuple[float, dict[str, Any]]] | None = None,
    skip_if_exists: bool = True,
) -> dict[str, Any]:
    """Train a clean or poisoned classifier, select best val checkpoint, evaluate test."""
    run_dir = Path(run_dir)
    metrics_path = run_dir / "metrics.json"
    checkpoint_path = run_dir / "best.pt"
    if skip_if_exists and metrics_path.is_file() and checkpoint_path.is_file():
        print(f"[SKIP] Reusing completed run: {run_dir}", flush=True)
        return load_json(metrics_path)

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    config: dict[str, Any] = {
        "dataset": dataset_name.lower(),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "test_samples": len(test_dataset),
        **env_metadata(device),
    }
    if extra_config:
        config.update(extra_config)
    save_json(run_dir / "config.json", config)
    if splits is not None:
        save_json(run_dir / "split.json", splits)

    pin = device.type == "cuda"
    train_loader = make_loader(train_dataset, batch_size, shuffle=True, seed=seed, pin_memory=pin)
    val_loader = make_loader(val_dataset, batch_size, shuffle=False, pin_memory=pin)
    test_loader = make_loader(test_dataset, batch_size, shuffle=False, pin_memory=pin)

    model = make_model(dataset_name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_epoch = 0
    best_val_acc = -1.0
    best_score = -1.0
    total_start = perf_counter()

    with (run_dir / "history.jsonl").open("w", encoding="utf-8") as hist_f:
        for epoch in range(1, epochs + 1):
            t0 = perf_counter()
            train_m = train_one_epoch(model, train_loader, optimizer, device)
            val_m = evaluate_classifier(model, val_loader, device)
            extra_val: dict[str, Any] = {}
            if val_score_fn is not None:
                score, extra_val = val_score_fn(model, val_m)
            else:
                score = val_m["accuracy"]
            elapsed = perf_counter() - t0
            record = {
                "epoch": epoch,
                "train": train_m,
                "validation": val_m,
                **extra_val,
                "selection_score": score,
                "seconds": elapsed,
            }
            if score > best_score:
                best_score = score
                best_val_acc = val_m["accuracy"]
                best_epoch = epoch
                atomic_torch_save(model.state_dict(), checkpoint_path)
            hist_f.write(json.dumps(record) + "\n")
            hist_f.flush()
            extra_str = f" | val_asr {extra_val['val_asr']:.2%}" if "val_asr" in extra_val else ""
            print(
                f"[{run_dir.name}] Epoch {epoch:02d}/{epochs} | "
                f"train {train_m['accuracy']:.2%} (loss {train_m['loss']:.4f}) | "
                f"val {val_m['accuracy']:.2%}{extra_str} | {elapsed:.1f}s",
                flush=True,
            )

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    test_m = evaluate_classifier(model, test_loader, device, detailed=True)
    metrics = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_val_acc,
        "total_train_seconds": perf_counter() - total_start,
        "test": test_m,
    }
    save_json(metrics_path, metrics)
    print(
        f"[{run_dir.name}] Done | best_epoch={best_epoch} | "
        f"test_acc={test_m['accuracy']:.2%} ({test_m['correct']}/{test_m['samples']})",
        flush=True,
    )
    return metrics
