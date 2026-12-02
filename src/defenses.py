"""Defenses: L2-PGD Adversarial Training (RQ4) and Fine-Pruning / Clean Fine-Tuning (RQ5)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .badnets import TriggerSpec, evaluate_triggered
from .cw_attack import evaluate_cw_attack
from .models import get_last_conv_and_relu, make_model
from .pgd_attack import evaluate_pgd_l2, pgd_l2_attack_batch
from .train import evaluate_classifier
from .utils import (
    atomic_torch_save,
    env_metadata,
    load_json,
    make_loader,
    save_json,
    set_seed,
)


# ---------------------------------------------------------------------------
# RQ4: L2-PGD Adversarial Training
# ---------------------------------------------------------------------------


def train_l2_adversarial_model(
    dataset_name: str,
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    run_dir: Path,
    seed: int = 0,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 0.001,
    train_eps: float = 1.5,
    train_pgd_steps: int = 10,
    train_pgd_alpha: float | None = None,
    device: torch.device | None = None,
    splits: dict[str, Any] | None = None,
    skip_if_exists: bool = True,
) -> dict[str, Any]:
    """Train a classifier with untargeted L2-PGD adversarial training."""
    run_dir = Path(run_dir)
    metrics_path = run_dir / "metrics.json"
    checkpoint_path = run_dir / "best.pt"
    if skip_if_exists and metrics_path.is_file() and checkpoint_path.is_file():
        print(f"[SKIP] Reusing completed AT run: {run_dir}", flush=True)
        return load_json(metrics_path)

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    alpha = float(train_pgd_alpha) if train_pgd_alpha is not None else (2.5 * float(train_eps) / max(train_pgd_steps, 1))
    config = {
        "defense": "l2_pgd_adversarial_training",
        "dataset": dataset_name.lower(),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "train_eps": train_eps,
        "train_pgd_steps": train_pgd_steps,
        "train_pgd_alpha": alpha,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "test_samples": len(test_dataset),
        **env_metadata(device),
    }
    save_json(run_dir / "config.json", config)
    if splits is not None:
        save_json(run_dir / "split.json", splits)

    pin = device.type == "cuda"
    train_loader = make_loader(train_dataset, batch_size, shuffle=True, seed=seed, pin_memory=pin)
    val_loader = make_loader(val_dataset, batch_size, shuffle=False, pin_memory=pin)
    test_loader = make_loader(test_dataset, batch_size, shuffle=False, pin_memory=pin)

    model = make_model(dataset_name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_epoch = 0
    best_val_robust = -1.0
    total_start = perf_counter()

    with (run_dir / "history.jsonl").open("w", encoding="utf-8") as hist_f:
        for epoch in range(1, epochs + 1):
            t0 = perf_counter()
            total_loss = 0.0
            adv_correct = 0
            total_n = 0

            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                adv_images, _ = pgd_l2_attack_batch(
                    model,
                    images,
                    labels,
                    eps=train_eps,
                    steps=train_pgd_steps,
                    alpha=alpha,
                    targeted=False,
                    random_start=True,
                )
                model.train()
                optimizer.zero_grad(set_to_none=True)
                logits = model(adv_images)
                loss = F.cross_entropy(logits, labels)
                loss.backward()
                optimizer.step()

                bs = labels.numel()
                total_n += bs
                total_loss += float(loss.detach().item()) * bs
                adv_correct += int((logits.detach().argmax(dim=1) == labels).sum().item())

            val_clean = evaluate_classifier(model, val_loader, device)
            # Evaluate validation robust accuracy under the training-radius L2-PGD.
            val_rob_correct = 0
            val_total = 0
            for v_imgs, v_lbls in val_loader:
                v_imgs = v_imgs.to(device, non_blocking=True)
                v_lbls = v_lbls.to(device, non_blocking=True)
                v_adv, _ = pgd_l2_attack_batch(
                    model,
                    v_imgs,
                    v_lbls,
                    eps=train_eps,
                    steps=train_pgd_steps,
                    alpha=alpha,
                    targeted=False,
                    random_start=False,
                )
                with torch.no_grad():
                    model.eval()
                    v_preds = model(v_adv).argmax(dim=1)
                    val_rob_correct += int((v_preds == v_lbls).sum().item())
                    val_total += v_lbls.numel()
            val_rob_acc = float(val_rob_correct / max(val_total, 1))
            elapsed = perf_counter() - t0

            record = {
                "epoch": epoch,
                "train_adv_loss": total_loss / max(total_n, 1),
                "train_adv_accuracy": adv_correct / max(total_n, 1),
                "validation_clean": val_clean,
                "validation_robust_accuracy": val_rob_acc,
                "seconds": elapsed,
            }
            if val_rob_acc > best_val_robust:
                best_val_robust = val_rob_acc
                best_epoch = epoch
                atomic_torch_save(model.state_dict(), checkpoint_path)
            hist_f.write(json.dumps(record) + "\n")
            hist_f.flush()
            print(
                f"[{run_dir.name}] Epoch {epoch:02d}/{epochs} | "
                f"train_adv {record['train_adv_accuracy']:.2%} | "
                f"val_clean {val_clean['accuracy']:.2%} | "
                f"val_rob {val_rob_acc:.2%} | {elapsed:.1f}s",
                flush=True,
            )

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    test_clean = evaluate_classifier(model, test_loader, device, detailed=True)
    metrics = {
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "best_epoch": best_epoch,
        "best_validation_robust_accuracy": best_val_robust,
        "total_train_seconds": perf_counter() - total_start,
        "test_clean": test_clean,
    }
    save_json(metrics_path, metrics)
    print(
        f"[{run_dir.name}] AT Done | best_epoch={best_epoch} | "
        f"test_clean={test_clean['accuracy']:.2%} | val_rob={best_val_robust:.2%}",
        flush=True,
    )
    return metrics


def evaluate_at_robustness(
    model: nn.Module,
    test_dataset: Dataset,
    candidate_indices: Sequence[int],
    run_dir: Path,
    device: torch.device,
    eps_budget: float = 1.5,
    pgd_steps: int = 40,
    cw_max_iterations: int = 500,
    cw_binary_search_steps: int = 9,
    batch_size: int = 32,
    seed: int = 0,
    skip_if_exists: bool = True,
) -> dict[str, Any]:
    """RQ4 white-box robustness evaluation on FULL candidate set (never dropping misclassified samples).

    Computes:
      1. Untargeted L2-PGD (eps=eps_budget) on full candidate set
      2. Untargeted CW-L2 on full candidate set (checked within eps_budget)
      3. Worst-case union robust accuracy within eps_budget across PGD + CW
      4. Targeted CW-L2 ASR on originally-correct samples (reported separately per plan)
    """
    run_dir = Path(run_dir)
    out_path = run_dir / "robustness_summary.json"
    if skip_if_exists and out_path.is_file():
        print(f"[SKIP] Reusing completed robustness suite: {out_path}", flush=True)
        return load_json(out_path)

    run_dir.mkdir(parents=True, exist_ok=True)
    pgd_un = evaluate_pgd_l2(
        model=model,
        dataset=test_dataset,
        candidate_indices=candidate_indices,
        run_dir=run_dir / "pgd_untargeted",
        device=device,
        eps=eps_budget,
        steps=pgd_steps,
        targeted=False,
        filter_correct=False,
        batch_size=max(batch_size, 64),
        seed=seed,
        skip_if_exists=skip_if_exists,
    )
    cw_un = evaluate_cw_attack(
        model=model,
        dataset=test_dataset,
        candidate_indices=candidate_indices,
        run_dir=run_dir / "cw_untargeted",
        device=device,
        targeted=False,
        filter_correct=False,
        kappa=0.0,
        binary_search_steps=cw_binary_search_steps,
        max_iterations=cw_max_iterations,
        batch_size=batch_size,
        seed=seed,
        skip_if_exists=skip_if_exists,
    )
    cw_tgt = evaluate_cw_attack(
        model=model,
        dataset=test_dataset,
        candidate_indices=candidate_indices,
        run_dir=run_dir / "cw_targeted",
        device=device,
        targeted=True,
        filter_correct=True,
        kappa=0.0,
        binary_search_steps=cw_binary_search_steps,
        max_iterations=cw_max_iterations,
        batch_size=batch_size,
        seed=seed,
        skip_if_exists=skip_if_exists,
    )

    # Combine per-sample untargeted results to compute worst-case union robust accuracy within eps_budget.
    import csv

    with (run_dir / "pgd_untargeted" / "per_sample.csv").open(encoding="utf-8") as f:
        pgd_rows = list(csv.DictReader(f))
    with (run_dir / "cw_untargeted" / "per_sample.csv").open(encoding="utf-8") as f:
        cw_rows = list(csv.DictReader(f))

    n_total = len(pgd_rows)
    clean_correct = 0
    pgd_robust = 0
    cw_budget_robust = 0
    union_budget_robust = 0

    for pr, cr in zip(pgd_rows, cw_rows):
        is_clean_ok = int(pr["pred_clean"]) == int(pr["true_label"])
        if not is_clean_ok:
            continue
        clean_correct += 1
        pgd_ok = int(pr["pred_adv"]) == int(pr["true_label"])
        cw_broken_in_budget = (
            int(cr["success"]) == 1 and cr["l2"] != "" and float(cr["l2"]) <= float(eps_budget)
        )
        cw_ok = not cw_broken_in_budget
        if pgd_ok:
            pgd_robust += 1
        if cw_ok:
            cw_budget_robust += 1
        if pgd_ok and cw_ok:
            union_budget_robust += 1

    summary = {
        "eps_budget": eps_budget,
        "n_candidates": n_total,
        "clean_accuracy": float(clean_correct / max(n_total, 1)),
        "pgd_untargeted_robust_accuracy": float(pgd_robust / max(n_total, 1)),
        "cw_untargeted_budget_robust_accuracy": float(cw_budget_robust / max(n_total, 1)),
        "worst_case_union_robust_accuracy": float(union_budget_robust / max(n_total, 1)),
        "cw_untargeted_l2_mean": cw_un["l2_success_only"]["mean"],
        "cw_untargeted_l2_median": cw_un["l2_success_only"]["median"],
        "cw_targeted_asr": cw_tgt["asr"],
        "cw_targeted_l2_mean": cw_tgt["l2_success_only"]["mean"],
        "cw_targeted_l2_median": cw_tgt["l2_success_only"]["median"],
        "details": {
            "pgd_untargeted": str(run_dir / "pgd_untargeted" / "summary.json"),
            "cw_untargeted": str(run_dir / "cw_untargeted" / "summary.json"),
            "cw_targeted": str(run_dir / "cw_targeted" / "summary.json"),
        },
    }
    save_json(out_path, summary)
    print(
        f"[{run_dir.name}] Robustness (eps={eps_budget}) | Clean={summary['clean_accuracy']:.2%} | "
        f"PGD_rob={summary['pgd_untargeted_robust_accuracy']:.2%} | "
        f"Union_rob={summary['worst_case_union_robust_accuracy']:.2%} | "
        f"CW_tgt_ASR={summary['cw_targeted_asr']:.2%}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# RQ5: Backdoor Defense — Clean Fine-Tuning vs Fine-Pruning
# ---------------------------------------------------------------------------


@torch.no_grad()
def compute_last_conv_activations(
    model: nn.Sequential,
    defense_dataset: Dataset,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[torch.Tensor, int]:
    """Compute per-channel mean post-ReLU activation of the last Conv2d layer on clean defense data."""
    model.eval()
    conv_idx, conv_layer, relu_layer = get_last_conv_and_relu(model)
    num_channels = conv_layer.out_channels
    act_sum = torch.zeros(num_channels, dtype=torch.float64, device=device)
    sample_count = 0

    def hook(_module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
        nonlocal sample_count
        # output shape: (B, C, H, W)
        act_sum.add_(output.detach().double().mean(dim=(2, 3)).sum(dim=0))
        sample_count += output.size(0)

    handle = relu_layer.register_forward_hook(hook)
    try:
        loader = make_loader(defense_dataset, batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"))
        for imgs, _ in loader:
            model(imgs.to(device, non_blocking=True))
    finally:
        handle.remove()

    mean_acts = (act_sum / max(sample_count, 1)).cpu().float()
    return mean_acts, conv_idx


def apply_channel_prune_mask(model: nn.Sequential, conv_idx: int, pruned_channels: Sequence[int]) -> None:
    """Zero weights and bias of pruned output channels in the target Conv2d layer (in-place)."""
    if not pruned_channels:
        return
    conv: nn.Conv2d = model[conv_idx]  # type: ignore[assignment]
    idx_tensor = torch.tensor(list(pruned_channels), dtype=torch.long, device=conv.weight.device)
    with torch.no_grad():
        conv.weight[idx_tensor] = 0.0
        if conv.bias is not None:
            conv.bias[idx_tensor] = 0.0


def finetune_with_prune_mask(
    base_model: nn.Sequential,
    conv_idx: int,
    pruned_channels: Sequence[int],
    defense_dataset: Dataset,
    val_dataset: Dataset,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 0.0005,
    seed: int = 0,
) -> tuple[nn.Sequential, float, list[dict[str, Any]]]:
    """Fine-tune a (possibly pruned) model on clean defense data while keeping pruned channels zeroed."""
    set_seed(seed)
    model = copy.deepcopy(base_model).to(device)
    apply_channel_prune_mask(model, conv_idx, pruned_channels)

    pin = device.type == "cuda"
    def_loader = make_loader(defense_dataset, batch_size=batch_size, shuffle=True, seed=seed, pin_memory=pin)
    val_loader = make_loader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for imgs, lbls in def_loader:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(imgs), lbls)
            loss.backward()
            optimizer.step()
            # Keep pruned channels strictly masked at zero after every update.
            apply_channel_prune_mask(model, conv_idx, pruned_channels)
            total_loss += float(loss.detach().item()) * lbls.numel()
            total_n += lbls.numel()

        val_m = evaluate_classifier(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(total_n, 1),
                "val_accuracy": val_m["accuracy"],
            }
        )
        if val_m["accuracy"] > best_val_acc:
            best_val_acc = val_m["accuracy"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    apply_channel_prune_mask(model, conv_idx, pruned_channels)
    model.eval()
    return model, best_val_acc, history


def run_fine_pruning_defense(
    backdoor_model: nn.Sequential,
    defense_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    trigger: TriggerSpec,
    run_dir: Path,
    device: torch.device,
    prune_ratios: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
    ft_epochs: int = 5,
    ft_lr: float = 0.0005,
    batch_size: int = 128,
    max_val_ca_drop: float = 0.02,
    seed: int = 0,
    mapping: str = "all_to_all",
    skip_if_exists: bool = True,
) -> dict[str, Any]:
    """RQ5: Compare Untreated vs Clean Fine-Tuning Only (k=0) vs Fine-Pruning on the same backdoor checkpoint.

    Model selection strictly uses clean validation accuracy (max_val_ca_drop constraint);
    test ASR is recorded for evaluation only and never used for hyperparameter selection.
    """
    run_dir = Path(run_dir)
    out_path = run_dir / "fine_pruning_summary.json"
    if skip_if_exists and out_path.is_file():
        print(f"[SKIP] Reusing completed Fine-Pruning run: {out_path}", flush=True)
        return load_json(out_path)

    run_dir.mkdir(parents=True, exist_ok=True)
    pin = device.type == "cuda"
    val_loader = make_loader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin)
    test_loader = make_loader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin)

    # 1. Untreated baseline
    untreated_val = evaluate_classifier(backdoor_model, val_loader, device)
    untreated_test_ca = evaluate_classifier(backdoor_model, test_loader, device)
    untreated_test_trig = evaluate_triggered(backdoor_model, test_dataset, trigger, device, batch_size, mapping=mapping)

    # 2. Compute clean activations of last conv layer
    mean_acts, conv_idx = compute_last_conv_activations(backdoor_model, defense_dataset, device, batch_size)
    num_channels = int(mean_acts.numel())
    channel_order = torch.argsort(mean_acts, descending=False).tolist()  # lowest activation first

    # Deduplicate integer channel counts corresponding to requested ratios.
    seen_counts: set[int] = set()
    prune_schedule: list[tuple[float, int]] = []
    for r in prune_ratios:
        k = min(int(round(r * num_channels)), num_channels - 1)
        if k not in seen_counts:
            seen_counts.add(k)
            prune_schedule.append((float(k / num_channels), k))

    curve: list[dict[str, Any]] = []
    ft_models: dict[int, nn.Sequential] = {}

    for actual_ratio, k in prune_schedule:
        pruned_channels = channel_order[:k]

        # 3a. Prune-only evaluation (before fine-tuning)
        pruned_only = copy.deepcopy(backdoor_model).to(device)
        apply_channel_prune_mask(pruned_only, conv_idx, pruned_channels)
        po_val = evaluate_classifier(pruned_only, val_loader, device)
        po_test_ca = evaluate_classifier(pruned_only, test_loader, device)
        po_test_trig = evaluate_triggered(pruned_only, test_dataset, trigger, device, batch_size, mapping=mapping)

        # 3b. Fine-tune on clean defense set (k=0 is Clean Fine-Tuning Only control)
        ft_model, ft_best_val, ft_hist = finetune_with_prune_mask(
            base_model=backdoor_model,
            conv_idx=conv_idx,
            pruned_channels=pruned_channels,
            defense_dataset=defense_dataset,
            val_dataset=val_dataset,
            device=device,
            epochs=ft_epochs,
            batch_size=batch_size,
            lr=ft_lr,
            seed=seed,
        )
        ft_test_ca = evaluate_classifier(ft_model, test_loader, device)
        ft_test_trig = evaluate_triggered(ft_model, test_dataset, trigger, device, batch_size, mapping=mapping)
        ft_models[k] = ft_model

        entry = {
            "pruned_channels_count": k,
            "total_channels": num_channels,
            "prune_ratio": actual_ratio,
            "pruned_channel_indices": pruned_channels,
            "prune_only": {
                "val_ca": po_val["accuracy"],
                "test_ca": po_test_ca["accuracy"],
                "test_asr": po_test_trig["asr"],
            },
            "fine_tuned": {
                "val_ca": ft_best_val,
                "test_ca": ft_test_ca["accuracy"],
                "test_asr": ft_test_trig["asr"],
                "history": ft_hist,
            },
        }
        curve.append(entry)
        print(
            f"[{run_dir.name}] Prune {k:02d}/{num_channels} ({actual_ratio:.0%}) | "
            f"PruneOnly CA={po_test_ca['accuracy']:.2%}, ASR={po_test_trig['asr']:.2%} | "
            f"FineTuned CA={ft_test_ca['accuracy']:.2%}, ASR={ft_test_trig['asr']:.2%}",
            flush=True,
        )

    # 4. Select Fine-Pruning operating point using CLEAN VALIDATION ACCURACY ONLY.
    val_threshold = untreated_val["accuracy"] - float(max_val_ca_drop)
    selected_fp = None
    for entry in curve:
        if entry["pruned_channels_count"] > 0 and entry["fine_tuned"]["val_ca"] >= val_threshold:
            selected_fp = entry  # pick largest prune count within clean val CA drop budget
    if selected_fp is None:
        # Fallback to smallest non-zero prune count if all exceeded drop budget.
        non_zero = [e for e in curve if e["pruned_channels_count"] > 0]
        selected_fp = non_zero[0] if non_zero else curve[0]

    ft_only_entry = next(e for e in curve if e["pruned_channels_count"] == 0)

    # Save checkpoints for Clean Fine-Tuning Only (k=0) and selected Fine-Pruning.
    atomic_torch_save(ft_models[0].state_dict(), run_dir / "finetune_only.pt")
    atomic_torch_save(ft_models[selected_fp["pruned_channels_count"]].state_dict(), run_dir / "fine_pruning_selected.pt")

    summary = {
        "run_dir": str(run_dir),
        "conv_layer_index": conv_idx,
        "total_channels": num_channels,
        "channel_mean_activations": [float(v) for v in mean_acts.tolist()],
        "channel_prune_order": channel_order,
        "defense_samples": len(defense_dataset),
        "ft_epochs": ft_epochs,
        "ft_lr": ft_lr,
        "max_val_ca_drop_constraint": max_val_ca_drop,
        "val_ca_selection_threshold": val_threshold,
        "untreated": {
            "val_ca": untreated_val["accuracy"],
            "test_ca": untreated_test_ca["accuracy"],
            "test_asr": untreated_test_trig["asr"],
        },
        "finetune_only": {
            "val_ca": ft_only_entry["fine_tuned"]["val_ca"],
            "test_ca": ft_only_entry["fine_tuned"]["test_ca"],
            "test_asr": ft_only_entry["fine_tuned"]["test_asr"],
        },
        "fine_pruning_selected": {
            "pruned_channels_count": selected_fp["pruned_channels_count"],
            "prune_ratio": selected_fp["prune_ratio"],
            "val_ca": selected_fp["fine_tuned"]["val_ca"],
            "test_ca": selected_fp["fine_tuned"]["test_ca"],
            "test_asr": selected_fp["fine_tuned"]["test_asr"],
        },
        "curve": curve,
    }
    save_json(out_path, summary)
    return summary
