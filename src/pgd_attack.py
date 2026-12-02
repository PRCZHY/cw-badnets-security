"""L2-PGD attack (targeted & untargeted) for CW comparison (RQ2) and adversarial training (RQ4)."""

from __future__ import annotations

import math
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .utils import env_metadata, load_json, save_csv, save_json, set_seed


def project_l2(x_adv: torch.Tensor, x_orig: torch.Tensor, eps: float) -> torch.Tensor:
    """Project x_adv onto the intersection of the L2 ball around x_orig and [0, 1]."""
    delta = x_adv - x_orig
    norms = delta.flatten(1).norm(p=2, dim=1).clamp_min(1e-12)
    factor = (float(eps) / norms).clamp_max(1.0).view(-1, 1, 1, 1)
    return (x_orig + delta * factor).clamp(0.0, 1.0)


def pgd_l2_attack_batch(
    model: nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    eps: float = 2.0,
    steps: int = 40,
    alpha: float | None = None,
    targeted: bool = False,
    random_start: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run L2-PGD on a batch of [0, 1] images."""
    x = images.detach().clamp(0.0, 1.0)
    targets = targets.detach().to(x.device)
    step_size = float(alpha) if alpha is not None else (2.5 * float(eps) / max(steps, 1))

    was_training = model.training
    orig_req_grad = [p.requires_grad for p in model.parameters()]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    t0 = perf_counter()
    try:
        if random_start and eps > 0:
            noise = torch.randn_like(x)
            noise_norms = noise.flatten(1).norm(p=2, dim=1).clamp_min(1e-12)
            # Sample uniformly inside the L2 ball radius.
            radii = torch.rand(x.size(0), device=x.device).pow(1.0 / x[0].numel()) * float(eps)
            x_adv = (x + noise / noise_norms.view(-1, 1, 1, 1) * radii.view(-1, 1, 1, 1)).clamp(0.0, 1.0)
        else:
            x_adv = x.clone()

        for _ in range(steps):
            x_adv = x_adv.detach().requires_grad_(True)
            logits = model(x_adv)
            loss = F.cross_entropy(logits, targets, reduction="sum")
            (grad,) = torch.autograd.grad(loss, [x_adv])
            grad_norms = grad.flatten(1).norm(p=2, dim=1).clamp_min(1e-12)
            grad_unit = grad / grad_norms.view(-1, 1, 1, 1)

            with torch.no_grad():
                if targeted:
                    x_adv = x_adv - step_size * grad_unit
                else:
                    x_adv = x_adv + step_size * grad_unit
                x_adv = project_l2(x_adv, x, eps)
    finally:
        for p, flag in zip(model.parameters(), orig_req_grad):
            p.requires_grad_(flag)
        model.train(was_training)

    return x_adv.detach(), {"steps": steps, "seconds": perf_counter() - t0}


def evaluate_pgd_l2(
    model: nn.Module,
    dataset: Dataset,
    candidate_indices: Sequence[int],
    run_dir: Path,
    device: torch.device,
    eps: float = 2.0,
    steps: int = 40,
    alpha: float | None = None,
    targeted: bool = True,
    filter_correct: bool = True,
    random_start: bool = True,
    batch_size: int = 64,
    seed: int = 0,
    extra_config: dict[str, Any] | None = None,
    skip_if_exists: bool = True,
) -> dict[str, Any]:
    """Evaluate L2-PGD on fixed candidate indices with the same reporting schema as CW-L2."""
    run_dir = Path(run_dir)
    summary_path = run_dir / "summary.json"
    if skip_if_exists and summary_path.is_file():
        print(f"[SKIP] Reusing completed PGD run: {run_dir}", flush=True)
        return load_json(summary_path)

    set_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    cand_indices = [int(i) for i in candidate_indices]
    xs, ys = [], []
    for idx in cand_indices:
        img, lbl = dataset[idx]
        xs.append(img)
        ys.append(int(lbl))
    x_all = torch.stack(xs, dim=0)
    y_all = torch.tensor(ys, dtype=torch.long)

    clean_preds_list = []
    with torch.no_grad():
        for s in range(0, len(cand_indices), max(batch_size, 128)):
            logits = model(x_all[s : s + max(batch_size, 128)].to(device))
            clean_preds_list.append(logits.argmax(dim=1).cpu())
    clean_preds = torch.cat(clean_preds_list, dim=0)
    orig_correct_mask = clean_preds == y_all
    n_candidates = len(cand_indices)
    n_orig_correct = int(orig_correct_mask.sum().item())

    if filter_correct:
        attack_positions = torch.nonzero(orig_correct_mask, as_tuple=False).squeeze(1).tolist()
    else:
        attack_positions = list(range(n_candidates))

    x_attack = x_all[attack_positions]
    y_attack = y_all[attack_positions]
    clean_pred_attack = clean_preds[attack_positions]
    idx_attack = [cand_indices[p] for p in attack_positions]
    targets_attack = (y_attack + 1) % 10 if targeted else y_attack

    step_size = float(alpha) if alpha is not None else (2.5 * float(eps) / max(steps, 1))
    config: dict[str, Any] = {
        "attack": "pgd_l2",
        "targeted": targeted,
        "filter_correct": filter_correct,
        "eps": eps,
        "steps": steps,
        "alpha": step_size,
        "random_start": random_start,
        "batch_size": batch_size,
        "seed": seed,
        "n_candidates": n_candidates,
        "n_originally_correct": n_orig_correct,
        "n_attacked": len(attack_positions),
        **env_metadata(device),
    }
    if extra_config:
        config.update(extra_config)
    save_json(run_dir / "config.json", config)

    adv_batches: list[torch.Tensor] = []
    total_seconds = 0.0
    n_attacked = len(attack_positions)
    for start in range(0, n_attacked, batch_size):
        end = min(start + batch_size, n_attacked)
        adv_b, b_stats = pgd_l2_attack_batch(
            model=model,
            images=x_attack[start:end].to(device),
            targets=targets_attack[start:end].to(device),
            eps=eps,
            steps=steps,
            alpha=step_size,
            targeted=targeted,
            random_start=random_start,
        )
        adv_batches.append(adv_b.cpu())
        total_seconds += b_stats["seconds"]

    x_adv_all = torch.cat(adv_batches, dim=0) if adv_batches else torch.empty_like(x_attack)
    adv_preds_list = []
    with torch.no_grad():
        for s in range(0, n_attacked, max(batch_size, 128)):
            logits = model(x_adv_all[s : s + max(batch_size, 128)].to(device))
            adv_preds_list.append(logits.argmax(dim=1).cpu())
    adv_preds = torch.cat(adv_preds_list, dim=0) if adv_preds_list else torch.empty(0, dtype=torch.long)

    succeeded = (adv_preds == targets_attack) if targeted else (adv_preds != y_attack)
    diff = (x_adv_all - x_attack).flatten(1)
    l2_all = diff.norm(p=2, dim=1) if n_attacked > 0 else torch.empty(0)
    linf_all = diff.abs().max(dim=1).values if n_attacked > 0 else torch.empty(0)

    rows = []
    succ_l2 = []
    succ_linf = []
    for i in range(n_attacked):
        ok = bool(succeeded[i].item())
        l2_v = float(l2_all[i].item())
        linf_v = float(linf_all[i].item())
        if ok:
            succ_l2.append(l2_v)
            succ_linf.append(linf_v)
        rows.append(
            {
                "test_index": idx_attack[i],
                "true_label": int(y_attack[i].item()),
                "target_label": int(targets_attack[i].item()),
                "pred_clean": int(clean_pred_attack[i].item()),
                "pred_adv": int(adv_preds[i].item()),
                "success": int(ok),
                "l2": f"{l2_v:.6f}" if ok else "",
                "linf": f"{linf_v:.6f}" if ok else "",
            }
        )
    save_csv(
        run_dir / "per_sample.csv",
        rows,
        fieldnames=[
            "test_index", "true_label", "target_label", "pred_clean",
            "pred_adv", "success", "l2", "linf",
        ],
    )

    n_success = len(succ_l2)
    still_true = int((adv_preds == y_attack).sum().item()) if n_attacked > 0 else 0
    overall_correct_after = (
        still_true
        if filter_correct
        else int(((adv_preds == y_attack) & (clean_pred_attack == y_attack)).sum().item())
    )

    arr_l2 = np.asarray(succ_l2, dtype=np.float64)
    arr_linf = np.asarray(succ_linf, dtype=np.float64)
    summary = {
        "run_dir": str(run_dir),
        "attack": "pgd_l2",
        "targeted": targeted,
        "filter_correct": filter_correct,
        "eps": eps,
        "steps": steps,
        "alpha": step_size,
        "n_candidates": n_candidates,
        "n_originally_correct": n_orig_correct,
        "clean_accuracy_on_candidates": float(n_orig_correct / max(n_candidates, 1)),
        "n_attacked": n_attacked,
        "n_success": n_success,
        "n_failed": n_attacked - n_success,
        "asr": float(n_success / max(n_attacked, 1)),
        "post_attack_true_accuracy": float(still_true / max(n_attacked, 1)),
        "overall_robust_accuracy_all_candidates": float(overall_correct_after / max(n_candidates, 1)),
        "l2_success_only": {
            "mean": float(arr_l2.mean()) if len(arr_l2) else None,
            "median": float(np.median(arr_l2)) if len(arr_l2) else None,
        },
        "linf_success_only": {
            "mean": float(arr_linf.mean()) if len(arr_linf) else None,
            "median": float(np.median(arr_linf)) if len(arr_linf) else None,
        },
        "total_forward_backward_steps": math.ceil(n_attacked / batch_size) * steps if n_attacked > 0 else 0,
        "total_seconds": total_seconds,
    }
    save_json(summary_path, summary)
    print(
        f"[{run_dir.name}] PGD-L2 (eps={eps}) | ASR={summary['asr']:.2%} "
        f"({n_success}/{n_attacked}) | robust_acc={summary['overall_robust_accuracy_all_candidates']:.2%} "
        f"| {total_seconds:.1f}s",
        flush=True,
    )
    return summary
