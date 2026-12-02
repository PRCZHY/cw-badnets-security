"""Carlini & Wagner L2 attack (PyTorch implementation) and evaluation helpers.

Reference:
    Nicholas Carlini & David Wagner, "Towards Evaluating the Robustness of Neural Networks",
    IEEE S&P 2017 (DOI: 10.1109/SP.2017.49).
"""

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


def cw_f_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    targeted: bool = True,
    kappa: float = 0.0,
) -> torch.Tensor:
    """Compute CW f_6 margin loss per sample.

    Targeted:   f(x') = max(max_{j != t} Z_j - Z_t, -kappa)
    Untargeted: f(x') = max(Z_y - max_{j != y} Z_j, -kappa)
    """
    num_classes = logits.size(1)
    one_hot = F.one_hot(targets, num_classes=num_classes).bool()
    target_logit = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
    other_logit = logits.masked_fill(one_hot, -torch.inf).max(dim=1).values
    margin = (other_logit - target_logit) if targeted else (target_logit - other_logit)
    return torch.clamp(margin, min=-float(kappa))


def is_cw_success(
    logits: torch.Tensor,
    targets: torch.Tensor,
    targeted: bool = True,
    kappa: float = 0.0,
) -> torch.Tensor:
    """Return boolean tensor indicating whether each sample meets the CW success rule."""
    num_classes = logits.size(1)
    one_hot = F.one_hot(targets, num_classes=num_classes).bool()
    target_logit = logits.gather(1, targets.unsqueeze(1)).squeeze(1)
    other_logit = logits.masked_fill(one_hot, -torch.inf).max(dim=1).values
    preds = logits.argmax(dim=1)
    if targeted:
        margin_ok = (target_logit - other_logit) >= float(kappa)
        return (preds == targets) & margin_ok
    margin_ok = (other_logit - target_logit) >= float(kappa)
    return (preds != targets) & margin_ok


def cw_l2_attack_batch(
    model: nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    targeted: bool = True,
    kappa: float = 0.0,
    lr: float = 0.01,
    binary_search_steps: int = 9,
    max_iterations: int = 1000,
    initial_const: float = 1e-3,
    abort_early: bool = True,
    box_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Run CW-L2 attack on a batch of [0, 1] images.

    Returns:
        best_adv: Adversarial images in [0, 1] (failed samples keep original image).
        best_success: Boolean tensor of shape (B,) marking genuine attack successes.
        stats: Dict containing total inner optimization steps and runtime.
    """
    device = images.device
    batch_size = images.size(0)
    x = images.detach().clamp(0.0, 1.0)
    targets = targets.detach().to(device)

    # Smoothly map [0, 1] -> (-1, 1) before atanh to avoid inf gradients at 0 or 1.
    x_safe = x * (1.0 - 2.0 * box_eps) + box_eps
    w_init = torch.atanh(2.0 * x_safe - 1.0)

    lower_bound = torch.zeros(batch_size, device=device)
    upper_bound = torch.full((batch_size,), 1e10, device=device)
    const = torch.full((batch_size,), float(initial_const), device=device)

    o_best_l2 = torch.full((batch_size,), float("inf"), device=device)
    o_best_adv = x.clone()
    o_best_success = torch.zeros(batch_size, dtype=torch.bool, device=device)

    was_training = model.training
    orig_req_grad = [p.requires_grad for p in model.parameters()]
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    total_inner_steps = 0
    t_start = perf_counter()
    check_interval = max(max_iterations // 10, 1)

    try:
        for _outer in range(binary_search_steps):
            w = w_init.clone().detach().requires_grad_(True)
            # Reset Adam state on every outer binary-search step.
            optimizer = torch.optim.Adam([w], lr=lr)

            best_l2 = torch.full((batch_size,), float("inf"), device=device)
            best_success = torch.zeros(batch_size, dtype=torch.bool, device=device)
            prev_loss = float("inf")

            for step in range(max_iterations):
                optimizer.zero_grad(set_to_none=True)
                x_adv = 0.5 * (torch.tanh(w) + 1.0)
                logits = model(x_adv)
                l2_sq = (x_adv - x).flatten(1).square().sum(dim=1)
                f_val = cw_f_loss(logits, targets, targeted=targeted, kappa=kappa)
                # Sum across batch so per-sample Adam updates are invariant to batch_size.
                loss = (l2_sq + const * f_val).sum()
                loss.backward()
                optimizer.step()
                total_inner_steps += 1

                with torch.no_grad():
                    l2 = l2_sq.detach().sqrt()
                    succeeded = is_cw_success(logits.detach(), targets, targeted=targeted, kappa=kappa)

                    better_inner = succeeded & (l2 < best_l2)
                    best_l2 = torch.where(better_inner, l2, best_l2)
                    best_success = best_success | succeeded

                    better_overall = succeeded & (l2 < o_best_l2)
                    if better_overall.any():
                        o_best_l2 = torch.where(better_overall, l2, o_best_l2)
                        o_best_adv = torch.where(
                            better_overall.view(-1, 1, 1, 1),
                            x_adv.detach(),
                            o_best_adv,
                        )
                        o_best_success = o_best_success | better_overall

                if abort_early and max_iterations >= 20 and (step + 1) % check_interval == 0:
                    cur_loss = float(loss.item())
                    if cur_loss > prev_loss * 0.9999:
                        break
                    prev_loss = cur_loss

            # Per-sample binary search update on c.
            with torch.no_grad():
                for i in range(batch_size):
                    if best_success[i]:
                        upper_bound[i] = torch.minimum(upper_bound[i], const[i])
                        if upper_bound[i] < 1e9:
                            const[i] = 0.5 * (lower_bound[i] + upper_bound[i])
                    else:
                        lower_bound[i] = torch.maximum(lower_bound[i], const[i])
                        if upper_bound[i] < 1e9:
                            const[i] = 0.5 * (lower_bound[i] + upper_bound[i])
                        else:
                            const[i] = const[i] * 10.0
    finally:
        for p, flag in zip(model.parameters(), orig_req_grad):
            p.requires_grad_(flag)
        model.train(was_training)

    stats = {
        "inner_steps": total_inner_steps,
        "seconds": perf_counter() - t_start,
    }
    return o_best_adv.detach(), o_best_success.detach(), stats


def _summary_stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "std": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def evaluate_cw_attack(
    model: nn.Module,
    dataset: Dataset,
    candidate_indices: Sequence[int],
    run_dir: Path,
    device: torch.device,
    targeted: bool = True,
    filter_correct: bool = True,
    kappa: float = 0.0,
    lr: float = 0.01,
    binary_search_steps: int = 9,
    max_iterations: int = 1000,
    initial_const: float = 1e-3,
    batch_size: int = 32,
    abort_early: bool = True,
    seed: int = 0,
    save_examples_count: int = 40,
    extra_config: dict[str, Any] | None = None,
    skip_if_exists: bool = True,
) -> dict[str, Any]:
    """Run CW-L2 on fixed test candidate indices, verify re-inference & 8-bit quantization, and log."""
    run_dir = Path(run_dir)
    summary_path = run_dir / "summary.json"
    if skip_if_exists and summary_path.is_file():
        print(f"[SKIP] Reusing completed CW run: {run_dir}", flush=True)
        return load_json(summary_path)

    set_seed(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    # Load candidate tensors deterministically.
    cand_indices = [int(i) for i in candidate_indices]
    xs, ys = [], []
    for idx in cand_indices:
        img, lbl = dataset[idx]
        xs.append(img)
        ys.append(int(lbl))
    x_all = torch.stack(xs, dim=0)
    y_all = torch.tensor(ys, dtype=torch.long)

    # Clean predictions on candidate pool.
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

    config: dict[str, Any] = {
        "attack": "cw_l2",
        "targeted": targeted,
        "filter_correct": filter_correct,
        "kappa": kappa,
        "lr": lr,
        "binary_search_steps": binary_search_steps,
        "max_iterations": max_iterations,
        "initial_const": initial_const,
        "batch_size": batch_size,
        "abort_early": abort_early,
        "seed": seed,
        "n_candidates": n_candidates,
        "n_originally_correct": n_orig_correct,
        "n_attacked": len(attack_positions),
        **env_metadata(device),
    }
    if extra_config:
        config.update(extra_config)
    save_json(run_dir / "config.json", config)

    # Run CW-L2 in batches.
    adv_batches: list[torch.Tensor] = []
    succ_batches: list[torch.Tensor] = []
    total_inner_steps = 0
    total_seconds = 0.0
    n_attacked = len(attack_positions)
    num_batches = math.ceil(n_attacked / batch_size) if n_attacked > 0 else 0

    for b_idx, start in enumerate(range(0, n_attacked, batch_size), start=1):
        end = min(start + batch_size, n_attacked)
        xb = x_attack[start:end].to(device)
        tb = targets_attack[start:end].to(device)
        adv_b, succ_b, b_stats = cw_l2_attack_batch(
            model=model,
            images=xb,
            targets=tb,
            targeted=targeted,
            kappa=kappa,
            lr=lr,
            binary_search_steps=binary_search_steps,
            max_iterations=max_iterations,
            initial_const=initial_const,
            abort_early=abort_early,
        )
        adv_batches.append(adv_b.cpu())
        succ_batches.append(succ_b.cpu())
        total_inner_steps += b_stats["inner_steps"]
        total_seconds += b_stats["seconds"]
        if b_idx == 1 or b_idx == num_batches or b_idx % max(num_batches // 5, 1) == 0:
            print(
                f"[{run_dir.name}] Batch {b_idx}/{num_batches} | "
                f"batch_succ={succ_b.float().mean().item():.1%} | "
                f"elapsed={total_seconds:.1f}s",
                flush=True,
            )

    x_adv_all = torch.cat(adv_batches, dim=0) if adv_batches else torch.empty_like(x_attack)
    opt_succ_all = torch.cat(succ_batches, dim=0) if succ_batches else torch.empty(0, dtype=torch.bool)

    # Strict re-inference verification (float & 8-bit PNG quantized).
    adv_preds_list, adv_ok_list = [], []
    q8_preds_list, q8_ok_list = [], []
    with torch.no_grad():
        for s in range(0, n_attacked, max(batch_size, 128)):
            e = min(s + max(batch_size, 128), n_attacked)
            xa = x_adv_all[s:e].to(device)
            ta = targets_attack[s:e].to(device)
            logits_a = model(xa)
            adv_preds_list.append(logits_a.argmax(dim=1).cpu())
            adv_ok_list.append(is_cw_success(logits_a, ta, targeted=targeted, kappa=kappa).cpu())

            xq = torch.round(xa * 255.0).clamp(0.0, 255.0) / 255.0
            logits_q = model(xq)
            q8_preds_list.append(logits_q.argmax(dim=1).cpu())
            q8_ok_list.append(is_cw_success(logits_q, ta, targeted=targeted, kappa=0.0).cpu())

    adv_preds = torch.cat(adv_preds_list, dim=0) if adv_preds_list else torch.empty(0, dtype=torch.long)
    verified_succ = (
        (torch.cat(adv_ok_list, dim=0) & opt_succ_all) if adv_ok_list else torch.empty(0, dtype=torch.bool)
    )
    q8_preds = torch.cat(q8_preds_list, dim=0) if q8_preds_list else torch.empty(0, dtype=torch.long)
    q8_succ = torch.cat(q8_ok_list, dim=0) if q8_ok_list else torch.empty(0, dtype=torch.bool)

    diff = (x_adv_all - x_attack).flatten(1)
    l2_all = diff.norm(p=2, dim=1) if n_attacked > 0 else torch.empty(0)
    linf_all = diff.abs().max(dim=1).values if n_attacked > 0 else torch.empty(0)
    rms_all = (l2_all / math.sqrt(x_attack[0].numel())) if n_attacked > 0 else torch.empty(0)

    rows: list[dict[str, Any]] = []
    succ_l2: list[float] = []
    succ_linf: list[float] = []
    succ_rms: list[float] = []

    for i in range(n_attacked):
        ok = bool(verified_succ[i].item())
        l2_v = float(l2_all[i].item())
        linf_v = float(linf_all[i].item())
        rms_v = float(rms_all[i].item())
        if ok:
            succ_l2.append(l2_v)
            succ_linf.append(linf_v)
            succ_rms.append(rms_v)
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
                "rms": f"{rms_v:.6f}" if ok else "",
                "pred_adv_q8": int(q8_preds[i].item()),
                "success_q8": int(bool(q8_succ[i].item()) and ok),
            }
        )

    save_csv(
        run_dir / "per_sample.csv",
        rows,
        fieldnames=[
            "test_index",
            "true_label",
            "target_label",
            "pred_clean",
            "pred_adv",
            "success",
            "l2",
            "linf",
            "rms",
            "pred_adv_q8",
            "success_q8",
        ],
    )

    n_success = len(succ_l2)
    n_failed = n_attacked - n_success
    still_true = int((adv_preds == y_attack).sum().item()) if n_attacked > 0 else 0
    q8_success_count = int((q8_succ & verified_succ).sum().item()) if n_attacked > 0 else 0

    # Overall robust accuracy over the ENTIRE candidate pool (for RQ4: misclassified clean samples
    # are never dropped from the denominator).
    if filter_correct:
        # Unattacked samples were already misclassified cleanly -> count 0 correct after attack.
        overall_correct_after = still_true
    else:
        overall_correct_after = int(((adv_preds == y_attack) & (clean_pred_attack == y_attack)).sum().item())

    summary = {
        "run_dir": str(run_dir),
        "attack": "cw_l2",
        "targeted": targeted,
        "filter_correct": filter_correct,
        "kappa": kappa,
        "max_iterations": max_iterations,
        "binary_search_steps": binary_search_steps,
        "n_candidates": n_candidates,
        "n_originally_correct": n_orig_correct,
        "clean_accuracy_on_candidates": float(n_orig_correct / max(n_candidates, 1)),
        "n_attacked": n_attacked,
        "n_success": n_success,
        "n_failed": n_failed,
        "asr": float(n_success / max(n_attacked, 1)),
        "post_attack_true_accuracy": float(still_true / max(n_attacked, 1)),
        "overall_robust_accuracy_all_candidates": float(overall_correct_after / max(n_candidates, 1)),
        "q8_success_count": q8_success_count,
        "q8_asr": float(q8_success_count / max(n_attacked, 1)),
        "l2_success_only": _summary_stats(succ_l2),
        "linf_success_only": _summary_stats(succ_linf),
        "rms_success_only": _summary_stats(succ_rms),
        "total_inner_steps": total_inner_steps,
        "total_seconds": total_seconds,
        "seconds_per_sample": float(total_seconds / max(n_attacked, 1)),
    }
    save_json(summary_path, summary)

    # Save a compact bundle of clean/adv examples (including failures if any) for plotting/inspection.
    k_save = min(save_examples_count, n_attacked)
    if k_save > 0:
        torch.save(
            {
                "test_indices": idx_attack[:k_save],
                "x_clean": x_attack[:k_save],
                "x_adv": x_adv_all[:k_save],
                "y_true": y_attack[:k_save],
                "y_target": targets_attack[:k_save],
                "pred_adv": adv_preds[:k_save],
                "success": verified_succ[:k_save],
                "l2": l2_all[:k_save],
            },
            run_dir / "examples.pt",
        )

    l2_mean = summary["l2_success_only"]["mean"]
    l2_str = f"{l2_mean:.4f}" if l2_mean is not None else "N/A"
    print(
        f"[{run_dir.name}] Done | ASR={summary['asr']:.2%} ({n_success}/{n_attacked}) | "
        f"L2_mean={l2_str} | failed={n_failed} | {total_seconds:.1f}s",
        flush=True,
    )
    return summary
