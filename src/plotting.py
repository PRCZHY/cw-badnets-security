"""Aggregate multi-seed experiment logs and generate report figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .utils import load_json, save_json


def _mean_std(vals: list[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return {"n": 0, "mean": None, "std": None}
    arr = np.asarray(clean, dtype=np.float64)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"n": len(clean), "mean": float(arr.mean()), "std": std}


def _fmt_pct(stat: dict[str, Any]) -> str:
    if stat["mean"] is None:
        return "N/A"
    if stat["n"] > 1:
        return f"{stat['mean'] * 100:.2f}% ± {stat['std'] * 100:.2f}%"
    return f"{stat['mean'] * 100:.2f}%"


def _fmt_num(stat: dict[str, Any], digits: int = 3) -> str:
    if stat["mean"] is None:
        return "N/A"
    if stat["n"] > 1:
        return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"
    return f"{stat['mean']:.{digits}f}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def plot_training_curves(results_dir: Path, fig_dir: Path) -> Path | None:
    """Plot clean MNIST and CIFAR-10 training/validation curves if available."""
    datasets = []
    for ds in ("mnist", "cifar10"):
        hist_files = sorted((results_dir / ds / "clean").glob("seed*/history.jsonl"))
        if hist_files:
            datasets.append((ds.upper(), hist_files))
    if not datasets:
        return None

    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.2), squeeze=False)
    for col, (title, files) in enumerate(datasets):
        ax = axes[0, col]
        for f in files:
            seed_name = f.parent.name
            rows = _read_jsonl(f)
            ep = [r["epoch"] for r in rows]
            tr = [r["train"]["accuracy"] * 100 for r in rows]
            va = [r["validation"]["accuracy"] * 100 for r in rows]
            ax.plot(ep, tr, linestyle="--", alpha=0.65, label=f"{seed_name} train")
            ax.plot(ep, va, marker="o", markersize=3, label=f"{seed_name} val")
        ax.set_title(f"{title} Clean Training Curve")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)

    out = fig_dir / "fig1_training_curves.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_cw_examples(
    examples_pt: Path,
    out_path: Path,
    n_show: int = 6,
    title: str = "CW-L2 Targeted Attack Visual Examples",
) -> Path | None:
    """Plot Original / CW-L2 Adversarial / Amplified Perturbation grid."""
    if not examples_pt.is_file():
        return None
    bundle = torch.load(examples_pt, map_location="cpu", weights_only=True)
    x_clean = bundle["x_clean"]
    x_adv = bundle["x_adv"]
    y_true = bundle["y_true"]
    y_target = bundle["y_target"]
    pred_adv = bundle["pred_adv"]
    success = bundle["success"]
    l2 = bundle["l2"]

    k = min(n_show, len(x_clean))
    if k == 0:
        return None

    fig, axes = plt.subplots(3, k, figsize=(2.1 * k, 6.2))
    if k == 1:
        axes = np.expand_dims(axes, axis=1)

    is_gray = x_clean.shape[1] == 1
    for i in range(k):
        c_img = x_clean[i].squeeze(0).numpy() if is_gray else x_clean[i].permute(1, 2, 0).numpy()
        a_img = x_adv[i].squeeze(0).numpy() if is_gray else x_adv[i].permute(1, 2, 0).numpy()
        diff = np.abs(a_img - c_img)
        diff_vis = np.clip(diff / max(float(diff.max()), 1e-6), 0.0, 1.0)

        cmap = "gray" if is_gray else None
        axes[0, i].imshow(c_img, cmap=cmap, vmin=0, vmax=1)
        axes[0, i].set_title(f"Clean y={int(y_true[i])}", fontsize=9)
        axes[1, i].imshow(a_img, cmap=cmap, vmin=0, vmax=1)
        mark = "OK" if bool(success[i]) else "FAIL"
        axes[1, i].set_title(f"Adv->{int(pred_adv[i])} (t={int(y_target[i])}) [{mark}]", fontsize=8)
        axes[2, i].imshow(diff_vis, cmap="inferno" if is_gray else None, vmin=0, vmax=1)
        axes[2, i].set_title(f"|delta| L2={float(l2[i]):.3f}", fontsize=8)
        for r in range(3):
            axes[r, i].axis("off")

    axes[0, 0].set_ylabel("Original", fontsize=10)
    axes[1, 0].set_ylabel("CW-L2 Adv", fontsize=10)
    axes[2, 0].set_ylabel("Norm |Diff|", fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_badnets_trigger_examples(results_dir: Path, fig_dir: Path, n_show: int = 5) -> Path | None:
    """Plot clean vs triggered sample images for MNIST (1px, 3x3) and CIFAR-10 (3x3)."""
    p_m1 = results_dir / "mnist" / "badnets" / "single_p10" / "seed0" / "trigger_examples.pt"
    p_m3 = results_dir / "mnist" / "badnets" / "sq3_p10" / "seed0" / "trigger_examples.pt"
    p_c3 = results_dir / "cifar10" / "badnets" / "sq3_p10" / "seed0" / "trigger_examples.pt"
    if not (p_m1.is_file() and p_m3.is_file()):
        return None

    b_m1 = torch.load(p_m1, map_location="cpu", weights_only=True)
    b_m3 = torch.load(p_m3, map_location="cpu", weights_only=True)
    has_cifar = p_c3.is_file()
    b_c3 = torch.load(p_c3, map_location="cpu", weights_only=True) if has_cifar else None

    rows = 5 if has_cifar else 3
    k = min(n_show, len(b_m1["clean"]))
    fig, axes = plt.subplots(rows, k, figsize=(2.1 * k, 2.05 * rows))

    for i in range(k):
        y_m = int(b_m1["y_true"][i])
        t_m = int(b_m1["y_target"][i])
        axes[0, i].imshow(b_m1["clean"][i].squeeze(0).numpy(), cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(f"MNIST Clean (y={y_m})", fontsize=8)

        axes[1, i].imshow(b_m1["triggered"][i].squeeze(0).numpy(), cmap="gray", vmin=0, vmax=1)
        # Highlight (26, 26) 1px trigger with a thin red box
        rect = plt.Rectangle((24.5, 24.5), 3.0, 3.0, fill=False, edgecolor="#ff3333", linewidth=1.2)
        axes[1, i].add_patch(rect)
        axes[1, i].set_title(f"1px (26,26) -> t={t_m}", fontsize=8)

        axes[2, i].imshow(b_m3["triggered"][i].squeeze(0).numpy(), cmap="gray", vmin=0, vmax=1)
        axes[2, i].set_title(f"3x3 Square -> t={t_m}", fontsize=8)

        if has_cifar and b_c3 is not None:
            y_c = int(b_c3["y_true"][i])
            t_c = int(b_c3["y_target"][i])
            axes[3, i].imshow(b_c3["clean"][i].permute(1, 2, 0).numpy(), vmin=0, vmax=1)
            axes[3, i].set_title(f"CIFAR-10 Clean (y={y_c})", fontsize=8)

            axes[4, i].imshow(b_c3["triggered"][i].permute(1, 2, 0).numpy(), vmin=0, vmax=1)
            axes[4, i].set_title(f"3x3 Trigger -> t={t_c}", fontsize=8)

        for r in range(rows):
            axes[r, i].set_xticks([])
            axes[r, i].set_yticks([])

    fig.suptitle("BadNets Trigger Visual Examples (All-to-All Mapping: t = (y + 1) mod 10)", fontsize=11)
    fig.tight_layout()
    out = fig_dir / "fig9_badnets_trigger_examples.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_cw_budget_and_pgd(results_dir: Path, fig_dir: Path) -> Path | None:
    """Plot RQ2: CW iterations/kappa sweeps and CW vs L2-PGD ASR-radius comparison."""
    cw_root = results_dir / "mnist" / "cw"
    pgd_root = results_dir / "mnist" / "pgd_compare"
    if not cw_root.exists():
        return None

    # Gather iteration sweep (kappa=0)
    iter_points = []
    for iters in (100, 500, 1000):
        files = sorted(cw_root.glob(f"seed*/iter{iters}_k0/summary.json"))
        if files:
            items = [load_json(f) for f in files]
            iter_points.append(
                (
                    iters,
                    _mean_std([x["asr"] for x in items]),
                    _mean_std([x["l2_success_only"]["mean"] for x in items]),
                    _mean_std([x["total_seconds"] for x in items]),
                )
            )

    # Gather kappa sweep (iters=1000)
    kappa_points = []
    for k_val in (0, 5, 10):
        files = sorted(cw_root.glob(f"seed*/iter1000_k{k_val}/summary.json"))
        if files:
            items = [load_json(f) for f in files]
            kappa_points.append(
                (
                    k_val,
                    _mean_std([x["asr"] for x in items]),
                    _mean_std([x["l2_success_only"]["mean"] for x in items]),
                )
            )

    # Gather PGD radius curve & CW CDF within same radii
    radii = [0.5, 1.0, 1.5, 2.0, 3.0]
    pgd_asrs = []
    cw_within_r = []
    cw_main_csvs = sorted(cw_root.glob("seed*/iter1000_k0/per_sample.csv"))
    for eps in radii:
        tag = str(eps).replace(".", "p")
        p_files = sorted(pgd_root.glob(f"seed*/eps{tag}/summary.json")) if pgd_root.exists() else []
        pgd_asrs.append(_mean_std([load_json(f)["asr"] for f in p_files])["mean"] if p_files else None)
        if cw_main_csvs:
            seed_rates = []
            for cf in cw_main_csvs:
                with cf.open(encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                hits = sum(1 for r in rows if int(r["success"]) == 1 and r["l2"] != "" and float(r["l2"]) <= eps)
                seed_rates.append(hits / max(len(rows), 1))
            cw_within_r.append(float(np.mean(seed_rates)))
        else:
            cw_within_r.append(None)

    if not iter_points and not kappa_points:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

    # Panel A: Iterations
    ax = axes[0]
    if iter_points:
        xs = [p[0] for p in iter_points]
        asrs = [p[1]["mean"] * 100 for p in iter_points]
        l2s = [p[2]["mean"] if p[2]["mean"] is not None else float("nan") for p in iter_points]
        ax.plot(xs, asrs, marker="o", color="#1f77b4", label="Targeted ASR (%)")
        ax.set_xlabel("Max Inner Iterations")
        ax.set_ylabel("ASR (%)", color="#1f77b4")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(xs, l2s, marker="s", linestyle="--", color="#d62728", label="Mean L2")
        ax2.set_ylabel("Mean L2 Distortion", color="#d62728")
        ax.set_title("CW-L2 vs Iterations (kappa=0)")

    # Panel B: Kappa
    ax = axes[1]
    if kappa_points:
        xs = [p[0] for p in kappa_points]
        asrs = [p[1]["mean"] * 100 for p in kappa_points]
        l2s = [p[2]["mean"] if p[2]["mean"] is not None else float("nan") for p in kappa_points]
        ax.plot(xs, asrs, marker="o", color="#1f77b4")
        ax.set_xlabel("Confidence Margin (kappa)")
        ax.set_ylabel("ASR (%)", color="#1f77b4")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(xs, l2s, marker="s", linestyle="--", color="#d62728")
        ax2.set_ylabel("Mean L2 Distortion", color="#d62728")
        ax.set_title("CW-L2 vs Confidence kappa (1000 iters)")

    # Panel C: CW vs L2-PGD by L2 radius
    ax = axes[2]
    valid_cw = [(r, v * 100) for r, v in zip(radii, cw_within_r) if v is not None]
    valid_pgd = [(r, v * 100) for r, v in zip(radii, pgd_asrs) if v is not None]
    if valid_cw:
        ax.plot([p[0] for p in valid_cw], [p[1] for p in valid_cw], marker="o", label="CW-L2 (L2 <= eps)")
    if valid_pgd:
        ax.plot([p[0] for p in valid_pgd], [p[1] for p in valid_pgd], marker="^", linestyle="--", label="L2-PGD (40 steps)")
    ax.set_title("CW-L2 vs L2-PGD Targeted ASR by L2 Radius")
    ax.set_xlabel("L2 Radius (eps)")
    ax.set_ylabel("Targeted ASR (%)")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    if valid_cw or valid_pgd:
        ax.legend()

    out = fig_dir / "fig3_cw_budget_and_pgd.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_badnets_results(results_dir: Path, fig_dir: Path) -> list[Path]:
    """Plot RQ3: BadNets poison-rate curve, trigger variants, and confusion matrix."""
    out_paths: list[Path] = []
    bd_root = results_dir / "mnist" / "badnets"
    if not bd_root.exists():
        return out_paths

    # 1. Poison-rate curve + trigger variant bar chart
    configs = [
        ("single_p1", "1px p=1%"),
        ("single_p5", "1px p=5%"),
        ("single_p10", "1px p=10%"),
        ("sq3_p10", "3x3 p=10%"),
    ]
    labels, cas, asrs = [], [], []
    for cfg_name, label in configs:
        files = sorted(bd_root.glob(f"{cfg_name}/seed*/eval_2x2.json"))
        if files:
            items = [load_json(f)["summary"] for f in files]
            labels.append(label)
            cas.append(_mean_std([x["backdoor_model_ca"] * 100 for x in items]))
            asrs.append(_mean_std([x["backdoor_model_asr"] * 100 for x in items]))

    var_files = sorted(bd_root.glob("single_p10/seed*/trigger_variants.json"))

    if labels or var_files:
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))
        ax = axes[0]
        if labels:
            x = np.arange(len(labels))
            w = 0.35
            ax.bar(x - w / 2, [c["mean"] for c in cas], w, yerr=[c["std"] for c in cas], capsize=4, label="Clean Acc (CA)")
            ax.bar(x + w / 2, [a["mean"] for a in asrs], w, yerr=[a["std"] for a in asrs], capsize=4, label="Backdoor ASR")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylim(0, 108)
            ax.set_ylabel("Percentage (%)")
            ax.set_title("MNIST BadNets: Poison Rate & Trigger Size")
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend()

        ax = axes[1]
        if var_files:
            all_v = [load_json(f)["variants"] for f in var_files]
            v_names = [e["variant"] for e in all_v[0]]
            bd_means = [np.mean([run[i]["backdoor_model_asr"] * 100 for run in all_v]) for i in range(len(v_names))]
            cl_means = [np.mean([run[i]["clean_model_asr"] * 100 for run in all_v]) for i in range(len(v_names))]
            x = np.arange(len(v_names))
            w = 0.35
            ax.bar(x - w / 2, bd_means, w, label="Backdoor Model ASR")
            ax.bar(x + w / 2, cl_means, w, label="Clean Model ASR")
            ax.set_xticks(x)
            ax.set_xticklabels(v_names, rotation=28, ha="right", fontsize=8)
            ax.set_ylim(0, 108)
            ax.set_ylabel("ASR (%)")
            ax.set_title("Trigger Position / Size / Pattern Sensitivity")
            ax.grid(True, axis="y", alpha=0.3)
            ax.legend()

        p_out = fig_dir / "fig4_badnets_poison_and_variants.png"
        fig.tight_layout()
        fig.savefig(p_out, dpi=300)
        plt.close(fig)
        out_paths.append(p_out)

    # 2. Confusion matrix of backdoor model (single_p10, seed0) on triggered test set
    cm_file = bd_root / "single_p10" / "seed0" / "eval_2x2.json"
    if cm_file.is_file():
        data = load_json(cm_file)
        cm = np.asarray(data["backdoor_model_triggered_test"]["confusion_matrix"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        fig, ax = plt.subplots(figsize=(6.2, 5.4))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title("BadNets (p=10%, 1px) Triggered Test Confusion Matrix")
        fig.colorbar(im, ax=ax, fraction=0.046)
        for r in range(10):
            for c in range(10):
                val = cm_norm[r, c]
                if val >= 0.01:
                    ax.text(c, r, f"{val:.2f}", ha="center", va="center",
                            color="white" if val > 0.5 else "black", fontsize=7)
        cm_out = fig_dir / "fig5_badnets_confusion.png"
        fig.tight_layout()
        fig.savefig(cm_out, dpi=300)
        plt.close(fig)
        out_paths.append(cm_out)

    return out_paths


def plot_defenses(results_dir: Path, fig_dir: Path) -> list[Path]:
    """Plot RQ4 (Adversarial Training) and RQ5 (Fine-Pruning vs Clean Fine-Tuning)."""
    out_paths: list[Path] = []

    # RQ4
    at_clean_files = sorted((results_dir / "mnist" / "defense_at").glob("seed*/eval_clean_model/robustness_summary.json"))
    at_def_files = sorted((results_dir / "mnist" / "defense_at").glob("seed*/eval_at_model/robustness_summary.json"))
    if at_clean_files and at_def_files:
        c_list = [load_json(f) for f in at_clean_files]
        a_list = [load_json(f) for f in at_def_files]
        metrics = [
            ("Clean Acc", "clean_accuracy"),
            ("PGD Robust Acc", "pgd_untargeted_robust_accuracy"),
            ("Union Robust Acc", "worst_case_union_robust_accuracy"),
            ("CW Targeted ASR", "cw_targeted_asr"),
        ]
        c_stats = [_mean_std([x[k] * 100 for x in c_list]) for _, k in metrics]
        a_stats = [_mean_std([x[k] * 100 for x in a_list]) for _, k in metrics]
        x = np.arange(len(metrics))
        w = 0.35
        fig, ax = plt.subplots(figsize=(8.0, 4.5))
        ax.bar(x - w / 2, [s["mean"] for s in c_stats], w, yerr=[s["std"] for s in c_stats], capsize=4, label="Clean Model")
        ax.bar(x + w / 2, [s["mean"] for s in a_stats], w, yerr=[s["std"] for s in a_stats], capsize=4, label="L2-PGD AT Model")
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in metrics])
        ax.set_ylim(0, 108)
        ax.set_ylabel("Percentage (%)")
        ax.set_title(f"RQ4: Adversarial Training Defense (eps={a_list[0]['eps_budget']})")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        out4 = fig_dir / "fig6_defense_adv_training.png"
        fig.tight_layout()
        fig.savefig(out4, dpi=300)
        plt.close(fig)
        out_paths.append(out4)

    # RQ5
    fp_files = sorted((results_dir / "mnist" / "defense_fp").glob("seed*/fine_pruning_summary.json"))
    if fp_files:
        runs = [load_json(f) for f in fp_files]
        ratios = [e["prune_ratio"] * 100 for e in runs[0]["curve"]]
        po_ca = [np.mean([r["curve"][i]["prune_only"]["test_ca"] * 100 for r in runs]) for i in range(len(ratios))]
        po_asr = [np.mean([r["curve"][i]["prune_only"]["test_asr"] * 100 for r in runs]) for i in range(len(ratios))]
        ft_ca = [np.mean([r["curve"][i]["fine_tuned"]["test_ca"] * 100 for r in runs]) for i in range(len(ratios))]
        ft_asr = [np.mean([r["curve"][i]["fine_tuned"]["test_asr"] * 100 for r in runs]) for i in range(len(ratios))]

        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))
        ax = axes[0]
        ax.plot(ratios, po_ca, marker="o", linestyle="--", label="Prune-Only CA")
        ax.plot(ratios, po_asr, marker="s", linestyle="--", label="Prune-Only ASR")
        ax.plot(ratios, ft_ca, marker="o", linewidth=2, label="Fine-Pruned CA")
        ax.plot(ratios, ft_asr, marker="s", linewidth=2, label="Fine-Pruned ASR")
        ax.set_xlabel("Pruned Last-Conv Channels (%)")
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, 105)
        ax.set_title("RQ5: Fine-Pruning Curve (MNIST p=10% 1px)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        ax = axes[1]
        groups = ["Untreated", "Clean Fine-Tune", "Fine-Pruning"]
        keys = ["untreated", "finetune_only", "fine_pruning_selected"]
        g_ca = [_mean_std([r[k]["test_ca"] * 100 for r in runs]) for k in keys]
        g_asr = [_mean_std([r[k]["test_asr"] * 100 for r in runs]) for k in keys]
        x = np.arange(len(groups))
        w = 0.35
        ax.bar(x - w / 2, [s["mean"] for s in g_ca], w, yerr=[s["std"] for s in g_ca], capsize=4, label="Clean Acc (CA)")
        ax.bar(x + w / 2, [s["mean"] for s in g_asr], w, yerr=[s["std"] for s in g_asr], capsize=4, label="Backdoor ASR")
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("RQ5: Defense Comparison (Val-Selected)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

        out5 = fig_dir / "fig7_defense_fine_pruning.png"
        fig.tight_layout()
        fig.savefig(out5, dpi=300)
        plt.close(fig)
        out_paths.append(out5)

    return out_paths


def aggregate_all(results_dir: Path) -> dict[str, Any]:
    """Aggregate all completed experiment JSONs into summary.json, summary_tables.md, and figures."""
    results_dir = Path(results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"figures": []}
    md_lines = ["# 实验结果自动汇总\n"]

    # 1. Clean Baselines
    md_lines.append("## 1. 干净基线模型\n| 数据集 | 种子数 | 验证准确率 | 测试准确率 |\n| --- | --- | --- | --- |")
    summary["clean_baselines"] = {}
    for ds in ("mnist", "cifar10"):
        files = sorted((results_dir / ds / "clean").glob("seed*/metrics.json"))
        if files:
            items = [load_json(f) for f in files]
            val_s = _mean_std([x["best_validation_accuracy"] for x in items])
            tst_s = _mean_std([x["test"]["accuracy"] for x in items])
            summary["clean_baselines"][ds] = {"val_acc": val_s, "test_acc": tst_s}
            md_lines.append(f"| {ds.upper()} | {tst_s['n']} | {_fmt_pct(val_s)} | {_fmt_pct(tst_s)} |")
    md_lines.append("")

    # 2. CW-L2 Experiments
    md_lines.append(
        "## 2. CW-L2 定向攻击结果\n"
        "| 数据集 | 配置 | 种子数 | 定向 ASR | 8-bit 量化 ASR | 成功 L2 均值 | 成功 L∞ 均值 | 失败数均值 | 耗时(s) |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    summary["cw"] = {}
    for ds in ("mnist", "cifar10"):
        cw_root = results_dir / ds / "cw"
        if not cw_root.exists():
            continue
        cfg_names = sorted({p.name for p in cw_root.glob("seed*/*") if p.is_dir()})
        for cfg in cfg_names:
            files = sorted(cw_root.glob(f"seed*/{cfg}/summary.json"))
            if not files:
                continue
            items = [load_json(f) for f in files]
            asr = _mean_std([x["asr"] for x in items])
            q8 = _mean_std([x["q8_asr"] for x in items])
            l2 = _mean_std([x["l2_success_only"]["mean"] for x in items])
            linf = _mean_std([x["linf_success_only"]["mean"] for x in items])
            fail = _mean_std([x["n_failed"] for x in items])
            sec = _mean_std([x["total_seconds"] for x in items])
            summary["cw"][f"{ds}_{cfg}"] = {
                "asr": asr, "q8_asr": q8, "l2_mean": l2, "linf_mean": linf, "failed": fail, "seconds": sec,
            }
            md_lines.append(
                f"| {ds.upper()} | {cfg} | {asr['n']} | {_fmt_pct(asr)} | {_fmt_pct(q8)} | "
                f"{_fmt_num(l2)} | {_fmt_num(linf)} | {_fmt_num(fail, 1)} | {_fmt_num(sec, 1)} |"
            )
    md_lines.append("")

    # 3. BadNets Experiments
    md_lines.append(
        "## 3. BadNets 2×2 对照结果\n"
        "| 数据集 | 配置 | 种子数 | 干净模型 CA | 后门模型 CA | CA 下降(pp) | 后门 ASR | 干净模型触发 ASR |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    summary["badnets"] = {}
    for ds in ("mnist", "cifar10"):
        bd_root = results_dir / ds / "badnets"
        if not bd_root.exists():
            continue
        cfg_names = sorted({p.name for p in bd_root.iterdir() if p.is_dir()})
        for cfg in cfg_names:
            files = sorted(bd_root.glob(f"{cfg}/seed*/eval_2x2.json"))
            if not files:
                continue
            items = [load_json(f)["summary"] for f in files]
            c_ca = _mean_std([x["clean_model_ca"] for x in items])
            b_ca = _mean_std([x["backdoor_model_ca"] for x in items])
            drop = _mean_std([x["ca_drop_pp"] for x in items])
            b_asr = _mean_std([x["backdoor_model_asr"] for x in items])
            c_asr = _mean_std([x["clean_model_triggered_asr"] for x in items])
            summary["badnets"][f"{ds}_{cfg}"] = {
                "clean_ca": c_ca, "bd_ca": b_ca, "ca_drop_pp": drop, "bd_asr": b_asr, "clean_trig_asr": c_asr,
            }
            md_lines.append(
                f"| {ds.upper()} | {cfg} | {b_asr['n']} | {_fmt_pct(c_ca)} | {_fmt_pct(b_ca)} | "
                f"{_fmt_num(drop, 2)} | {_fmt_pct(b_asr)} | {_fmt_pct(c_asr)} |"
            )
    md_lines.append("")

    # 4. Defenses Summary
    at_clean_files = sorted((results_dir / "mnist" / "defense_at").glob("seed*/eval_clean_model/robustness_summary.json"))
    at_def_files = sorted((results_dir / "mnist" / "defense_at").glob("seed*/eval_at_model/robustness_summary.json"))
    if at_clean_files and at_def_files:
        md_lines.append(
            "## 4. RQ4 对抗训练防御对比 (MNIST)\n"
            "| 模型 | 种子数 | 干净准确率 | PGD 鲁棒准确率 | 联合最差鲁棒准确率 | CW 定向 ASR | CW 定向 L2 |\n"
            "| --- | --- | --- | --- | --- | --- | --- |"
        )
        for label, files in [("Clean Baseline", at_clean_files), ("L2-PGD AT", at_def_files)]:
            items = [load_json(f) for f in files]
            cl = _mean_std([x["clean_accuracy"] for x in items])
            pg = _mean_std([x["pgd_untargeted_robust_accuracy"] for x in items])
            un = _mean_std([x["worst_case_union_robust_accuracy"] for x in items])
            ta = _mean_std([x["cw_targeted_asr"] for x in items])
            tl = _mean_std([x["cw_targeted_l2_mean"] for x in items])
            summary.setdefault("defense_at", {})[label] = {
                "clean_acc": cl, "pgd_rob": pg, "union_rob": un, "cw_tgt_asr": ta, "cw_tgt_l2": tl,
            }
            md_lines.append(
                f"| {label} | {cl['n']} | {_fmt_pct(cl)} | {_fmt_pct(pg)} | "
                f"{_fmt_pct(un)} | {_fmt_pct(ta)} | {_fmt_num(tl)} |"
            )
        md_lines.append("")

    fp_files = sorted((results_dir / "mnist" / "defense_fp").glob("seed*/fine_pruning_summary.json"))
    if fp_files:
        runs = [load_json(f) for f in fp_files]
        md_lines.append(
            "## 5. RQ5 后门防御对比 (MNIST p=10% 单像素)\n"
            "| 处理方式 | 种子数 | 测试 CA | 测试 ASR |\n"
            "| --- | --- | --- | --- |"
        )
        for label, key in [("不处理 (Untreated)", "untreated"), ("仅干净微调 (Fine-Tune)", "finetune_only"), ("Fine-Pruning", "fine_pruning_selected")]:
            ca = _mean_std([r[key]["test_ca"] for r in runs])
            asr = _mean_std([r[key]["test_asr"] for r in runs])
            summary.setdefault("defense_fp", {})[key] = {"test_ca": ca, "test_asr": asr}
            md_lines.append(f"| {label} | {ca['n']} | {_fmt_pct(ca)} | {_fmt_pct(asr)} |")
        md_lines.append("")

    # Generate all available plots
    figs: list[Path] = []
    f1 = plot_training_curves(results_dir, fig_dir)
    if f1:
        figs.append(f1)
    # Pick MNIST main CW examples (fallback to smoke if main not yet run)
    for cand in [
        results_dir / "mnist" / "cw" / "seed0" / "iter1000_k0" / "examples.pt",
        results_dir / "smoke" / "cw_10" / "examples.pt",
    ]:
        if cand.is_file():
            f2 = plot_cw_examples(
                cand,
                fig_dir / "fig2_cw_examples.png",
                title="MNIST CW-L2 Targeted Attack Visual Examples (kappa=0)",
            )
            if f2:
                figs.append(f2)
            break
    cifar_cw_cand = results_dir / "cifar10" / "cw" / "seed0" / "iter1000_k0" / "examples.pt"
    if cifar_cw_cand.is_file():
        f8 = plot_cw_examples(
            cifar_cw_cand,
            fig_dir / "fig8_cifar10_cw_examples.png",
            title="CIFAR-10 CW-L2 Targeted Attack Visual Examples (kappa=0)",
        )
        if f8:
            figs.append(f8)
    f9 = plot_badnets_trigger_examples(results_dir, fig_dir)
    if f9:
        figs.append(f9)
    f3 = plot_cw_budget_and_pgd(results_dir, fig_dir)
    if f3:
        figs.append(f3)
    figs.extend(plot_badnets_results(results_dir, fig_dir))
    figs.extend(plot_defenses(results_dir, fig_dir))

    summary["figures"] = [str(p) for p in figs]
    save_json(results_dir / "summary.json", summary)
    (results_dir / "summary_tables.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[Aggregate] Wrote summary tables and {len(figs)} figure(s) into {results_dir}", flush=True)
    return summary
