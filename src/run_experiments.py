"""Main experiment orchestrator supporting staged GPU runs and checkpoint resume."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import Subset

from .badnets import (
    BadNetsPoisonDataset,
    TriggerSpec,
    evaluate_badnets_2x2,
    evaluate_trigger_variants,
    evaluate_triggered,
)
from .cw_attack import evaluate_cw_attack
from .data import (
    SPLIT_SEED,
    TensorAugmentDataset,
    get_targets,
    load_raw_datasets,
    make_cifar10_augment,
    make_splits,
    make_stratified_indices,
)
from .defenses import (
    evaluate_at_robustness,
    run_fine_pruning_defense,
    train_l2_adversarial_model,
)
from .models import load_checkpoint
from .pgd_attack import evaluate_pgd_l2
from .plotting import aggregate_all
from .train import train_model
from .utils import resolve_device, save_json


def _mnist_datasets(data_dir: Path, smoke: bool = False):
    train_raw, test_raw = load_raw_datasets("mnist", data_dir, download=True)
    splits = make_splits("mnist", smoke=smoke)
    return (
        Subset(train_raw, splits["train"]),
        Subset(train_raw, splits["validation"]),
        Subset(train_raw, splits["defense"]),
        Subset(test_raw, splits["test"]),
        splits,
    )


def _cifar10_datasets(data_dir: Path, smoke: bool = False):
    train_raw, test_raw = load_raw_datasets("cifar10", data_dir, download=True)
    splits = make_splits("cifar10", smoke=smoke)
    return (
        Subset(train_raw, splits["train"]),
        Subset(train_raw, splits["validation"]),
        Subset(test_raw, splits["test"]),
        splits,
    )


def run_stage1_smoke(data_dir: Path, results_dir: Path, device: torch.device, skip: bool = True) -> None:
    """Stage 1 minimal end-to-end loop: clean MNIST + 10 CW samples + 1 BadNets + short AT & FP."""
    print("\n=== Stage 1: Minimal End-to-End Smoke Loop ===", flush=True)
    smoke_root = results_dir / "smoke"
    tr, va, df, te, splits = _mnist_datasets(data_dir, smoke=True)

    # 1. Clean baseline (2 epochs on smoke subset)
    clean_dir = smoke_root / "clean_seed0"
    train_model("mnist", tr, va, te, clean_dir, seed=0, epochs=2, device=device, splits=splits, skip_if_exists=skip)
    clean_model = load_checkpoint("mnist", clean_dir / "best.pt", device)

    # 2. 10-sample CW-L2 targeted attack
    cand_10 = make_stratified_indices(get_targets(te), total_samples=10, seed=SPLIT_SEED)
    save_json(smoke_root / "cw_10_candidates.json", {"indices": cand_10})
    evaluate_cw_attack(
        clean_model,
        te,
        cand_10,
        smoke_root / "cw_10",
        device=device,
        targeted=True,
        kappa=0.0,
        binary_search_steps=5,
        max_iterations=100,
        batch_size=10,
        seed=0,
        skip_if_exists=skip,
    )

    # 3. BadNets single-pixel p=10% at (26, 26)
    trig = TriggerSpec(name="single_pixel_26_26", trigger_type="single_pixel", offset_y=1, offset_x=1, value=1.0)
    poison_tr = BadNetsPoisonDataset(tr, trig, poison_ratio=0.10, seed=0, mapping="all_to_all")
    bd_dir = smoke_root / "badnets_p10_seed0"
    train_model(
        "mnist",
        poison_tr,
        va,
        te,
        bd_dir,
        seed=0,
        epochs=2,
        device=device,
        extra_config=poison_tr.metadata(),
        splits=splits,
        skip_if_exists=skip,
    )
    bd_model = load_checkpoint("mnist", bd_dir / "best.pt", device)
    evaluate_badnets_2x2(clean_model, bd_model, te, trig, bd_dir, device=device, skip_if_exists=skip)

    # 4. Short L2-PGD AT & Fine-Pruning smoke
    at_dir = smoke_root / "at_seed0"
    train_l2_adversarial_model(
        "mnist", tr, va, te, at_dir, seed=0, epochs=1, train_eps=1.5, train_pgd_steps=5, device=device, skip_if_exists=skip
    )
    run_fine_pruning_defense(
        bd_model,
        df,
        va,
        te,
        trig,
        smoke_root / "fp_seed0",
        device=device,
        prune_ratios=(0.0, 0.25, 0.5),
        ft_epochs=1,
        seed=0,
        skip_if_exists=skip,
    )
    aggregate_all(results_dir)


def run_mnist_clean(data_dir: Path, results_dir: Path, seeds: list[int], device: torch.device, skip: bool = True) -> None:
    print("\n=== MNIST Clean Baselines ===", flush=True)
    tr, va, _df, te, splits = _mnist_datasets(data_dir, smoke=False)
    for seed in seeds:
        train_model(
            "mnist",
            tr,
            va,
            te,
            results_dir / "mnist" / "clean" / f"seed{seed}",
            seed=seed,
            epochs=15,
            batch_size=128,
            lr=0.001,
            device=device,
            splits=splits,
            skip_if_exists=skip,
        )


def run_mnist_cw(
    data_dir: Path,
    results_dir: Path,
    seeds: list[int],
    device: torch.device,
    cw_samples: int = 1000,
    cw_batch_size: int = 64,
    skip: bool = True,
) -> None:
    print("\n=== MNIST CW-L2 Main, Parameter Sweeps & L2-PGD Comparison ===", flush=True)
    run_mnist_clean(data_dir, results_dir, seeds, device, skip=True)
    _tr, _va, _df, te, _splits = _mnist_datasets(data_dir, smoke=False)
    cand_indices = make_stratified_indices(get_targets(te), total_samples=cw_samples, seed=SPLIT_SEED)
    save_json(results_dir / "mnist" / "cw_candidates.json", {"n": len(cand_indices), "indices": cand_indices})

    # 5 unique CW configs: iters sweep (100, 500, 1000 @ k=0) + kappa sweep (k=5, 10 @ iters=1000)
    cw_configs = [
        ("iter1000_k0", 1000, 0.0),
        ("iter500_k0", 500, 0.0),
        ("iter100_k0", 100, 0.0),
        ("iter1000_k5", 1000, 5.0),
        ("iter1000_k10", 1000, 10.0),
    ]
    pgd_radii = [0.5, 1.0, 1.5, 2.0, 3.0]

    for seed in seeds:
        ckpt = results_dir / "mnist" / "clean" / f"seed{seed}" / "best.pt"
        model = load_checkpoint("mnist", ckpt, device)
        for cfg_name, iters, kappa in cw_configs:
            evaluate_cw_attack(
                model=model,
                dataset=te,
                candidate_indices=cand_indices,
                run_dir=results_dir / "mnist" / "cw" / f"seed{seed}" / cfg_name,
                device=device,
                targeted=True,
                filter_correct=True,
                kappa=kappa,
                binary_search_steps=9,
                max_iterations=iters,
                batch_size=cw_batch_size,
                seed=seed,
                extra_config={"checkpoint": str(ckpt)},
                skip_if_exists=skip,
            )
        for eps in pgd_radii:
            tag = str(eps).replace(".", "p")
            evaluate_pgd_l2(
                model=model,
                dataset=te,
                candidate_indices=cand_indices,
                run_dir=results_dir / "mnist" / "pgd_compare" / f"seed{seed}" / f"eps{tag}",
                device=device,
                eps=eps,
                steps=40,
                targeted=True,
                filter_correct=True,
                batch_size=128,
                seed=seed,
                extra_config={"checkpoint": str(ckpt)},
                skip_if_exists=skip,
            )


def _make_backdoor_val_scorer(val_dataset, trigger: TriggerSpec, device: torch.device):
    """Joint attacker validation criterion (clean val acc + triggered val ASR) on validation split only."""

    def scorer(model, val_m):
        trig_m = evaluate_triggered(model, val_dataset, trigger, device, batch_size=256, mapping="all_to_all")
        score = 0.5 * val_m["accuracy"] + 0.5 * trig_m["asr"]
        return score, {"val_asr": trig_m["asr"]}

    return scorer


def run_mnist_badnets(data_dir: Path, results_dir: Path, seeds: list[int], device: torch.device, skip: bool = True) -> None:
    print("\n=== MNIST BadNets Experiments & Trigger Analysis ===", flush=True)
    run_mnist_clean(data_dir, results_dir, seeds, device, skip=True)
    tr, va, _df, te, splits = _mnist_datasets(data_dir, smoke=False)

    trig_1px = TriggerSpec(name="single_pixel_26_26", trigger_type="single_pixel", offset_y=1, offset_x=1, value=1.0)
    trig_3x3 = TriggerSpec(name="square_3x3_br", trigger_type="square_3x3", offset_y=0, offset_x=0, value=1.0)

    bd_configs = [
        ("single_p1", trig_1px, 0.01),
        ("single_p5", trig_1px, 0.05),
        ("single_p10", trig_1px, 0.10),
        ("sq3_p10", trig_3x3, 0.10),
    ]

    variants = [
        None,  # clean input
        trig_1px,
        TriggerSpec(name="corner_27_27", trigger_type="single_pixel", offset_y=0, offset_x=0, value=1.0),
        TriggerSpec(name="shift_2px", trigger_type="single_pixel", offset_y=3, offset_x=3, value=1.0),
        TriggerSpec(name="shift_4px", trigger_type="single_pixel", offset_y=5, offset_x=5, value=1.0),
        TriggerSpec(name="top_left_1px", trigger_type="single_pixel", offset_y=26, offset_x=26, value=1.0),
        TriggerSpec(name="center_1px", trigger_type="single_pixel", offset_y=14, offset_x=14, value=1.0),
        trig_3x3,
        TriggerSpec(name="square_5x5_br", trigger_type="square_5x5", offset_y=0, offset_x=0, value=1.0),
        TriggerSpec(name="checker_3x3_br", trigger_type="checker_3x3", offset_y=0, offset_x=0, value=1.0),
        TriggerSpec(name="black_pixel_26", trigger_type="black_pixel", offset_y=1, offset_x=1, value=0.0),
    ]

    for seed in seeds:
        clean_ckpt = results_dir / "mnist" / "clean" / f"seed{seed}" / "best.pt"
        clean_model = load_checkpoint("mnist", clean_ckpt, device)
        for cfg_name, trig, p_ratio in bd_configs:
            run_dir = results_dir / "mnist" / "badnets" / cfg_name / f"seed{seed}"
            poison_tr = BadNetsPoisonDataset(tr, trig, poison_ratio=p_ratio, seed=seed, mapping="all_to_all")
            train_model(
                "mnist",
                poison_tr,
                va,
                te,
                run_dir,
                seed=seed,
                epochs=15,
                batch_size=128,
                lr=0.001,
                device=device,
                extra_config={**poison_tr.metadata(), "checkpoint_selection": "0.5*val_ca+0.5*val_asr"},
                splits=splits,
                val_score_fn=_make_backdoor_val_scorer(va, trig, device),
                skip_if_exists=skip,
            )
            bd_model = load_checkpoint("mnist", run_dir / "best.pt", device)
            evaluate_badnets_2x2(
                clean_model,
                bd_model,
                te,
                trig,
                run_dir,
                device=device,
                extra_meta=poison_tr.metadata(),
                skip_if_exists=skip,
            )
            if cfg_name == "single_p10":
                evaluate_trigger_variants(
                    clean_model,
                    bd_model,
                    te,
                    variants,
                    run_dir / "trigger_variants.json",
                    device=device,
                    skip_if_exists=skip,
                )


def run_mnist_defenses(
    data_dir: Path,
    results_dir: Path,
    seeds: list[int],
    device: torch.device,
    eval_samples: int = 1000,
    cw_batch_size: int = 64,
    skip: bool = True,
) -> None:
    print("\n=== MNIST Defenses: RQ4 Adversarial Training & RQ5 Fine-Pruning ===", flush=True)
    run_mnist_clean(data_dir, results_dir, seeds, device, skip=True)
    tr, va, df, te, splits = _mnist_datasets(data_dir, smoke=False)
    cand_indices = make_stratified_indices(get_targets(te), total_samples=eval_samples, seed=SPLIT_SEED)
    trig_1px = TriggerSpec(name="single_pixel_26_26", trigger_type="single_pixel", offset_y=1, offset_x=1, value=1.0)

    for seed in seeds:
        # --- RQ4: L2-PGD Adversarial Training ---
        at_root = results_dir / "mnist" / "defense_at" / f"seed{seed}"
        train_l2_adversarial_model(
            "mnist",
            tr,
            va,
            te,
            at_root / "model",
            seed=seed,
            epochs=10,
            batch_size=128,
            lr=0.001,
            train_eps=1.5,
            train_pgd_steps=10,
            device=device,
            splits=splits,
            skip_if_exists=skip,
        )
        clean_model = load_checkpoint("mnist", results_dir / "mnist" / "clean" / f"seed{seed}" / "best.pt", device)
        at_model = load_checkpoint("mnist", at_root / "model" / "best.pt", device)

        evaluate_at_robustness(
            clean_model,
            te,
            cand_indices,
            at_root / "eval_clean_model",
            device=device,
            eps_budget=1.5,
            pgd_steps=40,
            cw_max_iterations=500,
            batch_size=cw_batch_size,
            seed=seed,
            skip_if_exists=skip,
        )
        evaluate_at_robustness(
            at_model,
            te,
            cand_indices,
            at_root / "eval_at_model",
            device=device,
            eps_budget=1.5,
            pgd_steps=40,
            cw_max_iterations=500,
            batch_size=cw_batch_size,
            seed=seed,
            skip_if_exists=skip,
        )

        # --- RQ5: Fine-Pruning vs Clean Fine-Tuning ---
        bd_ckpt = results_dir / "mnist" / "badnets" / "single_p10" / f"seed{seed}" / "best.pt"
        if not bd_ckpt.is_file():
            # Ensure p=10% single-pixel backdoor checkpoint exists.
            poison_tr = BadNetsPoisonDataset(tr, trig_1px, poison_ratio=0.10, seed=seed, mapping="all_to_all")
            train_model(
                "mnist",
                poison_tr,
                va,
                te,
                bd_ckpt.parent,
                seed=seed,
                epochs=15,
                batch_size=128,
                lr=0.001,
                device=device,
                extra_config=poison_tr.metadata(),
                splits=splits,
                skip_if_exists=True,
            )
        bd_model = load_checkpoint("mnist", bd_ckpt, device)
        run_fine_pruning_defense(
            backdoor_model=bd_model,
            defense_dataset=df,
            val_dataset=va,
            test_dataset=te,
            trigger=trig_1px,
            run_dir=results_dir / "mnist" / "defense_fp" / f"seed{seed}",
            device=device,
            ft_epochs=5,
            ft_lr=0.0005,
            max_val_ca_drop=0.02,
            seed=seed,
            skip_if_exists=skip,
        )


def run_cifar10(
    data_dir: Path,
    results_dir: Path,
    seeds: list[int],
    device: torch.device,
    epochs: int = 25,
    cw_samples: int = 300,
    cw_batch_size: int = 64,
    skip: bool = True,
) -> None:
    print("\n=== CIFAR-10 Key Validation (RQ1: Clean + BadNets 3x3 p=10% + CW-L2) ===", flush=True)
    tr, va, te, splits = _cifar10_datasets(data_dir, smoke=False)
    aug = make_cifar10_augment()
    tr_aug = TensorAugmentDataset(tr, aug)
    trig_3x3 = TriggerSpec(name="square_3x3_br", trigger_type="square_3x3", offset_y=0, offset_x=0, value=1.0)
    cand_indices = make_stratified_indices(get_targets(te), total_samples=cw_samples, seed=SPLIT_SEED)
    save_json(results_dir / "cifar10" / "cw_candidates.json", {"n": len(cand_indices), "indices": cand_indices})

    for seed in seeds:
        clean_dir = results_dir / "cifar10" / "clean" / f"seed{seed}"
        train_model(
            "cifar10",
            tr_aug,
            va,
            te,
            clean_dir,
            seed=seed,
            epochs=epochs,
            batch_size=128,
            lr=0.001,
            device=device,
            extra_config={"augment": "RandomCrop(32,pad=4)+HFlip"},
            splits=splits,
            skip_if_exists=skip,
        )
        clean_model = load_checkpoint("cifar10", clean_dir / "best.pt", device)

        # BadNets p=10% 3x3 square all-to-all
        bd_dir = results_dir / "cifar10" / "badnets" / "sq3_p10" / f"seed{seed}"
        poison_tr = BadNetsPoisonDataset(tr, trig_3x3, poison_ratio=0.10, seed=seed, mapping="all_to_all", augment=aug)
        train_model(
            "cifar10",
            poison_tr,
            va,
            te,
            bd_dir,
            seed=seed,
            epochs=epochs,
            batch_size=128,
            lr=0.001,
            device=device,
            extra_config={
                **poison_tr.metadata(),
                "augment": "RandomCrop(32,pad=4)+HFlip_before_trigger",
                "checkpoint_selection": "0.5*val_ca+0.5*val_asr",
            },
            splits=splits,
            val_score_fn=_make_backdoor_val_scorer(va, trig_3x3, device),
            skip_if_exists=skip,
        )
        bd_model = load_checkpoint("cifar10", bd_dir / "best.pt", device)
        evaluate_badnets_2x2(
            clean_model,
            bd_model,
            te,
            trig_3x3,
            bd_dir,
            device=device,
            extra_meta=poison_tr.metadata(),
            skip_if_exists=skip,
        )

        # CW-L2 on 300 stratified test candidates
        evaluate_cw_attack(
            model=clean_model,
            dataset=te,
            candidate_indices=cand_indices,
            run_dir=results_dir / "cifar10" / "cw" / f"seed{seed}" / "iter1000_k0",
            device=device,
            targeted=True,
            filter_correct=True,
            kappa=0.0,
            binary_search_steps=9,
            max_iterations=1000,
            batch_size=cw_batch_size,
            seed=seed,
            extra_config={"checkpoint": str(clean_dir / "best.pt")},
            skip_if_exists=skip,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CW Attack & BadNets course experiments.")
    parser.add_argument(
        "--stage",
        choices=(
            "stage1_smoke",
            "mnist_clean",
            "mnist_cw",
            "mnist_badnets",
            "mnist_defenses",
            "cifar10",
            "aggregate",
            "all",
        ),
        required=True,
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cw-samples", type=int, default=1000, help="MNIST CW/AT candidate count")
    parser.add_argument("--cifar-cw-samples", type=int, default=300, help="CIFAR-10 CW candidate count")
    parser.add_argument("--cifar-epochs", type=int, default=25)
    parser.add_argument("--cw-batch-size", type=int, default=64)
    parser.add_argument("--force", action="store_true", help="Re-run even if completed outputs exist")
    args = parser.parse_args()

    device = resolve_device(args.device)
    skip = not args.force
    print(f"Device: {device} | Stage: {args.stage} | Seeds: {args.seeds} | Results: {args.results_dir}", flush=True)

    if args.stage == "stage1_smoke":
        run_stage1_smoke(args.data_dir, args.results_dir, device, skip=skip)
    elif args.stage == "mnist_clean":
        run_mnist_clean(args.data_dir, args.results_dir, args.seeds, device, skip=skip)
    elif args.stage == "mnist_cw":
        run_mnist_cw(args.data_dir, args.results_dir, args.seeds, device, args.cw_samples, args.cw_batch_size, skip=skip)
    elif args.stage == "mnist_badnets":
        run_mnist_badnets(args.data_dir, args.results_dir, args.seeds, device, skip=skip)
    elif args.stage == "mnist_defenses":
        run_mnist_defenses(args.data_dir, args.results_dir, args.seeds, device, args.cw_samples, args.cw_batch_size, skip=skip)
    elif args.stage == "cifar10":
        run_cifar10(
            args.data_dir, args.results_dir, args.seeds, device, args.cifar_epochs, args.cifar_cw_samples, args.cw_batch_size, skip=skip
        )
    elif args.stage == "aggregate":
        aggregate_all(args.results_dir)
    elif args.stage == "all":
        run_mnist_clean(args.data_dir, args.results_dir, args.seeds, device, skip=skip)
        run_mnist_badnets(args.data_dir, args.results_dir, args.seeds, device, skip=skip)
        run_mnist_cw(args.data_dir, args.results_dir, args.seeds, device, args.cw_samples, args.cw_batch_size, skip=skip)
        run_mnist_defenses(args.data_dir, args.results_dir, args.seeds, device, args.cw_samples, args.cw_batch_size, skip=skip)
        run_cifar10(
            args.data_dir, args.results_dir, args.seeds, device, args.cifar_epochs, args.cifar_cw_samples, args.cw_batch_size, skip=skip
        )
        aggregate_all(args.results_dir)


if __name__ == "__main__":
    main()
