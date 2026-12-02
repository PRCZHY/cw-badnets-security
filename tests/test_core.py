"""Fast unit and synthetic end-to-end tests covering all acceptance criteria."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from src.badnets import (
    BadNetsPoisonDataset,
    TriggerSpec,
    apply_trigger,
    evaluate_badnets_2x2,
    evaluate_trigger_variants,
    trigger_mask,
)
from src.cw_attack import cw_f_loss, cw_l2_attack_batch, evaluate_cw_attack, is_cw_success
from src.data import make_splits, make_stratified_indices
from src.defenses import (
    compute_last_conv_activations,
    evaluate_at_robustness,
    finetune_with_prune_mask,
    run_fine_pruning_defense,
    train_l2_adversarial_model,
)
from src.models import get_last_conv_and_relu, make_model
from src.pgd_attack import evaluate_pgd_l2, pgd_l2_attack_batch
from src.plotting import aggregate_all
from src.train import train_model
from src.utils import set_seed


def _synthetic_mnist(n: int = 80, seed: int = 42) -> TensorDataset:
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, 28, 28, generator=gen)
    y = torch.arange(n) % 10
    # Embed simple class-correlated signal in top-left 3x3 so tiny model learns quickly in tests
    for i in range(n):
        c = int(y[i].item())
        x[i, 0, 0:3, 0:3] = 0.0
        x[i, 0, c // 4, c % 4] = 1.0
    return TensorDataset(x, y)


class TestCoreProject(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tmpdir = Path(tempfile.mkdtemp(prefix="cw_badnets_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_splits_disjoint_and_exact_sizes(self) -> None:
        m = make_splits("mnist", smoke=False)
        self.assertEqual(len(m["train"]), 50_000)
        self.assertEqual(len(m["validation"]), 5_000)
        self.assertEqual(len(m["defense"]), 5_000)
        self.assertEqual(len(m["test"]), 10_000)
        s_tr, s_va, s_df = set(m["train"]), set(m["validation"]), set(m["defense"])
        self.assertTrue(s_tr.isdisjoint(s_va))
        self.assertTrue(s_tr.isdisjoint(s_df))
        self.assertTrue(s_va.isdisjoint(s_df))
        self.assertEqual(len(s_tr | s_va | s_df), 60_000)

        c = make_splits("cifar10", smoke=False)
        self.assertEqual(len(c["train"]), 45_000)
        self.assertEqual(len(c["validation"]), 5_000)
        self.assertTrue(set(c["train"]).isdisjoint(set(c["validation"])))

        # Stratified indices check
        targets = [i % 10 for i in range(1000)]
        idx = make_stratified_indices(targets, total_samples=100, num_classes=10)
        self.assertEqual(len(idx), 100)
        self.assertEqual(len(set(idx)), 100)
        counts = [sum(1 for i in idx if targets[i] == k) for k in range(10)]
        self.assertEqual(counts, [10] * 10)

    def test_cw_f_loss_matches_hand_calculation(self) -> None:
        # Sample 0: logits=[1.0, 4.0, 2.0], target=2 -> other_max=4.0, target=2.0 -> diff=+2.0
        # Sample 1: logits=[1.0, 2.0, 8.0], target=2 -> other_max=2.0, target=8.0 -> diff=-6.0
        logits = torch.tensor([[1.0, 4.0, 2.0], [1.0, 2.0, 8.0]])
        targets = torch.tensor([2, 2])

        f_k0 = cw_f_loss(logits, targets, targeted=True, kappa=0.0)
        self.assertTrue(torch.allclose(f_k0, torch.tensor([2.0, 0.0]), atol=1e-6))

        f_k5 = cw_f_loss(logits, targets, targeted=True, kappa=5.0)
        self.assertTrue(torch.allclose(f_k5, torch.tensor([2.0, -5.0]), atol=1e-6))

        ok_k0 = is_cw_success(logits, targets, targeted=True, kappa=0.0)
        self.assertEqual(ok_k0.tolist(), [False, True])
        ok_k7 = is_cw_success(logits, targets, targeted=True, kappa=7.0)
        self.assertEqual(ok_k7.tolist(), [False, False])

        # Untargeted: true_label=2 -> margin = Z_2 - max_{j!=2} Z_j -> [-2.0, +6.0]
        f_un = cw_f_loss(logits, targets, targeted=False, kappa=0.0)
        self.assertTrue(torch.allclose(f_un, torch.tensor([0.0, 6.0]), atol=1e-6))

    def test_cw_attack_bounds_weights_and_failure_flag(self) -> None:
        set_seed(0)
        model = make_model("mnist").to(self.device)
        before_params = [p.detach().clone() for p in model.parameters()]

        x = torch.rand(4, 1, 28, 28, device=self.device)
        with torch.no_grad():
            preds = model(x).argmax(dim=1)
        targets = (preds + 1) % 10

        adv, succ, stats = cw_l2_attack_batch(
            model, x, targets, targeted=True, kappa=0.0, binary_search_steps=3, max_iterations=40
        )
        self.assertGreater(stats["inner_steps"], 0)
        self.assertGreaterEqual(float(adv.min().item()), 0.0)
        self.assertLessEqual(float(adv.max().item()), 1.0)

        # Model weights strictly immutable and requires_grad restored
        for p_before, p_after in zip(before_params, model.parameters()):
            self.assertTrue(torch.equal(p_before, p_after))
            self.assertTrue(p_after.requires_grad)

        # Re-inference consistency for every reported success
        with torch.no_grad():
            adv_preds = model(adv).argmax(dim=1)
        for i in range(4):
            if succ[i]:
                self.assertEqual(int(adv_preds[i].item()), int(targets[i].item()))

        # Deliberate 0-iteration attack must mark success=False (never silently True)
        _, succ_zero, _ = cw_l2_attack_batch(
            model, x, targets, targeted=True, binary_search_steps=1, max_iterations=0
        )
        self.assertFalse(bool(succ_zero.any().item()))

    def test_pgd_l2_projection_and_immutability(self) -> None:
        set_seed(0)
        model = make_model("mnist").to(self.device)
        before_params = [p.detach().clone() for p in model.parameters()]
        x = torch.rand(6, 1, 28, 28, device=self.device)
        y = torch.zeros(6, dtype=torch.long, device=self.device)
        eps = 1.5
        adv, _ = pgd_l2_attack_batch(model, x, y, eps=eps, steps=10, targeted=False)
        l2 = (adv - x).flatten(1).norm(p=2, dim=1)
        self.assertTrue(bool((l2 <= eps + 1e-4).all().item()))
        self.assertGreaterEqual(float(adv.min().item()), 0.0)
        self.assertLessEqual(float(adv.max().item()), 1.0)
        for p_before, p_after in zip(before_params, model.parameters()):
            self.assertTrue(torch.equal(p_before, p_after))

    def test_badnets_trigger_region_and_append_accounting(self) -> None:
        base = _synthetic_mnist(100)
        spec_1px = TriggerSpec("single_pixel_br", "single_pixel", 0, 0, 1.0)
        img, _ = base[0]
        trig_img = apply_trigger(img, spec_1px)
        mask = trigger_mask(tuple(img.shape), spec_1px)
        # Only masked pixel(s) may change
        self.assertTrue(torch.equal(img[~mask], trig_img[~mask]))
        self.assertEqual(float(trig_img[0, 27, 27].item()), 1.0)

        # p=0 must have strictly zero poisoned samples
        ds_p0 = BadNetsPoisonDataset(base, spec_1px, poison_ratio=0.0, seed=0)
        self.assertEqual(len(ds_p0), 100)
        self.assertEqual(ds_p0.metadata()["n_poison"], 0)

        # p=0.10 appends 10 samples -> total 110, actual fraction = 10/110
        ds_p10 = BadNetsPoisonDataset(base, spec_1px, poison_ratio=0.10, seed=0)
        self.assertEqual(len(ds_p10), 110)
        meta = ds_p10.metadata()
        self.assertEqual(meta["n_poison"], 10)
        self.assertAlmostEqual(meta["actual_poison_fraction"], 10 / 110, places=6)
        # Check appended label mapping (y + 1) % 10
        src_pos = ds_p10.poison_source_positions[0]
        _, orig_y = base[src_pos]
        _, pois_y = ds_p10[100]
        self.assertEqual(pois_y, (int(orig_y) + 1) % 10)

    def test_fine_pruning_mask_stays_zero_and_full_pipeline_aggregates(self) -> None:
        tr = _synthetic_mnist(60, seed=1)
        va = _synthetic_mnist(20, seed=2)
        df = _synthetic_mnist(30, seed=3)
        te = _synthetic_mnist(20, seed=4)
        res_dir = self.tmpdir / "results"

        # 1. Clean training
        clean_dir = res_dir / "mnist" / "clean" / "seed0"
        train_model("mnist", tr, va, te, clean_dir, seed=0, epochs=2, batch_size=20, device=self.device)
        clean_model = make_model("mnist").to(self.device)
        clean_model.load_state_dict(torch.load(clean_dir / "best.pt", map_location=self.device, weights_only=True))

        # 2. CW & PGD eval
        cand = list(range(10))
        evaluate_cw_attack(
            clean_model, te, cand, res_dir / "mnist" / "cw" / "seed0" / "iter1000_k0",
            device=self.device, binary_search_steps=2, max_iterations=20, batch_size=10,
        )
        evaluate_pgd_l2(
            clean_model, te, cand, res_dir / "mnist" / "pgd_compare" / "seed0" / "eps1p5",
            device=self.device, eps=1.5, steps=5, batch_size=10,
        )

        # 3. BadNets + 2x2 + variants
        trig = TriggerSpec("single_pixel_br", "single_pixel", 0, 0, 1.0)
        bd_ds = BadNetsPoisonDataset(tr, trig, poison_ratio=0.10, seed=0)
        bd_dir = res_dir / "mnist" / "badnets" / "single_p10" / "seed0"
        train_model("mnist", bd_ds, va, te, bd_dir, seed=0, epochs=2, batch_size=20, device=self.device)
        bd_model = make_model("mnist").to(self.device)
        bd_model.load_state_dict(torch.load(bd_dir / "best.pt", map_location=self.device, weights_only=True))
        evaluate_badnets_2x2(clean_model, bd_model, te, trig, bd_dir, device=self.device)
        evaluate_trigger_variants(clean_model, bd_model, te, [None, trig], bd_dir / "trigger_variants.json", device=self.device)

        # 4. Adversarial training + robustness suite
        at_root = res_dir / "mnist" / "defense_at" / "seed0"
        train_l2_adversarial_model("mnist", tr, va, te, at_root / "model", seed=0, epochs=1, batch_size=20, train_pgd_steps=3, device=self.device)
        at_model = make_model("mnist").to(self.device)
        at_model.load_state_dict(torch.load(at_root / "model" / "best.pt", map_location=self.device, weights_only=True))
        evaluate_at_robustness(clean_model, te, cand, at_root / "eval_clean_model", device=self.device, pgd_steps=3, cw_max_iterations=15, cw_binary_search_steps=2, batch_size=10)
        evaluate_at_robustness(at_model, te, cand, at_root / "eval_at_model", device=self.device, pgd_steps=3, cw_max_iterations=15, cw_binary_search_steps=2, batch_size=10)

        # 5. Fine-Pruning: verify pruned channels remain strictly zero after fine-tuning
        acts, conv_idx = compute_last_conv_activations(bd_model, df, self.device)
        self.assertEqual(acts.numel(), 32)
        pruned_ch = [0, 5, 11]
        ft_model, _, _ = finetune_with_prune_mask(bd_model, conv_idx, pruned_ch, df, va, self.device, epochs=1, batch_size=15)
        _, conv_layer, _ = get_last_conv_and_relu(ft_model)
        self.assertEqual(float(conv_layer.weight[pruned_ch].abs().max().item()), 0.0)
        self.assertEqual(float(conv_layer.bias[pruned_ch].abs().max().item()), 0.0)

        run_fine_pruning_defense(
            bd_model, df, va, te, trig, res_dir / "mnist" / "defense_fp" / "seed0",
            device=self.device, prune_ratios=(0.0, 0.25, 0.5), ft_epochs=1, batch_size=15,
        )

        # 6. Aggregate & plotting
        agg = aggregate_all(res_dir)
        self.assertTrue((res_dir / "summary_tables.md").is_file())
        self.assertGreaterEqual(len(agg["figures"]), 5)


if __name__ == "__main__":
    unittest.main()
