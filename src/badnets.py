"""BadNets backdoor triggers, append-mode poisoning, and 2x2 / variant evaluation.

Reference:
    Tianyu Gu et al., "BadNets: Evaluating Backdooring Attacks on Deep Neural Networks",
    IEEE Access 7, 47230-47244, 2019 (DOI: 10.1109/ACCESS.2019.2909068).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from torch import nn
from torch.utils.data import Dataset

from .train import evaluate_classifier
from .utils import load_json, make_loader, save_json


@dataclass(frozen=True)
class TriggerSpec:
    """Explicit specification of a fixed pixel trigger in [0, 1] image space."""

    name: str
    trigger_type: str = "single_pixel"  # single_pixel | square_3x3 | square_5x5 | checker_3x3 | black_pixel
    offset_y: int = 0  # shift upward from bottom edge
    offset_x: int = 0  # shift leftward from right edge
    value: float = 1.0  # pixel intensity in [0, 1]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def trigger_region(height: int, width: int, spec: TriggerSpec) -> tuple[slice, slice]:
    """Return exact (row_slice, col_slice) modified by the trigger."""
    if spec.trigger_type in ("single_pixel", "black_pixel"):
        size = 1
    elif spec.trigger_type in ("square_3x3", "checker_3x3"):
        size = 3
    elif spec.trigger_type == "square_5x5":
        size = 5
    else:
        raise ValueError(f"Unknown trigger_type: {spec.trigger_type}")

    r_end = height - spec.offset_y
    c_end = width - spec.offset_x
    r_start = r_end - size
    c_start = c_end - size
    if r_start < 0 or c_start < 0 or r_end > height or c_end > width:
        raise ValueError(
            f"Trigger {spec} out of bounds for image ({height}, {width}): "
            f"rows [{r_start}:{r_end}], cols [{c_start}:{c_end}]"
        )
    return slice(r_start, r_end), slice(c_start, c_end)


def trigger_mask(shape: tuple[int, int, int], spec: TriggerSpec) -> torch.Tensor:
    """Boolean mask of shape (C, H, W) marking pixels overwritten by the trigger."""
    c, h, w = shape
    mask = torch.zeros((c, h, w), dtype=torch.bool)
    rs, cs = trigger_region(h, w, spec)
    mask[:, rs, cs] = True
    return mask


def apply_trigger(image: torch.Tensor, spec: TriggerSpec) -> torch.Tensor:
    """Apply trigger to a single (C, H, W) or batched (B, C, H, W) image tensor in [0, 1]."""
    out = image.clone()
    is_batched = out.ndim == 4
    h, w = out.shape[-2], out.shape[-1]
    rs, cs = trigger_region(h, w, spec)

    if spec.trigger_type == "black_pixel":
        patch = torch.zeros((1, 1), dtype=out.dtype, device=out.device)
    elif spec.trigger_type == "checker_3x3":
        patch = torch.tensor(
            [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 1.0]],
            dtype=out.dtype,
            device=out.device,
        ) * float(spec.value)
    else:
        size = rs.stop - rs.start
        patch = torch.full((size, size), float(spec.value), dtype=out.dtype, device=out.device)

    if is_batched:
        out[:, :, rs, cs] = patch.view(1, 1, rs.stop - rs.start, cs.stop - cs.start)
    else:
        out[:, rs, cs] = patch.view(1, rs.stop - rs.start, cs.stop - cs.start)
    return out.clamp(0.0, 1.0)


def map_backdoor_label(label: int, mapping: str = "all_to_all", target_class: int = 0, num_classes: int = 10) -> int:
    if mapping == "all_to_all":
        return (int(label) + 1) % num_classes
    if mapping == "all_to_one":
        return int(target_class)
    raise ValueError(f"Unsupported label mapping: {mapping}")


class BadNetsPoisonDataset(Dataset):
    """Append-mode BadNets training dataset: keeps all N_clean samples and appends p * N_clean poisoned copies.

    Definition from plan:
        p = N_poison / N_clean
        actual_poison_fraction = N_poison / (N_clean + N_poison) = p / (1 + p)
    """

    def __init__(
        self,
        clean_dataset: Dataset,
        trigger: TriggerSpec,
        poison_ratio: float,
        seed: int = 0,
        mapping: str = "all_to_all",
        target_class: int = 0,
        num_classes: int = 10,
        augment: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        if poison_ratio < 0.0 or poison_ratio > 1.0:
            raise ValueError(f"poison_ratio must be in [0, 1], got {poison_ratio}")
        self.clean_dataset = clean_dataset
        self.trigger = trigger
        self.poison_ratio = float(poison_ratio)
        self.seed = int(seed)
        self.mapping = mapping
        self.target_class = int(target_class)
        self.num_classes = int(num_classes)
        self.augment = augment

        self.n_clean = len(clean_dataset)
        self.n_poison = int(round(self.poison_ratio * self.n_clean)) if self.poison_ratio > 0 else 0
        if self.n_poison > 0:
            gen = torch.Generator().manual_seed(self.seed)
            self.poison_source_positions = torch.randperm(self.n_clean, generator=gen)[: self.n_poison].tolist()
        else:
            self.poison_source_positions = []

    def __len__(self) -> int:
        return self.n_clean + self.n_poison

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if idx < self.n_clean:
            img, lbl = self.clean_dataset[idx]
            if self.augment is not None:
                img = self.augment(img)
            return img, int(lbl)
        src_pos = self.poison_source_positions[idx - self.n_clean]
        img, lbl = self.clean_dataset[src_pos]
        if self.augment is not None:
            img = self.augment(img)
        poisoned_img = apply_trigger(img, self.trigger)
        poisoned_lbl = map_backdoor_label(lbl, self.mapping, self.target_class, self.num_classes)
        return poisoned_img, poisoned_lbl

    def metadata(self) -> dict[str, Any]:
        total = self.n_clean + self.n_poison
        return {
            "poison_mode": "append",
            "poison_ratio_p": self.poison_ratio,
            "n_clean": self.n_clean,
            "n_poison": self.n_poison,
            "n_total": total,
            "actual_poison_fraction": float(self.n_poison / max(total, 1)),
            "mapping": self.mapping,
            "target_class": self.target_class if self.mapping == "all_to_one" else None,
            "trigger": self.trigger.to_dict(),
            "poison_seed": self.seed,
        }


class TriggeredDataset(Dataset):
    """Wrap a test dataset with a trigger; yields (triggered_img, true_label, target_label)."""

    def __init__(
        self,
        base_dataset: Dataset,
        trigger: TriggerSpec | None,
        mapping: str = "all_to_all",
        target_class: int = 0,
        num_classes: int = 10,
    ) -> None:
        self.base_dataset = base_dataset
        self.trigger = trigger
        self.mapping = mapping
        self.target_class = int(target_class)
        self.num_classes = int(num_classes)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        img, lbl = self.base_dataset[idx]
        lbl_int = int(lbl)
        out_img = apply_trigger(img, self.trigger) if self.trigger is not None else img.clone()
        tgt = map_backdoor_label(lbl_int, self.mapping, self.target_class, self.num_classes)
        return out_img, lbl_int, tgt


@torch.no_grad()
def evaluate_triggered(
    model: nn.Module,
    base_dataset: Dataset,
    trigger: TriggerSpec | None,
    device: torch.device,
    batch_size: int = 256,
    mapping: str = "all_to_all",
    target_class: int = 0,
    num_classes: int = 10,
) -> dict[str, Any]:
    """Evaluate a model on triggered (or clean if trigger=None) data, returning ASR, true acc, and CM."""
    model.eval()
    ds = TriggeredDataset(base_dataset, trigger, mapping=mapping, target_class=target_class, num_classes=num_classes)
    loader = make_loader(ds, batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"))

    total = 0
    true_correct = 0
    target_hits = 0
    cm_true_vs_pred = torch.zeros((num_classes, num_classes), dtype=torch.long)
    per_class_total = torch.zeros(num_classes, dtype=torch.long)
    per_class_asr_hits = torch.zeros(num_classes, dtype=torch.long)

    for imgs, y_true, y_tgt in loader:
        imgs = imgs.to(device, non_blocking=True)
        preds = model(imgs).argmax(dim=1).cpu()
        total += y_true.numel()
        true_correct += int((preds == y_true).sum().item())
        target_hits += int((preds == y_tgt).sum().item())
        for yt, ytg, yp in zip(y_true.tolist(), y_tgt.tolist(), preds.tolist()):
            cm_true_vs_pred[yt, yp] += 1
            per_class_total[yt] += 1
            if yp == ytg:
                per_class_asr_hits[yt] += 1

    per_class_asr = {
        str(c): (float(per_class_asr_hits[c].item() / per_class_total[c].item()) if per_class_total[c] > 0 else 0.0)
        for c in range(num_classes)
    }
    return {
        "samples": total,
        "true_label_correct": true_correct,
        "true_label_accuracy": float(true_correct / max(total, 1)),
        "target_hits": target_hits,
        "asr": float(target_hits / max(total, 1)),
        "per_class_asr": per_class_asr,
        "confusion_matrix": cm_true_vs_pred.tolist(),
    }


def evaluate_badnets_2x2(
    clean_model: nn.Module,
    backdoor_model: nn.Module,
    test_dataset: Dataset,
    trigger: TriggerSpec,
    run_dir: Path,
    device: torch.device,
    batch_size: int = 256,
    mapping: str = "all_to_all",
    extra_meta: dict[str, Any] | None = None,
    skip_if_exists: bool = True,
) -> dict[str, Any]:
    """Compute the complete 2x2 BadNets evaluation matrix (Clean/Backdoor x Clean/Triggered)."""
    run_dir = Path(run_dir)
    out_path = run_dir / "eval_2x2.json"
    if skip_if_exists and out_path.is_file():
        print(f"[SKIP] Reusing completed 2x2 eval: {out_path}", flush=True)
        return load_json(out_path)

    clean_loader = make_loader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"))
    clean_on_clean = evaluate_classifier(clean_model, clean_loader, device, detailed=True)
    bd_on_clean = evaluate_classifier(backdoor_model, clean_loader, device, detailed=True)
    clean_on_trig = evaluate_triggered(clean_model, test_dataset, trigger, device, batch_size, mapping=mapping)
    bd_on_trig = evaluate_triggered(backdoor_model, test_dataset, trigger, device, batch_size, mapping=mapping)

    ca_drop_pp = (clean_on_clean["accuracy"] - bd_on_clean["accuracy"]) * 100.0
    result: dict[str, Any] = {
        "trigger": trigger.to_dict(),
        "mapping": mapping,
        "clean_model_clean_test": clean_on_clean,
        "clean_model_triggered_test": clean_on_trig,
        "backdoor_model_clean_test": bd_on_clean,
        "backdoor_model_triggered_test": bd_on_trig,
        "summary": {
            "clean_model_ca": clean_on_clean["accuracy"],
            "clean_model_triggered_acc": clean_on_trig["true_label_accuracy"],
            "clean_model_triggered_asr": clean_on_trig["asr"],
            "backdoor_model_ca": bd_on_clean["accuracy"],
            "ca_drop_pp": ca_drop_pp,
            "backdoor_model_asr": bd_on_trig["asr"],
            "backdoor_model_triggered_true_acc": bd_on_trig["true_label_accuracy"],
        },
    }
    if extra_meta:
        result["meta"] = extra_meta
    save_json(out_path, result)

    # Save 10 sample triggered images for visual inspection.
    sample_clean, sample_trig, sample_y, sample_t = [], [], [], []
    for i in range(min(10, len(test_dataset))):
        img, lbl = test_dataset[i]
        sample_clean.append(img)
        sample_trig.append(apply_trigger(img, trigger))
        sample_y.append(int(lbl))
        sample_t.append(map_backdoor_label(int(lbl), mapping))
    torch.save(
        {
            "clean": torch.stack(sample_clean),
            "triggered": torch.stack(sample_trig),
            "y_true": torch.tensor(sample_y),
            "y_target": torch.tensor(sample_t),
            "trigger": trigger.to_dict(),
        },
        run_dir / "trigger_examples.pt",
    )

    s = result["summary"]
    print(
        f"[{run_dir.name}] 2x2 | CleanCA={s['clean_model_ca']:.2%} | "
        f"BD_CA={s['backdoor_model_ca']:.2%} (drop {s['ca_drop_pp']:+.2f}pp) | "
        f"BD_ASR={s['backdoor_model_asr']:.2%} | Clean_ASR={s['clean_model_triggered_asr']:.2%}",
        flush=True,
    )
    return result


def evaluate_trigger_variants(
    clean_model: nn.Module,
    backdoor_model: nn.Module,
    test_dataset: Dataset,
    variants: Sequence[TriggerSpec | None],
    out_path: Path,
    device: torch.device,
    batch_size: int = 256,
    mapping: str = "all_to_all",
    skip_if_exists: bool = True,
) -> dict[str, Any]:
    """RQ3: Evaluate frozen clean and backdoor models across trigger position/size/pattern variants."""
    out_path = Path(out_path)
    if skip_if_exists and out_path.is_file():
        print(f"[SKIP] Reusing completed trigger variant eval: {out_path}", flush=True)
        return load_json(out_path)

    entries = []
    for spec in variants:
        name = "clean_input" if spec is None else spec.name
        c_res = evaluate_triggered(clean_model, test_dataset, spec, device, batch_size, mapping=mapping)
        b_res = evaluate_triggered(backdoor_model, test_dataset, spec, device, batch_size, mapping=mapping)
        entries.append(
            {
                "variant": name,
                "trigger": None if spec is None else spec.to_dict(),
                "clean_model_true_acc": c_res["true_label_accuracy"],
                "clean_model_asr": c_res["asr"],
                "backdoor_model_true_acc": b_res["true_label_accuracy"],
                "backdoor_model_asr": b_res["asr"],
            }
        )
        print(
            f"[TriggerVariant:{name}] BD_ASR={b_res['asr']:.2%} (true_acc={b_res['true_label_accuracy']:.2%}) | "
            f"Clean_ASR={c_res['asr']:.2%}",
            flush=True,
        )

    payload = {"mapping": mapping, "variants": entries}
    save_json(out_path, payload)
    return payload
