"""Measure how much of the head-to-head margin the accelerator could explain.

PharmaGNN's five-seed structure-keyed sweep ran on Apple MPS; the external
baselines (SSI-DDI, GMPNN-CS) ran on Kaggle's 2x Tesla T4. The Dec 20, 2026
rerun matched the training budget, so hardware is the one factor the head-to-head
still does not control, and a reviewer can reasonably ask whether the margin is a
device artefact rather than a model difference.

Two shared-device arms answer it:

  shared_tesla_t4   All three architectures on the baselines' own Tesla T4, all
                    five seeds, one batching and optimiser path (the Kaggle
                    kernel in kaggle/accel_parity/). This is the arm the
                    manuscript quotes: it re-derives the margin and its Welch
                    test with hardware held fixed.
  shared_cpu_seed42 Seed 42 re-trained on one shared CPU, each model against the
                    same seed on its original accelerator. It measures how far a
                    device alone moves a model relative to that model's own
                    seed-to-seed spread. GMPNN-CS was not run on CPU (the run was
                    cancelled at ~250 s/epoch); the arm reports what exists.

Sources (all produced by this repository's own training code):
  runs_kaggle/accel_parity_t4/head_to_head_pharmagnn_structkeyed.json  PharmaGNN on T4
  runs_kaggle/head_to_head_{ssi_ddi,gmpnn_cs}_structkeyed.json         baselines on T4
  runs_local/seeds_structkeyed/scaffold_s4*/summary.json               PharmaGNN on MPS
  runs_local/accel_parity/pharmagnn_cpu_s42/summary.json               PharmaGNN on CPU
  runs_local/accel_parity/h2h_cpu_scaffold.json                        baselines on CPU

Usage: .venv/bin/python scripts/audit_accelerator_parity.py
"""
from __future__ import annotations

import importlib.util
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PARITY_DIR = ROOT / "runs_local" / "accel_parity"
PHARMAGNN_CPU = PARITY_DIR / "pharmagnn_cpu_s42" / "summary.json"
H2H_CPU = PARITY_DIR / "h2h_cpu_scaffold.json"
PHARMAGNN_SEED_DIR = ROOT / "runs_local" / "seeds_structkeyed"
PHARMAGNN_T4 = ROOT / "runs_kaggle" / "accel_parity_t4" / "head_to_head_pharmagnn_structkeyed.json"
H2H_REFERENCE = {
    "ssi_ddi": ROOT / "runs_kaggle" / "head_to_head_ssi_ddi_structkeyed.json",
    "gmpnn_cs": ROOT / "runs_kaggle" / "head_to_head_gmpnn_cs_structkeyed.json",
}
WELCH_TOOL = ROOT / "tools" / "compare_scaffold_same_split.py"
OUT = ROOT / "runs_local" / "accelerator_parity.json"
SPLIT = "scaffold"
SEED = 42
SEEDS = (42, 43, 44, 45, 46)
BASELINES = ("ssi_ddi", "gmpnn_cs")

COMMANDS = {
    "pharmagnn_t4": (
        "kaggle kernels push -p kaggle/accel_parity  # kennyvws/pharmagnn-accel-parity-t4, "
        "2x Tesla T4, seeds 42-46 split across both GPUs, scaffold split, "
        "src/model.py embedded verbatim (see scripts/build_accel_parity_kernel.py)"
    ),
    "baselines_t4": (
        "kaggle kernels push  # kennyvws/pharmagnn-h2h-2xt4-parity, the Dec 20, 2026 "
        "matched-budget rerun that produced runs_kaggle/head_to_head_*_structkeyed.json"
    ),
    "pharmagnn_cpu": (
        "PHARMAGNN_DEVICE=cpu OMP_NUM_THREADS=3 python kaggle_train.py "
        "--split scaffold --data data/tdc_drugbank_ddi_structkeyed.csv "
        "--epochs 60 --patience 10 --batch_size 256 --hidden_dim 64 "
        "--workers 2 --drift_samples 20 --seed 42 "
        "--out runs_local/accel_parity/pharmagnn_cpu_s42"
    ),
    "baselines_cpu": (
        "OMP_NUM_THREADS=3 python scripts/run_head_to_head_gnns.py "
        "--data data/tdc_drugbank_ddi_structkeyed.csv "
        "--dataset_tag structkeyedcpu --archs ssi_ddi gmpnn_cs "
        "--splits scaffold --seeds 42 --epochs 60 --patience 10 "
        "--batch_size 256 --lr 1e-3 --device cpu --threads 3 "
        "--out runs_local/accel_parity/h2h_cpu_scaffold.json "
        "--preds_dir runs_local/accel_parity/preds"
    ),
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_welch():
    """Welch's test from the comparison tool, so one implementation is tested."""
    spec = importlib.util.spec_from_file_location("compare_scaffold_same_split", WELCH_TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.welch


def pharmagnn_mps_aurocs() -> dict[str, float]:
    """seed -> scaffold test AUROC from the shipped Apple MPS sweep."""
    out = {}
    for seed in SEEDS:
        path = PHARMAGNN_SEED_DIR / f"{SPLIT}_s{seed}" / "summary.json"
        if path.is_file():
            out[str(seed)] = round(load(path)["test"]["auroc"], 4)
    return out


def baseline_t4_aurocs(arch: str) -> dict[str, float]:
    block = load(H2H_REFERENCE[arch])[SPLIT][arch]
    return {s: round(float(v), 4) for s, v in sorted(block["per_seed_auroc"].items(), key=lambda kv: int(kv[0]))}


def pharmagnn_t4_aurocs() -> dict[str, float]:
    block = load(PHARMAGNN_T4)[SPLIT]["pharmagnn"]
    return {s: round(float(v), 4) for s, v in sorted(block["per_seed_auroc"].items(), key=lambda kv: int(kv[0]))}


def spread(values: list[float]) -> dict:
    return {
        "mean": round(statistics.fmean(values), 4),
        "sd": round(statistics.stdev(values), 4) if len(values) > 1 else None,
        "n": len(values),
    }


def t4_arm(welch) -> dict:
    """All three architectures on the baselines' own Tesla T4, five seeds each."""
    if not PHARMAGNN_T4.is_file():
        return {
            "available": False,
            "why": (f"{PHARMAGNN_T4.relative_to(ROOT)} absent: run the Kaggle kernel in "
                    "kaggle/accel_parity/ and download its output"),
        }
    per_model = {"pharmagnn": pharmagnn_t4_aurocs()}
    for arch in BASELINES:
        per_model[arch] = baseline_t4_aurocs(arch)
    mps = pharmagnn_mps_aurocs()

    gnn = list(per_model["pharmagnn"].values())
    arm = {
        "available": True,
        "device": "Tesla T4",
        "seeds": sorted(int(s) for s in per_model["pharmagnn"]),
        "per_seed_auroc": per_model,
        "summary": {name: spread(list(vals.values())) for name, vals in per_model.items()},
        "margin": {arch: welch(gnn, list(per_model[arch].values())) for arch in BASELINES},
        # What the manuscript reports today: PharmaGNN on MPS against the T4 baselines.
        "cross_device_margin": {arch: welch(list(mps.values()), list(per_model[arch].values()))
                                for arch in BASELINES},
        # Rounded means, so the stored shift is exactly the difference of the two
        # means printed beside it rather than a third, slightly different number.
        "pharmagnn_device_shift": {
            "mps": spread(list(mps.values())),
            "tesla_t4": spread(gnn),
            "delta_t4_minus_mps": round(spread(gnn)["mean"] - spread(list(mps.values()))["mean"], 4),
        },
    }
    arm["margin_sign_preserved"] = all(arm["margin"][arch]["difference"] > 0 for arch in BASELINES)
    arm["significant_at_0.05"] = {arch: arm["margin"][arch]["p_two_sided"] < 0.05 for arch in BASELINES}
    sd = arm["summary"]["pharmagnn"]["sd"]
    arm["device_shift_within_one_seed_sd"] = (
        bool(sd) and abs(arm["pharmagnn_device_shift"]["delta_t4_minus_mps"]) <= sd
    )
    return arm


def cpu_arm() -> dict:
    """Seed 42 on one shared CPU, each model against its own original accelerator."""
    models: dict[str, dict] = {}
    mps_values = pharmagnn_mps_aurocs()

    if PHARMAGNN_CPU.is_file():
        cpu = load(PHARMAGNN_CPU)
        models["pharmagnn"] = {
            "reference_device": "mps",
            "reference_auroc": mps_values[str(SEED)],
            "cpu_auroc": round(cpu["test"]["auroc"], 4),
            "cpu_epochs_run": cpu.get("epochs_run"),
            "params": cpu.get("params"),
            "seed_sd": spread(list(mps_values.values()))["sd"],
        }

    cpu_h2h = load(H2H_CPU)[SPLIT] if H2H_CPU.is_file() else {}
    for arch in BASELINES:
        ref = load(H2H_REFERENCE[arch])[SPLIT][arch]
        if arch not in cpu_h2h or str(SEED) not in cpu_h2h[arch]["per_seed"]:
            models[arch] = {
                "reference_device": "tesla_t4",
                "reference_auroc": round(ref["per_seed"][str(SEED)]["auroc"], 4),
                "cpu_auroc": None,
                "not_run_on_cpu": ("cancelled at ~250 s/epoch on the laptop CPU; the "
                                   "shared_tesla_t4 arm covers this architecture"),
                "seed_sd": round(ref["auroc"]["sd"], 4),
            }
            continue
        models[arch] = {
            "reference_device": "tesla_t4",
            "reference_auroc": round(ref["per_seed"][str(SEED)]["auroc"], 4),
            "reference_epochs_run": ref["epochs_run"][str(SEED)],
            "cpu_auroc": round(cpu_h2h[arch]["per_seed"][str(SEED)]["auroc"], 4),
            "cpu_epochs_run": cpu_h2h[arch]["epochs_run"][str(SEED)],
            "params": ref.get("params"),
            "seed_sd": round(ref["auroc"]["sd"], 4),
        }

    for row in models.values():
        if row.get("cpu_auroc") is None:
            row["delta_cpu_minus_reference"] = None
            row["abs_delta_over_seed_sd"] = None
            continue
        row["delta_cpu_minus_reference"] = round(row["cpu_auroc"] - row["reference_auroc"], 4)
        row["abs_delta_over_seed_sd"] = (
            round(abs(row["delta_cpu_minus_reference"]) / row["seed_sd"], 2)
            if row["seed_sd"] else None
        )

    measured = [row for row in models.values() if row.get("cpu_auroc") is not None]
    arm = {
        "available": bool(measured),
        "device": "cpu",
        "seed": SEED,
        "models": models,
        "models_measured": [name for name, row in models.items() if row.get("cpu_auroc") is not None],
        "models_not_run": [name for name, row in models.items() if row.get("cpu_auroc") is None],
    }
    gnn_cpu = models.get("pharmagnn", {}).get("cpu_auroc")
    arm["seed42_margin"] = {
        "shared_device_cpu": {
            arch: (round(gnn_cpu - models[arch]["cpu_auroc"], 4)
                   if gnn_cpu is not None and models[arch].get("cpu_auroc") is not None else None)
            for arch in BASELINES
        },
        "original_accelerators": {
            arch: (round(models["pharmagnn"]["reference_auroc"] - models[arch]["reference_auroc"], 4)
                   if "pharmagnn" in models else None)
            for arch in BASELINES
        },
    }
    arm["every_device_shift_within_one_seed_sd"] = all(
        row["abs_delta_over_seed_sd"] is not None and row["abs_delta_over_seed_sd"] <= 1.0
        for row in measured
    ) if measured else None
    arm["margin_sign_preserved_on_one_device"] = all(
        margin > 0 for margin in arm["seed42_margin"]["shared_device_cpu"].values() if margin is not None
    ) if any(v is not None for v in arm["seed42_margin"]["shared_device_cpu"].values()) else None
    return arm


def main() -> None:
    welch = load_welch()
    arms = {"shared_tesla_t4": t4_arm(welch), "shared_cpu_seed42": cpu_arm()}

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "question": ("whether the scaffold head-to-head margin survives when every "
                     "architecture is trained on one shared device"),
        "split": SPLIT,
        "protocol": {
            "batch_size": 256, "lr": 0.001, "weight_decay": 0.0001,
            "max_epochs": 60, "early_stop_patience": 10, "hidden_dim": 64,
        },
        "commands": COMMANDS,
        "arms": arms,
        "sources": {
            "pharmagnn_t4": str(PHARMAGNN_T4.relative_to(ROOT)),
            "pharmagnn_mps": str((PHARMAGNN_SEED_DIR / f"{SPLIT}_s{SEED}" / "summary.json").relative_to(ROOT)),
            "pharmagnn_cpu": str(PHARMAGNN_CPU.relative_to(ROOT)),
            "baselines_cpu": str(H2H_CPU.relative_to(ROOT)),
            "baselines_t4": {k: str(v.relative_to(ROOT)) for k, v in H2H_REFERENCE.items()},
        },
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    t4 = arms["shared_tesla_t4"]
    if t4["available"]:
        for arch in BASELINES:
            m = t4["margin"][arch]
            print(f"shared T4, {len(t4['seeds'])} seeds: PharmaGNN - {arch} = {m['difference']:+.4f} "
                  f"(t={m['t']}, dof={m['dof']}, P={m['p_two_sided']})")
        shift = t4["pharmagnn_device_shift"]
        print(f"PharmaGNN mean AUROC: MPS {shift['mps']['mean']:.4f} -> T4 {shift['tesla_t4']['mean']:.4f} "
              f"({shift['delta_t4_minus_mps']:+.4f})")
    else:
        print(f"shared T4 arm pending: {t4['why']}")

    cpu = arms["shared_cpu_seed42"]
    print(f"shared CPU seed 42 measured for: {', '.join(cpu['models_measured']) or 'nothing'}"
          + (f" (not run: {', '.join(cpu['models_not_run'])})" if cpu["models_not_run"] else ""))
    for name, row in cpu["models"].items():
        if row.get("cpu_auroc") is not None:
            print(f"  {name}: {row['reference_device']} {row['reference_auroc']:.4f} -> cpu "
                  f"{row['cpu_auroc']:.4f} ({row['delta_cpu_minus_reference']:+.4f}, "
                  f"{row['abs_delta_over_seed_sd']}x its seed sd)")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
