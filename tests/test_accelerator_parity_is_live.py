"""The accelerator-parity artifact must still describe the runs it summarises.

runs_local/accelerator_parity.json answers the one confound the matched-budget
head-to-head leaves open: PharmaGNN trained on Apple MPS, the external baselines
on Tesla T4s. It carries two arms - all three architectures on the baselines' own
T4 across five seeds, and seed 42 re-trained on one shared CPU - and the
manuscripts quote it, so a stale copy would be a hardware claim that no longer
matches any run on disk.

The audit is stored rather than recomputed here: re-training costs GPU hours.
What this guard checks is that every stored number still equals its source and
that the verdict flags follow from those numbers.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
from pathlib import Path

import pytest

from _artifacts import checkout_write_skew

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "audit_accelerator_parity.py"
ARTIFACT = ROOT / "runs_local" / "accelerator_parity.json"
REGENERATE = ".venv/bin/python scripts/audit_accelerator_parity.py"
MISSING = (f"{ARTIFACT.relative_to(ROOT)} absent (the parity runs are not in this "
           f"clone); regenerate it with `{REGENERATE}` after the shared-device runs")


def _load_script():
    """The audit itself, so the source paths are never duplicated here."""
    spec = importlib.util.spec_from_file_location("audit_accelerator_parity", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()
requires_artifact = pytest.mark.skipif(not ARTIFACT.is_file(), reason=MISSING)


@pytest.fixture(scope="module")
def parity():
    if not ARTIFACT.is_file():
        pytest.skip(MISSING)
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def _sources() -> list[Path]:
    paths = [script.PHARMAGNN_CPU, script.H2H_CPU, script.PHARMAGNN_T4,
             *script.H2H_REFERENCE.values()]
    paths += [script.PHARMAGNN_SEED_DIR / f"{script.SPLIT}_s{s}" / "summary.json"
              for s in script.SEEDS]
    return [p for p in paths if p.is_file()]


@requires_artifact
def test_the_artifact_is_newer_than_every_run_it_summarises():
    sources = _sources()
    allowance = ARTIFACT.stat().st_mtime + checkout_write_skew(ARTIFACT, *sources)
    stale = [p for p in sources if p.stat().st_mtime > allowance]
    assert not stale, (
        "accelerator_parity.json is older than "
        + ", ".join(str(p.relative_to(ROOT)) for p in sorted(stale))
        + f"; regenerate it with `{REGENERATE}`"
    )


@requires_artifact
def test_both_arms_are_present_and_labelled(parity):
    arms = parity["arms"]
    assert set(arms) == {"shared_tesla_t4", "shared_cpu_seed42"}
    assert arms["shared_cpu_seed42"]["device"] == "cpu"
    assert arms["shared_cpu_seed42"]["seed"] == script.SEED
    if arms["shared_tesla_t4"]["available"]:
        assert arms["shared_tesla_t4"]["device"] == "Tesla T4"
    else:
        assert "why" in arms["shared_tesla_t4"], "an unavailable arm must say what is missing"


@requires_artifact
def test_the_cpu_arm_separates_measured_models_from_the_one_not_run(parity):
    arm = parity["arms"]["shared_cpu_seed42"]
    for name in arm["models_measured"]:
        assert arm["models"][name]["cpu_auroc"] is not None
    for name in arm["models_not_run"]:
        assert arm["models"][name]["cpu_auroc"] is None
        assert arm["models"][name]["not_run_on_cpu"], "a skipped model must say why"
    assert set(arm["models_measured"]) | set(arm["models_not_run"]) == set(arm["models"])


@requires_artifact
def test_each_measured_cpu_auroc_matches_the_run_that_produced_it(parity):
    if not script.PHARMAGNN_CPU.is_file() or not script.H2H_CPU.is_file():
        pytest.skip(f"the CPU runs are gitignored in this clone; {MISSING}")
    fresh = script.cpu_arm()["models"]
    stored = parity["arms"]["shared_cpu_seed42"]["models"]
    assert set(stored) == set(fresh)
    for name, row in stored.items():
        for field in ("cpu_auroc", "reference_auroc", "seed_sd", "cpu_epochs_run"):
            assert row.get(field) == fresh[name].get(field), (
                f"{name}.{field} in accelerator_parity.json is {row.get(field)}, but the "
                f"run on disk says {fresh[name].get(field)}; regenerate with `{REGENERATE}`"
            )


@requires_artifact
def test_each_cpu_delta_and_ratio_are_arithmetic(parity):
    for name, row in parity["arms"]["shared_cpu_seed42"]["models"].items():
        if row["cpu_auroc"] is None:
            assert row["delta_cpu_minus_reference"] is None
            continue
        expected = round(row["cpu_auroc"] - row["reference_auroc"], 4)
        assert row["delta_cpu_minus_reference"] == expected, (
            f"{name}: stored delta {row['delta_cpu_minus_reference']} is not "
            f"cpu {row['cpu_auroc']} minus reference {row['reference_auroc']}"
        )
        expected_ratio = round(abs(expected) / row["seed_sd"], 2)
        assert row["abs_delta_over_seed_sd"] == expected_ratio, (
            f"{name}: stored |delta|/sd {row['abs_delta_over_seed_sd']} does not follow "
            f"from delta {expected} and seed sd {row['seed_sd']}"
        )


@requires_artifact
def test_the_cpu_seed42_margins_follow_from_the_stored_aurocs(parity):
    arm = parity["arms"]["shared_cpu_seed42"]
    models = arm["models"]
    for arch, margin in arm["seed42_margin"]["shared_device_cpu"].items():
        gnn, base = models["pharmagnn"]["cpu_auroc"], models[arch]["cpu_auroc"]
        if gnn is None or base is None:
            assert margin is None
            continue
        assert margin == round(gnn - base, 4)
    for arch, margin in arm["seed42_margin"]["original_accelerators"].items():
        assert margin == round(
            models["pharmagnn"]["reference_auroc"] - models[arch]["reference_auroc"], 4)


@requires_artifact
def test_the_cpu_verdict_flags_follow_from_the_measured_rows(parity):
    arm = parity["arms"]["shared_cpu_seed42"]
    measured = [row for row in arm["models"].values() if row["cpu_auroc"] is not None]
    if not measured:
        pytest.skip("no CPU runs in this clone")
    expected_within = all(row["abs_delta_over_seed_sd"] <= 1.0 for row in measured)
    assert arm["every_device_shift_within_one_seed_sd"] == expected_within
    margins = [m for m in arm["seed42_margin"]["shared_device_cpu"].values() if m is not None]
    if margins:
        assert arm["margin_sign_preserved_on_one_device"] == all(m > 0 for m in margins)


def _t4(parity) -> dict:
    arm = parity["arms"]["shared_tesla_t4"]
    if not arm["available"]:
        pytest.skip(arm["why"])
    return arm


@requires_artifact
def test_the_t4_arm_per_seed_aurocs_match_their_source_files(parity):
    arm = _t4(parity)
    fresh = {"pharmagnn": script.pharmagnn_t4_aurocs()}
    for arch in script.BASELINES:
        fresh[arch] = script.baseline_t4_aurocs(arch)
    assert arm["per_seed_auroc"] == fresh, (
        f"the stored T4 per-seed AUROCs differ from the run files; regenerate with "
        f"`{REGENERATE}`"
    )


@requires_artifact
def test_the_t4_arm_covers_every_seed_for_all_three_architectures(parity):
    arm = _t4(parity)
    assert arm["seeds"] == list(script.SEEDS)
    for name, per_seed in arm["per_seed_auroc"].items():
        assert sorted(int(s) for s in per_seed) == list(script.SEEDS), (
            f"{name} on T4 is missing seeds: {sorted(per_seed)}"
        )


@requires_artifact
def test_the_t4_summaries_and_margins_are_arithmetic(parity):
    arm = _t4(parity)
    welch = script.load_welch()
    for name, per_seed in arm["per_seed_auroc"].items():
        values = list(per_seed.values())
        stored = arm["summary"][name]
        assert stored["n"] == len(values)
        assert stored["mean"] == round(statistics.fmean(values), 4)
        assert stored["sd"] == round(statistics.stdev(values), 4)
    gnn = list(arm["per_seed_auroc"]["pharmagnn"].values())
    for arch in script.BASELINES:
        assert arm["margin"][arch] == welch(gnn, list(arm["per_seed_auroc"][arch].values()))


@requires_artifact
def test_the_t4_verdict_flags_follow_from_the_margins(parity):
    arm = _t4(parity)
    assert arm["margin_sign_preserved"] == all(
        arm["margin"][arch]["difference"] > 0 for arch in script.BASELINES)
    for arch in script.BASELINES:
        assert arm["significant_at_0.05"][arch] == (arm["margin"][arch]["p_two_sided"] < 0.05)
    shift = arm["pharmagnn_device_shift"]
    assert shift["delta_t4_minus_mps"] == round(
        shift["tesla_t4"]["mean"] - shift["mps"]["mean"], 4)
    assert arm["device_shift_within_one_seed_sd"] == (
        abs(shift["delta_t4_minus_mps"]) <= arm["summary"]["pharmagnn"]["sd"])


@requires_artifact
def test_the_artifact_records_how_each_arm_was_produced(parity):
    commands = parity["commands"]
    assert "kaggle/accel_parity" in commands["pharmagnn_t4"]
    assert "--device cpu" in commands["baselines_cpu"]
    assert "PHARMAGNN_DEVICE=cpu" in commands["pharmagnn_cpu"]
    assert parity["split"] == script.SPLIT
    assert parity["protocol"]["early_stop_patience"] == 10
