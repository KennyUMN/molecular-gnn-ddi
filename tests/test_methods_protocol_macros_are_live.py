"""Guards for the Methods protocol numbers that TRIPOD+AI reporting depends on.

Reviewers asked for every external-gate inclusion rule, retrieval date, served
band cut-off, and Stage 2 odds-ratio modifier to be stated in Methods. Those
numbers are now read out of the live artifacts at build time instead of being
retyped, so this module checks the mapping end to end: each macro must equal
what its source file says, and the manuscript must actually print it.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER = REPO_ROOT / "paper" / "jmir" / "build_jmir_docx.py"
UTILS = REPO_ROOT / "src" / "utils.py"
TWOSIDES = REPO_ROOT / "data" / "twosides_validation.json"
FAERS = REPO_ROOT / "data" / "faers_validation.json"
FAERS_INT = REPO_ROOT / "data" / "faers_ddi_reports_validation.json"
MIMIC_INR = REPO_ROOT / "data" / "mimic_inr_validation.json"
MM_STATS = REPO_ROOT / "data" / "mimic_multimodal_stats.json"
DELTAS = REPO_ROOT / "data" / "delta_calibration.json"


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def macros():
    builder = _load(BUILDER)
    return builder.load_extra_split_stats(REPO_ROOT)


PROTOCOL_MACROS = (
    "tsRetrieved", "tsMinPairReports", "tsMinEventCases", "tsMinPrr", "tsPrrZ",
    "faersRetrieved", "faersMinReports", "faersMinDeaths", "faersReportsTotal",
    "faersDeathsTotal", "faersDrugs", "faersCensored",
    "faersIntRetrieved", "faersIntMinCases", "faersIntOutcomeN", "faersIntCensored",
    "mimicInrRetrieved", "mimicInrMinEvents", "mimicInrAlpha",
    "bandMediumCut", "bandHighCut",
    "mmCovAst", "mmCovBili", "mmCovK", "mmSeeds", "mmSeedList", "mmHybridParams",
    "mmPatientHidden", "mmFilmOut", "mmFusionIn",
    "mimicDeltaVersion", "mimicDeltaRetrieved", "mimicDeltaPairs",
    "mimicDeltaExposed", "mimicDeltaComparator",
    "mimicHepaticDelta", "mimicHepaticCi", "mimicAgeDelta", "mimicAgeCi",
    "mimicEgfrDelta", "mimicEgfrCi",
)


@pytest.mark.parametrize("macro", PROTOCOL_MACROS)
def test_every_protocol_macro_is_populated_and_printed(macro, macros):
    assert macros[macro].strip(), macro + " is empty"
    assert "N['" + macro + "']" in BUILDER.read_text(encoding="utf-8"), (
        macro + " is computed but never printed by the manuscript builder"
    )


def test_gate_retrieval_dates_and_rules_match_the_validation_artifacts(macros):
    ts = _json(TWOSIDES)
    faers = _json(FAERS)
    faers_int = _json(FAERS_INT)
    mimic = _json(MIMIC_INR)
    assert macros["tsRetrieved"] == ts["retrieved"]
    assert macros["tsMinPairReports"] == str(ts["rules"]["min_pair_reports"])
    assert macros["tsMinEventCases"] == str(ts["rules"]["min_event_cases"])
    assert float(macros["tsMinPrr"]) == ts["rules"]["min_prr"]
    assert float(macros["tsPrrZ"]) == ts["rules"]["z"]
    assert macros["faersRetrieved"] == faers["retrieved"]
    assert macros["faersMinReports"] == str(faers["rules"]["min_both_reports"])
    assert macros["faersMinDeaths"] == str(faers["rules"]["min_both_deaths"])
    assert macros["faersReportsTotal"].replace(",", "") == str(faers["n_reports_total"])
    assert macros["faersCensored"].replace(",", "") == str(faers["n_censored_pairs_excluded"])
    assert macros["faersIntRetrieved"] == faers_int["retrieved"]
    assert macros["faersIntCensored"].replace(",", "") == str(faers_int["n_censored_pairs_excluded"])
    assert macros["mimicInrRetrieved"] == mimic["retrieved"]
    assert macros["mimicInrMinEvents"] == str(mimic["rules"]["min_events"])


def test_band_cuts_match_the_served_thresholds(macros):
    source = UTILS.read_text(encoding="utf-8")
    high = re.search(r"HIGH_LIKELIHOOD_CUT = ([0-9.]+)", source).group(1)
    medium = re.search(r"MODERATE_LIKELIHOOD_CUT = ([0-9.]+)", source).group(1)
    assert macros["bandHighCut"] == high
    assert macros["bandMediumCut"] == medium
    assert float(medium) < float(high), "the band cut-offs are printed in the wrong order"


def test_patient_feature_coverage_matches_the_cohort_build(macros):
    coverage = _json(MM_STATS)["patient_feature_coverage"]
    for macro, feature in (("mmCovAst", "ast"), ("mmCovBili", "bilirubin"), ("mmCovK", "potassium")):
        assert macros[macro] == f"{100 * coverage[feature]:.1f}", macro
    for flag in ("age", "is_female", "hepatic_impairment", "is_pregnant"):
        assert coverage[flag] == 1.0, (
            "Methods states the demographic and prior-admission features are complete, but "
            + flag + " is not"
        )


def test_stage_two_modifiers_match_the_delta_calibration(macros):
    block = _json(DELTAS)["mimic_iv"]
    assert macros["mimicDeltaVersion"] == block["version"]
    assert macros["mimicDeltaRetrieved"] == block["retrieved"]
    assert macros["mimicDeltaPairs"] == str(len(block["n_admissions_per_pair"]))
    assert macros["mimicDeltaExposed"].replace(",", "") == str(block["n_exposed_admissions"])
    assert macros["mimicDeltaComparator"].replace(",", "") == str(block["n_comparator_admissions"])
    for macro, stratum in (
        ("mimicHepaticDelta", "hepatic"),
        ("mimicAgeDelta", "age_65_plus"),
        ("mimicEgfrDelta", "egfr_lt_60"),
    ):
        estimate = block["estimates"][stratum]
        assert float(macros[macro].replace("\u2212", "-")) == pytest.approx(
            estimate["ln_or_interaction"], abs=5e-5
        ), macro
        ci = macros[macro.replace("Delta", "Ci")].replace("\u2212", "-").strip("[]").split(", ")
        assert [float(x) for x in ci] == pytest.approx(estimate["ci95"], abs=5e-5)


def test_only_the_hepatic_modifier_is_adopted():
    """Methods says one stratum cleared the adoption rule; the artifact must agree."""
    block = _json(DELTAS)["mimic_iv"]
    adopted = [name for name, est in block["estimates"].items() if est.get("adopted")]
    assert adopted == ["hepatic"], adopted
    assert block["estimates"]["pregnant"]["status"] == "insufficient_n"
    for stratum in ("age_65_plus", "egfr_lt_60"):
        assert block["estimates"][stratum]["ci95"][0] <= 0, (
            stratum + " now has a wholly positive interval, so the adoption rule would take it "
            "and the Methods sentence naming hepatic impairment as the only adopted stratum is stale"
        )
