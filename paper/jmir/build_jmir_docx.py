"""Build the JMIR Bioinformatics and Biotechnology Original Paper (.docx).

Reads numeric macros directly from ``paper/jmir/numbers.tex``, verified split
summary counts from ``runs_kaggle/``, and verified citations from
``paper/jmir/references.bib`` so every number and DOI stays in sync with the
audited repository artifacts. Follows the official JMIR Word template
(``InstructionsForAuthorsOfJMIR.docx``) and AMA Manual of Style (11th ed.):
built-in Heading 1/2/3/4 styles, continuous line numbering, structured
abstract (<=450 words; kept <=435 for portal tokenizer margin), Ethical
Considerations subsection in Methods, inline portrait tables with true XML
superscript footnotes, 300-DPI figures, Discussion subsections in current JMIR
order (Principal Results, Comparison With Prior Work, Limitations,
Conclusions), separated Back Matter Heading 3 declarations (Acknowledgments,
Funding, Data Availability, Authors' Contributions, Use of Generative
Artificial Intelligence, Conflicts of Interest, Abbreviations), and JMIR/NLM
RefCheck numbered references (sentence-case titles, NLM journal abbreviations
without periods, plain numbering, and ``doi:`` / ``URL:`` tags).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
# JMIR-local copies: sentence-case titles, added DOIs, and the author-list fixes
# that the CSBJ and Scientific Reports builds must not inherit.
NUMBERS_TEX = HERE / "numbers.tex"
REFS_BIB = HERE / "references.bib"
OUT_DOCX = HERE / "PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.docx"

ACCENT_HEX = "345A8A"
ACCENT_RGB = RGBColor(0x34, 0x5A, 0x8A)
H2_RGB = RGBColor(0x4F, 0x81, 0xBD)
MUTED_RGB = RGBColor(0x4A, 0x55, 0x68)
HEADER_FILL = "EBF3F7"
STRIPE_FILL = "F8FAFC"
BORDER_HEX = "CBD5E1"

# Official NLM/Medline journal abbreviations (no periods, per JMIR template)
NLM_JOURNAL_ABBREVS: Dict[str, str] = {
    "Bioinformatics": "Bioinformatics",
    "Briefings in Bioinformatics": "Brief Bioinform",
    "Chemical Science": "Chem Sci",
    "Nature Computational Science": "Nat Comput Sci",
    "BMC Biology": "BMC Biol",
    "Interdisciplinary Sciences: Computational Life Sciences": "Interdiscip Sci",
    "Nucleic Acids Research": "Nucleic Acids Res",
    "Science Translational Medicine": "Sci Transl Med",
    "Scientific Data": "Sci Data",
    "Circulation": "Circulation",
    "Journal of Medicinal Chemistry": "J Med Chem",
    "Journal of Chemical Information and Modeling": "J Chem Inf Model",
    "ChemMedChem": "ChemMedChem",
    "New England Journal of Medicine": "N Engl J Med",
    "Clinical Pharmacology and Therapeutics": "Clin Pharmacol Ther",
    "Journal of Medical Internet Research": "J Med Internet Res",
}

# Verified sentence-case overrides for BibTeX entries originally in Title Case
# (JMIR template rule: reference titles must be in sentence case).
SENTENCE_CASE_TITLES: Dict[str, str] = {
    "agustriawan2026protein": "Protein and peptide design with generative AI",
    "hansun2025tb": "Diagnostic performance of artificial intelligence-based methods for tuberculosis detection: systematic review",
    "pharmagnnrepo": "PharmaGNN: substructure cross-attention GNN for drug-drug interaction prediction and evaluation (source code and reproducibility artifacts)",
    "pharmagnndemo": "PharmaGNN hosted reviewer demonstration: frozen 20-drug prediction catalog with artifact checksums",
}


def _fmt_jmir_p(raw: str) -> str:
    """Format a P value per JMIR/AMA style (no leading zero; <.001 when <0.001)."""
    v = float(str(raw).replace("−", "-"))
    if v < 0.001:
        return "<.001"
    if v < 0.01:
        return f"={v:.3f}".replace("0.", ".")
    return f"={v:.2f}".replace("0.", ".")


def _welch_df(sd1: str, n1, sd2: str, n2) -> str:
    """Welch-Satterthwaite degrees of freedom from reported SDs and seed counts."""
    s1 = float(str(sd1).replace("−", "-"))
    s2 = float(str(sd2).replace("−", "-"))
    k1 = int(str(n1).replace(",", ""))
    k2 = int(str(n2).replace(",", ""))
    a, b = s1 * s1 / k1, s2 * s2 / k2
    return f"{(a + b) ** 2 / ((a * a) / (k1 - 1) + (b * b) / (k2 - 1)):.2f}"


def parse_numbers_tex(path: Path) -> Dict[str, str]:
    """Extract LaTeX \\newcommand macros into plain Unicode strings."""
    text = path.read_text(encoding="utf-8")
    macros: Dict[str, str] = {}
    pat = re.compile(r"\\newcommand\{\\([A-Za-z0-9]+)\}\{(.+?)\}\s*$")
    for line in text.splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        key, val = m.group(1), m.group(2)
        val = val.replace("{,}", ",")
        # JMIR Guidelines for Reporting Statistics: commas only for numbers >9999.
        if re.fullmatch(r"-?\d,\d{3}", val):
            val = val.replace(",", "")
        val = re.sub(
            r"([\d.]+)\\times10\^\{(-?\d+)\}",
            lambda m: m.group(1) + "×10" + m.group(2).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")),
            val,
        )
        # JMIR/AMA typography: negative numbers carry a true minus sign.
        if re.fullmatch(r"-\d+(?:[.,]\d+)*", val):
            val = "−" + val[1:]
        macros[key] = val
    return macros


def cyp_panel(repo_root: Path) -> List[Tuple[str, str, str]]:
    """The served CYP450 SMARTS panel, parsed from the explainer source."""
    source = (repo_root / "src" / "explain.py").read_text(encoding="utf-8")
    body = source.split("CYP450_SMARTS = {", 1)[1].split("\n}", 1)[0]
    entries = re.findall(r'"([^"]+)"\s*:\s*"(.+?)",', body)
    if len(entries) != 10:
        raise SystemExit(f"expected 10 CYP450 SMARTS motifs, parsed {len(entries)}")
    rows = []
    for name, smarts in entries:
        enzyme, _, motif = name.partition("_")
        rows.append((enzyme, motif.replace("_", " "), smarts))
    return rows


def load_extra_split_stats(repo_root: Path) -> Dict[str, str]:
    """Load verified validation and straddling-pair counts from Kaggle run JSONs."""
    runs_dir = repo_root / "runs_kaggle"
    seed_var = json.loads((runs_dir / "seed_variance.json").read_text(encoding="utf-8"))
    tdc_cold = json.loads((runs_dir / "seeds" / "cold_start_s42" / "summary.json").read_text(encoding="utf-8"))
    tdc_scaf = json.loads((runs_dir / "seeds" / "scaffold_s42" / "summary.json").read_text(encoding="utf-8"))
    sk_cold = json.loads((runs_dir / "seeds_structkeyed" / "cold_start_s42" / "summary.json").read_text(encoding="utf-8"))
    sk_scaf = json.loads((runs_dir / "seeds_structkeyed" / "scaffold_s42" / "summary.json").read_text(encoding="utf-8"))
    local_scaf = json.loads(
        (repo_root / "runs_local" / "seeds_structkeyed" / "scaffold_s42" / "summary.json").read_text(encoding="utf-8")
    )
    same_split = json.loads(
        (repo_root / "runs_local" / "scaffold_same_split_comparison.json").read_text(encoding="utf-8")
    )
    acyclic = json.loads(
        (repo_root / "runs_local" / "scaffold_acyclic_audit.json").read_text(encoding="utf-8")
    )
    # K-fold scaffold CV: the same Murcko rule drawn 5 ways, so the fingerprint
    # margin is reported across partitions instead of on 1 fixed draw.
    kfold = json.loads(
        (repo_root / "runs_local" / "scaffold_kfold_cv.json").read_text(encoding="utf-8")
    )
    kfold_ring = json.loads(
        (repo_root / "runs_local" / "scaffold_kfold_cv_acyclic_excluded.json").read_text(encoding="utf-8")
    )
    scope = json.loads((repo_root / "data" / "served_training_scope.json").read_text(encoding="utf-8"))
    accel = json.loads(
        (repo_root / "runs_local" / "accelerator_parity.json").read_text(encoding="utf-8")
    )["arms"]

    cluster_boot = json.loads(
        (repo_root / "runs_local" / "scaffold_cluster_bootstrap.json").read_text(encoding="utf-8")
    )
    coldstart_boot = json.loads(
        (repo_root / "runs_local" / "coldstart_cluster_bootstrap.json").read_text(encoding="utf-8")
    )
    sk_blend = json.loads(
        (repo_root / "runs_local" / "structkeyed_scaffold_blend.json").read_text(encoding="utf-8")
    )
    sk_alerts = json.loads(
        (repo_root / "runs_local" / "attribution_alert_structkeyed_scaffold.json").read_text(encoding="utf-8")
    )["scaffold"]
    ts_val = json.loads((repo_root / "data" / "twosides_validation.json").read_text(encoding="utf-8"))
    faers_val = json.loads((repo_root / "data" / "faers_validation.json").read_text(encoding="utf-8"))
    faers_int = json.loads(
        (repo_root / "data" / "faers_ddi_reports_validation.json").read_text(encoding="utf-8")
    )
    mimic_inr = json.loads((repo_root / "data" / "mimic_inr_validation.json").read_text(encoding="utf-8"))
    mm_stats = json.loads((repo_root / "data" / "mimic_multimodal_stats.json").read_text(encoding="utf-8"))
    mm_res = json.loads((repo_root / "data" / "mimic_multimodal_results.json").read_text(encoding="utf-8"))
    band_src = (repo_root / "src" / "utils.py").read_text(encoding="utf-8")
    deltas = json.loads((repo_root / "data" / "delta_calibration.json").read_text(encoding="utf-8"))["mimic_iv"]
    alerts = json.loads(
        (repo_root / "data" / "attribution_alert_stats.json").read_text(encoding="utf-8")
    )
    deletion = json.loads(
        (repo_root / "data" / "attribution_deletion_stats.json").read_text(encoding="utf-8")
    )
    mult = json.loads(
        (repo_root / "runs_kaggle" / "multiplicity_correction.json").read_text(encoding="utf-8")
    )
    gate_cis = json.loads(
        (repo_root / "runs_local" / "external_gate_cis.json").read_text(encoding="utf-8")
    )
    parity_real = json.loads(
        (repo_root / "runs_kaggle" / "onnx_parity_real.json").read_text(encoding="utf-8")
    )
    int8_drift = json.loads(
        (repo_root / "runs_local" / "onnx_int8_drift.json").read_text(encoding="utf-8")
    )
    mt = mult["tests"]
    ms = mult["secondary_tests"]
    mp = mult["auprc"]

    def welch_macros(prefix: str, test: dict) -> Dict[str, str]:
        """One Welch test printed from 1 artifact, so t, df, diff, and P cannot drift."""
        return {
            f"{prefix}Diff": f"{test['diff']:+.4f}".replace("-", "−"),
            f"{prefix}T": f"{test['t']:.3f}".replace("-", "−"),
            f"{prefix}Df": f"{test['df']:.2f}",
            f"{prefix}P": str(test["p_raw"]),
        }

    # JMIR Guidelines for Reporting Statistics: commas only for integers >9999.
    fmt = lambda v: f"{int(v):,}" if abs(int(v)) >= 10_000 else str(int(v))
    ring_bearing = acyclic["ring_bearing_only"]
    rb_model = lambda name: ring_bearing["models"][name]["ring_bearing_auroc"]
    rb_diff = lambda name: ring_bearing["pharmagnn_minus_baseline"][name]["ring_bearing_only"]
    boot = lambda name, scheme: cluster_boot["pharmagnn_minus_baseline"][name][scheme]
    cs_boot = lambda name, scheme: coldstart_boot["contrasts"][name][scheme]
    mech = lambda split, stratum: alerts[split]["by_mechanism"][stratum]
    cov = lambda name: f"{100 * mm_stats['patient_feature_coverage'][name]:.1f}"
    mm_ladder_bins = {
        int(b["labs_ordered"]): b
        for b in mm_stats["lab_ordering_ade_ladder"]["bins"]
        if not b.get("suppressed")
    }
    band_cut = lambda name: re.search(rf"{name} = ([0-9.]+)", band_src).group(1)
    minus = lambda text: text.replace("-", "−")
    delta_est = lambda name: deltas["estimates"][name]
    delta_d = lambda name: minus(f"{delta_est(name)['ln_or_interaction']:.4f}")
    delta_ci = lambda name: minus(
        f"[{delta_est(name)['ci95'][0]:.4f}, {delta_est(name)['ci95'][1]:.4f}]"
    )
    signed = lambda value: f"{value:+.4f}".replace("-", "−")
    t4 = accel["shared_tesla_t4"]
    cpu42 = accel["shared_cpu_seed42"]["models"]
    boot_ci = lambda stats: f"[{stats['ci95_lo']:+.4f}, {stats['ci95_hi']:+.4f}]".replace("-", "−")

    def kfold_macros(prefix: str, art: dict) -> Dict[str, str]:
        """One K-fold scaffold CV printed from its artifact, folds and test included."""
        pt = art["paired_t"]
        tests = [e["n_test"] for e in art["per_fold"]]
        cfg = art["config"]
        seeds = list(cfg.get("seeds") or [cfg["seed"]])
        return {
            f"{prefix}Seeds": str(len(seeds)),
            f"{prefix}SeedList": ", ".join(str(int(x)) for x in seeds),
            f"{prefix}SeedPhrase": (
                f"{len(seeds)} training run per fold at seed {int(seeds[0])}"
                if len(seeds) == 1
                else f"{len(seeds)} training runs per fold averaged over seeds "
                + ", ".join(str(int(x)) for x in seeds[:-1])
                + f", and {int(seeds[-1])}"
            ),
            f"{prefix}Epochs": str(int(cfg["epochs"])),
            f"{prefix}Patience": str(int(cfg["patience"])),
            f"{prefix}Folds": str(int(art["folds"])),
            f"{prefix}Families": fmt(art["scaffold_families"]),
            f"{prefix}Ringless": fmt(art["ringless_families"]),
            f"{prefix}TestMin": fmt(min(tests)),
            f"{prefix}TestMax": fmt(max(tests)),
            f"{prefix}TrainMin": fmt(min(e["n_train"] for e in art["per_fold"])),
            f"{prefix}TrainMax": fmt(max(e["n_train"] for e in art["per_fold"])),
            f"{prefix}GnnMean": f"{art['gnn_auroc']['mean']:.4f}",
            f"{prefix}GnnSd": f"{art['gnn_auroc']['sd']:.4f}",
            f"{prefix}XgbMean": f"{art['xgb_auroc']['mean']:.4f}",
            f"{prefix}XgbSd": f"{art['xgb_auroc']['sd']:.4f}",
            f"{prefix}Diff": f"{pt['mean_diff']:+.4f}",
            f"{prefix}DiffCi": f"[{pt['ci95'][0]:+.4f}, {pt['ci95'][1]:+.4f}]".replace("-", "−"),
            f"{prefix}T": f"{pt['t']:.2f}",
            f"{prefix}Df": str(int(pt["df"])),
            f"{prefix}P": _fmt_jmir_p(str(pt["p_value"])),
            f"{prefix}FoldsFav": str(int(pt["folds_favouring_gnn"])),
        }
    gates = gate_cis["gates"]
    _SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

    def sci(value: float, digits: int = 2) -> str:
        """Scientific notation with real superscripts, eg 3.93×10⁻⁶."""
        mantissa, exponent = f"{value:.{digits}e}".split("e")
        return f"{mantissa}×10{str(int(exponent)).translate(_SUPERSCRIPT)}"

    parity_max = max(float(block["max_abs_drift"]) for block in parity_real.values())
    parity_pairs = min(int(block["n"]) for block in parity_real.values())
    parity_flips = sum(sum(block["flips"].values()) for block in parity_real.values())
    int8_splits = int8_drift["splits"]
    int8_any = next(iter(int8_splits.values()))
    gate_ci = lambda block: f"{block['ci95'][0]:.4f}–{block['ci95'][1]:.4f}"
    gate_auroc = lambda block: f"{block['auroc']:.4f} ({gate_ci(block)})"
    return {
        "nValRandom": fmt(seed_var["random"]["val_rows"][0]),
        "nValScaffold": fmt(seed_var["scaffold"]["val_rows"][0]),
        "tdcColdStraddlers": fmt(tdc_cold["split_stats"]["rows_dropped_straddlers"]),
        "tdcScafStraddlers": fmt(tdc_scaf["split_stats"]["rows_dropped_straddlers"]),
        "skColdStraddlers": fmt(sk_cold["split_stats"]["rows_dropped_straddlers"]),
        # The structure-keyed scaffold split reported throughout is the local
        # RDKit 2023.09.6 rebuild that every head-to-head model was scored on.
        "skScafStraddlers": fmt(local_scaf["split_stats"]["rows_dropped_straddlers"]),
        "skTrainScaf": fmt(same_split["split_rows"]["train"]),
        "skValScaf": fmt(same_split["split_rows"]["val"]),
        "skTestScaf": fmt(same_split["split_rows"]["test"]),
        "servedScopeSkeletons": fmt(scope["n_skeletons"]),
        "servedScopeUnkeyable": fmt(scope["unparsable_smiles"]),
        "servedScopeCollisions": fmt(scope["block_collisions"]),
        "servedScopeKeyable": fmt(scope["keyable_structures"]),
        "servedScopePrefix": str(int(scope["skeleton_prefix_len"])),
        # RDKit gives every ring-free molecule an empty Murcko scaffold, so they
        # share one hash key and land in a single fold (Limitations).
        "scafAcyclicDrugs": fmt(acyclic["acyclic_drugs"]),
        "scafUniqueDrugs": fmt(acyclic["unique_drugs"]),
        "scafAcyclicDrugPct": f"{acyclic['pct_acyclic_drugs']:.1f}",
        "scafAcyclicTestRows": fmt(acyclic["splits"]["test"]["rows_with_acyclic_drug"]),
        "scafAcyclicTestPct": f"{acyclic['splits']['test']['pct_rows_with_acyclic_drug']:.1f}",
        "scafAcyclicBothRows": fmt(acyclic["splits"]["test"]["rows_acyclic_on_both_sides"]),
        "scafAcyclicBothPct": f"{acyclic['splits']['test']['pct_rows_acyclic_on_both_sides']:.1f}",
        # Post hoc rescoring of the saved per-row predictions on the scaffold
        # test pairs where both drugs carry a ring system.
        "rbTestRows": fmt(ring_bearing["rows"]),
        "rbGnnMean": f"{rb_model('pharmagnn')['mean']:.4f}",
        "rbGnnSd": f"{rb_model('pharmagnn')['sd']:.4f}",
        "rbXgbMean": f"{rb_model('ecfp4_xgboost')['mean']:.4f}",
        "rbXgbSd": f"{rb_model('ecfp4_xgboost')['sd']:.4f}",
        "rbSsiMean": f"{rb_model('ssi_ddi')['mean']:.4f}",
        "rbSsiSd": f"{rb_model('ssi_ddi')['sd']:.4f}",
        "rbGmpnnMean": f"{rb_model('gmpnn_cs')['mean']:.4f}",
        "rbGmpnnSd": f"{rb_model('gmpnn_cs')['sd']:.4f}",
        "rbXgbDiff": f"{rb_diff('ecfp4_xgboost')['difference']:+.4f}".replace("-", "−"),
        "rbXgbT": f"{rb_diff('ecfp4_xgboost')['t']:.3f}",
        "rbSsiT": f"{rb_diff('ssi_ddi')['t']:+.3f}".lstrip("+").replace("-", "−"),
        "rbGmpnnT": f"{rb_diff('gmpnn_cs')['t']:+.3f}".lstrip("+").replace("-", "−"),
        "rbXgbP": str(rb_diff("ecfp4_xgboost")["p_two_sided"]),
        "rbSsiDiff": f"{rb_diff('ssi_ddi')['difference']:+.4f}".replace("-", "−"),
        "rbSsiP": str(rb_diff("ssi_ddi")["p_two_sided"]),
        "rbGmpnnDiff": f"{rb_diff('gmpnn_cs')['difference']:+.4f}".replace("-", "−"),
        "rbGmpnnP": str(rb_diff("gmpnn_cs")["p_two_sided"]),
        # Resampling the evaluation units instead of the training seeds: rows
        # (optimistic) and whole Bemis-Murcko scaffold keys, drawn two-way
        # (conservative, and the one that matches a new chemical series).
        # Same CYP450 top-5 overlap metric, rescored on the structure-keyed
        # scaffold checkpoint, so the dissociation is not an artifact of the
        # superseded build.
        "skSmartsN": fmt(sk_alerts["molecules_scored"]),
        "skSmartsBelow": fmt(sk_alerts["molecules_below_chance"]),
        "skSmartsHit": f"{sk_alerts['mean_alert_hit_rate']:.4f}",
        "skSmartsChance": f"{sk_alerts['mean_chance_hit_rate']:.4f}",
        "skSmartsLift": f"{sk_alerts['mean_lift_over_chance']:+.4f}".replace("-", "−"),
        # Does the twin-clean complementarity result survive the rebuild? Same
        # 50/50 blend of seed bags, scored on the structure-keyed scaffold fold.
        "skBlendResamples": str(int(sk_blend["resamples"])),
        "skBlendErrCorr": f"{sk_blend['error_correlation']:.2f}",
        "skBlendGnnBag": f"{sk_blend['bag_metrics']['pharmagnn_bag']['auroc']:.4f}",
        "skBlendXgbBag": f"{sk_blend['bag_metrics']['xgb_bag']['auroc']:.4f}",
        "skBlendAuroc": f"{sk_blend['bag_metrics']['blend']['auroc']:.4f}",
        "skBlendGnnBrier": f"{sk_blend['bag_metrics']['pharmagnn_bag']['brier']:.4f}",
        "skBlendBrier": f"{sk_blend['bag_metrics']['blend']['brier']:.4f}",
        "skBlendGainGnn": f"{sk_blend['blend_gain']['vs_pharmagnn_bag']['difference']:+.4f}",
        "skBlendGainGnnCi": boot_ci(sk_blend["blend_gain"]["vs_pharmagnn_bag"]),
        "skBlendGainXgb": f"{sk_blend['blend_gain']['vs_xgb_bag']['difference']:+.4f}",
        "skBlendGainXgbCi": boot_ci(sk_blend["blend_gain"]["vs_xgb_bag"]),
        "scafBootReps": fmt(cluster_boot["replicates"]),
        "scafBootPos": fmt(cluster_boot["test_positives"]),
        "scafBootClusters": fmt(cluster_boot["scaffold_clusters"]),
        "scafBootTopClusterPct": f"{100 * cluster_boot['largest_cluster_share_of_endpoints']:.1f}",
        "scafPairXgbCi": boot_ci(boot("ecfp4_xgboost", "pair_bootstrap")),
        "scafPairSsiCi": boot_ci(boot("ssi_ddi", "pair_bootstrap")),
        "scafPairGmpnnCi": boot_ci(boot("gmpnn_cs", "pair_bootstrap")),
        "scafPairMaxP": str(max(boot(n, "pair_bootstrap")["p_two_sided"]
                                for n in ("ecfp4_xgboost", "ssi_ddi", "gmpnn_cs"))),
        "scafClusterXgbCi": boot_ci(boot("ecfp4_xgboost", "cluster_bootstrap")),
        "scafClusterXgbP": str(boot("ecfp4_xgboost", "cluster_bootstrap")["p_two_sided"]),
        "scafClusterSsiCi": boot_ci(boot("ssi_ddi", "cluster_bootstrap")),
        "scafClusterSsiP": str(boot("ssi_ddi", "cluster_bootstrap")["p_two_sided"]),
        "scafClusterGmpnnCi": boot_ci(boot("gmpnn_cs", "cluster_bootstrap")),
        "scafClusterGmpnnP": str(boot("gmpnn_cs", "cluster_bootstrap")["p_two_sided"]),
        # Ringless drugs keyed individually (primary) and dropped entirely
        # (stricter reading of an unseen ring system).
        **kfold_macros("scafCv", kfold),
        **kfold_macros("scafCvRing", kfold_ring),
        # Same two schemes on the cold-start fold, where the unit that arrives
        # or leaves is a whole drug. PharmaGNN is scored from the Tesla T4
        # parity lane, because the published cold-start runs saved summary
        # metrics without the weights needed to recover per-row predictions.
        # Primary and secondary Welch tests, AUPRC spread, and Holm-adjusted P
        # values all come from runs_kaggle/multiplicity_correction.json, which
        # recomputes them from the per-seed AUROCs; these override the
        # hand-maintained numbers.tex copies so the 2 can never disagree.
        **welch_macros("skWelchCold", mt["cold_start_pharmagnn_vs_ecfp4_xgb"]),
        **welch_macros("ssWelchXgb", mt["scaffold_pharmagnn_vs_ecfp4_xgb"]),
        **welch_macros("ssWelchGmpnn", mt["scaffold_pharmagnn_vs_gmpnn_cs"]),
        **welch_macros("ssWelchSsi", mt["scaffold_pharmagnn_vs_ssi_ddi"]),
        **welch_macros("secColdSsi", ms["cold_start_pharmagnn_vs_ssi_ddi"]),
        **welch_macros("secColdGmpnn", ms["cold_start_pharmagnn_vs_gmpnn_cs"]),
        "holmTests": str(mult["n_tests"]),
        "holmColdXgbP": _fmt_jmir_p(mt["cold_start_pharmagnn_vs_ecfp4_xgb"]["p_holm"]),
        "holmScafXgbP": _fmt_jmir_p(mt["scaffold_pharmagnn_vs_ecfp4_xgb"]["p_holm"]),
        "holmScafGmpnnP": _fmt_jmir_p(mt["scaffold_pharmagnn_vs_gmpnn_cs"]["p_holm"]),
        "holmScafSsiP": _fmt_jmir_p(mt["scaffold_pharmagnn_vs_ssi_ddi"]["p_holm"]),
        "xgbColdAuprcSd": f"{mp['twin_clean']['ecfp4_xgb_cold_start']['sd']:.4f}",
        "xgbScafAuprcSd": f"{mp['twin_clean']['ecfp4_xgb_scaffold']['sd']:.4f}",
        "skGnnColdAuprcSd": f"{mp['cold_start']['pharmagnn']['sd']:.4f}",
        "skXgbColdAuprcSd": f"{mp['cold_start']['ecfp4_xgb']['sd']:.4f}",
        "skSsiColdAuprcSd": f"{mp['cold_start']['ssi_ddi']['sd']:.4f}",
        "skGmpnnColdAuprcSd": f"{mp['cold_start']['gmpnn_cs']['sd']:.4f}",
        "ssGnnScafAuprcSd": f"{mp['scaffold']['pharmagnn']['sd']:.4f}",
        "skXgbScafAuprcSd": f"{mp['scaffold']['ecfp4_xgb']['sd']:.4f}",
        "skSsiScafAuprcSd": f"{mp['scaffold']['ssi_ddi']['sd']:.4f}",
        "skGmpnnScafAuprcSd": f"{mp['scaffold']['gmpnn_cs']['sd']:.4f}",
        # Deletion fidelity scores a matched triple per molecule (top-k, random-k,
        # bottom-k), so the paired contrast, not the unpaired means, carries the
        # inference; these come straight from data/attribution_deletion_stats.json.
        "delNRand": fmt(deletion["random"]["molecules_scored"]),
        "delNCold": fmt(deletion["cold_start"]["molecules_scored"]),
        "delNScaf": fmt(deletion["scaffold"]["molecules_scored"]),
        "delBeatBotRand": f"{100 * deletion['random']['top_beats_bottom_ratio']:.1f}",
        "delBeatBotCold": f"{100 * deletion['cold_start']['top_beats_bottom_ratio']:.1f}",
        "delBeatBotScaf": f"{100 * deletion['scaffold']['top_beats_bottom_ratio']:.1f}",
        "delPairedDiffRand": f"{deletion['random']['paired_top_vs_random']['mean_difference']:+.4f}",
        "delPairedDiffCold": f"{deletion['cold_start']['paired_top_vs_random']['mean_difference']:+.4f}",
        "delPairedDiffScaf": f"{deletion['scaffold']['paired_top_vs_random']['mean_difference']:+.4f}",
        "delPairedCiRand": boot_ci(deletion["random"]["paired_top_vs_random"]),
        "delPairedCiCold": boot_ci(deletion["cold_start"]["paired_top_vs_random"]),
        "delPairedCiScaf": boot_ci(deletion["scaffold"]["paired_top_vs_random"]),
        "delPairedPRand": str(deletion["random"]["paired_top_vs_random"]["wilcoxon_p_two_sided"]),
        "delPairedPCold": str(deletion["cold_start"]["paired_top_vs_random"]["wilcoxon_p_two_sided"]),
        "delPairedPScaf": str(deletion["scaffold"]["paired_top_vs_random"]["wilcoxon_p_two_sided"]),
        "delBotPRand": str(deletion["random"]["paired_top_vs_bottom"]["wilcoxon_p_two_sided"]),
        "delBotPCold": str(deletion["cold_start"]["paired_top_vs_bottom"]["wilcoxon_p_two_sided"]),
        "delBotPScaf": str(deletion["scaffold"]["paired_top_vs_bottom"]["wilcoxon_p_two_sided"]),
        "delPairedResamples": str(int(deletion["random"]["paired_top_vs_random"]["resamples"])),
        # Mechanism stratification of the SMARTS axis: the CYP450 panel can only
        # explain a pair whose DrugBank template describes a pharmacokinetic
        # effect, so the lift is recomputed inside and outside that stratum.
        "smartsPkTypes": str(len(alerts["random"]["by_mechanism"]["pharmacokinetic_type_ids"])),
        "smartsPkIds": ", ".join(alerts["random"]["by_mechanism"]["pharmacokinetic_type_ids"]),
        "smartsPkNRand": fmt(mech("random", "pharmacokinetic")["molecules"]),
        "smartsPkNCold": fmt(mech("cold_start", "pharmacokinetic")["molecules"]),
        "smartsPkNScaf": fmt(mech("scaffold", "pharmacokinetic")["molecules"]),
        "smartsOtherNRand": fmt(mech("random", "other")["molecules"]),
        "smartsOtherNCold": fmt(mech("cold_start", "other")["molecules"]),
        "smartsOtherNScaf": fmt(mech("scaffold", "other")["molecules"]),
        "smartsPkLiftRand": signed(mech("random", "pharmacokinetic")["mean_lift_over_chance"]),
        "smartsPkLiftCold": signed(mech("cold_start", "pharmacokinetic")["mean_lift_over_chance"]),
        "smartsPkLiftScaf": signed(mech("scaffold", "pharmacokinetic")["mean_lift_over_chance"]),
        "smartsOtherLiftRand": signed(mech("random", "other")["mean_lift_over_chance"]),
        "smartsOtherLiftCold": signed(mech("cold_start", "other")["mean_lift_over_chance"]),
        "smartsOtherLiftScaf": signed(mech("scaffold", "other")["mean_lift_over_chance"]),
        "smartsPkPRand": str(mech("random", "pharmacokinetic")["wilcoxon_p_two_sided"]),
        "smartsPkPCold": str(mech("cold_start", "pharmacokinetic")["wilcoxon_p_two_sided"]),
        "smartsPkPScaf": str(mech("scaffold", "pharmacokinetic")["wilcoxon_p_two_sided"]),
        "smartsOtherPRand": str(mech("random", "other")["wilcoxon_p_two_sided"]),
        "smartsOtherPCold": str(mech("cold_start", "other")["wilcoxon_p_two_sided"]),
        "smartsOtherPScaf": str(mech("scaffold", "other")["wilcoxon_p_two_sided"]),
        "smartsStratDiffRand": signed(alerts["random"]["by_mechanism"]["difference_in_lift"]),
        "smartsStratDiffCold": signed(alerts["cold_start"]["by_mechanism"]["difference_in_lift"]),
        "smartsStratDiffScaf": signed(alerts["scaffold"]["by_mechanism"]["difference_in_lift"]),
        "smartsStratPRand": str(alerts["random"]["by_mechanism"]["mannwhitney_p_two_sided"]),
        "smartsStratPCold": str(alerts["cold_start"]["by_mechanism"]["mannwhitney_p_two_sided"]),
        "smartsStratPScaf": str(alerts["scaffold"]["by_mechanism"]["mannwhitney_p_two_sided"]),
        # External-gate inclusion rules and retrieval dates, read straight from
        # the validation artifacts so the Methods text cannot drift from them.
        "mimicDeltaVersion": deltas["version"],
        "mimicDeltaRetrieved": deltas["retrieved"],
        "mimicDeltaPairs": fmt(len(deltas["n_admissions_per_pair"])),
        "mimicDeltaExposed": fmt(int(deltas["n_exposed_admissions"])),
        "mimicDeltaComparator": fmt(int(deltas["n_comparator_admissions"])),
        "mimicHepaticDelta": delta_d("hepatic"),
        "mimicHepaticCi": delta_ci("hepatic"),
        "mimicAgeDelta": delta_d("age_65_plus"),
        "mimicAgeCi": delta_ci("age_65_plus"),
        "mimicEgfrDelta": delta_d("egfr_lt_60"),
        "mimicEgfrCi": delta_ci("egfr_lt_60"),
        "tsRetrieved": ts_val["retrieved"],
        "tsMinPairReports": fmt(ts_val["rules"]["min_pair_reports"]),
        "tsMinEventCases": fmt(ts_val["rules"]["min_event_cases"]),
        "tsMinPrr": f"{ts_val['rules']['min_prr']:.1f}",
        "tsPrrZ": f"{ts_val['rules']['z']:.2f}",
        "faersRetrieved": faers_val["retrieved"],
        "faersMinReports": fmt(faers_val["rules"]["min_both_reports"]),
        "faersMinDeaths": fmt(faers_val["rules"]["min_both_deaths"]),
        "faersReportsTotal": fmt(faers_val["n_reports_total"]),
        "faersDeathsTotal": fmt(faers_val["n_deaths_total"]),
        "faersDrugs": fmt(faers_val["n_faers_drugs"]),
        "faersCensored": fmt(faers_val["n_censored_pairs_excluded"]),
        "faersIntRetrieved": faers_int["retrieved"],
        "faersIntMinCases": fmt(faers_int["rules"]["min_cases"]),
        "faersIntOutcomeN": fmt(faers_int["n_outcome_reports_total"]),
        "faersIntCensored": fmt(faers_int["n_censored_pairs_excluded"]),
        "mimicInrRetrieved": mimic_inr["retrieved"],
        "mimicInrMinEvents": fmt(mimic_inr["rules"]["min_events"]),
        "mimicInrAlpha": f"{mimic_inr['rules']['alpha']:.2f}".lstrip("0"),
        "bandMediumCut": band_cut("MODERATE_LIKELIHOOD_CUT"),
        "bandHighCut": band_cut("HIGH_LIKELIHOOD_CUT"),
        "mmCovAst": cov("ast"),
        "mmCovBili": cov("bilirubin"),
        "mmCovK": cov("potassium"),
        "mimicAuditLabZeroAde": f"{mm_ladder_bins[0]['ade_rate_unweighted_pct']:.2f}",
        "mimicAuditLabSixAde": f"{mm_ladder_bins[6]['ade_rate_unweighted_pct']:.2f}",
        "mimicAuditLabJump": f"{mm_ladder_bins[6]['ade_rate_unweighted'] / mm_ladder_bins[0]['ade_rate_unweighted']:.1f}",
        "mimicAuditLabMinBinN": fmt(min(int(b["samples"]) for b in mm_ladder_bins.values())),
        "mmSeeds": fmt(mm_res["ablation_summary"]["hybrid_gated"]["n_seeds"]),
        "mmSeedList": ", ".join(str(r["seed"]) for r in mm_res["per_seed_runs"]["hybrid_gated"]),
        "mmHybridParams": fmt(mm_res["selected_best_hybrid"]["metrics"]["trainable_params"]),
        "mmPatientHidden": "32",
        "mmFilmOut": "128",
        "mmFusionIn": "96",
        "gateBootReps": fmt(gate_cis["resamples"]),
        "onnxParityRealMax": sci(parity_max),
        "onnxParityRealPairs": fmt(parity_pairs),
        "onnxParityRealFlips": fmt(parity_flips),
        "intEightSizeKiB": f"{int8_any['int8_size_kib']:.1f}",
        "intEightShrinkPct": f"{int8_any['size_reduction_pct']:.1f}",
        "intEightDriftMax": sci(int8_drift["max_auroc_abs_drift"]),
        "intEightPairsScored": fmt(sum(block["test_pairs_scored"] for block in int8_splits.values())),
        "intEightRandomPairs": fmt(int8_splits["random"]["test_pairs_scored"]),
        "intEightColdPairs": fmt(int8_splits["cold_start"]["test_pairs_scored"]),
        "intEightScafPairs": fmt(int8_splits["scaffold"]["test_pairs_scored"]),
        "intEightScafFoldDelta": fmt(int8_splits["scaffold"]["test_pairs_scored"] - int(tdc_scaf["test_rows"])),
        "tsAllSignals": fmt(gates["twosides"]["all_pairs"]["n_signal"]),
        "tsUnseenVolume": f"{ts_val['primary_unseen_drug']['auroc_volume']:.4f}",
        "tsUnseenSignals": fmt(gates["twosides"]["unseen_drug"]["n_signal"]),
        "tsUnseenModelCi": gate_ci(gates["twosides"]["unseen_drug"]["model"]),
        "tsUnseenKnownCi": gate_ci(gates["twosides"]["unseen_drug"]["drugbank_known"]),
        "tsAllKnownCi": gate_ci(gates["twosides"]["all_pairs"]["drugbank_known"]),
        "faersDeathAllSignals": fmt(gates["faers_fatal_interaction_or"]["all_pairs"]["n_signal"]),
        "faersDeathUnseenSignals": fmt(gates["faers_fatal_interaction_or"]["unseen_drug"]["n_signal"]),
        "faersDeathUnseenModelCi": gate_ci(gates["faers_fatal_interaction_or"]["unseen_drug"]["model"]),
        "faersDeathUnseenKnownCi": gate_ci(gates["faers_fatal_interaction_or"]["unseen_drug"]["drugbank_known"]),
        "faersIntUnseenSignals": fmt(gates["faers_interaction_reports"]["unseen_drug"]["n_signal"]),
        "faersIntAllSignals": fmt(gates["faers_interaction_reports"]["all_pairs"]["n_signal"]),
        "faersIntUnseenModelCi": gate_ci(gates["faers_interaction_reports"]["unseen_drug"]["model"]),
        "faersIntUnseenKnownCi": gate_ci(gates["faers_interaction_reports"]["unseen_drug"]["drugbank_known"]),
        "faersIntAllModelCi": gate_ci(gates["faers_interaction_reports"]["all_pairs"]["model"]),
        "faersIntAllKnownCi": gate_ci(gates["faers_interaction_reports"]["all_pairs"]["drugbank_known"]),
        "mimicInrKnown": fmt(gates["mimic_inr"]["partners"]["n_known"]),
        "mimicInrKnownCi": gate_ci(gates["mimic_inr"]["partners"]["drugbank_known_vs_excess"]),
        # Conservative unit: endpoint drugs, drawn dyadically, so a hub drug
        # enters or leaves a replicate with all of its pairs.
        "tsUnseenModelDrugCi": gate_ci(gates["twosides"]["unseen_drug"]["model_drug_bootstrap"]),
        "tsUnseenKnownDrugCi": gate_ci(gates["twosides"]["unseen_drug"]["drugbank_known_drug_bootstrap"]),
        "faersDeathUnseenModelDrugCi": gate_ci(gates["faers_fatal_interaction_or"]["unseen_drug"]["model_drug_bootstrap"]),
        "faersDeathUnseenKnownDrugCi": gate_ci(gates["faers_fatal_interaction_or"]["unseen_drug"]["drugbank_known_drug_bootstrap"]),
        "faersIntUnseenModelDrugCi": gate_ci(gates["faers_interaction_reports"]["unseen_drug"]["model_drug_bootstrap"]),
        "faersIntUnseenKnownDrugCi": gate_ci(gates["faers_interaction_reports"]["unseen_drug"]["drugbank_known_drug_bootstrap"]),
        "gateTsUnseenDrugs": fmt(gates["twosides"]["unseen_drug"]["model_drug_bootstrap"]["n_drugs"]),
        "gateTsHubPairs": fmt(gates["twosides"]["unseen_drug"]["model_drug_bootstrap"]["largest_drug_pair_count"]),
        "csBootReps": fmt(coldstart_boot["replicates"]),
        "csBootRows": fmt(coldstart_boot["test_rows"]),
        "csBootPos": fmt(coldstart_boot["test_positives"]),
        "csBootDrugs": fmt(coldstart_boot["drug_clusters"]),
        "csPointSsi": f"{coldstart_boot['contrasts']['ssi_ddi_minus_ecfp4_xgboost']['point_difference']:+.4f}",
        "csPointGmpnn": f"{coldstart_boot['contrasts']['gmpnn_cs_minus_ecfp4_xgboost']['point_difference']:+.4f}",
        "csPairSsiCi": boot_ci(cs_boot("ssi_ddi_minus_ecfp4_xgboost", "pair_bootstrap")),
        "csPairGmpnnCi": boot_ci(cs_boot("gmpnn_cs_minus_ecfp4_xgboost", "pair_bootstrap")),
        "csClusterSsiCi": boot_ci(cs_boot("ssi_ddi_minus_ecfp4_xgboost", "cluster_bootstrap")),
        "csClusterSsiP": str(cs_boot("ssi_ddi_minus_ecfp4_xgboost", "cluster_bootstrap")["p_two_sided"]),
        "csClusterGmpnnCi": boot_ci(cs_boot("gmpnn_cs_minus_ecfp4_xgboost", "cluster_bootstrap")),
        "csClusterGmpnnP": str(cs_boot("gmpnn_cs_minus_ecfp4_xgboost", "cluster_bootstrap")["p_two_sided"]),
        "csPointGnn": f"{coldstart_boot['contrasts']['pharmagnn_minus_ecfp4_xgboost']['point_difference']:+.4f}",
        "csPairGnnCi": boot_ci(cs_boot("pharmagnn_minus_ecfp4_xgboost", "pair_bootstrap")),
        "csClusterGnnCi": boot_ci(cs_boot("pharmagnn_minus_ecfp4_xgboost", "cluster_bootstrap")),
        "csClusterGnnP": str(cs_boot("pharmagnn_minus_ecfp4_xgboost", "cluster_bootstrap")["p_two_sided"]),
        "csPointGnnSsi": f"{coldstart_boot['contrasts']['pharmagnn_minus_ssi_ddi']['point_difference']:+.4f}",
        "csPairGnnSsiCi": boot_ci(cs_boot("pharmagnn_minus_ssi_ddi", "pair_bootstrap")),
        "csClusterGnnSsiCi": boot_ci(cs_boot("pharmagnn_minus_ssi_ddi", "cluster_bootstrap")),
        "csClusterGnnSsiP": str(cs_boot("pharmagnn_minus_ssi_ddi", "cluster_bootstrap")["p_two_sided"]),
        "csPointGnnGmpnn": f"{coldstart_boot['contrasts']['pharmagnn_minus_gmpnn_cs']['point_difference']:+.4f}",
        "csPairGnnGmpnnCi": boot_ci(cs_boot("pharmagnn_minus_gmpnn_cs", "pair_bootstrap")),
        "csClusterGnnGmpnnCi": boot_ci(cs_boot("pharmagnn_minus_gmpnn_cs", "cluster_bootstrap")),
        "csClusterGnnGmpnnP": str(cs_boot("pharmagnn_minus_gmpnn_cs", "cluster_bootstrap")["p_two_sided"]),
        "csT4PharmaMean": f"{coldstart_boot['point_auroc_mean']['pharmagnn']:.4f}",
        # Shared-accelerator arm: all 3 architectures retrained on one Tesla T4
        # from the same graph bundle and split index arrays, so the scaffold
        # margin no longer rides on a hardware difference.
        "accelT4Pharma": f"{t4['summary']['pharmagnn']['mean']:.4f}",
        "accelT4PharmaSd": f"{t4['summary']['pharmagnn']['sd']:.4f}",
        "accelT4Ssi": f"{t4['summary']['ssi_ddi']['mean']:.4f}",
        "accelT4SsiSd": f"{t4['summary']['ssi_ddi']['sd']:.4f}",
        "accelT4Gmpnn": f"{t4['summary']['gmpnn_cs']['mean']:.4f}",
        "accelT4GmpnnSd": f"{t4['summary']['gmpnn_cs']['sd']:.4f}",
        "accelT4SsiDiff": f"{t4['margin']['ssi_ddi']['difference']:+.4f}".replace("-", "−"),
        "accelT4SsiT": f"{t4['margin']['ssi_ddi']['t']:.3f}",
        "accelT4SsiP": str(t4["margin"]["ssi_ddi"]["p_two_sided"]),
        "accelT4GmpnnDiff": f"{t4['margin']['gmpnn_cs']['difference']:+.4f}".replace("-", "−"),
        "accelT4GmpnnT": f"{t4['margin']['gmpnn_cs']['t']:.3f}",
        "accelT4GmpnnP": str(t4["margin"]["gmpnn_cs"]["p_two_sided"]),
        "accelDeviceShift": f"{t4['pharmagnn_device_shift']['delta_t4_minus_mps']:+.4f}".replace("-", "−"),
        "accelCpuPharmaDelta": f"{cpu42['pharmagnn']['delta_cpu_minus_reference']:+.4f}".replace("-", "−"),
        "accelCpuPharmaRatio": f"{cpu42['pharmagnn']['abs_delta_over_seed_sd']:.2f}",
        "accelCpuSsiDelta": f"{cpu42['ssi_ddi']['delta_cpu_minus_reference']:+.4f}".replace("-", "−"),
        "accelCpuSsiRatio": f"{cpu42['ssi_ddi']['abs_delta_over_seed_sd']:.2f}",
    }


def _clean_bib_value(raw: str) -> str:
    s = " ".join(raw.split())
    s = s.replace(r'\"{\i}', "ï").replace(r'\"i', "ï")
    s = s.replace(r"\v{c}", "č").replace(r"\'c", "ć").replace(r"\`o", "ò")
    s = s.replace(r"\url{", "").replace("}", "")
    s = s.replace("{", "")
    s = s.replace("--", "–")
    return s.strip()


def parse_bibtex(path: Path) -> Dict[str, Dict[str, str]]:
    """Minimal BibTeX parser for verified entries in references.bib."""
    text = path.read_text(encoding="utf-8")
    entries: Dict[str, Dict[str, str]] = {}
    blocks = re.split(r"\n(?=@\w+\{)", "\n" + text)
    for blk in blocks:
        blk = blk.strip()
        if not blk.startswith("@"):
            continue
        header = re.match(r"@(\w+)\{([^,]+),", blk)
        if not header:
            continue
        etype, key = header.group(1).lower(), header.group(2).strip()
        fields: Dict[str, str] = {"_type": etype}
        body = blk[header.end():].rsplit("}", 1)[0]
        # Match key = {balanced braces}
        i = 0
        n = len(body)
        while i < n:
            m = re.match(r"\s*([a-zA-Z0-9_-]+)\s*=\s*", body[i:])
            if not m:
                i += 1
                continue
            fkey = m.group(1).lower()
            i += m.end()
            if i < n and body[i] == "{":
                depth = 0
                start = i + 1
                while i < n:
                    if body[i] == "{":
                        depth += 1
                    elif body[i] == "}":
                        depth -= 1
                        if depth == 0:
                            fields[fkey] = body[start:i]
                            i += 1
                            break
                    i += 1
            else:
                end = body.find(",", i)
                if end == -1:
                    end = n
                fields[fkey] = body[i:end].strip().strip('"')
                i = end + 1
        entries[key] = fields
    # Add repository entry so body prose has zero raw URLs (JMIR rule)
    entries["pharmagnnrepo"] = {
        "_type": "misc",
        "author": "Aliyah, Amanda and Sopyan, Aisha Reissani and Sembiring, Kenny Valent Winalda and Zahra, Vaurolla Az and Agustriawan, David",
        "title": "PharmaGNN: substructure cross-attention GNN for drug-drug interaction prediction and evaluation (source code and reproducibility artifacts)",
        "howpublished": "GitHub",
        "url": "https://github.com/KennyUMN/molecular-gnn-ddi",
        "year": "2026",
        "accessed": "2026-12-15",
    }
    entries["pharmagnndemo"] = {
        "_type": "misc",
        "author": "Aliyah, Amanda and Sopyan, Aisha Reissani and Sembiring, Kenny Valent Winalda and Zahra, Vaurolla Az and Agustriawan, David",
        "title": "PharmaGNN hosted reviewer demonstration: frozen 20-drug prediction catalog with artifact checksums",
        "howpublished": "Vercel",
        "url": "https://pharmagnn.vercel.app",
        "year": "2026",
        "accessed": "2026-12-24",
    }
    return entries


def _format_ama_authors(author_field: str) -> str:
    """Format BibTeX author list into JMIR AMA style (no periods on initials)."""
    stripped = author_field.strip()
    if stripped.startswith("{") and stripped.endswith("}") and " and " not in stripped[1:-1].replace("{", "").replace("}", "") or (
        stripped.startswith("{") and stripped.endswith("}") and stripped.count("{") == 1
    ):
        corp = _clean_bib_value(stripped).replace("U.S.", "US").rstrip(".")
        return corp + "."
    raw_authors = [a.strip() for a in re.split(r"\s+and\s+", stripped) if a.strip()]
    formatted: List[str] = []
    has_others = False
    for a in raw_authors:
        if a.lower() == "others":
            has_others = True
            continue
        if a.startswith("{") and a.endswith("}"):
            formatted.append(_clean_bib_value(a).replace("U.S.", "US"))
            continue
        a_clean = _clean_bib_value(a)
        if "," in a_clean:
            family, given = [x.strip() for x in a_clean.split(",", 1)]
            initials = "".join(part[0] for part in re.split(r"[\s-]+", given) if part and part[0].isalpha())
            formatted.append(f"{family} {initials}" if initials else family)
        else:
            formatted.append(a_clean)
    if len(formatted) > 6 or has_others:
        return ", ".join(formatted[:3]) + ", et al."
    return ", ".join(formatted) + "."


def format_ama_reference(key: str, entry: Dict[str, str]) -> str:
    """Format a single BibTeX entry in official JMIR/NLM RefCheck style.

    Follows InstructionsForAuthorsOfJMIR.docx: plain text (no italics),
    no periods after initials or NLM journal abbreviations, sentence-case
    article titles, hyphens in page ranges, ``doi:`` identifiers without
    brackets, and ``URL: ... [accessed YYYY-MM-DD]`` for web resources.
    """
    authors = _format_ama_authors(entry.get("author", ""))
    if key in SENTENCE_CASE_TITLES:
        title_raw = SENTENCE_CASE_TITLES[key]
    else:
        title_raw = _clean_bib_value(entry.get("title", "")).replace("–", "-").rstrip(".")
    title_punct = title_raw if title_raw.endswith(("?", "!")) else title_raw + "."
    year = _clean_bib_value(entry.get("year", ""))
    doi = _clean_bib_value(entry.get("doi", ""))
    etype = entry.get("_type", "article")

    if etype == "article":
        journal_full = _clean_bib_value(entry.get("journal", ""))
        journal = NLM_JOURNAL_ABBREVS.get(journal_full, journal_full).rstrip(".")
        vol = _clean_bib_value(entry.get("volume", ""))
        num = _clean_bib_value(entry.get("number", ""))
        pages = _clean_bib_value(entry.get("pages", "")).replace("–", "-")
        loc = f"{journal} {year}"
        if vol:
            loc += f";{vol}"
            if num:
                loc += f"({num})"
            if pages:
                loc += f":{pages}"
        loc += "."
        out = f"{authors} {title_punct} {loc}"
    elif etype == "inproceedings":
        book = _clean_bib_value(entry.get("booktitle", ""))
        vol = _clean_bib_value(entry.get("volume", ""))
        pages = _clean_bib_value(entry.get("pages", "")).replace("–", "-")
        note = _clean_bib_value(entry.get("note", ""))
        url = _clean_bib_value(entry.get("url", ""))
        accessed = _clean_bib_value(entry.get("accessed", "")) or "2026-12-15"
        loc = f"In: {book}; {year}"
        if vol:
            loc += f";{vol}"
        if pages:
            loc += f":{pages}"
        loc += "."
        if note and not doi:
            loc += f" {note}."
        if url:
            loc += f" URL: {url} [accessed {accessed}]"
        out = f"{authors} {title_punct} {loc}"
    elif etype == "incollection":
        book = _clean_bib_value(entry.get("booktitle", ""))
        pub = _clean_bib_value(entry.get("publisher", ""))
        pages = _clean_bib_value(entry.get("pages", "")).replace("–", "-")
        ed_raw = entry.get("editor", "")
        if ed_raw:
            editors = _format_ama_authors(ed_raw).rstrip(".")
            ed_label = "editors" if " and " in ed_raw else "editor"
            out = f"{authors} {title_punct} In: {editors}, {ed_label}. {book}. {pub}; {year}:{pages}."
        else:
            out = f"{authors} {title_punct} In: {book}. {pub}; {year}:{pages}."
    else:
        how = _clean_bib_value(entry.get("howpublished", ""))
        note = _clean_bib_value(entry.get("note", ""))
        explicit_url = _clean_bib_value(entry.get("url", ""))
        accessed = _clean_bib_value(entry.get("accessed", ""))

        # Extract URL from howpublished or note when not in explicit url field
        url = explicit_url
        if not url:
            m_url = re.search(r"https?://\S+", how)
            if m_url:
                url = m_url.group(0).rstrip(".")
                how = (how[:m_url.start()] + how[m_url.end():]).strip(" .;")
            else:
                m_url = re.search(r"https?://\S+", note)
                if m_url:
                    url = m_url.group(0).rstrip(".")
                    note = (note[:m_url.start()] + note[m_url.end():]).strip(" .;")

        parts = [f"{authors} {title_punct}"]
        if how:
            parts.append(how.rstrip(".") + ".")
        if year:
            parts.append(f"{year}.")
        if note and not note.lower().startswith("accessed"):
            parts.append(note.rstrip(".") + ".")
        if url:
            acc_tag = accessed or ("2026-11-30" if "November 2026" in note else "2026-12-15")
            parts.append(f"URL: {url} [accessed {acc_tag}]")
        out = " ".join(parts)

    if doi:
        out += f" doi:{doi}"
    pmid = _clean_bib_value(entry.get("pmid", ""))
    if pmid:
        out += f" PMID:{pmid}"
    return out


class CitationTracker:
    """Assigns sequential numbers on first appearance and emits JMIR brackets."""

    def __init__(self, bib: Dict[str, Dict[str, str]]) -> None:
        self.bib = bib
        self.order: List[str] = []
        self.index: Dict[str, int] = {}

    def cite(self, *keys: str) -> str:
        nums: List[int] = []
        for k in keys:
            if k not in self.bib:
                raise KeyError(f"Unknown BibTeX citation key: {k}")
            if k not in self.index:
                self.order.append(k)
                self.index[k] = len(self.order)
            nums.append(self.index[k])
        nums_sorted = sorted(set(nums))
        # Compress contiguous runs of >=3 per AMA style (e.g., [1-3], [4,5])
        ranges: List[str] = []
        start = prev = nums_sorted[0]
        for num in nums_sorted[1:]:
            if num == prev + 1:
                prev = num
            else:
                ranges.append(self._fmt_range(start, prev))
                start = prev = num
        ranges.append(self._fmt_range(start, prev))
        return "[" + ",".join(ranges) + "]"

    @staticmethod
    def _fmt_range(start: int, end: int) -> str:
        if end == start:
            return str(start)
        if end == start + 1:
            return f"{start},{end}"
        return f"{start}-{end}"


def _enable_line_numbers(section) -> None:
    sectPr = section._sectPr
    lnNum = OxmlElement("w:lnNumType")
    lnNum.set(qn("w:countBy"), "1")
    lnNum.set(qn("w:restart"), "continuous")
    sectPr.append(lnNum)


def _add_page_number_field(paragraph) -> None:
    run = paragraph.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(9.5)
    run.font.color.rgb = MUTED_RGB
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "separate")
    fld3 = OxmlElement("w:fldChar")
    fld3.set(qn("w:fldCharType"), "end")
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)
    run._r.append(fld3)


def _style_document(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    sec.different_first_page_header_footer = True
    _enable_line_numbers(sec)

    # Page numbers in both footers (clean template layout without decorative banners)
    for ftr in (sec.footer, sec.first_page_footer):
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _add_page_number_field(fp)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(6)

    for level, size, before, after, color, is_italic in (
        ("Heading 1", 16, 12, 8, ACCENT_RGB, False),
        ("Heading 2", 13, 14, 5, H2_RGB, False),
        ("Heading 3", 11.5, 10, 4, H2_RGB, False),
        ("Heading 4", 11, 8, 3, H2_RGB, True),
    ):
        st = doc.styles[level]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.italic = is_italic
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True


def _append_rich_runs(
    paragraph,
    text: str,
    font_size: float | None = None,
    color: RGBColor | None = None,
    base_bold: bool = False,
) -> None:
    """Emit runs supporting *italic*, ^superscript^, and ~subscript~ markers.

    A marker character escaped as \\*, \\^ or \\~ is emitted literally, which is
    what chemical patterns such as SMARTS strings need.
    """
    text = text.replace(r"\*", "\x00").replace(r"\^", "\x01").replace(r"\~", "\x02")
    tokens = re.split(r"(\*[^*]+\*|\^[^^]+\^|~[^~]+~)", text)
    for tok in tokens:
        if not tok:
            continue
        is_it = tok.startswith("*") and tok.endswith("*")
        is_sup = tok.startswith("^") and tok.endswith("^")
        is_sub = tok.startswith("~") and tok.endswith("~")
        chunk = tok[1:-1] if (is_it or is_sup or is_sub) else tok
        chunk = chunk.replace("\x00", "*").replace("\x01", "^").replace("\x02", "~")
        r = paragraph.add_run(chunk)
        r.font.name = "Times New Roman"
        if base_bold:
            r.bold = True
        if is_it:
            r.italic = True
        if is_sup:
            r.font.superscript = True
        if is_sub:
            r.font.subscript = True
        if font_size:
            r.font.size = Pt(font_size)
        if color:
            r.font.color.rgb = color


def _add_formatted_paragraph(
    doc: Document,
    text: str,
    bold_prefix: str | None = None,
    italic_prefix: str | None = None,
    plain_prefix: str | None = None,
    space_after: float | None = None,
    font_size: float | None = None,
    color: RGBColor | None = None,
    keep_with_next: bool = False,
):
    p = doc.add_paragraph()
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if keep_with_next:
        p.paragraph_format.keep_with_next = True
    for prefix, is_b, is_i in (
        (bold_prefix, True, False),
        (italic_prefix, False, True),
        (plain_prefix, False, False),
    ):
        if prefix:
            rp = p.add_run(prefix)
            rp.bold = is_b
            rp.italic = is_i
            rp.font.name = "Times New Roman"
            if font_size:
                rp.font.size = Pt(font_size)
            if color:
                rp.font.color.rgb = color
    _append_rich_runs(p, text, font_size=font_size, color=color)
    return p


def _set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=60, bottom=60, left=80, right=80) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="10" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="10" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_jmir_table(
    doc: Document,
    caption: str,
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[float],
    bold_last_row: bool = False,
    footnote: str | None = None,
    font_size: float = 10.0,
) -> None:
    # JMIR rule: table caption ABOVE table in sentence case, portrait >=10pt, no cell shading.
    cap = _add_formatted_paragraph(
        doc, caption, space_after=4, font_size=10.0, keep_with_next=True
    )
    cap.paragraph_format.space_before = Pt(8)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _set_table_borders(table)

    # Repeat header row across page breaks
    trPr = table.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))

    for idx, htext in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.width = Inches(col_widths[idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_margins(cell, top=55, bottom=55, left=45, right=45)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.08
        _append_rich_runs(p, htext, font_size=font_size, base_bold=True)

    for r_idx, row_vals in enumerate(rows):
        row = table.rows[r_idx + 1]
        # Prevent row split across pages
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        is_last = bold_last_row and (r_idx == len(rows) - 1)
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = Inches(col_widths[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell, top=42, bottom=42, left=45, right=45)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            _append_rich_runs(p, val, font_size=font_size, base_bold=is_last)

    if footnote:
        fn = _add_formatted_paragraph(doc, footnote, space_after=8, font_size=9.0, color=MUTED_RGB)
        fn.paragraph_format.space_before = Pt(3)
    else:
        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_before = Pt(0)
        spacer.paragraph_format.space_after = Pt(4)


def _add_jmir_figure(doc: Document, filename: str, caption_label: str, caption_body: str, width_in: float = 6.35) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(HERE / filename), width=Inches(width_in))

    _add_formatted_paragraph(
        doc,
        caption_body,
        plain_prefix=caption_label + " ",
        space_after=10,
        font_size=10.0,
    )


def build_manuscript() -> Tuple[Path, int, int]:
    N = parse_numbers_tex(NUMBERS_TEX)
    N.update(load_extra_split_stats(REPO_ROOT))
    bib = parse_bibtex(REFS_BIB)
    ct = CitationTracker(bib)
    c = ct.cite

    doc = Document()
    _style_document(doc)

    p_cold = _fmt_jmir_p(N["skWelchColdP"])
    p_scaf = _fmt_jmir_p(N["skWelchScafP"])
    p_cold_tc = _fmt_jmir_p(N["welchPColdOrig"])
    p_scaf_tc = _fmt_jmir_p(N["welchPScafOrig"])
    # Same-split scaffold stats: PharmaGNN retrained locally so all 4 models
    # share one 8,873-row test set (see the ss* block in numbers.tex).
    p_ss_xgb = _fmt_jmir_p(N["ssWelchXgbP"])
    p_ss_gmpnn = _fmt_jmir_p(N["ssWelchGmpnnP"])
    p_ss_ssi = _fmt_jmir_p(N["ssWelchSsiP"])
    p_mimic = _fmt_jmir_p(N["mimicInrMannP"])
    p_rb_xgb = _fmt_jmir_p(N["rbXgbP"])
    p_rb_ssi = _fmt_jmir_p(N["rbSsiP"])
    p_rb_gmpnn = _fmt_jmir_p(N["rbGmpnnP"])
    p_boot_pair = _fmt_jmir_p(N["scafPairMaxP"])
    p_boot_xgb = _fmt_jmir_p(N["scafClusterXgbP"])
    p_del_rand = _fmt_jmir_p(N["delPairedPRand"])
    p_del_cold = _fmt_jmir_p(N["delPairedPCold"])
    p_del_scaf = _fmt_jmir_p(N["delPairedPScaf"])
    p_del_bot_max = _fmt_jmir_p(max(float(N[k]) for k in ("delBotPRand", "delBotPCold", "delBotPScaf")))
    p_smarts_pk_max = _fmt_jmir_p(max(float(N[k]) for k in ("smartsPkPRand", "smartsPkPCold", "smartsPkPScaf")))
    p_smarts_strat_cold = _fmt_jmir_p(N["smartsStratPCold"])
    p_smarts_strat_scaf = _fmt_jmir_p(N["smartsStratPScaf"])
    p_smarts_strat_rand = _fmt_jmir_p(N["smartsStratPRand"])
    p_sec_ssi = _fmt_jmir_p(N["secColdSsiP"])
    p_sec_gmpnn = _fmt_jmir_p(N["secColdGmpnnP"])
    p_cs_ssi = _fmt_jmir_p(N["csClusterSsiP"])
    p_cs_gmpnn = _fmt_jmir_p(N["csClusterGmpnnP"])
    p_cs_gnn = _fmt_jmir_p(N["csClusterGnnP"])
    p_cs_gnn_ssi = _fmt_jmir_p(N["csClusterGnnSsiP"])
    p_cs_gnn_gmpnn = _fmt_jmir_p(N["csClusterGnnGmpnnP"])
    p_boot_gmpnn = _fmt_jmir_p(N["scafClusterGmpnnP"])
    p_boot_ssi = _fmt_jmir_p(N["scafClusterSsiP"])
    # Welch-Satterthwaite degrees of freedom recomputed from the SDs and seed
    # counts reported in Tables 3 to 5 (JMIR/AMA statistical reporting).
    # Primary scaffold/cold-start tests read their df from the same artifact as
    # their t and diff; the remaining df values are still derived from the
    # reported SDs because those tests have no artifact of their own.
    df_cold = N["skWelchColdDf"]
    df_cold_tc = _welch_df(N["gnnColdSd"], 5, N["xgbColdSd"], 5)
    df_scaf_tc = _welch_df(N["gnnScafSd"], 5, N["xgbScafSd"], 5)
    df_ss_xgb = N["ssWelchXgbDf"]
    df_ss_gmpnn = N["ssWelchGmpnnDf"]
    df_ss_ssi = N["ssWelchSsiDf"]
    df_sec_ssi = N["secColdSsiDf"]
    df_sec_gmpnn = N["secColdGmpnnDf"]
    df_rb_xgb = _welch_df(N["rbGnnSd"], N["ssScafSeeds"], N["rbXgbSd"], 5)
    df_rb_gmpnn = _welch_df(N["rbGnnSd"], N["ssScafSeeds"], N["rbGmpnnSd"], N["skGmpnnSeeds"])
    df_rb_ssi = _welch_df(N["rbGnnSd"], N["ssScafSeeds"], N["rbSsiSd"], N["skSsiSeeds"])
    # Shared Tesla T4 arm (Methods): same 5 seeds per model, so dof follows from
    # the 2 SDs exactly as for the cross-device margins above.
    p_accel_ssi = _fmt_jmir_p(N["accelT4SsiP"])
    p_accel_gmpnn = _fmt_jmir_p(N["accelT4GmpnnP"])
    df_accel_ssi = _welch_df(N["accelT4PharmaSd"], 5, N["accelT4SsiSd"], 5)
    df_accel_gmpnn = _welch_df(N["accelT4PharmaSd"], 5, N["accelT4GmpnnSd"], 5)
    # Seed-to-seed SD tightening on the structure-keyed scaffold split (Table 3).
    sd_ratio = f"{float(N['gnnScafSd']) / float(N['ssGnnScafSd']):.2f}"

    # --- JMIR Front Matter (built-in Word heading hierarchy) ---
    doc.add_heading("Original Paper", level=2)
    doc.add_heading(
        "Predicting Drug-Drug Interactions With Graph Neural Networks: Evaluation of Structural Generalization, Explainability Faithfulness, and Clinical Transfer",
        level=1,
    )

    _add_formatted_paragraph(
        doc,
        "Amanda Aliyah^1^, Aisha Reissani Sopyan^1^, Kenny Valent Winalda Sembiring^1^, Vaurolla Az Zahra^1^, David Agustriawan^1*^",
        space_after=2,
        font_size=11,
    )
    _add_formatted_paragraph(
        doc,
        "^1^Department of Informatics, Universitas Multimedia Nusantara, Tangerang, Indonesia\n"
        "*Corresponding author",
        space_after=6,
        font_size=9.5,
        color=MUTED_RGB,
    )
    _add_formatted_paragraph(
        doc,
        "David Agustriawan, PhD\n"
        "Department of Informatics, Faculty of Engineering and Informatics\n"
        "Universitas Multimedia Nusantara\n"
        "A Bldg, 5th Fl\n"
        "Tangerang, 15810\n"
        "Indonesia\n"
        "Phone: 62 87781535936\n"
        "Email: david.agustriawan@umn.ac.id",
        bold_prefix="Corresponding Author:\n",
        space_after=10,
        font_size=9.5,
    )

    # --- Structured Abstract (JMIR mandatory 5-part format, <= 450 words; kept <= 435) ---
    doc.add_heading("Abstract", level=2)
    abstract_parts = [
        (
            "Background: ",
            "Graph neural networks (GNNs) often report area under the receiver operating characteristic curve (AUROC) values above 0.96 on drug-drug interaction (DDI) benchmarks, yet chemical generalization, explainability reliability, and clinical transfer remain insufficiently verified.",
        ),
        (
            "Objective: ",
            f"We aimed to build and evaluate PharmaGNN, a {N['paramCount']}-parameter 2D Graph Attention Network v2 predicting interactions directly from Simplified Molecular-Input Line-Entry System (SMILES) strings, across dataset integrity, 3 deployment scenarios, dual-axis explainability, edge Open Neural Network Exchange (ONNX) execution, and external clinical gates.",
        ),
        (
            "Methods: ",
            f"We verified the Therapeutics Data Commons (TDC) DrugBank DDI corpus ({N['dsTotalPairs']} pairs; {N['dsUniqueDrugs']} accessions) via stereo-insensitive canonical SMILES, rebuilt a zero-defect degree-matched table ({N['skRowsOut']} pairs), and benchmarked 5-seed PharmaGNN against symmetric extended-connectivity fingerprint (ECFP4)+XGBoost, degree-only controls, and {N['skSsiSeeds']}-seed SSI-DDI and GMPNN-CS across random, twin-merged cold-start, and Bemis-Murcko scaffold splits. We evaluated atom attributions by deletion fidelity and cytochrome P450 (CYP450) structural alert (SMILES Arbitrary Target Specification [SMARTS]) enrichment, profiled single-thread 32-bit floating-point (FP32) ONNX latency ({N['latSampleN']} pairs), and ran 4 external clinical gates (TwoSides, openFDA Adverse Event Reporting System, and MIMIC-IV v3.1 warfarin international normalized ratio) plus an electronic health record (EHR) fusion audit.",
        ),
        (
            "Results: ",
            f"Verification uncovered {N['dsStereoTwinGroups']} twin groups, {N['dsStereoSelfPairs']} self-pairs, {N['dsStereoDupPairs']} duplicate pairs, and {N['dsStereoContraPairs']} conflicting labels. Degree-matched reconstruction dropped the degree-only shortcut from {N['marginDegOrig']} to {N['marginDegSk']} AUROC, expanded PharmaGNN's validation chemical margin {N['marginExpansion']}×, and unmasked significant GNN gains over ECFP4+XGBoost on cold-start drugs ({N['skGnnColdMean']} vs {N['skXgbColdMean']}; Welch *t*~{df_cold}~={N['skWelchColdT']}, *P*{p_cold}) and unseen scaffolds ({N['ssGnnScafMean']} vs {N['skXgbScafMean']}; *t*~{df_ss_xgb}~={N['ssWelchXgbT']}, *P*{p_ss_xgb}). On that {N['ssScafTestRows']}-pair scaffold fold PharmaGNN beat GMPNN-CS ({N['ssWelchGmpnnDiff']}, *P*{p_ss_gmpnn}) and SSI-DDI ({N['ssWelchSsiDiff']}, *P*{p_ss_ssi}), but both GNN-versus-GNN margins vanished on the {N['rbTestRows']} ring-bearing pairs ({N['rbGmpnnDiff']}, *P*{p_rb_gmpnn}; {N['rbSsiDiff']}, *P*{p_rb_ssi}), whereas the ECFP4+XGBoost margin widened ({N['rbXgbDiff']}). Dyadic cluster bootstraps over whole scaffolds or cold-start drugs widened every interval across 0; {N['scafCvFolds']}-fold scaffold cross-validation reproduced the fingerprint gain ({N['scafCvDiff']}, *P*{N['scafCvP']}). Attributions passed deletion fidelity (beating random masking in {N['delBeatCold']}%–{N['delBeatScaf']}% of molecules) yet failed CYP450 SMARTS enrichment (lift {N['smartsLiftCold']} to {N['smartsLiftRand']}). FP32 ONNX ran in {N['latPFiveMs']} ms p95 ({N['latEtoEPFiveMs']} ms end-to-end), and 8-bit integer (INT8) quantization compressed the graph to {N['intEightSizeKiB']} KiB (max AUROC drift {N['intEightDriftMax']}). All 4 clinical gates failed (DrugBank-known AUROC ≤{N['tsUnseenKnown']}); EHR fusion showed discharge-code circularity, {N['mimicAuditStageOneOverlapPct']}% cross-stage leakage, and directional symmetry violations.",
        ),
        (
            "Conclusions: ",
            "Dataset hygiene reverses inductive conclusions in molecular DDI prediction, exposing a gain for compact 2D substructure GNNs over circular fingerprints across seeds and repeated scaffold folds, though not under drug-level or series-level cluster resampling. Deletion-faithful saliency does not guarantee motif alignment, and binary DrugBank lookup cannot replace patient-calibrated clinical validation.",
        ),
    ]
    abs_word_count = 0
    for prefix, body in abstract_parts:
        _add_formatted_paragraph(doc, body, bold_prefix=prefix, space_after=4)
        abs_word_count += len((prefix + body).split())

    _add_formatted_paragraph(
        doc,
        "drug-drug interaction prediction; graph neural networks; SMILES molecular input; cold-start generalization; Bemis-Murcko scaffold splitting; explainable artificial intelligence; electronic health records",
        bold_prefix="Keywords: ",
        space_after=10,
    )

    # =====================================================================
    # INTRODUCTION
    # =====================================================================
    doc.add_heading("Introduction", level=2)

    _add_formatted_paragraph(
        doc,
        f"Adverse drug-drug interactions (DDIs) cause preventable morbidity and hospitalization in polypharmacy patients, driving widespread interest in graph neural networks (GNNs) that predict interaction risk directly from chemical structures, paralleling the wider adoption of deep learning over molecular representations in biomolecular design {c('agustriawan2026protein')}. Published architectures include relational knowledge-graph models such as Decagon {c('zitnik2018decagon')}, KGNN {c('lin2020kgnn')}, SumGNN {c('yu2021sumgnn')}, EmerGNN {c('zhang2023emergnn')}, MRCGNN {c('xiong2023mrcgnn')}, DMFDDI {c('gan2023dmfddi')}, and TIGER {c('su2024tiger')}, alongside 2D and 3D molecular-graph encoders such as CASTER {c('huang2020caster')}, MHCADDI {c('deac2019mhcaddi')}, SSI-DDI {c('nyamabo2021ssiddi')}, GMPNN-CS {c('nyamabo2022gmpnncs')}, SA-DDI {c('yang2022saddi')}, 3DGT-DDI {c('he20223dgtddi')}, DrugDAGT {c('chen2024drugdagt')}, and SAGAN {c('zhang2025sagan')}. Many of these studies report areas under the receiver operating characteristic curve (AUROC) between 0.97 and 0.99 on random splits of DrugBank {c('wishart2018drugbank')}.",
    )

    _add_formatted_paragraph(
        doc,
        f"Recent distribution-shift benchmarks, including EmerGNN {c('zhang2023emergnn')} and DDI-Ben {c('shen2025ddiben')}, show that random pair splits conflate chemical learning with transductive node memorization. Four methodological gaps still limit how researchers interpret and deploy these models (detailed comparison in Multimedia Appendix 2). First, drug-disjoint splits can leak identical 2D molecular graphs when distinct DrugBank accessions differ only in stereochemistry or salt notation, and uniform negative sampling lets both GNNs and fingerprint trees exploit hub-degree shortcuts. Second, single-seed evaluation hides initialization variance across deployment scenarios, leaving unclear which split matches real screening tasks (catalog missing-link completion vs novel drug inputs vs new chemical scaffolds) and whether GNNs beat simpler Morgan fingerprint {c('rogers2010ecfp')} tree ensembles {c('chen2016xgboost')} once data defects are removed. Third, post-hoc saliency heatmaps are often shown qualitatively without separating internal model faithfulness (perturbation deletion fidelity) from pharmacological validity (alignment with cytochrome P450 [CYP450] reactive or inhibitory motifs, in the structural-alert tradition {c('brenk2008alerts')}). Fourth, binary in-silico DDI models are rarely tested against pre-specified external clinical feasibility gates in pharmacovigilance and electronic health record (EHR) cohorts, and multimodal EHR extensions are rarely evaluated for discharge-billing circularity or clinician test-ordering bias.",
    )

    _add_formatted_paragraph(
        doc,
        f"To address these gaps, we developed and evaluated *PharmaGNN*, a lightweight ({N['paramCount']}-parameter) 2D Graph Attention Network v2 (GATv2) {c('brody2022gatv2')} model with soft substructure pooling, bi-directional cross-attention, and bitwise-commutative pair fusion. Because PharmaGNN parses arbitrary Simplified Molecular-Input Line-Entry System (SMILES) strings directly into 2D molecular graphs without requiring DrugBank accessions or biomedical knowledge-graph nodes, it supports on-the-fly prediction for both cataloged medicines and uncataloged novel compounds in sub-millisecond Open Neural Network Exchange (ONNX) {c('onnxruntime')} graph inference at the edge. We evaluated the full prediction pipeline across 5 axes: (1) chemical-identity verification and structure-keyed, degree-matched dataset reconstruction; (2) multi-seed head-to-head benchmarking against SSI-DDI, GMPNN-CS, symmetric extended-connectivity fingerprint of diameter 4 (ECFP4)+XGBoost, and degree-only controls across 3 explicitly defined real-world evaluation scenarios; (3) two-axis explainable artificial intelligence (XAI) verification; (4) 32-bit floating-point (FP32) and 8-bit integer (INT8) ONNX edge profiling directly from raw SMILES input; and (5) 4 pre-specified external clinical feasibility gates (TwoSides {c('tatonetti2012twosides')}, openFDA Adverse Event Reporting System [FAERS] {c('openfda')}, and Medical Information Mart for Intensive Care IV [MIMIC-IV] v3.1 {c('johnson2023mimiciv', 'johnson2024mimicivphysionet')}) plus an error analysis of multimodal EHR fusion.",
    )

    # =====================================================================
    # METHODS
    # =====================================================================
    doc.add_heading("Methods", level=2)

    doc.add_heading("Dataset Integrity Verification and Structure-Keyed Reconstruction", level=3)
    _add_formatted_paragraph(
        doc,
        f"All primary experiments used the Therapeutics Data Commons (TDC) DrugBank DDI corpus {c('huang2021tdc')} ({N['dsTotalPairs']} balanced pairs: {N['dsPosPairs']} positive and {N['dsNegPairs']} negative; {N['dsUniqueDrugs']} DrugBank accessions; {N['negRatio']} uniform negative sampling). RDKit {c('rdkit')} parsed every molecule; {N['dsUnparsableRows']} unparsable rows were dropped ({N['dsUsablePairs']} usable rows). Stereo-insensitive canonical SMILES (isomeric output disabled) detected 2D structural twin groups, self-pairs, duplicate unordered structure pairs, and contradictory label pairs.",
    )
    _add_formatted_paragraph(
        doc,
        f"To construct the zero-defect benchmark ({N['skRowsOut']} pairs), we deduplicated positive pairs by unordered canonical 2D structure key after removing {N['skDroppedSelf']} positive self-pairs, {N['skDroppedDup']} duplicate positive edges, and {N['skDroppedUnparsable']} unparsable endpoints, leaving {N['skPosOut']} unique positive edges across {N['dsDistinctStereoInsensStructs']} unique 2D graphs. Using deterministic seed 42, we sampled {N['skNegOut']} negative edges without replacement from non-positive structure pairs with probability proportional to the product of endpoint positive degrees (degree-matched negative sampling), guaranteeing zero self-pairs, duplicates, or label contradictions.",
    )

    _add_formatted_paragraph(
        doc,
        "Two dataset builds coexist in this study. The structure-keyed zero-defect rebuild drives the integrity audit and the multi-seed, 3-scenario head-to-head comparison (Tables 1-3). The earlier twin-clean TDC build—which merges structural twins only at cold-start splitting and otherwise keys by DrugBank accession, leaving uniform negatives, duplicates, and label conflicts in the table—drives the served prototype checkpoints used for calibration, fingerprint complementarity, explainability verification (Table 4), external clinical gates (Table 5), and edge ONNX export (Figure 3). Absolute AUROC values are therefore not comparable across builds; every model-versus-model claim stays within 1 build and 1 deterministic test split, and both conclusions drawn from twin-clean checkpoints (fingerprint complementarity and attribution-motif dissociation) are rescored on the structure-keyed scaffold fold.",
    )

    doc.add_heading("Three-Scenario Evaluation and Splitting Protocols", level=3)
    _add_formatted_paragraph(
        doc,
        f"Because model accuracy depends on whether queried drugs appeared in training, we partitioned every table {N['splitRatio']} (train/validation/test) via deterministic MD5 hashing modulo 10 (buckets 0–7 train, 8 validation, 9 test) across 3 progressively stricter scenarios (Table 1). Two canonical clinical hold-out pairs (warfarin + aspirin and simvastatin + amiodarone), matched by DrugBank accession and canonical SMILES, were protected from training in every scenario.",
    )
    for heading_title, desc in (
        (
            "Scenario 1: Random Pair Split (Transductive Missing-Link Completion Among Cataloged Drugs)",
            f"Unordered pairs are hashed directly into train/validation/test with zero straddlers dropped and both clinical hold-out pairs placed in test (1705 of {N['dsUniqueDrugs']} TDC drugs appear in random training; exact sizes in Table 1). *Intended use case:* missing-link completion among cataloged medicines already in DrugBank. It cannot measure generalization to new molecules because hub degree alone reaches {N['degAurocRand']} AUROC on TDC.",
        ),
        (
            "Scenario 2: Twin-Merged Cold-Start Split (Inductive S2 Screening for New Drugs and Novel SMILES Inputs)",
            f"Stereo-insensitive 2D twins are merged into equivalence classes before hashing drugs 80/10/10 into disjoint sets (structure-keyed hash assignments: 1366 train, 151 validation, 161 test; surviving structures after dropping straddlers: 1364, 141, and 152). Pairs enter a partition only when both drugs belong to it (strict S2); cross-partition straddlers ({N['tdcColdStraddlers']} TDC; {N['skColdStraddlers']} structure-keyed) and both hold-out pairs are excluded. *Intended use case:* screening newly approved drugs, clinical candidates, or unseen custom SMILES where neither compound appeared in training (though ring-core analogs may appear). Scenario 2 is our primary novel-input benchmark and governs runtime cold-start ensemble routing.",
        ),
        (
            "Scenario 3: Bemis-Murcko Scaffold Split (Two-Stage Group-Disjoint Evaluation for Novel Chemical Series)",
            f"In Stage 1, RDKit extracts each drug's Bemis-Murcko scaffold {c('bemis1996scaffold')} (MurckoScaffoldSmiles, grouping ringless molecules under an 'acyclic' class), bundling the {N['dsDistinctStereoInsensStructs']} structure-keyed 2D graphs into 989 indivisible scaffold families (170 multi-drug families, including 147 benzene-core, 138 acyclic, and 15 benzodiazepine-core drugs, plus 819 singletons). In Stage 2, intact families are MD5-hashed modulo 10 into train (780 families, 78.9%), validation (114, 11.5%), and test (95, 9.6%), combining diverse cores in training while enforcing zero scaffold overlap across splits without the size bias of greedy size-sorted splitting. Cross-partition straddlers ({N['tdcScafStraddlers']} TDC; {N['skScafStraddlers']} structure-keyed) and both hold-out pairs are excluded, leaving 1188 train, 173 validation, and 294 test surviving structure-keyed graphs (pair counts in Table 1). *Intended use case:* early medicinal chemistry, de novo discovery, and scaffold-hopping on unseen ring cores.",
        ),
    ):
        doc.add_heading(heading_title, level=4)
        _add_formatted_paragraph(doc, desc, space_after=5)

    _add_jmir_table(
        doc,
        caption="Table 1. Summary of the 3 evaluation scenarios, partitioning rules, dataset sizes, and target real-world deployment use cases.^a^",
        headers=["Scenario", "Partitioning and overlap", "TDC pairs (train/val/test)", "Struct.-keyed pairs (train/val/test)", "Target use case"],
        rows=[
            [
                "Scenario 1: Random pair",
                "Pair-level MD5 hash (80/10/10); 0 straddlers dropped; drugs and scaffolds shared",
                f"{N['nTrainRandom']} / {N['nValRandom']} / {N['nTestRandom']}",
                f"{N['skTrainRand']} / {N['skValRand']} / {N['skTestRand']}",
                "Missing-link completion among cataloged DrugBank medicines",
            ],
            [
                "Scenario 2: Cold-start (S2)",
                "Twin-merged drug MD5 hash; straddlers dropped; 0% drug overlap (scaffolds may overlap)",
                f"{N['nTrainColdStart']} / {N['nValColdStart']} / {N['nTestColdStart']}",
                f"{N['skTrainCold']} / {N['skValCold']} / {N['skTestCold']}",
                "Screening new drugs, candidates, or unseen custom SMILES",
            ],
            [
                "Scenario 3: Bemis-Murcko scaffold",
                "2-stage Murcko family MD5 hash (80/10/10); straddlers dropped; 0% drug and scaffold overlap",
                f"{N['nTrainScaffold']} / {N['nValScaffold']} / {N['nTestScaffold']}",
                f"{N['skTrainScaf']} / {N['skValScaf']} / {N['skTestScaf']}",
                "Early medicinal chemistry, de novo discovery, scaffold-hopping",
            ],
        ],
        col_widths=[1.10, 1.55, 1.25, 1.25, 1.35],
        footnote="^a^All scenarios protect 2 clinical hold-out pairs (warfarin + aspirin and simvastatin + amiodarone): placed in test for Scenario 1 and excluded from all partitions in Scenarios 2 and 3. SMILES: Simplified Molecular-Input Line-Entry System; Struct.-keyed: structure-keyed; TDC: Therapeutics Data Commons; Val: validation.",
        font_size=10.0,
    )

    doc.add_heading("Direct SMILES Input, Graph Representation, and Model Architectures", level=3)
    _add_formatted_paragraph(
        doc,
        f"Unlike relational knowledge-graph DDI models (such as Decagon, KGNN, SumGNN, EmerGNN, and TIGER) that require pre-indexed catalog nodes, PharmaGNN accepts arbitrary raw SMILES pairs directly at both training and inference time. RDKit parses each valid SMILES string on the fly into an undirected 2D graph with {N['nAtomFeatures']}-dimensional atom descriptors (14-element one-hot encoding, 6-hybridization one-hot encoding, normalized degree, formal charge, aromaticity flag, and normalized hydrogen count; no explicit edge features). Unparsable or empty SMILES inputs are rejected with a validation error rather than converted into placeholder graphs. All neural models were implemented and trained in PyTorch {c('paszke2019pytorch')}:",
    )
    for prefix, desc in (
        (
            "PharmaGNN (" + N["paramCount"] + " parameters): ",
            f"A weight-shared {N['nGatvLayers']}-layer GATv2 encoder {c('brody2022gatv2')} (hidden dimension *d*={N['hiddenDim']}, {N['nAttnHeads']} attention heads, residual LayerNorm, dropout {N['dropoutRate']}), soft substructure pooling into *K*={N['nSubstructures']} pharmacophore tokens, weight-shared bi-directional multi-head cross-attention, bitwise-commutative pair fusion z~AB~ = [u~A~ ⊙ u~B~ || |u~A~ − u~B~|], and a 2-layer multilayer perceptron (MLP) classifier. An optional order-sensitive head [u~A~ || u~B~ || u~A~ ⊙ u~B~ || u~A~ − u~B~] supports directional 86-class mechanism typing while keeping binary existence commutative.",
        ),
        (
            "SSI-DDI (" + N["ssiParamCount"] + " parameters): ",
            f"A 4-layer multi-scale GATv2 substructure extractor {c('nyamabo2021ssiddi')} with per-layer attention pooling yielding 4 hop-specific vectors per drug and symmetric 4×4 co-attention bilinear plus MLP scoring.",
        ),
        (
            "GMPNN-CS (" + N["gmpnnParamCount"] + " parameters): ",
            f"A 4-step gated message-passing network {c('nyamabo2022gmpnncs')} with learnable edge gates, gated recurrent unit node updates, multi-scale attention readout, and symmetric co-attention pair scoring.",
        ),
        (
            "Non-GNN and topological controls: ",
            f"(1) A structure-free degree-only baseline scoring log(1 + deg~train~(A)) + log(1 + deg~train~(B)); and (2) an order-invariant 1024-bit (radius 2) ECFP4 {c('rogers2010ecfp')} + XGBoost {c('chen2016xgboost')} classifier (300 trees, max depth 6, learning rate 0.1, fused as [f~A~ ⊙ f~B~ || |f~A~ − f~B~|]).",
        ),
    ):
        p = _add_formatted_paragraph(doc, desc, italic_prefix=prefix, space_after=4)
        p.paragraph_format.left_indent = Inches(0.25)

    _add_formatted_paragraph(
        doc,
        f"All neural models trained with binary cross-entropy, AdamW (learning rate 10⁻³, weight decay 10⁻⁴), gradient norm clipping at 2.0, ReduceLROnPlateau on validation AUROC (factor 0.5, patience 1), batch size 256, early-stopping patience 10, a 60-epoch cap, and seeds 42–46; order invariance (|f(A,B) − f(B,A)| < 10⁻⁵) was verified programmatically for every architecture. SSI-DDI and GMPNN-CS were retrained on 2 Tesla T4 GPUs under this matched budget (every run stopped early between epochs 14 and 37, superseding an earlier 8-fold-larger-batch 30-epoch harness that understated both baselines) and adapted from multi-relational mechanism typing to our single symmetric binary head, removing relation-specific parameters. To rule out accelerator confounding, PharmaGNN was also retrained for the same 5 seeds on a Tesla T4 inside the same Kaggle kernel from the identical prebuilt graph bundle and split index arrays: PharmaGNN reached {N['accelT4Pharma']} (SD {N['accelT4PharmaSd']}) vs {N['accelT4Ssi']} (SD {N['accelT4SsiSd']}) for SSI-DDI and {N['accelT4Gmpnn']} (SD {N['accelT4GmpnnSd']}) for GMPNN-CS, yielding scaffold margins of {N['accelT4SsiDiff']} (Welch *t*~{df_accel_ssi}~={N['accelT4SsiT']}, *P*{p_accel_ssi}) and {N['accelT4GmpnnDiff']} (*t*~{df_accel_gmpnn}~={N['accelT4GmpnnT']}, *P*{p_accel_gmpnn})—within 0.0004 of Results—while PharmaGNN's 5-seed mean shifted by {N['accelDeviceShift']} between Apple Silicon and T4 (~1/20 of seed SD). A single-seed CPU check shifted PharmaGNN by {N['accelCpuPharmaDelta']} ({N['accelCpuPharmaRatio']}× SD) and SSI-DDI by {N['accelCpuSsiDelta']} ({N['accelCpuSsiRatio']}× SD), reversing seed-42 order, so single-seed cross-device comparisons remain unreliable even though the 5-seed shared-GPU arm reproduces the reported margins.",
    )
    _add_formatted_paragraph(
        doc,
        f"Local training, ONNX export, and latency profiling ran on an {N['envCpu']} CPU ({N['envCores']} cores, PyTorch capped at {N['envTorchThreads']} threads) under {N['envOs']} with Python {N['envPython']}, PyTorch {N['envTorchLocal']}, ONNX Runtime {N['envOnnxRuntime']}, RDKit {N['envRdkit']}, NumPy {N['envNumpy']}, scikit-learn {N['envSklearn']}, SciPy {N['envScipy']}, and XGBoost {N['envXgboost']}; GPU runs used Kaggle Tesla T4 devices with PyTorch {N['envTorchGpu']} ({N['envH2hWallSec']} s wall-clock for the 2-GPU head-to-head rerun). RDKit {N['envRdkit']} built the shared structure-keyed bundle and reproduces TDC random and cold-start partitions exactly, but rebuilding the TDC scaffold rule locally yields {N['intEightScafPairs']} test pairs vs {N['nTestScaffold']} in Table 1—a {N['intEightScafFoldDelta']}-pair difference from the unrecorded Kaggle RDKit version—and the exported scaffold checkpoint was trained and audited on that local rebuild. Because Murcko scaffold perception varies across RDKit releases, prebuilt split index arrays were shared verbatim across all 4 architectures.",
    )

    doc.add_heading("Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis", level=3)
    _add_formatted_paragraph(
        doc,
        f"Atom attributions were computed by backpropagating the pre-sigmoid interaction logit (avoiding sigmoid saturation) to the {N['nAtomFeatures']}-dimensional atom feature matrix, taking the L2 norm across feature gradients per atom, and max-normalizing within each molecule. These gradient-saliency attributions were evaluated along 2 independent axes: (1) deletion fidelity, masking the top-3, bottom-3, and 3 random atoms per molecule and measuring mean absolute probability shift |Δp̂|; and (2) pharmacological alignment, measuring top-5 atom overlap against a 10-pattern author-curated panel of CYP450 reactive or inhibitory SMILES Arbitrary Target Specification (SMARTS) motifs (CYP3A4 azole, benzofuran, and tertiary-amine motifs; CYP2C9 benzoic acid, carboxylate, and coumarin motifs; CYP1A2 poly-aromatic and flavone cores; and a CYP2D6 basic amine 3–5 bonds from an aromatic ring; verbatim patterns in Multimedia Appendix 2, Table S2) relative to molecule-specific chance baselines. The panel is an author-curated inhibitor-side plausibility probe without per-motif citations rather than a validated substrate or mechanism map. To test whether non-metabolic pairs diluted enrichment, we stratified post hoc into pharmacokinetic pairs whose DrugBank template mentions metabolism or serum concentration ({N['smartsPkTypes']} of 86 templates; type identifiers {N['smartsPkIds']}) versus all other pairs, testing within-stratum lift by 2-sided Wilcoxon signed-rank test and between-strata difference by 2-sided Mann-Whitney *U* test.",
    )
    _add_formatted_paragraph(
        doc,
        f"FP32 ONNX (opset 18) latency was profiled over {N['latSampleN']} real drug pairs (19–{N['latMaxAtoms']} atoms) on a single CPU thread in ONNX Runtime {c('onnxruntime')}, measuring both pure graph inference and end-to-end screening from raw SMILES strings; dynamic INT8 export was assessed for artifact size, AUROC drift, and attribution stability (per-molecule Spearman ρ and top-5 Jaccard overlap under INT8 weight emulation), not latency. The open-source application programming interface and prototype client accept cataloged drug names or arbitrary SMILES strings for pairwise and 2–5 drug regimen screening, hashing 14-character International Chemical Identifier Key connectivity skeletons against the served training catalog ({N['servedScopeSkeletons']} skeletons) to classify queries as transductive (0 unseen drugs), partially inductive (1 unseen drug), or full cold-start (2 unseen drugs, routed to the 3-seed cold-start ensemble). The {N['dsUniqueDrugs']} DrugBank accessions collapse to {N['dsDistinctStereoInsensStructs']} stereo-insensitive 2D graphs; {N['servedScopeUnkeyable']} platinum coordination complexes cannot form International Chemical Identifier Keys in RDKit and {N['servedScopeCollisions']} share connectivity blocks with tautomeric or explicit-hydrogen variants, leaving {N['servedScopeSkeletons']} unique {N['servedScopePrefix']}-character skeletons. Because the served random-split checkpoint trained on all {N['dsDistinctStereoInsensStructs']} parsable graphs, the gap to {N['servedScopeSkeletons']} is a keying artifact rather than excluded drugs, while unseen custom SMILES are still flagged as cold-start. Every benchmark metric is threshold-free; no clinical decision threshold was set, and the 3-band display cuts ({N['bandMediumCut']} and {N['bandHighCut']}) are reading aids only. Responses report scenario classification and rule provenance (directing users to clinical references when no curated record exists), the client displays a research-prototype warning against prescribing use, and the application has no regulatory clearance or clinician workflow evaluation.",
    )
    _add_formatted_paragraph(
        doc,
        f"Four pre-specified external clinical feasibility gates required ground-truth DrugBank interaction status to rank independent real-world endpoints at AUROC ≥{N['gateYardstickMin']} before making clinical utility claims: (1) TwoSides polypharmacy signals {c('tatonetti2012twosides')} (retrieved {N['tsRetrieved']}; ≥{N['tsMinPairReports']} co-exposure reports and ≥{N['tsMinEventCases']} event cases, signal at proportional reporting ratio ≥{N['tsMinPrr']} and normal deviate *z*={N['tsPrrZ']}); (2) openFDA FAERS {c('openfda')} fatal interaction odds ratios (ORs; retrieved {N['faersRetrieved']}; {N['faersReportsTotal']} reports, {N['faersDeathsTotal']} fatal, {N['faersDrugs']} indexed drugs; ≥{N['faersMinReports']} reports and ≥{N['faersMinDeaths']} fatal reports for both drugs, signal when the 95% CI lower bound of interaction ln OR exceeded 0; {N['faersCensored']} censored pairs excluded); (3) FAERS Medical Dictionary for Regulatory Activities 'Drug interaction' reports (retrieved {N['faersIntRetrieved']}; {N['faersIntOutcomeN']} reports; ≥{N['faersIntMinCases']} co-reported cases; {N['faersIntCensored']} censored pairs excluded); and (4) MIMIC-IV v3.1 {c('johnson2023mimiciv', 'johnson2024mimicivphysionet')} within-patient warfarin Δln(international normalized ratio [INR]; extracted {N['mimicInrRetrieved']}; 72-hour run-in, 48-hour pre-window, 168-hour post-window; ≥{N['mimicInrMinEvents']} events per partner; α={N['mimicInrAlpha']}). Gates were scored with the served seed-42 twin-clean cold-start checkpoint (cold-start test AUROC {N['seedFortyTwoRawAuroc']}), averaging both drug orders. No analysis protocol was registered publicly before data extraction; gates, yardstick, and inclusion rules were pre-specified in code rather than a registry, providing weaker evidence of pre-specification than prospective registration.",
    )
    _add_formatted_paragraph(
        doc,
        f"Group AUROC comparisons used 2-sided Welch *t* tests (α=.05) with Welch-Satterthwaite degrees of freedom; ensemble gains used 2000-sample paired bootstrap 95% CIs. The {N['holmTests']} primary head-to-head comparisons (PharmaGNN against each baseline on the shared scaffold fold, plus PharmaGNN against ECFP4+XGBoost on cold-start) formed 1 pre-specified family reported with step-down Holm-Bonferroni adjusted *P* values; all other tests are reported unadjusted as secondary or sensitivity analyses. Because multi-seed tests quantify initialization variance on 1 fixed test partition rather than chemical sampling variance, we added {N['scafBootReps']}-replicate pair bootstraps and 2-way dyadic cluster bootstraps on structure-keyed scaffolds ({N['scafBootClusters']} Bemis-Murcko keys) and cold-start ({N['csBootDrugs']} stereo-insensitive test drugs, weighted by the product of endpoint draw counts; PharmaGNN entered via the T4 parity arm, mean AUROC {N['csT4PharmaMean']} vs {N['skGnnColdMean']} published, verified row-for-row). External-gate CIs were likewise computed under both pair and dyadic drug-level resampling to account for hub drugs.",
    )
    _add_formatted_paragraph(
        doc,
        f"We report this study against the TRIPOD+AI statement {c('collins2024tripodai')} (completed item-by-item checklist in Multimedia Appendix 1). Items presupposing human participant enrollment—participant flow, baseline demographic tables, and patient and public involvement—do not apply to the pair-level DrugBank chemical model. The MIMIC-IV analyses (warfarin Δln(INR) gate, Feature-wise Linear Modulation [FiLM] fusion diagnostics, patient-factor modifiers, and served risk bands) use de-identified patient records and are reported as prototype feasibility outputs against satisfiable TRIPOD+AI items rather than as an external clinical validation study; they are not offered for clinical use, and we did not conduct the sociodemographic subgroup fairness analyses required before any clinical deployment.",
    )
    _add_formatted_paragraph(
        doc,
        f"Patient-factor OR modifiers were estimated separately on MIMIC-IV v{N['mimicDeltaVersion']} (extracted {N['mimicDeltaRetrieved']}) under a pre-set rule. Across the {N['mimicDeltaPairs']} documented personalization pairs, exposed admissions prescribed both drugs and comparators prescribed exactly 1 member and no other documented pair ({N['mimicDeltaExposed']} exposed, {N['mimicDeltaComparator']} comparator); each modifier is the difference in in-hospital-death ln OR between exposed and comparator strata (Woolf standard errors) to avoid measuring baseline illness severity alone. A modifier was adopted only when all 2×2 cells held ≥{N['smallCell']} admissions (PhysioNet small-cell rule) and the 95% CI lower bound exceeded 0, adopting hepatic impairment alone while keeping specification placeholders elsewhere. These unadjusted single-center estimates ignore prescription timing and use substring drug matching (eg, omeprazole also matches esomeprazole), serving as crude prototype calibrations rather than causal estimates.",
    )

    doc.add_heading("Attribution Masking Protocol, Mechanism Head, Curated Rule Table, and MIMIC-IV Multimodal Cohort", level=3)
    _add_formatted_paragraph(
        doc,
        f"Deletion fidelity masked selected atoms on drug 1 only (leaving drug 2 intact) by zeroing the {N['atomFeatDim']}-dimensional atom feature row and deleting incident edges and unused bond-feature rows. Molecules required ≥{N['maskMinAtoms']} atoms so top-3 and bottom-3 sets could not overlap; ranks came from unmasked gradient saliency, and the random-3 control used fixed seed {N['maskRngSeed']}. From the first 200 positive test pairs per split (skipping unparsable or <{N['maskMinAtoms']}-atom molecules), {N['delNRand']} random, {N['delNCold']} cold-start, and {N['delNScaf']} scaffold molecules were scored (smaller than the SMARTS sets). Within-molecule paired contrasts (top-3 vs random-3 and bottom-3) used 2-sided Wilcoxon signed-rank tests and {N['delPairedResamples']}-replicate percentile bootstrap CIs.",
    )
    _add_formatted_paragraph(
        doc,
        f"The {N['typeClasses']}-class mechanism head trains jointly with the binary head on TDC DrugBank templates. The binary classifier uses the commutative pair fusion [u~A~ ⊙ u~B~ || |u~A~ − u~B~|] and its {N['hiddenDim']}-dimensional bottleneck (read by XAI). Audited multiclass checkpoints used the default linear head on that same commutative bottleneck, causing directional symmetry violations because {N['mimicAuditDirectionalTemplates']} of {N['mimicAuditTotalTemplates']} templates are directional (perpetrator vs victim). The codebase also implements an order-sensitive 2-layer MLP head over [u~A~ || u~B~ || u~A~ ⊙ u~B~ || u~A~ − u~B~] (unit-tested to break directional symmetry while leaving Table 3's binary head commutative), though every mechanism result reported here reflects the default symmetric head.",
    )
    _add_formatted_paragraph(
        doc,
        f"The prototype client includes a hand-typed rule table of {N['curatedRules']} drug pairs consulted before the model, covering {N['curatedCoveredPairs']} of the {N['demoPairs']} unordered pairs across the 20 bundled demonstration drugs. Responses return both the curated probability and raw GNN probability under separate keys, labeling overrides explicitly as author-curated judgments rather than model predictions or validated clinical data; disagreements between both sources are reported below.",
    )
    _add_formatted_paragraph(
        doc,
        f"The EHR multimodal diagnostic used MIMIC-IV v3.1 admissions with overlapping prescriptions for ≥1 TDC DrugBank interacting pair ({N['mmAdmOverlap']} admissions across {N['mmPairsUnique']} unique pairs; {N['mmAdmAde']} admissions [{N['mmAdmAdeRate']}%] carrying a clinician-documented therapeutic adverse drug event [ADE] diagnosis: International Classification of Diseases, 9th Revision [ICD-9] E930–E949 or 995.2x, ICD-10 T36–T50 sixth character 5 or Y40–Y59, plus fixed organ-specific drug-induced codes). Baseline laboratory values—creatinine converted to estimated glomerular filtration rate (eGFR) via the race-free 2021 Chronic Kidney Disease Epidemiology Collaboration equation {c('inker2021ckdepi')}, alanine aminotransferase, aspartate aminotransferase (AST), total bilirubin, potassium, and INR—used the earliest measurement on or before co-exposure start plus a 12-hour triage grace window. Up to {N['mmMaxPairsPerHadm']} pairs were sampled per admission (weighted by the reciprocal of the sampled count) and split 70/15/15 by patient identifier: {N['mmTrainRows']} training rows ({N['mmTrainPatients']} patients), {N['mmValRows']} validation rows ({N['mmValPatients']} patients), and {N['mmTestRows']} test rows ({N['mmTestPatients']} patients; {N['mmTestAdeRate']}% ADE rate), including {N['mmColdPairRows']} MIMIC-unseen pair rows ({N['mmColdPairAdeRate']}% ADE rate).",
    )
    _add_formatted_paragraph(
        doc,
        f"The fusion head combines the frozen {N['hiddenDim']}-dimensional cold-start joint-model molecular bottleneck with a {N['mmPatientDims']}-dimensional patient vector (10 standardized clinical features each paired with an observation mask): complete age, sex, and prior-admission chronic hepatic and pregnancy flags, plus partially observed baseline labs (bilirubin {N['mmCovBili']}%, alanine aminotransferase {N['mmCovAlt']}%, AST {N['mmCovAst']}%, INR {N['mmCovInr']}%, potassium {N['mmCovK']}%, and eGFR {N['mmCovEgfr']}%). A 2-layer normalized patient encoder ({N['mmPatientDims']} to {N['mmPatientHidden']} to {N['mmPatientHidden']} units) projects to {N['mmFilmOut']} zero-initialized FiLM {c('perez2018film')} scale and shift coefficients over the {N['hiddenDim']} molecular channels, and a fusion head reduces the {N['mmFusionIn']}-dimensional concatenation through {N['hiddenDim']} units to 1 logit ({N['mmHybridParams']} trainable parameters; {N['mmSeeds']} seeds: {N['mmSeedList']}). Keeping chemistry frozen tests whether patient context adds signal atop a fixed molecular representation. Patient tensors stayed outside the repository, and all saved summaries enforce small-cell suppression at {N['smallCell']} records.",
    )

    doc.add_heading("Ethical Considerations", level=3)
    _add_formatted_paragraph(
        doc,
        f"This secondary analysis used public databases (TDC DrugBank, TwoSides, openFDA FAERS) and de-identified MIMIC-IV v3.1 records {c('johnson2023mimiciv', 'johnson2024mimicivphysionet')}, accessed after human subjects training under the PhysioNet Data Use Agreement {c('goldberger2000physionet')}. MIMIC-IV collection and release were approved by the Beth Israel Deaconess Medical Center Institutional Review Board with a waiver of informed consent {c('johnson2023mimiciv', 'johnson2024mimicivphysionet')}. Under Universitas Multimedia Nusantara policy and 45 CFR 46.102(e), secondary analysis of de-identified records without re-identification keys is exempt from local institutional review board review. Clinical summaries are aggregated with small-cell suppression (*n*<11). No participant compensation occurred, and no identifiable patient images appear.",
    )

    # =====================================================================
    # RESULTS
    # =====================================================================
    doc.add_heading("Results", level=2)

    doc.add_heading("Stereo-Insensitive Integrity Verification and Structure-Keyed Reconstruction", level=3)
    _add_formatted_paragraph(
        doc,
        f"Inspecting exact isomeric SMILES in TDC DrugBank DDI ({N['dsTotalPairs']} pairs; {N['dsUniqueDrugs']} accessions; {N['dsUnparsableRows']} unparsable rows) showed {N['dsDistinctIsoStructs']} distinct strings and zero exact-duplicate rows. However, because standard 2D molecular graphs ignore tetrahedral chirality and cis/trans stereochemistry, stereo-insensitive canonical SMILES verification revealed 4 integrity defects: {N['dsUniqueDrugs']} accessions collapsed to {N['dsDistinctStereoInsensStructs']} unique 2D graphs across {N['dsStereoTwinGroups']} structural twin groups ({N['dsStereoTwinIds']} accessions), generating {N['dsStereoSelfPairs']} structural self-pairs, {N['dsStereoDupPairs']} duplicated unordered structure pairs, and {N['dsStereoContraPairs']} contradictory structure pairs assigned both positive (*y*=1) and negative (*y*=0) labels in the same table.",
    )
    _add_formatted_paragraph(
        doc,
        f"Reconstructing the dataset on unique stereo-insensitive structures with degree-matched negative sampling ({N['skRowsOut']} rows: {N['skPosOut']} positive and {N['skNegOut']} negative edges) eliminated all 3 defects (Table 2). On Scenario 1 random splits, the whole-table degree-only shortcut collapsed by {N['marginDegDrop'].lstrip('−-')} AUROC ({N['marginDegOrig']} to {N['marginDegSk']}; comparable TDC test-split shortcut {N['degAurocRand']}), whereas PharmaGNN epoch-40 validation AUROC (matched because both random sweeps were still rising at the epoch cap) fell by only {N['marginGnnDrop'].lstrip('−-')} ({N['marginGnnOrig']} to {N['marginGnnSk']}), expanding the validation chemical margin above degree {N['marginExpansion']}× ({N['marginChemOrig']} to {N['marginChemSk']}; Figure 1A). Removing duplicate and conflicting pairs also narrowed 5-seed Scenario 3 scaffold SD by {sd_ratio}× ({N['gnnScafSd']} to {N['ssGnnScafSd']}; Figure 1B). The residual {N['marginDegSk']} degree-only score reflects hub saturation—hubs whose candidate partners are mostly true positives cannot absorb proportional negatives—whereas under both entity-disjoint regimes degree alone is uninformative by construction ({N['degAurocEntity']}; Table 3) because held-out drugs have zero training degree.",
    )

    _add_jmir_table(
        doc,
        caption=f"Table 2. Impact of stereo-insensitive structure-keyed, degree-matched reconstruction ({N['skRowsOut']} zero-defect pairs) on dataset integrity, topological shortcut vulnerability, and multi-seed PharmaGNN generalization.",
        headers=["Metric or split regime", "Original TDC", "Structure-keyed", "Change"],
        rows=[
            ["Self / duplicate / conflicting pairs, *n*", f"{N['dsStereoSelfPairs']} / {N['dsStereoDupPairs']} / {N['dsStereoContraPairs']}", "0 / 0 / 0", "Eliminated"],
            ["Degree-only AUROC (whole table)", N["marginDegOrig"], N["marginDegSk"], N["marginDegDrop"]],
            ["PharmaGNN random validation AUROC (epoch 40)", N["marginGnnOrig"], N["marginGnnSk"], N["marginGnnDrop"]],
            ["Chemical margin above degree (validation)", N["marginChemOrig"], N["marginChemSk"], f"{N['marginExpansion']}×"],
            ["PharmaGNN random test AUROC (3 seeds), mean (SD)", f"{N['gnnRandMean']} ({N['gnnRandSd']})", f"{N['skGnnRandMean']} ({N['skGnnRandSd']})", "−0.0310"],
            ["PharmaGNN cold-start test AUROC (5 seeds), mean (SD)", f"{N['gnnColdMean']} ({N['gnnColdSd']})", f"{N['skGnnColdMean']} ({N['skGnnColdSd']})", "−0.0373"],
            ["PharmaGNN scaffold test AUROC (5 seeds), mean (SD)", f"{N['gnnScafMean']} ({N['gnnScafSd']})", f"{N['ssGnnScafMean']} ({N['ssGnnScafSd']})", f"−0.0334 (SD {sd_ratio}× tighter)"],
        ],
        col_widths=[2.75, 1.25, 1.25, 1.25],
        font_size=10.0,
    )

    _add_jmir_figure(
        doc,
        "fig1_dataset_shortcut_and_splits.png",
        "Figure 1.",
        f"Dataset shortcut removal and multi-seed split generalization. (A) Zero-defect structure-keyed, degree-matched reconstruction drops the degree-only shortcut by {N['marginDegDrop']} AUROC and expands PharmaGNN's epoch-40 validation chemical margin {N['marginExpansion']}×. (B) Multi-seed test AUROC (mean ± 95% CI; 3 seeds random, 5 seeds inductive) across twin-clean Therapeutics Data Commons (TDC) and structure-keyed splits.",
    )

    doc.add_heading("Dataset Hygiene Unmasks a Significant GNN Advantage Over Fingerprints", level=3)
    _add_formatted_paragraph(
        doc,
        f"Comparing 5-seed PharmaGNN against symmetric 5-seed ECFP4+XGBoost and head-to-head SSI-DDI and GMPNN-CS baselines on identical splits and {N['nAtomFeatures']}-dimensional atom descriptors revealed a central reversal (Table 3 and Figure 2A). On the original twin-clean TDC table, PharmaGNN did not statistically beat ECFP4+XGBoost on Scenario 2 cold-start ({N['gnnColdMean']} [SD {N['gnnColdSd']}] vs {N['xgbColdMean']} [SD {N['xgbColdSd']}]; Welch *t*~{df_cold_tc}~={N['welchTColdOrig']}, *P*{p_cold_tc}) or Scenario 3 scaffolds ({N['gnnScafMean']} [SD {N['gnnScafSd']}] vs {N['xgbScafMean']} [SD {N['xgbScafSd']}]; *t*~{df_scaf_tc}~={N['welchTScafOrig']}, *P*{p_scaf_tc}).",
    )
    _add_formatted_paragraph(
        doc,
        f"On the clean structure-keyed table, however, ECFP4+XGBoost fell by −0.0633 on cold-start ({N['skXgbColdMean']} [SD {N['skXgbColdSd']}]) and −0.0646 on scaffolds ({N['skXgbScafMean']} [SD {N['skXgbScafSd']}]), whereas PharmaGNN retained {N['skGnnColdMean']} (SD {N['skGnnColdSd']}) and {N['ssGnnScafMean']} (SD {N['ssGnnScafSd']}), unmasking significant gains of {N['skWelchColdDiff']} AUROC on unseen drugs (*t*~{df_cold}~={N['skWelchColdT']}, *P*{p_cold}) and {N['ssWelchXgbDiff']} on unseen scaffolds (*t*~{df_ss_xgb}~={N['ssWelchXgbT']}, *P*{p_ss_xgb}).",
    )
    _add_formatted_paragraph(
        doc,
        f"Matched-budget {N['skSsiSeeds']}-seed SSI-DDI ({N['ssiParamCount']} parameters) and GMPNN-CS ({N['gmpnnParamCount']} parameters) reached {N['skSsiColdMean']} (SD {N['skSsiColdSd']}) and {N['skGmpnnColdMean']} (SD {N['skGmpnnColdSd']}) on cold-start, and {N['skSsiScafMean']} (SD {N['skSsiScafSd']}) and {N['skGmpnnScafMean']} (SD {N['skGmpnnScafSd']}) on scaffolds. On cold-start, PharmaGNN did not differ from SSI-DDI ({N['secColdSsiDiff']}, *t*~{df_sec_ssi}~={N['secColdSsiT']}, *P*{p_sec_ssi}) or GMPNN-CS ({N['secColdGmpnnDiff']}, *t*~{df_sec_gmpnn}~={N['secColdGmpnnT']}, *P*{p_sec_gmpnn}) in secondary unadjusted tests; all 3 substructure GNNs beat ECFP4+XGBoost on both inductive regimes. On the shared {N['ssScafTestRows']}-pair RDKit 2023.09.6 scaffold test set ({N['ssScafSeeds']} seeds), PharmaGNN beat GMPNN-CS ({N['ssWelchGmpnnDiff']}, *t*~{df_ss_gmpnn}~={N['ssWelchGmpnnT']}, *P*{p_ss_gmpnn}) and SSI-DDI ({N['ssWelchSsiDiff']}, *t*~{df_ss_ssi}~={N['ssWelchSsiT']}, *P*{p_ss_ssi}). All {N['holmTests']} pre-specified primary tests survived step-down Holm-Bonferroni correction (adjusted *P*{N['holmScafXgbP']} vs ECFP4+XGBoost, *P*{N['holmScafGmpnnP']} vs GMPNN-CS, *P*{N['holmScafSsiP']} vs SSI-DDI on scaffolds; *P*{N['holmColdXgbP']} vs ECFP4+XGBoost on cold-start).",
    )
    _add_formatted_paragraph(
        doc,
        f"Because that scaffold fold is dominated by ring-free drugs (Limitations), we rescored saved per-row predictions on the {N['rbTestRows']} pairs where both drugs carry rings. All 4 models rose (PharmaGNN {N['rbGnnMean']} [SD {N['rbGnnSd']}], GMPNN-CS {N['rbGmpnnMean']} [SD {N['rbGmpnnSd']}], SSI-DDI {N['rbSsiMean']} [SD {N['rbSsiSd']}], ECFP4+XGBoost {N['rbXgbMean']} [SD {N['rbXgbSd']}]), widening PharmaGNN's lead over ECFP4+XGBoost ({N['rbXgbDiff']}, *t*~{df_rb_xgb}~={N['rbXgbT']}, *P*{p_rb_xgb}), while its leads over SSI-DDI ({N['rbSsiDiff']}, *t*~{df_rb_ssi}~={N['rbSsiT']}, *P*{p_rb_ssi}) and GMPNN-CS ({N['rbGmpnnDiff']}, *t*~{df_rb_gmpnn}~={N['rbGmpnnT']}, *P*{p_rb_gmpnn}) vanished. GNN-versus-GNN separation thus rests on ring-free chemistry, whereas the GNN-versus-fingerprint gain does not. Evaluation-unit bootstraps ({N['scafBootReps']} replicates) bounded these margins from both sides: scaffold pair bootstraps kept all 3 margins above 0 (*P*{p_boot_pair}; 95% CIs {N['scafPairXgbCi']} vs ECFP4+XGBoost, {N['scafPairGmpnnCi']} vs GMPNN-CS, {N['scafPairSsiCi']} vs SSI-DDI), whereas 2-way dyadic bootstraps over the {N['scafBootClusters']} Murcko keys widened all 3 across 0 ({N['scafClusterXgbCi']}, *P*{p_boot_xgb}; {N['scafClusterGmpnnCi']}, *P*{p_boot_gmpnn}; {N['scafClusterSsiCi']}, *P*{p_boot_ssi}) because the ring-free key carries {N['scafBootTopClusterPct']}% of test endpoints. On cold-start ({N['csBootRows']} pairs; {N['csBootDrugs']} test drugs), pair bootstraps kept every ECFP4+XGBoost margin above 0 (PharmaGNN {N['csPointGnn']}, {N['csPairGnnCi']}; SSI-DDI {N['csPointSsi']}, {N['csPairSsiCi']}; GMPNN-CS {N['csPointGmpnn']}, {N['csPairGmpnnCi']}), while dyadic drug bootstraps widened all 3 across 0 ({N['csClusterGnnCi']}, *P*{p_cs_gnn}; {N['csClusterSsiCi']}, *P*{p_cs_ssi}; {N['csClusterGmpnnCi']}, *P*{p_cs_gmpnn}); PharmaGNN led GMPNN-CS under pair but not drug resampling ({N['csPointGnnGmpnn']}, pair {N['csPairGnnGmpnnCi']}, cluster {N['csClusterGnnGmpnnCi']}, *P*{p_cs_gnn_gmpnn}) and tied SSI-DDI ({N['csPointGnnSsi']}, pair {N['csPairGnnSsiCi']}, cluster {N['csClusterGnnSsiCi']}, *P*{p_cs_gnn_ssi}).",
    )

    _add_formatted_paragraph(
        doc,
        f"To test sensitivity to 1 fixed Murcko split, we ran {N['scafCvFolds']}-fold scaffold cross-validation on the structure-keyed table, keying the {N['scafCvRingless']} ringless drugs individually so they spread across folds, retraining PharmaGNN under a reduced budget ({N['scafCvEpochs']}-epoch cap, patience {N['scafCvPatience']}, {N['scafCvSeedPhrase']}) against full 300-tree ECFP4+XGBoost on identical rows ({N['scafCvTrainMin']}–{N['scafCvTrainMax']} train and {N['scafCvTestMin']}–{N['scafCvTestMax']} test pairs/fold; straddlers dropped). PharmaGNN averaged {N['scafCvGnnMean']} (SD {N['scafCvGnnSd']}) vs {N['scafCvXgbMean']} (SD {N['scafCvXgbSd']}) for ECFP4+XGBoost—a paired margin of {N['scafCvDiff']} (95% CI {N['scafCvDiffCi']}; *t*~{N['scafCvDf']}~={N['scafCvT']}, *P*{N['scafCvP']}), favoring PharmaGNN in {N['scafCvFoldsFav']}/{N['scafCvFolds']} folds. Dropping all pairs involving ring-free drugs preserved the gain ({N['scafCvRingDiff']}, 95% CI {N['scafCvRingDiffCi']}; *t*~{N['scafCvRingDf']}~={N['scafCvRingT']}, *P*{N['scafCvRingP']}; {N['scafCvRingFoldsFav']}/{N['scafCvRingFolds']} folds). Both protocols reproduce the single-partition fingerprint margin ({N['ssWelchXgbDiff']} at PharmaGNN {N['ssGnnScafMean']}) despite smaller training sets and a tighter epoch cap that constrains only PharmaGNN; per-fold AUROCs are therefore conservative and not directly comparable with single-partition values. Because folds share overlapping training chemistry, paired CIs are anti-conservative and sign consistency carries more weight; SSI-DDI and GMPNN-CS were not re-run per fold, so the GNN-versus-GNN ranking remains single-partition.",
    )

    _add_jmir_table(
        doc,
        caption="Table 3. Multi-seed head-to-head comparison across twin-clean TDC and zero-defect structure-keyed splits using identical 24-dimensional atom descriptors and entity-disjoint partitions.^a^",
        headers=["Dataset and model (params; seeds)", "Cold-start AUROC, mean (SD)", "Cold-start AUPRC, mean (SD)", "Scaffold AUROC, mean (SD)", "Scaffold AUPRC, mean (SD)"],
        rows=[
            ["Twin-clean: Degree-only (—)", N["degAurocEntity"], "—", N["degAurocEntity"], "—"],
            ["Twin-clean: ECFP4+XGBoost (5)", f"{N['xgbColdMean']} ({N['xgbColdSd']})", f"{N['xgbColdAuprcMean']} ({N['xgbColdAuprcSd']})", f"{N['xgbScafMean']} ({N['xgbScafSd']})", f"{N['xgbScafAuprcMean']} ({N['xgbScafAuprcSd']})"],
            [f"Twin-clean: PharmaGNN ({N['paramCount']}; 5)", f"{N['gnnColdMean']} ({N['gnnColdSd']})", f"{N['gnnColdAuprcMean']} ({N['gnnColdAuprcSd']})", f"{N['gnnScafMean']} ({N['gnnScafSd']})", f"{N['gnnScafAuprcMean']} ({N['gnnScafAuprcSd']})"],
            ["Struct.-keyed: Degree-only (—)", N["degAurocEntity"], "—", N["degAurocEntity"], "—"],
            ["Struct.-keyed: ECFP4+XGBoost (5)", f"{N['skXgbColdMean']} ({N['skXgbColdSd']})", f"{N['skXgbColdAuprcMean']} ({N['skXgbColdAuprcSd']})", f"{N['skXgbScafMean']} ({N['skXgbScafSd']})", f"{N['skXgbScafAuprcMean']} ({N['skXgbScafAuprcSd']})"],
            [f"Struct.-keyed: SSI-DDI ({N['ssiParamCount']}; {N['skSsiSeeds']})", f"{N['skSsiColdMean']} ({N['skSsiColdSd']})", f"{N['skSsiColdAuprcMean']} ({N['skSsiColdAuprcSd']})", f"{N['skSsiScafMean']} ({N['skSsiScafSd']})", f"{N['skSsiScafAuprcMean']} ({N['skSsiScafAuprcSd']})"],
            [f"Struct.-keyed: GMPNN-CS ({N['gmpnnParamCount']}; {N['skGmpnnSeeds']})", f"{N['skGmpnnColdMean']} ({N['skGmpnnColdSd']})", f"{N['skGmpnnColdAuprcMean']} ({N['skGmpnnColdAuprcSd']})", f"{N['skGmpnnScafMean']} ({N['skGmpnnScafSd']})", f"{N['skGmpnnScafAuprcMean']} ({N['skGmpnnScafAuprcSd']})"],
            [f"Struct.-keyed: PharmaGNN ({N['paramCount']}; 5)", f"{N['skGnnColdMean']} ({N['skGnnColdSd']})", f"{N['skGnnColdAuprcMean']} ({N['skGnnColdAuprcSd']})", f"{N['ssGnnScafMean']} ({N['ssGnnScafSd']})", f"{N['ssGnnScafAuprcMean']} ({N['ssGnnScafAuprcSd']})"],
        ],
        col_widths=[2.10, 1.10, 1.10, 1.10, 1.10],
        bold_last_row=True,
        footnote=f"^a^All models satisfy f(A,B) = f(B,A). Structure-keyed scaffold values share 1 RDKit 2023.09.6 test set ({N['ssScafTestRows']} pairs; {N['scafBootPos']} positives; PharmaGNN {N['ssScafSeeds']} seeds); cold-start carries {N['csBootPos']}/{N['csBootRows']} positives ({N['skPosOut']}:{N['skNegOut']} overall balance, so AUPRC references a 0.50 baseline). AUPRC SDs come from the same 5-seed runs as AUROC. AUPRC: area under the precision-recall curve; AUROC: area under the receiver operating characteristic curve; ECFP4: extended-connectivity fingerprint of diameter 4; Params: parameters; Struct.-keyed: structure-keyed; TDC: Therapeutics Data Commons.",
        font_size=10.0,
    )

    doc.add_heading("Representation Complementarity and Uncertainty Calibration", level=3)
    _add_formatted_paragraph(
        doc,
        f"Even on twin-clean TDC splits where PharmaGNN and ECFP4+XGBoost tie on mean AUROC, their per-pair absolute errors correlated modestly (*r*={N['ensColdErrCorr']} cold-start; *r*={N['ensScafErrCorr']} scaffold). A 50/50 blend of the 5-seed GNN and XGBoost bags significantly beat both families (Figure 2B): {N['ensColdBlend']} on cold-start ({N['ensColdGainGnn']} vs GNN bag, 2000-bootstrap 95% CI {N['ensColdGainGnnCi']}; {N['ensColdGainXgb']} vs XGBoost bag, {N['ensColdGainXgbCi']}) and {N['ensScafBlend']} on scaffolds ({N['ensScafGainGnn']} vs GNN bag, {N['ensScafGainGnnCi']}; {N['ensScafGainXgb']} vs XGBoost bag, {N['ensScafGainXgbCi']}). The same 50/50 blend on the structure-keyed scaffold fold reproduced this complementarity (*r*={N['skBlendErrCorr']}): {N['skBlendAuroc']} AUROC vs {N['skBlendGnnBag']} for the PharmaGNN bag ({N['skBlendGainGnn']}, {N['skBlendResamples']}-bootstrap 95% CI {N['skBlendGainGnnCi']}) and {N['skBlendXgbBag']} for XGBoost ({N['skBlendGainXgb']}, {N['skBlendGainXgbCi']}), lowering Brier score from {N['skBlendGnnBrier']} to {N['skBlendBrier']}, though the gain over the GNN bag alone is modest.",
    )
    _add_formatted_paragraph(
        doc,
        f"Deep ensembling also mitigated single-seed miscalibration on twin-clean unseen drugs (comparable only with Table 3's twin-clean rows). The 3 bagged checkpoints served by the inference service (per-seed AUROC {N['servedBagSeedAurocs']}) come from a separate training run from Table 3's {N['ensColdSeeds']}-seed benchmark grid ({N['benchBagSeedAurocs']}) on the identical {N['ensColdTestRows']}-pair fold, so the served 3-seed bag exceeding the {N['ensColdSeeds']}-seed benchmark bag ({N['bagThreeAuroc']} vs {N['ensColdGnnBag']}) reflects checkpoint selection rather than bag size. Relative to single seed-42 (AUROC {N['seedFortyTwoRawAuroc']}, Brier {N['seedFortyTwoRawBrier']}, 10-bin expected calibration error {N['seedFortyTwoRawEce']}), the 3-seed bag raised AUROC to {N['bagThreeAuroc']}, lowered Brier to {N['bagThreeBrier']}, and halved expected calibration error to {N['bagThreeEce']}; blending with 3-seed XGBoost cut Brier by {N['bagThreeBlendBrierDrop'].lstrip('−-')} (AUROC {N['bagThreeBlendAuroc']}).",
    )

    _add_jmir_figure(
        doc,
        "fig2_head_to_head_and_complementarity.png",
        "Figure 2.",
        "Head-to-head benchmark and representation complementarity. (A) Multi-seed test AUROC (mean ± 95% CI) for PharmaGNN, SSI-DDI, GMPNN-CS, and symmetric ECFP4+XGBoost on structure-keyed cold-start and scaffold splits. (B) Low error correlation enables a 50/50 blend to beat both 5-seed bags on twin-clean inductive splits.",
    )

    doc.add_heading("Explainability Evaluation: Deletion Fidelity Versus CYP450 Structural Alerts", level=3)
    _add_formatted_paragraph(
        doc,
        f"Dual-axis attribution verification exposed a dissociation between mathematical faithfulness and biochemical alignment (Table 4 and Figure 3). Masking top-3 attributed atoms shifted predicted probability more than random-3 or bottom-3 masking across all splits: mean |Δp̂| = {N['delTopRand']} vs {N['delRndRand']} random ({N['delBeatRand']}% win rate), {N['delTopCold']} vs {N['delRndCold']} cold-start ({N['delBeatCold']}%), and {N['delTopScaf']} vs {N['delRndScaf']} scaffold ({N['delBeatScaf']}%). Paired within-molecule contrasts confirmed the top-3 vs random-3 advantage across {N['delNRand']} random ({N['delPairedDiffRand']}, 95% CI {N['delPairedCiRand']}, Wilcoxon *P*{p_del_rand}), {N['delNCold']} cold-start ({N['delPairedDiffCold']}, {N['delPairedCiCold']}, *P*{p_del_cold}), and {N['delNScaf']} scaffold molecules ({N['delPairedDiffScaf']}, {N['delPairedCiScaf']}, *P*{p_del_scaf}), as well as top-3 vs bottom-3 (largest *P*{p_del_bot_max}). Gradient saliency thus tracked internal model sensitivity on average, though per-molecule win rates stayed near two-thirds.",
    )
    _add_formatted_paragraph(
        doc,
        f"Evaluating those same top-5 attributed atoms against the 10-motif CYP450 SMARTS panel (Multimedia Appendix 2, Table S2) yielded hit rates at or below molecule-specific chance on every split: random {N['smartsHitRand']} vs {N['smartsChanceRand']} (lift {N['smartsLiftRand']}, *n*={N['smartsNRand']}), cold-start {N['smartsHitCold']} vs {N['smartsChanceCold']} (lift {N['smartsLiftCold']}, *n*={N['smartsNCold']}), and scaffold {N['smartsHitScaf']} vs {N['smartsChanceScaf']} (lift {N['smartsLiftScaf']}, *n*={N['smartsNScaf']}). Rescoring the structure-keyed scaffold checkpoint reproduced the dissociation ({N['skSmartsN']} molecules: hit rate {N['skSmartsHit']} vs chance {N['skSmartsChance']}, lift {N['skSmartsLift']}; {N['skSmartsBelow']} of {N['skSmartsN']} below chance), ruling out a superseded-build artifact. Mechanism stratification inverted expectations: pharmacokinetic pairs carried *more* negative lift than non-pharmacokinetic pairs across all splits—random {N['smartsPkLiftRand']} (*n*={N['smartsPkNRand']}) vs {N['smartsOtherLiftRand']} (*n*={N['smartsOtherNRand']}; difference {N['smartsStratDiffRand']}, Mann-Whitney *P*{p_smarts_strat_rand}), cold-start {N['smartsPkLiftCold']} (*n*={N['smartsPkNCold']}) vs {N['smartsOtherLiftCold']} (*n*={N['smartsOtherNCold']}; {N['smartsStratDiffCold']}, *P*{p_smarts_strat_cold}), and scaffold {N['smartsPkLiftScaf']} (*n*={N['smartsPkNScaf']}) vs {N['smartsOtherLiftScaf']} (*n*={N['smartsOtherNScaf']}; {N['smartsStratDiffScaf']}, *P*{p_smarts_strat_scaf})—with significant within-stratum shortfalls (largest Wilcoxon *P*{p_smarts_pk_max}). Pharmacodynamic dilution therefore does not explain the failure: attributions selectively under-weighted metabolic alert motifs.",
    )

    _add_jmir_table(
        doc,
        caption="Table 4. Two-axis explainability verification across scenarios: perturbation deletion fidelity (*k*=3 masked atoms) versus cytochrome P450 SMARTS alert enrichment (top-5 attributed atoms on positive pairs).^a^",
        headers=["Scenario (del. *n*)", "Top-3 / rand-3 / bot-3 |Δp̂|", "Beats rand / bot, %", "SMARTS hit", "SMARTS chance", "Lift (*n*)"],
        rows=[
            [f"Random ({N['delNRand']})", f"{N['delTopRand']} / {N['delRndRand']} / {N['delBotRand']}", f"{N['delBeatRand']} / {N['delBeatBotRand']}", N["smartsHitRand"], N["smartsChanceRand"], f"{N['smartsLiftRand']} ({N['smartsNRand']})"],
            [f"Cold-start ({N['delNCold']})", f"{N['delTopCold']} / {N['delRndCold']} / {N['delBotCold']}", f"{N['delBeatCold']} / {N['delBeatBotCold']}", N["smartsHitCold"], N["smartsChanceCold"], f"{N['smartsLiftCold']} ({N['smartsNCold']})"],
            [f"Scaffold ({N['delNScaf']})", f"{N['delTopScaf']} / {N['delRndScaf']} / {N['delBotScaf']}", f"{N['delBeatScaf']} / {N['delBeatBotScaf']}", N["smartsHitScaf"], N["smartsChanceScaf"], f"{N['smartsLiftScaf']} ({N['smartsNScaf']})"],
        ],
        footnote=f"^a^Deletion reports mean |Δp̂| and share of molecules where top-3 shift exceeded random-3 / bottom-3 shift (paired {N['delPairedResamples']}-bootstrap CIs and Wilcoxon tests in text). SMARTS columns score top-5 atoms on positive pairs against the 10-motif CYP450 panel (verbatim in Multimedia Appendix 2, Table S2) vs uniform-atom chance. Bot: bottom; CI: confidence interval; Del.: deletion; Rand: random; SMARTS: SMILES Arbitrary Target Specification.",
        col_widths=[1.05, 1.50, 1.00, 0.85, 0.90, 1.20],
        font_size=10.0,
    )

    doc.add_heading("Edge ONNX Export, INT8 Quantization, and Direct SMILES Latency", level=3)
    _add_formatted_paragraph(
        doc,
        f"PyTorch Dynamo ONNX export (opset 18) produced an {N['onnxSizeKiB']} KiB FP32 graph matching PyTorch within {N['onnxParityRealMax']} max absolute probability difference across {N['onnxParityRealPairs']} real pairs/scenario ({N['onnxParityRealFlips']} risk-band flips, identical AUROC). Dynamic INT8 quantization shrank the artifact {N['intEightShrinkPct']}% to {N['intEightSizeKiB']} KiB; rescoring each scenario's INT8 export against FP32 over its full locally rebuilt RDKit {N['envRdkit']} test fold ({N['intEightRandomPairs']} random, {N['intEightColdPairs']} cold-start, {N['intEightScafPairs']} scaffold pairs—{N['intEightScafFoldDelta']} pairs larger than Table 1's 5-seed TDC scaffold fold) yielded a maximum test AUROC drift of {N['intEightDriftMax']}. Over {N['latSampleN']} real pairs (19–{N['latMaxAtoms']} atoms) on 1 CPU thread, FP32 ONNX graph inference took median {N['latMedianMs']} ms (mean {N['latMeanMs']} ms, p95 {N['latPFiveMs']} ms, max {N['latMaxMs']} ms on {N['latMaxAtoms']} atoms); end-to-end latency from raw SMILES (steady-state RDKit featurization p95 {N['latFeaturizeSteadyPFiveMs']} ms) was median {N['latEtoEMedianMs']} ms and p95 {N['latEtoEPFiveMs']} ms (Figure 3B inset). Under INT8 emulation, attribution rankings stayed stable on average (mean Spearman ρ = {N['rhoMeanRand']}, {N['rhoMeanCold']}, {N['rhoMeanScaf']}; top-5 Jaccard {N['jaccardRand']}, {N['jaccardCold']}, {N['jaccardScaf']}), though individual cold-start molecules dipped to ρ~min~ = {N['rhoMinCold']}.",
    )

    _add_jmir_figure(
        doc,
        "fig3_xai_dissociation_and_edge.png",
        "Figure 3.",
        "Explainability dissociation and edge deployment profile. (A) Perturbation deletion fidelity (k=3) confirms top-attributed atoms drive model predictions across splits. (B) Top-5 attributed atoms fail to enrich cytochrome P450 (CYP450) SMARTS alerts above chance; inset summarizes 300-pair single-thread CPU 32-bit floating-point (FP32) Open Neural Network Exchange (ONNX) latency.",
    )

    doc.add_heading("External Clinical Feasibility Gates and EHR Multimodal Error Analysis", level=3)
    _add_formatted_paragraph(
        doc,
        f"All 4 pre-specified external clinical feasibility gates failed (Table 5 and Figure 4A). Across TwoSides ({N['tsAllN']} pairs; 98.9% signal saturation), openFDA FAERS 'Drug interaction' reports ({N['faersIntAllN']} pairs), FAERS fatal interaction ORs ({N['faersDeathAllN']} pairs), and MIMIC-IV v3.1 warfarin Δln(INR) ({N['mimicInrEvents']} events; {N['mimicInrPartners']} partner drugs), neither PharmaGNN cold-start scores ({N['faersDeathUnseenModel']}–{N['tsUnseenModel']}) nor DrugBank-known status ({N['faersIntUnseenKnown']}–{N['tsUnseenKnown']}) cleared the AUROC ≥{N['gateYardstickMin']} yardstick. In TwoSides, co-reporting volume log(*n*~AB~) alone reached {N['tsAllVolume']} AUROC overall and {N['tsUnseenVolume']} on the {N['tsUnseenN']}-pair unseen-drug slice, confirming volume confounding. In MIMIC-IV warfarin INR, positive controls (eg, ketorolac, diltiazem, fluconazole, amiodarone) elevated INR as expected, yet binary DrugBank status could not rank clinical INR excess (AUROC {N['mimicInrYardstickAuroc']}, Mann-Whitney *P*{p_mimic}). Two-unit bootstraps ({N['gateBootReps']} replicates: pairs vs dyadic endpoint drugs, where 1 TwoSides hub spans {N['gateTsHubPairs']}/{N['tsUnseenN']} unseen pairs across {N['gateTsUnseenDrugs']} drugs) separated decisive from underpowered failures: all 4 FAERS pair-bootstrap CIs lay wholly below {N['gateYardstickMin']} (fatal ORs: PharmaGNN {N['faersDeathUnseenModel']} [{N['faersDeathUnseenModelCi']}], DrugBank-known {N['faersDeathUnseenKnown']} [{N['faersDeathUnseenKnownCi']}]; 'Drug interaction': PharmaGNN {N['faersIntUnseenModel']} [{N['faersIntUnseenModelCi']}], DrugBank-known {N['faersIntUnseenKnown']} [{N['faersIntUnseenKnownCi']}]), and 3 of those 4 intervals stayed below it when whole drugs rather than pairs were resampled (fatal ORs: PharmaGNN {N['faersDeathUnseenModelDrugCi']}, DrugBank-known {N['faersDeathUnseenKnownDrugCi']}; 'Drug interaction': DrugBank-known {N['faersIntUnseenKnownDrugCi']}); the 1 exception is the PharmaGNN 'Drug interaction' arm, whose drug-level interval ({N['faersIntUnseenModelDrugCi']}) crosses the yardstick at its upper bound, making that arm's decisive verdict pair-bootstrap dependent. By contrast, TwoSides unseen-drug DrugBank-known ({N['tsUnseenKnown']} [{N['tsUnseenKnownCi']}]; drug-level {N['tsUnseenKnownDrugCi']}, PharmaGNN {N['tsUnseenModelDrugCi']}) and MIMIC-IV warfarin ({N['mimicInrYardstickAuroc']} [{N['mimicInrKnownCi']}]) spanned {N['gateYardstickMin']} and failed without resolving power.",
    )
    _add_formatted_paragraph(
        doc,
        f"Across {N['curatedDemoPairs']} outpatient demo pairs, {N['curatedDisagreements']} of {N['curatedRuleHits']} pairs covered by our {N['curatedRuleCount']}-entry rule table disagreed with raw GNN scores by >0.30 (mean gap {N['curatedMeanGap']}), including safe combinations such as omeprazole + paracetamol (raw {N['curatedOmeParaRaw']} vs clinical {N['curatedOmeParaOverride']}) and ibuprofen + paracetamol (raw {N['curatedParaIbuRaw']} vs clinical {N['curatedParaIbuOverride']}). Empirical MIMIC-IV v3.1 interaction OR estimation recovered a positive hepatic modifier (Δ={N['mimicHepaticDelta']}, 95% CI {N['mimicHepaticCi']}), whereas age ≥65 years (Δ={N['mimicAgeDelta']}, {N['mimicAgeCi']}) and eGFR <60 mL/min/1.73 m^2^ (Δ={N['mimicEgfrDelta']}, {N['mimicEgfrCi']}) shifted negatively under intensive care unit selection confounding.",
    )
    _add_formatted_paragraph(
        doc,
        f"Finally, a diagnostic audit of prototype EHR multimodal fusion (frozen 64-dimensional GNN embeddings conditioned on MIMIC-IV patient encoders via FiLM {c('perez2018film')} plus an 86-class mechanism head) uncovered 4 pitfalls that invalidate naive clinical DDI fusion:",
    )
    for num, head, body in (
        (
            "1. Index-admission discharge-ICD circularity: ",
            "",
            f"Deriving baseline hepatic impairment from the same discharge diagnosis table used for therapeutic ADE labels overlapped {N['mimicAuditKSeventyOne']} toxic-liver admissions (K71/5733) with 100.0% deterministic target leakage (P[ADE | K71/5733] = 1.00), requiring restriction to prior-admission chronic history.",
        ),
        (
            "2. Cross-stage cold-pair leakage: ",
            "",
            f"Labeling MIMIC-unseen pairs as 'cold' missed that {N['mimicAuditStageOneOverlapPct']}% had already appeared in frozen Stage 1 DrugBank training, while a patient-only MLP (0.7073) outperformed concatenated (0.7060) and FiLM-gated (0.6987) multimodal heads on MIMIC-unseen pairs.",
        ),
        (
            "3. Clinician lab-ordering confounding inverting XAI gradients: ",
            "",
            f"ADE prevalence rose {N['mimicAuditLabJump']}× from {N['mimicAuditLabZeroAde']}% (0/6 baseline labs ordered) to {N['mimicAuditLabSixAde']}% (6/6 ordered; Figure 4B). Conditional on ordering, higher AST and bilirubin correlated negatively with ADE, causing naive leave-one-feature-out XAI to report inverted correlations (AST *r*={N['mimicAuditAstLofoCorr']}, bilirubin *r*={N['mimicAuditBiliLofoCorr']}) unless value counterfactuals (mask=1) are separated from observation-mask counterfactuals (mask=0).",
        ),
        (
            "4. Commutative fusion breaking directional multiclass mechanisms: ",
            "",
            f"Symmetric fusion [u~A~ ⊙ u~B~ || |u~A~ − u~B~|] guarantees commutativity for undirected binary DDI existence, but {N['mimicAuditDirectionalTemplates']}/{N['mimicAuditTotalTemplates']} (91.9%) DrugBank templates are directional (#Drug1 perpetrator vs #Drug2 victim), making symmetric multiclass heads ill-posed without an order-sensitive head [u~A~ || u~B~ || u~A~ ⊙ u~B~ || u~A~ − u~B~]. Additionally, exact lowercase matching dropped {N['mimicAuditRxDropPct']}% of MIMIC prescriptions (including insulin, acetaminophen, heparin, and salt-formulated opioids/beta-blockers) before salt/synonym normalization.",
        ),
    ):
        p = _add_formatted_paragraph(doc, body, italic_prefix=num, space_after=4)
        p.paragraph_format.left_indent = Inches(0.25)

    _add_jmir_table(
        doc,
        caption=f"Table 5. Pre-specified external clinical feasibility gates (minimum yardstick: ground-truth DrugBank-known AUROC ≥{N['gateYardstickMin']}).^a^",
        headers=["External clinical endpoint", "Slice (pairs/signals)", "PharmaGNN AUROC (95% CI)", "DrugBank-known AUROC (95% CI)", "Gate status"],
        rows=[
            [f"TwoSides polypharmacy signals {c('tatonetti2012twosides')}", f"Unseen drug ({N['tsUnseenN']}/{N['tsUnseenSignals']})", f"{N['tsUnseenModel']} ({N['tsUnseenModelCi']})", f"{N['tsUnseenKnown']} ({N['tsUnseenKnownCi']})", f"Fail (vol. {N['tsUnseenVolume']})"],
            [f"openFDA FAERS 'Drug interaction' {c('openfda')}", f"Unseen drug ({N['faersIntUnseenN']}/{N['faersIntUnseenSignals']})", f"{N['faersIntUnseenModel']} ({N['faersIntUnseenModelCi']})", f"{N['faersIntUnseenKnown']} ({N['faersIntUnseenKnownCi']})", "Fail"],
            [f"openFDA FAERS fatal interaction OR {c('openfda')}", f"Unseen drug ({N['faersDeathUnseenN']}/{N['faersDeathUnseenSignals']})", f"{N['faersDeathUnseenModel']} ({N['faersDeathUnseenModelCi']})", f"{N['faersDeathUnseenKnown']} ({N['faersDeathUnseenKnownCi']})", "Fail"],
            [f"MIMIC-IV v3.1 warfarin Δln(INR) {c('johnson2023mimiciv')}", f"Partners ({N['mimicInrPartners']}/{N['mimicInrKnown']} known)", "Stopped by gate", f"{N['mimicInrYardstickAuroc']} ({N['mimicInrKnownCi']}; *P*{p_mimic})", "Fail"],
        ],
        col_widths=[1.65, 1.10, 1.35, 1.45, 0.95],
        font_size=10.0,
        footnote=f"^a^Slice lists evaluated/signal-positive pairs (warfarin partner drugs/DrugBank-known partners for MIMIC-IV, where the yardstick stopped the gate before scoring PharmaGNN; rounded archived excess values shift its bootstrap point estimate by 0.0002). CIs are {N['gateBootReps']}-replicate pair (or partner) percentile bootstraps; conservative dyadic drug-level CIs in text are ~2× wider and leave all gate verdicts unchanged, although the PharmaGNN FAERS 'Drug interaction' arm reaches the yardstick at its upper bound. AUROC: area under the receiver operating characteristic curve; CI: confidence interval; FAERS: US Food and Drug Administration Adverse Event Reporting System; INR: international normalized ratio; OR: odds ratio.",
    )

    _add_jmir_figure(
        doc,
        "fig4_external_gates_and_mimic_audit.png",
        "Figure 4.",
        f"External clinical feasibility gates and MIMIC-IV confounding. (A) All 4 endpoints fail the DrugBank-known AUROC ≥{N['gateYardstickMin']} yardstick while co-reporting volume alone reaches {N['tsUnseenVolume']} on unseen drugs. (B) In MIMIC-IV v3.1, the unweighted inpatient ADE rate rises {N['mimicAuditLabJump']}× from the 0/6 ({N['mimicAuditLabZeroAde']}%) to the 6/6 ({N['mimicAuditLabSixAde']}%) baseline laboratory-panel ordering bin, remaining essentially flat between 0/6 and 1/6 before climbing monotonically to 6/6 (both unweighted and 1/*k*-weighted series shown; all 7 bins included, none suppressed, all *n*≥{N['mimicAuditLabMinBinN']}).",
    )

    # =====================================================================
    # DISCUSSION (Current JMIR order: Principal Results, Comparison With Prior Work, Limitations, Conclusions)
    # =====================================================================
    doc.add_heading("Discussion", level=2)

    doc.add_heading("Principal Results", level=3)
    _add_formatted_paragraph(
        doc,
        f"Benchmark hygiene and scenario-matched splitting alter conclusions about molecular graph learning for DDI prediction. On uniform-negative TDC DrugBank, stereo-insensitive structural twins, label conflicts, and degree imbalance create a dual illusion: Scenario 1 random-split AUROC ({N['gnnRandMean']}) looks near-perfect despite a {N['degAurocRand']} degree-only shortcut, while Scenario 2 cold-start and Scenario 3 scaffold comparisons make a 2D GNN look statistically indistinguishable from ECFP4+XGBoost. Stereo-insensitive structure keying and degree-matched negative sampling reverse that second finding: circular fingerprints drop roughly twice as sharply as graph message passing, unmasking a significant {N['skWelchColdDiff']}–{N['ssWelchXgbDiff']} AUROC gain (*P*≤.006 across seeds) for PharmaGNN over ECFP4+XGBoost on unseen drugs and unseen Bemis-Murcko scaffolds. Because PharmaGNN parses raw SMILES without external knowledge-graph lookup, that edge over circular fingerprints applies directly to uncataloged compounds, persists on the {N['rbTestRows']} ring-bearing scaffold pairs ({N['rbXgbDiff']}), and reproduces across {N['scafCvFolds']}-fold scaffold cross-validation ({N['scafCvDiff']}, 95% CI {N['scafCvDiffCi']}, *P*{N['scafCvP']}), including when ring-free molecules are dropped entirely. At the same time, the scope of this advantage is sharply bounded: PharmaGNN's scaffold margins over SSI-DDI and GMPNN-CS disappear once ring-free pairs are excluded, and 2-way dyadic cluster bootstraps resampling whole Murcko scaffold series or whole cold-start drugs widen every inductive interval across 0. Across clean splits, ensembling GNN and fingerprint predictions (50/50 blend) and bagging 3 cold-start seeds deliver larger practical discrimination and calibration gains (halving expected calibration error from {N['seedFortyTwoRawEce']} to {N['bagThreeEce']}) than swapping among compact 2D substructure GNN variants.",
    )
    _add_formatted_paragraph(
        doc,
        f"Three deployment and translational findings accompany the benchmark results. First, compact 2D message passing meets real-time single-thread CPU constraints directly from raw SMILES: FP32 ONNX graph inference runs in {N['latPFiveMs']} ms p95 ({N['latEtoEPFiveMs']} ms end-to-end), and dynamic INT8 quantization compresses the model to {N['intEightSizeKiB']} KiB at a maximum full-fold test AUROC drift of {N['intEightDriftMax']}. Second, dual-axis explainability verification demonstrates that internal perturbation faithfulness (beating random atom masking in {N['delBeatCold']}%–{N['delBeatScaf']}% of molecules) does not imply alignment with CYP450 structural alerts—which stayed at or below chance across all splits, inside the pharmacokinetic mechanism stratum, and on the structure-keyed checkpoint. Third, all 4 pre-specified external clinical gates failed at the binary DrugBank ceiling (DrugBank-known AUROC ≤{N['tsUnseenKnown']}), and prototype MIMIC-IV fusion exposed 4 concrete EHR modeling pitfalls that invalidate naive clinical DDI pipelines.",
    )

    doc.add_heading("Comparison With Prior Work", level=3)
    _add_formatted_paragraph(
        doc,
        f"Prior molecular-graph DDI models—including CASTER {c('huang2020caster')}, MHCADDI {c('deac2019mhcaddi')}, SSI-DDI {c('nyamabo2021ssiddi')}, GMPNN-CS {c('nyamabo2022gmpnncs')}, SA-DDI {c('yang2022saddi')}, DrugDAGT {c('chen2024drugdagt')}, and SAGAN {c('zhang2025sagan')} (the peer-reviewed models are positioned side by side in Multimedia Appendix 2, Table S1)—demonstrated that decomposing molecules into interacting substructures outperforms whole-graph pooling under inductive S1/S2 splits. PharmaGNN occupies the compact end of this design space ({N['paramCount']} parameters, 3 GATv2 layers, soft pooling into 4 pharmacophore tokens, bi-directional cross-attention, and bitwise-commutative pair fusion) and removes relation-specific parameter overhead. Retraining SSI-DDI and GMPNN-CS under identical 24-dimensional atom descriptors, exact commutativity, and matched training budgets (verified on a shared Tesla T4) clarifies what prior literature tables obscured: on clean cold-start drugs and ring-bearing scaffolds, PharmaGNN, SSI-DDI, and GMPNN-CS perform within 0.02 AUROC of one another (all pairwise Welch *P*≥.08), whereas all 3 consistently beat symmetric ECFP4+XGBoost. Architectural nuance among 2D substructure GNNs therefore explains less variance than dataset hygiene, split construction, and GNN-fingerprint complementarity.",
    )
    _add_formatted_paragraph(
        doc,
        f"A second line of work integrates biomedical knowledge graphs or 3D conformers—Decagon {c('zitnik2018decagon')}, KGNN {c('lin2020kgnn')}, SumGNN {c('yu2021sumgnn')}, EmerGNN {c('zhang2023emergnn')}, MRCGNN {c('xiong2023mrcgnn')}, DMFDDI {c('gan2023dmfddi')}, TIGER {c('su2024tiger')}, and 3DGT-DDI {c('he20223dgtddi')} (Multimedia Appendix 2, Table S1). Knowledge-graph encoders capture target, pathway, and side-effect neighborhoods for cataloged medicines, and EmerGNN showed strong gains for emerging drugs linked into biomedical networks {c('zhang2023emergnn')}. That design carries a structural deployment cost: every queried compound must first be mapped to curated knowledge-graph nodes or 3D conformers. PharmaGNN intentionally trades external relational context for zero-dependency raw SMILES ingestion and sub-millisecond single-thread CPU ONNX inference, targeting early chemical screening and offline edge environments where neither curated knowledge graphs nor GPUs are available.",
    )
    _add_formatted_paragraph(
        doc,
        f"Methodologically, our audit extends recent distribution-shift benchmarks—most notably EmerGNN {c('zhang2023emergnn')} and DDI-Ben {c('shen2025ddiben')}—which established that random splits of DrugBank {c('wishart2018drugbank')} conflate chemical generalization with transductive memorization. Looking inside the widely used TDC DrugBank DDI benchmark {c('huang2021tdc')}, we show that 2D stereo-insensitive collapse ({N['dsStereoTwinGroups']} twin groups, {N['dsStereoDupPairs']} duplicate pairs, {N['dsStereoContraPairs']} conflicting labels) and uniform-negative degree shortcuts do not merely inflate random splits: they actively mask the GNN advantage over circular fingerprints on inductive splits. We further show 2 evaluation pitfalls rarely audited in prior DDI benchmarks: first, standard Bemis-Murcko hashing assigns every ring-free drug to 1 empty-scaffold key, concentrating {N['scafAcyclicTestPct']}% of test pairs into ring-free transfer unless evaluated via ring-only slices or stratified K-fold scaffold cross-validation; second, seed-level Welch tests hold the test partition fixed and yield narrow intervals that widen across 0 under 2-way dyadic resampling of whole drugs or chemical series.",
    )
    _add_formatted_paragraph(
        doc,
        f"Finally, our negative explainability and clinical-transfer findings qualify claims made across both molecular XAI and clinical DDI prediction. Prior substructure DDI studies (CASTER, SSI-DDI, GMPNN-CS, SA-DDI, DrugDAGT, and SAGAN) illustrated interpretability mainly through qualitative atom or substructure overlays without testing perturbation faithfulness against curated medicinal-chemistry alerts {c('brenk2008alerts')}. Showing that deletion-faithful saliency can still under-weight CYP450 motifs—even within pharmacokinetic templates—establishes that internal faithfulness and pharmacological validity must be verified separately. On the clinical side, whereas earlier graph studies evaluated directly on TwoSides {c('zitnik2018decagon', 'tatonetti2012twosides')} without auditing co-reporting volume shortcuts ({N['tsAllVolume']} AUROC overall; {N['tsUnseenVolume']} on unseen drugs), our 4 external gates prove that binary DrugBank membership itself cannot rank clinical events in TwoSides, FAERS, or MIMIC-IV warfarin INR. This mirrors clinical artificial intelligence systematic reviews documenting high internal AUROC alongside external-generalization and risk-of-bias failures {c('hansun2025tb')}. Naive EHR fusion does not rescue that gap: discharge-ICD circularity, {N['mimicAuditStageOneOverlapPct']}% Stage 1-to-MIMIC pair overlap, lab-ordering acuity confounding that inverts leave-one-feature-out attributions, and commutative fusion on directional templates all silently corrupt clinical evaluation unless blocked by automated regression guards such as the {N['testSuiteCount']}-test suite released with this study {c('pharmagnnrepo')}.",
    )

    doc.add_heading("Limitations", level=3)
    _add_formatted_paragraph(
        doc,
        f"Seven limitations bound this study. First, all evaluated GNNs use 2D topological graphs without 3D conformers or stereochemical edge descriptors, collapsing chiral enantiomers. Second, our unified PyTorch re-implementations of SSI-DDI and GMPNN-CS share {N['nAtomFeatures']}-dimensional atom descriptors, exact commutativity, and PharmaGNN's training configuration (batch 256, learning rate 10⁻³, patience 10, 60-epoch cap across {N['ssScafSeeds']} seeds), making GNN-versus-GNN margins conditional on 1 shared configuration rather than per-architecture tuning; ECFP4+XGBoost likewise ran at untuned defaults (300 trees, depth 6, learning rate 0.1, fixed fingerprint radius/length), and we performed no component ablation within PharmaGNN (4-head GATv2, soft pooling, cross-attention) against a mean-pooled GATv2 control. Third, the curated clinical rule evaluation covers {N['curatedRuleCount']} outpatient pairs rather than a full hospital formulary.",
    )
    _add_formatted_paragraph(
        doc,
        f"Fourth, because all 4 external clinical gates failed at the binary DrugBank ceiling, PharmaGNN is strictly a pre-clinical screening and methodological evaluation framework, not an autonomous prescribing tool. Fifth, served MIMIC-IV risk bands use the validation median and 90th percentile of 1 selected seed (Medium ≥{N['mimicBandMediumServed']}, High ≥{N['mimicBandHighServed']}) rather than a seed-averaged operating point: across {N['mimicBandSeeds']} FiLM-gated seeds those quantiles span {N['mimicBandMediumRange']} (mean {N['mimicBandMediumMean']}, SD {N['mimicBandMediumSd']}) and {N['mimicBandHighRange']} (mean {N['mimicBandHighMean']}, SD {N['mimicBandHighSd']}), placing the deployed seed at the least alarming upper bound so re-seeding would shift borderline patients upward. Sixth, RDKit assigns an empty Murcko scaffold to every ring-free molecule, collapsing {N['scafAcyclicDrugs']}/{N['scafUniqueDrugs']} drugs ({N['scafAcyclicDrugPct']}%) into 1 test-fold key that enters {N['scafAcyclicTestRows']}/{N['skTestScaf']} scaffold test pairs ({N['scafAcyclicTestPct']}%; {N['scafAcyclicBothRows']} [{N['scafAcyclicBothPct']}%] ring-free on both sides) and zero training pairs. Single-partition scaffold AUROC thus reflects ring-free transfer alongside unseen ring systems; on ring-bearing pairs PharmaGNN retains its lead over fingerprints but ties SSI-DDI and GMPNN-CS, and dyadic scaffold bootstraps cross 0 for all 3 baselines. While {N['scafCvFolds']}-fold scaffold cross-validation reproduces the fingerprint gain under both ringless protocols, overlapping training chemistry understates cross-fold variance, and GNN-versus-GNN rankings remain single-partition. Seventh, all splits are synthetically balanced 1:1, so area under the precision-recall curve (AUPRC) referenced to 0.50 overstates precision under real low-prevalence co-prescribing, and unlabeled negatives include undocumented true interactions (positive-unlabeled regime), making absolute AUROC and shortcut estimates conditional on an imperfect negative class.",
    )

    doc.add_heading("Conclusions", level=3)
    _add_formatted_paragraph(
        doc,
        f"Scenario-matched evaluation separates true chemical generalization from topological shortcuts in molecular DDI prediction. Eliminating stereo-insensitive duplicates, label conflicts, and hub-degree bias in TDC DrugBank unmasks a significant inductive edge for compact 2D substructure GNNs over circular fingerprints across unseen drugs and repeated scaffold folds—though not under drug-level or chemical-series cluster resampling—while enabling direct raw SMILES FP32 ONNX inference on 1 CPU thread ({N['latPFiveMs']} ms p95 graph; {N['latEtoEPFiveMs']} ms end-to-end) and {N['intEightSizeKiB']} KiB INT8 compression. Concurrently, negative CYP450 SMARTS enrichment, uniform failure of 4 external clinical gates, and 4 EHR fusion pitfalls define concrete verification prerequisites before translating in-silico DDI models into clinical decision support.",
    )

    # =====================================================================
    # JMIR BACK MATTER DECLARATIONS (Separate Heading 3 sections in current JMIR order)
    # =====================================================================
    doc.add_heading("Acknowledgments", level=3)
    _add_formatted_paragraph(
        doc,
        f"The authors gratefully acknowledge the Department of Informatics, Universitas Multimedia Nusantara, Tangerang, Indonesia, for institutional academic support, research facilitation, and supervision throughout this work, and thank the PhysioNet team for maintaining credentialed access to MIMIC-IV v3.1 {c('goldberger2000physionet')}.",
    )

    doc.add_heading("Funding", level=3)
    _add_formatted_paragraph(
        doc,
        "This work was supported by institutional academic resources from Universitas "
        "Multimedia Nusantara, Tangerang, Indonesia, which will also cover the "
        "article processing fee for this publication. No external grant number applies.",
    )

    doc.add_heading("Data Availability", level=3)
    _add_formatted_paragraph(
        doc,
        f"Public chemical and pharmacovigilance datasets analyzed during this study are openly available through Therapeutics Data Commons {c('huang2021tdc')}, DrugBank {c('wishart2018drugbank')}, TwoSides {c('tatonetti2012twosides')}, and openFDA FAERS {c('openfda')}. Electronic health record analyses used MIMIC-IV v3.1 {c('johnson2024mimicivphysionet')} under credentialed PhysioNet access; per the PhysioNet Data Use Agreement, row-level patient records cannot be redistributed and only aggregate statistics with small-cell suppression (*n*<11) are reported. All original source code, structure-keyed dataset rebuild scripts, head-to-head GNN baseline runners, ONNX export benchmarks, figure generation scripts, and {N['testSuiteCount']} automated regression tests are openly available under the MIT License in the project GitHub repository {c('pharmagnnrepo')}. Third-party dataset licensing and provenance are documented in data/THIRD_PARTY_DATA.md; restricted third-party reference tables whose terms prohibit public redistribution (such as the AZCERT CredibleMeds QTdrugs list) are not redistributed in the repository and must be supplied locally after individual upstream registration. A hosted demonstration {c('pharmagnndemo')} replays the stage 1 molecular scores for every ordered pair of a 20-drug catalog, together with the checksums of the checkpoint and ONNX export that produced them, and runs the MIMIC-IV patient-context fusion head and the 2-to-5 drug regimen screen live on top of those replayed scores; scoring arbitrary SMILES strings and the full 1726-drug catalog require the local inference service in the repository.",
    )

    doc.add_heading("Authors' Contributions", level=3)
    _add_formatted_paragraph(
        doc,
        "AA conceived the study, designed experiments, and drafted the manuscript. ARS performed data curation, software validation, and visualization. KVWS developed the GNN/ONNX codebase, conducted the statistical and EHR evaluations, and revised the manuscript. VAZ curated clinical pharmacological references and validated external gates. DA supervised the research, reviewed methodology, and edited the final manuscript. All authors read and approved the final manuscript.",
    )

    doc.add_heading("Use of Generative Artificial Intelligence", level=3)
    _add_formatted_paragraph(
        doc,
        "During the preparation of this manuscript and supporting codebase, the authors used generative artificial intelligence coding and writing assistants—Claude (Opus 5 via Claude Code 2.1, from Anthropic, 2026), Gemini (Gemini 4 via Google Antigravity 1.6, from Google, 2026), and ChatGPT (GPT-5, from OpenAI, 2026)—strictly for English language polishing, document formatting, and code refactoring and unit-test scaffolding. No generative artificial intelligence tool was used to fabricate experimental data, model training runs, statistical analyses, or scientific conclusions; all analyses and assertions were executed, audited, and verified by the authors, who take full responsibility for the content of this publication. Complete prompt and session records for manuscript editing and code refactoring are retained on file by the authors and will be provided to editors or peer reviewers upon request.",
    )

    doc.add_heading("Conflicts of Interest", level=3)
    _add_formatted_paragraph(doc, "None declared.")

    doc.add_heading("Abbreviations", level=3)
    abbreviations = [
        ("ADE", "adverse drug event"),
        ("AST", "aspartate aminotransferase"),
        ("AUPRC", "area under the precision-recall curve"),
        ("AUROC", "area under the receiver operating characteristic curve"),
        ("CYP450", "cytochrome P450"),
        ("DDI", "drug-drug interaction"),
        ("ECFP4", "extended-connectivity fingerprint of diameter 4"),
        ("eGFR", "estimated glomerular filtration rate"),
        ("EHR", "electronic health record"),
        ("FAERS", "US Food and Drug Administration Adverse Event Reporting System"),
        ("FiLM", "Feature-wise Linear Modulation"),
        ("FP32", "32-bit floating-point"),
        ("GATv2", "Graph Attention Network v2"),
        ("GNN", "graph neural network"),
        ("ICD", "International Classification of Diseases"),
        ("INR", "international normalized ratio"),
        ("INT8", "8-bit integer"),
        ("MIMIC-IV", "Medical Information Mart for Intensive Care IV"),
        ("MLP", "multilayer perceptron"),
        ("ONNX", "Open Neural Network Exchange"),
        ("OR", "odds ratio"),
        ("SMARTS", "SMILES Arbitrary Target Specification"),
        ("SMILES", "Simplified Molecular-Input Line-Entry System"),
        ("TDC", "Therapeutics Data Commons"),
        ("XAI", "explainable artificial intelligence"),
    ]
    for abbr, full in abbreviations:
        _add_formatted_paragraph(doc, f"{abbr}: {full}", space_after=1.5, font_size=10.0)

    # =====================================================================
    # REFERENCES (JMIR/NLM numbered style: 1., 2., ... plain numbers, no italics)
    # =====================================================================
    doc.add_heading("References", level=2)
    for idx, key in enumerate(ct.order, 1):
        ref_text = format_ama_reference(key, bib[key])
        p = _add_formatted_paragraph(doc, ref_text, plain_prefix=f"{idx}. ", space_after=2.5, font_size=9.5)
        p.paragraph_format.left_indent = Inches(0.30)
        p.paragraph_format.first_line_indent = Inches(-0.30)
        p.paragraph_format.line_spacing = 1.12

    doc.save(OUT_DOCX)
    return OUT_DOCX, abs_word_count, len(ct.order)


if __name__ == "__main__":
    out, abs_words, n_refs = build_manuscript()
    print(f"Wrote {out} | Abstract words: {abs_words} (JMIR limit <=450) | References: {n_refs}")
