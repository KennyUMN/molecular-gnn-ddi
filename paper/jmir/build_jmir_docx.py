"""Build the JMIR Bioinformatics and Biotechnology Original Paper (.docx).

Reads numeric macros directly from ``paper/jmir/numbers.tex``, verified split
summary counts from ``runs_kaggle/``, and verified citations from
``paper/jmir/references.bib`` so every number and DOI stays in sync with the
audited repository artifacts. Follows the official JMIR Word template
(``InstructionsForAuthorsOfJMIR.docx``) and AMA Manual of Style (11th ed.):
built-in Heading 1/2/3/4 styles, continuous line numbering, structured
abstract (<=450 words), Ethical Considerations subsection in Methods, inline
portrait tables with true XML superscript footnotes, 300-DPI figures, Discussion
subsections in JMIR template order (Principal Results, Limitations, Comparison
With Prior Work, Conclusions), separated Back Matter Heading 3 declarations
(Acknowledgments, Funding, Conflicts of Interest, Data Availability, Authors'
Contributions, Abbreviations, Use of Generative Artificial Intelligence), and
JMIR/NLM RefCheck numbered references (sentence-case titles, NLM journal
abbreviations without periods, plain numbering, and ``doi:`` / ``URL:`` tags).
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
            f"{prefix}Diff": f"{test['diff']:+.4f}",
            f"{prefix}T": f"{test['t']:.3f}",
            f"{prefix}Df": f"{test['df']:.2f}",
            f"{prefix}P": str(test["p_raw"]),
        }

    fmt = lambda v: f"{int(v):,}"
    ring_bearing = acyclic["ring_bearing_only"]
    rb_model = lambda name: ring_bearing["models"][name]["ring_bearing_auroc"]
    rb_diff = lambda name: ring_bearing["pharmagnn_minus_baseline"][name]["ring_bearing_only"]
    boot = lambda name, scheme: cluster_boot["pharmagnn_minus_baseline"][name][scheme]
    cs_boot = lambda name, scheme: coldstart_boot["contrasts"][name][scheme]
    mech = lambda split, stratum: alerts[split]["by_mechanism"][stratum]
    cov = lambda name: f"{100 * mm_stats['patient_feature_coverage'][name]:.1f}"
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
        loc = f"In: {book}; {year}"
        if vol:
            loc += f";{vol}"
        if pages:
            loc += f":{pages}"
        loc += "."
        if note and not doi:
            loc += f" {note}."
        if url:
            loc += f" URL: {url}"
        out = f"{authors} {title_punct} {loc}"
    elif etype == "incollection":
        book = _clean_bib_value(entry.get("booktitle", ""))
        pub = _clean_bib_value(entry.get("publisher", ""))
        pages = _clean_bib_value(entry.get("pages", "")).replace("–", "-")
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
    font_size: float = 8.5,
) -> None:
    # JMIR rule: table caption ABOVE table in sentence case (true XML superscript footnotes)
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
        _set_cell_shading(cell, HEADER_FILL)
        _set_cell_margins(cell, top=65, bottom=65, left=55, right=55)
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
            if is_last:
                _set_cell_shading(cell, HEADER_FILL)
            elif r_idx % 2 == 1:
                _set_cell_shading(cell, STRIPE_FILL)
            _set_cell_margins(cell, top=48, bottom=48, left=55, right=55)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            _append_rich_runs(p, val, font_size=font_size, base_bold=is_last)

    if footnote:
        fn = _add_formatted_paragraph(doc, footnote, space_after=8, font_size=8.5, color=MUTED_RGB)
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

    # --- Structured Abstract (JMIR mandatory 5-part format, <= 450 words) ---
    doc.add_heading("Abstract", level=2)
    abstract_parts = [
        (
            "Background: ",
            "Graph neural networks (GNNs) frequently report areas under the receiver operating characteristic curve (AUROC) above 0.96 on drug-drug interaction (DDI) benchmarks, yet their generalization to new chemistry, explainability reliability, and clinical transfer remain insufficiently evaluated.",
        ),
        (
            "Objective: ",
            f"We aimed to build and evaluate PharmaGNN, a compact ({N['paramCount']}-parameter) 2D Graph Attention Network v2 predicting interactions directly from Simplified Molecular-Input Line-Entry System (SMILES) strings, across dataset integrity, 3 deployment scenarios, two-axis explainability verification, edge Open Neural Network Exchange (ONNX) execution, and external clinical gates.",
        ),
        (
            "Methods: ",
            f"We verified the Therapeutics Data Commons (TDC) DrugBank DDI benchmark ({N['dsTotalPairs']} pairs; {N['dsUniqueDrugs']} accessions) via stereo-insensitive canonical SMILES, rebuilt a zero-defect degree-matched table ({N['skRowsOut']} pairs), and benchmarked 5-seed PharmaGNN against symmetric extended-connectivity fingerprint (ECFP4)+XGBoost, degree-only controls, and {N['skSsiSeeds']}-seed SSI-DDI and GMPNN-CS across 3 scenarios: random pair splits, twin-merged cold-start splits (unseen drugs), and Bemis-Murcko scaffold splits (unseen ring families). We evaluated atom attributions via deletion fidelity and cytochrome P450 (CYP450) structural alert (SMILES Arbitrary Target Specification [SMARTS]) enrichment, profiled single-thread 32-bit floating-point (FP32) ONNX latency across {N['latSampleN']} pairs, and tested 4 external clinical gates (TwoSides, openFDA Adverse Event Reporting System, and MIMIC-IV v3.1 warfarin international normalized ratio) plus an electronic health record (EHR) fusion evaluation.",
        ),
        (
            "Results: ",
            f"Verification uncovered {N['dsStereoTwinGroups']} twin groups, {N['dsStereoSelfPairs']} self-pairs, {N['dsStereoDupPairs']} duplicate pairs, and {N['dsStereoContraPairs']} conflicting labels. Degree-matched reconstruction dropped the degree-only shortcut from {N['marginDegOrig']} to {N['marginDegSk']} AUROC, expanded PharmaGNN's validation chemical margin {N['marginExpansion']}×, and unmasked a significant GNN gain over ECFP4+XGBoost on cold-start drugs ({N['skGnnColdMean']} vs {N['skXgbColdMean']}; Welch *t*~{df_cold}~={N['skWelchColdT']}, *P*{p_cold}) and unseen scaffolds ({N['ssGnnScafMean']} vs {N['skXgbScafMean']}; *t*~{df_ss_xgb}~={N['ssWelchXgbT']}, *P*{p_ss_xgb}). On that {N['ssScafTestRows']}-pair scaffold set PharmaGNN also beat GMPNN-CS ({N['ssWelchGmpnnDiff']} AUROC; *t*~{df_ss_gmpnn}~={N['ssWelchGmpnnT']}, *P*{p_ss_gmpnn}) and SSI-DDI ({N['ssWelchSsiDiff']}; *t*~{df_ss_ssi}~={N['ssWelchSsiT']}, *P*{p_ss_ssi}); however, both GNN-versus-GNN margins vanished on the {N['rbTestRows']} ring-bearing test pairs ({N['rbGmpnnDiff']}, *P*{p_rb_gmpnn}; {N['rbSsiDiff']}, *P*{p_rb_ssi}), where the ECFP4+XGBoost margin widened ({N['rbXgbDiff']}), and cluster bootstraps over whole scaffold series or whole cold-start drugs widened every interval to include 0; a {N['scafCvFolds']}-fold scaffold cross-validation nonetheless reproduced the fingerprint margin ({N['scafCvDiff']} AUROC, *P*{N['scafCvP']}). Atom attributions passed deletion fidelity (beating random masking in {N['delBeatCold']}%–{N['delBeatScaf']}% of molecules) yet failed CYP450 SMARTS enrichment (lift {N['smartsLiftCold']} to {N['smartsLiftRand']}). FP32 ONNX inference ran in {N['latPFiveMs']} ms p95 ({N['latEtoEPFiveMs']} ms end-to-end), and 8-bit integer (INT8) quantization compressed the graph to {N['intEightSizeKiB']} KiB at a maximum test AUROC drift of {N['intEightDriftMax']}. All 4 external clinical gates failed (DrugBank-known AUROC ≤{N['tsUnseenKnown']}); EHR fusion showed discharge-code circularity, {N['mimicAuditStageOneOverlapPct']}% cross-stage leakage, and directional-type symmetry violations.",
        ),
        (
            "Conclusions: ",
            "Dataset hygiene reverses inductive conclusions in molecular DDI prediction, exposing a generalization gain of compact 2D substructure GNNs over circular fingerprints that survives seed resampling and repeated scaffold folds but neither drug-level nor chemical-series resampling. Deletion-faithful saliency does not guarantee biochemical motif alignment, and binary DrugBank lookup cannot replace patient-calibrated clinical validation.",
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
        f"Recent distribution-shift benchmarks, including EmerGNN {c('zhang2023emergnn')} and DDI-Ben {c('shen2025ddiben')}, show that random pair splits conflate chemical learning with transductive node memorization. Four methodological gaps still limit how researchers interpret and deploy these models (Table 1). First, drug-disjoint splits can leak identical 2D molecular graphs when distinct DrugBank accessions differ only in stereochemistry or salt notation, and uniform negative sampling lets both GNNs and fingerprint trees exploit hub-degree shortcuts. Second, single-seed evaluation hides initialization variance across deployment scenarios, leaving unclear which split matches real screening tasks (catalog missing-link completion vs novel drug inputs vs new chemical scaffolds) and whether GNNs beat simpler Morgan fingerprint {c('rogers2010ecfp')} tree ensembles {c('chen2016xgboost')} once data defects are removed. Third, post-hoc saliency heatmaps are often shown qualitatively without separating internal model faithfulness (perturbation deletion fidelity) from pharmacological validity (alignment with cytochrome P450 [CYP450] reactive or inhibitory motifs, in the structural-alert tradition {c('brenk2008alerts')}). Fourth, binary in-silico DDI models are rarely tested against pre-specified external clinical feasibility gates in pharmacovigilance and electronic health record (EHR) cohorts, and multimodal EHR extensions are rarely evaluated for discharge-billing circularity or clinician test-ordering bias.",
    )

    _add_formatted_paragraph(
        doc,
        f"To address these gaps, we developed and evaluated *PharmaGNN*, a lightweight ({N['paramCount']}-parameter) 2D Graph Attention Network v2 (GATv2) {c('brody2022gatv2')} model with soft substructure pooling, bi-directional cross-attention, and bitwise-commutative pair fusion. Because PharmaGNN parses arbitrary Simplified Molecular-Input Line-Entry System (SMILES) strings directly into 2D molecular graphs without requiring DrugBank accessions or biomedical knowledge-graph nodes, it supports on-the-fly prediction for both cataloged medicines and uncataloged novel compounds in sub-millisecond Open Neural Network Exchange (ONNX) {c('onnxruntime')} graph inference at the edge. We evaluated the full prediction pipeline across 5 axes: (1) chemical-identity verification and structure-keyed, degree-matched dataset reconstruction; (2) multi-seed head-to-head benchmarking against SSI-DDI, GMPNN-CS, symmetric ECFP4+XGBoost, and degree-only controls across 3 explicitly defined real-world evaluation scenarios; (3) two-axis explainability verification; (4) FP32 and INT8 ONNX edge profiling directly from raw SMILES input; and (5) 4 pre-specified external clinical feasibility gates (TwoSides {c('tatonetti2012twosides')}, openFDA Adverse Event Reporting System [FAERS] {c('openfda')}, and Medical Information Mart for Intensive Care IV [MIMIC-IV] v3.1 {c('johnson2023mimiciv', 'johnson2024mimicivphysionet')}) plus an error analysis of multimodal EHR fusion.",
    )

    _add_jmir_table(
        doc,
        caption="Table 1. Research gap and methodological positioning of PharmaGNN against peer-reviewed drug-drug interaction models and benchmarks (2018–2025).^a^",
        headers=["Method or study", "Year", "Input modality", "Hardest split", "Multi-seed", "Non-GNN ctrl", "XAI eval.", "Ext. EHR/FAERS"],
        rows=[
            [f"Decagon {c('zitnik2018decagon')}", "2018", "PPI + DDI graph", "Random / edge", "No", "Yes", "No", "TwoSides"],
            [f"CASTER {c('huang2020caster')}", "2020", "SMILES substruct.", "Random / unseen", "No", "Yes", "Qual.", "No"],
            [f"KGNN {c('lin2020kgnn')}", "2020", "Knowledge graph", "Random", "No", "Yes", "No", "No"],
            [f"SSI-DDI {c('nyamabo2021ssiddi')}", "2021", "2D mol. graph", "Inductive S1/S2", "No", "No", "Qual.", "No"],
            [f"SumGNN {c('yu2021sumgnn')}", "2021", "Biomedical KG", "Random / inductive", "No", "Yes", "Qual.", "No"],
            [f"GMPNN-CS {c('nyamabo2022gmpnncs')}", "2022", "2D mol. graph", "Inductive S1/S2", "No", "No", "Qual.", "No"],
            [f"SA-DDI {c('yang2022saddi')}", "2022", "2D mol. graph", "Inductive S1/S2", "No", "No", "Qual.", "No"],
            [f"3DGT-DDI {c('he20223dgtddi')}", "2022", "3D graph + text", "Random", "No", "No", "No", "No"],
            [f"EmerGNN {c('zhang2023emergnn')}", "2023", "Biomedical KG", "Emerging S1/S2", "Yes", "Yes", "Qual.", "No"],
            [f"MRCGNN {c('xiong2023mrcgnn')}", "2023", "2D graph + DDI", "Random / cold", "No", "Yes", "No", "No"],
            [f"DMFDDI {c('gan2023dmfddi')}", "2023", "Multimodal drug", "Random / cold", "No", "Yes", "No", "No"],
            [f"TIGER {c('su2024tiger')}", "2024", "2D graph + KG", "Random / inductive", "No", "Yes", "Qual.", "No"],
            [f"DrugDAGT {c('chen2024drugdagt')}", "2024", "2D graph + contr.", "Random / cold", "No", "Yes", "Qual.", "No"],
            [f"SAGAN {c('zhang2025sagan')}", "2025", "2D mol. graph", "Domain-shift cold", "No", "Yes", "Qual.", "No"],
            [f"DDI-Ben {c('shen2025ddiben')}", "2025", "Benchmark suite", "Structural / temp.", "Yes", "Yes", "No", "No"],
            ["PharmaGNN (this work)", "2026", "Raw SMILES → 2D", "Struct.-keyed cold & scaf.", "5 seeds + H2H", "ECFP4+XGB", "Del. + SMARTS", "4 pre-spec. gates"],
        ],
        col_widths=[1.22, 0.42, 0.96, 1.15, 0.65, 0.68, 0.68, 0.74],
        bold_last_row=True,
        footnote="^a^Direct leaderboard numbers are not comparable across differing label spaces and splits; columns compare evaluation rigor. Ctrl: control; Del.: deletion fidelity; EHR: electronic health record; Eval.: evaluation; Ext.: external; FAERS: FDA Adverse Event Reporting System; GNN: graph neural network; H2H: head-to-head; KG: knowledge graph; PPI: protein-protein interaction; Qual.: qualitative only; SMILES: Simplified Molecular-Input Line-Entry System; XAI: explainable artificial intelligence.",
        font_size=8.5,
    )

    # =====================================================================
    # METHODS
    # =====================================================================
    doc.add_heading("Methods", level=2)

    doc.add_heading("Dataset Integrity Verification and Structure-Keyed Reconstruction", level=3)
    _add_formatted_paragraph(
        doc,
        f"All primary experiments used the Therapeutics Data Commons (TDC) DrugBank DDI corpus {c('huang2021tdc')} ({N['dsTotalPairs']} balanced pairs: {N['dsPosPairs']} positive and {N['dsNegPairs']} negative; {N['dsUniqueDrugs']} DrugBank accessions; {N['negRatio']} uniform negative sampling). RDKit {c('rdkit')} parsed every molecule; {N['dsUnparsableRows']} rows with unparsable SMILES strings were dropped ({N['dsUsablePairs']} usable rows). We computed stereo-insensitive canonical SMILES (RDKit canonicalization with isomeric output disabled) for every accession to detect 2D structural twin groups, structural self-pairs, duplicate unordered structure pairs, and contradictory label pairs.",
    )
    _add_formatted_paragraph(
        doc,
        f"To build the zero-defect benchmark ({N['skRowsOut']} pairs), we deduplicated positive pairs by unordered canonical 2D structure key after removing {N['skDroppedSelf']} positive self-pairs, {N['skDroppedDup']} duplicate positive edges, and {N['skDroppedUnparsable']} unparsable endpoints, leaving {N['skPosOut']} unique positive edges across {N['dsDistinctStereoInsensStructs']} unique 2D chemical graphs. We then sampled an equal number of negative edges ({N['skNegOut']}) without replacement from non-positive structure pairs with probability proportional to the product of endpoint positive degrees (degree-matched negative sampling). This reconstruction guarantees zero self-pairs, zero duplicates, and zero label contradictions.",
    )

    _add_formatted_paragraph(
        doc,
        "Two dataset builds consequently coexist in this study, and we map each to the results it supports. The structure-keyed zero-defect rebuild described above drives the dataset integrity audit and the full multi-seed, 3-scenario head-to-head generalization comparison (Tables 2-4). The earlier twin-clean TDC build, which merges structural twins only when forming the cold-start split and otherwise keys drugs by DrugBank accession rather than by stereo-insensitive 2D structure, so that uniform negative sampling, duplicate unordered pairs, and contradictory labels remain in the table itself, drives the checkpoints behind the calibration and fingerprint-complementarity analyses, the explainability verification (Table 5), the external clinical feasibility gates (Table 7), and the exported edge ONNX artifact (Figure 3), because those checkpoints are the binaries the prototype API actually serves. Absolute AUROC values are therefore not comparable between the 2 groups of analyses; every model-versus-model claim we report is made within a single build on a single shared deterministic test partition; and both conclusions that rest on twin-clean checkpoints, namely fingerprint complementarity and the attribution-versus-motif dissociation, are rescored on the structure-keyed scaffold fold and reported next to their twin-clean counterparts.",
    )

    doc.add_heading("Three-Scenario Evaluation and Splitting Protocols", level=3)
    _add_formatted_paragraph(
        doc,
        f"A single accuracy score cannot represent every pharmacological screening setting because model performance depends on whether the queried drugs appeared during training. We therefore partitioned every dataset table {N['splitRatio']} (train/validation/test) via deterministic MD5 hashing modulo 10 (buckets 0–7 assigned to train, bucket 8 to validation, and bucket 9 to test) across 3 progressively stricter evaluation scenarios, each matching a distinct real-world use case (Table 2). Two canonical clinical hold-out pairs (warfarin + aspirin and simvastatin + amiodarone), matched by DrugBank accession and canonical SMILES, were protected from training in every scenario.",
    )
    for heading_title, desc in (
        (
            "Scenario 1: Random Pair Split (Transductive Missing-Link Completion Among Cataloged Drugs)",
            f"Each unordered drug pair (Drug A, Drug B) is hashed directly into train (80%), validation (10%), or test (10%), yielding {N['nTrainRandom']} train / {N['nValRandom']} validation / {N['nTestRandom']} test pairs on TDC and {N['skTrainRand']} / {N['skValRand']} / {N['skTestRand']} on the structure-keyed table (zero straddling edges dropped; both clinical hold-out pairs placed in test). Because partitioning operates at the pair level, individual drugs appear across all 3 splits (1,705 of {N['dsUniqueDrugs']} TDC drugs appear in random training). *Intended use case:* this scenario fits missing-link completion among already-approved, cataloged medicines whose individual interaction profiles exist in DrugBank. It cannot measure generalization to new molecules because hub-degree popularity alone reaches {N['degAurocRand']} AUROC on TDC.",
        ),
        (
            "Scenario 2: Twin-Merged Cold-Start Split (Inductive S2 Screening for New Drugs and Novel SMILES Inputs)",
            f"First, stereo-insensitive 2D structural twins are merged into equivalence classes so chiral or salt variants of the same 2D graph never cross split boundaries. Individual drugs (rather than pairs) are then hashed 80/10/10 into disjoint train, validation, and test drug sets (1,366 train, 151 validation, and 161 test unique 2D structures on the structure-keyed table; these counts are hash assignments, and once straddling pairs are discarded the surviving partitions contain 1,364, 141, and 152 structures, because a drug whose every pair crossed a partition boundary contributes no rows). A pair enters a partition only when both constituent drugs belong to that same partition (strict S2 inductive setting). Every cross-partition straddling pair linking a training drug to a validation or test drug is discarded ({N['tdcColdStraddlers']} rows on TDC; {N['skColdStraddlers']} on structure-keyed), and both clinical hold-out pairs are excluded from all 3 partitions so their drugs cannot leak across splits. This yields {N['nTrainColdStart']} train / {N['nValColdStart']} validation / {N['nTestColdStart']} test pairs on TDC and {N['skTrainCold']} / {N['skValCold']} / {N['skTestCold']} on the structure-keyed table. *Intended use case:* this scenario directly mirrors screening new, uncataloged, or user-supplied inputs, such as newly approved drugs, late-stage investigational candidates, or custom SMILES strings entered directly into the model where neither compound appeared in training. Although neither test drug was seen during training, structural analogs sharing a familiar ring core may still appear in training. Scenario 2 is our primary realistic generalization benchmark for novel inputs and governs runtime cold-start ensemble routing.",
        ),
        (
            "Scenario 3: Bemis-Murcko Scaffold Split (Two-Stage Group-Disjoint Evaluation for Novel Chemical Series)",
            f"Scaffold splitting operates in 2 explicit stages to prevent structural-analog leakage across partitions while maintaining an 80/10/10 split of chemical space. In Stage 1 (grouping by core ring framework), RDKit extracts every drug's Bemis-Murcko scaffold {c('bemis1996scaffold')} (MurckoScaffoldSmiles, retaining core ring systems and linkers while stripping side chains, with ringless molecules grouped under an 'acyclic' class). All drugs sharing an identical core framework are bundled into one indivisible scaffold family: across the {N['dsDistinctStereoInsensStructs']} unique 2D structures in the structure-keyed table, RDKit yields 989 distinct scaffold families (170 multi-drug families, such as 147 benzene-core drugs, 138 acyclic compounds, and 15 benzodiazepine-core drugs, alongside 819 singleton scaffolds). In Stage 2 (assigning whole scaffold families to splits), each intact scaffold family is mapped via deterministic MD5 hashing modulo 10 into train (buckets 0–7: 780 scaffold families, 78.9%), validation (bucket 8: 114 families, 11.5%), or test (bucket 9: 95 families, 9.6%). Grouping by scaffold does not restrict each split to a single scaffold; instead, train intentionally combines roughly 80% of all distinct scaffold families so the GNN can learn transferable structural rules across diverse chemical cores, while validation and test hold completely separate families with zero scaffold overlap across splits (analogous to patient-grouped clinical splits: all 147 benzene-core drugs stay together in train and all 15 benzodiazepine-core drugs stay together in test). Unlike greedy size-sorted scaffold splitting, which isolates small rare scaffolds in test, deterministic hash assignment distributes scaffold sizes without size bias and remains reproducible across machines. Pairs are kept only when both drugs' scaffolds belong to the same split; cross-partition straddling pairs are discarded ({N['tdcScafStraddlers']} rows on TDC; {N['skScafStraddlers']} on structure-keyed), and both clinical hold-out pairs are excluded, leaving {N['nTrainScaffold']} train / {N['nValScaffold']} validation / {N['nTestScaffold']} test pairs on TDC and {N['skTrainScaf']} / {N['skValScaf']} / {N['skTestScaf']} on the structure-keyed table; the surviving structure-keyed partitions draw on 1,188 train, 173 validation, and 294 test unique 2D structures. *Intended use case:* this scenario evaluates early-stage medicinal chemistry, de novo drug discovery, and scaffold-hopping, where a researcher screens novel chemical series whose core ring architecture has no structural analogs in the training catalog.",
        ),
    ):
        doc.add_heading(heading_title, level=4)
        _add_formatted_paragraph(doc, desc, space_after=5)

    _add_jmir_table(
        doc,
        caption="Table 2. Summary of the 3 evaluation scenarios, partitioning rules, dataset sizes, and target real-world deployment use cases.^a^",
        headers=["Scenario", "Grouping and split unit", "Allowed overlap", "TDC pairs (train / val / test)", "Struct.-keyed pairs (train / val / test)", "Target real-world use case"],
        rows=[
            [
                "Scenario 1: Random pair",
                "Pair-level MD5 hash (80/10/10); 0 straddlers dropped",
                "Drugs and scaffolds shared across splits",
                f"{N['nTrainRandom']} / {N['nValRandom']} / {N['nTestRandom']}",
                f"{N['skTrainRand']} / {N['skValRand']} / {N['skTestRand']}",
                "Missing-link completion among cataloged drugs already in DrugBank",
            ],
            [
                "Scenario 2: Cold-start (S2)",
                "Twin-merged drug-level MD5 hash; straddling edges dropped",
                "0% drug overlap; scaffolds may overlap",
                f"{N['nTrainColdStart']} / {N['nValColdStart']} / {N['nTestColdStart']}",
                f"{N['skTrainCold']} / {N['skValCold']} / {N['skTestCold']}",
                "Screening new drugs, clinical candidates, or arbitrary unseen SMILES inputs",
            ],
            [
                "Scenario 3: Bemis-Murcko scaffold",
                "2-stage: group by Murcko ring core, then hash whole families 80/10/10; straddlers dropped",
                "0% drug overlap and 0% scaffold overlap",
                f"{N['nTrainScaffold']} / {N['nValScaffold']} / {N['nTestScaffold']}",
                f"{N['skTrainScaf']} / {N['skValScaf']} / {N['skTestScaf']}",
                "Early medicinal chemistry, de novo discovery, and scaffold-hopping on unseen ring cores",
            ],
        ],
        col_widths=[1.00, 1.25, 0.90, 1.05, 1.05, 1.25],
        footnote="^a^All 3 scenarios protect 2 clinical hold-out pairs (warfarin + aspirin and simvastatin + amiodarone): they are placed in test for Scenario 1 and excluded from all 3 partitions in Scenarios 2 and 3 to prevent entity leakage. SMILES: Simplified Molecular-Input Line-Entry System; Struct.-keyed: structure-keyed; TDC: Therapeutics Data Commons; Val: validation.",
        font_size=8.5,
    )

    doc.add_heading("Direct SMILES Input, Graph Representation, and Model Architectures", level=3)
    _add_formatted_paragraph(
        doc,
        f"Unlike relational knowledge-graph DDI models (such as Decagon, KGNN, SumGNN, EmerGNN, and TIGER) that require every query drug to exist as a pre-indexed catalog node, PharmaGNN accepts arbitrary pairs of raw SMILES strings directly at both training and inference time. RDKit parses each valid SMILES string on the fly into an undirected 2D molecular graph with {N['nAtomFeatures']}-dimensional atom descriptors (14-element one-hot encoding, 6-hybridization one-hot encoding, normalized degree, formal charge, aromaticity flag, and normalized hydrogen count; no explicit edge features). Unparsable or empty SMILES inputs are rejected explicitly with a validation error rather than converted into placeholder graphs. All neural architectures were implemented and trained in PyTorch {c('paszke2019pytorch')}:",
    )
    for prefix, desc in (
        (
            "PharmaGNN (" + N["paramCount"] + " parameters): ",
            f"A weight-shared {N['nGatvLayers']}-layer GATv2 encoder {c('brody2022gatv2')} (hidden dimension *d*={N['hiddenDim']}, {N['nAttnHeads']} attention heads, residual connections with LayerNorm, dropout {N['dropoutRate']}), soft substructure pooling into *K*={N['nSubstructures']} pharmacophore tokens, weight-shared bi-directional multi-head cross-attention, bitwise-commutative pair fusion z~AB~ = [u~A~ ⊙ u~B~ || |u~A~ − u~B~|], and a 2-layer multilayer perceptron (MLP) classifier. An optional order-sensitive head feeds the concatenation [u~A~ || u~B~ || u~A~ ⊙ u~B~ || u~A~ − u~B~] for directional 86-class mechanism prediction while keeping binary existence strictly commutative.",
        ),
        (
            "SSI-DDI (" + N["ssiParamCount"] + " parameters): ",
            f"A 4-layer multi-scale GATv2 substructure extractor {c('nyamabo2021ssiddi')} with per-layer attention pooling yielding 4 hop-specific substructure vectors per drug and symmetric 4×4 co-attention bilinear plus MLP pair scoring.",
        ),
        (
            "GMPNN-CS (" + N["gmpnnParamCount"] + " parameters): ",
            f"A 4-step gated message-passing network {c('nyamabo2022gmpnncs')} with learnable edge gates controlling variable-size substructure expansion, gated recurrent unit node updates, multi-scale attention readout, and symmetric co-attention pair scoring.",
        ),
        (
            "Non-GNN and topological controls: ",
            f"(1) A structure-free degree-only baseline scoring log(1 + deg~train~(A)) + log(1 + deg~train~(B)); and (2) a strictly order-invariant 1024-bit ECFP4 {c('rogers2010ecfp')} + XGBoost {c('chen2016xgboost')} classifier (300 trees, max depth 6, learning rate 0.1, fused as [f~A~ ⊙ f~B~ || |f~A~ − f~B~|]).",
        ),
    ):
        p = _add_formatted_paragraph(doc, desc, italic_prefix=prefix, space_after=4)
        p.paragraph_format.left_indent = Inches(0.25)

    _add_formatted_paragraph(
        doc,
        "All neural models were trained with binary cross-entropy loss, AdamW (weight decay 10⁻⁴), gradient norm clipping at 2.0, ReduceLROnPlateau monitoring validation AUROC, and early stopping across fixed random seeds 42 through 46 for every model. Order invariance (|f(A,B) − f(B,A)| < 10⁻⁵) was verified programmatically for every architecture.",
    )
    _add_formatted_paragraph(
        doc,
        f"Training budgets were matched for the head-to-head comparison. The SSI-DDI and GMPNN-CS re-implementations were retrained on 2 Tesla T4 GPUs under PharmaGNN's own structure-keyed configuration (batch size 256, learning rate 10⁻³, AdamW weight decay 10⁻⁴, ReduceLROnPlateau on validation AUROC with factor 0.5 and scheduler patience 1, gradient norm clipping at 2.0, early-stopping patience 10, 60-epoch cap, seeds 42 through 46), and every run stopped on early stopping between epochs 14 and 37 rather than at the cap. An earlier shared harness had trained them at an 8-fold larger batch under a 30-epoch cap, which understated both baselines; those runs are superseded by this matched-budget rerun. Accelerator hardware was then controlled directly rather than left as a confound: PharmaGNN was retrained for the same 5 seeds on a Tesla T4 in the same Kaggle harness, reading the same prebuilt graph bundle and split index arrays as the baselines, with the released PharmaGNN source embedded verbatim in the kernel. On that 1 shared device PharmaGNN reached {N['accelT4Pharma']} (SD {N['accelT4PharmaSd']}) against {N['accelT4Ssi']} (SD {N['accelT4SsiSd']}) for SSI-DDI and {N['accelT4Gmpnn']} (SD {N['accelT4GmpnnSd']}) for GMPNN-CS, so the scaffold margins became {N['accelT4SsiDiff']} AUROC (Welch *t*~{df_accel_ssi}~={N['accelT4SsiT']}, *P*{p_accel_ssi}) and {N['accelT4GmpnnDiff']} (*t*~{df_accel_gmpnn}~={N['accelT4GmpnnT']}, *P*{p_accel_gmpnn}), within 0.0004 of the cross-device margins reported in Results, and PharmaGNN's own 5-seed mean moved by {N['accelDeviceShift']} between Apple Silicon and the T4, about one-twentieth of its seed-to-seed SD. A narrower single-seed CPU check moved PharmaGNN by {N['accelCpuPharmaDelta']} ({N['accelCpuPharmaRatio']} times its seed SD) and SSI-DDI by {N['accelCpuSsiDelta']} ({N['accelCpuSsiRatio']} times), reversing their seed-42 ordering, so single-seed single-device comparisons remain unreliable even though the 5-seed shared-GPU comparison reproduces the reported margins. Both external baselines were additionally adapted from their original multi-relational mechanism-typing objectives to the single symmetric binary existence head used throughout this study, which removes their relation-specific parameters.",
    )
    _add_formatted_paragraph(
        doc,
        f"The software environment is pinned because 2 of this study's results depend on it. Local training, ONNX export, and every latency measurement ran on an {N['envCpu']} CPU ({N['envCores']} cores, PyTorch restricted to {N['envTorchThreads']} threads) under {N['envOs']} with Python {N['envPython']}, PyTorch {N['envTorchLocal']}, ONNX Runtime {N['envOnnxRuntime']}, RDKit {N['envRdkit']}, NumPy {N['envNumpy']}, scikit-learn {N['envSklearn']}, SciPy {N['envScipy']}, and XGBoost {N['envXgboost']}. GPU runs executed in Kaggle kernels on Tesla T4 devices with PyTorch {N['envTorchGpu']}; the matched-budget head-to-head rerun across 2 T4 devices consumed {N['envH2hWallSec']} seconds of wall-clock time. RDKit {N['envRdkit']} is the recorded split builder for the structure-keyed bundle shared across all 4 architectures, and the same version reproduces the TDC random and cold-start partitions exactly. It does not reproduce the TDC scaffold partition of the earlier 5-seed benchmark runs: rebuilding that rule locally yields {N['intEightScafPairs']} test pairs against the {N['nTestScaffold']} reported in Table 2, a {N['intEightScafFoldDelta']}-pair difference traceable to the unrecorded RDKit build of the Kaggle kernel that generated those folds, and the local rebuild is the partition on which the exported scaffold checkpoint was trained and audited. That version is therefore load-bearing rather than incidental: Murcko scaffold perception changes between RDKit releases, so the same scaffold rule yields a different partition under a different version, which is why the split index arrays were generated once and shared as a prebuilt bundle to keep all 4 architectures on one partition.",
    )

    doc.add_heading("Explainability Verification, Edge ONNX Export, Direct SMILES Inference API, External Gates, and Statistical Analysis", level=3)
    _add_formatted_paragraph(
        doc,
        f"Atom attributions were computed via gradient saliency and evaluated along 2 independent axes: (1) deletion fidelity, masking the top-3, bottom-3, and 3 random atoms per molecule and recording mean absolute probability shift |Δp̂|; and (2) pharmacological alignment, computing top-5 atom overlap against a 10-pattern author-curated panel of CYP450 reactive or inhibitory SMILES Arbitrary Target Specification (SMARTS) motifs relative to molecule-specific chance baselines. The panel encodes CYP3A4 azole (imidazole and triazole), benzofuran, and tertiary-amine motifs; CYP2C9 benzoic acid, carboxylate, and coumarin motifs; CYP1A2 fused poly-aromatic and flavone cores; and a CYP2D6 protonatable basic amine held 3 to 5 bonds from an aromatic ring as a topological proxy for the 5 to 7 Å pharmacophore distance. These motifs annotate inhibitor-side metabolic plausibility only; they do not encode substrate-side liability and are not evidence that any specific pair interacts. Table 6 prints every pattern exactly as the explainer matches it at inference time; the panel is author-curated, no pattern carries a per-motif literature citation, and it is therefore a pragmatic plausibility probe rather than a validated mechanism map. Because a CYP450 motif can only plausibly explain a pair whose documented mechanism is pharmacokinetic, we stratified the enrichment post hoc by interaction mechanism: a test pair entered the pharmacokinetic stratum when its DrugBank interaction template named metabolism or serum concentration ({N['smartsPkTypes']} of the 86 templates; type identifiers {N['smartsPkIds']}) and the comparison stratum otherwise. Within each stratum we compared the alert hit rate with each molecule's own chance baseline by 2-sided Wilcoxon signed-rank test, and compared the 2 strata by 2-sided Mann-Whitney *U* test.",
    )
    _add_formatted_paragraph(
        doc,
        f"The FP32 ONNX (opset 18) export was latency-benchmarked over {N['latSampleN']} real drug pairs (19–{N['latMaxAtoms']} atoms) on a single CPU thread using ONNX Runtime {c('onnxruntime')}, measuring both pure graph inference and end-to-end screening starting directly from raw SMILES strings; the dynamic 8-bit integer (INT8) export was assessed for artifact size, AUROC drift, and attribution stability rather than latency. Attribution rank preservation under INT8 weight emulation was quantified via per-molecule Spearman ρ and top-5 Jaccard overlap. To support interactive pre-clinical screening, the open-source application programming interface (API) and client prototype accept either cataloged drug names or arbitrary custom SMILES strings for pairwise and 2–5 drug regimen screening. For every request, the server computes 14-character International Chemical Identifier Key (InChIKey) connectivity skeletons against the served training catalog ({N['servedScopeSkeletons']} skeletons) to classify queries as transductive (0 unseen drugs, Scenario 1), partially inductive (1 unseen drug), or full cold-start (2 unseen drugs, Scenario 2), automatically routing unseen SMILES pairs to a 3-seed cold-start ensemble. That catalog is smaller than the published corpus, and the counts are not interchangeable: the corpus lists {N['dsUniqueDrugs']} DrugBank accessions, those accessions collapse to {N['dsDistinctStereoInsensStructs']} unique stereo-insensitive 2D graphs, {N['servedScopeUnkeyable']} of those graphs are platinum coordination complexes that RDKit parses but cannot convert into an InChIKey, and {N['servedScopeCollisions']} further graphs each share a connectivity block with a tautomeric or explicit-hydrogen variant of the same compound, leaving {N['servedScopeSkeletons']} distinct {N['servedScopePrefix']}-character skeletons. Because the served checkpoint uses the random split, every parsable corpus drug, that is all {N['dsDistinctStereoInsensStructs']} unique 2D graphs, appears in its own training or validation fold, so for this checkpoint the gap between {N['dsDistinctStereoInsensStructs']} and {N['servedScopeSkeletons']} is a keying artifact rather than an exclusion of held-out drugs; the comparison is nevertheless made against the folds the deployed binary actually trained on, so any custom SMILES outside the catalog, and any drug a future checkpoint does hold out, is classified as unseen. No operating threshold was chosen for clinical decision-making: every benchmark metric reported here is threshold-free, and the interface returns the calibrated probability together with a 3-band label cut at {N['bandMediumCut']} and {N['bandHighCut']} purely as a reading aid. Each response also carries the scenario classification and, when a curated rule fired, that rule's provenance; for a pair with no curated record the narrative instead states that no curated clinical record exists and directs the reader to verify the pair against a clinical reference before any therapeutic decision, while the research-prototype warning against prescribing use is rendered by the client interface rather than returned in the JSON payload. The application has no regulatory clearance and was not evaluated with clinicians in a workflow.",
    )
    _add_formatted_paragraph(
        doc,
        f"Pre-specified external clinical feasibility gates required ground-truth DrugBank interaction status to rank independent real-world clinical endpoints at AUROC ≥{N['gateYardstickMin']} before making clinical utility claims across 4 cohorts: TwoSides polypharmacy signals {c('tatonetti2012twosides')}, openFDA FAERS {c('openfda')} MedDRA 'Drug interaction' reports, FAERS fatal interaction odds ratios, and MIMIC-IV v3.1 {c('johnson2023mimiciv', 'johnson2024mimicivphysionet')} within-patient warfarin Δln(INR) (72-hour run-in, 48-hour pre-window, 168-hour post-window). Every gate was scored with the single deployed twin-clean cold-start checkpoint, the seed-42 member of the 3-seed cold-start ensemble the prototype API serves (own cold-start test AUROC {N['seedFortyTwoRawAuroc']}), rather than with the structure-keyed 5-seed Scenario 2 benchmark grid, with the 2 drug orders averaged so that an external score does not depend on argument order, and each cohort carried inclusion rules fixed in the analysis code before any score was computed. TwoSides was retrieved on {N['tsRetrieved']} and restricted to pairs with at least {N['tsMinPairReports']} co-exposure reports and to events with at least {N['tsMinEventCases']} cases, a pair counting as a signal at a proportional reporting ratio of at least {N['tsMinPrr']} with a normal deviate of {N['tsPrrZ']}. The fatal-interaction odds ratios came from the openFDA drug/event snapshot retrieved on {N['faersRetrieved']} ({N['faersReportsTotal']} reports, {N['faersDeathsTotal']} with a fatal outcome, {N['faersDrugs']} indexed drugs), required at least {N['faersMinReports']} reports and {N['faersMinDeaths']} fatal reports for both members of a pair, and counted a pair as a signal when the lower bound of the 95% CI of the interaction ln odds ratio exceeded 0; {N['faersCensored']} pairs whose counts the API censored were excluded. The MedDRA 'Drug interaction' report gate used the snapshot retrieved on {N['faersIntRetrieved']} ({N['faersIntOutcomeN']} reports carrying that preferred term), required at least {N['faersIntMinCases']} co-reported cases per pair, and excluded {N['faersIntCensored']} censored pairs. The warfarin gate was extracted on {N['mimicInrRetrieved']} and required at least {N['mimicInrMinEvents']} within-patient co-exposure events per partner drug, tested at α={N['mimicInrAlpha']}. No analysis protocol was registered publicly before data extraction; gates, yardstick, and inclusion rules were pre-specified in code rather than in a registry, which is weaker evidence of pre-specification than prospective registration. Group AUROC comparisons used 2-sided Welch *t* tests (α=.05) with Welch-Satterthwaite degrees of freedom reported alongside each *t*; ensemble gains used 2000-sample paired bootstrap 95% CIs. The {N['holmTests']} primary head-to-head comparisons, PharmaGNN against each baseline on the shared scaffold fold plus PharmaGNN against ECFP4+XGBoost on cold-start, were pre-specified as 1 family and are additionally reported with step-down Holm-Bonferroni adjusted P values; all other tests are reported unadjusted as secondary or sensitivity analyses. Because every seed within a group was scored on the same deterministic test partition, these tests quantify seed-initialization variance conditional on that fixed partition rather than sampling variance over chemistry. We therefore added 2 resampling sensitivity analyses on the structure-keyed scaffold fold, {N['scafBootReps']} replicates each: a pair bootstrap that resamples test rows, and a 2-way dyadic cluster bootstrap that resamples the {N['scafBootClusters']} Bemis-Murcko scaffold keys so that an entire ring system enters or leaves a replicate together. Both schemes were rerun on the structure-keyed cold-start fold with the resampling unit set to the {N['csBootDrugs']} unique stereo-insensitive test drugs, pairing drug a with drug b at weight equal to the product of their draw counts. That fold's published PharmaGNN runs stored summary metrics only, so it enters through that T4 arm (mean AUROC {N['csT4PharmaMean']} vs {N['skGnnColdMean']} published), each prediction checked row for row against the labels. The external-gate intervals were likewise computed under both units, pairs and endpoint drugs drawn dyadically, because gate cohorts contain hub drugs that recur in hundreds of pairs. We report the chemical prediction model against the TRIPOD+AI statement {c('collins2024tripodai')}. Items that presuppose individual participant enrollment, namely participant flow, baseline characteristics, and patient and public involvement, do not apply to the pair-level chemical model, which is developed entirely from DrugBank chemistry. The MIMIC-IV analyses do use individual patient records, and the patient-level quantities they produce, namely the warfarin Δln(INR) gate, the FiLM fusion diagnostics, the odds-ratio modifiers, and the served risk bands, are prototype feasibility outputs reported against those TRIPOD+AI items we could satisfy from the deidentified extract rather than as an external validation study; they are not offered for clinical use, and we did not conduct the subgroup fairness analyses that any clinical deployment of them would require.",
    )
    _add_formatted_paragraph(
        doc,
        f"The patient-factor odds-ratio modifiers were estimated separately from the fusion model, on MIMIC-IV v{N['mimicDeltaVersion']} extracted on {N['mimicDeltaRetrieved']}, with the whole design fixed before any MIMIC count was inspected. For each of the {N['mimicDeltaPairs']} documented pairs carried by the personalization layer, exposed admissions are those prescribing both members of the pair and comparator admissions are those prescribing exactly 1 member and no other documented pair ({N['mimicDeltaExposed']} exposed and {N['mimicDeltaComparator']} comparator admissions), the outcome is in-hospital death, and a modifier is the ln odds ratio linking a patient stratum to death among exposed admissions minus the same ln odds ratio among comparator admissions, with Woolf standard errors; the crude within-cohort odds ratio was not used because it would mostly measure illness severity. A modifier was adopted into the served layer only when every contributing 2×2 cell held at least {N['smallCell']} admissions, following the PhysioNet small-cell reporting rule, and the lower bound of the 95% CI exceeded 0; strata failing either test keep their specification placeholder, which is why only hepatic impairment is adopted. These estimates are unadjusted, single-center, and ignore prescription timing, and co-prescription is matched by drug-name substring, so that, for example, omeprazole also matches esomeprazole; they are a crude calibration of a prototype modifier, not a validation of a causal effect.",
    )

    doc.add_heading("Attribution Masking Protocol, Mechanism Head, Curated Rule Table, and MIMIC-IV Multimodal Cohort", level=3)
    _add_formatted_paragraph(
        doc,
        f"Deletion fidelity applied 1 masking operator to all 3 atom sets. For each selected atom the full {N['atomFeatDim']}-dimensional feature row was set to 0 and every incident bond was deleted from the edge list together with the stored bond-feature row that the message-passing layers never read, so the atom stays in the node count but contributes neither chemistry nor message passing. Only drug 1 of each pair was masked, drug 2 was left intact, and a molecule was scored only when it carried at least {N['maskMinAtoms']} atoms so that the top-3 and bottom-3 sets cannot overlap. Atom ranks came from the gradient-saliency order of the unmasked forward pass; the random control was drawn without replacement from a generator seeded at {N['maskRngSeed']}, so it is reproducible rather than resampled per run. For each split we report the mean absolute probability shift |Δp̂| of the top-3, bottom-3, and random-3 sets together with 2 per-molecule win rates, the share of molecules whose top-3 shift exceeds that molecule's own random-3 shift and the share whose top-3 shift exceeds its own bottom-3 shift, because the paired within-molecule comparison is what the fidelity claim rests on. Each split contributed the first 200 positive pairs of its own test partition in partition order; molecules whose SMILES failed to parse or that carried fewer than {N['maskMinAtoms']} atoms were skipped, leaving {N['delNRand']}, {N['delNCold']}, and {N['delNScaf']} scored molecules on the random, cold-start, and scaffold splits, which are smaller sets than the molecules scored for the SMARTS panel. Within each split the 2 win rates and their 2 paired contrasts were tested with 2-sided Wilcoxon signed-rank tests, and the mean paired differences carry {N['delPairedResamples']}-replicate percentile bootstrap CIs.",
    )
    _add_formatted_paragraph(
        doc,
        f"The {N['typeClasses']}-class mechanism head is trained jointly with the binary head on the TDC DrugBank mechanism templates, and the 2 heads answer a symmetric and an asymmetric question that the implementation keeps separate. The binary head consumes a deliberately commutative pair representation, the elementwise product of the 2 cross-attended substructure vectors concatenated with their absolute difference, so that swapping the 2 input drugs leaves the interaction probability unchanged; the {N['hiddenDim']}-dimensional bottleneck that the explainability analyses read is an internal activation of that commutative classifier. The multiclass checkpoints audited here use the default configuration, in which the mechanism head is a single linear layer on that same commutative bottleneck, and that is precisely why the directional symmetry violations reported below arise: a commutative representation cannot separate perpetrator from victim even though {N['mimicAuditDirectionalTemplates']} of {N['mimicAuditTotalTemplates']} templates are directional. The codebase therefore also provides an order-sensitive mechanism head, a 2-layer MLP over the concatenation [u~A~ || u~B~ || u~A~ ⊙ u~B~ || u~A~ − u~B~] that bypasses the commutative bottleneck entirely and leaves the binary classifier benchmarked in Table 4 untouched; a unit test verifies that it breaks directional symmetry while keeping binary existence exactly commutative, but every mechanism result reported here comes from the default symmetric configuration rather than from that head.",
    )
    _add_formatted_paragraph(
        doc,
        f"The prototype client ships a hand-typed rule table of {N['curatedRules']} drug pairs that is consulted before the model and, when a pair matches, replaces the model probability on screen; it covers {N['curatedCoveredPairs']} of the {N['demoPairs']} pairs in the demonstration grid, which is the complete set of unordered pairs formed from the 20 drugs bundled with the prototype rather than a curated selection. Every response carries the curated probability and the raw GNN probability under separate keys, and the provenance field states that the curated value is an author-curated judgment, not a model output and not validated clinical data. We document the table because those {N['curatedCoveredPairs']} displayed values are author judgments rather than predictions, and because the direction in which the 2 sources disagree is itself a result reported below.",
    )
    _add_formatted_paragraph(
        doc,
        f"The EHR multimodal diagnostic used a MIMIC-IV v3.1 cohort restricted to admissions in which at least 1 TDC DrugBank interacting pair was provably co-administered, defined as overlapping prescription intervals. The outcome was a clinician-documented therapeutic adverse drug event (ADE) recorded in the diagnosis table: ICD-9 E930-E949 or 995.2x, ICD-10 T36-T50 with a sixth character of 5 (therapeutic adverse effect, excluding poisoning) or Y40-Y59, and a fixed list of organ-specific drug-induced codes. {N['mmAdmOverlap']} admissions carried an overlapping interacting pair and {N['mmAdmAde']} of those carried an ADE code ({N['mmAdmAdeRate']}%), across {N['mmPairsUnique']} distinct interacting pairs. Baseline laboratory values (creatinine converted to estimated glomerular filtration rate by the race-free 2021 CKD-EPI equation {c('inker2021ckdepi')}, alanine aminotransferase, aspartate aminotransferase, total bilirubin, potassium, and international normalized ratio) were taken from the earliest measurement on or before co-exposure start with a 12-hour triage grace window, so no laboratory value postdates the exposure it conditions. At most {N['mmMaxPairsPerHadm']} overlapping pairs were sampled per admission, each weighted by the reciprocal of the number sampled, so polypharmacy admissions do not dominate. Rows were split 70/15/15 strictly by patient identifier, giving {N['mmTrainRows']} training rows from {N['mmTrainPatients']} patients, {N['mmValRows']} validation rows from {N['mmValPatients']} patients, and {N['mmTestRows']} test rows from {N['mmTestPatients']} patients at a {N['mmTestAdeRate']}% test ADE rate, with a double-cold subset of {N['mmColdPairRows']} test rows whose drug pair never appeared in training ({N['mmColdPairAdeRate']}% ADE rate).",
    )
    _add_formatted_paragraph(
        doc,
        f"The fusion head receives the frozen {N['hiddenDim']}-dimensional molecular bottleneck of a cold-start chemical checkpoint and a {N['mmPatientDims']}-dimensional patient vector, 10 standardized clinical features each paired with its own observation mask, because coverage is partial and unevenly missing. The features are age, sex, estimated glomerular filtration rate, alanine aminotransferase, aspartate aminotransferase, bilirubin, potassium, international normalized ratio, a chronic hepatic impairment flag from prior admissions, and a pregnancy flag from prior admissions; the 2 demographic features and the 2 prior-admission flags are complete by construction, while laboratory coverage within the co-exposure window ranges from {N['mmCovBili']}% for bilirubin, {N['mmCovAlt']}% for alanine aminotransferase, and {N['mmCovAst']}% for aspartate aminotransferase to {N['mmCovInr']}% for the international normalized ratio, {N['mmCovK']}% for potassium, and {N['mmCovEgfr']}% for estimated glomerular filtration rate. A patient encoder maps that vector to modulation coefficients that scale and shift the molecular channels (FiLM conditioning {c('perez2018film')}); both modulation layers are initialized at 0, so training starts from the unmodulated chemical prediction and any patient effect is learned rather than assumed. The patient encoder is a 2-layer perceptron ({N['mmPatientDims']} to {N['mmPatientHidden']} to {N['mmPatientHidden']} units, each layer normalized), the modulation layer projects those {N['mmPatientHidden']} units to {N['mmFilmOut']} coefficients, 1 scale and 1 shift for each of the {N['hiddenDim']} molecular channels, and the fusion head reduces the {N['mmFusionIn']}-dimensional concatenation of modulated molecular and patient embeddings through {N['hiddenDim']} units to a single logit, which leaves {N['mmHybridParams']} trainable parameters above the frozen backbone. The frozen chemistry is the cold-start checkpoint of the jointly trained binary and mechanism model, and every fusion arm was trained with {N['mmSeeds']} seeds ({N['mmSeedList']}). The chemical backbone stays frozen throughout, so this analysis tests whether patient context adds signal on top of a fixed molecular representation rather than retraining chemistry on patient outcomes. All patient-level tensors were written outside the repository and every repository-saved summary enforces small-cell suppression at {N['smallCell']} records.",
    )

    doc.add_heading("Ethical Considerations", level=3)
    _add_formatted_paragraph(
        doc,
        f"This secondary analysis used public databases (TDC DrugBank, TwoSides, openFDA FAERS) and de-identified MIMIC-IV v3.1 records {c('johnson2023mimiciv', 'johnson2024mimicivphysionet')}, accessed after human subjects training under the PhysioNet Data Use Agreement (DUA) {c('goldberger2000physionet')}. MIMIC-IV collection and release were approved by the Beth Israel Deaconess Medical Center Institutional Review Board (IRB) with a waiver of informed consent {c('johnson2023mimiciv', 'johnson2024mimicivphysionet')}. Under Universitas Multimedia Nusantara policy and 45 CFR 46.102(e), secondary analysis of de-identified records without re-identification keys is exempt from local IRB review. Clinical summaries are aggregated with small-cell suppression (*n*<11). No participant compensation occurred, and no identifiable patient images appear.",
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
        f"Reconstructing the dataset on unique stereo-insensitive structures with degree-matched negative sampling ({N['skRowsOut']} rows: {N['skPosOut']} positive and {N['skNegOut']} negative edges) reduced all 3 defect counts to zero (Table 3). On Scenario 1 random splits the degree-only shortcut baseline collapsed by {N['marginDegDrop'].lstrip('−-')} AUROC ({N['marginDegOrig']} to {N['marginDegSk']}), whereas PharmaGNN validation AUROC at a matched epoch 40 fell by only {N['marginGnnDrop'].lstrip('−-')} ({N['marginGnnOrig']} to {N['marginGnnSk']}), expanding PharmaGNN's validation chemical margin above node degree by {N['marginExpansion']}× (from {N['marginChemOrig']} to {N['marginChemSk']}; Figure 1A). Both degree-only figures are whole-table scores, because a degree lookup has no training epochs, so this margin subtracts a table-wide shortcut score from an epoch-matched validation score; the comparable test-split figure for the same shortcut on TDC is {N['degAurocRand']} AUROC, and the epoch was matched because both random sweeps reached their epoch cap with validation AUROC still rising. Across 5 seeds on Scenario 3 Bemis-Murcko scaffold splits, removing duplicate and conflicting structure pairs also narrowed seed-to-seed SD by {sd_ratio}× (from {N['gnnScafSd']} to {N['ssGnnScafSd']}; Figure 1B). The {N['marginDegSk']} that degree alone still reaches on the rebuilt random split is a saturation residue rather than leakage that survived the rebuild: negative endpoints are drawn in proportion to positive degree, but a hub whose candidate partners are almost all true positives cannot absorb its proportional share of negatives, so the densest hub pairs stay predominantly positive. Under both entity-disjoint regimes the same control is uninformative by construction ({N['degAurocEntity']}; Table 4), because every held-out drug enters the test fold with 0 training degree and therefore receives an identical score.",
    )

    _add_jmir_table(
        doc,
        caption=f"Table 3. Impact of stereo-insensitive structure-keyed, degree-matched reconstruction ({N['skRowsOut']} zero-defect pairs) on dataset integrity, topological shortcut vulnerability, and multi-seed PharmaGNN generalization.",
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
        font_size=9.5,
    )

    _add_jmir_figure(
        doc,
        "fig1_dataset_shortcut_and_splits.png",
        "Figure 1.",
        f"Dataset shortcut removal and multi-seed split generalization. (A) Replacing uniform negatives and duplicate accessions with the zero-defect structure-keyed, degree-matched table drops the degree-only shortcut by {N['marginDegDrop']} AUROC while expanding PharmaGNN's epoch-40 validation chemical margin {N['marginExpansion']}×. (B) Five-seed test AUROC (mean ± 95% CI; 3 seeds on random) across twin-clean Therapeutics Data Commons (TDC) and structure-keyed partitions.",
    )

    doc.add_heading("Dataset Hygiene Unmasks a Significant GNN Advantage Over Fingerprints", level=3)
    _add_formatted_paragraph(
        doc,
        f"Comparing 5-seed PharmaGNN against the order-invariant 5-seed ECFP4+XGBoost control and head-to-head external GNN baselines (SSI-DDI and GMPNN-CS) trained on identical splits and identical {N['nAtomFeatures']}-dimensional atom descriptors revealed a central reversal (Table 4 and Figure 2A). On the original twin-clean TDC table (which retains uniform negative sampling and label conflicts), PharmaGNN did not statistically beat ECFP4+XGBoost on either Scenario 2 cold-start drugs ({N['gnnColdMean']} [SD {N['gnnColdSd']}] vs {N['xgbColdMean']} [SD {N['xgbColdSd']}]; Welch *t*~{df_cold_tc}~={N['welchTColdOrig']}, *P*{p_cold_tc}) or Scenario 3 Bemis-Murcko scaffolds ({N['gnnScafMean']} [SD {N['gnnScafSd']}] vs {N['xgbScafMean']} [SD {N['xgbScafSd']}]; Welch *t*~{df_scaf_tc}~={N['welchTScafOrig']}, *P*{p_scaf_tc}).",
    )
    _add_formatted_paragraph(
        doc,
        f"Once degree shortcuts and structural conflicts were eliminated in the structure-keyed table, however, ECFP4+XGBoost fell steeply by −0.0633 on cold-start ({N['skXgbColdMean']} [SD {N['skXgbColdSd']}]) and −0.0646 on scaffolds ({N['skXgbScafMean']} [SD {N['skXgbScafSd']}]). By contrast, PharmaGNN retained {N['skGnnColdMean']} (SD {N['skGnnColdSd']}) on cold-start and {N['ssGnnScafMean']} (SD {N['ssGnnScafSd']}) on scaffolds, unmasking a statistically significant GNN advantage of {N['skWelchColdDiff']} AUROC on unseen drugs (Welch *t*~{df_cold}~={N['skWelchColdT']}, *P*{p_cold}) and {N['ssWelchXgbDiff']} AUROC on unseen scaffolds (Welch *t*~{df_ss_xgb}~={N['ssWelchXgbT']}, *P*{p_ss_xgb}).",
    )
    _add_formatted_paragraph(
        doc,
        f"Re-implementations of SSI-DDI ({N['ssiParamCount']} parameters) and GMPNN-CS ({N['gmpnnParamCount']} parameters) trained across {N['skSsiSeeds']} seeds under identical clean structure-keyed splits achieved {N['skSsiColdMean']} (SD {N['skSsiColdSd']}) and {N['skGmpnnColdMean']} (SD {N['skGmpnnColdSd']}) on cold-start, and {N['skSsiScafMean']} (SD {N['skSsiScafSd']}) and {N['skGmpnnScafMean']} (SD {N['skGmpnnScafSd']}) on scaffolds. On cold-start, PharmaGNN was not distinguishable from either GNN baseline in secondary unadjusted tests (vs SSI-DDI {N['secColdSsiDiff']} AUROC, Welch *t*~{df_sec_ssi}~={N['secColdSsiT']}, *P*{p_sec_ssi}; vs GMPNN-CS {N['secColdGmpnnDiff']}, *t*~{df_sec_gmpnn}~={N['secColdGmpnnT']}, *P*{p_sec_gmpnn}), so the pre-specified cold-start claim is against ECFP4+XGBoost only. All 3 2D substructure GNNs outperformed circular Morgan fingerprints on both inductive scenarios once benchmark shortcuts were removed, while PharmaGNN ranked highest overall on the full scaffold test set, significantly outperforming GMPNN-CS ({N['ssWelchGmpnnDiff']} AUROC; Welch *t*~{df_ss_gmpnn}~={N['ssWelchGmpnnT']}, *P*{p_ss_gmpnn}) and SSI-DDI ({N['ssWelchSsiDiff']}; *t*~{df_ss_ssi}~={N['ssWelchSsiT']}, *P*{p_ss_ssi}). Treating the {N['holmTests']} primary head-to-head AUROC comparisons as 1 family, each remains significant after step-down Holm-Bonferroni correction (adjusted *P*{N['holmScafXgbP']} against ECFP4+XGBoost and *P*{N['holmScafGmpnnP']} against GMPNN-CS on scaffolds, *P*{N['holmColdXgbP']} against ECFP4+XGBoost on cold-start, and *P*{N['holmScafSsiP']} against SSI-DDI). All 4 models were scored on 1 identical {N['ssScafTestRows']}-pair scaffold test set built with RDKit 2023.09.6, with PharmaGNN trained over {N['ssScafSeeds']} seeds under that same build. Because that fold is dominated by ring-free drugs (Limitations), we rescored every saved per-row prediction on the {N['rbTestRows']} test pairs in which both drugs carry a ring system. All 4 models improved (PharmaGNN {N['rbGnnMean']}, SD {N['rbGnnSd']}; GMPNN-CS {N['rbGmpnnMean']}, SD {N['rbGmpnnSd']}; SSI-DDI {N['rbSsiMean']}, SD {N['rbSsiSd']}; ECFP4+XGBoost {N['rbXgbMean']}, SD {N['rbXgbSd']}), and PharmaGNN's margin over ECFP4+XGBoost held ({N['rbXgbDiff']} AUROC; Welch *t*~{df_rb_xgb}~={N['rbXgbT']}, *P*{p_rb_xgb}), but its margins over SSI-DDI ({N['rbSsiDiff']}; *t*~{df_rb_ssi}~={N['rbSsiT']}, *P*{p_rb_ssi}) and GMPNN-CS ({N['rbGmpnnDiff']}; *t*~{df_rb_gmpnn}~={N['rbGmpnnT']}, *P*{p_rb_gmpnn}) were no longer distinguishable from 0. The separation between the 3 substructure GNNs on this split therefore rests on ring-free chemistry rather than on unseen ring systems, whereas their joint advantage over circular fingerprints does not. Resampling the evaluation units rather than the training seeds bounded these margins from both sides ({N['scafBootReps']} replicates each). A pair bootstrap over test rows kept every scaffold margin above 0 (*P*{p_boot_pair}; 95% CI {N['scafPairXgbCi']} vs ECFP4+XGBoost, {N['scafPairGmpnnCi']} vs GMPNN-CS, and {N['scafPairSsiCi']} vs SSI-DDI), whereas a 2-way dyadic cluster bootstrap over the {N['scafBootClusters']} Bemis-Murcko scaffold keys widened all 3 intervals to include 0 ({N['scafClusterXgbCi']}, *P*{p_boot_xgb}; {N['scafClusterGmpnnCi']}, *P*{p_boot_gmpnn}; and {N['scafClusterSsiCi']}, *P*{p_boot_ssi}), because 1 key, the ring-free class, carries {N['scafBootTopClusterPct']}% of all test endpoints. We repeated both schemes on the structure-keyed cold-start fold ({N['csBootRows']} pairs over {N['csBootDrugs']} unique stereo-insensitive test drugs), where the unit that arrives or leaves is a whole drug rather than a ring system. The pair bootstrap kept every ECFP4+XGBoost margin above 0 (PharmaGNN {N['csPointGnn']}, 95% CI {N['csPairGnnCi']}; SSI-DDI {N['csPointSsi']}, {N['csPairSsiCi']}; GMPNN-CS {N['csPointGmpnn']}, {N['csPairGmpnnCi']}), whereas the dyadic drug bootstrap widened all 3 to include 0 ({N['csClusterGnnCi']}, *P*{p_cs_gnn}; {N['csClusterSsiCi']}, *P*{p_cs_ssi}; {N['csClusterGmpnnCi']}, *P*{p_cs_gmpnn}). PharmaGNN led GMPNN-CS under pair but not drug resampling ({N['csPointGnnGmpnn']}, pair 95% CI {N['csPairGnnGmpnnCi']}; cluster {N['csClusterGnnGmpnnCi']}, *P*{p_cs_gnn_gmpnn}), and tied SSI-DDI ({N['csPointGnnSsi']}, pair {N['csPairGnnSsiCi']}; cluster {N['csClusterGnnSsiCi']}, *P*{p_cs_gnn_ssi}).",
    )

    _add_formatted_paragraph(
        doc,
        f"Because every scaffold figure above comes from 1 fixed Bemis-Murcko partition, we repeated the fingerprint comparison across {N['scafCvFolds']} scaffold-disjoint folds of the same structure-keyed table. Whole Murcko families were assigned to folds by the same deterministic hash, each ring-free drug was keyed individually so the {N['scafCvRingless']} ringless compounds spread across folds instead of filling 1, and every round retrained PharmaGNN from scratch on the families outside its test and validation folds under a reduced training budget ({N['scafCvEpochs']}-epoch cap with early-stopping patience {N['scafCvPatience']}, against the 60-epoch cap and patience 10 used on the single partition, and {N['scafCvSeedPhrase']}, against the {N['ssScafSeeds']} seeds averaged there) while scoring ECFP4+XGBoost on the identical rows ({N['scafCvTrainMin']}–{N['scafCvTrainMax']} training and {N['scafCvTestMin']}–{N['scafCvTestMax']} test pairs per fold, with pairs straddling folds discarded). PharmaGNN averaged {N['scafCvGnnMean']} AUROC (SD {N['scafCvGnnSd']}) against {N['scafCvXgbMean']} (SD {N['scafCvXgbSd']}) for circular fingerprints, a paired margin of {N['scafCvDiff']} AUROC (95% CI {N['scafCvDiffCi']}; *t*~{N['scafCvDf']}~={N['scafCvT']}, *P*{N['scafCvP']}) that favored the GNN in {N['scafCvFoldsFav']} of {N['scafCvFolds']} folds. Dropping every pair that involves a ring-free drug, the stricter reading of an unseen ring system, left a margin of {N['scafCvRingDiff']} AUROC (95% CI {N['scafCvRingDiffCi']}; *t*~{N['scafCvRingDf']}~={N['scafCvRingT']}, *P*{N['scafCvRingP']}) in {N['scafCvRingFoldsFav']} of {N['scafCvRingFolds']} folds. Both protocols reproduce the single-partition result they were built to test ({N['ssGnnScafMean']} AUROC for PharmaGNN and a {N['ssWelchXgbDiff']} fingerprint margin on the 1 shared fold), on smaller training sets and a shorter training budget than the single 80/10/10 partition, so the advantage over circular fingerprints on unseen ring systems does not depend on which families that partition happened to place in test. The smaller per-fold training sets shrink both arms, but the epoch cap constrains PharmaGNN alone, because ECFP4+XGBoost trains its full 300 trees here exactly as it does on the single partition. The paired margin is therefore conservative against an undertrained PharmaGNN rather than inflated by one, and the per-fold AUROC values are not comparable with the single-partition figures reported above. Because the {N['scafCvFolds']} folds are cut from 1 hash partition of the scaffold families, their training sets overlap and the per-fold differences are not independent draws, so the paired interval above is anti-conservative and the sign agreement across folds carries more weight than its width. The CV covers the fingerprint contrast only: retraining SSI-DDI and GMPNN-CS per fold was outside this run, so the GNN-versus-GNN ranking remains a single-partition result.",
    )

    _add_jmir_table(
        doc,
        caption="Table 4. Multi-seed head-to-head comparison across twin-clean TDC and zero-defect structure-keyed splits using identical 24-dimensional atom descriptors and entity-disjoint partitions.^a^",
        headers=["Dataset table", "Model (parameters)", "Seeds", "Cold-start AUROC, mean (SD)", "Cold-start AUPRC, mean (SD)", "Scaffold AUROC, mean (SD)", "Scaffold AUPRC, mean (SD)"],
        rows=[
            ["Twin-clean TDC", "Degree-only control", "—", N["degAurocEntity"], "—", N["degAurocEntity"], "—"],
            ["Twin-clean TDC", "ECFP4 + XGBoost", "5", f"{N['xgbColdMean']} ({N['xgbColdSd']})", f"{N['xgbColdAuprcMean']} ({N['xgbColdAuprcSd']})", f"{N['xgbScafMean']} ({N['xgbScafSd']})", f"{N['xgbScafAuprcMean']} ({N['xgbScafAuprcSd']})"],
            ["Twin-clean TDC", f"PharmaGNN ({N['paramCount']})", "5", f"{N['gnnColdMean']} ({N['gnnColdSd']})", f"{N['gnnColdAuprcMean']} ({N['gnnColdAuprcSd']})", f"{N['gnnScafMean']} ({N['gnnScafSd']})", f"{N['gnnScafAuprcMean']} ({N['gnnScafAuprcSd']})"],
            ["Structure-keyed", "Degree-only control", "—", N["degAurocEntity"], "—", N["degAurocEntity"], "—"],
            ["Structure-keyed", "ECFP4 + XGBoost", "5", f"{N['skXgbColdMean']} ({N['skXgbColdSd']})", f"{N['skXgbColdAuprcMean']} ({N['skXgbColdAuprcSd']})", f"{N['skXgbScafMean']} ({N['skXgbScafSd']})", f"{N['skXgbScafAuprcMean']} ({N['skXgbScafAuprcSd']})"],
            ["Structure-keyed", f"SSI-DDI ({N['ssiParamCount']})", N["skSsiSeeds"], f"{N['skSsiColdMean']} ({N['skSsiColdSd']})", f"{N['skSsiColdAuprcMean']} ({N['skSsiColdAuprcSd']})", f"{N['skSsiScafMean']} ({N['skSsiScafSd']})", f"{N['skSsiScafAuprcMean']} ({N['skSsiScafAuprcSd']})"],
            ["Structure-keyed", f"GMPNN-CS ({N['gmpnnParamCount']})", N["skGmpnnSeeds"], f"{N['skGmpnnColdMean']} ({N['skGmpnnColdSd']})", f"{N['skGmpnnColdAuprcMean']} ({N['skGmpnnColdAuprcSd']})", f"{N['skGmpnnScafMean']} ({N['skGmpnnScafSd']})", f"{N['skGmpnnScafAuprcMean']} ({N['skGmpnnScafAuprcSd']})"],
            ["Structure-keyed", f"PharmaGNN ({N['paramCount']})", "5", f"{N['skGnnColdMean']} ({N['skGnnColdSd']})", f"{N['skGnnColdAuprcMean']} ({N['skGnnColdAuprcSd']})", f"{N['ssGnnScafMean']} ({N['ssGnnScafSd']})", f"{N['ssGnnScafAuprcMean']} ({N['ssGnnScafAuprcSd']})"],
        ],
        col_widths=[0.85, 1.15, 0.40, 1.15, 0.95, 1.05, 0.95],
        bold_last_row=True,
        footnote=f"^a^All reported models satisfy exact order invariance f(A,B) = f(B,A). Every structure-keyed scaffold figure comes from 1 shared test set of {N['ssScafTestRows']} pairs built with RDKit 2023.09.6, on which PharmaGNN was trained over {N['ssScafSeeds']} seeds. The structure-keyed table is balanced by construction ({N['skPosOut']} positive and {N['skNegOut']} negative pairs), while the shared scaffold test fold carries {N['scafBootPos']} positives among {N['ssScafTestRows']} pairs, and the structure-keyed cold-start test fold carries {N['csBootPos']} positives among {N['csBootRows']} pairs, so AUPRC is referenced to a 0.50 baseline rather than to a rare-event prevalence. Twin-clean AUPRC SDs are across 5 seeds; structure-keyed AUPRC SDs are recomputed in runs_kaggle/multiplicity_correction.json from the same per-seed runs as the AUROC columns. AUPRC: area under the precision-recall curve; AUROC: area under the receiver operating characteristic curve; ECFP4: extended-connectivity fingerprint of diameter 4; TDC: Therapeutics Data Commons.",
        font_size=8.5,
    )

    doc.add_heading("Representation Complementarity and Uncertainty Calibration", level=3)
    _add_formatted_paragraph(
        doc,
        f"Even on the twin-clean TDC splits where single-model PharmaGNN and ECFP4+XGBoost tie on mean AUROC, their per-pair absolute prediction errors exhibited modest correlation (*r*={N['ensColdErrCorr']} on cold-start; *r*={N['ensScafErrCorr']} on scaffold). Blending the 5-seed PharmaGNN bag and 5-seed ECFP4+XGBoost bag (50/50 average) yielded statistically significant AUROC improvements over both individual model families (Figure 2B): {N['ensColdBlend']} on cold-start ({N['ensColdGainGnn']} vs GNN bag, 2000-bootstrap 95% CI {N['ensColdGainGnnCi']}; {N['ensColdGainXgb']} vs XGBoost bag, 95% CI {N['ensColdGainXgbCi']}) and {N['ensScafBlend']} on scaffolds ({N['ensScafGainGnn']} vs GNN bag, 95% CI {N['ensScafGainGnnCi']}; {N['ensScafGainXgb']} vs XGBoost bag, 95% CI {N['ensScafGainXgbCi']}). Repeating the identical 50/50 blend on the structure-keyed scaffold fold, the 1 rebuilt fold on which both families saved per-row predictions, reproduced the effect after dataset hygiene: per-pair absolute errors correlated at *r*={N['skBlendErrCorr']}, and the blend reached {N['skBlendAuroc']} AUROC against {N['skBlendGnnBag']} for the PharmaGNN bag ({N['skBlendGainGnn']}, {N['skBlendResamples']}-bootstrap 95% CI {N['skBlendGainGnnCi']}) and {N['skBlendXgbBag']} for the ECFP4+XGBoost bag ({N['skBlendGainXgb']}, 95% CI {N['skBlendGainXgbCi']}), while the Brier score fell from {N['skBlendGnnBrier']} to {N['skBlendBrier']}. Representation complementarity therefore survives the rebuild, although what the blend adds over the PharmaGNN bag alone is small.",
    )
    _add_formatted_paragraph(
        doc,
        f"Deep ensembling also corrected severe single-seed miscalibration on unseen drugs. Every calibration figure in this paragraph is a twin-clean-build value and is therefore comparable only with the twin-clean rows of Table 4, not with the structure-keyed scaffold figures reported above. The 3 checkpoints bagged here are the ones the prototype API actually serves, namely the deployed cold-start run and 2 robustness replicates (per-seed test AUROC {N['servedBagSeedAurocs']}), which is a different training run from the {N['ensColdSeeds']}-seed benchmark grid behind Table 4 and the blend above (per-seed {N['benchBagSeedAurocs']}). Both bags are scored on the identical {N['ensColdTestRows']}-pair twin-clean cold-start test fold, so the served 3-seed bag exceeding the {N['ensColdSeeds']}-seed benchmark bag ({N['bagThreeAuroc']} vs {N['ensColdGnnBag']}) reflects which checkpoints were deployed rather than an effect of bag size. Relative to a single seed-42 twin-clean cold-start model (AUROC {N['seedFortyTwoRawAuroc']}, Brier score {N['seedFortyTwoRawBrier']}, 10-bin expected calibration error [ECE] {N['seedFortyTwoRawEce']}), a 3-seed GNN bag raised AUROC to {N['bagThreeAuroc']}, lowered Brier score to {N['bagThreeBrier']}, and cut ECE more than twofold to {N['bagThreeEce']}; adding the 3-seed XGBoost blend further reduced Brier score by {N['bagThreeBlendBrierDrop'].lstrip('−-')} (AUROC {N['bagThreeBlendAuroc']}).",
    )

    _add_jmir_figure(
        doc,
        "fig2_head_to_head_and_complementarity.png",
        "Figure 2.",
        "Head-to-head benchmark and representation complementarity. (A) Multi-seed test AUROC (mean ± 95% CI) comparing PharmaGNN, SSI-DDI, GMPNN-CS, and symmetric extended-connectivity fingerprint (ECFP4)+XGBoost on the zero-defect structure-keyed cold-start and Bemis-Murcko scaffold splits. (B) Low error correlation between PharmaGNN and ECFP4+XGBoost enables a 50/50 ensemble to significantly beat both 5-seed bags on twin-clean inductive splits.",
    )

    doc.add_heading("Explainability Evaluation: Deletion Fidelity Versus CYP450 Structural Alerts", level=3)
    _add_formatted_paragraph(
        doc,
        f"Dual-axis attribution verification exposed a sharp dissociation between mathematical faithfulness and biochemical alignment (Table 5 and Figure 3). Masking the top-3 highest-attributed atoms shifted predicted interaction probabilities substantially more than masking 3 random atoms or the bottom-3 atoms across every scenario: mean |Δp̂| = {N['delTopRand']} vs {N['delRndRand']} on random (beating random in {N['delBeatRand']}% of molecules), {N['delTopCold']} vs {N['delRndCold']} on cold-start ({N['delBeatCold']}%), and {N['delTopScaf']} vs {N['delRndScaf']} on scaffolds ({N['delBeatScaf']}%). Because each molecule contributes a matched triple, we tested those contrasts as paired comparisons rather than as differences of independent means: the mean paired advantage of top-3 over random-3 masking was {N['delPairedDiffRand']} (95% CI {N['delPairedCiRand']}; Wilcoxon signed-rank *P*{p_del_rand}) across {N['delNRand']} random-split molecules, {N['delPairedDiffCold']} ({N['delPairedCiCold']}; *P*{p_del_cold}) across {N['delNCold']} cold-start molecules, and {N['delPairedDiffScaf']} ({N['delPairedCiScaf']}; *P*{p_del_scaf}) across {N['delNScaf']} scaffold molecules, with every 95% CI excluding 0; the top-3 versus bottom-3 contrast was likewise significant on all 3 splits (largest *P*{p_del_bot_max}). Thus, the gradient saliency attributions faithfully tracked internal model sensitivity, although the per-molecule win rate over random masking stayed near two-thirds, so faithfulness holds on average rather than molecule by molecule.",
    )
    _add_formatted_paragraph(
        doc,
        f"When those same top-5 attributed atoms were evaluated against the same 10 author-curated CYP450 reactive and inhibitory SMARTS motifs, however, hit rates fell at or below each molecule's chance baseline on every split: random {N['smartsHitRand']} vs chance {N['smartsChanceRand']} (lift {N['smartsLiftRand']}, *n*={N['smartsNRand']}), cold-start {N['smartsHitCold']} vs {N['smartsChanceCold']} (lift {N['smartsLiftCold']}, *n*={N['smartsNCold']}), and scaffold {N['smartsHitScaf']} vs {N['smartsChanceScaf']} (lift {N['smartsLiftScaf']}, *n*={N['smartsNScaf']}). High deletion fidelity therefore did not imply recovery of pharmacokinetic binding motifs. Rescoring the structure-keyed scaffold checkpoint on its own test fold reproduced the dissociation after the rebuild ({N['skSmartsN']} scored molecules: hit rate {N['skSmartsHit']} vs chance {N['skSmartsChance']}, lift {N['skSmartsLift']}; {N['skSmartsBelow']} of {N['skSmartsN']} molecules below their own chance baseline), so the negative result reflects the attribution-to-motif relationship rather than the superseded dataset build. Stratifying by documented mechanism did not rescue the panel; it inverted the expectation. Pairs whose DrugBank template names metabolism or serum concentration carried a *more* negative lift than the remaining pairs on every split: {N['smartsPkLiftRand']} (*n*={N['smartsPkNRand']} molecules) versus {N['smartsOtherLiftRand']} (*n*={N['smartsOtherNRand']}) on random (difference {N['smartsStratDiffRand']}, Mann-Whitney *P*{p_smarts_strat_rand}), {N['smartsPkLiftCold']} (*n*={N['smartsPkNCold']}) versus {N['smartsOtherLiftCold']} (*n*={N['smartsOtherNCold']}) on cold-start ({N['smartsStratDiffCold']}, *P*{p_smarts_strat_cold}), and {N['smartsPkLiftScaf']} (*n*={N['smartsPkNScaf']}) versus {N['smartsOtherLiftScaf']} (*n*={N['smartsOtherNScaf']}) on scaffolds ({N['smartsStratDiffScaf']}, *P*{p_smarts_strat_scaf}). Within the pharmacokinetic stratum the shortfall against chance was significant on all 3 splits (largest Wilcoxon *P*{p_smarts_pk_max}). The negative enrichment is therefore not an artifact of pharmacodynamic pairs diluting a pharmacokinetic signal: the motifs that could in principle explain a metabolic interaction are precisely the ones these attributions avoid.",
    )

    _add_jmir_table(
        doc,
        caption="Table 5. Two-axis explainability verification across scenarios: perturbation deletion fidelity (*k*=3 masked atoms) versus cytochrome P450 SMARTS alert enrichment (top-5 attributed atoms on positive pairs).^a^",
        headers=["Split scenario (deletion *n*)", "Deletion top-3 |Δp̂|", "Deletion rand-3 |Δp̂|", "Deletion bot-3 |Δp̂|", "Beats rand. / bot., %", "SMARTS hit rate", "SMARTS chance", "Lift (*n*)"],
        rows=[
            [f"Random ({N['delNRand']})", N["delTopRand"], N["delRndRand"], N["delBotRand"], f"{N['delBeatRand']} / {N['delBeatBotRand']}", N["smartsHitRand"], N["smartsChanceRand"], f"{N['smartsLiftRand']} ({N['smartsNRand']})"],
            [f"Cold-start ({N['delNCold']})", N["delTopCold"], N["delRndCold"], N["delBotCold"], f"{N['delBeatCold']} / {N['delBeatBotCold']}", N["smartsHitCold"], N["smartsChanceCold"], f"{N['smartsLiftCold']} ({N['smartsNCold']})"],
            [f"Scaffold ({N['delNScaf']})", N["delTopScaf"], N["delRndScaf"], N["delBotScaf"], f"{N['delBeatScaf']} / {N['delBeatBotScaf']}", N["smartsHitScaf"], N["smartsChanceScaf"], f"{N['smartsLiftScaf']} ({N['smartsNScaf']})"],
        ],
        footnote=f"^a^Deletion columns report mean |Δp̂| over the molecule count given in the first column; the beats column gives the share of those molecules in which top-3 masking moved the predicted probability more than random-3 and more than bottom-3 masking, respectively. The paired contrasts behind those shares (mean difference, {N['delPairedResamples']}-replicate percentile bootstrap CI, Wilcoxon signed-rank test) are reported in the text. SMARTS columns score the top-5 attributed atoms of positive pairs against the 10-motif author-curated cytochrome P450 panel, and chance is the per-molecule expected hit rate under uniform atom selection. CI: confidence interval; SMARTS: SMILES arbitrary target specification; SMILES: Simplified Molecular-Input Line-Entry System.",
        col_widths=[0.85, 0.80, 0.82, 0.78, 0.72, 0.80, 0.78, 0.95],
        font_size=8.5,
    )

    _add_jmir_table(
        doc,
        caption="Table 6. The 10 author-curated cytochrome P450 (CYP450) structural alert patterns scored on the biochemical-alignment axis, printed verbatim from the served explainer.^a^",
        headers=["Target isoform", "Structural motif", "SMARTS pattern"],
        rows=[
            [enzyme, motif, smarts.replace("*", r"\*")]
            for enzyme, motif, smarts in cyp_panel(REPO_ROOT)
        ],
        footnote="^a^Patterns are matched against both molecules of a pair and are read as inhibitor-side liability motifs rather than as substrate-side predictions. The panel is author-curated for this prototype: it encodes textbook reactive or inhibitory motifs for the named isoform, no pattern carries a per-motif literature citation, and no pattern was fitted to the training data. Enrichment of the top-5 attributed atoms against this panel is reported in Table 5 and stratified by interaction mechanism in the Results. CYP450: cytochrome P450; SMARTS: SMILES Arbitrary Target Specification.",
        col_widths=[1.05, 1.70, 3.75],
        font_size=8.5,
    )

    doc.add_heading("Edge ONNX Export, INT8 Quantization, and Direct SMILES Latency", level=3)
    _add_formatted_paragraph(
        doc,
        f"Exporting PharmaGNN via PyTorch Dynamo ONNX (opset 18) yielded an {N['onnxSizeKiB']} KiB FP32 graph whose maximum absolute probability difference against PyTorch was {N['onnxParityRealMax']} across {N['onnxParityRealPairs']} real drug pairs per scenario, with {N['onnxParityRealFlips']} risk-band flips and identical AUROC. Dynamic INT8 quantization compressed the artifact by {N['intEightShrinkPct']}% to {N['intEightSizeKiB']} KiB; rescoring each scenario's own INT8 export against its FP32 sibling over that scenario's entire test fold as rebuilt locally under RDKit {N['envRdkit']} ({N['intEightRandomPairs']} random, {N['intEightColdPairs']} cold-start, and {N['intEightScafPairs']} scaffold pairs, the scaffold fold being the partition the exported checkpoint was trained on and {N['intEightScafFoldDelta']} pairs larger than the 5-seed TDC scaffold fold in Table 2) put the largest test AUROC drift at {N['intEightDriftMax']}. Across {N['latSampleN']} real drug pairs (19–{N['latMaxAtoms']} atoms) on a single CPU thread, FP32 ONNX inference required a median of {N['latMedianMs']} ms (mean {N['latMeanMs']} ms, p95 {N['latPFiveMs']} ms, worst-case {N['latMaxMs']} ms on a {N['latMaxAtoms']}-atom pair). Starting directly from raw SMILES input (including steady-state RDKit parsing and 24-feature graph construction at p95 {N['latFeaturizeSteadyPFiveMs']} ms after one-off library initialization), end-to-end screening latency reached median {N['latEtoEMedianMs']} ms and p95 {N['latEtoEPFiveMs']} ms (inset in Figure 3B). Under INT8 weight emulation, atom-level attribution rankings remained stable on average (mean Spearman ρ = {N['rhoMeanRand']}, {N['rhoMeanCold']}, and {N['rhoMeanScaf']}; top-5 Jaccard {N['jaccardRand']}, {N['jaccardCold']}, and {N['jaccardScaf']} across random, cold-start, and scaffold splits), though individual cold-start molecules fell as low as ρ~min~ = {N['rhoMinCold']}.",
    )

    _add_jmir_figure(
        doc,
        "fig3_xai_dissociation_and_edge.png",
        "Figure 3.",
        "Explainability dissociation and edge deployment profile. (A) Perturbation deletion fidelity (k=3) confirms that top-attributed atoms drive model predictions across all splits. (B) The same top-5 attributed atoms fail to enrich cytochrome P450 (CYP450) SMARTS alerts above molecule-specific chance baselines; inset summarizes 300-pair single-thread CPU 32-bit floating-point (FP32) Open Neural Network Exchange (ONNX) latency; the 8-bit integer (INT8) export was assessed for artifact size, AUROC drift, and attribution stability rather than latency.",
    )

    doc.add_heading("External Clinical Feasibility Gates and EHR Multimodal Error Analysis", level=3)
    _add_formatted_paragraph(
        doc,
        f"All 4 pre-specified external clinical feasibility gates failed (Table 7 and Figure 4A). Across TwoSides ({N['tsAllN']} pairs; 98.9% signal saturation), openFDA FAERS Drug Interaction reports ({N['faersIntAllN']} pairs), FAERS fatal interaction reports ({N['faersDeathAllN']} pairs), and MIMIC-IV v3.1 within-patient warfarin INR shifts ({N['mimicInrEvents']} events; {N['mimicInrPartners']} partner drugs), neither PharmaGNN cold-start scores ({N['faersDeathUnseenModel']}–{N['tsUnseenModel']}) nor ground-truth DrugBank interaction status itself ({N['faersIntUnseenKnown']}–{N['tsUnseenKnown']}) cleared the pre-specified AUROC ≥{N['gateYardstickMin']} yardstick. In TwoSides, co-reporting volume log(*n*~AB~) alone attained {N['tsAllVolume']} AUROC across all {N['tsAllN']} evaluated pairs and {N['tsUnseenVolume']} on the {N['tsUnseenN']}-pair unseen-drug slice, confirming observational volume confounding. In MIMIC-IV warfarin INR, positive pharmacological controls (eg, ketorolac, diltiazem, fluconazole, and amiodarone) produced expected INR elevations, yet binary DrugBank status could not rank partners by clinical INR excess (AUROC {N['mimicInrYardstickAuroc']}, Mann-Whitney *P*{p_mimic}). Bootstraps separate decisive failures from uninformative ones, under 2 resampling units ({N['gateBootReps']} replicates each): the evaluated pair, and the endpoint drug drawn dyadically, which is the conservative unit because 1 TwoSides drug alone appears in {N['gateTsHubPairs']} of the {N['tsUnseenN']} unseen-drug pairs spread over {N['gateTsUnseenDrugs']} drugs. All 4 FAERS pair-bootstrap intervals lay entirely below the yardstick, for fatal interaction odds ratios (PharmaGNN {N['faersDeathUnseenModel']}, 95% CI {N['faersDeathUnseenModelCi']}; DrugBank-known {N['faersDeathUnseenKnown']}, 95% CI {N['faersDeathUnseenKnownCi']}) and for 'Drug interaction' reports (PharmaGNN {N['faersIntUnseenModel']}, 95% CI {N['faersIntUnseenModelCi']}; DrugBank-known {N['faersIntUnseenKnown']}, 95% CI {N['faersIntUnseenKnownCi']}), and 3 of those 4 intervals stayed below it when whole drugs rather than pairs were resampled (fatal odds ratios: PharmaGNN {N['faersDeathUnseenModelDrugCi']}, DrugBank-known {N['faersDeathUnseenKnownDrugCi']}; 'Drug interaction' reports: DrugBank-known {N['faersIntUnseenKnownDrugCi']}); the 1 exception is the PharmaGNN 'Drug interaction' arm, whose drug-level interval ({N['faersIntUnseenModelDrugCi']}) crosses the yardstick at its upper bound, so that arm's decisive verdict rests on the pair bootstrap alone. The TwoSides unseen-drug DrugBank-known interval ({N['tsUnseenKnown']}, 95% CI {N['tsUnseenKnownCi']}) and the MIMIC-IV yardstick interval ({N['mimicInrYardstickAuroc']}, 95% CI {N['mimicInrKnownCi']}) were wide enough to include AUROC {N['gateYardstickMin']}, so those 2 endpoints are uninformative at their current sample sizes rather than demonstrably null; drug-level resampling roughly doubles every width (TwoSides unseen-drug DrugBank-known {N['tsUnseenKnownDrugCi']}, PharmaGNN {N['tsUnseenModelDrugCi']}), which widens the uninformative endpoints further without changing any gate verdict. FAERS fatal interaction reports therefore fail decisively under both resampling units, and the FAERS 'Drug interaction' gate also fails decisively under both units on its DrugBank-known arm, with only the PharmaGNN arm of that gate reaching the yardstick at the upper bound of its drug-level interval, while TwoSides unseen-drug and MIMIC-IV warfarin fail without resolving power.",
    )
    _add_formatted_paragraph(
        doc,
        f"Evaluating {N['curatedDemoPairs']} common outpatient drug pairs further revealed that {N['curatedDisagreements']} of {N['curatedRuleHits']} pairs covered by our {N['curatedRuleCount']}-entry clinical rule table disagreed with raw GNN outputs by >0.30 (mean absolute gap {N['curatedMeanGap']}), including safe combinations such as omeprazole + paracetamol (raw {N['curatedOmeParaRaw']} vs clinical {N['curatedOmeParaOverride']}) and ibuprofen + paracetamol (raw {N['curatedParaIbuRaw']} vs clinical {N['curatedParaIbuOverride']}). Likewise, empirical MIMIC-IV v3.1 interaction odds ratio estimation recovered a positive modifier for hepatic impairment (Δ={N['mimicHepaticDelta']}, 95% CI {N['mimicHepaticCi']}), whereas age ≥65 years (Δ={N['mimicAgeDelta']}, 95% CI {N['mimicAgeCi']}) and estimated glomerular filtration rate <60 mL/min/1.73 m^2^ (Δ={N['mimicEgfrDelta']}, 95% CI {N['mimicEgfrCi']}) showed negative shifts driven by inpatient intensive care unit selection confounding.",
    )
    _add_formatted_paragraph(
        doc,
        f"Finally, a targeted diagnostic evaluation of a prototype EHR multimodal fusion pipeline (grafting frozen 64-dimensional GNN embeddings onto MIMIC-IV patient encoders via Feature-wise Linear Modulation [FiLM] conditioning {c('perez2018film')} alongside an 86-class mechanism head) uncovered 4 concrete methodological pitfalls that invalidate naive clinical DDI fusion if left unchecked:",
    )
    for num, head, body in (
        (
            "1. Index-admission discharge-ICD circularity: ",
            "",
            f"Extracting baseline hepatic impairment from the same discharge table (the coded discharge diagnosis table) used to define therapeutic adverse drug event (ADE) outcomes overlapped {N['mimicAuditKSeventyOne']} admissions carrying toxic-liver codes (K71/5733) with 100.0% deterministic target overlap (P[ADE | K71/5733] = 1.00), requiring strict restriction to prior-admission chronic history.",
        ),
        (
            "2. Cross-stage cold-pair leakage: ",
            "",
            f"Flagging test pairs unseen in MIMIC training as 'cold pairs' missed that {N['mimicAuditStageOneOverlapPct']}% of those unique pairs had already appeared in the frozen Stage 1 DrugBank training set, while a patient-only MLP (0.7073) outperformed both concatenated (0.7060) and FiLM-gated (0.6987) multimodal heads on MIMIC-unseen pairs.",
        ),
        (
            "3. Clinician lab-ordering confounding inverting XAI gradients: ",
            "",
            f"Across MIMIC-IV co-prescribed DDI admissions, documented ADE prevalence jumped 3.2× from {N['mimicAuditLabZeroAde']}% when 0/6 baseline laboratory panels were ordered to {N['mimicAuditLabSixAde']}% when 6/6 were ordered (Figure 4B). Conditional on ordering, higher aspartate aminotransferase (AST) and bilirubin values correlated negatively with ADE, causing naive leave-one-feature-out (LOFO) XAI to report inverted clinical correlations (AST *r*={N['mimicAuditAstLofoCorr']}, bilirubin *r*={N['mimicAuditBiliLofoCorr']}) unless value counterfactuals (mask=1) are disentangled from observation-mask counterfactuals (mask=0).",
        ),
        (
            "4. Commutative fusion breaking directional multiclass mechanisms: ",
            "",
            f"While symmetric fusion [u~A~ ⊙ u~B~ || |u~A~ − u~B~|] guarantees exact commutativity for undirected binary DDI existence, {N['mimicAuditDirectionalTemplates']} of {N['mimicAuditTotalTemplates']} (91.9%) DrugBank interaction templates are directional (perpetrator #Drug1 vs victim #Drug2), rendering symmetric multiclass heads mathematically ill-posed unless paired with an order-sensitive directional head [u~A~ || u~B~ || u~A~ ⊙ u~B~ || u~A~ − u~B~]. In addition, exact lowercase string matching dropped {N['mimicAuditRxDropPct']}% of MIMIC prescriptions (including insulin, acetaminophen, heparin, and salt-formulated opioids or beta-blockers) prior to salt and synonym normalization.",
        ),
    ):
        p = _add_formatted_paragraph(doc, body, italic_prefix=num, space_after=4)
        p.paragraph_format.left_indent = Inches(0.25)

    _add_jmir_table(
        doc,
        caption=f"Table 7. Pre-specified external clinical feasibility gates (minimum yardstick: ground-truth DrugBank-known AUROC ≥{N['gateYardstickMin']}).^a^",
        headers=["External clinical endpoint", "Slice (pairs/signals)", "PharmaGNN AUROC (95% CI)", "DrugBank-known AUROC (95% CI)", "Gate status"],
        rows=[
            [f"TwoSides polypharmacy signals {c('tatonetti2012twosides')}", f"Unseen drug ({N['tsUnseenN']}/{N['tsUnseenSignals']})", f"{N['tsUnseenModel']} ({N['tsUnseenModelCi']})", f"{N['tsUnseenKnown']} ({N['tsUnseenKnownCi']})", f"Fail (vol. {N['tsUnseenVolume']})"],
            [f"openFDA FAERS 'Drug interaction' {c('openfda')}", f"Unseen drug ({N['faersIntUnseenN']}/{N['faersIntUnseenSignals']})", f"{N['faersIntUnseenModel']} ({N['faersIntUnseenModelCi']})", f"{N['faersIntUnseenKnown']} ({N['faersIntUnseenKnownCi']})", "Fail"],
            [f"openFDA FAERS fatal interaction OR {c('openfda')}", f"Unseen drug ({N['faersDeathUnseenN']}/{N['faersDeathUnseenSignals']})", f"{N['faersDeathUnseenModel']} ({N['faersDeathUnseenModelCi']})", f"{N['faersDeathUnseenKnown']} ({N['faersDeathUnseenKnownCi']})", "Fail"],
            [f"MIMIC-IV v3.1 warfarin Δln(INR) {c('johnson2023mimiciv')}", f"Partners ({N['mimicInrPartners']}/{N['mimicInrKnown']} known)", "Stopped by gate", f"{N['mimicInrYardstickAuroc']} ({N['mimicInrKnownCi']}; *P*{p_mimic})", "Fail"],
        ],
        col_widths=[1.70, 1.15, 1.30, 1.40, 0.95],
        font_size=9.5,
        footnote=f"^a^Signals are the pairs meeting each endpoint's pre-specified signal rule, so the slice column reads evaluated pairs/signal-positive pairs; for the MIMIC-IV gate the unit is the warfarin partner drug and the second count is the DrugBank-known partners. The warfarin row prints the published yardstick AUROC; its interval was recomputed from the archived per-partner summary table, whose rounded excess values move the point estimate by 0.0002. CIs are {N['gateBootReps']}-replicate percentile bootstraps that resample the evaluated pairs (partner drugs for MIMIC-IV), recomputed in runs_local/external_gate_cis.json; the conservative drug-level intervals, which resample endpoint drugs dyadically and are reported in the text, are roughly twice as wide and leave every gate verdict unchanged, although the PharmaGNN arm of the FAERS 'Drug interaction' gate then reaches the yardstick at its upper bound. The MIMIC-IV row reports the DrugBank-known-versus-excess-ln(INR) yardstick, which stopped the gate before PharmaGNN scores were evaluated. AUROC: area under the receiver operating characteristic curve; CI: confidence interval; FAERS: US Food and Drug Administration Adverse Event Reporting System; INR: international normalized ratio; OR: odds ratio.",
    )

    _add_jmir_figure(
        doc,
        "fig4_external_gates_and_mimic_audit.png",
        "Figure 4.",
        f"External clinical feasibility gates and MIMIC-IV observational confounding. (A) All 4 independent real-world endpoints fail the pre-specified DrugBank-known AUROC ≥{N['gateYardstickMin']} gate, while co-reporting volume alone reaches {N['tsUnseenVolume']} on the same unseen-drug slice. (B) Documented inpatient adverse drug event (ADE) rate increases 3.2× with the number of baseline laboratory panels ordered in MIMIC-IV v3.1, illustrating clinician acuity and ordering confounding.",
    )

    # =====================================================================
    # DISCUSSION (Official JMIR template order: Principal Results, Limitations, Comparison With Prior Work, Conclusions)
    # =====================================================================
    doc.add_heading("Discussion", level=2)

    doc.add_heading("Principal Results", level=3)
    _add_formatted_paragraph(
        doc,
        f"Our end-to-end evaluation demonstrates that benchmark hygiene and scenario-matched splitting alter conclusions about molecular graph learning for DDI prediction. On the widely used uniform-negative TDC DrugBank DDI table, structural twins, contradictory labels, and hub-degree imbalance create a dual illusion: Scenario 1 random-split AUROC ({N['gnnRandMean']}) appears near-perfect despite a structure-free degree baseline reaching {N['degAurocRand']}, while Scenario 2 cold-start and Scenario 3 scaffold comparisons make a 2D GNN appear statistically indistinguishable from ECFP4+XGBoost. Removing those defects via stereo-insensitive structure keying and degree-matched negative sampling reverses that second conclusion: circular fingerprints suffer twice as large a drop as graph message passing, unmasking a statistically significant {N['skWelchColdDiff']} to {N['ssWelchXgbDiff']} AUROC gain (*P*≤.006) for PharmaGNN over ECFP4+XGBoost across seeds on both unseen drugs and unseen Bemis-Murcko scaffolds. Because PharmaGNN predicts directly from arbitrary raw SMILES strings without knowledge-graph lookup, that advantage over circular fingerprints applies to screening compounds absent from the training catalog, and it is the one scaffold margin that also holds on the {N['rbTestRows']} test pairs in which both drugs carry a ring system ({N['rbXgbDiff']} AUROC). It does not extend to the ranking among substructure GNNs: on those same ring-bearing pairs PharmaGNN's margins over SSI-DDI and GMPNN-CS are indistinguishable from 0, and a dyadic bootstrap resampling whole Bemis-Murcko series widens all 3 scaffold intervals to include 0. The cold-start gain carries the same caveat one level up: resampling whole test drugs rather than test pairs widens the cold-start GNN-versus-fingerprint intervals to include 0 as well, so both advantages are established within fixed partitions rather than across resampled chemistry. The scaffold-level ranking among substructure GNNs is therefore a within-fold result on 1 fixed partition whose largest key is the ring-free class, whereas the advantage over circular fingerprints reproduces across {N['scafCvFolds']} scaffold-disjoint folds of the same table ({N['scafCvDiff']} AUROC, 95% CI {N['scafCvDiffCi']}, *P*{N['scafCvP']}), including when ring-free chemistry is dropped altogether. Head-to-head training of SSI-DDI and GMPNN-CS on identical clean splits also shows that architectural differences among compact 2D substructure GNNs are modest compared with the impact of data hygiene and ensembling with fingerprints.",
    )

    doc.add_heading("Limitations", level=3)
    _add_formatted_paragraph(
        doc,
        f"Seven limitations bound this study. First, all evaluated GNNs operate on 2D topological graphs without continuous 3D conformers or stereochemical edge descriptors; chiral enantiomers collapse to identical graphs. Second, our head-to-head external GNN baselines (SSI-DDI and GMPNN-CS) were re-implemented in a unified PyTorch framework using identical {N['nAtomFeatures']}-dimensional atom descriptors and exact commutativity to isolate architectural effects rather than external pre-training or heterogeneous knowledge graphs; that harness now runs PharmaGNN's own training configuration (batch size 256, learning rate 10⁻³, early-stopping patience 10, 60-epoch cap) across the same {N['ssScafSeeds']} seeds, so GNN-versus-GNN margins are conditional on 1 shared configuration, developed on PharmaGNN, rather than on per-architecture tuning. The ECFP4+XGBoost baseline likewise ran at fixed library defaults (300 trees, maximum depth 6, learning rate 0.1) with no hyperparameter search, no fingerprint-radius or bit-length sweep, and no class-weight tuning, so the fingerprint arm is a reasonable untuned reference rather than the strongest attainable gradient-boosted model. Within PharmaGNN itself we report no component ablation: the 4-head GATv2 attention, the soft substructure pooling, and the bi-directional cross-attention module were evaluated only as 1 fixed architecture, so no result here attributes the observed margins to any individual component, and a plain GATv2 encoder with mean pooling was not run as a control. Third, our curated clinical override evaluation covers {N['curatedRuleCount']} well-established outpatient drug pairs rather than an exhaustive hospital formulary. Fourth, because all 4 external clinical gates failed at the binary DrugBank label ceiling, PharmaGNN should be regarded strictly as an edge-ready pre-clinical screening and methodological evaluation framework rather than an autonomous clinical prescribing tool. Fifth, the served MIMIC-IV clinical risk bands represent the validation median and 90th percentile of a single selected seed (Medium ≥{N['mimicBandMediumServed']}, High ≥{N['mimicBandHighServed']}) rather than a seed-averaged operating point: across {N['mimicBandSeeds']} FiLM-gated seeds the same quantiles span {N['mimicBandMediumRange']} (median: {N['mimicBandMediumMean']}, SD {N['mimicBandMediumSd']}) and {N['mimicBandHighRange']} (90th percentile: {N['mimicBandHighMean']}, SD {N['mimicBandHighSd']}), and the deployed seed sits at the upper end of both ranges, so the shipped bands are the least alarming of the 3 and a re-seeded deployment would shift borderline patients upward rather than downward in risk. Sixth, RDKit returns an empty Murcko scaffold for any molecule without a ring system, so the Bemis-Murcko regime collapses every ring-free drug into 1 scaffold key whose hash placed it in the test fold: {N['scafAcyclicDrugs']} of {N['scafUniqueDrugs']} drugs ({N['scafAcyclicDrugPct']}%) are ring-free, yet they occur in {N['scafAcyclicTestRows']} of the {N['skTestScaf']} scaffold test pairs ({N['scafAcyclicTestPct']}%, of which {N['scafAcyclicBothRows']} pairs [{N['scafAcyclicBothPct']}%] are ring-free on both sides) and in no training pair. The scaffold AUROC reported here therefore measures transfer to a test fold dominated by ring-free chemistry as much as transfer to unseen ring systems, and it is not directly comparable with scaffold results computed on datasets where ring-free compounds are excluded or distributed across folds. Restricting the fold to ring-bearing pairs (reported above) leaves PharmaGNN ahead of circular fingerprints but statistically indistinguishable from the 2 external substructure GNNs, and the 2-way dyadic scaffold-cluster bootstrap places 0 inside all 3 scaffold margins. Repeating the fingerprint comparison across {N['scafCvFolds']} scaffold-disjoint folds of the same table recovers the same margin under both ringless protocols (Results), so that contrast is not specific to this fold, although those folds share training chemistry and therefore understate the variance a fully independent replication would show; the ranking among the 3 substructure GNNs was not re-run per fold and should still be read as evidence about seed stability on 1 fixed, scaffold-imbalanced fold rather than as an estimate of the margin expected on a newly drawn chemical series. Seventh, every split reported here is balanced 1:1 by construction, which is a synthetic prevalence: real co-prescribed pairs interact far less often than half the time, so the AUPRC values referenced to a 0.50 baseline overstate the precision any deployed threshold would achieve on an unselected formulary, and the risk bands inherit that mismatch. The negatives themselves are sampled unlabeled pairs rather than verified non-interactions, so an unknown share are undocumented true interactions; under that positive-unlabeled regime both the absolute AUROC values and the degree-matched shortcut correction are estimates against an imperfect negative class rather than against established absence of interaction.",
    )

    doc.add_heading("Comparison With Prior Work", level=3)
    _add_formatted_paragraph(
        doc,
        f"From a translational perspective, our negative findings carry equal weight to our positive ones. First, although explainable deep learning is increasingly emphasized for clinical transparency, perturbation deletion fidelity alone cannot certify explainability in pharmacology: a GNN can rely faithfully on atoms that do not coincide with CYP450 reactive or inhibitory motifs. Second, because binary DrugBank membership itself fails to rank clinical signals in TwoSides, openFDA FAERS, and MIMIC-IV warfarin INR, scaling binary DrugBank classifiers cannot bridge the gap to bedside safety, echoing systematic clinical artificial intelligence reviews that observe high internal diagnostic AUROC alongside substantial risk-of-bias and external-generalization gaps {c('hansun2025tb')}; clinical DDI modeling therefore requires patient-context validation and careful sampling design rather than unstratified molecular lookup. Third, our EHR multimodal error analysis shows that naively fusing molecular embeddings with hospital records introduces discharge-billing circularity, cross-stage entity leakage, clinician lab-ordering confounding, and architectural symmetry violations on directional interaction types. We encoded regression guards for each defect directly into our open-source test suite ({N['testSuiteCount']} passing automated tests) {c('pharmagnnrepo')} so future multimodal clinical studies can build on leak-free, disentangled baselines.",
    )

    doc.add_heading("Conclusions", level=3)
    _add_formatted_paragraph(
        doc,
        f"Scenario-matched evaluation of molecular DDI pipelines clarifies where reported benchmark gains reflect chemical generalization versus topological shortcuts. Eliminating stereo-insensitive duplicates, contradictory labels, and hub-degree bias in TDC DrugBank DDI unmasks an inductive advantage for compact 2D substructure GNNs over circular fingerprints across unseen drugs (Scenario 2) and, on 1 fixed scaffold partition, across unseen Bemis-Murcko scaffolds (Scenario 3), an advantage that survives neither resampling of whole ring systems at the scaffold level nor resampling of whole drugs at the cold-start level, while allowing direct raw SMILES prediction in FP32 ONNX form on 1 CPU thread ({N['latPFiveMs']} ms p95 graph inference and {N['latEtoEPFiveMs']} ms p95 end-to-end from raw SMILES), with dynamic INT8 quantization compressing the same graph to {N['intEightSizeKiB']} KiB. Simultaneously, the failure of CYP450 SMARTS enrichment, the uniform failure of 4 independent external clinical feasibility gates, and 4 recurring EHR multimodal pitfalls establish concrete verification standards required before translating in-silico DDI models into clinical decision support.",
    )

    # =====================================================================
    # JMIR BACK MATTER DECLARATIONS (Separate Heading 3 sections in JMIR order)
    # =====================================================================
    doc.add_heading("Acknowledgments", level=3)
    _add_formatted_paragraph(
        doc,
        f"The authors gratefully acknowledge the Department of Informatics, Universitas Multimedia Nusantara (UMN), Tangerang, Indonesia, for institutional academic support, research facilitation, and supervision throughout this work, and thank the PhysioNet team for maintaining credentialed access to MIMIC-IV v3.1 {c('goldberger2000physionet')}.",
    )

    doc.add_heading("Funding", level=3)
    _add_formatted_paragraph(
        doc,
        "This work was supported by institutional academic resources from Universitas "
        "Multimedia Nusantara (UMN), Tangerang, Indonesia, which will also cover the "
        "article processing fee for this publication. No external grant number applies.",
    )

    doc.add_heading("Conflicts of Interest", level=3)
    _add_formatted_paragraph(doc, "None declared.")

    doc.add_heading("Data Availability", level=3)
    _add_formatted_paragraph(
        doc,
        f"Public chemical and pharmacovigilance datasets analyzed during this study are openly available through Therapeutics Data Commons {c('huang2021tdc')}, DrugBank {c('wishart2018drugbank')}, TwoSides {c('tatonetti2012twosides')}, and openFDA FAERS {c('openfda')}. Electronic health record analyses used MIMIC-IV v3.1 {c('johnson2024mimicivphysionet')} under credentialed PhysioNet access; per the PhysioNet Data Use Agreement, row-level patient records cannot be redistributed and only aggregate statistics with small-cell suppression (*n*<11) are reported. All source code, structure-keyed dataset rebuild scripts, head-to-head GNN baseline runners, ONNX export benchmarks, figure generation scripts, and {N['testSuiteCount']} automated regression tests are openly available under the MIT License in the project GitHub repository {c('pharmagnnrepo')}. A hosted demonstration {c('pharmagnndemo')} replays the stage 1 molecular scores for every ordered pair of a 20-drug catalog, together with the checksums of the checkpoint and ONNX export that produced them, and runs the MIMIC-IV patient-context fusion head and the 2-to-5 drug regimen screen live on top of those replayed scores; scoring arbitrary SMILES strings and the full 1,726-drug catalog require the local API in the repository.",
    )

    doc.add_heading("Authors' Contributions", level=3)
    _add_formatted_paragraph(
        doc,
        "AA conceived the study, designed experiments, and drafted the manuscript. ARS performed data curation, software validation, and visualization. KVWS developed the GNN/ONNX codebase, conducted the statistical and EHR evaluations, and revised the manuscript. VAZ curated clinical pharmacological references and validated external gates. DA supervised the research, reviewed methodology, and edited the final manuscript. All authors read and approved the final manuscript.",
    )

    doc.add_heading("Abbreviations", level=3)
    abbreviations = [
        ("ADE", "adverse drug event"),
        ("API", "application programming interface"),
        ("AST", "aspartate aminotransferase"),
        ("AUPRC", "area under the precision-recall curve"),
        ("AUROC", "area under the receiver operating characteristic curve"),
        ("CYP450", "cytochrome P450"),
        ("DDI", "drug-drug interaction"),
        ("DUA", "Data Use Agreement"),
        ("ECE", "expected calibration error"),
        ("ECFP4", "extended-connectivity fingerprint of diameter 4"),
        ("EHR", "electronic health record"),
        ("FAERS", "FDA Adverse Event Reporting System"),
        ("FDA", "Food and Drug Administration"),
        ("FiLM", "Feature-wise Linear Modulation"),
        ("FP32", "32-bit floating-point"),
        ("GATv2", "Graph Attention Network v2"),
        ("GNN", "graph neural network"),
        ("ICD", "International Classification of Diseases"),
        ("InChIKey", "International Chemical Identifier Key"),
        ("INR", "international normalized ratio"),
        ("INT8", "8-bit integer"),
        ("IRB", "institutional review board"),
        ("LOFO", "leave-one-feature-out"),
        ("MIMIC-IV", "Medical Information Mart for Intensive Care IV"),
        ("MLP", "multilayer perceptron"),
        ("ONNX", "Open Neural Network Exchange"),
        ("SMARTS", "SMILES Arbitrary Target Specification"),
        ("SMILES", "Simplified Molecular-Input Line-Entry System"),
        ("TDC", "Therapeutics Data Commons"),
        ("XAI", "explainable artificial intelligence"),
    ]
    for abbr, full in abbreviations:
        _add_formatted_paragraph(doc, f"{abbr}: {full}", space_after=1.5, font_size=10.0)

    doc.add_heading("Use of Generative Artificial Intelligence", level=3)
    _add_formatted_paragraph(
        doc,
        "During the preparation of this manuscript and supporting codebase, the authors used generative artificial intelligence coding and writing assistants—Claude (Opus 5 via Claude Code 2.1, from Anthropic, 2026), Gemini (Gemini 4 via Google Antigravity 1.6, from Google, 2026), and ChatGPT (GPT-5 via chatgpt.com, from OpenAI, 2026)—strictly for English language polishing, document formatting, and code refactoring and unit-test scaffolding. No generative artificial intelligence tool was used to fabricate experimental data, model training runs, statistical analyses, or scientific conclusions; all analyses and assertions were executed, audited, and verified by the authors, who take full responsibility for the content of this publication.",
    )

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
