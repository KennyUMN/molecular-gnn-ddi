"""Canonical number map for the UAS deck.

Every value carries the file it came from, and the deck prints that source in the
slide footer. Values that live in a run JSON are read from it; the rest are
quoted from the README headline table and AUDIT_REPORT, with the source named.
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

SEED_VARIANCE = "runs_kaggle/seed_variance.json"
XGB_SEEDS = "runs_kaggle/baseline_ecfp4_xgb_seeds.json"
EDA = "data/eda_stats.json"
ONNX = "runs_kaggle/onnx_latency.json"
THRESHOLD = "runs_kaggle/decision_threshold.json"
SHORTCUT = "runs_kaggle/shortcut_margin.json"
STRUCTKEYED = "runs_kaggle/seed_variance_structkeyed.json"
DELETION = "data/attribution_deletion_stats.json"
ALERT = "data/attribution_alert_stats.json"
CALIBRATION = "runs_kaggle/calibration_audit.json"
ENSEMBLE = "runs_kaggle/fingerprint_ensemble.json"
TWOSIDES = "data/twosides_validation.json"
FAERS = "data/faers_validation.json"
MIMIC = "data/mimic_inr_validation.json"
MIMIC_MM_STATS = "data/mimic_multimodal_stats.json"
MIMIC_MM_RES = "data/mimic_multimodal_results.json"
CONFUSION_MATRICES = "data/confusion_matrices.json"
MULTIMODAL_XAI = "data/multimodal_xai.json"
MC_COLD = "runs_kaggle_multiclass/cold_start/summary.json"
MC_RAND = "runs_kaggle_multiclass/random/summary.json"
REBUILD = "data/structure_keyed_rebuild_stats.json"
AUDIT = "AUDIT_REPORT.md"
README = "README.md"


def load(rel):
    with open(os.path.join(ROOT, rel)) as handle:
        return json.load(handle)


def fmt(mean, sd, digits=4):
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def build():
    sv = load(SEED_VARIANCE)
    xgb = load(XGB_SEEDS)
    eda = load(EDA)

    def split_block(name):
        block = sv[name]
        return {
            "auroc": block["auroc"]["mean"],
            "auroc_sd": block["auroc"]["sd"],
            "auprc": block["auprc"]["mean"],
            "acc": block["accuracy"]["mean"],
            "f1": block["f1"]["mean"],
            "n": block["auroc"]["n"],
            "seeds": block["seeds"],
            "per_seed": block["per_seed_auroc"],
            "train_rows": block["train_rows"][0],
            "test_rows": block["test_rows"][0],
        }

    mm_stats = load(MIMIC_MM_STATS)
    mm_res = load(MIMIC_MM_RES)
    mm_splits = mm_stats["splits_patient_disjoint"]
    mm_best = mm_res["selected_best_hybrid"]
    mc_cold_raw = load(MC_COLD)
    mc_rand_raw = load(MC_RAND)

    def _mc_block(raw):
        t = raw["test"]
        return {
            "n_params": raw["n_params"],
            "auroc": t["auroc"],
            "auprc": t["auprc"],
            "top1": t["type_top1_acc"],
            "top3": t["type_top3_acc"],
            "top5": t["type_top5_acc"],
            "macro_f1": t["type_macro_f1"],
            "weighted_f1": t["type_weighted_f1"],
            "joint87_acc": t["joint87_acc"],
            "n_present_classes": t["n_present_classes"],
        }

    numbers = {
        "splits": {k: split_block(k) for k in ("cold_start", "scaffold", "random")},
        "multiclass": {
            "cold_start": _mc_block(mc_cold_raw),
            "random": _mc_block(mc_rand_raw),
        },
        "multimodal": {
            "admissions": mm_stats["total_admissions_with_overlapping_ddi"],
            "ade_admissions": mm_stats["total_admissions_with_overlapping_ddi_and_ade"],
            "ade_rate": mm_stats["admission_ade_rate"],
            "unique_pairs": mm_stats["unique_interacting_pairs_in_mimic"],
            "total_patients": (
                mm_splits["train"]["unique_patients"]
                + mm_splits["val"]["unique_patients"]
                + mm_splits["test"]["unique_patients"]
            ),
            "train_samples": mm_splits["train"]["samples"],
            "val_samples": mm_splits["val"]["samples"],
            "test_samples": mm_splits["test"]["samples"],
            "test_patients": mm_splits["test"]["unique_patients"],
            "cold_pair_samples": mm_stats["test_cold_pair_subset"]["samples"],
            "ablation": {
                arm: {
                    "test_auroc_mean": v["test_auroc_mean"],
                    "test_auroc_std": v["test_auroc_std"],
                    "test_auprc_mean": v["test_auprc_mean"],
                    "test_auprc_std": v["test_auprc_std"],
                    "test_cold_pair_auroc_mean": v["test_cold_pair_auroc_mean"],
                    "test_partial_age_egfr_auroc_mean": v["test_partial_age_egfr_auroc_mean"],
                }
                for arm, v in mm_res["ablation_summary"].items()
            },
            "best": {
                "arm": mm_best["arm"],
                "seed": mm_best["seed"],
                "trainable_params": mm_best["metrics"]["trainable_params"],
                "test_auroc": mm_best["metrics"]["test"]["auroc"],
                "test_auprc": mm_best["metrics"]["test"]["auprc"],
                "test_brier": mm_best["metrics"]["test"]["brier"],
                "test_ece": mm_best["metrics"]["test"]["ece"],
                "cold_pair_auroc": mm_best["metrics"]["test_cold_pair"]["auroc"],
                "cold_pair_auprc": mm_best["metrics"]["test_cold_pair"]["auprc"],
                "partial_auroc": mm_best["metrics"]["test_partial_age_egfr_only"]["auroc"],
                "thresholds": mm_best["risk_thresholds"],
            },
        },
        "xgb": {
            k: {"auroc": xgb[k]["auroc_mean"], "sd": xgb[k]["auroc_sd"],
                "n_test": xgb[k]["n_test"]}
            for k in xgb
        },
        "welch": sv["cold_start"]["vs_ecfp4_xgb"]["welch"],
        "welch_crit": sv["cold_start"]["vs_ecfp4_xgb"]["t_critical_0.05"],
        "welch_scaffold": sv["scaffold"].get("vs_ecfp4_xgb", {}).get("welch"),
        "eda": {
            "pairs": eda["n_rows"],
            "pos": eda["n_pos"],
            "neg": eda["n_neg"],
            "drugs": eda["n_drugs"],
            "heavy_atoms_median": eda["heavy_atoms"]["median"],
            "element_share": eda["element_share_pct"],
        },
        "onnx": {k: v["single_thread_ms_per_pair"] for k, v in load(ONNX).items()},
        "threshold": {
            split: {
                "checkpoint": entry["checkpoint"],
                "test_auroc": round(entry["test_auroc"], 4),
                "fixed_f1": round(entry["fixed_half"]["f1"], 4),
                "tuned_threshold": entry["validation_tuned"]["threshold"],
                "tuned_f1": round(entry["validation_tuned"]["f1"], 4),
            }
            for split, entry in load(THRESHOLD)["splits"].items()
        },
        "shortcut": load(SHORTCUT),
        "rebuild": load(REBUILD),
        "structkeyed": {
            k: {"auroc": v["auroc"]["mean"], "sd": v["auroc"]["sd"]}
            for k, v in load(STRUCTKEYED).items()
        },
        "deletion": {
            k: {"top": v["mean_abs_prob_change_top_k"],
                "rand": v["mean_abs_prob_change_random_k"]}
            for k, v in load(DELETION).items()
        },
        "alert": {
            k: {"hit": v["mean_alert_hit_rate"], "chance": v["mean_chance_hit_rate"]}
            for k, v in load(ALERT).items()
        },
        "calibration": {
            k: {"ece": v["ece"], "mce": v["max_calibration_error"]}
            for k, v in load(CALIBRATION).items() if isinstance(v, dict)
        },
        "ensemble": {
            k: {"gnn": v["gnn_bag"]["auroc"], "xgb": v["xgb_bag"]["auroc"],
                "blend": v["blend_50_50"]["auroc"],
                "err_corr": v["absolute_error_correlation"]}
            for k, v in load(ENSEMBLE).items()
        },
        "external": {
            "twosides": load(TWOSIDES)["yardstick_all_pairs"]["auroc_model"],
            "faers": load(FAERS)["yardstick_all_pairs"]["auroc_model"],
            "mimic": load(MIMIC)["yardstick"]["auroc_known_vs_excess"],
            "yardstick": load(TWOSIDES)["rules"]["yardstick_min_auroc"],
        },
        "cm": load(CONFUSION_MATRICES),
        "xai": load(MULTIMODAL_XAI),
        "src": {
            "splits": SEED_VARIANCE,
            "shortcut": SHORTCUT,
            "rebuild": REBUILD,
            "structkeyed": STRUCTKEYED,
            "deletion": DELETION,
            "alert": ALERT,
            "calibration": CALIBRATION,
            "ensemble": ENSEMBLE,
            "twosides": TWOSIDES,
            "faers": FAERS,
            "mimic": MIMIC,
            "mimic_mm_stats": MIMIC_MM_STATS,
            "mimic_mm_res": MIMIC_MM_RES,
            "cm": CONFUSION_MATRICES,
            "xai": MULTIMODAL_XAI,
            "mc_cold": MC_COLD,
            "mc_rand": MC_RAND,
            "xgb": XGB_SEEDS,
            "eda": EDA,
            "onnx": ONNX,
            "threshold": THRESHOLD,
            "audit": AUDIT,
            "readme": README,
        },
    }
    return numbers


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
