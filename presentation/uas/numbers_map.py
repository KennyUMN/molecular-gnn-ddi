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

    numbers = {
        "splits": {k: split_block(k) for k in ("cold_start", "scaffold", "random")},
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
