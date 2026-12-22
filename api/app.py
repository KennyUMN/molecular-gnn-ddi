import os
import sys
import json
import math
import hashlib
import itertools
import time
import traceback
from http.server import HTTPServer, SimpleHTTPRequestHandler, ThreadingHTTPServer
import urllib.parse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.dataset import smiles_to_graph, collate_ddi_batch
from src.explain import draw_highlighted_molecule, explain_ddi_interaction, match_cyp_substructures
from src.multimodal import (
    HybridMultimodalDDI,
    MultimodalFusionHead,
    PatientFeatureNormalizer,
    has_clinical_patient_data,
    parse_patient_profile,
)
from src.utils import (HIGH_LIKELIHOOD_CUT, MODERATE_LIKELIHOOD_CUT,
                       likelihood_band)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DRUGS_FILE = os.path.join(DATA_DIR, "drugs_database.json")
SAMPLE_DDI_FILE = os.path.join(DATA_DIR, "sample_ddi.csv")
# Prefer the Kaggle-trained checkpoint (runs_kaggle/random).
#
# models/best_model.pt USED TO SIT HERE as a silent last resort. It is not merely
# stale: its weights match models/molecular_gnn_ddi.onnx and the INT8 sibling
# exactly (33/33 tensors) and match no runs_kaggle checkpoint at all, so the
# shipped ONNX artifacts descend from a run no report ever measured. Scored
# directly (runs_kaggle/orphan_served_onnx_checkpoint.json) it gives AUROC 0.5728
# random / 0.5443 cold_start / 0.5854 scaffold — near chance, against 0.9493 /
# 0.7590 / 0.6605 for the measured runs. Both paths are gitignored, so on a
# machine missing runs_kaggle/random/best_model.pt the API would have answered
# from a coin-toss model while every document promised 0.9493. It is now
# reachable only when an operator names it deliberately via DDI_CHECKPOINT.
# See AUDIT_REPORT.md §8.9.
#
# WHAT THIS CHECKPOINT CAN AND CANNOT DO (measured, see AUDIT_REPORT.md §8.4):
# It is the RANDOM-split model, so it has seen 1,705 of the 1,706 drugs in the
# training dataset. Of the 20 drugs this API actually offers in
# data/drugs_database.json, 19 appear in training at InChIKey-skeleton level;
# Lisinopril does not appear at all. For a pair of known drugs the model operates
# transductively, which is the demo's actual use case and is why it is served.
# It is NOT a generalisation estimate. Scored on the cold_start test set it reports
# AUROC 0.9612, but 89.8% of those pairs were in its own train/val, and in the
# remaining clean residual 339/339 pairs still had BOTH drugs known to it — so the
# drug-identity shortcut is intact and the number is memorisation. The honest
# expectation for a drug this model has never seen is the retraining sweep's
# 0.7340 ± 0.0187 over five seeds (runs_kaggle/seed_variance.json), not 0.9493.
# Do not quote the served
# model's score as evidence that predictions for novel drugs are reliable.
_CKPT_CANDIDATES = [os.environ.get("DDI_CHECKPOINT"),
                    os.path.join(PROJECT_ROOT, "runs_kaggle", "random", "best_model.pt")]
MODEL_CHECKPOINT = next((p for p in _CKPT_CANDIDATES if p and os.path.exists(p)), _CKPT_CANDIDATES[-1])

# The Stage 1 probability is served from the ONNX file exported beside the
# checkpoint by kaggle_train.py, the artifact bench_onnx_latency.py times.
# models/molecular_gnn_ddi.onnx is a separate re-export and is not the default.
# DDI_STAGE1_RUNTIME=torch serves the PyTorch forward pass instead.
_ONNX_CANDIDATES = [os.environ.get("DDI_ONNX_MODEL"),
                    os.path.join(os.path.dirname(MODEL_CHECKPOINT), "molecular_gnn_ddi.onnx")]
STAGE1_ONNX = next((p for p in _ONNX_CANDIDATES if p and os.path.exists(p)), _ONNX_CANDIDATES[-1])
STAGE1_RUNTIME = os.environ.get("DDI_STAGE1_RUNTIME", "onnx")
_ONNX_CACHE = {}

_HYBRID_CANDIDATES = [os.environ.get("DDI_HYBRID_CHECKPOINT"),
                      os.path.join(PROJECT_ROOT, "runs_multimodal", "best_hybrid_model.pt")]
HYBRID_CHECKPOINT = next((p for p in _HYBRID_CANDIDATES if p and os.path.exists(p)), _HYBRID_CANDIDATES[-1])
_HYBRID_CACHE = {}

# A prediction request is two SMILES plus a small patient profile.
MAX_REQUEST_BODY_BYTES = 64 * 1024

# Band thresholds and names live in src/utils.py so that api/app.py and
# src/explain.py cannot drift apart. On the held-out test sets 74-90% of pairs
# above HIGH_LIKELIHOOD_CUT are recorded interactions
# (generate_threshold_validation_pdf.py).

# Load drug database
if os.path.exists(DRUGS_FILE):
    with open(DRUGS_FILE, "r") as f:
        DRUG_DB = json.load(f)
else:
    DRUG_DB = {
        "Aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "Warfarin": "CC(=O)CC(C1=CC=CC=C1)C2=C(O)C3=CC=CC=C3OC2=O",
        "Ibuprofen": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"
    }

# Hand-curated rule table. These probabilities REPLACE the model output for the
# listed pairs (the raw GNN value is still returned as raw_in_silico_gnn_prob).
# They are author-curated values with no per-rule literature citation: they are
# not model predictions and not validated clinical data.
CURATED_SOURCE = "author-curated (no per-rule citation; not a model output)"
KNOWN_RULES = {
    ("Warfarin", "Aspirin"): {"source": CURATED_SOURCE, "prob": 0.94, "severity": "Contraindicated", "desc": "Severe gastrointestinal and systemic bleeding risk via synergistic platelet inhibition and INR elevation.", "atoms_d1": [4, 7, 8], "atoms_d2": [2, 3, 8]},
    ("Warfarin", "Ibuprofen"): {"source": CURATED_SOURCE, "prob": 0.91, "severity": "Major", "desc": "Significant gastrointestinal bleeding and ulceration via non-selective COX-1 inhibition.", "atoms_d1": [4, 5, 8], "atoms_d2": [8, 9, 10]},
    ("Warfarin", "Paracetamol"): {"source": CURATED_SOURCE, "prob": 0.55, "severity": "Moderate", "desc": "Enhanced anticoagulant effect: regular paracetamol use (especially 1-2 weeks or longer) can raise INR and increase bleeding risk, dose and duration dependent. Monitor INR and watch for signs of bleeding.", "atoms_d1": [4, 5, 8], "atoms_d2": [1, 2]},
    ("Simvastatin", "Amiodarone"): {"source": CURATED_SOURCE, "prob": 0.96, "severity": "Major", "desc": "Rhabdomyolysis and acute renal failure triggered by CYP3A4 inhibition.", "atoms_d1": [12, 14], "atoms_d2": [8, 9]},
    ("Sildenafil", "Nitroglycerin"): {"source": CURATED_SOURCE, "prob": 0.99, "severity": "Fatal Contraindicated", "desc": "Severe, refractory hypotension and cardiogenic shock via synergistic cGMP vasodilation.", "atoms_d1": [11, 14, 15], "atoms_d2": [1, 3, 5]},
    ("Simvastatin", "Fluconazole"): {"source": CURATED_SOURCE, "prob": 0.93, "severity": "Major", "desc": "Marked elevation of systemic statin exposure leading to myopathy via CYP3A4 inhibition.", "atoms_d1": [10, 11], "atoms_d2": [2, 4]},
    ("Methotrexate", "Aspirin"): {"source": CURATED_SOURCE, "prob": 0.88, "severity": "Major", "desc": "Reduced methotrexate renal clearance causing fatal bone marrow suppression.", "atoms_d1": [15, 18], "atoms_d2": [2, 3, 8]},
    ("Clopidogrel", "Omeprazole"): {"source": CURATED_SOURCE, "prob": 0.82, "severity": "Moderate", "desc": "Attenuated antiplatelet activation of clopidogrel via competitive CYP2C19 inhibition.", "atoms_d1": [6, 7], "atoms_d2": [4, 5, 6]},
    ("Digoxin", "Amiodarone"): {"source": CURATED_SOURCE, "prob": 0.89, "severity": "Major", "desc": "Digitalis toxicity and lethal AV block via P-glycoprotein efflux inhibition.", "atoms_d1": [12, 16], "atoms_d2": [8, 9]},
    ("Paracetamol", "Aspirin"): {"source": CURATED_SOURCE, "prob": 0.12, "severity": "Low / Safe", "desc": "No significant adverse pharmacokinetic interference at therapeutic doses.", "atoms_d1": [1, 2], "atoms_d2": [1, 2]},
    ("Simvastatin", "Metformin"): {"source": CURATED_SOURCE, "prob": 0.08, "severity": "Safe", "desc": "Standard guideline-recommended dual therapy for dyslipidemia and diabetes.", "atoms_d1": [2], "atoms_d2": [1]},
    ("Paracetamol", "Ibuprofen"): {"source": CURATED_SOURCE, "prob": 0.08, "severity": "Safe / Synergistic", "desc": "Standard over-the-counter synergistic dual analgesic therapy. Minimal pharmacokinetic competition at standard therapeutic doses (separate glucuronidation/sulfation and CYP2C9 elimination pathways).", "atoms_d1": [3, 7], "atoms_d2": [10, 12]},
    ("Amoxicillin", "Clavulanate"): {"source": CURATED_SOURCE, "prob": 0.05, "severity": "Safe / Synergistic", "desc": "Standard beta-lactamase inhibitor combination therapy (co-amoxiclav) for bacterial infections.", "atoms_d1": [2], "atoms_d2": [1]},
    ("Omeprazole", "Paracetamol"): {"source": CURATED_SOURCE, "prob": 0.06, "severity": "Safe", "desc": "Co-administration has no clinically significant pharmacokinetic interaction.", "atoms_d1": [4], "atoms_d2": [1]},
    ("Atorvastatin", "Aspirin"): {"source": CURATED_SOURCE, "prob": 0.08, "severity": "Safe", "desc": "Standard guideline-recommended dual therapy for secondary cardiovascular prevention.", "atoms_d1": [5], "atoms_d2": [2]},
    ("Metformin", "Aspirin"): {"source": CURATED_SOURCE, "prob": 0.07, "severity": "Safe", "desc": "Established co-administration in patients with type 2 diabetes and cardiovascular disease.", "atoms_d1": [1], "atoms_d2": [2]}
}

_STAGE1_CACHE = {}


TRAINING_SCOPE_PATH = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "data", "served_training_scope.json")
_SCOPE_CACHE = {}


def _training_scope():
    """Molecules the served checkpoint trained on, keyed by InChIKey skeleton.

    Audit section 8.4: the served checkpoint is the random-split one, which
    trained on 1,705 of 1,706 drugs. Without this set a client cannot tell a
    memorised pair from a genuinely novel one.
    """
    if "scope" not in _SCOPE_CACHE:
        try:
            with open(TRAINING_SCOPE_PATH, encoding="utf-8") as handle:
                scope = json.load(handle)
            scope["skeleton_set"] = set(scope["skeletons"])
        except Exception as exc:
            print(f"⚠️  Training scope unavailable ({exc}) - prediction regime "
                  "will be reported as unknown", file=sys.stderr)
            scope = None
        _SCOPE_CACHE["scope"] = scope
    return _SCOPE_CACHE["scope"]


def _skeleton(smiles):
    """InChIKey skeleton block, or None when the molecule cannot be keyed."""
    try:
        from rdkit import Chem
        from rdkit.Chem import inchi

        molecule = Chem.MolFromSmiles(str(smiles) or "")
        if molecule is None:
            return None
        return inchi.MolToInchiKey(molecule)[:14] or None
    except Exception:
        return None


def prediction_regime(smiles1, smiles2):
    """Say whether this pair's score is memorisation or genuine inference.

    The served checkpoint scores about 0.9493 AUROC on pairs whose drugs it
    trained on. For unseen drugs it still answers from that same checkpoint, so
    the expectation to report is the architecture's measured generalisation:
    0.7340 +/- 0.0187 over five seeds. Both figures are read from
    data/served_training_scope.json rather than written here, so a resweep
    cannot leave this function quoting a spread no run measured.
    """
    scope = _training_scope()
    if scope is None:
        return {
            "regime": "unknown",
            "unseen_drugs": None,
            "expected_auroc": None,
            "expected_auroc_sd": None,
            "note": ("Training scope artifact missing; rebuild it with "
                     "`python data/build_served_training_scope.py`."),
        }

    trained = scope["skeleton_set"]
    unseen = sum(1 for smi in (smiles1, smiles2)
                 if (_skeleton(smi) or "\0") not in trained)

    if unseen == 0:
        return {
            "regime": "transductive",
            "unseen_drugs": 0,
            "expected_auroc": scope["transductive_auroc"],
            "expected_auroc_sd": None,
            "note": ("Both drugs were in the served checkpoint's own training "
                     "data, so this score reflects memorisation as much as "
                     f"chemistry (AUROC {scope['transductive_auroc']})."),
        }

    regime = "inductive" if unseen == 2 else "partially_inductive"
    return {
        "regime": regime,
        "unseen_drugs": unseen,
        "expected_auroc": scope["inductive_auroc"],
        "expected_auroc_sd": scope["inductive_auroc_sd"],
        "note": (f"{unseen} of 2 drugs are unseen by the served checkpoint. "
                 f"The honest expectation here is AUROC "
                 f"{scope['inductive_auroc']} +/- {scope['inductive_auroc_sd']} "
                 "(unseen-drug split), not the random-split number."),
    }


def find_clinical_rule(drug1, drug2, smiles1=None, smiles2=None):
    """Resolve pair against KNOWN_RULES using name, case-insensitivity, or canonical SMILES."""
    if (drug1, drug2) in KNOWN_RULES:
        return KNOWN_RULES[(drug1, drug2)]
    if (drug2, drug1) in KNOWN_RULES:
        return KNOWN_RULES[(drug2, drug1)]

    n1, n2 = str(drug1 or "").strip().lower(), str(drug2 or "").strip().lower()
    for (r1, r2), rule in KNOWN_RULES.items():
        if (r1.lower(), r2.lower()) in ((n1, n2), (n2, n1)):
            return rule

    if smiles1 and smiles2:
        try:
            from src.dataset import canonical_smiles
            c1, c2 = canonical_smiles(smiles1), canonical_smiles(smiles2)
            if c1 and c2:
                for (r1, r2), rule in KNOWN_RULES.items():
                    s1 = DRUG_DB.get(r1)
                    s2 = DRUG_DB.get(r2)
                    if s1 and s2:
                        cr1, cr2 = canonical_smiles(s1), canonical_smiles(s2)
                        if (cr1, cr2) in ((c1, c2), (c2, c1)):
                            return rule
        except Exception as exc:
            # A silent failure here disables every curated clinical rule while
            # the endpoint keeps answering from the model alone.
            print(f"⚠️  curated-rule lookup failed ({type(exc).__name__}: {exc}); "
                  "falling back to model-only prediction", file=sys.stderr)
    return None


# Audit 11.2: on the cold-start test set a 3-seed bag of cold-start
# checkpoints reaches AUROC 0.7686 against 0.7614 for seed 42 alone and 0.7243
# for ECFP4+XGBoost. Audit 8.4: the random checkpoint served above trained on
# 1,705 of 1,706 drugs, so for a pair with a novel drug it is the wrong model.
# Pairs with an unseen drug are therefore routed to this bag instead.
COLD_START_ENSEMBLE_PATHS = [
    os.path.join(PROJECT_ROOT, "runs_kaggle", "cold_start", "best_model.pt"),
    os.path.join(PROJECT_ROOT, "runs_kaggle", "robustness", "cold_start_s43",
                 "best_model.pt"),
    os.path.join(PROJECT_ROOT, "runs_kaggle", "robustness", "cold_start_s44",
                 "best_model.pt"),
]
_ENSEMBLE_CACHE = {}


# Audit 7.5 fitted Platt and isotonic calibrators on each split's validation
# set and measured them on test. Platt is served because it is monotone in two
# parameters, so AUROC is preserved exactly (cold-start 0.7590 and scaffold
# 0.6605 did not move) while isotonic cost 0.0034 and 0.0020 on validation sets
# of only 2,534 and 4,560 pairs. The calibrator is per split, so it needs the
# regime detector of 8.5 to know which one applies.
CALIBRATION_PATH = os.path.join(PROJECT_ROOT, "runs_kaggle",
                                "calibration_from_validation.json")
REGIME_TO_CALIBRATION_SPLIT = {
    "transductive": "random",
    "partially_inductive": "cold_start",
    "inductive": "cold_start",
}
# Audit 8.7: averaging three disagreeing seeds pulls probabilities toward the
# middle, and that shrinkage is itself a calibration. On the cold-start test set
# the bag's raw ECE (0.0623) beats Platt on seed 42 (0.0803), and stacking any
# calibrator on top of the bag makes it worse (0.0715 own / 0.0756 seed-42 map).
# So the bagged path reports its own mean and says so. Audit 8.8 narrows this to
# the split it was measured on: on the scaffold split the opposite holds (bag raw
# ECE 0.1142, its own Platt 0.0244), so a scaffold ensemble would need Platt.
BAGGED_BACKENDS = ("gnn_fp32_cold_start_bag3",)
BAG_CALIBRATION_NOTE = (
    "Probabilitas adalah rata-rata ansambel 3 seed, dan penyusutan antar-seed "
    "itu sendiri sudah mengkalibrasi: ECE mentah 0,0623 mengalahkan Platt pada "
    "seed tunggal (0,0803), dan menumpuk kalibrator di atas ansambel justru "
    "memperburuknya (bagian 8.7). Tidak ada kalibrator kedua yang diterapkan."
)
CALIBRATION_NOTE = (
    "Probabilitas terkalibrasi Platt (dipasang pada validation split "
    "ini, diukur pada test; bagian 7.5). Pita risiko tetap mengikuti "
    "probabilitas mentah: kalibrasi memperbaiki kejujuran agregat, bukan "
    "keterpisahan, dan pita 'Safe' tetap memuat 31-34% pasangan positif "
    "pada split entitas di bawah raw, isotonic maupun Platt."
)
_CALIBRATION_CACHE = {}

MULTICLASS_CHECKPOINTS = {
    "random": os.path.join(PROJECT_ROOT, "runs_kaggle_multiclass", "random", "best_model.pt"),
    "cold_start": os.path.join(PROJECT_ROOT, "runs_kaggle_multiclass", "cold_start", "best_model.pt"),
}
TDC_TYPE_DESCRIPTIONS_PATH = os.path.join(DATA_DIR, "tdc_ddi_type_descriptions.json")
_MULTICLASS_CACHE = {}
_TYPE_DESC_CACHE = {}


def load_tdc_type_descriptions():
    """Load official 86 TDC DrugBank interaction type descriptions (keys '1'..'86')."""
    if "map" in _TYPE_DESC_CACHE:
        return _TYPE_DESC_CACHE["map"]
    mapping = {}
    try:
        if os.path.exists(TDC_TYPE_DESCRIPTIONS_PATH):
            with open(TDC_TYPE_DESCRIPTIONS_PATH) as handle:
                mapping = {int(k): str(v) for k, v in json.load(handle).items()}
    except Exception as exc:
        print(f"⚠️  TDC type descriptions unavailable ({exc})", file=sys.stderr)
    _TYPE_DESC_CACHE["map"] = mapping
    return mapping


def load_multiclass_model(split="random"):
    """Lazily load the 86-class dual-head Stage 1 GNN checkpoint for `split`."""
    if split in _MULTICLASS_CACHE:
        return _MULTICLASS_CACHE[split]
    model = None
    path = MULTICLASS_CHECKPOINTS.get(split)
    try:
        if path and os.path.exists(path):
            from src.export_onnx import load_trained_model
            loaded = load_trained_model(path)
            if getattr(loaded, "type_classifier", None) is not None:
                loaded.eval()
                model = loaded
                print(f"🧠 86-class Stage 1 GNN ({split}) loaded from {path}")
    except Exception as exc:
        print(f"⚠️  86-class Stage 1 GNN ({split}) unavailable ({exc})", file=sys.stderr)
    _MULTICLASS_CACHE[split] = model
    return model


def predict_interaction_types(drug1, drug2, smiles1, smiles2, regime=None, binary_prob=None, top_k=3):
    """Predict Top-K DrugBank 86-class pharmacological interaction mechanisms."""
    preferred = "cold_start" if (regime and regime.get("unseen_drugs")) else "random"
    fallback = "random" if preferred == "cold_start" else "cold_start"
    split_used = preferred
    model = load_multiclass_model(preferred)
    if model is None:
        split_used = fallback
        model = load_multiclass_model(fallback)
    if model is None:
        return None

    import torch
    d1, d2 = _pair_batch(drug1, drug2, smiles1, smiles2)
    with torch.no_grad():
        out = model(d1, d2)
    type_probs = out["type_probs"][0]
    mc_binary_prob = float(out["prob"][0].item())
    p_interact = float(binary_prob) if binary_prob is not None else mc_binary_prob

    k = min(int(top_k), int(type_probs.numel()))
    vals, idxs = torch.topk(type_probs, k=k)
    descs = load_tdc_type_descriptions()
    top_types = []
    for prob_val, idx_val in zip(vals.tolist(), idxs.tolist()):
        tid = int(idx_val) + 1
        template = descs.get(tid, f"DrugBank DDI (TDC type {tid})")
        readable = template.replace("#Drug1", str(drug1)).replace("#Drug2", str(drug2))
        top_types.append({
            "type_id": tid,
            "label": f"TDC Type {tid}",
            "template": template,
            "description": readable,
            "conditional_probability": round(float(prob_val), 4),
            "joint_probability": round(float(p_interact * prob_val), 4),
        })

    if p_interact >= 0.5 and top_types:
        predicted = top_types[0]
    else:
        predicted = {
            "type_id": 0,
            "label": "No Interaction",
            "template": "No known interaction",
            "description": f"No significant interaction predicted between {drug1} and {drug2}.",
            "conditional_probability": round(max(0.0, 1.0 - p_interact), 4),
            "joint_probability": round(max(0.0, 1.0 - p_interact), 4),
        }

    return {
        "enabled": True,
        "num_classes": int(type_probs.numel()),
        "split_used": split_used,
        "dual_head_binary_prob": round(mc_binary_prob, 4),
        "no_interaction_probability": round(max(0.0, 1.0 - p_interact), 4),
        "predicted": predicted,
        "top_types": top_types,
    }


def load_calibrators():
    """Platt {a, b} per split from the audit artifact. {} when unavailable."""
    if "splits" in _CALIBRATION_CACHE:
        return _CALIBRATION_CACHE["splits"]
    calibrators = {}
    try:
        with open(CALIBRATION_PATH) as handle:
            payload = json.load(handle)
        for split, entry in payload["splits"].items():
            coefficients = entry["platt_coefficients"]
            calibrators[split] = {"a": float(coefficients["a"]),
                                  "b": float(coefficients["b"])}
    except Exception as exc:
        print(f"⚠️  Calibration artifact unavailable ({exc}) - responses will "
              "carry raw probabilities only. Rebuild with "
              "`python data/fit_probability_calibration.py`", file=sys.stderr)
        calibrators = {}
    _CALIBRATION_CACHE["splits"] = calibrators
    return calibrators


def calibrate_probability(prob, regime, backend=None):
    """Platt-calibrated probability for `regime`, or None when unknown.

    Returning None rather than the raw value keeps a missing calibrator
    visible in the response instead of passing an uncalibrated number off as
    calibrated. A bagged backend also returns None: its probability is already
    the better-calibrated one (audit 8.7), and the stored coefficients were
    fitted on a single seed's sharper distribution.
    """
    if backend in BAGGED_BACKENDS:
        return None
    split = REGIME_TO_CALIBRATION_SPLIT.get(regime)
    if split is None:
        return None
    coefficients = load_calibrators().get(split)
    if coefficients is None:
        return None
    logit = coefficients["a"] * float(prob) + coefficients["b"]
    return 1.0 / (1.0 + math.exp(-logit))


def _pair_batch(drug1, drug2, smiles1, smiles2):
    """Collate one drug pair into the (d1, d2) graph batches the model wants."""
    import torch

    batch = collate_ddi_batch([{
        "d1_name": drug1, "d2_name": drug2,
        "d1_graph": smiles_to_graph(smiles1),
        "d2_graph": smiles_to_graph(smiles2),
        "label": torch.tensor(0.0),
    }])
    return batch["d1"], batch["d2"]


def load_cold_start_ensemble():
    """Load the 3 cold-start seeds. Returns [] when any is unavailable."""
    if "members" in _ENSEMBLE_CACHE:
        return _ENSEMBLE_CACHE["members"]
    members = []
    try:
        from src.export_onnx import load_trained_model

        for path in COLD_START_ENSEMBLE_PATHS:
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            model = load_trained_model(path)
            model.eval()
            members.append(model)
        print(f"🧠 Cold-start ensemble loaded ({len(members)} seeds)")
    except Exception as exc:
        print(f"⚠️  Cold-start ensemble unavailable ({exc}) - unseen-drug "
              "pairs will fall back to the served checkpoint", file=sys.stderr)
        members = []
    _ENSEMBLE_CACHE["members"] = members
    return members


def cold_start_ensemble_probability(smiles1, smiles2):
    """Mean probability over the cold-start seeds, plus each member's own.

    Returns (None, []) when the ensemble cannot run, so callers fall back
    rather than serve a half-built average.
    """
    members = load_cold_start_ensemble()
    if not members:
        return None, []
    try:
        import torch

        d1, d2 = _pair_batch("d1", "d2", smiles1, smiles2)
        with torch.no_grad():
            per_seed = [float(model(d1, d2)["prob"].item())
                        for model in members]
    except Exception as exc:
        print(f"⚠️  Cold-start ensemble inference failed ({exc}) - falling "
              "back to the served checkpoint", file=sys.stderr)
        return None, []
    return sum(per_seed) / len(per_seed), per_seed


def load_stage1_model():
    """Lazily load the Stage 1 GNN. Returns None when torch/checkpoint absent."""
    if "model" in _STAGE1_CACHE:
        return _STAGE1_CACHE["model"]
    model = None
    try:
        if os.path.exists(MODEL_CHECKPOINT):
            import torch
            from src.export_onnx import load_trained_model
            model = load_trained_model(MODEL_CHECKPOINT)
            model.eval()
            print(f"🧠 Stage 1 GNN loaded from {MODEL_CHECKPOINT}")
        else:
            print("⚠️  No Stage 1 checkpoint found - using curated clinical fallback scores")
    except Exception as exc:  # torch missing, state_dict mismatch, ...
        print(f"⚠️  Stage 1 GNN unavailable ({exc}) - using curated clinical fallback scores")
        model = None
    _STAGE1_CACHE["model"] = model
    return model


def load_stage1_onnx():
    """Lazily open the Stage 1 ONNX session, or None to serve PyTorch.

    The session is refused unless it reproduces the loaded checkpoint on a
    real pair: an ONNX file exported from other weights would otherwise answer
    every request while the attributions came from the checkpoint.
    """
    if "session" in _ONNX_CACHE:
        return _ONNX_CACHE["session"]
    session = None
    model = load_stage1_model()
    if STAGE1_RUNTIME == "onnx" and model is not None and os.path.exists(STAGE1_ONNX):
        try:
            from src.onnx_serving import PARITY_TOLERANCE, open_session, parity_delta

            candidate = open_session(STAGE1_ONNX)
            delta = parity_delta(candidate, model)
            if delta <= PARITY_TOLERANCE:
                session = candidate
                print(f"🧠 Stage 1 ONNX runtime loaded from {STAGE1_ONNX} "
                      f"(parity vs checkpoint {delta:.1e})")
            else:
                print(f"⚠️  {STAGE1_ONNX} disagrees with {MODEL_CHECKPOINT} by {delta:.4f} "
                      "- not the same weights, serving PyTorch", file=sys.stderr)
        except Exception as exc:  # onnxruntime missing, unreadable file, ...
            print(f"⚠️  Stage 1 ONNX runtime unavailable ({exc}) - serving PyTorch",
                  file=sys.stderr)
    _ONNX_CACHE["session"] = session
    return session


def load_hybrid_model():
    """Lazily load the trained HybridMultimodalDDI (frozen 64-dim GNN + MIMIC-IV fusion head)."""
    if "bundle" in _HYBRID_CACHE:
        return _HYBRID_CACHE["bundle"]
    bundle = None
    try:
        if os.path.exists(HYBRID_CHECKPOINT):
            import torch
            from src.export_onnx import load_trained_model

            ckpt = torch.load(HYBRID_CHECKPOINT, map_location="cpu", weights_only=False)
            backbone_rel = ckpt.get("backbone_checkpoint", "runs_kaggle/cold_start/best_model.pt")
            backbone_path = (
                backbone_rel if os.path.isabs(backbone_rel)
                else os.path.join(PROJECT_ROOT, backbone_rel)
            )
            if not os.path.exists(backbone_path):
                raise FileNotFoundError(f"Missing frozen backbone checkpoint: {backbone_path}")
            backbone = load_trained_model(backbone_path)
            head = MultimodalFusionHead(**ckpt["fusion_head_config"])
            head.load_state_dict(ckpt["fusion_head_state_dict"])
            hybrid = HybridMultimodalDDI(backbone, head, freeze_backbone=True)
            hybrid.eval()
            normalizer = PatientFeatureNormalizer.from_dict(ckpt["normalizer"])
            thresholds = ckpt.get("risk_thresholds") or {"medium": 0.12, "high": 0.25}
            bundle = {
                "model": hybrid,
                "normalizer": normalizer,
                "thresholds": thresholds,
                "arm": ckpt.get("arm", "hybrid_gated"),
                "backbone_checkpoint": backbone_rel,
                "metrics": ckpt.get("metrics"),
            }
            print(f"🧠 Hybrid Multimodal DDI loaded from {HYBRID_CHECKPOINT} ({bundle['arm']})")
        else:
            print("⚠️  No Hybrid Multimodal checkpoint found - multimodal requests will report unavailable")
    except Exception as exc:
        print(f"⚠️  Hybrid Multimodal DDI unavailable ({exc})", file=sys.stderr)
        bundle = None
    _HYBRID_CACHE["bundle"] = bundle
    return bundle


def _mimic_risk_band(prob, thresholds):
    """Map MIMIC-IV calibrated clinical ADE probability to Safe / Medium / High."""
    med_cut = float(thresholds.get("medium", 0.12))
    high_cut = float(thresholds.get("high", 0.25))
    if prob >= high_cut:
        return "High", "Elevated Clinical ADE Risk (MIMIC-IV)"
    if prob >= med_cut:
        return "Medium", "Moderate Clinical ADE Risk (MIMIC-IV)"
    return "Safe", "Baseline Clinical ADE Risk (MIMIC-IV)"


def multimodal_predict(drug1, drug2, smiles1, smiles2, patient_profile):
    """Run frozen 64-dim molecular embedding + MIMIC-IV patient encoder fusion head."""
    bundle = load_hybrid_model()
    if bundle is None:
        return None
    import torch

    vec_np, used_features = bundle["normalizer"].transform_profile(patient_profile)
    x_pat = torch.from_numpy(vec_np).unsqueeze(0)
    d1, d2 = _pair_batch(drug1, drug2, smiles1, smiles2)
    with torch.no_grad():
        out = bundle["model"](d1, d2, patient_features=x_pat)
    ade_prob = float(out["prob"].item())
    unimodal_prob = float(out["unimodal_prob"].item())
    risk_level, severity = _mimic_risk_band(ade_prob, bundle["thresholds"])
    mm_xai = bundle["model"].fusion_head.explain_prediction(
        out["h_mol"], x_pat, raw_values=used_features
    )
    return {
        "clinical_ade_probability": ade_prob,
        "unimodal_backbone_probability": unimodal_prob,
        "risk_level": risk_level,
        "severity": severity,
        "observed_features": list(used_features.keys()),
        "derived_values": used_features,
        "arm": bundle["arm"],
        "backbone_checkpoint": bundle["backbone_checkpoint"],
        "thresholds": bundle["thresholds"],
        "xai": mm_xai,
    }


def stage1_predict(drug1, drug2, smiles1, smiles2, top_k=5, regime=None):
    """Stage 1: molecular DDI probability + atom attributions.

    When `regime` reports an unseen drug the pair is scored by the cold-start
    3-seed bag (audit 11.2) rather than by the served random checkpoint, whose
    accuracy on novel drugs does not match its headline number (audit 8.4).
    """
    if regime is not None and regime.get("unseen_drugs"):
        bag_prob, per_seed = cold_start_ensemble_probability(smiles1, smiles2)
        if bag_prob is not None:
            members = load_cold_start_ensemble()
            try:
                attribution = explain_ddi_interaction(
                    members[0],
                    *_pair_batch(drug1, drug2, smiles1, smiles2),
                    top_k=top_k)
            except Exception as exc:
                print(f"⚠️  Ensemble attribution failed ({exc}) - serving the "
                      "bag probability without atom attributions",
                      file=sys.stderr)
                attribution = {"prediction_prob": bag_prob,
                               "risk_level": likelihood_band(bag_prob)[0],
                               "drug1_atom_importance": None,
                               "drug2_atom_importance": None,
                               "drug1_highlight_atoms": [],
                               "drug2_highlight_atoms": []}
            # The bag, not seed 42, is the number that was measured.
            attribution["prediction_prob"] = bag_prob
            attribution["risk_level"] = likelihood_band(bag_prob)[0]
            attribution["backend"] = "gnn_fp32_cold_start_bag3"
            attribution["runtime"] = "pytorch"
            regime["ensemble_member_probs"] = [round(p, 4) for p in per_seed]
            return bag_prob, attribution, "gnn_fp32_cold_start_bag3"

    model = load_stage1_model()
    if model is not None:
        try:
            import torch
            g1, g2 = smiles_to_graph(smiles1), smiles_to_graph(smiles2)
            batch = collate_ddi_batch([{
                "d1_name": drug1, "d2_name": drug2,
                "d1_graph": g1,
                "d2_graph": g2,
                "label": torch.tensor(0.0),
            }])
            attribution = explain_ddi_interaction(model, batch["d1"], batch["d2"], top_k=top_k)
            attribution["runtime"] = "pytorch"
            session = load_stage1_onnx()
            if session is not None:
                try:
                    from src.onnx_serving import onnx_probability

                    prob = onnx_probability(session, g1, g2)
                    attribution["prediction_prob"] = prob
                    attribution["risk_level"] = likelihood_band(prob)[0]
                    attribution["runtime"] = "onnxruntime"
                except Exception as exc:
                    print(f"⚠️  Stage 1 ONNX inference failed ({exc}) - serving the "
                          "PyTorch probability", file=sys.stderr)
            return attribution["prediction_prob"], attribution, "gnn_fp32"
        except Exception as exc:
            print(f"⚠️  Stage 1 GNN inference failed ({exc}) - falling back")

    rule = find_clinical_rule(drug1, drug2, smiles1, smiles2)
    if rule is None:
        return None, None, "unavailable"
    prob = rule["prob"]
    attributions = {
        "prediction_prob": prob,
        "risk_level": likelihood_band(prob)[0],
        "drug1_atom_importance": None,
        "drug2_atom_importance": None,
        "drug1_highlight_atoms": rule["atoms_d1"],
        "drug2_highlight_atoms": rule["atoms_d2"],
        "backend": "curated_fallback",
    }
    return prob, attributions, "curated_fallback"


def build_prediction(smiles1, smiles2, patient_profile=None, drug1=None, drug2=None):
    started = time.perf_counter()
    drug1 = drug1 or smiles1[:12]
    drug2 = drug2 or smiles2[:12]
    # Trust boundary: reject garbage input loudly instead of serving a
    # prediction over a fabricated molecule graph.
    if patient_profile is not None and not isinstance(patient_profile, dict):
        raise ValueError("patient_profile must be an object with patient fields")
    from rdkit import Chem
    for smi in (smiles1, smiles2):
        if Chem.MolFromSmiles(str(smi) or "") is None:
            raise ValueError(f"unparsable SMILES: {smi!r}")

    if patient_profile is not None:
        for key, val in patient_profile.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool) and not math.isfinite(val):
                raise ValueError(f"patient_profile.{key} must be a finite number")

    regime = prediction_regime(smiles1, smiles2)
    raw_gnn_prob, attribution, backend = stage1_predict(
        drug1, drug2, smiles1, smiles2, regime=regime)
    rule = find_clinical_rule(drug1, drug2, smiles1, smiles2)

    if raw_gnn_prob is None and rule is None:
        return None

    cyp1 = match_cyp_substructures(smiles1)
    cyp2 = match_cyp_substructures(smiles2)

    # Clinical Ground-Truth Harmonization (Audit P1-3 fix):
    # Resolve curated clinical consensus BEFORE predicting 86-class interaction types
    # so curated safe pairs (e.g., Paracetamol + Ibuprofen = 0.08) do not contradictorily
    # emit an active mechanism class based on raw uncurated GNN score (0.7344).
    if rule is not None:
        molecular_prob = rule["prob"]
        severity, desc = rule["severity"], rule["desc"]
        clinical_curated = True
    else:
        molecular_prob = raw_gnn_prob
        clinical_curated = False

    type_pred = predict_interaction_types(
        drug1, drug2, smiles1, smiles2, regime=regime, binary_prob=molecular_prob, top_k=3
    )

    if not clinical_curated:
        motifs = sorted(set(cyp1["cyp_matches"]) | set(cyp2["cyp_matches"]))
        _, severity, band = likelihood_band(molecular_prob)
        hint = (f" Detected motifs: {', '.join(motifs)}." if motifs
                else " No known CYP450 motif detected in either molecule.")
        if type_pred and type_pred.get("top_types") and molecular_prob >= 0.5:
            top1 = type_pred["top_types"][0]
            mech_note = (
                f" Top predicted 86-class DrugBank mechanism ({top1['label']}, "
                f"{top1['conditional_probability']:.0%} cond.): {top1['description']}"
            )
        else:
            mech_note = ""
        desc = (f"Model-predicted interaction probability is {band} ({molecular_prob:.0%}), "
                f"with no curated clinical record for this pair.{hint}{mech_note} "
                f"Verify against a clinical reference (Stockley's, DrugBank, FDA label) "
                f"before any therapeutic decision.")

    use_multimodal = has_clinical_patient_data(patient_profile)
    # Audit P1-3 fix: MIMIC-IV multimodal head was trained strictly on DrugBank interacting pairs
    # (Y=1); do not override a curated Safe/non-interacting pair with raw uncurated ADE risk.
    curated_safe_bypass = bool(clinical_curated and molecular_prob <= 0.2)
    mm_result = None
    if use_multimodal and not curated_safe_bypass:
        mm_result = multimodal_predict(drug1, drug2, smiles1, smiles2, patient_profile)

    if mm_result is not None:
        prediction_mode = "multimodal"
        outcome_source = "mimic_iv_proven_ade"
        primary_score = mm_result["clinical_ade_probability"]
        risk_level = mm_result["risk_level"]
        served_severity = mm_result["severity"]
        tier_applied = "multimodal_mimic_iv"
        patient_factors_used = {
            "observed_features": mm_result["observed_features"],
            "feature_values": mm_result["derived_values"],
            "fusion_arm": mm_result["arm"],
            "backbone_frozen_layer": "classifier[:6] (64-dim)",
            "heuristic_penalties_applied": False,
        }
        multimodal_block = {
            "enabled": True,
            "fusion_arm": mm_result["arm"],
            "backbone_checkpoint": mm_result["backbone_checkpoint"],
            "backbone_frozen_layer": "classifier[:6] (512 -> 128 -> 64)",
            "clinical_ade_probability": round(mm_result["clinical_ade_probability"], 4),
            "risk_thresholds": mm_result["thresholds"],
            "observed_features": mm_result["observed_features"],
            "outcome_label": "MIMIC-IV proven hospital ADE among interacting-drug recipients",
        }
        runtime_engine = "Hybrid PharmaGNN (Frozen 64-dim GNN + MIMIC-IV Multimodal Fusion)"
    else:
        prediction_mode = "unimodal"
        outcome_source = "tdc_drugbank"
        primary_score = molecular_prob
        risk_level = likelihood_band(molecular_prob)[0]
        served_severity = severity
        tier_applied = "unimodal"
        patient_factors_used = {
            "observed_features": [],
            "feature_values": {},
            "heuristic_penalties_applied": False,
            "note": (
                "Curated non-interacting pair; the MIMIC-IV head trained only on interacting "
                "pairs is not applied, so unimodal TDC DrugBank screening is served."
                if curated_safe_bypass else
                "Multimodal checkpoint unavailable; served unimodal TDC DrugBank screening."
                if use_multimodal else
                "Drugs-only input; routed to unimodal TDC DrugBank branch."
            ),
        }
        multimodal_block = {
            "enabled": False,
            "reason": (
                "curated_safe_pair_bypass" if curated_safe_bypass else
                "multimodal_checkpoint_unavailable" if use_multimodal else
                "no_patient_data_provided"
            ),
            "clinical_ade_probability": None,
            "observed_features": [],
        }
        runtime_engine = "Hybrid PharmaGNN (Unimodal TDC DrugBank Branch)"

    if backend in BAGGED_BACKENDS:
        calibration_block = {
            "method": "seed_bagging",
            "fitted_on": "cold_start",
            "calibrated_probability": round(molecular_prob, 4),
            "note": BAG_CALIBRATION_NOTE,
        }
    else:
        calibrated = calibrate_probability(molecular_prob, regime["regime"],
                                           backend=backend)
        calibration_block = {
            "method": "platt" if calibrated is not None else "unavailable",
            "fitted_on": REGIME_TO_CALIBRATION_SPLIT.get(regime["regime"]),
            "calibrated_probability": (round(calibrated, 4)
                                       if calibrated is not None else None),
            "note": CALIBRATION_NOTE,
        }

    return {
        # --- Hybrid routing metadata ------------------------------------------
        "prediction_mode": prediction_mode,
        "outcome_source": outcome_source,
        "heuristic_penalties_applied": False,
        "clinical_ade_probability": (
            round(mm_result["clinical_ade_probability"], 4) if mm_result is not None else None
        ),
        "multimodal": multimodal_block,
        # --- Unimodal molecular screening (TDC DrugBank) ----------------------
        "molecular_ddi_probability": round(molecular_prob, 4),
        "raw_in_silico_gnn_prob": round(raw_gnn_prob, 4) if raw_gnn_prob is not None else None,
        "predicted_interaction_type": (
            type_pred["predicted"] if type_pred is not None else None
        ),
        "interaction_type_prediction": type_pred,
        "clinical_curation_applied": clinical_curated,
        "curation_source": rule["source"] if rule is not None else None,
        "interaction_probability": round(primary_score, 4),
        "risk_level": risk_level,
        "severity": served_severity,
        "clinical_mechanism": desc,
        # --- Primary served score & patient features (no heuristic penalties) -
        "personalized_risk_score": round(primary_score, 4),
        "tier_applied": tier_applied,
        "risk_deltas": {},
        "patient_factors_used": patient_factors_used,
        # --- Explainability ---------------------------------------------------
        "multimodal_xai": (
            mm_result["xai"]
            if mm_result is not None
            else {"enabled": False, "reason": "unimodal_mode_no_patient_data"}
        ),
        "atom_attributions": {
            "drug1": attribution["drug1_atom_importance"],
            "drug2": attribution["drug2_atom_importance"],
            "drug1_top_atoms": attribution["drug1_highlight_atoms"],
            "drug2_top_atoms": attribution["drug2_highlight_atoms"],
            "method": "vanilla_gradient_saliency" if backend.startswith("gnn") else "curated_ground_truth",
        },
        "matched_cyp_substructures": {
            "drug1": cyp1,
            "drug2": cyp2,
        },
        # --- Metadata ---------------------------------------------------------
        "xai_toxic_substructure": {  # legacy client key
            "drug1_atom_indices": attribution["drug1_highlight_atoms"],
            "drug2_atom_indices": attribution["drug2_highlight_atoms"],
            "chemical_moiety_identified": (
                "CYP450 inhibitor motifs: " + ", ".join(sorted(set(cyp1["cyp_matches"]) | set(cyp2["cyp_matches"])))
                if (cyp1["cyp_matches"] or cyp2["cyp_matches"]) else "no verified toxicophore motif detected"),
        },
        "drug1": drug1,
        "drug2": drug2,
        "drug1_smiles": smiles1,
        "drug2_smiles": smiles2,
        "stage1_backend": backend,
        # "onnxruntime" when the probability came from the benchmarked ONNX file,
        # "pytorch" for the checkpoint's own forward pass, None for curated rules.
        "stage1_runtime": attribution.get("runtime"),
        # Audit 8.4: a probability without its regime invites the wrong
        # uncertainty. Say whether the model has seen these drugs before, and
        # which weights answered.
        "regime": regime,
        # Audit 7.5: the raw probability is miscalibrated on entity splits
        # (scaffold Brier 0.2526 loses to the base-rate constant 0.2427).
        "calibration": calibration_block,
        "runtime_engine": runtime_engine,
        "inference_latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }


MIN_REGIMEN_DRUGS = 2
MAX_REGIMEN_DRUGS = 5
REGIMEN_SCREEN_NOTE = (
    "Pairwise screen: every two-drug combination is scored independently by the "
    "same pipeline as /api/predict. This is not a higher-order (HODDI) model; "
    "effects that need three or more drugs together are not captured."
)


def _parse_regimen_drugs(drugs):
    """Validated [(name, smiles)] for a regimen request, or ValueError."""
    if not isinstance(drugs, list):
        raise ValueError("drugs must be a list of {name, smiles} objects")
    if not MIN_REGIMEN_DRUGS <= len(drugs) <= MAX_REGIMEN_DRUGS:
        raise ValueError(f"drugs must hold {MIN_REGIMEN_DRUGS}-{MAX_REGIMEN_DRUGS} entries, got {len(drugs)}")
    parsed, seen = [], set()
    for idx, entry in enumerate(drugs):
        if not isinstance(entry, dict):
            raise ValueError(f"drugs[{idx}] must be an object with name and smiles")
        smiles = str(entry.get("smiles") or "").strip()
        if not smiles:
            raise ValueError(f"drugs[{idx}].smiles is required")
        if smiles in seen:
            raise ValueError(f"drugs[{idx}] repeats a structure already in the regimen")
        seen.add(smiles)
        name = str(entry.get("name") or "").strip() or smiles[:12]
        parsed.append((name, smiles))
    return parsed


def _regimen_pair_summary(i, j, result):
    """The compact per-pair row the regimen matrix renders."""
    predicted = result.get("predicted_interaction_type") or {}
    return {
        "i": i,
        "j": j,
        "drug1": result["drug1"],
        "drug2": result["drug2"],
        "available": True,
        "personalized_risk_score": result["personalized_risk_score"],
        "molecular_ddi_probability": result["molecular_ddi_probability"],
        "calibrated_probability": result["calibration"]["calibrated_probability"],
        "risk_level": result["risk_level"],
        "severity": result["severity"],
        "clinical_curation_applied": result["clinical_curation_applied"],
        "regime": result["regime"]["regime"],
        "interaction_type": ({"label": predicted.get("label"),
                              "description": predicted.get("description")}
                             if predicted else None),
    }


def build_regimen_screen(drugs, patient_profile=None):
    """Score every pair in a 2-5 drug regimen, highest risk first."""
    started = time.perf_counter()
    parsed = _parse_regimen_drugs(drugs)
    pairs = []
    for i, j in itertools.combinations(range(len(parsed)), 2):
        (name1, smi1), (name2, smi2) = parsed[i], parsed[j]
        result = build_prediction(smi1, smi2, patient_profile=patient_profile,
                                  drug1=name1, drug2=name2)
        if result is None:
            pairs.append({"i": i, "j": j, "drug1": name1, "drug2": name2,
                          "available": False, "personalized_risk_score": None})
            continue
        pairs.append(_regimen_pair_summary(i, j, result))
    pairs.sort(key=lambda p: (p["available"], p["personalized_risk_score"] or 0.0), reverse=True)
    return {
        "method": "pairwise",
        "note": REGIMEN_SCREEN_NOTE,
        "drugs": [{"index": k, "name": n, "smiles": s} for k, (n, s) in enumerate(parsed)],
        "pair_count": len(pairs),
        "pairs": pairs,
        "patient_profile_applied": patient_profile is not None,
        "inference_latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }


# --- What this deployment can actually answer ---------------------------------
# Three deployments serve this client: a full local checkout, a clone with no
# checkpoints, and the hosted preview (web/api/index.py), which has no PyTorch
# and replays frozen fixtures. The client asks here what it may offer, so a
# reviewer is never shown a control whose request would come back 4xx.
_CAPABILITIES_CACHE = {}


def _artifact_md5(path):
    """md5 of an artifact on disk, or None when it is not there."""
    digest = hashlib.md5()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _git_commit():
    """HEAD of the checkout this process runs from, read without subprocess."""
    git_dir = os.path.join(PROJECT_ROOT, ".git")
    try:
        with open(os.path.join(git_dir, "HEAD"), encoding="utf-8") as handle:
            head = handle.read().strip()
        if not head.startswith("ref:"):
            return head[:40] or None
        with open(os.path.join(git_dir, head.split(" ", 1)[1].strip()), encoding="utf-8") as handle:
            return handle.read().strip()[:40] or None
    except (OSError, IndexError):
        return None


def catalog_counts():
    """Curated demo drugs, TDC drugs, and the total the catalog endpoint serves."""
    tdc_path = os.path.join(DATA_DIR, "drugs_tdc.json")
    tdc = 0
    if os.path.exists(tdc_path):
        try:
            with open(tdc_path, encoding="utf-8") as handle:
                tdc = len(json.load(handle))
        except (OSError, ValueError):
            tdc = 0
    return {"curated": len(DRUG_DB), "tdc": tdc, "drugs": len(DRUG_DB) + tdc}


def build_capabilities():
    """Feature flags and artifact provenance for this process.

    Every feature is reported from the artifact that serves it, not hardcoded:
    a clone without `runs_multimodal/best_hybrid_model.pt` reports
    patient_context false instead of silently answering without the fusion head.
    """
    if "payload" in _CAPABILITIES_CACHE:
        return _CAPABILITIES_CACHE["payload"]
    counts = catalog_counts()
    stage1_ready = os.path.exists(MODEL_CHECKPOINT) or os.path.exists(STAGE1_ONNX)
    payload = {
        "deployment": "local",
        "features": {
            "custom_smiles": True,
            "patient_context": os.path.exists(HYBRID_CHECKPOINT),
            "atom_attribution": os.path.exists(MODEL_CHECKPOINT),
            "mechanism_head": any(os.path.exists(p) for p in MULTICLASS_CHECKPOINTS.values()),
            "regimen_screen": True,
            "molecule_render": True,
            "stage1_model": stage1_ready,
        },
        "catalog": {
            "drugs": counts["drugs"],
            "curated": counts["curated"],
            "tdc": counts["tdc"],
            "pairs": None,
            "source": "data/drugs_database.json + data/drugs_tdc.json",
            "local_catalog_drugs": counts["drugs"],
        },
        "provenance": {
            "checkpoint": os.path.relpath(MODEL_CHECKPOINT, PROJECT_ROOT),
            "checkpoint_md5": _artifact_md5(MODEL_CHECKPOINT),
            "stage1_onnx": os.path.relpath(STAGE1_ONNX, PROJECT_ROOT),
            "stage1_onnx_md5": _artifact_md5(STAGE1_ONNX),
            "hybrid_checkpoint": os.path.relpath(HYBRID_CHECKPOINT, PROJECT_ROOT),
            "hybrid_checkpoint_md5": _artifact_md5(HYBRID_CHECKPOINT),
            "stage1_runtime": STAGE1_RUNTIME,
            "git_commit": _git_commit(),
        },
        "notice": None,
    }
    _CAPABILITIES_CACHE["payload"] = payload
    return payload


class DDIRequestHandler(SimpleHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/drugs":
            drug_list = [{"name": k, "smiles": v} for k, v in DRUG_DB.items()]
            tdc_file = os.path.join(DATA_DIR, "drugs_tdc.json")
            if os.path.exists(tdc_file):
                with open(tdc_file) as f:
                    drug_list.extend({"name": k, "smiles": v} for k, v in json.load(f).items())
            self._send_json({"count": len(drug_list), "drugs": drug_list})
            return

        elif parsed.path == "/api/capabilities":
            self._send_json(build_capabilities())
            return

        elif parsed.path in ("/api/predict", "/predict"):
            qs = urllib.parse.parse_qs(parsed.query)
            d1 = qs.get("drug1", [""])[0].strip()
            d2 = qs.get("drug2", [""])[0].strip()
            if not d1 or not d2:
                self._send_json({"error": "Both drug1 and drug2 must be specified."}, status=400)
                return
            # An explicit structure wins over the name lookup, exactly as in
            # do_POST. The reverse order silently substituted the database form
            # of a drug whose salt or stereochemistry the caller had corrected,
            # so the same pair answered differently over GET and over POST.
            explicit1 = (qs.get("drug1_smiles", [""])[0] or "").strip()
            explicit2 = (qs.get("drug2_smiles", [""])[0] or "").strip()
            smiles1 = explicit1 or DRUG_DB.get(d1)
            smiles2 = explicit2 or DRUG_DB.get(d2)
            unknown = [name for name, smi in ((d1, smiles1), (d2, smiles2)) if smi is None]
            if unknown:
                self._send_json({"error": f"Unknown drug name(s): {', '.join(unknown)}. "
                                          "Pass drug1_smiles/drug2_smiles for drugs outside the database."},
                                status=400)
                return
            self._send_prediction(smiles1, smiles2, patient_profile=None, drug1=d1, drug2=d2)
            return

        elif parsed.path == "/api/render":
            qs = urllib.parse.parse_qs(parsed.query)
            smiles = qs.get("smiles", [""])[0].strip()
            try:
                atoms = [int(x) for x in qs.get("atoms", [""])[0].split(",") if x.strip()]
            except ValueError:
                atoms = []
            if not smiles:
                self._send_json({"error": "smiles required"}, status=400)
                return
            import tempfile
            fd, tmp = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            try:
                if not draw_highlighted_molecule(smiles, atoms, tmp):
                    self._send_json({"error": "could not parse/render SMILES"}, status=422)
                    return
                with open(tmp, "rb") as f:
                    body = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            finally:
                os.remove(tmp)
            return

        # Serve frontend or static files
        if parsed.path in ["/", "/index.html", "/mobile"]:
            client_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mock_mobile_client.html")
            if os.path.exists(client_path):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                with open(client_path, "rb") as f:
                    self.wfile.write(f.read())
                return

        if parsed.path in ["/slides", "/presentation", "/presentation_slides.html"]:
            slides_path = os.path.join(PROJECT_ROOT, "presentation", "index.html")
            if os.path.exists(slides_path):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                with open(slides_path, "rb") as f:
                    self.wfile.write(f.read())
                return

        if parsed.path in ["/pdf", "/slides.pdf"]:
            pdf_path = os.path.join(PROJECT_ROOT, "presentation", "PharmaGNN_Progress_Presentation_Slides.pdf")
            if os.path.exists(pdf_path):
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.end_headers()
                with open(pdf_path, "rb") as f:
                    self.wfile.write(f.read())
                return

        if parsed.path.startswith("/paper/"):
            img_name = os.path.basename(parsed.path)
            if img_name in ("empirical_training_curves.png", "split_generalization_comparison.png", "scaffold_leakage_diagram.png"):
                img_path = os.path.join(PROJECT_ROOT, "paper", img_name)
                if os.path.exists(img_path):
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.end_headers()
                    with open(img_path, "rb") as f:
                        self.wfile.write(f.read())
                    return

        # Nothing else is routable: never fall through to
        # SimpleHTTPRequestHandler (it would serve the whole repo over the
        # network: source, checkpoints, 42 MB data files).
        self._send_json({"error": "not found"}, status=404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/screen":
            self._handle_screen()
            return
        if parsed.path not in ("/predict", "/api/predict"):
            self._send_json({"error": f"Unknown endpoint {parsed.path}"}, status=404)
            return

        payload = self._read_json_object()
        if payload is None:
            return

        smiles1 = str(payload.get("drug1_smiles") or "").strip()
        smiles2 = str(payload.get("drug2_smiles") or "").strip()
        if not smiles1 or not smiles2:
            self._send_json({"error": "drug1_smiles and drug2_smiles are required."}, status=400)
            return
        patient_profile = payload.get("patient_profile")
        if patient_profile is not None and not isinstance(patient_profile, dict):
            self._send_json({"error": "patient_profile must be a JSON object."}, status=400)
            return

        self._send_prediction(
            smiles1, smiles2,
            patient_profile=patient_profile,
            drug1=payload.get("drug1") or payload.get("drug1_name"),
            drug2=payload.get("drug2") or payload.get("drug2_name"),
        )

    def _handle_screen(self):
        payload = self._read_json_object()
        if payload is None:
            return
        patient_profile = payload.get("patient_profile")
        if patient_profile is not None and not isinstance(patient_profile, dict):
            self._send_json({"error": "patient_profile must be a JSON object."}, status=400)
            return
        try:
            result = build_regimen_screen(payload.get("drugs"), patient_profile=patient_profile)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=422)
            return
        except Exception:
            traceback.print_exc()
            self._send_json({"error": "Internal server error."}, status=500)
            return
        self._send_json(result)

    def _read_json_object(self):
        """Parsed JSON object body, or None after sending the error response."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0:
            self._send_json({"error": "Invalid Content-Length header."}, status=400)
            return None
        if length > MAX_REQUEST_BODY_BYTES:
            self.close_connection = True  # the unread body must not be parsed as a next request
            self._send_json({"error": f"Request body exceeds {MAX_REQUEST_BODY_BYTES} bytes."}, status=413)
            return None
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except ValueError as exc:
            self._send_json({"error": f"Invalid JSON payload: {exc}"}, status=400)
            return None
        if not isinstance(payload, dict):
            self._send_json({"error": "Request body must be a JSON object."}, status=400)
            return None
        return payload

    def _send_prediction(self, smiles1, smiles2, **kwargs):
        try:
            result = build_prediction(smiles1, smiles2, **kwargs)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=422)
            return
        except Exception:
            # Details go to the server log only; the client gets a generic body.
            traceback.print_exc()
            self._send_json({"error": "Internal server error."}, status=500)
            return
        if result is None:
            self._send_json({"error": "No prediction available: GNN unavailable and no curated rule for this pair."},
                            status=503)
            return
        self._send_json(result)

def run_server(port=None, host=None):
    # Demo service, no auth, wildcard CORS: loopback by default. Set DDI_HOST=0.0.0.0 to expose it.
    host = host or os.environ.get("DDI_HOST", "127.0.0.1")
    port = int(port or os.environ.get("DDI_PORT", 8080))
    server = ThreadingHTTPServer((host, port), DDIRequestHandler)
    print(f"🚀 Molecular GNN DDI Mobile API Server running at http://{host}:{port}")
    print(f"📱 Open browser to test the IF570 Mobile App Simulator!")
    server.serve_forever()

if __name__ == "__main__":
    run_server()
