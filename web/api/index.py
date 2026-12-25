"""Stdlib-only Vercel serverless backend for the hosted PharmaGNN reviewer demo.

Replays frozen predictions and molecule renders produced by
tools/export_demo_fixtures.py from the repository's benchmarked checkpoints,
and runs the trained MIMIC-IV FiLM multimodal fusion head in pure Python when
web/demo/multimodal_head.json and per-pair 64-dim backbone embeddings
are present.

Imports only the Python standard library so the Vercel function stays well
within the 250 MB unzipped limit without torch, rdkit, or onnxruntime.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
import itertools
import json
import math
from pathlib import Path
import re
import time
from typing import Any
import urllib.parse

MAX_REQUEST_BODY_BYTES = 64 * 1024
MIN_REGIMEN_DRUGS = 2
MAX_REGIMEN_DRUGS = 5
LOCAL_CATALOG_DRUGS = 1726

HOSTED_HINT = (
    "Hosted preview serves the 20-drug catalog. "
    "Custom SMILES needs the local API: python api/app.py"
)

REGIMEN_SCREEN_NOTE = (
    "Pairwise screen: every two-drug combination is scored independently by the "
    "same pipeline as /api/predict. This is not a higher-order (HODDI) model; "
    "effects that need three or more drugs together are not captured."
)

HOSTED_NOTICE_UNIMODAL = (
    "Hosted reviewer preview serving precomputed predictions for all 380 ordered "
    "pairs of the 20-drug catalog from the repository's benchmarked checkpoints; "
    "run python api/app.py locally for custom SMILES, the "
    f"{LOCAL_CATALOG_DRUGS:,}-drug catalog, "
    "and patient context."
)

HOSTED_NOTICE_MULTIMODAL = (
    "Hosted reviewer preview serving precomputed molecular predictions and live "
    "MIMIC-IV patient-context fusion for all 380 ordered pairs of the 20-drug "
    "catalog from the repository's benchmarked checkpoints; run python api/app.py "
    "locally for custom SMILES and the "
    f"{LOCAL_CATALOG_DRUGS:,}-drug catalog."
)

DEFAULT_DEMO_DIR = Path(__file__).resolve().parent.parent / "demo"

PATIENT_FEATURE_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "age", "kind": "continuous", "log1p": False, "clip": (18.0, 100.0)},
    {"name": "is_female", "kind": "binary", "log1p": False, "clip": (0.0, 1.0)},
    {"name": "egfr", "kind": "continuous", "log1p": False, "clip": (5.0, 140.0)},
    {"name": "alt", "kind": "continuous", "log1p": True, "clip": (0.0, 5000.0)},
    {"name": "ast", "kind": "continuous", "log1p": True, "clip": (0.0, 5000.0)},
    {"name": "bilirubin", "kind": "continuous", "log1p": True, "clip": (0.0, 40.0)},
    {"name": "potassium", "kind": "continuous", "log1p": False, "clip": (2.0, 8.0)},
    {"name": "inr", "kind": "continuous", "log1p": True, "clip": (0.5, 15.0)},
    {"name": "hepatic_impairment", "kind": "binary", "log1p": False, "clip": (0.0, 1.0)},
    {"name": "is_pregnant", "kind": "binary", "log1p": False, "clip": (0.0, 1.0)},
)
PATIENT_FEATURE_NAMES: tuple[str, ...] = tuple(spec["name"] for spec in PATIENT_FEATURE_SPECS)


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def pair_slug(drug1: str, drug2: str) -> str:
    return f"{_slugify(drug1)}__{_slugify(drug2)}"


def canonical_render_key(smiles: str, atoms: list[int]) -> str:
    unique_sorted = sorted({int(a) for a in atoms})
    atom_str = ",".join(str(a) for a in unique_sorted)
    return f"{smiles.strip()}|{atom_str}"


def resolve_route(
    raw_path: str,
    headers: dict[str, str] | None = None,
) -> tuple[str, dict[str, list[str]]]:
    """Normalize direct paths and Vercel /api/(.*) -> /api/index?__route=$1 rewrites.

    Raises ValueError when raw_path is not parseable as a URL, which callers answer
    with 400: an unclosed IPv6 bracket in an absolute-URI request-target is a
    malformed request, not a server fault.
    """
    parsed = urllib.parse.urlparse(raw_path)
    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    path = parsed.path
    if path in ("/api/index", "/api/index.py"):
        route_param = qs.pop("__route", [""])[0].strip("/")
        if route_param:
            path = f"/api/{route_param}"
        elif headers:
            lower_headers = {k.lower(): v for k, v in headers.items()}
            matched = (
                lower_headers.get("x-matched-path")
                or lower_headers.get("x-vercel-original-path")
                or ""
            ).strip()
            if matched.startswith("/api/") and matched not in ("/api/index", "/api/index.py"):
                path = matched
    return path, qs


# ---------------------------------------------------------------------------
# Pure-Python MIMIC-IV patient preprocessing & FiLM fusion head (src/multimodal.py)
# ---------------------------------------------------------------------------


def _egfr_ckd_epi_2021(creatinine_mg_dl: float, age: float, is_female: bool) -> float:
    scr = max(float(creatinine_mg_dl), 0.1)
    age_val = max(float(age), 18.0)
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    sex_factor = 1.012 if is_female else 1.0
    ratio = scr / kappa
    egfr = (
        142.0
        * (min(ratio, 1.0) ** alpha)
        * (max(ratio, 1.0) ** -1.200)
        * (0.9938 ** age_val)
        * sex_factor
    )
    return max(5.0, min(140.0, float(egfr)))


def _parse_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        # OverflowError: a JSON integer wider than a float64 (>=309 digits).
        return None
    return out if math.isfinite(out) else None


def _parse_bool_flag(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        try:
            as_float = float(val)
        except OverflowError:
            return None
        if not math.isfinite(as_float):
            return None
        return 1.0 if as_float > 0 else 0.0
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "ya", "f", "female", "perempuan", "wanita"):
            return 1.0
        if s in ("false", "0", "no", "tidak", "m", "male", "laki-laki", "pria"):
            return 0.0
    return None


def parse_patient_profile(profile: dict[str, Any] | None) -> dict[str, float | None]:
    parsed: dict[str, float | None] = {name: None for name in PATIENT_FEATURE_NAMES}
    if not isinstance(profile, dict):
        return parsed

    parsed["age"] = _parse_finite_float(profile.get("age"))

    if "is_female" in profile and profile.get("is_female") is not None:
        parsed["is_female"] = _parse_bool_flag(profile.get("is_female"))
    elif "sex" in profile and profile.get("sex") is not None:
        parsed["is_female"] = _parse_bool_flag(profile.get("sex"))
    elif "gender" in profile and profile.get("gender") is not None:
        parsed["is_female"] = _parse_bool_flag(profile.get("gender"))

    parsed["egfr"] = _parse_finite_float(profile.get("egfr"))
    if parsed["egfr"] is None and profile.get("creatinine") is not None:
        creat = _parse_finite_float(profile.get("creatinine"))
        if creat is not None and creat > 0:
            age_for_egfr = parsed["age"] if parsed["age"] is not None else 60.0
            female_for_egfr = bool(parsed["is_female"] == 1.0) if parsed["is_female"] is not None else False
            parsed["egfr"] = _egfr_ckd_epi_2021(creat, age_for_egfr, female_for_egfr)

    for lab_key in ("alt", "ast", "bilirubin", "potassium", "inr"):
        val = _parse_finite_float(profile.get(lab_key))
        if val is not None and val >= 0:
            parsed[lab_key] = val

    parsed["hepatic_impairment"] = _parse_bool_flag(profile.get("hepatic_impairment"))
    parsed["is_pregnant"] = _parse_bool_flag(profile.get("is_pregnant"))
    return parsed


def has_clinical_patient_data(profile: dict[str, Any] | None) -> bool:
    if not isinstance(profile, dict) or not profile:
        return False
    return any(v is not None for v in parse_patient_profile(profile).values())


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _linear(x: list[float], weight: list[list[float]], bias: list[float]) -> list[float]:
    return [b + sum(w * xi for w, xi in zip(row, x)) for row, b in zip(weight, bias)]


def _linear_backward(d_out: list[float], weight: list[list[float]], in_dim: int) -> list[float]:
    d_x = [0.0] * in_dim
    for g, row in zip(d_out, weight):
        for i, w in enumerate(row):
            d_x[i] += g * w
    return d_x


def _layer_norm(
    x: list[float],
    weight: list[float],
    bias: list[float],
    eps: float = 1e-5,
) -> tuple[list[float], list[float], float]:
    n = len(x)
    mean = sum(x) / n
    xc = [xi - mean for xi in x]
    var = sum(v * v for v in xc) / n
    inv_std = 1.0 / math.sqrt(var + eps)
    xhat = [v * inv_std for v in xc]
    y = [xh * w + b for xh, w, b in zip(xhat, weight, bias)]
    return y, xhat, inv_std


def _layer_norm_backward(
    d_out: list[float],
    xhat: list[float],
    inv_std: float,
    weight: list[float],
) -> list[float]:
    n = len(xhat)
    dy = [g * w for g, w in zip(d_out, weight)]
    sum_dy = sum(dy)
    sum_dy_xhat = sum(d * xh for d, xh in zip(dy, xhat))
    scale = inv_std / n
    return [scale * (n * d - sum_dy - xh * sum_dy_xhat) for d, xh in zip(dy, xhat)]


def _leaky_relu(x: list[float], slope: float = 0.2) -> list[float]:
    return [xi if xi >= 0.0 else slope * xi for xi in x]


def _leaky_relu_backward(d_out: list[float], x: list[float], slope: float = 0.2) -> list[float]:
    return [g if xi > 0.0 else slope * g for g, xi in zip(d_out, x)]


def _mimic_risk_band(prob: float, thresholds: dict[str, Any]) -> tuple[str, str]:
    med_cut = float(thresholds.get("medium", 0.12))
    high_cut = float(thresholds.get("high", 0.25))
    if prob >= high_cut:
        return "High", "Elevated Clinical ADE Risk (MIMIC-IV)"
    if prob >= med_cut:
        return "Medium", "Moderate Clinical ADE Risk (MIMIC-IV)"
    return "Safe", "Baseline Clinical ADE Risk (MIMIC-IV)"


class PureMultimodalFusionHead:
    """Stdlib port of src/multimodal.py MultimodalFusionHead + PatientFeatureNormalizer."""

    def __init__(self, payload: dict[str, Any]):
        self.arm = str(payload["arm"])
        self.backbone_checkpoint = str(payload["backbone_checkpoint"])
        self.thresholds = dict(payload["risk_thresholds"])
        self.fusion_mode = str(payload["config"].get("fusion_mode", "gated"))
        self.mol_dim = int(payload["config"].get("mol_dim", 64))
        self.patient_input_dim = int(payload["config"].get("patient_input_dim", 20))
        self.patient_hidden_dim = int(payload["config"].get("patient_hidden_dim", 32))

        norm = payload["normalizer"]
        self.means = {k: float(v) for k, v in norm["means"].items()}
        self.stds = {k: float(v) for k, v in norm["stds"].items()}

        w = payload["weights"]
        self.pe0_w, self.pe0_b = w["patient_encoder.0.weight"], w["patient_encoder.0.bias"]
        self.pe1_w, self.pe1_b = w["patient_encoder.1.weight"], w["patient_encoder.1.bias"]
        self.pe4_w, self.pe4_b = w["patient_encoder.4.weight"], w["patient_encoder.4.bias"]
        self.pe5_w, self.pe5_b = w["patient_encoder.5.weight"], w["patient_encoder.5.bias"]
        self.mn_w, self.mn_b = w["mol_norm.weight"], w["mol_norm.bias"]
        self.film_w = w.get("film.weight")
        self.film_b = w.get("film.bias")
        self.hd0_w, self.hd0_b = w["head.0.weight"], w["head.0.bias"]
        self.hd1_w, self.hd1_b = w["head.1.weight"], w["head.1.bias"]
        self.hd4_w, self.hd4_b = w["head.4.weight"], w["head.4.bias"]

    def transform_profile(self, profile: dict[str, Any]) -> tuple[list[float], dict[str, float]]:
        parsed = parse_patient_profile(profile)
        n_feat = len(PATIENT_FEATURE_SPECS)
        vec = [0.0] * (n_feat * 2)
        used: dict[str, float] = {}
        for idx, spec in enumerate(PATIENT_FEATURE_SPECS):
            name = spec["name"]
            val = parsed[name]
            if val is None:
                continue
            used[name] = round(float(val), 4)
            vec[n_feat + idx] = 1.0
            lo, hi = spec["clip"]
            clipped = max(lo, min(hi, float(val)))
            if spec["log1p"]:
                clipped = math.log1p(max(clipped, 0.0))
            if spec["kind"] == "binary":
                normed = clipped
            else:
                normed = (clipped - self.means[name]) / self.stds[name]
                normed = max(-6.0, min(6.0, normed))
            vec[idx] = normed
        return vec, used

    def _encode_patient(
        self, x_pat: list[float]
    ) -> tuple[list[float], dict[str, Any]]:
        p1 = _linear(x_pat, self.pe0_w, self.pe0_b)
        p2, p2_xhat, p2_inv = _layer_norm(p1, self.pe1_w, self.pe1_b)
        p3 = _leaky_relu(p2, 0.2)
        p4 = _linear(p3, self.pe4_w, self.pe4_b)
        p5, p5_xhat, p5_inv = _layer_norm(p4, self.pe5_w, self.pe5_b)
        h_p = _leaky_relu(p5, 0.2)
        return h_p, {
            "p2": p2,
            "p2_xhat": p2_xhat,
            "p2_inv": p2_inv,
            "p5": p5,
            "p5_xhat": p5_xhat,
            "p5_inv": p5_inv,
        }

    def forward_with_cache(
        self, h_mol: list[float], x_pat: list[float]
    ) -> tuple[float, dict[str, Any]]:
        h_m0, mn_xhat, mn_inv = _layer_norm(h_mol, self.mn_w, self.mn_b)
        h_p, p_cache = self._encode_patient(x_pat)
        gamma: list[float] | None = None
        beta: list[float] | None = None
        if self.film_w is not None and self.film_b is not None:
            gb = _linear(h_p, self.film_w, self.film_b)
            gamma = gb[: self.mol_dim]
            beta = gb[self.mol_dim :]
            h_m = [
                m * (1.0 + 0.5 * math.tanh(g)) + b
                for m, g, b in zip(h_m0, gamma, beta)
            ]
        else:
            h_m = h_m0

        fused = h_m + h_p
        f1 = _linear(fused, self.hd0_w, self.hd0_b)
        f2, f2_xhat, f2_inv = _layer_norm(f1, self.hd1_w, self.hd1_b)
        f3 = _leaky_relu(f2, 0.2)
        logit = _linear(f3, self.hd4_w, self.hd4_b)[0]
        return logit, {
            "h_m0": h_m0,
            "mn_xhat": mn_xhat,
            "mn_inv": mn_inv,
            "h_p": h_p,
            "p_cache": p_cache,
            "gamma": gamma,
            "beta": beta,
            "f2": f2,
            "f2_xhat": f2_xhat,
            "f2_inv": f2_inv,
        }

    def forward_logit(self, h_mol: list[float], x_pat: list[float]) -> float:
        logit, _ = self.forward_with_cache(h_mol, x_pat)
        return logit

    def _backward_inputs(self, cache: dict[str, Any]) -> tuple[list[float], list[float]]:
        d_f3 = _linear_backward([1.0], self.hd4_w, len(cache["f2"]))
        d_f2 = _leaky_relu_backward(d_f3, cache["f2"], 0.2)
        d_f1 = _layer_norm_backward(d_f2, cache["f2_xhat"], cache["f2_inv"], self.hd1_w)
        d_fused = _linear_backward(d_f1, self.hd0_w, self.mol_dim + self.patient_hidden_dim)

        d_hm = d_fused[: self.mol_dim]
        d_hp = list(d_fused[self.mol_dim :])

        if cache["gamma"] is not None and self.film_w is not None:
            gamma = cache["gamma"]
            h_m0 = cache["h_m0"]
            t = [math.tanh(g) for g in gamma]
            d_hm0 = [dm * (1.0 + 0.5 * ti) for dm, ti in zip(d_hm, t)]
            d_gamma = [
                dm * m0 * 0.5 * (1.0 - ti * ti)
                for dm, m0, ti in zip(d_hm, h_m0, t)
            ]
            d_beta = list(d_hm)
            d_hp_film = _linear_backward(d_gamma + d_beta, self.film_w, self.patient_hidden_dim)
            d_hp = [a + b for a, b in zip(d_hp, d_hp_film)]
        else:
            d_hm0 = d_hm

        grad_m = _layer_norm_backward(d_hm0, cache["mn_xhat"], cache["mn_inv"], self.mn_w)

        pc = cache["p_cache"]
        d_p5 = _leaky_relu_backward(d_hp, pc["p5"], 0.2)
        d_p4 = _layer_norm_backward(d_p5, pc["p5_xhat"], pc["p5_inv"], self.pe5_w)
        d_p3 = _linear_backward(d_p4, self.pe4_w, self.patient_hidden_dim)
        d_p2 = _leaky_relu_backward(d_p3, pc["p2"], 0.2)
        d_p1 = _layer_norm_backward(d_p2, pc["p2_xhat"], pc["p2_inv"], self.pe1_w)
        grad_x = _linear_backward(d_p1, self.pe0_w, self.patient_input_dim)
        return grad_m, grad_x

    def explain_prediction(
        self,
        h_mol: list[float],
        x_pat: list[float],
        raw_values: dict[str, float],
    ) -> dict[str, Any]:
        logit_full, cache = self.forward_with_cache(h_mol, x_pat)
        prob_full = _sigmoid(logit_full)
        grad_m, grad_x = self._backward_inputs(cache)

        mol_gxi_l1 = sum(abs(g * v) for g, v in zip(grad_m, h_mol))
        pat_gxi_l1 = sum(abs(g * v) for g, v in zip(grad_x, x_pat))

        zero_pat = [0.0] * len(x_pat)
        zero_mol = [0.0] * len(h_mol)
        prob_mol_only = _sigmoid(self.forward_logit(h_mol, zero_pat))
        prob_pat_only = _sigmoid(self.forward_logit(zero_mol, x_pat))
        prob_empty = _sigmoid(self.forward_logit(zero_mol, zero_pat))

        film_stats = None
        if cache["gamma"] is not None and cache["beta"] is not None:
            scale_abs = [abs(0.5 * math.tanh(g)) for g in cache["gamma"]]
            beta_l2 = math.sqrt(sum(b * b for b in cache["beta"]))
            film_stats = {
                "mean_abs_scale_shift": round(sum(scale_abs) / len(scale_abs), 4),
                "max_abs_scale_shift": round(max(scale_abs), 4),
                "beta_l2_norm": round(beta_l2, 4),
            }

        n_feat = len(PATIENT_FEATURE_NAMES)
        attributions: list[dict[str, Any]] = []
        for idx, name in enumerate(PATIENT_FEATURE_NAMES):
            if x_pat[n_feat + idx] <= 0.5:
                continue
            x_val_neutral = list(x_pat)
            x_val_neutral[idx] = 0.0
            p_val_neutral = _sigmoid(self.forward_logit(h_mol, x_val_neutral))

            x_masked = list(x_val_neutral)
            x_masked[n_feat + idx] = 0.0
            l_wo = self.forward_logit(h_mol, x_masked)
            p_wo = _sigmoid(l_wo)

            delta_p = prob_full - p_wo
            delta_l = logit_full - l_wo
            value_only_delta_p = prob_full - p_val_neutral
            mask_only_delta_p = p_val_neutral - p_wo
            gxi = grad_x[idx] * x_pat[idx] + grad_x[n_feat + idx] * x_pat[n_feat + idx]
            attributions.append(
                {
                    "feature": name,
                    "raw_value": raw_values.get(name),
                    "delta_prob": round(delta_p, 5),
                    "value_only_delta_prob": round(value_only_delta_p, 5),
                    "mask_only_delta_prob": round(mask_only_delta_p, 5),
                    "delta_logit": round(delta_l, 4),
                    "grad_x_input": round(gxi, 4),
                    "direction": (
                        "increases_risk"
                        if delta_p > 0
                        else ("decreases_risk" if delta_p < 0 else "neutral")
                    ),
                    "value_direction": (
                        "increases_risk"
                        if value_only_delta_p > 0
                        else ("decreases_risk" if value_only_delta_p < 0 else "neutral")
                    ),
                }
            )

        attributions.sort(key=lambda row: abs(row["delta_prob"]), reverse=True)
        denom = mol_gxi_l1 + pat_gxi_l1
        mol_share = (mol_gxi_l1 / denom) if denom > 1e-12 else 0.5
        return {
            "enabled": True,
            "method": "exact_lofo_masking_and_grad_x_input",
            "full_probability": round(prob_full, 5),
            "baseline_no_patient_probability": round(prob_mol_only, 5),
            "baseline_no_molecule_probability": round(prob_pat_only, 5),
            "baseline_empty_probability": round(prob_empty, 5),
            "net_patient_delta_prob": round(prob_full - prob_mol_only, 5),
            "net_molecule_delta_prob": round(prob_full - prob_pat_only, 5),
            "modality_grad_share": {
                "molecular_h_mol": round(mol_share, 4),
                "patient_clinical": round(1.0 - mol_share, 4),
            },
            "film_gate": film_stats,
            "feature_attributions": attributions,
        }

    def predict(self, h_mol: list[float], patient_profile: dict[str, Any]) -> dict[str, Any]:
        x_pat, used_features = self.transform_profile(patient_profile)
        logit = self.forward_logit(h_mol, x_pat)
        ade_prob = _sigmoid(logit)
        risk_level, severity = _mimic_risk_band(ade_prob, self.thresholds)
        mm_xai = self.explain_prediction(h_mol, x_pat, raw_values=used_features)
        return {
            "clinical_ade_probability": ade_prob,
            "risk_level": risk_level,
            "severity": severity,
            "observed_features": list(used_features.keys()),
            "derived_values": used_features,
            "arm": self.arm,
            "backbone_checkpoint": self.backbone_checkpoint,
            "thresholds": self.thresholds,
            "xai": mm_xai,
        }


# ---------------------------------------------------------------------------
# Request validation & regimen aggregation
# ---------------------------------------------------------------------------


def _validate_patient_profile(patient_profile: Any) -> tuple[int, dict[str, Any]] | None:
    if patient_profile is None:
        return None
    if not isinstance(patient_profile, dict):
        return 400, {"error": "patient_profile must be a JSON object."}
    for key, val in patient_profile.items():
        if isinstance(val, (list, dict, tuple)):
            # No parser below can ever read a container, so accepting one means
            # silently answering from the unimodal branch while the caller thinks
            # patient context was applied.
            return 422, {"error": f"patient_profile.{key} must be a number, a string, or null"}
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            continue
        try:
            finite = math.isfinite(val)
        except OverflowError:
            # A JSON integer wider than a float64 (>=309 digits) is out of range,
            # not a server fault.
            finite = False
        if not finite:
            return 422, {"error": f"patient_profile.{key} must be a finite number"}
    return None


def _parse_regimen_drugs(drugs: Any) -> list[tuple[str, str]]:
    if not isinstance(drugs, list):
        raise ValueError("drugs must be a list of {name, smiles} objects")
    if not MIN_REGIMEN_DRUGS <= len(drugs) <= MAX_REGIMEN_DRUGS:
        raise ValueError(
            f"drugs must hold {MIN_REGIMEN_DRUGS}-{MAX_REGIMEN_DRUGS} entries, got {len(drugs)}"
        )
    parsed: list[tuple[str, str]] = []
    seen: set[str] = set()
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


def _regimen_pair_summary(i: int, j: int, result: dict[str, Any]) -> dict[str, Any]:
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
        "interaction_type": (
            {"label": predicted.get("label"), "description": predicted.get("description")}
            if predicted
            else None
        ),
    }


def _outside_catalog_error(message: str) -> tuple[int, dict[str, str]]:
    return 422, {"error": message, "hint": HOSTED_HINT}


class HostedDemoStore:
    """Read-only view over web/demo/ fixtures."""

    def __init__(self, demo_dir: Path = DEFAULT_DEMO_DIR):
        self.demo_dir = Path(demo_dir)
        self._drugs_payload = json.loads((self.demo_dir / "drugs.json").read_text(encoding="utf-8"))
        self._manifest = json.loads((self.demo_dir / "manifest.json").read_text(encoding="utf-8"))
        self._render_index: dict[str, str] = json.loads(
            (self.demo_dir / "render" / "index.json").read_text(encoding="utf-8")
        )
        self._smiles_to_name: dict[str, str] = {}
        self._name_lower_to_smiles: dict[str, str] = {}
        for item in self._drugs_payload["drugs"]:
            name = str(item["name"])
            smiles = str(item["smiles"])
            self._smiles_to_name[smiles] = name
            self._name_lower_to_smiles[name.lower()] = smiles
        self._pair_raw_cache: dict[str, str] = {}

        mm_path = self.demo_dir / "multimodal_head.json"
        if mm_path.is_file():
            self._multimodal_head: PureMultimodalFusionHead | None = PureMultimodalFusionHead(
                json.loads(mm_path.read_text(encoding="utf-8"))
            )
        else:
            self._multimodal_head = None

    @property
    def drugs_payload(self) -> dict[str, Any]:
        return self._drugs_payload

    @property
    def manifest(self) -> dict[str, Any]:
        return self._manifest

    @property
    def multimodal_head(self) -> PureMultimodalFusionHead | None:
        return self._multimodal_head

    def resolve_smiles(self, smiles: str) -> str | None:
        return self._smiles_to_name.get(smiles.strip())

    def resolve_name_to_smiles(self, name: str) -> str | None:
        return self._name_lower_to_smiles.get(name.strip().lower())

    def load_pair_fixture(self, name1: str, name2: str) -> dict[str, Any] | None:
        slug = pair_slug(name1, name2)
        raw = self._pair_raw_cache.get(slug)
        if raw is None:
            pair_path = self.demo_dir / "pairs" / f"{slug}.json"
            if not pair_path.is_file():
                return None
            raw = pair_path.read_text(encoding="utf-8")
            self._pair_raw_cache[slug] = raw
        return json.loads(raw)

    def load_render_bytes(self, smiles: str, atoms: list[int]) -> bytes | None:
        key = canonical_render_key(smiles, atoms)
        filename = self._render_index.get(key)
        if not filename:
            return None
        render_path = self.demo_dir / "render" / filename
        if not render_path.is_file():
            return None
        return render_path.read_bytes()

    def build_capabilities(self) -> dict[str, Any]:
        mm_enabled = self._multimodal_head is not None
        return {
            "deployment": "hosted_preview",
            "features": {
                "custom_smiles": False,
                "patient_context": mm_enabled,
                "atom_attribution": True,
                "mechanism_head": True,
                "regimen_screen": True,
                "molecule_render": True,
                "stage1_model": True,
            },
            "catalog": {
                "drugs": int(self._drugs_payload["count"]),
                "pairs": int(self._manifest["pair_count"]),
                "source": "data/drugs_database.json",
                "local_catalog_drugs": LOCAL_CATALOG_DRUGS,
            },
            "provenance": dict(self._manifest),
            "notice": HOSTED_NOTICE_MULTIMODAL if mm_enabled else HOSTED_NOTICE_UNIMODAL,
        }

    def predict_pair(
        self,
        smiles1: str,
        smiles2: str,
        patient_profile: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        started = time.perf_counter()
        err = _validate_patient_profile(patient_profile)
        if err is not None:
            return err

        name1 = self.resolve_smiles(smiles1)
        name2 = self.resolve_smiles(smiles2)
        if name1 is None or name2 is None:
            return _outside_catalog_error(
                "One or both SMILES strings are outside the hosted 20-drug catalog."
            )
        if name1 == name2:
            return _outside_catalog_error(
                f"Self-pair ({name1} + {name2}) is not in the hosted 380-pair catalog."
            )

        fixture = self.load_pair_fixture(name1, name2)
        if fixture is None:
            return _outside_catalog_error(
                f"No frozen prediction available for {name1} + {name2}."
            )

        h_mol = fixture.get("_h_mol")
        response = {k: v for k, v in fixture.items() if not k.startswith("_")}

        use_multimodal = has_clinical_patient_data(patient_profile)
        curated_safe_bypass = bool(
            response.get("clinical_curation_applied")
            and float(response.get("molecular_ddi_probability", 1.0)) <= 0.2
        )

        if use_multimodal and not curated_safe_bypass:
            if self._multimodal_head is not None and isinstance(h_mol, list):
                mm_result = self._multimodal_head.predict(h_mol, patient_profile or {})
                ade_prob = mm_result["clinical_ade_probability"]
                ade_rounded = round(ade_prob, 4)
                response["prediction_mode"] = "multimodal"
                response["outcome_source"] = "mimic_iv_proven_ade"
                response["heuristic_penalties_applied"] = False
                response["clinical_ade_probability"] = ade_rounded
                response["interaction_probability"] = ade_rounded
                response["personalized_risk_score"] = ade_rounded
                response["risk_level"] = mm_result["risk_level"]
                response["severity"] = mm_result["severity"]
                response["tier_applied"] = "multimodal_mimic_iv"
                response["patient_factors_used"] = {
                    "observed_features": mm_result["observed_features"],
                    "feature_values": mm_result["derived_values"],
                    "fusion_arm": mm_result["arm"],
                    "backbone_frozen_layer": "classifier[:6] (64-dim)",
                    "heuristic_penalties_applied": False,
                }
                response["multimodal"] = {
                    "enabled": True,
                    "fusion_arm": mm_result["arm"],
                    "backbone_checkpoint": mm_result["backbone_checkpoint"],
                    "backbone_frozen_layer": "classifier[:6] (512 -> 128 -> 64)",
                    "clinical_ade_probability": ade_rounded,
                    "risk_thresholds": mm_result["thresholds"],
                    "observed_features": mm_result["observed_features"],
                    "outcome_label": "MIMIC-IV proven hospital ADE among interacting-drug recipients",
                }
                response["multimodal_xai"] = mm_result["xai"]
                response["runtime_engine"] = (
                    "Hybrid PharmaGNN (Frozen 64-dim GNN + MIMIC-IV Multimodal Fusion)"
                )
            else:
                mm = dict(response.get("multimodal") or {})
                mm["enabled"] = False
                mm["reason"] = "hosted_preview_without_torch"
                mm["clinical_ade_probability"] = None
                mm["observed_features"] = []
                response["multimodal"] = mm

                pf = dict(response.get("patient_factors_used") or {})
                pf["observed_features"] = []
                pf["feature_values"] = {}
                pf["heuristic_penalties_applied"] = False
                pf["note"] = (
                    "Hosted preview runs without PyTorch; returned unimodal TDC DrugBank "
                    "screening without applying patient context."
                )
                response["patient_factors_used"] = pf
                response["multimodal_xai"] = {
                    "enabled": False,
                    "reason": "hosted_preview_without_torch",
                }

        response["inference_latency_ms"] = max(
            0.01, round((time.perf_counter() - started) * 1000, 2)
        )
        return 200, response

    def screen_regimen(
        self,
        drugs: Any,
        patient_profile: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        started = time.perf_counter()
        err = _validate_patient_profile(patient_profile)
        if err is not None:
            return err
        try:
            parsed = _parse_regimen_drugs(drugs)
        except ValueError as exc:
            return 422, {"error": str(exc)}

        for idx, (_, smi) in enumerate(parsed):
            if self.resolve_smiles(smi) is None:
                return _outside_catalog_error(
                    f"drugs[{idx}] SMILES is outside the hosted 20-drug catalog."
                )

        pairs: list[dict[str, Any]] = []
        for i, j in itertools.combinations(range(len(parsed)), 2):
            (_, smi1), (_, smi2) = parsed[i], parsed[j]
            status, result = self.predict_pair(smi1, smi2, patient_profile=patient_profile)
            if status != 200:
                return status, result
            pairs.append(_regimen_pair_summary(i, j, result))

        pairs.sort(
            key=lambda p: (p["available"], p["personalized_risk_score"] or 0.0),
            reverse=True,
        )
        return 200, {
            "method": "pairwise",
            "note": REGIMEN_SCREEN_NOTE,
            "drugs": [{"index": k, "name": n, "smiles": s} for k, (n, s) in enumerate(parsed)],
            "pair_count": len(pairs),
            "pairs": pairs,
            "patient_profile_applied": bool(
                patient_profile is not None and self._multimodal_head is not None
            ),
            "inference_latency_ms": max(
                0.01, round((time.perf_counter() - started) * 1000, 2)
            ),
        }


_STORE_CACHE: dict[Path, HostedDemoStore] = {}


def get_store(demo_dir: Path = DEFAULT_DEMO_DIR) -> HostedDemoStore:
    resolved = Path(demo_dir).resolve()
    store = _STORE_CACHE.get(resolved)
    if store is None:
        store = HostedDemoStore(resolved)
        _STORE_CACHE[resolved] = store
    return store


def dispatch_request(
    method: str,
    raw_path: str,
    body_bytes: bytes = b"",
    headers: dict[str, str] | None = None,
    store: HostedDemoStore | None = None,
) -> tuple[int, str, bytes, dict[str, str]]:
    """Pure HTTP dispatcher returning (status, content_type, body_bytes, extra_headers)."""
    active_store = store or get_store()
    try:
        path, qs = resolve_route(raw_path, headers=headers)
    except ValueError as exc:
        # urlparse rejects a malformed absolute-URI request-target, e.g. an
        # unclosed IPv6 bracket. That is a bad request, not a server fault, and
        # guarding here covers every entry point rather than each handler.
        body = json.dumps({"error": f"Malformed request target: {exc}"}).encode("utf-8")
        return (400, "application/json", body, {"Cache-Control": "no-store"})

    def json_resp(status: int, payload: Any) -> tuple[int, str, bytes, dict[str, str]]:
        return (
            status,
            "application/json",
            json.dumps(payload).encode("utf-8"),
            {"Cache-Control": "no-store"},
        )

    if method == "OPTIONS":
        return 204, "text/plain", b"", {
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type",
        }

    if method == "GET":
        if path == "/api/drugs":
            return json_resp(200, active_store.drugs_payload)

        if path == "/api/capabilities":
            return json_resp(200, active_store.build_capabilities())

        if path in ("/api/predict", "/predict"):
            d1 = qs.get("drug1", [""])[0].strip()
            d2 = qs.get("drug2", [""])[0].strip()
            if not d1 or not d2:
                return json_resp(400, {"error": "Both drug1 and drug2 must be specified."})
            explicit1 = (qs.get("drug1_smiles", [""])[0] or "").strip()
            explicit2 = (qs.get("drug2_smiles", [""])[0] or "").strip()
            smiles1 = explicit1 or active_store.resolve_name_to_smiles(d1)
            smiles2 = explicit2 or active_store.resolve_name_to_smiles(d2)
            if not smiles1 or not smiles2:
                unknown = [n for n, s in ((d1, smiles1), (d2, smiles2)) if not s]
                return json_resp(
                    *_outside_catalog_error(
                        f"Unknown drug name(s) outside the hosted catalog: {', '.join(unknown)}."
                    )
                )
            status, payload = active_store.predict_pair(smiles1, smiles2, patient_profile=None)
            return json_resp(status, payload)

        if path == "/api/render":
            smiles = qs.get("smiles", [""])[0].strip()
            if not smiles:
                return json_resp(400, {"error": "smiles required"})
            try:
                atoms = [int(x) for x in qs.get("atoms", [""])[0].split(",") if x.strip()]
            except ValueError:
                atoms = []
            png = active_store.load_render_bytes(smiles, atoms)
            if png is None:
                return json_resp(
                    *_outside_catalog_error(
                        "Molecule render is outside the hosted 20-drug catalog."
                    )
                )
            return 200, "image/png", png, {"Cache-Control": "public, max-age=86400"}

        return json_resp(404, {"error": "not found"})

    if method == "POST":
        if path not in ("/api/predict", "/predict", "/api/screen"):
            return json_resp(404, {"error": f"Unknown endpoint {path}"})
        if len(body_bytes) > MAX_REQUEST_BODY_BYTES:
            return json_resp(
                413, {"error": f"Request body exceeds {MAX_REQUEST_BODY_BYTES} bytes."}
            )
        try:
            payload = json.loads(body_bytes or b"{}")
        except ValueError as exc:
            return json_resp(400, {"error": f"Invalid JSON payload: {exc}"})
        except RecursionError:
            # Nesting deep enough to exhaust the C stack inside json.loads, which
            # fits well under MAX_REQUEST_BODY_BYTES. Not a server fault.
            return json_resp(400, {"error": "JSON payload is nested too deeply."})
        if not isinstance(payload, dict):
            return json_resp(400, {"error": "Request body must be a JSON object."})

        if path == "/api/screen":
            status, result = active_store.screen_regimen(
                payload.get("drugs"),
                patient_profile=payload.get("patient_profile"),
            )
            return json_resp(status, result)

        smiles1 = str(payload.get("drug1_smiles") or "").strip()
        smiles2 = str(payload.get("drug2_smiles") or "").strip()
        if not smiles1 or not smiles2:
            return json_resp(400, {"error": "drug1_smiles and drug2_smiles are required."})
        status, result = active_store.predict_pair(
            smiles1,
            smiles2,
            patient_profile=payload.get("patient_profile"),
        )
        return json_resp(status, result)

    return json_resp(405, {"error": f"Method {method} not allowed"})


class handler(BaseHTTPRequestHandler):
    """Vercel Python serverless entrypoint (also runnable under http.server.HTTPServer)."""

    store: HostedDemoStore | None = None

    def _send_dispatched(
        self,
        status: int,
        content_type: str,
        body: bytes,
        extra_headers: dict[str, str],
        send_body: bool = True,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        for key, value in extra_headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        # A HEAD reply carries the Content-Length a GET would, and no body. Writing
        # one desynchronises a keep-alive connection.
        if body and send_body:
            self.wfile.write(body)

    def _read_body(self) -> tuple[bytes | None, tuple[int, str, bytes, dict[str, str]] | None]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0:
            err = json.dumps({"error": "Invalid Content-Length header."}).encode("utf-8")
            return None, (400, "application/json", err, {})
        if length > MAX_REQUEST_BODY_BYTES:
            self.close_connection = True
            err = json.dumps(
                {"error": f"Request body exceeds {MAX_REQUEST_BODY_BYTES} bytes."}
            ).encode("utf-8")
            return None, (413, "application/json", err, {})
        return self.rfile.read(length) if length else b"", None

    def _dispatch(self, method: str, body: bytes = b"", send_body: bool = True) -> None:
        hdrs = {k: v for k, v in self.headers.items()}
        self._send_dispatched(
            *dispatch_request(
                method, self.path, body_bytes=body, headers=hdrs, store=self.store
            ),
            send_body=send_body,
        )

    def do_OPTIONS(self) -> None:
        self._dispatch("OPTIONS")

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        body, err = self._read_body()
        if err is not None:
            self._send_dispatched(*err)
            return
        self._dispatch("POST", body or b"")

    # HEAD is GET without the body: dispatch_request knows no HEAD, so routing it
    # verbatim answered 405 where GET answers 200, which reads as a broken API to
    # an uptime monitor or a reviewer running curl -I.
    def do_HEAD(self) -> None:
        self._dispatch("GET", send_body=False)

    # Without these, BaseHTTPRequestHandler answers 501 in HTML and the 405 JSON
    # branch in dispatch_request is unreachable.

    def do_PUT(self) -> None:
        self._dispatch("PUT")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")

    def do_PATCH(self) -> None:
        self._dispatch("PATCH")

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return
