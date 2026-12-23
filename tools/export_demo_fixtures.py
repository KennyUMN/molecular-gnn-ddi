"""Freeze deterministic PharmaGNN predictions and renders for the hosted preview.

Runs the real local prediction pipeline (api/app.py + src/explain.py) across
every ordered pair (A, B), A != B, of the 20-drug catalog in
data/drugs_database.json, freezes the exact responses and highlighted molecule
PNGs under web/demo/, and writes an auditable manifest.json.

Re-running produces byte-identical outputs for every file except
manifest.json's generated_at timestamp.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DEMO_DIR = PROJECT_ROOT / "web" / "demo"
DRUGS_DB_PATH = PROJECT_ROOT / "data" / "drugs_database.json"
RANDOM_CKPT_PATH = PROJECT_ROOT / "runs_kaggle" / "random" / "best_model.pt"
RANDOM_ONNX_PATH = PROJECT_ROOT / "runs_kaggle" / "random" / "molecular_gnn_ddi.onnx"
HYBRID_CKPT_PATH = PROJECT_ROOT / "runs_multimodal" / "best_hybrid_model.pt"


def slugify_drug_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"cannot build slug for drug name {name!r}")
    return slug


def pair_slug(drug1: str, drug2: str) -> str:
    return f"{slugify_drug_name(drug1)}__{slugify_drug_name(drug2)}"


def canonical_render_key(smiles: str, atoms: list[int] | tuple[int, ...]) -> str:
    unique_sorted = sorted({int(a) for a in atoms})
    atom_str = ",".join(str(a) for a in unique_sorted)
    return f"{smiles.strip()}|{atom_str}"


def render_filename(render_key: str) -> str:
    return f"{hashlib.sha1(render_key.encode('utf-8')).hexdigest()}.png"


def _file_digest(path: Path, factory) -> str | None:
    if not path.is_file():
        return None
    digest = factory()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_md5(path: Path) -> str | None:
    return _file_digest(path, hashlib.md5)


def _file_sha256(path: Path) -> str | None:
    """The digest a reviewer's own `shasum -a 256` prints for a served artifact."""
    return _file_digest(path, hashlib.sha256)


def _git_head_commit() -> str | None:
    git_dir = PROJECT_ROOT / ".git"
    head_file = git_dir / "HEAD"
    try:
        head = head_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not head.startswith("ref:"):
        return head[:40] or None
    ref_rel = head.split(" ", 1)[1].strip()
    ref_file = git_dir / ref_rel
    if ref_file.is_file():
        return ref_file.read_text(encoding="utf-8").strip()[:40] or None
    packed_refs = git_dir / "packed-refs"
    if packed_refs.is_file():
        for line in packed_refs.read_text(encoding="utf-8").splitlines():
            if line.startswith("#") or " " not in line:
                continue
            sha, ref_name = line.split(" ", 1)
            if ref_name.strip() == ref_rel:
                return sha.strip()[:40] or None
    return None


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _write_json_atomic(path: Path, payload: Any) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    _write_bytes_atomic(path, encoded)


def _prune_stale_files(directory: Path, keep_names: set[str], suffix: str) -> None:
    if not directory.is_dir():
        return
    for entry in directory.iterdir():
        if entry.is_file() and entry.suffix == suffix and entry.name not in keep_names:
            entry.unlink()


def load_catalog(drugs_db_path: Path = DRUGS_DB_PATH) -> list[dict[str, str]]:
    raw = json.loads(drugs_db_path.read_text(encoding="utf-8"))
    catalog = [{"name": str(name), "smiles": str(smiles)} for name, smiles in raw.items()]
    slugs = [slugify_drug_name(item["name"]) for item in catalog]
    if len(set(slugs)) != len(slugs):
        raise ValueError("drug catalog has colliding slugs")
    if len({item["smiles"] for item in catalog}) != len(catalog):
        raise ValueError("drug catalog has duplicate SMILES")
    return catalog


def _export_multimodal_head(
    output_dir: Path,
    hybrid_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Serialize the trained MIMIC-IV fusion head weights and normalizer stats."""
    import torch

    ckpt = torch.load(HYBRID_CKPT_PATH, map_location="cpu", weights_only=False)
    state_dict = ckpt["fusion_head_state_dict"]
    weights = {
        key: tensor.detach().cpu().tolist()
        for key, tensor in sorted(state_dict.items())
    }
    backbone_rel = str(hybrid_bundle["backbone_checkpoint"])
    backbone_path = (
        Path(backbone_rel) if os.path.isabs(backbone_rel) else PROJECT_ROOT / backbone_rel
    )
    payload = {
        "arm": str(hybrid_bundle["arm"]),
        "backbone_checkpoint": backbone_rel,
        "backbone_checkpoint_md5": _file_md5(backbone_path),
        "config": dict(ckpt["fusion_head_config"]),
        "hybrid_checkpoint": str(HYBRID_CKPT_PATH.relative_to(PROJECT_ROOT)),
        "hybrid_checkpoint_md5": _file_md5(HYBRID_CKPT_PATH),
        "normalizer": hybrid_bundle["normalizer"].to_dict(),
        "risk_thresholds": dict(hybrid_bundle["thresholds"]),
        "weights": weights,
    }
    _write_json_atomic(output_dir / "multimodal_head.json", payload)
    return payload


def export_demo_fixtures(
    output_dir: Path = DEFAULT_DEMO_DIR,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Run the real local pipeline for all ordered catalog pairs and freeze fixtures."""
    if not RANDOM_CKPT_PATH.is_file():
        raise FileNotFoundError(
            f"Missing required Stage 1 checkpoint: {RANDOM_CKPT_PATH}. "
            "Hosted fixtures must come from the benchmarked checkpoint, never curated fallbacks."
        )
    if not RANDOM_ONNX_PATH.is_file():
        raise FileNotFoundError(
            f"Missing required Stage 1 ONNX artifact: {RANDOM_ONNX_PATH}."
        )

    import rdkit
    import torch
    from api import app
    from src.explain import draw_highlighted_molecule

    catalog = load_catalog()
    output_dir = Path(output_dir)
    pairs_dir = output_dir / "pairs"
    render_dir = output_dir / "render"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    render_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hosted /api/drugs payload (20 catalog drugs only, never drugs_tdc.json).
    drugs_payload = {"count": len(catalog), "drugs": catalog}
    _write_json_atomic(output_dir / "drugs.json", drugs_payload)

    # Optional M2: export frozen MIMIC-IV fusion head + per-pair 64-dim backbone embeddings.
    hybrid_bundle = app.load_hybrid_model()
    mm_head_path = output_dir / "multimodal_head.json"
    multimodal_exported = False
    if hybrid_bundle is not None:
        _export_multimodal_head(output_dir, hybrid_bundle)
        multimodal_exported = True
    elif mm_head_path.exists():
        mm_head_path.unlink()

    # 2. Freeze every ordered pair (A, B), A != B, independently through build_prediction.
    #    Collect needed (smiles, atoms) render keys along the way.
    render_targets: dict[str, tuple[str, list[int]]] = {}
    for entry in catalog:
        key = canonical_render_key(entry["smiles"], [])
        render_targets[key] = (entry["smiles"], [])

    backends_observed: Counter[str] = Counter()
    runtimes_observed: Counter[str] = Counter()
    written_pair_files: set[str] = set()
    pair_count = 0

    for drug_a in catalog:
        for drug_b in catalog:
            if drug_a["name"] == drug_b["name"]:
                continue
            result = app.build_prediction(
                drug_a["smiles"],
                drug_b["smiles"],
                patient_profile=None,
                drug1=drug_a["name"],
                drug2=drug_b["name"],
            )
            if result is None:
                raise RuntimeError(
                    f"build_prediction returned None for {drug_a['name']} + {drug_b['name']}"
                )
            backend = str(result.get("stage1_backend") or "")
            if not backend.startswith("gnn"):
                raise RuntimeError(
                    f"Refusing to freeze non-GNN backend {backend!r} for "
                    f"{drug_a['name']} + {drug_b['name']}"
                )

            # Remove wall-clock variance so pair files are byte-identical on rerun.
            frozen = dict(result)
            frozen["inference_latency_ms"] = 0.0

            if multimodal_exported:
                d1, d2 = app._pair_batch(
                    drug_a["name"], drug_b["name"], drug_a["smiles"], drug_b["smiles"]
                )
                with torch.no_grad():
                    h_mol, _ = hybrid_bundle["model"].backbone.extract_pair_embedding(d1, d2)
                frozen["_h_mol"] = [float(v) for v in h_mol[0].detach().cpu().tolist()]

            filename = f"{pair_slug(drug_a['name'], drug_b['name'])}.json"
            _write_json_atomic(pairs_dir / filename, frozen)
            written_pair_files.add(filename)
            pair_count += 1

            backends_observed[backend] += 1
            runtime = str(result.get("stage1_runtime") or "none")
            runtimes_observed[runtime] += 1

            attrs = result.get("atom_attributions") or {}
            top1 = [int(i) for i in (attrs.get("drug1_top_atoms") or [])]
            top2 = [int(i) for i in (attrs.get("drug2_top_atoms") or [])]
            k1 = canonical_render_key(drug_a["smiles"], top1)
            k2 = canonical_render_key(drug_b["smiles"], top2)
            render_targets[k1] = (drug_a["smiles"], sorted(set(top1)))
            render_targets[k2] = (drug_b["smiles"], sorted(set(top2)))

    _prune_stale_files(pairs_dir, written_pair_files, ".json")

    # 3. Freeze every unique (smiles, atoms) molecule render via draw_highlighted_molecule.
    render_index: dict[str, str] = {}
    written_renders: set[str] = set()
    for key in sorted(render_targets):
        smiles, atoms = render_targets[key]
        fname = render_filename(key)
        fd, tmp_name = tempfile.mkstemp(dir=render_dir, prefix=".render_", suffix=".png")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            ok = draw_highlighted_molecule(smiles, atoms, str(tmp_path))
            if not ok:
                raise RuntimeError(f"draw_highlighted_molecule failed for {key!r}")
            os.replace(tmp_path, render_dir / fname)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
        render_index[key] = fname
        written_renders.add(fname)

    _prune_stale_files(render_dir, written_renders, ".png")
    _write_json_atomic(render_dir / "index.json", render_index)

    # 4. Auditable manifest tying every frozen number back to exact checkpoint hashes.
    timestamp = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    runtime_summary = " + ".join(
        f"{rt} ({count}/{pair_count})" for rt, count in sorted(runtimes_observed.items())
    )
    manifest = {
        "catalog_drugs": len(catalog),
        "checkpoint": str(RANDOM_CKPT_PATH.relative_to(PROJECT_ROOT)),
        "checkpoint_md5": _file_md5(RANDOM_CKPT_PATH),
        "checkpoint_sha256": _file_sha256(RANDOM_CKPT_PATH),
        "generated_at": timestamp,
        "git_commit": _git_head_commit(),
        "hybrid_checkpoint": str(HYBRID_CKPT_PATH.relative_to(PROJECT_ROOT)),
        "hybrid_checkpoint_md5": _file_md5(HYBRID_CKPT_PATH),
        "hybrid_checkpoint_sha256": _file_sha256(HYBRID_CKPT_PATH),
        "multimodal_head_exported": multimodal_exported,
        "pair_count": pair_count,
        "python_version": ".".join(str(x) for x in sys.version_info[:3]),
        "rdkit_version": str(rdkit.__version__),
        "render_count": len(render_index),
        "stage1_backends": dict(sorted(backends_observed.items())),
        "stage1_onnx": str(RANDOM_ONNX_PATH.relative_to(PROJECT_ROOT)),
        "stage1_onnx_md5": _file_md5(RANDOM_ONNX_PATH),
        "stage1_onnx_sha256": _file_sha256(RANDOM_ONNX_PATH),
        "stage1_runtime": runtime_summary,
        "stage1_runtimes": dict(sorted(runtimes_observed.items())),
        "torch_version": str(torch.__version__),
    }
    _write_json_atomic(output_dir / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DEMO_DIR,
        help="Destination directory for frozen fixtures (default: web/demo).",
    )
    parser.add_argument(
        "--generated-at",
        type=str,
        default=None,
        help="Optional UTC ISO timestamp override for reproducible manifest checks.",
    )
    args = parser.parse_args(argv)
    manifest = export_demo_fixtures(output_dir=args.output_dir, generated_at=args.generated_at)
    print(
        f"Exported {manifest['pair_count']} pairs and {manifest['render_count']} renders "
        f"to {args.output_dir} (backends={manifest['stage1_backends']}, "
        f"runtimes={manifest['stage1_runtimes']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
