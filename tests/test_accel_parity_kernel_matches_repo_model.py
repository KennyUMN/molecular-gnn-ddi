"""The T4 accelerator-parity kernel must carry the repo model, unmodified.

Two things make the Kaggle PharmaGNN arm comparable to the local/MPS runs:
the embedded architecture is byte-identical to src/model.py, and the static-batch
adapter the kernel trains through computes the same logits as MolecularGNN_DDI.forward.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "kaggle" / "accel_parity" / "pharmagnn-accel-parity-t4.py"
MODEL_SRC = ROOT / "src" / "model.py"
BEGIN_MARK = (
    "# === BEGIN verbatim src/model.py (regenerate: python scripts/build_accel_parity_kernel.py "
    "--arch pharmagnn --splits cold_start) ==="
)
END_MARK = "# === END verbatim src/model.py ==="


def _kernel_text() -> str:
    assert KERNEL.exists(), f"missing generated kernel: {KERNEL}"
    return KERNEL.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def kernel_module():
    spec = importlib.util.spec_from_file_location("accel_parity_kernel", KERNEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_embedded_model_is_verbatim_src_model():
    text = _kernel_text()
    start = text.index(BEGIN_MARK) + len(BEGIN_MARK)
    end = text.index(END_MARK)
    embedded = text[start:end].strip("\n")
    assert embedded == MODEL_SRC.read_text(encoding="utf-8").rstrip("\n"), (
        "kaggle/accel_parity kernel is stale; run python scripts/build_accel_parity_kernel.py"
    )


def test_kernel_builds_pharmagnn_with_shipped_hyperparameters(kernel_module):
    model = kernel_module.make_model("pharmagnn", hidden_dim=64, dropout=0.15)
    core = model.core
    assert isinstance(core, kernel_module.MolecularGNN_DDI)
    assert len(core.gnn_layers) == 3
    assert core.substructure_pooler.num_substructures == 4
    assert core.edge_dim is None
    assert sum(p.numel() for p in model.parameters()) == 118021


def test_static_adapter_matches_core_forward(kernel_module):
    torch.manual_seed(0)
    model = kernel_module.make_model("pharmagnn", hidden_dim=64, dropout=0.15)
    model.eval()

    # Three molecules of 5, 7 and 4 atoms, batched exactly as the kernel does.
    sizes = [5, 7, 4]
    xs, eis, batch = [], [], []
    offset = 0
    for graph_id, n in enumerate(sizes):
        xs.append(torch.randn(n, 24))
        src = torch.arange(n - 1)
        dst = src + 1
        edges = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])]) + offset
        eis.append(edges)
        batch.append(torch.full((n,), graph_id, dtype=torch.long))
        offset += n
    x = torch.cat(xs)
    ei = torch.cat(eis, dim=1)
    b = torch.cat(batch)
    idx_a = torch.tensor([0, 1, 2, 0])
    idx_b = torch.tensor([1, 2, 0, 2])

    with torch.no_grad():
        indexed = model.forward_indexed(x, ei, b, len(sizes), idx_a, idx_b)

    # Reference: the shipped forward, fed pair-wise batches of the same graphs.
    def pair_graph(ids):
        parts_x, parts_ei, parts_b = [], [], []
        running = 0
        for row, gid in enumerate(ids.tolist()):
            n = sizes[gid]
            parts_x.append(xs[gid])
            parts_ei.append(eis[gid] - sum(sizes[:gid]) + running)
            parts_b.append(torch.full((n,), row, dtype=torch.long))
            running += n
        return {"x": torch.cat(parts_x), "edge_index": torch.cat(parts_ei, dim=1), "batch": torch.cat(parts_b)}

    with torch.no_grad():
        reference = model.core(pair_graph(idx_a), pair_graph(idx_b))["logits"]

    assert torch.allclose(indexed, reference, atol=1e-5), (indexed, reference)


def test_kernel_metadata_targets_t4_and_the_structkeyed_bundle():
    import json

    meta = json.loads((KERNEL.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert "kennyvws/pharmagnn-h2h-rdkit2023096" in meta["dataset_sources"]
    assert meta["code_file"] == KERNEL.name
