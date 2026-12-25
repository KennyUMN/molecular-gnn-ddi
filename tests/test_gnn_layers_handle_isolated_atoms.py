"""Isolated atoms must survive message passing in the head-to-head GNN baselines.

Both external baselines guarded the edgeless case at the *batch* level
(``if edge_index.numel() == 0``). That guard only fires when every graph in the
batch is edgeless, which never happens in training: the runner packs all unique
drug graphs into one tensor, so a lone atom sits beside thousands of bonded ones
and the guard stays dormant. SSI-DDI's GATv2 layer then built its output by
``index_add`` into zeros, leaving every atom with no incoming edge at exactly
zero and erasing its identity -- while PharmaGNN's own layer
(``src/model.py:73-76``) has always carried a per-node fallback.

That asymmetry depressed the published SSI-DDI arm, because 50 of the 294 drugs
in the structure-keyed scaffold test fold carry at least one isolated atom.
These tests pin the fix as behaviour: a graph must encode the same way alone as
it does inside a packed batch.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

REPO = Path(__file__).resolve().parents[1]

# Both runners carry their own copy of these layers: the local script and the
# Kaggle T4 kernel. They have to stay in step, so every test runs against both.
SOURCES = {
    "local": REPO / "scripts" / "run_head_to_head_gnns.py",
    "kaggle": REPO / "kaggle" / "accel_parity" / "kernel_base.py",
}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(f"_isoatom_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module", params=sorted(SOURCES), ids=sorted(SOURCES))
def runner(request):
    path = SOURCES[request.param]
    if not path.exists():
        pytest.skip(f"{path} not present")
    try:
        return _load(request.param, path)
    except ImportError as exc:  # sklearn/pandas absent in a trimmed env
        pytest.skip(f"cannot import {path.name}: {exc}")


def _packed_and_lone():
    """One isolated atom (row 0) packed beside a bonded two-atom graph.

    Returns the packed tensors plus the isolated atom on its own, which is the
    same molecule the batch-level guard would have handled correctly.
    """
    torch.manual_seed(0)
    x = torch.randn(3, 24)
    edge_index = torch.tensor([[1, 2], [2, 1]], dtype=torch.long)
    empty = torch.empty((2, 0), dtype=torch.long)
    return x, edge_index, x[:1].clone(), empty


def test_gat_encodes_a_lone_atom_the_same_way_inside_a_batch(runner) -> None:
    """The defect was invisible to any single-graph test: it needed a batch where
    some other graph has edges, so the batch-level guard never fires."""
    layer = runner.FastGATv2Layer(in_dim=24, out_dim=64, heads=4, dropout=0.15).eval()
    x, edge_index, lone_x, empty = _packed_and_lone()

    with torch.no_grad():
        packed = layer(x, edge_index)
        lone = layer(lone_x, empty)

    torch.testing.assert_close(packed[0], lone[0], msg=(
        "the isolated atom encodes differently inside a packed batch than alone; "
        "the per-node in_degree fallback is missing or wrong"
    ))


def test_gat_does_not_zero_an_isolated_atom(runner) -> None:
    """Pins the failure mode itself, so a future refactor that reintroduces the
    all-zeros row fails here even if the parity test above is deleted."""
    layer = runner.FastGATv2Layer(in_dim=24, out_dim=64, heads=4, dropout=0.15).eval()
    x, edge_index, _, _ = _packed_and_lone()

    with torch.no_grad():
        packed = layer(x, edge_index)

    assert packed[0].abs().sum() > 0, (
        "the isolated atom's row is all zeros, so its features were erased"
    )
    # The two bonded atoms must be untouched by the fix.
    assert packed[1].abs().sum() > 0 and packed[2].abs().sum() > 0


def test_gated_mp_encodes_a_lone_atom_the_same_way_inside_a_batch(runner) -> None:
    """GMPNN-CS never zeroed anything -- its batched path runs a learned
    self-update with a zero aggregate -- but its lone-graph guard returned h
    unchanged, so the two paths still disagreed."""
    layer = runner.FastGatedMPLayer(hidden_dim=64, dropout=0.15).eval()
    torch.manual_seed(1)
    h = torch.randn(3, 64)
    edge_index = torch.tensor([[1, 2], [2, 1]], dtype=torch.long)
    empty = torch.empty((2, 0), dtype=torch.long)
    deg = torch.zeros(3).index_add(0, edge_index[1], torch.ones(edge_index.size(1)))
    inv_deg = (1.0 / deg.clamp(min=1.0)).unsqueeze(-1)

    with torch.no_grad():
        packed = layer(h, edge_index, inv_deg)
        lone = layer(h[:1].clone(), empty, inv_deg[:1].clone())

    torch.testing.assert_close(packed[0], lone[0], msg=(
        "the isolated atom's gated update differs between the lone and packed paths"
    ))


def test_both_runners_agree_on_isolated_atom_handling() -> None:
    """The local script and the Kaggle kernel publish into the same table, so a
    fix applied to only one of them would silently split the numbers."""
    modules = {}
    for name, path in SOURCES.items():
        if not path.exists():
            pytest.skip(f"{path} not present")
        try:
            modules[name] = _load(f"pair_{name}", path)
        except ImportError as exc:
            pytest.skip(f"cannot import {path.name}: {exc}")

    x, edge_index, _, _ = _packed_and_lone()
    outputs = {}
    for name, module in modules.items():
        torch.manual_seed(7)  # identical initialisation on both sides
        layer = module.FastGATv2Layer(in_dim=24, out_dim=64, heads=4, dropout=0.15).eval()
        with torch.no_grad():
            outputs[name] = layer(x, edge_index)

    names = sorted(outputs)
    torch.testing.assert_close(outputs[names[0]], outputs[names[1]], msg=(
        "the local runner and the Kaggle kernel encode the same graph differently; "
        "patch both copies of FastGATv2Layer, not just one"
    ))
