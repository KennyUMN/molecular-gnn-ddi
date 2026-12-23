"""Score a drug pair with the exported Stage 1 ONNX graph.

The API's molecular probability comes from the same file whose size and
latency the manuscripts report (runs_kaggle/random/molecular_gnn_ddi.onnx,
815.4 KiB, ~0.21 ms single-thread in runs_kaggle/onnx_latency.json), run with
the same single-thread ONNX Runtime settings as bench_onnx_latency.py.

Gradient attributions need the PyTorch weights, so the API keeps the
checkpoint loaded beside this session. `parity_delta` checks on load that the
two agree on a real pair; a mismatch means the ONNX file was exported from a
different checkpoint (audit 8.9 found exactly that for models/*.onnx), and the
caller must then refuse it.
"""
import numpy as np

# Exporter parity on real pairs is <= 3.94e-6 (runs_kaggle/onnx_parity_real.json);
# a different checkpoint differs by orders of magnitude more.
PARITY_TOLERANCE = 1e-4

# Aspirin + Warfarin, the same real pair bench_onnx_latency.py times.
PARITY_PAIR = ("CC(=O)OC1=CC=CC=C1C(=O)O",
               "CC(=O)CC(C1=CC=CC=C1)C2=C(O)C3=CC=CC=C3OC2=O")


def open_session(path, threads=1):
    """ONNX Runtime CPU session with the benchmark's thread settings."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = threads
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def pair_feed(graph1, graph2):
    """Map two `smiles_to_graph` dicts onto the exported input names.

    One molecule per side: the exported graph pools by the batch vector, so
    every atom carries molecule id 0.
    """
    return {
        "x1": graph1["x"].numpy().astype(np.float32),
        "edge_index1": graph1["edge_index"].numpy().astype(np.int64),
        "batch1": np.zeros(graph1["num_nodes"], dtype=np.int64),
        "x2": graph2["x"].numpy().astype(np.float32),
        "edge_index2": graph2["edge_index"].numpy().astype(np.int64),
        "batch2": np.zeros(graph2["num_nodes"], dtype=np.int64),
    }


def onnx_probability(session, graph1, graph2):
    """Interaction probability for one pair from the ONNX session."""
    (prob,) = session.run(["interaction_probability"], pair_feed(graph1, graph2))
    return float(np.asarray(prob).reshape(-1)[0])


def parity_delta(session, model, smiles_pair=PARITY_PAIR):
    """|p_onnx - p_torch| on a real pair, both orientations; the larger is returned."""
    import torch

    from src.dataset import collate_ddi_batch, smiles_to_graph

    g1, g2 = smiles_to_graph(smiles_pair[0]), smiles_to_graph(smiles_pair[1])
    worst = 0.0
    for a, b in ((g1, g2), (g2, g1)):
        batch = collate_ddi_batch([{"d1_name": "a", "d2_name": "b", "d1_graph": a,
                                    "d2_graph": b, "label": torch.tensor(0.0)}])
        with torch.no_grad():
            p_torch = float(model(batch["d1"], batch["d2"])["prob"].item())
        worst = max(worst, abs(onnx_probability(session, a, b) - p_torch))
    return worst
