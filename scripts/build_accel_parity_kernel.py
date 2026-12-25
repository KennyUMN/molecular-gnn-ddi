"""Assemble the Kaggle accelerator-parity kernel (PharmaGNN on the baselines' 2x T4).

The kernel is the committed 2x T4 head-to-head runner (kaggle/accel_parity/kernel_base.py,
pulled from kennyvws/pharmagnn-h2h-2xt4-parity) with src/model.py embedded verbatim and a
static-batch adapter around MolecularGNN_DDI, so PharmaGNN trains through the identical
batching, optimiser, scheduler and early-stopping path that produced the SSI-DDI and
GMPNN-CS numbers on the same Tesla T4 hardware and the same structure-keyed splits.

Regenerate after any src/model.py change:
    python scripts/build_accel_parity_kernel.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "kaggle" / "accel_parity" / "kernel_base.py"
MODEL = ROOT / "src" / "model.py"
OUT = ROOT / "kaggle" / "accel_parity" / "pharmagnn-accel-parity-t4.py"

BEGIN_MARK = (
    "# === BEGIN verbatim src/model.py (regenerate: python scripts/build_accel_parity_kernel.py "
    "--arch pharmagnn --splits cold_start) ==="
)
END_MARK = "# === END verbatim src/model.py ==="

ADAPTER = '''

class PharmaGNNStatic(nn.Module):
    """Static-batch adapter around the repo MolecularGNN_DDI.

    Exposes the encode_unique_graphs / head / forward_indexed surface that
    run_epoch_static drives for SSI-DDI and GMPNN-CS, so the three architectures
    share one batching path, one optimiser schedule and one device. The maths is
    MolecularGNN_DDI._encode_pair_representation followed by its classifier: GATv2
    encode -> K substructure tokens -> shared bi-directional cross-attention ->
    commutative [product, abs-difference] fusion -> MLP head.
    """

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def encode_unique_graphs(self, x, ei, b, ng):
        h = self.core.encode_molecular_graph(x, ei, None)
        tokens, _ = self.core.substructure_pooler(h, b, ng)
        return tokens

    def head(self, tok_a, tok_b):
        att_a, att_b, _, _ = self.core.cross_attention(tok_a, tok_b)
        flat_a = att_a.reshape(att_a.size(0), -1)
        flat_b = att_b.reshape(att_b.size(0), -1)
        pair = torch.cat([flat_a * flat_b, torch.abs(flat_a - flat_b)], dim=-1)
        return self.core.classifier(pair).squeeze(-1)

    def forward_indexed(self, x, ei, b, ng, idx_a, idx_b):
        subs = self.encode_unique_graphs(x, ei, b, ng)
        return self.head(subs[idx_a], subs[idx_b])

    def forward(self, x, ei, b, ng, idx_a, idx_b):
        return self.forward_indexed(x, ei, b, ng, idx_a, idx_b)
'''

MAIN = '''

# Kaggle script kernels take no command line, so the run scope lives here. It is
# whatever --splits the regenerate command above passed; one split per run stays
# inside the session time limit.
DEFAULT_SPLITS = (__SPLITS__)


def merge_worker_jsons(arch: str, out_dir: Path, parts: list[Path]) -> dict:
    """Fold per-GPU seed shards of one architecture back into one summary file."""
    merged: dict = {}
    for part in parts:
        if not part.exists():
            continue
        shard = json.loads(part.read_text(encoding="utf-8"))
        for split, by_arch in shard.items():
            block = by_arch[arch]
            tgt = merged.setdefault(split, {}).setdefault(arch, None)
            if tgt is None:
                merged[split][arch] = json.loads(json.dumps(block))
                continue
            tgt["per_seed"].update(block["per_seed"])
            tgt["epochs_run"].update(block["epochs_run"])
            tgt["best_epoch"].update(block["best_epoch"])
            tgt["elapsed_sec"] = max(tgt["elapsed_sec"], block["elapsed_sec"])
    for split, by_arch in merged.items():
        block = by_arch[arch]
        per_seed = {k: block["per_seed"][k] for k in sorted(block["per_seed"], key=int)}
        block["per_seed"] = per_seed
        block["seeds"] = [int(k) for k in per_seed]
        block["per_seed_auroc"] = {s: m["auroc"] for s, m in per_seed.items()}
        block.update({k: v for k, v in summarize_seeds(per_seed).items()})
    path = out_dir / f"head_to_head_{arch}_structkeyed.json"
    path.write_text(json.dumps(merged, indent=2) + "\\n", encoding="utf-8")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker_arch", choices=["ssi_ddi", "gmpnn_cs", "pharmagnn"], default=None)
    ap.add_argument("--arch", choices=["ssi_ddi", "gmpnn_cs", "pharmagnn"], default="__ARCH__")
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--out_dir", default="/kaggle/working" if Path("/kaggle/working").exists() else ".")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS), choices=["cold_start", "scaffold"])
    ap.add_argument("--suffix", default="")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    bundle_path = find_bundle(args.bundle)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.worker_arch:
        run_worker(args.worker_arch, bundle_path, out_dir, args.seeds, args.epochs, args.patience,
                   args.batch_size, args.lr, splits=tuple(args.splits), suffix=args.suffix)
        return

    t0 = time.time()
    n_gpus = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    print(f"[coordinator] torch={torch.__version__} n_gpus={n_gpus} gpus={gpu_names} bundle={bundle_path}", flush=True)
    print(f"[coordinator] arch={args.arch} seeds={args.seeds} splits={args.splits}", flush=True)

    lanes = max(n_gpus, 1)
    groups = [args.seeds[i::lanes] for i in range(lanes)]
    groups = [g for g in groups if g]
    common = [
        "--bundle", str(bundle_path),
        "--out_dir", str(out_dir),
        "--epochs", str(args.epochs),
        "--patience", str(args.patience),
        "--batch_size", str(args.batch_size),
        "--lr", str(args.lr),
        "--splits", *args.splits,
    ]

    procs = []
    logs = []
    for gpu, seeds in enumerate(groups):
        suffix = f"_g{gpu}"
        log_path = out_dir / f"worker_{args.arch}{suffix}.log"
        handle = open(log_path, "w", encoding="utf-8")
        cmd = [sys.executable, "-u", os.path.abspath(__file__), "--worker_arch", args.arch,
               "--suffix", suffix, "--seeds", *[str(s) for s in seeds], *common]
        print(f"[coordinator] GPU {gpu} -> {args.arch} seeds={seeds}", flush=True)
        procs.append(subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}))
        logs.append((log_path, handle))

    while any(p.poll() is None for p in procs):
        time.sleep(15)
        for log_path, _ in logs:
            if log_path.exists():
                lines = log_path.read_text(encoding="utf-8").strip().splitlines()
                if lines:
                    print(f"  [{log_path.stem}] {lines[-1]}", flush=True)

    rcs = [p.wait() for p in procs]
    for _, handle in logs:
        handle.close()
    for log_path, _ in logs:
        print(f"\\n=== FULL LOG {log_path.name} ===", flush=True)
        print(log_path.read_text(encoding="utf-8"), flush=True)

    parts = [out_dir / f"head_to_head_{args.arch}_structkeyed_g{i}.json" for i in range(len(groups))]
    merged = merge_worker_jsons(args.arch, out_dir, parts)
    for split, by_arch in merged.items():
        block = by_arch[args.arch]
        print(f"=== MERGED [{args.arch} | {split}] AUROC={block[\'auroc\'][\'mean\']:.4f} +/- "
              f"{block[\'auroc\'][\'sd\']:.4f} over seeds {block[\'seeds\']} ===", flush=True)
    print(f"[coordinator] worker exit codes={rcs} total={time.time()-t0:.0f}s", flush=True)
    sys.exit(0 if all(rc == 0 for rc in rcs) else 1)


if __name__ == "__main__":
    main()
'''

PATCHES = [
    (
        "def run_worker(arch: str, bundle_path: Path, out_dir: Path, seeds: list[int], epochs: int, patience: int, batch_size: int, lr: float) -> None:",
        "def run_worker(arch: str, bundle_path: Path, out_dir: Path, seeds: list[int], epochs: int, patience: int, batch_size: int, lr: float,\n               splits: tuple[str, ...] = (\"cold_start\", \"scaffold\"), suffix: str = \"\") -> None:",
    ),
    (
        '    out_json = out_dir / f"head_to_head_{arch}_structkeyed.json"',
        '    out_json = out_dir / f"head_to_head_{arch}_structkeyed{suffix}.json"',
    ),
    (
        '    for split in ("cold_start", "scaffold"):',
        "    for split in splits:",
    ),
    (
        '    if arch == "gmpnn_cs":',
        '    if arch == "pharmagnn":\n        return PharmaGNNStatic(MolecularGNN_DDI(in_atom_features=24, hidden_dim=hidden_dim,\n                                              num_gnn_layers=3, num_substructures=4,\n                                              dropout=dropout, edge_dim=None))\n    if arch == "gmpnn_cs":',
    ),
]


def build(arch: str, splits: tuple[str, ...]) -> str:
    base = BASE.read_text(encoding="utf-8")
    head = base.split("def main() -> None:")[0].rstrip() + "\n"
    for old, new in PATCHES:
        if head.count(old) != 1:
            raise SystemExit(f"anchor not found exactly once in kernel_base.py: {old[:60]}")
        head = head.replace(old, new)
    model_src = MODEL.read_text(encoding="utf-8")
    parts = [
        head,
        "",
        BEGIN_MARK,
        model_src.rstrip(),
        END_MARK,
        ADAPTER.rstrip(),
        "",
        MAIN.lstrip("\n").replace("__ARCH__", arch).replace(
            "__SPLITS__", ", ".join(f'"{s}"' for s in splits) + ("," if len(splits) == 1 else "")
        ),
    ]
    return "\n".join(parts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    # Kaggle script kernels take no command line, so the run scope has to be baked
    # into the generated file. Passing it here keeps the scope in the build command
    # and in shell history, rather than as a default somebody edits and forgets.
    ap.add_argument("--arch", choices=["ssi_ddi", "gmpnn_cs", "pharmagnn"], required=True)
    # No default: the committed kernel bakes one scope in, and a default here
    # silently replaces it the next time anybody regenerates after a model change.
    ap.add_argument("--splits", nargs="+", choices=["cold_start", "scaffold"], required=True)
    opts = ap.parse_args()
    text = build(opts.arch, tuple(opts.splits))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({len(text)} chars) arch={opts.arch} splits={opts.splits}")
