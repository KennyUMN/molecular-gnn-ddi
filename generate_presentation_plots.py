"""Plot untuk presentasi/paper. Semua angka dibaca dari artefak run Kaggle:
runs_kaggle/<split>/history.json, runs_kaggle/<split>/test_predictions.npz (kunci y, p),
runs_kaggle/eval_metrics.json. Tidak ada angka yang diketik manual.

    python generate_presentation_plots.py   (jalankan dari root repo)
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

os.makedirs("paper", exist_ok=True)

SPLITS = [("random", "Random", "#1E40AF", "-"),
          ("cold_start", "Cold-Start", "#059669", "-"),
          ("scaffold", "Scaffold", "#DC2626", "--")]

with open("runs_kaggle/eval_metrics.json") as f:
    metrics = json.load(f)
hist = {}
for key, _, _, _ in SPLITS:
    with open(f"runs_kaggle/{key}/history.json") as f:
        hist[key] = json.load(f)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

# 1. Kurva validasi (bukan test). Angka test ditulis terpisah di legenda.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
for key, label, color, ls in SPLITS:
    eps = [h["epoch"] for h in hist[key]]
    val_loss = [h["val"]["loss"] for h in hist[key]]
    val_auc = [h["val"]["auroc"] for h in hist[key]]
    ax1.plot(eps, val_loss, color=color, linewidth=2.2, linestyle=ls, label=f"{label} (val loss)")
    ax2.plot(eps, val_auc, color=color, linewidth=2.2, linestyle=ls,
             label=f"{label}: val AUROC maks {max(val_auc):.4f} | test AUROC {metrics[key]['auroc']:.4f}")
ax1.set_title("A. Validation Loss", fontsize=12, fontweight="bold", pad=10)
ax1.set_xlabel("Epoch", fontsize=10)
ax1.set_ylabel("Binary Cross Entropy Loss (validation)", fontsize=10)
ax1.legend(loc="upper right", frameon=True, fontsize=9)
ax2.set_title("B. Validation AUROC (garis); test AUROC hanya di legenda", fontsize=12, fontweight="bold", pad=10)
ax2.set_xlabel("Epoch", fontsize=10)
ax2.set_ylabel("Validation AUROC", fontsize=10)
ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
plt.tight_layout()
fig.savefig("paper/empirical_training_curves.png", dpi=300)
plt.close(fig)
print("Saved paper/empirical_training_curves.png")

# 2. PharmaGNN per split (test), dari eval_metrics.json
fig2, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
order = [("random", "Random"), ("scaffold", "Scaffold"), ("cold_start", "Cold-Start")]
x = np.arange(len(order))
width = 0.35
aur = [metrics[k]["auroc"] for k, _ in order]
apr = [metrics[k]["auprc"] for k, _ in order]
r1 = ax.bar(x - width / 2, aur, width, label="Test AUROC", color="#3B82F6", edgecolor="#1D4ED8")
r2 = ax.bar(x + width / 2, apr, width, label="Test AUPRC", color="#10B981", edgecolor="#047857")
for rects in (r1, r2):
    for rect in rects:
        ax.annotate(f"{rect.get_height():.4f}", xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, fontweight="semibold")
ax.set_xticks(x)
ax.set_xticklabels([f"{lbl}\n(n test = {metrics[k]['n']:,})" for k, lbl in order], fontsize=10)
ax.set_ylim(0.5, 1.05)
ax.set_ylabel("Test metric", fontsize=11, fontweight="bold")
ax.set_title("PharmaGNN: Test AUROC/AUPRC per Split (satu seed per split)", fontsize=12, fontweight="bold", pad=12)
ax.legend(loc="upper right", frameon=True, fontsize=9.5)
fig2.text(0.5, 0.01, "Sumber: runs_kaggle/eval_metrics.json. Random split terinflasi shortcut identitas obat; "
          "protokol berbeda dari model lain, tidak dibandingkan di sini.", ha="center", fontsize=8)
plt.tight_layout(rect=(0, 0.03, 1, 1))
fig2.savefig("paper/split_generalization_comparison.png", dpi=300)
plt.close(fig2)
print("Saved paper/split_generalization_comparison.png")

# 3. ROC + reliability dari test_predictions.npz
fig3, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
for key, label, color, ls in SPLITS:
    d = np.load(f"runs_kaggle/{key}/test_predictions.npz")
    y, p = d["y"], d["p"]
    fpr, tpr, _ = roc_curve(y, p)
    a1.plot(fpr, tpr, color=color, linestyle=ls, linewidth=2, label=f"{label} (AUROC {roc_auc_score(y, p):.4f})")
    edges = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
    bins = [b for b in range(10) if (idx == b).any()]
    a2.plot([p[idx == b].mean() for b in bins], [y[idx == b].mean() for b in bins], marker="o",
            color=color, linestyle=ls, label=f"{label} (ECE {metrics[key]['ece_10bin']:.4f})")
a1.plot([0, 1], [0, 1], color="#6B7280", linestyle=":")
a1.set_title("A. ROC pada test set tiap split", fontsize=12, fontweight="bold")
a1.set_xlabel("False positive rate")
a1.set_ylabel("True positive rate")
a1.legend(loc="lower right", fontsize=9)
a2.plot([0, 1], [0, 1], color="#6B7280", linestyle=":")
a2.set_title("B. Reliability (10 bin)", fontsize=12, fontweight="bold")
a2.set_xlabel("Mean predicted probability")
a2.set_ylabel("Observed positive fraction")
a2.legend(loc="upper left", fontsize=9)
fig3.text(0.5, 0.005, "Sumber: runs_kaggle/<split>/test_predictions.npz (satu seed per split)", ha="center", fontsize=8)
plt.tight_layout(rect=(0, 0.03, 1, 1))
fig3.savefig("paper/scaffold_leakage_diagram.png", dpi=300)
plt.close(fig3)
print("Saved paper/scaffold_leakage_diagram.png")
