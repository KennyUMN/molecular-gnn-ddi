# 🧬 PharmaGNN: Substructure Cross-Attention GNN for Drug-Drug Interaction

> **Language:** **English** · [Bahasa Indonesia](README.md)

> **Final Project — IF542 Deep Learning (3 credits)**  
> **Universitas Multimedia Nusantara (UMN) — Odd Semester 2026/2027**  
> **Course lecturer:** Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.  
> **Evaluation Weight:** 50% Final Grade  
> **Team members:**  
> 1. Amanda Aliyah (00000135964)  
> 2. Aisha Reissani Sopyan (00000136172)  
> 3. Kenny Valent Winalda Sembiring (00000136177)  
> 4. Vaurolla Az Zahra (00000139045)  
>
> **Repository:** https://github.com/KennyUMN/molecular-gnn-ddi  

[![Architecture Diagram](https://img.shields.io/badge/Architecture-Animated%20Trace-8B5CF6?style=for-the-badge&logo=github-actions)](docs/architecture.gif)
[![JMIR Manuscript PDF](https://img.shields.io/badge/JMIR%20Manuscript-PDF%20Proof-0284C7?style=for-the-badge&logo=adobe-acrobat-reader)](paper/jmir/PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.pdf)
[![Coursework Archive](https://img.shields.io/badge/Archive-Slides%20%26%20Coursework-64748B?style=for-the-badge)](archive/README.md)
[![Test Suite](https://img.shields.io/badge/Tests-1065%20Passed-10B981?style=for-the-badge&logo=pytest)](tests/)

> This English README is the reference version for readers of the manuscript submitted to
> *JMIR Bioinformatics and Biotechnology*; [README.md](README.md) is the Indonesian
> original written for the IF542 course deliverable. Both files carry the same numbers,
> and the test-count claims in both are rewritten by
> [`tools/sync_advertised_test_count.py`](tools/sync_advertised_test_count.py), so a stale
> count in either file fails `tests/test_advertised_test_count.py`.

---

## 📌 Executive Summary & Architecture Update
**PharmaGNN** is a two-stage hierarchical deep-learning framework for predicting drug-drug interactions (DDI) directly from 2D molecular graphs (SMILES), and then personalising that prediction to a specific hospital patient:

1. **Stage 1 (Pure Chemical GNN):**
   - A **Dual-Branch GATv2** with out-of-place scatter reduce updates **24 atom features** (bond connectivity `edge_index` only — bond features are not consumed by the GATv2 layers).
   - **Substructure Pooling ($K=4$):** soft-clusters atoms into functional pharmacophore tokens.
   - **Bi-Directional Cross-Attention:** models two-way chemical interaction between the active groups of drug A and drug B.
   - **Symmetric Commutative Fusion:** combines the two representations with the absolute difference $|A - B|$ and the Hadamard product $A \odot B$, so that the physical commutativity requirement $f(A, B) \equiv f(B, A)$ holds by construction.
2. **Stage 2 (Patient Personalization Layer — Three-Tier Graceful Degradation):**
   - Adjusts the pure chemical probability ($S_{\text{mol}}$) by patient risk factors through a logit shift:
     $$\text{Risk}_{\text{final}} = \sigma\left(\text{logit}(S_{\text{mol}}) + \Delta_{\text{demo}} + \Delta_{\text{renal}} + \Delta_{\text{pgx}} + \Delta_{\text{cardiac}} + \Delta_{\text{herbal}}\right)$$
   - **Tier 1 (Fallback):** pure chemistry when no medical record is available ($\Delta = 0$).
   - **Tier 2 (Demographics):** an age penalty for $\ge 65$ years ($\Delta_{\text{age}} = +0.4339 = \ln(\text{ROR})$, the raw fatal-endpoint ROR from the openFDA snapshot of 2026-09-22 over 6 drug pairs, with no confounder adjustment), pregnancy ($+0.10$, a hand-set constant), and hepatic impairment ($+0.12$, applied only for `hepatic_impairment`; hand-set constant).
   - **Tier 3:** a linear renal penalty $(1 - \text{eGFR}/90) \times 0.25$ (eGFR supplied as input), CYP450 / transporter genotype ($+0.45$ poor, $+0.225$ intermediate; allele-function tables from ClinPGx/CPIC, weights hand-set), QTc risk ($+0.35$ / $+0.20$; gated against a user-supplied local CredibleMeds known/possible-risk file when provided, or retained conservatively unscreened when absent — see `data/THIRD_PARTY_DATA.md`), and herbal (Jamu) interactions ($\le 0.40$, exact name match).
   - **Validation status:** the Stage 2 weights are hand-set constants or coarse calibrations, **have not been validated** against any patient-outcome data, and no Stage 2 metric exists in `runs_kaggle/`. The age, pregnancy, hepatic, renal, and PGx penalties apply to **any drug pair** (they are pair-independent); only the QTc penalty is gated by the drug pair itself.

---

## 🗺️ Architecture Diagram

![PharmaGNN architecture diagram: the Stage 1 training pipeline (GATv2, ONNX export) and the serving API with Tier 1-3 personalization](docs/architecture.gif)

> The diagram is generated from the repository code at revision `3209e25`; the animation traces dataset build → training → ONNX export → API serving. The **Offline** path produces `best_model.pt` and `molecular_gnn_ddi.onnx`; the **Serving** path is the runtime that `api/app.py` exposes on `:8080`.
>
> Still version: [`docs/architecture.png`](docs/architecture.png) · interactive (light/dark theme, search, zoom, export): [`docs/architecture.html`](docs/architecture.html)

---

## 📚 The 12-Dataset Research Ecosystem

| No | Dataset | Source / Licence | Role in the pipeline | Scale / entities |
|:--:|:---|:---|:---|:---|
| 1 | **TDC DrugBank DDI** | Therapeutics Data Commons | Primary Stage 1 training set | 382,804 pairs (1,706 drugs, seed 42) |
| 2 | **PubChem Compound / ChEMBL SMILES** | NIH / EMBL-EBI Open Access | Canonical structures & 2D formulas | 1,706 standardised molecules |
| 3 | **RDKit Topological Graph** | Open-source chemoinformatics | Atom-feature and bond-index extraction | 24 atom features (no bond features) |
| 4 | **ChEMBL 34 / BindingDB** ❌ | EMBL-EBI / UCSD | *Planned:* quantitative wet-lab affinity ($K_i, IC_{50}$) — **not implemented** (zero code/artefacts) | — |
| 5 | **FDA FAERS** | US FDA spontaneous reports | Calibration of the Tier 2 demographic penalty | 6 drug pairs: 29,096 reports with a known age, 4,238 of them fatal (`data/delta_calibration.json`) |
| 6 | **TwoSides** ⚠️ | Tatonetti et al. / Nature Biotech | **Used as external validation, not for training.** 43,363 pairs tested; the pre-specified *yardstick* **failed** (DrugBank-known AUROC 0.5357 < 0.55), so the outcome is uninformative — the labels are saturated at 98.9% positive and report volume `log(n_ab)` alone reaches AUROC 0.8915. Multi-task side-effect classification remains unimplemented. | `data/validate_twosides.py`, `data/twosides_validation.json` |
| 7 | **MIMIC-IV EHR** ⚠️ | PhysioNet / MIT (v3.1, credentialed) | Coarse calibration of `DELTA_HEPATIC` (interaction ln OR for in-hospital mortality, 49,209 co-prescribed admissions vs 378,805 comparators): **0.266 [0.141; 0.391], adopted**. Pregnancy: insufficient n → the 0.10 placeholder stands. Unadjusted, single-centre, **not a validation**. The data itself is not shipped in the repo. | `data/download_mimic.py`, `data/calibrate_mimic.py` |
| 8 | **CPIC Guidelines** | Clinical Pharmacogenetics Cons. | Clinical rules for genotype-driven dose adjustment | Standardised Level A/B guidance |
| 9 | **PharmGKB** | NIH Pharmacogenomics KB | Genotype-to-phenotype knowledge graph | *VKORC1, CYP2C9, SLCO1B1, DPYD, TPMT* |
| 10 | **Brenk Alerts (RDKit)** | Computational chemical toxicology | Dictionary of reactive toxicophore groups | RDKit Brenk unwanted-substructure catalogue |
| 11 | **CYP450 SMARTS panel** ⚠️ | Biochemistry literature & PDB | Substructure comparator for explainable AI — **not ground truth**, see `AUDIT_REPORT.md` §6 | 10 CYP450 SMARTS patterns (`src/explain.py`); motif-only AUROC 0.574 |
| 12 | **HODDI (Higher-Order DDI)** ❌ | 2024 polypharmacy literature | *Planned:* multi-drug Hyper-Cross-Attention extension — **not implemented** (the notebook module is not wired into training) | — |

> **Legend:** ❌ = dataset/claim with no code behind it in this repository (a plan or a literature citation only). Every row without ❌ is verified to exist in code or artefacts: TDC (primary dataset), PubChem/SMILES (mapping), RDKit graphs, FAERS (Tier 2 calibration), CPIC/PharmGKB (`calibrate_deltas.py`), Brenk/SMARTS (`explain.py`).

---

## 📊 Full-Scale Empirical Evaluation (Kaggle 2× Tesla T4 GPU)

Evaluation runs over 382,804 drug pairs from the TDC DrugBank benchmark under three strict test regimes. **The order of this table is deliberate:** the headline numbers of this project are cold-start and scaffold, not the random split. The random split is listed last because most of its value can be reproduced by a baseline that never sees a single atom (see the audit note below the table).

| Split regime | Train rows | Test rows | AUROC | AUPRC | Accuracy | F1-Score | Notes & scientific meaning |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Inductive Cold-Start** (headline) | 261,359 | 3,333 | **0.7340 ± 0.0187** | **0.7247 ± 0.0235** | **66.70% ± 1.80** | **0.6609 ± 0.0187** | No test drug ever appears in training — the most clinically relevant regime. Mean ± SD over **5 seeds** (42–46), `--epochs 60 --patience 10`, on the split built after the structural-twin leak was fixed. The 5-seed ECFP4+XGBoost baseline on the same split: 0.7234 ± 0.0027 → a margin of +0.0106, Welch `t=1.255` against a critical value of 2.776 → **not significant** (`AUDIT_REPORT.md` §4.1.2). |
| **Bemis-Murcko Scaffold Disjoint** | 200,384 | 10,923 | **0.6693 ± 0.0281** | **0.6027 ± 0.0295** | **65.45% ± 2.14** | **0.4403 ± 0.0673** | No test scaffold ever appears in training. Mean ± SD over **5 seeds** (42–46). The 5-seed ECFP4+XGBoost baseline reaches 0.6566 ± 0.0071 → a margin of +0.0127, Welch `t=0.979` → also **not significant**. Note the F1 SD of 0.0673 over a mean of 0.4403: at the default 0.5 cut, F1 here is 3.4× noisier than its own AUROC. |
| **Random Split (Transductive)** ⚠️ | 305,766 | 38,488 | **0.9640 ± 0.0007** | **0.9632 ± 0.0008** | **89.61% ± 0.12** | **0.8991 ± 0.0011** | **Not a measure of generalisation and not used as a headline number.** A drug-degree-only baseline (not one atom) reaches 0.8733 on the same split, so most of this score **can** be reproduced without chemistry. Note what that does not mean: once the degree shortcut is genuinely removed (the structure-keyed table with degree-matched negatives, `AUDIT_REPORT.md` §2.4.1), the degree baseline falls by 0.2143 while the model falls by only 0.0244 at the same epoch — so the shortcut is **sufficient**, not **necessary**, and the model's margin over it grows from +0.0718 to +0.2617. Mean ± SD over 5 seeds (42-46); **all three were cut off by the 60-epoch limit with validation AUROC still rising**, so these are lower bounds, not converged numbers. The SD of 0.0007 is 27× tighter than cold-start — a sign of an easy task, not of a stable model. |

> **Audit status (2026-11-16, see [`AUDIT_REPORT.md`](AUDIT_REPORT.md)).** Three corrections apply to the table above.
> 1. **The structure-free baseline was measured precisely, not "~0.88".** A drug-degree-only baseline (using not one atom) reaches AUROC **0.8733** on the random split, **0.5000** on cold-start, and **0.5000** on scaffold. Chemistry therefore contributes only about 0.07 AUROC on the random split, whereas on cold-start and scaffold every point above 0.5 comes from structure.
> 2. **The 0.7623 cold-start number came from a leaking split.** The audit found four test drugs whose canonical structure is identical to a training drug (160 of 3,493 test pairs); AUROC on the contaminated subset was 0.8208 versus 0.7590 on the rest. After the fix (`_merge_structural_twins`) the cold-start test set became 3,333 pairs and the same checkpoint scored **0.7590**. **All three regimes were retrained (19 November 2026) with post-audit code on the clean splits**, and the table above uses those results: 5 seeds for both entity splits, 3 seeds for random. Per-seed artefacts are in `runs_kaggle/seeds/`, aggregates in [`runs_kaggle/seed_variance.json`](runs_kaggle/seed_variance.json). The checkpoints in `runs_kaggle/<split>/` are still the pre-retraining ones, because the serving path and its calibration coefficients were measured against those files; the table numbers no longer come from them.
> 3. **The INT8 export did not fail**; see the quantization section below.
>
> **Comparison table: the structure-keyed rebuild (19 November 2026, `AUDIT_REPORT.md` §2.4, §2.4.1).** The shipped table keys drugs by DrugBank accession and samples negatives uniformly, which leaves three defects: 580 chemically identical pairs carrying **conflicting** labels, 17 "interactions" that are really one molecule with itself, and a drug frequency that still predicts the label. [`data/rebuild_structure_keyed_dataset.py`](data/rebuild_structure_keyed_dataset.py) builds a second table that is zero on all three, with the degree-only baseline dropping 0.8852 → **0.6709**. Retrained there (artefacts in `runs_kaggle/seeds_structkeyed/`, aggregates in [`runs_kaggle/seed_variance_structkeyed.json`](runs_kaggle/seed_variance_structkeyed.json)):
>
> | Regime | Test n | Shipped table | Structure-keyed table |
> |:---|:---:|:---:|:---:|
> | Cold-start | 3,469 | 0.7340 ± 0.0187 (5 seeds) | **0.6967 ± 0.0162** (5 seeds) |
> | Scaffold | 8,871 | 0.6693 ± 0.0281 (5 seeds) | **0.6260 ± 0.0087** (5 seeds) |
> | Random ⚠️ | 37,291 | 0.9640 ± 0.0007 (60 ep) | **0.9330 ± 0.0033** (40 ep) |
>
> The numbers are lower, and that is the expected direction: the new table is a more honest task. The scaffold spread in fact **narrowed 3×** (SD 0.0281 → 0.0087), so the project's hardest regime becomes its most stable one once duplicate pairs are discarded. This table has not been promoted to the primary table because promoting it means replacing every published number, retraining the served path together with its Platt coefficients, and re-issuing every PDF — a project-owner decision, now with the numbers in hand. One reproducibility note falls out of this: the scaffold split on the new table **differs across rdkit versions** (2025.09.3 gives 199,496 training rows, 2025.09.6 gives 199,369), so the rdkit version must be reported alongside any scaffold number.

Calibration metrics (`runs_kaggle/eval_metrics.json`, recomputed by [`evaluate_checkpoints.py`](evaluate_checkpoints.py) from `test_predictions.npz`):

| Split | Brier | RSE | R² | MAE | ECE (10 bins) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Random | 0.0912 | 0.3649 | 0.6351 | 0.1805 | 0.0316 |
| Cold-Start | 0.2235 | 0.8942 | 0.1058 | 0.3413 | 0.1410 |
| Scaffold | 0.2526 | 1.0408 | -0.0408 | 0.3860 | 0.1537 |

> **What that ECE means for the band the user actually sees (audit 2026-11-16, `runs_kaggle/calibration_audit.json`):** `likelihood_band()` maps p ≤ 0.4 to `"Safe"`. The **true** positive rate inside that band is 7.1% on random, but **31.8%** on cold-start and **33.1%** on scaffold — and on scaffold the "Safe" band swallows 71.9% of the whole test set. For a drug the model has never seen, `"Safe"` means "roughly one in three still interacts". The worst per-bin calibration error reaches 0.3027 (cold-start), and the scaffold Brier (0.2526) is worse than guessing the base rate (0.2427). Isotonic regression drives ECE to 0.0 (in-sample, so an optimistic upper bound) and the cold-start Brier to 0.1954, so this miscalibration is largely monotone and post-hoc fixable from a validation set — not yet deployed. Details in `AUDIT_REPORT.md` §7.2.

> R² here is defined as $1 - \text{Brier}/\text{Var}(y) = 1 - \text{RSE}$, so it is not independent evidence. The test positive rate differs per split (0.499 / 0.415 / 0.505). The numbers above are seed 42. Three seeds (42/43/44) at `patience 4`: cold-start AUROC 0.7559 ± 0.0065, scaffold 0.6792 ± 0.0163 — **but that narrow spread is an early-stopping artefact**. The 2026-11-16 retraining with `patience 10` gave cold-start 0.7340 ± 0.0187 and scaffold 0.6693 ± 0.0281 over 3 seeds. **The 5-seed sweep (19 November 2026, `runs_kaggle/seed_variance.json`) replaces both as the reported numbers: cold-start 0.7340 ± 0.0187, scaffold 0.6693 ± 0.0281, random 0.9640 ± 0.0007 over 3 seeds.** That 3-versus-5-seed comparison is itself a finding: the cold-start SD **halved**, because an SD from n=3 was dominated by one outlier (seed 43 at 0.6986), while the scaffold SD **widened 1.7×**, so the documented `± 0.0163` for scaffold was not reliable either (`AUDIT_REPORT.md` §8.3.1). The ECFP4 + XGBoost baseline on the old splits: random 0.8864, cold-start 0.7320, scaffold 0.6590 (`runs_kaggle/baseline_ecfp4_xgb.json`). **Recomputed on the clean splits with 5 seeds (`runs_kaggle/baseline_ecfp4_xgb_seeds.json`): cold-start 0.7234 ± 0.0027, scaffold 0.6566 ± 0.0071.** A symmetric 5-seed comparison on both sides with a Welch test: cold-start +0.0106 (`t=1.255`), scaffold +0.0127 (`t=0.979`), both against a critical value of 2.776 — **not significant**, by a wide margin. So on unseen drugs and on unseen scaffolds alike, the GNN is not yet shown to beat Morgan fingerprints + XGBoost (`AUDIT_REPORT.md` §4.1.2). The value lies in complementarity: the two models' error correlation is only 0.51–0.69, and their ensemble beats each of them (§11.2).

### Epochs actually run

| Split | Epochs run | Best epoch (val AUROC) | Status |
|:---|:---:|:---:|:---|
| Random | 30 (`--epochs 30` limit) | 30 (val AUROC 0.9493) | **Cut off by the epoch limit while still improving; not converged** |
| Scaffold | 7 | 3 (val AUROC 0.7087) | Early stop (patience 4) |
| Cold-Start | 24 | 20 (val AUROC 0.7321) | Early stop (patience 4) |

Hyperparameters (`kaggle_train.py`, `src/model.py`): AdamW lr 1e-3 wd 1e-4, `ReduceLROnPlateau(mode=max, factor=0.5, patience=1)` on val AUROC, early stop patience 4, BCEWithLogits, batch 256, hidden 64, 3 GATv2 layers, dropout 0.15; 118,021 parameters. Torch 2.10.0+cu128, Kaggle 2× T4 (one GPU per run).

### Reproducing the Kaggle runs

From `runs_kaggle/logs/gpu0_chain.log` and `gpu1_chain.log` (the exact commands `kaggle_run.py` executed, with the dataset built first by `data/build_tdc_dataset.py`):

```bash
# GPU 0 (random, then cold_start)
CUDA_VISIBLE_DEVICES=0 python -u kaggle_train.py --split random     --data data/tdc_drugbank_ddi.csv --epochs 30 --workers 2 --out runs/random
CUDA_VISIBLE_DEVICES=0 python -u kaggle_train.py --split cold_start --data data/tdc_drugbank_ddi.csv --epochs 30 --workers 2 --out runs/cold_start
# GPU 1
CUDA_VISIBLE_DEVICES=1 python -u kaggle_train.py --split scaffold   --data data/tdc_drugbank_ddi.csv --epochs 30 --workers 2 --out runs/scaffold
```

Every other argument uses its default (`--seed 42 --patience 4 --batch_size 256 --lr 1e-3 --hidden_dim 64 --layers 3`). The file `data/tdc_drugbank_ddi.csv` (68 MB) is not on GitHub; rebuild it with `python data/build_tdc_dataset.py` (requires PyTDC).

> The accuracy/AUROC/AUPRC/F1 numbers above come from the artefacts of the latest Kaggle 2×T4 runs: [`runs_kaggle/random/summary.json`](runs_kaggle/random/summary.json), [`runs_kaggle/scaffold/summary.json`](runs_kaggle/scaffold/summary.json), [`runs_kaggle/cold_start/summary.json`](runs_kaggle/cold_start/summary.json). (These differ from the older `kaggle_artifacts/*_summary.json` files, which came from an earlier 15-epoch run.)

> ⚠️ **The accuracy and F1 figures above are an untuned 0.5 threshold cut** (`src/utils.py:59`, and every caller uses that default). On the entity splits that threshold is the wrong one: audit 8.11 measured that a validation-selected threshold (0.16 for cold-start, 0.18 for scaffold) raises cold-start F1 from 0.6658 to 0.7136 and scaffold F1 from 0.4691 to 0.5632, while lowering accuracy by 0.021 and 0.059 — so the reported F1 **understates** the model and the reported accuracy overstates the usable operating point. On the random split the 0.5 threshold is practically optimal (+0.0002 F1). Because of this, **only AUROC is comparable across papers**; F1 is comparable only when the threshold is reported with it. Details in [`runs_kaggle/decision_threshold.json`](runs_kaggle/decision_threshold.json).

> **Planned (not implemented, not measured):** enzyme-affinity features ($K_i / IC_{50}$) from ChEMBL; the cold-start AUROC >0.82 target is a hypothesis (see MASTER_PROJECT_SPECIFICATION.md §9).

---

## ⚡ Edge Deployment Compute Profile & Quantization Analysis

The model is exported to ONNX FP32 and measured on a development laptop. **There is no mobile app**: the API (`api/app.py`) serves the model through PyTorch on a server, and the web client (`api/mock_mobile_client.html`) is only a simulator page served by that API.
* **Binary format:** ONNX Opset 18 (FP32).
* **Binary size:** **815.4 KiB** (`runs_kaggle/random/molecular_gnn_ddi.onnx`, SHA256 `164bb1b2701b0db29babcff5c61400d97247fe25ba92334a3ac88eb00cfd734b`). **The ONNX and `.pt` files are not on GitHub** (gitignored); they exist locally on the authors' machines or can be regenerated with `python -m src.export_onnx --checkpoint runs/random/best_model.pt --output molecular_gnn_ddi.onnx` from a trained checkpoint. No GitHub release has been cut yet.
* **CPU inference latency:** **~0.21 ms per drug pair** on ONNX Runtime FP32, single-threaded CPU, Apple Silicon (arm64) development Mac (≈4,800 pairs per second). Measured by [`bench_onnx_latency.py`](bench_onnx_latency.py) → [`runs_kaggle/onnx_latency.json`](runs_kaggle/onnx_latency.json) (0.2053 / 0.2092 / 0.2061 ms). Since 19 December 2026, `api/app.py` **serves that very same benchmarked ONNX file** (`DDI_STAGE1_RUNTIME=torch` reverts it to PyTorch), so the latency above describes the artefact the API actually uses, not a separate export. At load time the API compares the ONNX probability against its checkpoint on one test pair in both orders and **refuses** an ONNX file that differs by more than 1e-4 (measured: 4.2e-07), falling back to PyTorch — a guard against an ONNX exported from different weights (audit §8.9). Every response carries `stage1_runtime` (`onnxruntime` / `pytorch`). Atom attribution stays on PyTorch, because ONNX does not retain gradients. End-to-end API latency (after warm-up) is ~6-8 ms. The headline figure is ONNX inference alone on a 36-atom pair (below the dataset median of 48 atoms). Measured over 300 real pairs (audit §3.2, `runs_kaggle/latency_distribution.json`): inference mean 0.2305 ms / p95 0.3153 ms / max 0.8133 ms (a 260-atom pair), RDKit featurization mean 0.4093 ms / p95 0.6826 ms, **end-to-end p95 ~1.11 ms**, plus a one-off ~0.22 s RDKit warm-up on the first call. All of it stays far below the <15 ms budget.
* **Numerical parity:** the PyTorch versus ONNX Runtime output difference recorded in the run logs: **$5.81 \times 10^{-7}$** (random), **$5.22 \times 10^{-8}$** (scaffold), **$2.24 \times 10^{-8}$** (cold-start) — all pass the $10^{-4}$ parity threshold.
* **INT8 quantization (successful after the audit; see `AUDIT_REPORT.md` §3):**
  - `onnx_int8_ok = false` in every `summary.json` is **not** a quantization failure. Its cause was `INT8_SIZE_BUDGET_KB = 60.0` in `src/export_onnx.py` — an unsourced constant below the size of the model weights themselves, while the budget in the specification (§7.1) is 1 MB. With the budget corrected, all three runs quantize to **502.7 KB**.
  - What was genuinely broken is the stale artefact `models/molecular_gnn_ddi_int8.onnx` (518.3 KB), produced from a jit-traced graph that has since been replaced: ONNX Runtime rejects it with `Node (node_linear_7_MatMul_quant) Op (MatMulInteger) [ShapeInferenceError]`. On the `dynamo=True` graph used now, that error does not occur.
  - INT8-versus-FP32 parity was measured on the full test sets: AUROC random 0.94923 vs 0.94923, scaffold 0.66062 vs 0.66052, cold-start 0.75892 vs 0.75897. The largest AUPRC difference is 0.0003; label flips at the 0.5 threshold stay below 0.51%.
  - The attribution numbers below still come from a **PyTorch simulation of INT8 weights** (`emulate_int8_weights`, weight fake-quant only), not from the INT8 binary: over 200 test pairs (400 attribution vectors), the mean Spearman $\rho$ between FP32 and the simulation is **0.9755** (random; p05 0.936, min 0.808), **0.9852** (scaffold; min 0.50), **0.9781** (cold-start; min 0.4985); the mean Top-5 Jaccard is **0.8378** / **0.9343** / **0.8504**. The means clear the $\rho \ge 0.85$ threshold, but individual pairs with low $\rho$ exist.

---

## 📂 Repository Structure & Key Files

```
molecular-gnn-ddi/
├── PharmaGNN_DDI_Master_Pipeline.ipynb  # The complete 15-part master Jupyter notebook
├── MASTER_PROJECT_SPECIFICATION.md      # Comprehensive technical & theoretical specification
├── README.md                            # Repository documentation (Indonesian)
├── README.en.md                         # Repository documentation (English, this file)
├── pytest.ini                           # testpaths=tests; a bare `pytest` from the repo root works
├── requirements.txt                     # Installable dependencies (PyTDC==1.0.0, setuptools<81)
├── data/
│   ├── download_dataset.py              # TDC download & preprocessing script
│   └── sample_ddi.csv                   # Verified clinical pilot dataset
├── src/
│   ├── dataset.py                       # RDKit molecular-graph extractor (24 atom features; edge_index without bond features)
│   ├── model.py                         # Dual-Branch GATv2 + Cross-Attention
│   ├── explain.py                       # Vanilla gradient saliency engine + CYP450 SMARTS annotation (a comparator, not a validator)
│   ├── export_onnx.py                   # ONNX FP32 export module
│   └── utils.py                         # Evaluation metrics, splits & early stopping
├── runs_kaggle/                         # Real T4 GPU training artefacts (the source of the README benchmark numbers)
│   ├── random/       {best_model.pt, history.json, summary.json, molecular_gnn_ddi.onnx}
│   ├── scaffold/     {best_model.pt, history.json, summary.json, molecular_gnn_ddi.onnx}
│   ├── cold_start/   {best_model.pt, history.json, summary.json, molecular_gnn_ddi.onnx}
│   └── logs/                            # Training logs + per-regime ONNX parity logs
├── kaggle_artifacts/                    # Archive of the earlier 15-epoch Kaggle run (old benchmark numbers)
│   ├── random_best_model.pt
│   ├── scaffold_best_model.pt
│   ├── cold_start_best_model.pt
│   ├── random_summary.json
│   ├── scaffold_summary.json
│   └── cold_start_summary.json
├── api/
│   ├── app.py                           # REST API microservice (PyTorch GNN Stage 1 + Stage 2 personalization)
│   └── mock_mobile_client.html          # IF570 smartphone-app simulator
├── paper/
│   └── jmir/                            # Active JMIR Bioinformatics and Biotechnology manuscript (builder, macros, figures, upload bundle)
├── archive/                             # Frozen presentations, progress reports, UAS coursework, and competing-venue drafts (see archive/README.md)
└── tests/
    ├── test_full_suite.py               # Unit tests & overfit learning-capacity checks
    ├── test_pipeline.py                 # Pipeline integration & adversarial tests
    ├── test_personalization_extended.py # CredibleMeds QTc, Jamu, SLCO1B1 & HLA-B tests
    └── test_audit_stage2_fixes.py       # Regression tests for the Stage 2 / API audit fixes
```

> 1065 unit tests in total (`make check` / `pytest -q`): all of them pass when the local artefacts (the `runs_kaggle/random/best_model.pt` checkpoint, the full dataset) are present. On a fresh clone from GitHub (those artefacts are gitignored), the tests that need a local checkpoint skip themselves with an explicit reason.

---

## 🚀 Running the Project

### 1. Running the master Jupyter notebook
Open and execute the main notebook:
* Local: [`PharmaGNN_DDI_Master_Pipeline.ipynb`](PharmaGNN_DDI_Master_Pipeline.ipynb)

### 2. Running the unit tests
```bash
pip install -r requirements.txt     # Python 3.12 — model, API, and test suite
make check                          # the single verification gate (pytest -q)
make coverage                       # coverage for src/ + api/ (currently 83%)
```
To rebuild the PDFs, slide decks, or the master notebook, also install the
deliverable dependencies: `pip install -r requirements-docs.txt` (which brings in
`reportlab`, `pymupdf`, `python-pptx`, `nbformat`, `playwright`).
Tests that need a trained checkpoint skip automatically when `runs_kaggle/random/best_model.pt` is absent.

### 3. Running the mobile-app simulator (IF570 integration)
```bash
# Start the backend API server
.venv/bin/python api/app.py
```
Open `http://127.0.0.1:8080` in a browser. The server listens on loopback only by default (no authentication, CORS `*`: a class demo, not a clinical service). Change that with `DDI_HOST=0.0.0.0 DDI_PORT=8080`.

The **Regimen Screen** panel (left column) accepts 2–5 drugs, calls `POST /api/screen`, and then shows a risk matrix over all pairs, a ranked list, and a CSV export. Click a cell to open the full report for that pair.

---

## 🏆 Learning-Outcome Compliance (RPKPS IF542 UMN)
* **SubCLO0504 (Bloom level C6: Create):** develops an original deep-learning architecture combining graph attention (GATv2), soft substructure pooling, and a bi-directional cross-attention module with commutative fusion.
* **Methodological integrity & leakage prevention:** explicitly identifies the scaffold-leakage phenomenon and formulates the Inductive Cold-Start test regime.
* **Relevance to the supervisor's expertise (Dr. David Agustriawan, Ph.D.):** grounded in computational bioinformatics, biochemical SMARTS pharmacophore-substructure validation, and CPIC precision pharmacogenomics.

---

## ⚠️ Limitations — Required Reading Before Citing Any Metric

1. **Negatives are synthetically sampled 1:1 (an unrealistic base rate).** The negative labels in `data/tdc_drugbank_ddi.csv` are uniformly sampled random drug pairs, not confirmed absent interactions. The result is exactly **191,402 positives : 191,402 negatives** (50/50). Real DrugBank DDI is roughly 1:4 (and far rarer in actual clinical screening). The **AUPRC of 0.9482 and F1 of 0.8769** are therefore measured against a 50% base rate that will never occur clinically; both will fall sharply at a realistic prevalence.
2. **The scaffold split discards 43% of the data.** To guarantee leak-freedom, **166,621 of 382,804 rows** (43.5%) are dropped as straddlers (drugs whose scaffold appears in both train and test). The scaffold regime therefore trains on ~200k rows while random trains on ~306k — the three-regime comparison is **not apples-to-apples on training volume**. The cold-start split discards 117,455 rows; random discards none.
3. **Thresholds and risk bands are not derived from the validation set.** The 0.5 threshold and the 0.7/0.4 `risk_level` cuts are still hardcoded rather than calibrated from the validation distribution. The cost is now measured rather than guessed: audit 8.11 (`runs_kaggle/decision_threshold.json`) shows a validation-selected threshold raising scaffold F1 from 0.4691 to 0.5632 and cold-start F1 from 0.6658 to 0.7136 at an accuracy cost of 0.059 and 0.021, while audit 7.5 (`runs_kaggle/calibration_from_validation.json`) shows that probability calibration does **not** improve band separation at all. Those cuts are now labelled as high/medium/low interaction *likelihood*, not severity: on test data 74–90% of pairs above 0.7 are indeed recorded interactions, but there is no evidence that a higher score means a more dangerous one (see `PharmaGNN_Validasi_Tingkat_Kemungkinan_Interaksi.pdf`). An API `risk_level: "Safe"` means low likelihood, not a safety guarantee. How far from a guarantee is now measured: audit 8.12 (`runs_kaggle/probability_shift.json`) found that on unseen scaffolds the mean probability for pairs that **do** interact is only 0.3670 — below the 0.4 cut — so the shipped band labels real interactions as "Safe" on average. The cause is a score shift, not a label shift: the model's scores drop by 0.2441 from train to test while the base rate drops by only 0.1022.
4. **Claims without implementation.** The ChEMBL/BindingDB affinity features and HODDI polypharmacy are **not implemented**; MIMIC-IV has so far been used only to coarsely calibrate one delta (hepatic), not to validate Stage 2 (see the dataset table above and `MASTER_PROJECT_SPECIFICATION.md` §9). The valid cold-start number is **0.7590** (after the structural-leak fix in the 2026-11-16 audit) — not 0.7623 and not >0.82.
5. **A hand-curated override layer.** `KNOWN_RULES` in `api/app.py` **overrides** the model output for 16 pairs (for example Paracetamol+Ibuprofen: a raw 0.734 becomes 0.08). Those values are an author-curated table with no per-rule citation (the `source` field reads *author-curated*), not something the model learned and not validated clinical data; the raw output is still returned as `raw_in_silico_gnn_prob`. The model metrics above are computed without these overrides.
6. **The random split is inflated by a drug-identity shortcut** (the structure-free degree-only baseline reaches 0.8733 AUROC); the valid numbers are cold-start 0.7340 ± 0.0187 and scaffold 0.6693 ± 0.0281 over 5 seeds (a single rescored checkpoint gives 0.7590). The random run had not converged even at 60 epochs. The advantage over ECFP4 + XGBoost is **not established on cold-start**: the baseline recomputed on the clean split reaches 0.7234 ± 0.0027 against the GNN's 0.7340 ± 0.0187 (+0.0106, Welch `t=1.255`, not significant). A clear advantage exists only on the random split (+0.0624), which is precisely the most inflated split.
7. **Stage 2 is unvalidated.** The penalty weights are hand-set constants or coarse calibrations (age: a raw FAERS ROR over 6 pairs), with no outcome data. Except for the QTc penalty, every penalty applies to any drug pair. The `tier` a client requests can restrict the inputs; ignored inputs are reported in `patient_factors_used.tier_cap_ignored_inputs`.
8. **Multi-drug input (2–5 drugs) in the web client is pairwise screening only**: the Regimen Screen panel (`POST /api/screen`) scores each of the C(n,2) pairs independently with the same pipeline as `/api/predict`; it is not a higher-order model (HODDI is not implemented).
9. **The XAI claim — measured, and the result is split (audit 2026-11-16):** deletion fidelity **passes** — masking the 3 highest-attribution atoms shifts the probability by 0.2114 versus 0.1344 for 3 random atoms (random), 0.2168 versus 0.1602 (cold-start), 0.1544 versus 0.1136 (scaffold) (`data/attribution_deletion_fidelity.py`). The alert hit rate against CYP motifs **fails** — 0.3778 versus a chance rate of 0.3856 (random), 0.3529 versus 0.4147 (cold-start), 0.3815 versus 0.4406 (scaffold) (`data/attribution_alert_hit_rate.py`). The old "100% motif match" claim is unfounded. The SMARTS panel itself is weak (motif-only AUROC 0.574; `CYP2D6_basic_amine_5_7A` matches 46.5% of all drugs), so it is no longer called ground truth. Conclusion: the attributions are faithful to the model, **not** biochemically validated. Details: `AUDIT_REPORT.md` §6.1.
10. **No informative external validation yet (audit 2026-11-16).** Four external validations **have been run** and their artefacts are in the repo: TwoSides (`data/twosides_validation.json`, 43,363 pairs), FAERS interaction reports (`data/faers_ddi_reports_validation.json`, 28,009), FAERS mortality (`data/faers_validation.json`, 28,834), and within-patient INR change in MIMIC-IV (`data/mimic_inr_validation.json`, 27,233 events). Each script first tests whether the "DrugBank-known DDI" label alone can predict its outcome (the yardstick, pre-specified threshold 0.55). **All four failed** (0.5357 / 0.4814 / 0.4922 / 0.5058), so the model's performance on those outcomes cannot be interpreted — this is not evidence that the model fails, but evidence that the outcomes carry no DDI signal. Two measured causes: the TwoSides labels are saturated (98.9% positive), and report volume `log(n_ab)` alone reaches AUROC 0.8915, beating everything else. The MIMIC-IV positive control is pharmacologically correct (fluconazole excess ln INR 0.0913 [0.0215; 0.161]), so what failed is the population-level yardstick. **Conclusion: the clinical capability of Stage 1 remains externally unvalidated.** Details: `AUDIT_REPORT.md` §4.2.
11. **The model the API serves is not the model that was benchmarked (audit 2026-11-16).** `api/app.py` serves `runs_kaggle/random/best_model.pt` — the **random**-split checkpoint, not the cold-start/scaffold checkpoints that produced every generalisation number above (their md5s differ). Rescored, the served model gives AUROC **0.9612** on the cold_start test set and **0.9636** on scaffold, but that is memorisation: **89.8%** of the cold_start test pairs (2,994/3,333) and **89.6%** of the scaffold ones (9,784/10,923) are in its own train/val, because the entity splits partition *drugs*, not *pairs*. Even on the genuinely unseen remainder (n=339 and n=1,139) it still scores 0.9513 / 0.9549 — because **339/339 and 1,139/1,139 of those pairs still have both of their drugs known** to the random model (it trained on 1,705 of 1,706 drugs), so the drug-identity shortcut survives intact. Of the 20 drugs offered by `data/drugs_database.json`, 19 appear in the training data at InChIKey-skeleton level; **Lisinopril is absent entirely**. For two known drugs, serving the random model is the right choice (a transductive regime). What is wrong is quoting 0.9493 as product performance: the honest expectation for an unseen drug is **0.7340 ± 0.0187**. Every prediction response now carries a `regime` block (`transductive` / `partially_inductive` / `inductive`) together with the AUROC that applies, so clients no longer have to guess. Beyond that, the regime now **selects the weights and the calibrator**: a pair containing a drug outside the training set is served by the 3-seed cold-start ensemble (AUROC 0.7686 versus 0.7614 for a single seed and 0.7243 for ECFP4+XGBoost; `stage1_backend = "gnn_fp32_cold_start_bag3"`, including each seed's probability), and the Platt-calibrated probability is taken from the matching split. Details: `AUDIT_REPORT.md` §8.4, §8.5, §8.6, and §7.6.
12. **Security:** the local `dispatch_*telegram.py` scripts carry embedded bot tokens; both are gitignored and the tokens must be revoked through @BotFather.
