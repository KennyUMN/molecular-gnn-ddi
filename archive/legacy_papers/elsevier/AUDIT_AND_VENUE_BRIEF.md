# Publication Venue Recommendation & Adversarial Pipeline Review Brief

Prepared for advisor consultation (Dr. David Agustriawan, S.Kom., M.Sc., Ph.D.) — Universitas Multimedia Nusantara.

---

## 1. Recommended Publication Strategy

### Primary Target (Ready Now, $0 APC): *Computational Biology and Chemistry* (Elsevier)
- **Tier & Indexing:** Scopus **Q2** / Web of Science SCIE (IF ~3.0–3.4), Elsevier.
- **Publication Cost:** **$0** via Elsevier hybrid subscription route (Open Access is optional ~$3,320; free to publish under subscription).
- **Timeline:** Rolling submission (no waiting for 2027 conference CFPs).
- **Manuscript Ready:** `paper/elsevier/main.tex` -> `paper/elsevier/main.pdf` (`elsarticle` template, 27 verified-DOI references including 15 peer-reviewed DDI models/benchmarks, 7 tables, 3 figures, mandatory Highlights, CRediT, DUA/Ethics statements).
- **Why Best Fit:** Strictly builds on the **100% leak-free, multi-seed verified Binary Stage 1 + Audit + Structure-Keyed Rebuild + ECFP4/XGBoost Complementarity + XAI Fidelity/SMARTS + Edge ONNX/INT8 + 4 Pre-Specified External Clinical Gates** pipeline. Explicitly avoids the 5 P0 blockers found in the Nov-24 MIMIC-IV multimodal and 86-class extensions, while converting those audit insights into constructive methodological guardrails in Section 5.

### Venue Comparison Matrix

| Venue | Publisher | Tier / IF | APC / Cost | Deadline | Fit with Current Verified Pipeline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Computational Biology and Chemistry** *(Recommended #1)* | Elsevier | Scopus Q2 / SCIE (~3.0–3.4) | **$0** (hybrid subscription) | Rolling | **Highest fit now.** Welcomes cheminformatics audits, GNN-vs-fingerprint studies, XAI checks, edge deployment, and disciplined negative clinical transfer. |
| **Journal of Chemical Information and Modeling (JCIM)** *(Stretch Q1)* | ACS | Scopus Q1 / SCIE (~6.4) | **$0** (hybrid subscription) | Rolling | Strong cheminformatics fit for split-audit & structure-keyed rebuild; reviewers may request re-running 1–2 published GNN baselines (e.g., SSI-DDI, GMPNN-CS) on identical splits. |
| **Computers in Biology and Medicine (CBM)** *(Future Q1 via same `elsarticle`)* | Elsevier | Scopus Q1 / SCIE (~7.4–8.35) | **$0** (hybrid subscription) | Rolling | Best Q1 target **only after** fixing P0-1 through P0-5 in the MIMIC-IV multimodal + 86-class pipeline. Same `elsarticle` template (1-line `\journal{...}` switch). |
| **Journal of Cheminformatics** | Springer / BMC | Scopus Q1 (~7.9) | ~$2,390–$2,850 (mandatory OA) | Rolling | Strong editorial fit for negative/audit findings, but requires OA APC unless waiver/grant is secured. |
| **IEEE BIBM 2027 / IEEE CONMEDIA / ICACSIS** | IEEE | Scopus Proceeding | Conference reg. fee | Mid-2027 CFPs | Existing 8-page draft (`paper/ieee/main.pdf`) already built, but next cycles are mid-2027 and lower academic credit than a Scopus Q2 journal. |

---

## 2. Independent Adversarial Reviewer Subagent Findings (Nov 26, 2026)

Reviewed by independent `Adversarial Pipeline Reviewer` subagent (`Model: pro`). Test suite verified: `699 passed in 54.04s` (`.venv/bin/python -m pytest -q`).

### What Holds Up (Included in `paper/elsevier/main.pdf`)
- Core Binary Stage 1 audit (`src/dataset.py`, `src/model.py`, `src/export_onnx.py`): stereo-insensitive structural twin merging, 5-seed variance analysis, symmetric 5-seed ECFP4+XGBoost non-superiority + ensemble complementarity, structure-keyed degree-matched rebuild (3.64x chemical margin), deletion fidelity vs CYP450 SMARTS audit, ONNX FP32/INT8 parity & CPU latency, and 4 pre-specified external clinical feasibility gates.

### Critical P0 Blockers in the Nov-24 Multimodal & 86-Class Extensions (Excluded from `paper/elsevier/main.pdf` Until Fixed)
1. **P0-1 — Discharge-Billing Target Circularity & Direct ICD Overlap (`data/build_mimic_multimodal_dataset.py:66-70, 104-139, 473-474`):**
   - `hepatic_impairment` (`K70..K76`, `570..573`) and `is_pregnant` come from index-admission discharge `diagnoses_icd.csv.gz` — the same undated table used to define the ADE target (`K71`, `5733`).
   - Direct scan of MIMIC-IV (`545,497` admissions): **1,143 admissions** carry `K71`/`5733`, and `P(ADE | K71/5733) = 1143 / 1143 = 100.0%`. `is_pregnant` reflects obstetric admission casemix (`1.37%` vs `12.85%` ADE).
2. **P0-2 — `test_cold_pair` Cross-Stage Leakage (`data/build_mimic_multimodal_dataset.py:73-101, 498-504`):**
   - `is_cold_pair` checks disjointness only inside MIMIC train, not against the frozen Stage 1 TDC backbone.
   - Empirical overlap: **64.7%** (`455/703` rows; `379/585` unique pairs) of `test_cold_pair` were directly in Stage 1 TDC training, and **0 resolved pairs** have zero MIMIC-train drugs.
   - Moreover, 3-seed `patient_only` (`0.7073 ± 0.0041`) **beats** both `hybrid_concat` (`0.7060 ± 0.0028`) and `hybrid_gated` (`0.6987 ± 0.0079`) on `test_cold_pair`; `pair_unimodal_logit` alone gets near-chance `0.5103` AUROC on MIMIC test.
3. **P0-3 — Clinical Ordering/Missingness Confounding & Inverted Lab Gradients (`src/multimodal.py:344-366`, `data/multimodal_xai.json:153-538`):**
   - `0/6` labs observed has `6.31%` ADE vs `6/6` labs observed `18.88%` ADE (3.0x ordering-acuity bias).
   - Conditional on ordering, higher AST/bilirubin/lower eGFR invert gradients: LOFO `value_delta_corr` is `-0.4245` (AST) and `-0.5200` (bilirubin); in the high-risk Warfarin+Aspirin case study, `AST=210` yields `delta_prob = -0.04619`, `bilirubin=3.4` yields `-0.01868`, and `eGFR=24` yields `-0.00771`.
4. **P0-4 — Commutative Symmetry Breaks Directional 86-Class Types (`src/model.py:238-241, 259-278`, `api/app.py:354`):**
   - `[flat_1 * flat_2, |flat_1 - flat_2|]` is strictly commutative (`f(A,B) == f(B,A)`), yet TDC 86-class templates are directional (`#Drug1` perpetrator vs `#Drug2` victim). Swapping argument order in `api/app.py` flips clinical causality while outputting identical logits.
5. **P0-5 — Silent Config-Schema Bug & Weighted/Unweighted Metric Mixing (`evaluate_cm_and_xai.py:101-136, 255-261, 286-390`, `train_multimodal.py:54-78`):**
   - `evaluate_cm_and_xai.py` reads top-level `ckpt.get("fusion_mode")` instead of `ckpt["fusion_head_config"]` (crashes on `hybrid_concat` checkpoints with `Missing key(s) in state_dict: "film.weight", "film.bias"`).
   - `test_auroc`/`test_auprc` are weighted by `1/k_sampled`, while ECE, F1 threshold tuning (`0.155` vs weighted `0.160`), confusion matrices (`F1=0.3037` vs weighted `0.2983`), and permutation drops are unweighted.

### Moderate P1 Findings
1. **Multiclass Stage 1 `cold_start` overfitting & missing classes:** Single seed `42` only; validation loss climbs from `2.4048` (ep 4) to `2.4844` (ep 16); only `38/86` classes appear in cold-start test (`4` val classes `[44, 55, 77, 85]` have zero training examples; Class 6 gets `0/75` recall).
2. **MIMIC cohort matching drops 64.7% of hospital prescriptions:** Exact string matching misses `Insulin` (42,062 rows), `Acetaminophen` (28,510), `Heparin` (19,510), `HYDROmorphone (Dilaudid)` (15,579), `Metoprolol Tartrate` (15,494); admission-level `y_mimic` assigns identical ADE labels to all 3 sampled pairs; `min/max` interval merging creates false overlaps.
3. **API (`api/app.py`) conflicting outputs:** On `Paracetamol + Ibuprofen`, `KNOWN_RULES` outputs Safe (`0.08`), yet `predict_interaction_types` passes raw `0.7344` and prints `TDC Type 47`, while multimodal outputs `0.2356 (High)`. On `Lisinopril + Warfarin`, three disjoint models report conflicting probabilities/AUROCs (`0.734` expected regime AUROC vs 3-seed bag `0.8170` vs multiclass `0.9621`).
4. **Repo doc/ONNX drift:** `README.md` mixes `699 Passed` badge with `515 tes` table; `src/export_onnx.py` only exports binary `prob` and still targets `random/best_model.pt`.
