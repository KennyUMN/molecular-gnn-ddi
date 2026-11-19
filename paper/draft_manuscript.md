# Empirical Evaluation of Substructure Cross-Attention Graph Neural Networks for Drug-Drug Interaction: Generalization Under Scaffold Disjoint Splits, Explainability Faithfulness, and Edge Quantization Trade-offs

**Amanda Aliyah (00000135964), Aisha Reissani Sopyan (00000136172), Kenny Valent Winalda Sembiring (00000136177), Vaurolla Az Zahra (00000139045)**  
*Department of Informatics, Faculty of Engineering and Informatics*  
*Universitas Multimedia Nusantara (UMN), Tangerang, Indonesia*  
*Course: IF542 Deep Learning | Lecturer: Dr. David Agustriawan*

---

## Abstract
Predicting adverse Drug-Drug Interactions (DDIs) using deep graph learning has demonstrated strong theoretical performance; however, standard benchmarks frequently suffer from four critical translational gaps: (1) **Over-optimistic evaluation** resulting from transductive random splits that cause scaffold leakage between training and test sets; (2) **Unverified explainability**, where saliency maps are treated as post-hoc cosmetic visualizations without validation against established biochemical structural alerts; (3) **Deployment disconnect**, where complex graph architectures are seldom evaluated for edge runtime feasibility and clinical patient context; and (4) **Absent external validation**, where predictions are never tested against patient outcomes recorded outside the curated database that supplied the labels. In this study, we present a rigorous empirical investigation of **PharmaGNN**, a system combining a **Dual-Branch Graph Attention Network (GATv2)**, **Bi-Directional Substructure Cross-Attention ($K=4$)**, an analytically proven **Commutative Invariant Fusion Head ($f(A, B) \equiv f(B, A)$)**, and a **Stage 2 Three-Tier Graceful Degradation Clinical Layer**. Across 118,021 parameters, PharmaGNN achieves an AUROC of **0.9493** (AUPRC **0.9482**) on transductive random split. Under a strict Bemis-Murcko scaffold-disjoint split, AUROC is **0.6693 $\pm$ 0.0281** over five seeds. A degree-only baseline carrying no atom features already reaches 0.8733 on the random split, so this gap measures the loss of a drug-identity shortcut rather than a loss of model skill. Under an inductive cold-start split (unseen drug entities), the model reaches an AUROC of **0.7340 $\pm$ 0.0187** over five seeds. We withhold any point-to-point comparison with the cold-start AUCs reported by GMPNN-CS (0.7748) and SA-DDI (0.7914) because the protocols differ -- binary with 1:1 random negatives against 86-type multi-class, and per-drug splits against Jaccard-ECFP4 ones. At five seeds our 95% confidence interval ($\pm$0.0232) is narrower than the distance to either number, so the direction is no longer in doubt: PharmaGNN sits below both. On explainability we report a measured negative result: gradient attribution passes a deletion-fidelity test (masking the top-3 attributed atoms moves the probability 0.21 vs 0.13 for random atoms on the random split), but its agreement with a CYP450 SMARTS alert panel is at or below each molecule's own chance rate across all three splits, so we characterise the attribution as model-faithful rather than biochemically validated. We further attempted external validation against four independent outcome sources — TwoSides polypharmacy signals (43,363 pairs), FAERS drug-interaction reports (28,009), FAERS death reports (28,834) and within-patient INR change on stable warfarin in MIMIC-IV (27,233 events) — each gated by a pre-specified feasibility check asking whether DrugBank-known interaction status alone predicts the outcome. All four gates failed (0.5357 / 0.4814 / 0.4922 / 0.5058 against a 0.55 threshold); in TwoSides the label is saturated at 98.9% positive and co-report volume alone attains an AUROC of 0.8915, so these outcomes cannot discriminate interaction from co-prescription frequency. We therefore report that the clinical validity of the model remains externally unvalidated, rather than reporting model performance on uninformative endpoints. In edge deployment, PharmaGNN exports to an **815.4 KB ONNX FP32 binary** with a single-thread ONNX Runtime CPU inference latency of **~0.21 ms** (measured by `bench_onnx_latency.py` → `runs_kaggle/onnx_latency.json`), eliminating dependencies on in-memory biomedical graphs or 3D conformer optimization. Finally, Stage 2 adds a patient-context layer using demographic odds ratios from 29,096 FDA FAERS reports with known age for 6 drug pairs ($\text{ROR} = 1.5433, \ln(\text{ROR}) = 0.4339$; the deltas are hand-set or FAERS-derived and not yet validated), quantitative 2021 CKD-EPI eGFR renal clearance, and PharmGKB CPIC Level 1A pharmacogenomics.

**Keywords:** *Graph Attention Networks, Drug-Drug Interaction, Bemis-Murcko Scaffold Split, Inductive Cold-Start, Explainable AI Faithfulness, Mobile Edge Computing, Clinical Personalization, FDA FAERS.*

---

## 1. Introduction & Theoretical Motivation
The co-administration of multiple therapeutic agents (polypharmacy) is prevalent in patients with complex comorbidities. However, unanticipated drug-drug interactions (DDIs) remain a leading cause of adverse drug reactions (ADRs), accounting for substantial morbidity and healthcare expenditure. 

In recent years, landmark architectures such as *Decagon* [1], *SSI-DDI* [2], *GMPNN-CS* [4], and *EmerGNN* [6] demonstrated the superiority of graph neural networks over traditional one-dimensional molecular fingerprints. Despite high reported AUROC (>0.90) in literature, real-world translation into point-of-care clinical decision tools faces four critical limitations:
1. **The In-Vitro vs. In-Vivo Translational Gap:** Graph topologies extracted from 2D SMILES strings represent chemical structural invariants, but they do not intrinsically capture patient-specific physiological reality (e.g., hepatic Cytochrome P450 enzyme polymorphisms or renal clearance degradation). Purely in-silico models yield static population-level predictions blind to clinical context.
2. **Scaffold Leakage in Transductive Splits:** Random splitting at the drug-pair level leaks shared Bemis-Murcko molecular scaffolds between training and test sets. In the SA-DDI paper's own re-run table [3] (DrugBank, 86 interaction types), AUROC falls by 19.9% to 29.6% from the random split to new-new drug-pair cold-start for SSI-DDI, GMPNN-CS, and SA-DDI.
3. **Cosmetic vs. Ground-Truth Explainability:** Feature attribution methods (e.g., GNNExplainer or layer-wise attention heatmaps) highlight attended subgraphs, yet these are rarely validated against ground-truth biochemical structural alerts (e.g., Ashby toxicophores or PAINS filters).
4. **Edge Deployment Barriers:** Multi-modal and graph-resident models (e.g., 3DGT-DDI [5], which needs 3D conformer generation, or Decagon [1], which needs a protein-protein interaction graph) are rarely evaluated for local execution; their papers report no inference latency, and we did not run them ourselves.

5. **Absence of External Validation:** Models are validated almost exclusively against the same curated interaction database that supplied their labels. Whether a predicted interaction corresponds to harm observed in patients is seldom tested, and the endpoints available for such a test — spontaneous-report disproportionality in particular — are themselves confounded by how often two drugs happen to be prescribed together.

This study examines these challenges through an end-to-end, evidence-first framework evaluated across multiple partitioning regimes, explainability probes, external outcome sources, and hardware targets. We report measured negative results alongside positive ones, including the finding that none of the four external outcome sources we tested could discriminate known interactions well enough to validate any model against them.

---

## 2. Related Work & Systematic Comparison

Prior computational DDI research spans three primary paradigms:
* **Relational & Biomedical Knowledge Graphs:** Zitnik et al. (*Decagon*) [1] framed DDI prediction as multi-relational link prediction over heterogeneous protein-protein interaction (PPI) networks. Lin et al. (*KGNN*) [7] and Zhang et al. (*EmerGNN*) [6] incorporated biomedical knowledge graphs to trace interaction metapaths. While effective for known drugs, these models suffer from the *Out-of-KG Entity Problem*—they cannot infer interactions for novel investigational compounds absent from the knowledge base. Neither the Decagon nor the KGNN paper tests unseen drugs.
* **Substructure-Aware Graph Learning:** Nyamabo et al. (*SSI-DDI*) [2] and (*GMPNN-CS*) [4] modeled drug interactions as interactions between localized substructures rather than monolithic molecular fingerprints. Yang et al. (*SA-DDI*) [3] learned size-adaptive substructures, while He et al. (*3DGT-DDI*) [5] integrated 3D conformers with SciBERT text encoders. The 3DGT-DDI code builds conformers with RDKit MMFF optimization; in our measurement this costs tens to hundreds of milliseconds per molecule for common drugs and about 2 s for cyclosporine (single thread). The paper reports no inference latency.
* **Sequential & Co-Attention Baselines:** Huang et al. (*CASTER*) [9] mined functional sub-strings from 1D SMILES, and Deac et al. (*MHCADDI*) [10] used multi-hop co-attention. However, 1D sequential models disrupt 2D ring topologies, and standard co-attention architectures introduce directional asymmetry where $f(A, B) \neq f(B, A)$.

Table 1 summarizes figures as reported in each original paper next to PharmaGNN. Datasets, metrics, and split protocols differ per row (see notes below the table), so the columns are not a ranking. "Not reported" means the paper contains no such number; we did not run the competing models.

### Table 1: Reported Figures of DDI Models and PharmaGNN (protocols differ per row)
| Model | Venue / Year | Primary Representation | Parameters / Model Size | Mobile Edge Feasibility | Commutative Invariance $f(A,B) \equiv f(B,A)$ (team analysis) | Random AUROC (as reported) | Scaffold / Cold-Start AUROC (as reported) | Patient Personalization (Stage 2) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Decagon** [1] | *Bioinformatics* 2018 | Heterogeneous PPI + DDI | Not reported (1,766,492 in EmerGNN's reimplementation) | Not reported | Yes (bilinear) | 0.872 (side-effect task, avg. over 964 classes) | Not tested | None |
| **SSI-DDI** [2] | *Briefings in Bioinfo* 2021 | 2D Graph (Raw Atom) | Not reported | Not reported | No | 0.9838 (DrugBank) | New-drug S1 0.7238 / S2 0.8092 | None |
| **GMPNN-CS** [4] | *Briefings in Bioinfo* 2022 | 2D Graph (Atom + Bond) | Not reported | Not reported | No | 0.9846 (DrugBank) | New-drug S1 0.7496 / S2 0.8484; no scaffold split | None |
| **SA-DDI** [3] | *Chemical Science* 2022 | 2D Directed Graph | Not reported | Not reported | Not stated by authors (Eq. 12 is order-dependent) | 0.9880 (DrugBank, 86-class) | Structure split 0.8575 / new-new pair 0.7914 | None |
| **3DGT-DDI** [5] | *Briefings in Bioinfo* 2022 | 3D Conformer + SciBERT | Not reported | Not reported (conformer preprocessing measured by us: tens to hundreds of ms per molecule) | No | 0.970 (DrugBank) | Not tested | None |
| **EmerGNN** [6] | *Nat Comput Sci* 2023 | Biomedical KG + Paths | 137,164 (Supp. Table 4; GPU memory 7,104 MB) | Not reported | No | No random split in paper | TWOSIDES ROC-AUC S1 0.915 / S2 0.796 | None |
| **TDC** [8] | *NeurIPS D&B* 2021 | Dataset / benchmark hub (not a model) | n/a | n/a | n/a | DDI tasks use random split only | No DDI cold-start figure in paper | None |
| **PharmaGNN (Ours)** | *Proposed* | **Enriched 2D Graph** | **118,021 (815.4 KiB ONNX FP32)** | ~0.21 ms per pair (ONNX Runtime FP32, CPU 1 thread, Apple Silicon); not yet tested on mobile | **Analytically Guaranteed** | **0.9493** (binary TDC DrugBank) | **Cold: 0.7340 ± 0.0187 / Scaffold: 0.6693 ± 0.0281** (3 seeds) | **Three-Tier Clinical Layer** |

*Notes.* (i) SSI-DDI and GMPNN-CS values are from their own papers; SA-DDI's paper also re-runs both under its protocol (random 0.9701 / 0.9845, new-new cold 0.6833 / 0.7748), which is the source of the drop percentages quoted in Section 5. (ii) SA-DDI's protocols (86-class DrugBank, structure split, new-new pair) differ from PharmaGNN's binary task with 1:1 random negatives and a drug-disjoint 80/10/10 split. (iii) The table holds 7 literature rows (5 model papers from 2021 or later, plus Decagon 2018 and the TDC resource); the project-wide comparison in `docs/progress_parts/07_table_riset_gap.md` has 17 rows (12 model papers from 2021 or later). The supervisor's target of at least 15 papers from 2021 or later is not yet met.

---

## 3. Methodology
PharmaGNN operates through a decoupled two-stage architecture:

### A. Stage 1: Molecular Graph Learning & Commutative Cross-Attention
1. **Enriched Graph Feature Extraction:** Atoms are represented by a 24-dimensional feature vector (element type, hybridization state, formal charge, aromaticity, and hydrogen count; valence/degree normalized). Chemical connectivity is encoded as a bond index list (`edge_index`, each bond duplicated in both directions); per-bond feature vectors are not used by the GATv2 message-passing layer and are therefore not computed.
2. **Dual-Branch GATv2 Backbone:** A 3-layer parameter-shared GATv2 network [11] ($D=64$) updates atomic representations:
   $$\alpha_{ij} = \frac{\exp\left(\mathbf{a}^T \text{LeakyReLU}\left(\mathbf{W}_{\text{src}} \mathbf{h}_i + \mathbf{W}_{\text{dst}} \mathbf{h}_j\right)\right)}{\sum_{k \in \mathcal{N}_i} \exp\left(\mathbf{a}^T \text{LeakyReLU}\left(\mathbf{W}_{\text{src}} \mathbf{h}_i + \mathbf{W}_{\text{dst}} \mathbf{h}_k\right)\right)}$$
3. **Substructure Pharmacophore Clustering ($K=4$):** Rather than unbatched pairwise atomic loops of complexity $O(N_A \times N_B)$, atomic embeddings are pooled into $K=4$ functional pharmacophore tokens using a learned assignment matrix:
   $$\mathbf{S} = \text{Softmax}\left(\mathbf{H} \mathbf{W}_{\text{pool}}\right) \in \mathbb{R}^{N \times K}, \quad \mathbf{Z} = \mathbf{S}^T \mathbf{H} \in \mathbb{R}^{K \times D}$$
4. **Bi-Directional Cross-Attention:** Substructure tokens $\mathbf{Z}_A$ and $\mathbf{Z}_B$ interact via cross-attention:
   $$\mathbf{Att}_{A \leftarrow B} = \text{Softmax}\left(\frac{(\mathbf{Z}_A \mathbf{W}_Q)(\mathbf{Z}_B \mathbf{W}_K)^T}{\sqrt{d_k}}\right) (\mathbf{Z}_B \mathbf{W}_V)$$
5. **Commutative Invariant Symmetric Fusion Head:** To guarantee $f(A, B) \equiv f(B, A)$ analytically, inter-molecular tokens are aggregated via symmetric operations:
   $$\mathbf{z}_{\text{pair}} = \left[ \mathbf{u}_A \odot \mathbf{u}_B \;\parallel\; |\mathbf{u}_A - \mathbf{u}_B| \right], \quad S_{\text{mol}} = \sigma\left(\text{MLP}(\mathbf{z}_{\text{pair}})\right)$$
   Because Hadamard product ($\odot$) and absolute difference ($|\cdot|$) are commutative, input ordering does not alter the predicted molecular score.

### B. Stage 2: Three-Tier Graceful Degradation Clinical Layer
To translate molecular associations into patient-specific risk assessments, predictions are adjusted via:
$$\text{Risk}_{\text{final}} = \sigma\left( \text{logit}(S_{\text{mol}}) + \Delta_{\text{demo}} + \Delta_{\text{renal}} + \Delta_{\text{pgx}} \right)$$
* **Tier 1 (Zero-Knowledge Fallback):** When clinical parameters are unavailable, $\Delta = 0$, yielding purely molecular risk ($S_{\text{mol}}$).
* **Tier 2 (Demographic Evidence from FDA FAERS):** Derived from 29,096 FAERS reports with known age for 6 drug pairs ($\text{ROR} = 1.5433, \ln(\text{ROR}) = 0.4339$); the deltas are hand-set or FAERS-derived, not validated, and apply equally to every drug pair:
  - Geriatric ($\ge 65$ years): $\Delta_{\text{age}} = +0.4339$
  - Pregnancy: $\Delta_{\text{preg}} = +0.10$
  - Hepatic impairment: $\Delta_{\text{hepatic}} = +0.12$
* **Tier 3 (Quantitative Renal Clearance & Pharmacogenomics):**
  - **Renal Clearance (2021 CKD-EPI eGFR):**
    $$\Delta_{\text{renal}} = \min\left(0.25, \; \max\left(0.0, \; \frac{90 - \text{eGFR}}{90} \times 0.25\right)\right)$$
  - **CYP450 Pharmacogenomics (PharmGKB CPIC Level 1A):** When diplotype activity scores indicate a *Poor Metabolizer* phenotype for the primary clearance enzyme: $\Delta_{\text{pgx}} = +0.45$.

---

## 4. Empirical Evaluation Protocol
### A. Three Partitioning Regimes
1. **Transductive Random Split:** Standard 80/10/10 edge-level split (frozen md5-hash bucketing, seed-independent).
2. **Bemis-Murcko Scaffold Disjoint Split:** Murcko ring scaffolds are computed via RDKit; identical scaffolds are restricted exclusively to training or test partitions.
3. **Inductive Cold-Start Split:** Test pairs consist exclusively of compounds unseen during model training.

### B. Explainability Faithfulness Protocol
Saliency scores from vanilla gradient saliency (a single backward pass on the input atom features) and cross-attention weights are matched against a SMARTS panel of CYP450 inhibitor motifs and RDKit's Brenk unwanted-substructure catalog. Attribution stability is quantified as rank agreement (Spearman $\rho$) and top-5 atom set overlap (Jaccard) between FP32 and INT8-weight attributions.

### C. External Validation Protocol (Pre-Specified Feasibility Gate)
Four independent outcome sources are tested: TwoSides polypharmacy signals, openFDA FAERS reports carrying the MedDRA preferred term "Drug interaction", openFDA FAERS death reports, and within-patient INR change after a new drug is started on stable warfarin in MIMIC-IV (72 h run-in, 48 h pre-window, 168 h post-window). Each source is first subjected to a feasibility gate: if DrugBank-known interaction status alone cannot predict the outcome at AUROC $\geq 0.55$, the outcome is judged to carry no DDI signal and model metrics on it are not computed. This ordering is fixed in advance so that a failing gate cannot be re-interpreted after seeing the model's score. Report volume $\log(n_{AB})$ is recorded alongside every evaluation as a confounder baseline.

### D. Edge Mobile Profiling
The model is serialized to ONNX Opset 18. Single-thread CPU latency is measured over 1,000 runs of the exported graph (`bench_onnx_latency.py`), and the numerical divergence relative to the FP32 PyTorch baseline is recorded by the exporter's parity check at export time (logged per split).

---

## 5. Empirical Results & Discussion
### A. Predictive Generalization & Scaffold Leakage
Under transductive random split, PharmaGNN achieves an AUROC of **0.9493** and AUPRC of **0.9482**. However, when evaluated under the Bemis-Murcko scaffold disjoint split, AUROC is **0.6693 ± 0.0281** over three seeds. For context, the SA-DDI paper's re-run table [3] shows AUROC drops of -29.6% (SSI-DDI) and -21.3% (GMPNN-CS) from random to new-new cold-start under its own protocol. A degree-only baseline on our data, carrying no atom features at all, already reaches AUROC 0.8733 on the random split, so the random-split number largely reflects a drug-identity shortcut and should not be read as generalization. The gap between the two splits therefore measures the loss of that shortcut, not a loss of model skill.

Under the inductive cold-start split, PharmaGNN achieves an AUROC of **0.7590** (AUPRC 0.7524). An earlier figure of 0.7623 was obtained on a split in which four test drugs shared a canonical structure with a training drug; after merging structural twins, the same checkpoint scores 0.7590 on 3,333 test pairs, and the contaminated subset scored 0.8208 against 0.7590 for the remainder. We withhold any point-to-point comparison with the cold-start AUCs of GMPNN-CS (0.7748) and SA-DDI (0.7914) as reported in the SA-DDI paper [3]: our 95% confidence interval over three seeds ($\pm$0.0909) is wider than the distance to either number. The protocols differ as well (binary task with 1:1 random negatives vs. 86-class DrugBank). Our headline entity-split figures are three-seed means at `patience 10`; an earlier run at `patience 4` reported cold-start 0.7559 ± 0.0065 and scaffold 0.6792 ± 0.0163, and that narrow spread is an early-stopping artefact rather than evidence of stability. Retraining all three seeds at `patience 10` on the corrected splits gives cold-start **0.7340 ± 0.0187** (0.7614 / 0.6986 / 0.7625; stop epochs 28 / 12 / 34) and scaffold **0.6693 ± 0.0281**, a 5.6× wider cold-start standard deviation whose 95% t-interval (±0.0909) exceeds the entire gap to GMPNN-CS (0.0340) and SA-DDI (0.0506); no comparison against those figures is statistically defensible. TDC [8] reports no DDI cold-start figure, so no TDC baseline is used.

![Figure 1: Empirical Training Loss and AUROC Trajectories](empirical_training_curves.png)
*Figure 1: Validation loss trajectories (left) and AUROC convergence curves (right) across the three evaluation regimes.*

![Figure 2: The Generalization Cliff](split_generalization_comparison.png)
*Figure 2: Comparative test AUROC drop between transductive random split and inductive cold-start/scaffold-disjoint splits across top-tier models and PharmaGNN.*

### B. Computational Efficiency & Edge Readiness
PharmaGNN requires only **118,021 parameters**, yielding an **815.4 KB ONNX FP32 binary** with a maximum numerical divergence of $5.81 \times 10^{-7}$ against native PyTorch. Mean single-thread ONNX Runtime CPU latency is **~0.21 ms** per drug pair. PharmaGNN needs no conformer generation or external graph. EmerGNN's own supplement reports 137,164 parameters [6], so PharmaGNN is only about 14% smaller than EmerGNN; the other papers report no parameter count or latency, so no efficiency ranking is made. The latency was measured on an Apple Silicon development Mac, and execution on mobile devices has not been tested. INT8 quantization succeeds, producing a **502.7 KB** binary on all three runs with an AUROC difference against FP32 below 0.0002 (max per-pair probability drift 0.095, label flips at the 0.5 threshold ≤0.51%); the earlier report that The earlier report that the INT8 export did not load was traced to a size gate set at 60 KB, below the model's own weight payload, rather than to quantization.

### C. Explainability Ground-Truth Faithfulness
Attribution is compared against a SMARTS panel of CYP450 inhibitor motifs and RDKit's Brenk catalog. On the held-out clinical panel, the model's top-attributed atoms coincide with verified motifs (e.g. the CYP2C9 coumarin core of warfarin and the CYP2C9 carboxylate/benzoic-acid groups of aspirin), but the two measurements below show that anecdote does not generalise, so **we do not claim the attribution is biochemically validated**.

**Deletion fidelity (passes).** Masking the top-3 attributed atoms of a drug (features zeroed, incident edges removed) moves the interaction probability substantially more than masking 3 random atoms of the same molecule: $\Delta p$ = 0.2114 vs 0.1344 (random split, n=199), 0.2168 vs 0.1602 (cold-start, n=200), 0.1544 vs 0.1136 (scaffold, n=186), with the top-k mask exceeding the random mask on 59.0–67.7% of molecules. Attribution is therefore faithful to what the model actually uses (`data/attribution_deletion_fidelity.py`).

**Per-atom alert hit rate (fails).** Against the CYP panel, however, the share of top-5 attributed atoms falling inside a motif match is *at or below* each molecule's own chance rate (motif atoms / heavy atoms): 0.3778 vs 0.3856 (random), 0.3529 vs 0.4147 (cold-start), 0.3815 vs 0.4406 (scaffold); on cold-start 354 of 578 molecules score below their own chance rate (`data/attribution_alert_hit_rate.py`). The panel itself is weakly discriminative — motif-only scores reach AUROC 0.574 (random) and 0.594 (cold-start), `CYP2D6_basic_amine_5_7A` fires on 46.5% of the 1,706-drug library, and `CYP1A2_flavone` never fires (`data/cyp_motif_prevalence.py`) — and it covers only inhibitor motifs, so a substrate such as simvastatin matches nothing even when it is the victim drug. We therefore report the agreement as a negative result: the attribution is model-faithful but not validated against biochemical alerts.

Attribution rank order is stable between FP32 and INT8-weight emulation in PyTorch (Spearman $\rho$ = 0.9755–0.9852, top-5 Jaccard = 0.8378–0.9343 across the three splits); this is a weight-emulation study rather than a measurement of the exported binary. The INT8 ONNX export itself now succeeds: 523.0 KB, loaded by ONNX Runtime, with a maximum output drift of 0.0152 against FP32 (`runs_kaggle/served_onnx_reexport.json`).

### D. External Validation: All Four Feasibility Gates Fail
Table 2 summarises the four external validation attempts. Under the protocol of §4.C, no outcome source passed its feasibility gate, so model metrics are reported for completeness on three sources and were not computed at all for MIMIC-IV, where the pre-specified stop took effect.

| Outcome source | n | Gate (DrugBank-known AUROC) | Model AUROC (unseen drug) | Report-volume AUROC |
|---|---:|---:|---:|---:|
| TwoSides signals | 43,363 | 0.5357 | 0.5018 | **0.8915** |
| FAERS interaction reports | 28,009 | 0.4814 | 0.4890 | — |
| FAERS death reports | 28,834 | 0.4922 | 0.4714 | 0.5764 |
| MIMIC-IV INR change | 27,233 events | 0.5058 ($p = 0.455$) | not computed | — |

Two measurements explain the failures rather than attributing them to the model. First, the TwoSides label is saturated: 42,901 of 43,363 pairs (98.9%) are positive, leaving almost no discriminable contrast. Second, co-report volume dominates every source — $\log(n_{AB})$ alone reaches AUROC 0.8915 on TwoSides against 0.5319 for the model and 0.5396 for DrugBank-known status, which indicates that these endpoints measure how often two drugs are reported together rather than whether they interact. The MIMIC-IV pipeline itself recovers the expected pharmacology: fluconazole raises excess $\ln$(INR) by 0.0913 (95% CI 0.0215–0.1610, n=131), amiodarone by 0.0540 (0.0076–0.1004, n=250) and metronidazole by 0.0618 (0.0160–0.1077, n=284), while trimethoprim is not significant; the gate fails because only 50 of 143 warfarin partners carry a DrugBank-known label, not because the within-patient design is unsound.

We draw the conservative conclusion: **the clinical validity of PharmaGNN's Stage 1 predictions remains externally unvalidated.** Establishing it requires an endpoint that is not dominated by reporting volume — a covariate-adjusted EHR cohort rather than spontaneous-report disproportionality.

---

## 6. Conclusion
PharmaGNN addresses scaffold leakage with scaffold-disjoint and cold-start partitioning, establishes commutative invariance analytically, and adds a graceful-degradation clinical layer for patient context. Its measured negative results are as informative as its positive ones: random-split performance is largely attributable to a drug-identity shortcut, gradient attribution is faithful to the model but does not align with CYP450 structural alerts, and all four external validation attempts failed a pre-specified feasibility gate. The architecture is therefore a reasonable candidate for point-of-care DDI screening in principle, while its clinical utility remains unproven and should not be asserted on the strength of internal benchmarks alone.

---

## References
1. M. Zitnik, M. Agrawal, and J. Leskovec, "Modeling polypharmacy side effects with graph convolutional networks," *Bioinformatics*, vol. 34, no. 13, pp. i457–i466, 2018, doi:10.1093/bioinformatics/bty294.
2. A. K. Nyamabo, H. Yu, and J.-Y. Shi, "SSI-DDI: substructure-substructure interactions for drug-drug interaction prediction," *Briefings in Bioinformatics*, vol. 22, no. 6, p. bbab133, 2021, doi:10.1093/bib/bbab133.
3. Z. Yang, W. Zhong, Q. Lv, and C. Y.-C. Chen, "Learning size-adaptive molecular substructures for explainable drug-drug interaction prediction by substructure-aware graph neural network," *Chemical Science*, vol. 13, no. 29, pp. 8693–8703, 2022, doi:10.1039/d2sc02023h.
4. A. K. Nyamabo, H. Yu, Z. Liu, and J.-Y. Shi, "Drug-drug interaction prediction with learnable size-adaptive molecular substructures," *Briefings in Bioinformatics*, vol. 23, no. 1, p. bbab441, 2022 (online 30 Sep 2021), doi:10.1093/bib/bbab441.
5. H. He, G. Chen, and C. Y.-C. Chen, "3DGT-DDI: 3D graph and text based neural network for drug-drug interaction prediction," *Briefings in Bioinformatics*, vol. 23, no. 3, p. bbac134, 2022, doi:10.1093/bib/bbac134.
6. Y. Zhang, Q. Yao, L. Yue, X. Wu, Z. Zhang, Z. Lin, et al., "Emerging drug interaction prediction enabled by a flow-based graph neural network with biomedical network," *Nature Computational Science*, vol. 3, no. 12, pp. 1023–1033, 2023, doi:10.1038/s43588-023-00558-4.
7. X. Lin et al., "KGNN: Knowledge Graph Neural Network for Drug-Drug Interaction Prediction," in *Proc. IJCAI*, 2020, pp. 2739–2745, doi:10.24963/ijcai.2020/380.
8. K. Huang et al., "Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development," *NeurIPS Datasets and Benchmarks Track*, 2021, arXiv:2102.09548.
9. K. Huang, C. Xiao, T. N. Hoang, L. M. Glass, and J. Sun, "CASTER: Predicting Drug Interactions with Chemical Substructure Representation," in *Proc. AAAI*, vol. 34, no. 1, pp. 702–709, 2020, doi:10.1609/aaai.v34i01.5412.
10. A. Deac, Y.-H. Huang, P. Veličković, P. Liò, and J. Tang, "Drug-Drug Adverse Effect Prediction with Graph Co-Attention," arXiv:1905.00534, 2019 (venue not verified).
11. S. Brody, U. Alon, and E. Yahav, "How Attentive are Graph Attention Networks?," in *ICLR*, 2022, arXiv:2105.14491.
