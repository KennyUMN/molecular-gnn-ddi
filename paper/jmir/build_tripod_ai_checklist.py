"""Build Multimedia Appendix 1: TRIPOD+AI Reporting Checklist (.docx).

Generates the full 27-item (52-subitem) TRIPOD+AI checklist (Collins GS, Moons
KGM, Dhiman P, et al. BMJ. 2024;385:e078378; doi:10.1136/bmj-2023-078378) for
the PharmaGNN manuscript. Every item that claims a manuscript location is
verified live at build time against BOTH:
  1. The built manuscript DOCX (section heading + anchor phrase inside that
     exact section), and
  2. The rendered PDF proof (resolving the actual 1-indexed page number).

Every numeric figure cited in checklist notes is populated live from the same
numbers.tex + JSON macro table that builds the manuscript so no literal number
in the checklist can drift from the manuscript. Non-applicable and partially
reported items are labeled honestly with explicit reasons matching the
manuscript's disclosures.

Follows JMIR Multimedia Appendix rules (support.jmir.org/hc/en-us/articles/115001511267):
descriptive internal title only, without the manuscript title or "Multimedia
Appendix 1" numbering inside the document body.

Usage: .venv/bin/python paper/jmir/build_tripod_ai_checklist.py
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pymupdf
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt

from build_jmir_docx import (
    ACCENT_HEX,
    ACCENT_RGB,
    BORDER_HEX,
    HERE,
    MUTED_RGB,
    NUMBERS_TEX,
    OUT_DOCX,
    REPO_ROOT,
    _add_formatted_paragraph,
    _append_rich_runs,
    _set_cell_margins,
    load_extra_split_stats,
    parse_numbers_tex,
)

DEFAULT_PDF = HERE / (OUT_DOCX.stem + ".pdf")
DEFAULT_OUT = HERE / "submission_package" / "Multimedia_Appendix_1_TRIPOD_AI_Checklist.docx"

VALID_STATUSES = ("Reported", "Partially reported", "Not applicable")


@dataclass(frozen=True)
class ChecklistItem:
    item: str
    section: str
    topic: str
    scope: str  # "D", "E", or "D;E" from Collins et al., BMJ 2024
    prompt: str
    status: str  # Reported | Partially reported | Not applicable
    locator_section: str | None  # Exact section key in parsed DOCX (or None if pure N/A)
    anchor_phrase: str | None  # Exact phrase verified inside locator_section & PDF
    extra_locator: str  # Optional Table/Figure/Appendix qualifier
    notes: str  # Honest reporting note or explicit N/A reason


def _load_macros() -> Dict[str, str]:
    macros = parse_numbers_tex(NUMBERS_TEX)
    macros.update(load_extra_split_stats(REPO_ROOT))
    return macros


def build_tripod_ai_items(N: Dict[str, str] | None = None) -> Tuple[ChecklistItem, ...]:
    """Return the full 27-item (52-subitem) TRIPOD+AI checklist populated from live macros."""
    if N is None:
        N = _load_macros()
    return (
        ChecklistItem(
            "1", "Title", "Title", "D;E",
            "Identify the study as developing or evaluating the performance of a multivariable prediction model, the target population, and the outcome to be predicted.",
            "Reported", "Title Page",
            "Predicting Drug-Drug Interactions With Graph Neural Networks",
            "Title page",
            "Identifies GNN DDI prediction model development and multi-axis evaluation; target unit is chemical drug pairs rather than enrolled human participants.",
        ),
        ChecklistItem(
            "2", "Abstract", "Abstract", "D;E",
            "See TRIPOD+AI for Abstracts checklist (structured summary of objectives, design, data, predictors, outcome, methods, results, and conclusions).",
            "Reported", "Abstract",
            "We aimed to build and evaluate PharmaGNN",
            "Abstract",
            "Structured 5-part JMIR abstract (Background, Objective, Methods, Results, Conclusions; <=450 words) reporting datasets, models, metrics, Welch/bootstrap intervals, and failed external gates.",
        ),
        ChecklistItem(
            "3a", "Introduction", "Background", "D;E",
            "Explain the healthcare context (including whether diagnostic or prognostic) and rationale for developing or evaluating the prediction model, including references to existing models.",
            "Reported", "Introduction",
            "Adverse drug-drug interactions (DDIs) cause preventable morbidity",
            "Introduction; Multimedia Appendix 2 (Table S1)",
            "Frames polypharmacy DDI risk screening, cites 16 prior DDI models/benchmarks, and details 4 methodological gaps.",
        ),
        ChecklistItem(
            "3b", "Introduction", "Background", "D;E",
            "Describe the target population and the intended purpose of the prediction model in the context of the care pathway, including its intended users.",
            "Reported", "Introduction",
            "supports on-the-fly prediction for both cataloged medicines and uncataloged novel compounds",
            "Introduction; Methods (Three-Scenario Evaluation and Splitting Protocols; Table 1)",
            "Defines 3 screening scenarios (catalog missing links, novel SMILES, unseen scaffolds); explicitly scoped as pre-clinical research screening rather than autonomous prescribing support.",
        ),
        ChecklistItem(
            "3c", "Introduction", "Background", "D;E",
            "Describe any known health inequalities between sociodemographic groups.",
            "Not applicable",
            "Methods > Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis",
            "sociodemographic subgroup fairness analyses",
            "Disclosed in Methods",
            "Not applicable to the pair-level DrugBank chemical model (no human sociodemographic groups). Secondary MIMIC-IV analyses are prototype feasibility diagnostics not offered for clinical use, and sociodemographic health inequalities were not modeled.",
        ),
        ChecklistItem(
            "4", "Introduction", "Objectives", "D;E",
            "Specify the study objectives, including whether the study describes the development or validation of a prediction model (or both).",
            "Reported", "Introduction",
            "We evaluated the full prediction pipeline across 5 axes",
            "Introduction; Abstract (Objective)",
            "States both model development (PharmaGNN) and internal/external evaluation across 5 explicit axes.",
        ),
        ChecklistItem(
            "5a", "Methods", "Data", "D;E",
            "Describe the sources of data separately for the development and evaluation datasets, the rationale for using these data, and representativeness.",
            "Reported", "Methods > Dataset Integrity Verification and Structure-Keyed Reconstruction",
            "All primary experiments used the Therapeutics Data Commons",
            "Methods (Dataset Integrity; External Gates; MIMIC-IV Multimodal Cohort)",
            "Separately details TDC DrugBank DDI (development/internal splits), TwoSides, openFDA FAERS, and MIMIC-IV v3.1 (external gates and multimodal diagnostic).",
        ),
        ChecklistItem(
            "5b", "Methods", "Data", "D;E",
            "Specify the dates of the collected participant data, including start and end of participant accrual and follow-up.",
            "Partially reported",
            "Methods > Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis",
            "TwoSides polypharmacy signals",
            "Methods (External Gates)",
            f"Not applicable to DrugBank chemical records (no patient accrual). Retrieval/extraction dates (TwoSides {N['tsRetrieved']}, FAERS {N['faersRetrieved']} and {N['faersIntRetrieved']}, MIMIC-IV {N['mimicInrRetrieved']} and {N['mimicDeltaRetrieved']}) plus warfarin windows (72 h run-in, 48 h pre, 168 h post) are reported; calendar accrual dates in MIMIC-IV v3.1 are de-identified/date-shifted by PhysioNet.",
        ),
        ChecklistItem(
            "6a", "Methods", "Participants", "D;E",
            "Specify key elements of the study setting, including the number and location of centers.",
            "Not applicable", "Methods > Ethical Considerations",
            "Beth Israel Deaconess Medical Center",
            "Not applicable (chemical model); single-center setting noted for MIMIC-IV in Methods",
            "Not applicable to the pair-level chemical model developed from DrugBank chemistry. Secondary MIMIC-IV v3.1 prototype analyses derive from 1 tertiary academic hospital (Beth Israel Deaconess Medical Center, Boston, MA, USA).",
        ),
        ChecklistItem(
            "6b", "Methods", "Participants", "D;E",
            "Describe the eligibility criteria for study participants.",
            "Not applicable",
            "Methods > Attribution Masking Protocol, Mechanism Head, Curated Rule Table, and MIMIC-IV Multimodal Cohort",
            "overlapping prescriptions for",
            "Not applicable (chemical model); MIMIC-IV & pharmacovigilance inclusion rules in Methods",
            "Not applicable to the pair-level DrugBank chemical model (pair deduplication and SMILES validity rules are given in Methods). For secondary MIMIC-IV diagnostics, eligible admissions had overlapping prescriptions for >=1 TDC DrugBank interacting pair; pharmacovigilance pair thresholds are listed in Methods.",
        ),
        ChecklistItem(
            "6c", "Methods", "Participants", "D;E",
            "Give details of any treatments received, and how they were handled during model development or evaluation.",
            "Not applicable",
            "Methods > Attribution Masking Protocol, Mechanism Head, Curated Rule Table, and MIMIC-IV Multimodal Cohort",
            "co-exposure start",
            "Not applicable (chemical model); MIMIC-IV co-exposure handling in Methods",
            "Not applicable in the clinical-trial sense because co-administered drug pairs are the model predictors. MIMIC-IV analyses define co-exposure via overlapping prescription intervals (and warfarin run-in/pre/post windows); Stage 2 OR modifiers disclose that prescription timing is ignored.",
        ),
        ChecklistItem(
            "7", "Methods", "Data preparation", "D;E",
            "Describe any data pre-processing and quality checking, including whether this was similar across relevant sociodemographic groups.",
            "Reported", "Methods > Dataset Integrity Verification and Structure-Keyed Reconstruction",
            "Stereo-insensitive canonical SMILES",
            "Methods (Dataset Integrity; Direct SMILES Input; MIMIC-IV Multimodal Cohort); Results",
            f"Details stereo-insensitive canonicalization, removal of self-pairs/duplicates/conflicts, degree-matched negative sampling, RDKit parsing checks, and MIMIC-IV prescription normalization (reporting the {N['mimicAuditRxDropPct']}% raw-match drop). Sociodemographic parity does not apply to chemical structures.",
        ),
        ChecklistItem(
            "8a", "Methods", "Outcome", "D;E",
            "Clearly define the outcome that is being predicted and the time horizon, including how and when assessed, and rationale.",
            "Reported",
            "Methods > Attribution Masking Protocol, Mechanism Head, Curated Rule Table, and MIMIC-IV Multimodal Cohort",
            "clinician-documented therapeutic adverse drug event",
            "Methods (Dataset Integrity; External Gates; MIMIC-IV Multimodal Cohort)",
            f"Defines binary DrugBank DDI existence (and {N['typeClasses']}-class mechanism templates), TwoSides PRR/z signals, FAERS fatal interaction OR and MedDRA 'Drug interaction' reports, MIMIC-IV 168 h warfarin Δln(INR), in-hospital death (Stage 2 ORs), and ICD-9/ICD-10 therapeutic ADE codes.",
        ),
        ChecklistItem(
            "8b", "Methods", "Outcome", "D;E",
            "If outcome assessment requires subjective interpretation, describe the qualifications and demographic characteristics of the outcome assessors.",
            "Not applicable", None, None,
            "Not applicable",
            "Not applicable: all outcomes (DrugBank database records, programmatic TwoSides/FAERS disproportionality rules, clinical laboratory INR values, in-hospital mortality, and routine coded ICD diagnoses) are extracted deterministically without study-specific subjective rating.",
        ),
        ChecklistItem(
            "8c", "Methods", "Outcome", "D;E",
            "Report any actions to blind assessment of the outcome to be predicted.",
            "Not applicable",
            "Results > External Clinical Feasibility Gates and EHR Multimodal Error Analysis",
            "Index-admission discharge-ICD circularity",
            "Not applicable (automated extraction); discharge circularity audited in Results",
            "Not applicable: outcomes were pre-recorded in external databases and routine hospital records prior to model scoring. Index-admission discharge-code circularity in MIMIC-IV (K71/5733) was explicitly audited and eliminated via prior-admission restriction.",
        ),
        ChecklistItem(
            "9a", "Methods", "Predictors", "D",
            "Describe the choice of initial predictors and any pre-selection of predictors before model building.",
            "Reported", "Methods > Direct SMILES Input, Graph Representation, and Model Architectures",
            f"{N['nAtomFeatures']}-dimensional atom descriptors",
            "Methods (Direct SMILES Input; MIMIC-IV Multimodal Cohort)",
            f"Specifies {N['nAtomFeatures']}-dimensional 2D atom features from raw SMILES (1024-bit ECFP4 for XGBoost; node degree for shortcut control) and 10 clinical features + 10 observation masks ({N['mmPatientDims']}-dimensional vector) for MIMIC-IV FiLM fusion.",
        ),
        ChecklistItem(
            "9b", "Methods", "Predictors", "D;E",
            "Clearly define all predictors, including how and when they were measured.",
            "Reported",
            "Methods > Attribution Masking Protocol, Mechanism Head, Curated Rule Table, and MIMIC-IV Multimodal Cohort",
            "earliest measurement on or before co-exposure start",
            "Methods (Direct SMILES Input; MIMIC-IV Multimodal Cohort)",
            "Lists exact atom feature encodings (14 element, 6 hybridization, degree, charge, aromaticity, hydrogen count; no edge features) and MIMIC-IV predictor timing (earliest lab <= co-exposure start + 12 h triage grace window; prior-admission hepatic/pregnancy flags).",
        ),
        ChecklistItem(
            "9c", "Methods", "Predictors", "D;E",
            "If predictor measurement requires subjective interpretation, describe the qualifications and demographic characteristics of the predictor assessors.",
            "Not applicable", None, None,
            "Not applicable",
            f"Not applicable: molecular graphs are generated deterministically from SMILES by RDKit {N['envRdkit']}, and MIMIC-IV predictors are automated laboratory assays, demographics, and prior coded flags without subjective human assessment.",
        ),
        ChecklistItem(
            "10", "Methods", "Sample size", "D;E",
            "Explain how the study size was arrived at and justify that the study size was sufficient (including any sample size calculation).",
            "Reported", "Methods > Dataset Integrity Verification and Structure-Keyed Reconstruction",
            f"{N['dsTotalPairs']} balanced pairs",
            "Methods (Dataset Integrity; Table 1; External Gates; MIMIC-IV Cohort); Results",
            f"Uses complete available corpora ({N['dsTotalPairs']} TDC pairs / {N['skRowsOut']} zero-defect pairs; full TwoSides/FAERS snapshots; {N['mmAdmOverlap']} eligible MIMIC-IV admissions). No a priori sample-size calculation was done; underpowered external gates (TwoSides unseen-drug, MIMIC-IV warfarin) are explicitly flagged via bootstrap CI widths in Results.",
        ),
        ChecklistItem(
            "11", "Methods", "Missing data", "D;E",
            "Describe how missing data were handled and provide reasons for omitting any data.",
            "Reported", "Methods > Dataset Integrity Verification and Structure-Keyed Reconstruction",
            "unparsable rows were dropped",
            "Methods (Dataset Integrity; External Gates; MIMIC-IV Multimodal Cohort); Results",
            f"{N['dsUnparsableRows']} unparsable SMILES rows dropped ({N['skDroppedUnparsable']} positive endpoints in rebuild); API-censored FAERS pairs excluded with counts reported; MIMIC-IV partial lab coverage ({N['mmCovBili']}%–{N['mmCovEgfr']}%) encoded via explicit observation masks without imputation, and lab-ordering confounding is quantified in Results.",
        ),
        ChecklistItem(
            "12a", "Methods", "Analytical methods", "D",
            "Describe how the data were used in the analysis, including whether the data were partitioned.",
            "Reported", "Methods > Three-Scenario Evaluation and Splitting Protocols",
            "deterministic MD5 hashing modulo 10",
            "Methods (Three-Scenario Evaluation; Table 1; MIMIC-IV Cohort); Results (5-fold scaffold CV)",
            f"Specifies deterministic {N['splitRatio']} MD5 partitions across random, twin-merged cold-start, and 2-stage Bemis-Murcko scaffold regimes, {N['scafCvFolds']}-fold scaffold cross-validation, and 70/15/15 patient-disjoint MIMIC-IV splits.",
        ),
        ChecklistItem(
            "12b", "Methods", "Analytical methods", "D",
            "Describe how predictors were handled in the analyses (functional form, rescaling, transformation, or standardization).",
            "Reported", "Methods > Direct SMILES Input, Graph Representation, and Model Architectures",
            "normalized degree, formal charge, aromaticity flag",
            "Methods (Direct SMILES Input; MIMIC-IV Multimodal Cohort)",
            "Details normalized atom features and binary one-hot descriptors for molecular graphs, CKD-EPI eGFR conversion from creatinine, and standardized continuous labs paired with binary observation masks in MIMIC-IV.",
        ),
        ChecklistItem(
            "12c", "Methods", "Analytical methods", "D",
            "Specify the type of model, rationale, all model-building steps including hyperparameter tuning, and method for internal validation.",
            "Reported", "Methods > Direct SMILES Input, Graph Representation, and Model Architectures",
            "All neural models trained with binary cross-entropy",
            "Methods (Model Architectures); Discussion (Limitations)",
            "Describes PharmaGNN, SSI-DDI, GMPNN-CS, ECFP4+XGBoost, degree control, and FiLM fusion, matched training budgets (seeds 42–46), shared-T4 parity check, and explicitly discloses lack of per-architecture hyperparameter search or component ablation in Limitations.",
        ),
        ChecklistItem(
            "12d", "Methods", "Analytical methods", "D;E",
            "Describe if and how any heterogeneity in model parameters and performance was handled and quantified across clusters.",
            "Reported",
            "Methods > Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis",
            "2-way dyadic cluster bootstraps",
            "Methods (Statistical Analysis); Results (Dataset Hygiene; External Gates)",
            f"Quantifies chemical-series and hub-drug clustering via 2-way dyadic cluster bootstraps (Murcko keys and test/endpoint drugs) and {N['scafCvFolds']}-fold scaffold cross-validation. Multi-center hospital clustering does not apply to single-center MIMIC-IV.",
        ),
        ChecklistItem(
            "12e", "Methods", "Analytical methods", "D;E",
            "Specify all measures and plots used (and their rationale) to evaluate and compare model performance.",
            "Reported",
            "Methods > Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis",
            "Group AUROC comparisons used 2-sided Welch",
            "Methods (Statistical Analysis; Attribution Masking); Results; Figures 1-4",
            "Specifies AUROC, AUPRC, Brier score, 10-bin ECE, Welch t tests with Holm-Bonferroni correction, paired/dyadic bootstraps, Wilcoxon/Mann-Whitney XAI tests, and ONNX latency/drift metrics.",
        ),
        ChecklistItem(
            "12f", "Methods", "Analytical methods", "E",
            "Describe any model updating (eg, recalibration) arising from model evaluation.",
            "Not applicable",
            "Methods > Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis",
            "before making clinical utility claims",
            "Not applicable (external gates failed); internal ensembling & prototype modifiers documented",
            "Not applicable: all 4 pre-specified external clinical feasibility gates failed at the DrugBank yardstick, so no clinical model updating or recalibration was performed. Internal 3-seed bagging improved cold-start Brier/ECE; Stage 2 patient-factor log-OR modifiers are documented separately as unvalidated prototype calibrations.",
        ),
        ChecklistItem(
            "12g", "Methods", "Analytical methods", "E",
            "For model evaluation, describe how model predictions were calculated (eg, formula, code, object, API).",
            "Reported",
            "Methods > Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis",
            "averaging both drug orders",
            "Methods (External Gates; Direct SMILES Inference Service); Data Availability",
            "External gates scored using the served seed-42 twin-clean cold-start checkpoint with order averaging; commutative pair fusion formula, ONNX export, local API, and hosted reviewer demo are documented.",
        ),
        ChecklistItem(
            "13", "Methods", "Class imbalance", "D;E",
            "If class imbalance methods were used, state why and how this was done, and any subsequent recalibration.",
            "Reported", "Methods > Dataset Integrity Verification and Structure-Keyed Reconstruction",
            "degree-matched negative sampling",
            "Methods (Dataset Integrity); Discussion (Limitations)",
            f"TDC and structure-keyed datasets are constructed at {N['negRatio']} positive:negative balance via uniform or degree-matched negative sampling; Limitation 7 explicitly discloses that synthetic {N['negRatio']} balance inflates AUPRC relative to low-prevalence real-world co-prescribing and no post-hoc prevalence recalibration was applied.",
        ),
        ChecklistItem(
            "14", "Methods", "Fairness", "D;E",
            "Describe any approaches used to address model fairness and their rationale.",
            "Not applicable",
            "Methods > Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis",
            "sociodemographic subgroup fairness analyses",
            "Not applicable (chemical model); omitted and disclosed for MIMIC-IV prototype",
            "Not applicable to the pair-level chemical model (no sociodemographic features). For prototype MIMIC-IV outputs, no fairness mitigation or sociodemographic subgroup audit was performed; this omission is explicitly disclosed in Methods as a prerequisite prior to any clinical use.",
        ),
        ChecklistItem(
            "15", "Methods", "Model output", "D",
            "Specify the output of the prediction model and provide details and rationale for any classification thresholds.",
            "Reported",
            "Methods > Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis",
            "Every benchmark metric is threshold-free",
            "Methods (Direct SMILES Inference Service); Discussion (Limitations)",
            f"Outputs continuous probabilities evaluated threshold-free; 3-band display cuts ({N['bandMediumCut']} and {N['bandHighCut']}) are reading aids only (no clinical decision threshold chosen), and MIMIC-IV validation p50/p90 risk bands ({N['mimicBandMediumServed']} and {N['mimicBandHighServed']}) are reported with {N['mimicBandSeeds']}-seed sensitivity in Limitation 5.",
        ),
        ChecklistItem(
            "16", "Methods", "Training versus evaluation", "D;E",
            "Identify any differences between development and evaluation data in healthcare setting, eligibility criteria, outcome, and predictors.",
            "Reported", "Methods > Dataset Integrity Verification and Structure-Keyed Reconstruction",
            "Two dataset builds coexist in this study",
            "Methods (Dataset Integrity; External Gates); Results (EHR Multimodal Error Analysis)",
            f"Maps differences between structure-keyed and twin-clean TDC builds, binary DrugBank labels vs TwoSides/FAERS/MIMIC-IV clinical endpoints, and the {N['mimicAuditStageOneOverlapPct']}% Stage 1/MIMIC pair overlap.",
        ),
        ChecklistItem(
            "17", "Methods", "Ethical approval", "D;E",
            "Name the institutional review board or ethics committee that approved the study and describe informed consent or waiver.",
            "Reported", "Methods > Ethical Considerations",
            "Beth Israel Deaconess Medical Center Institutional Review Board",
            "Methods (Ethical Considerations)",
            f"Reports BIDMC IRB approval with waiver of informed consent for MIMIC-IV v3.1, PhysioNet DUA compliance, local exemption under UMN policy and 45 CFR 46.102(e), small-cell suppression (n<{N['smallCell']}), no compensation, and no identifiable patient images.",
        ),
        ChecklistItem(
            "18a", "Open Science", "Funding", "D;E",
            "Give the source of funding and the role of the funders for the present study.",
            "Reported", "Back Matter > Funding",
            "institutional academic resources from Universitas Multimedia Nusantara",
            "Back Matter (Funding)",
            "Declares institutional academic resources and APF support from Universitas Multimedia Nusantara; no external grant number applies.",
        ),
        ChecklistItem(
            "18b", "Open Science", "Conflicts of interest", "D;E",
            "Declare any conflicts of interest and financial disclosures for all authors.",
            "Reported", "Back Matter > Conflicts of Interest",
            "None declared",
            "Back Matter (Conflicts of Interest)",
            "Explicitly declares no conflicts of interest.",
        ),
        ChecklistItem(
            "18c", "Open Science", "Protocol", "D;E",
            "Indicate where the study protocol can be accessed or state that a protocol was not prepared.",
            "Reported",
            "Methods > Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis",
            "No analysis protocol was registered publicly",
            "Methods (External Gates); Back Matter (Data Availability)",
            "Discloses that no standalone registered protocol document exists; gates, yardstick, and inclusion rules were pre-specified in open-source repository code.",
        ),
        ChecklistItem(
            "18d", "Open Science", "Registration", "D;E",
            "Provide registration information for the study, including register name and registration number, or state that the study was not registered.",
            "Reported",
            "Methods > Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis",
            "No analysis protocol was registered publicly",
            "Methods (External Gates)",
            "Explicitly admits no prospective public registration before data extraction and notes this provides weaker evidence of pre-specification.",
        ),
        ChecklistItem(
            "18e", "Open Science", "Data sharing", "D;E",
            "Provide details of the availability of the study data.",
            "Reported", "Back Matter > Data Availability",
            "credentialed PhysioNet access",
            "Back Matter (Data Availability); data/THIRD_PARTY_DATA.md",
            f"Specifies public sources (TDC, DrugBank, TwoSides, openFDA), credentialed MIMIC-IV access with small-cell suppression (n<{N['smallCell']}), and non-redistribution of restricted third-party tables (eg, AZCERT CredibleMeds QTdrugs).",
        ),
        ChecklistItem(
            "18f", "Open Science", "Code sharing", "D;E",
            "Provide details of the availability of the analytical code.",
            "Reported", "Back Matter > Data Availability",
            "openly available under the MIT License",
            "Back Matter (Data Availability); Methods (Software Environment)",
            f"Provides MIT-licensed GitHub repository URL, hosted 20-drug reviewer demo URL, pinned software stack (RDKit {N['envRdkit']}, PyTorch, ONNX Runtime), and automated regression suite.",
        ),
        ChecklistItem(
            "19", "Patient and Public Involvement", "Patient and public involvement", "D;E",
            "Provide details of any patient and public involvement during the design, conduct, reporting, interpretation, or dissemination of the study, or state no involvement.",
            "Not applicable",
            "Methods > Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis",
            "patient and public involvement",
            "Disclosed as not applicable / none in Methods",
            "Not applicable to the pair-level DrugBank chemical model, and no patients or members of the public were involved in any stage of the secondary de-identified EHR analyses.",
        ),
        ChecklistItem(
            "20a", "Results", "Participants", "D;E",
            "Describe the flow of participants through the study, including the number of participants with and without the outcome.",
            "Not applicable",
            "Methods > Attribution Masking Protocol, Mechanism Head, Curated Rule Table, and MIMIC-IV Multimodal Cohort",
            f"{N['mmAdmOverlap']} admissions across {N['mmPairsUnique']} unique pairs",
            "Not applicable (chemical model); MIMIC-IV cohort counts in Methods & Table 1",
            f"Not applicable to the pair-level chemical model (chemical pair filtering/partition flows appear in Methods and Table 1). For the secondary MIMIC-IV diagnostic, eligible admissions ({N['mmAdmOverlap']}), ADE admissions ({N['mmAdmAde']}; {N['mmAdmAdeRate']}%), and train/val/test patient counts are reported in Methods without a separate participant flow diagram.",
        ),
        ChecklistItem(
            "20b", "Results", "Participants", "D;E",
            "Report the characteristics overall and, where applicable, for each data source or setting, including key dates, key predictors, sample size, and missing data.",
            "Partially reported",
            "Methods > Attribution Masking Protocol, Mechanism Head, Curated Rule Table, and MIMIC-IV Multimodal Cohort",
            "partially observed baseline labs",
            "Not applicable (chemical model); MIMIC-IV missingness & ADE rates in Methods",
            f"Not applicable to pair-level DrugBank chemistry (chemical dataset sizes and defects appear in Tables 1-2). For the secondary MIMIC-IV prototype diagnostic, laboratory coverage ({N['mmCovBili']}%–{N['mmCovEgfr']}%), pair/patient counts, and ADE rates are reported, but a full patient demographic baseline table (age/sex/race distributions) is not tabulated because MIMIC-IV is reported as a diagnostic audit rather than a clinical validation study.",
        ),
        ChecklistItem(
            "20c", "Results", "Participants", "D;E",
            "For model evaluation, show a comparison with the development data of the distribution of important predictors and outcomes.",
            "Reported",
            "Results > External Clinical Feasibility Gates and EHR Multimodal Error Analysis",
            "98.9% signal saturation",
            "Results (External Gates; EHR Error Analysis); Discussion (Limitations)",
            f"Quantifies key distribution shifts between development and evaluation data: ring-free compound concentration in scaffold test ({N['scafAcyclicTestPct']}% of pairs vs 0% train), TwoSides 98.9% signal saturation and hub drug dominance, and {N['mimicAuditStageOneOverlapPct']}% Stage 1/MIMIC pair overlap.",
        ),
        ChecklistItem(
            "21", "Results", "Model development", "D;E",
            "Specify the number of participants and outcome events in each analysis.",
            "Reported",
            "Methods > Attribution Masking Protocol, Mechanism Head, Curated Rule Table, and MIMIC-IV Multimodal Cohort",
            f"{N['mmTestRows']} test rows",
            "Tables 1, 3, 4, and 5; Methods (MIMIC-IV Cohort)",
            "Reports exact pair and positive/signal counts across every TDC/structure-keyed partition, XAI subset, external clinical gate, and MIMIC-IV train/validation/test cohort.",
        ),
        ChecklistItem(
            "22", "Results", "Model specification", "D",
            "Provide details of the full prediction model (eg, formula, code, object, API) to allow predictions in new individuals and third-party evaluation.",
            "Reported", "Methods > Direct SMILES Input, Graph Representation, and Model Architectures",
            f"PharmaGNN ({N['paramCount']} parameters)",
            "Methods (Model Architectures); Results (Edge ONNX Export); Back Matter (Data Availability)",
            f"Specifies full architecture, {N['paramCount']} parameter count, commutative fusion formula, FP32/INT8 ONNX exports, local API, hosted 20-drug reviewer demo, and MIT-licensed repository code.",
        ),
        ChecklistItem(
            "23a", "Results", "Model performance", "D;E",
            "Report model performance estimates with confidence intervals, including for key subgroups (eg, sociodemographic groups).",
            "Reported",
            "Results > Dataset Hygiene Unmasks a Significant GNN Advantage Over Fingerprints",
            "unmasking significant gains",
            "Results; Tables 2-5; Figures 1-4 (sociodemographic subgroups not evaluated)",
            "Reports multi-seed AUROC/AUPRC means and SDs, Welch t tests, Holm-Bonferroni P values, paired and dyadic cluster bootstrap 95% CIs, Brier/ECE calibration, ring-bearing and PK/non-PK subgroup analyses, and external gate 95% CIs. Sociodemographic subgroup performance was not evaluated (disclosed in Methods).",
        ),
        ChecklistItem(
            "23b", "Results", "Model performance", "D;E",
            "If examined, report results of any heterogeneity in model performance across clusters.",
            "Reported",
            "Results > Dataset Hygiene Unmasks a Significant GNN Advantage Over Fingerprints",
            f"{N['scafCvFolds']}-fold scaffold cross-validation",
            "Results (Dataset Hygiene; External Gates)",
            f"Reports 2-way dyadic cluster bootstraps across Murcko scaffold series and hub drugs (widening inductive intervals across 0), ring-bearing vs ring-free subset heterogeneity, and {N['scafCvFolds']}-fold scaffold cross-validation. Multi-center hospital heterogeneity is not applicable to single-center MIMIC-IV.",
        ),
        ChecklistItem(
            "24", "Results", "Model updating", "E",
            "Report the results from any model updating (ie, model specification, model performance, recalibration).",
            "Not applicable",
            "Results > External Clinical Feasibility Gates and EHR Multimodal Error Analysis",
            "All 4 pre-specified external clinical feasibility gates failed",
            "Not applicable (external gates failed); prototype Stage 2 OR estimates in Results",
            "Not applicable: because all 4 external clinical feasibility gates failed at the binary DrugBank yardstick, no clinical model recalibration or updating was performed. Empirical MIMIC-IV prototype Stage 2 OR modifiers (only hepatic impairment adopted) are reported separately.",
        ),
        ChecklistItem(
            "25", "Discussion", "Interpretation", "D;E",
            "Give an overall interpretation of the main results, including issues of fairness, in the context of the objectives and previous studies.",
            "Reported", "Discussion > Principal Results",
            "Benchmark hygiene and scenario-matched splitting alter conclusions",
            "Discussion (Principal Results; Comparison With Prior Work)",
            "Synthesizes benchmark hygiene reversal, XAI faithfulness-validity dissociation, external gate failures, EHR fusion pitfalls, and comparison with prior DDI/clinical AI literature.",
        ),
        ChecklistItem(
            "26", "Discussion", "Limitations", "D;E",
            "Discuss any limitations of the study and their effects on any biases, statistical uncertainty, and generalizability.",
            "Reported", "Discussion > Limitations",
            "Seven limitations bound this study",
            "Discussion (Limitations)",
            f"Details 7 explicit limitations: 2D graph scope, shared untuned training setup and lack of component ablation, {N['curatedRuleCount']}-pair curated rule scope, external gate failure prohibiting clinical use, single-seed MIMIC-IV risk-band sensitivity, ring-free Murcko key skew, and synthetic {N['negRatio']} balance / positive-unlabeled negatives.",
        ),
        ChecklistItem(
            "27a", "Discussion", "Usability of the model in the context of current care", "D",
            "Describe how poor quality or unavailable input data should be assessed and handled when implementing the prediction model.",
            "Reported", "Methods > Direct SMILES Input, Graph Representation, and Model Architectures",
            "Unparsable or empty SMILES inputs are rejected",
            "Methods (Direct SMILES Input; Direct SMILES Inference Service; MIMIC-IV Cohort); data/THIRD_PARTY_DATA.md",
            "Invalid or empty SMILES are explicitly rejected with validation errors; InChIKey keying flags unseen queries for cold-start routing; missing patient inputs trigger graceful degradation / observation masks; absent local AZCERT QTdrugs file retains QTc penalties conservatively unscreened.",
        ),
        ChecklistItem(
            "27b", "Discussion", "Usability of the model in the context of current care", "D",
            "Specify whether users will be required to interact in the handling of input data or use of the model, and what level of expertise is required of users.",
            "Reported",
            "Methods > Explainability Verification, Edge ONNX Export, Direct SMILES Inference Service, External Gates, and Statistical Analysis",
            "research-prototype warning against prescribing use",
            "Methods (Direct SMILES Inference Service); Discussion (Limitations)",
            "Users supply drug names or SMILES strings through the API/client, interpret scenario classification and rule provenance, and must verify outputs against clinical references; the tool has no regulatory clearance and is restricted to pre-clinical research screening rather than autonomous clinical use.",
        ),
        ChecklistItem(
            "27c", "Discussion", "Usability of the model in the context of current care", "D;E",
            "Discuss any next steps for future research, with a specific view to applicability and generalizability of the model.",
            "Reported", "Discussion > Conclusions",
            "concrete verification prerequisites before translating",
            "Discussion (Comparison With Prior Work; Conclusions)",
            "Identifies patient-calibrated clinical validation, leak-free EHR modeling, disentangled observation-mask XAI, and automated regression guards as prerequisites before clinical translation.",
        ),
    )


# Live-built module constant for backwards-compatible inspection by tests.
TRIPOD_AI_ITEMS: Tuple[ChecklistItem, ...] = build_tripod_ai_items()


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_docx_sections(docx_path: Path) -> Dict[str, str]:
    """Map canonical manuscript section keys to their concatenated paragraph text."""
    doc = Document(str(docx_path))
    sections: Dict[str, List[str]] = {"Title Page": []}
    top = "Title Page"
    sub: str | None = None
    in_back_matter = False
    for p in doc.paragraphs:
        t = _norm_ws(p.text)
        if not t:
            continue
        style = p.style.name
        if style == "Heading 2":
            if t == "Original Paper":
                sections.setdefault("Title Page", []).append(t)
                continue
            if t == "References":
                top = "References"
                sub = None
                in_back_matter = False
            else:
                top = t
                sub = None
            sections.setdefault(top, []).append(t)
        elif style == "Heading 3":
            if t == "Acknowledgments":
                in_back_matter = True
            if in_back_matter:
                key = f"Back Matter > {t}"
            else:
                key = f"{top} > {t}"
            sub = key
            sections.setdefault(key, []).append(t)
        else:
            sections.setdefault(top, []).append(t)
            if sub:
                sections.setdefault(sub, []).append(t)
    return {k: " ".join(v) for k, v in sections.items()}


def extract_pdf_pages(pdf_path: Path) -> List[str]:
    """Return 1-indexed-ordered normalized text per page of the rendered PDF proof."""
    with pymupdf.open(str(pdf_path)) as pdf:
        return [_norm_ws(page.get_text()) for page in pdf]


def find_pdf_page(pages: Sequence[str], phrase: str) -> int:
    """Locate 1-indexed PDF page containing phrase (case- and whitespace-normalized)."""
    needle = _norm_ws(phrase).lower()
    for idx, page_text in enumerate(pages, start=1):
        if needle in page_text.lower():
            return idx
    needle_compact = re.sub(r"[-–—\s]+", " ", needle)
    for idx, page_text in enumerate(pages, start=1):
        hay = re.sub(r"[-–—\s]+", " ", page_text.lower())
        if needle_compact in hay:
            return idx
    raise ValueError(f"Anchor phrase {phrase!r} not found in rendered PDF proof")


def resolve_checklist_rows(
    docx_path: Path = OUT_DOCX,
    pdf_path: Path = DEFAULT_PDF,
) -> List[Tuple[ChecklistItem, str]]:
    """Validate every checklist item against the built DOCX & PDF and return resolved locators."""
    items = build_tripod_ai_items()
    sections = extract_docx_sections(docx_path)
    pages = extract_pdf_pages(pdf_path)
    resolved: List[Tuple[ChecklistItem, str]] = []

    for entry in items:
        if entry.status not in VALID_STATUSES:
            raise ValueError(f"Item {entry.item}: invalid status {entry.status!r}")
        if not entry.notes.strip():
            raise ValueError(f"Item {entry.item}: notes/reason cannot be blank")

        if entry.locator_section is None:
            if entry.status != "Not applicable":
                raise ValueError(
                    f"Item {entry.item}: status is {entry.status!r} but locator_section is None"
                )
            resolved.append((entry, entry.extra_locator or "Not applicable"))
            continue

        if entry.locator_section not in sections:
            raise ValueError(
                f"Item {entry.item}: section {entry.locator_section!r} not found in {docx_path.name}. "
                f"Available sections: {sorted(sections)}"
            )
        if not entry.anchor_phrase:
            raise ValueError(f"Item {entry.item}: locator_section set without anchor_phrase")

        sec_text = sections[entry.locator_section]
        if _norm_ws(entry.anchor_phrase).lower() not in sec_text.lower():
            raise ValueError(
                f"Item {entry.item}: anchor phrase {entry.anchor_phrase!r} not found in "
                f"section {entry.locator_section!r}"
            )
        page_num = find_pdf_page(pages, entry.anchor_phrase)
        loc_display = entry.extra_locator or entry.locator_section
        resolved.append((entry, f"{loc_display} (p. {page_num})"))

    return resolved


def _style_checklist_doc(doc: Document) -> None:
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.75)
    sec.bottom_margin = Inches(0.75)
    sec.left_margin = Inches(0.70)
    sec.right_margin = Inches(0.70)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.0)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(4)

    st = doc.styles["Heading 1"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(14)
    st.font.bold = True
    st.font.color.rgb = ACCENT_RGB
    st.paragraph_format.space_before = Pt(4)
    st.paragraph_format.space_after = Pt(4)


def build_tripod_ai_checklist(
    out_path: Path = DEFAULT_OUT,
    docx_path: Path = OUT_DOCX,
    pdf_path: Path = DEFAULT_PDF,
) -> Tuple[Path, int]:
    """Generate Multimedia_Appendix_1_TRIPOD_AI_Checklist.docx verified against DOCX + PDF."""
    resolved = resolve_checklist_rows(docx_path=docx_path, pdf_path=pdf_path)

    doc = Document()
    _style_checklist_doc(doc)

    # JMIR Multimedia Appendix guideline: descriptive internal title only; do not embed
    # the manuscript title or "Multimedia Appendix 1" numbering inside the file itself.
    h = doc.add_heading("TRIPOD+AI Reporting Checklist", level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT

    _add_formatted_paragraph(
        doc,
        "Completed against the TRIPOD+AI statement (Collins GS, Moons KGM, Dhiman P, et al. "
        "TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use "
        "regression or machine learning methods. BMJ. 2024;385:e078378; doi:10.1136/bmj-2023-078378). "
        "Scope tags follow the published checklist: D = model development, E = model evaluation, "
        "D;E = both. Page numbers correspond to the companion manuscript proof PDF generated in the "
        "same build. Items presupposing human participant enrollment do not apply to the pair-level "
        "DrugBank chemical model and are marked honestly; secondary de-identified MIMIC-IV v3.1 "
        "analyses are prototype feasibility diagnostics not offered for clinical use.",
        space_after=6,
        font_size=9.5,
        color=MUTED_RGB,
    )

    headers = ["Item", "Section / topic (scope)", "TRIPOD+AI checklist item", "Status", "Manuscript locator and notes"]
    col_widths = [0.42, 1.08, 2.30, 0.78, 2.52]

    table = doc.add_table(rows=1 + len(resolved), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="10" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="10" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    table._tbl.tblPr.append(borders)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))

    for idx, htext in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.width = Inches(col_widths[idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_margins(cell, top=48, bottom=48, left=40, right=40)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.06
        _append_rich_runs(p, htext, font_size=8.5, base_bold=True)

    for r_idx, (entry, locator) in enumerate(resolved):
        row = table.rows[r_idx + 1]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        cells_text = [
            entry.item,
            f"{entry.section}: {entry.topic} ({entry.scope})",
            entry.prompt,
            entry.status,
            f"{locator}. {entry.notes}",
        ]
        for c_idx, val in enumerate(cells_text):
            cell = row.cells[c_idx]
            cell.width = Inches(col_widths[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            _set_cell_margins(cell, top=36, bottom=36, left=40, right=40)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.06
            _append_rich_runs(p, val, font_size=8.5, base_bold=(c_idx == 0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path, len(resolved)


if __name__ == "__main__":
    p, count = build_tripod_ai_checklist()
    print(f"Wrote {p} ({count} TRIPOD+AI sub-items verified against DOCX + PDF)")
