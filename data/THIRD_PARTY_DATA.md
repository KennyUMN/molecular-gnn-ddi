# Third-Party Data Provenance and Licensing

The root [LICENSE](../LICENSE) (MIT License) applies **only** to original source
code, scripts, tests, and manuscript build tooling authored for PharmaGNN. It
does **not** re-license any third-party datasets or reference tables stored
under `data/`.

## Third-party files this repository has carried

| File | Upstream source | License / terms | Current repo usage | Redistribution basis & pre-publication status |
|------|-----------------|-----------------|--------------------|-----------------------------------------------|
| `data/ChCh-Miner_durgbank-chem-chem.tsv.gz` | Stanford BioSNAP (`ChCh-Miner`, `https://snap.stanford.edu/biodata/datasets/10001/files/ChCh-Miner_durgbank-chem-chem.tsv.gz`), derived from DrugBank DDI records | DrugBank Academic / Non-Commercial (CC BY-NC 4.0 for older academic exports; DrugBank Terms of Use restrict commercial use and unauthorized raw redistribution). BioSNAP hosts the edge list for academic research with attribution. | **Unused** by active training, evaluation, API, and test code; downloaded on demand by `data/download_dataset.py`. | **Not MIT-licensed; remove from git history before citing the public repo.** No active code depends on it, and researchers can re-fetch it directly via `data/download_dataset.py` under BioSNAP and DrugBank terms. |
| `data/drugs_tdc.json` | Generated locally by `data/build_tdc_dataset.py` from Therapeutics Data Commons (`DDI(name="DrugBank")`, Wishart et al. 2018; Huang et al. 2021) for DrugBank accessions and SMILES, enriched with display names from Wikidata (`P715`, CC0 1.0) and PubChem PUG-REST (NIH Public Domain). | Chemical SMILES and Wikidata/PubChem names are factual/public-domain, but the 1,706-drug accession list and canonical mapping originate from the TDC DrugBank DDI dump, which inherits DrugBank Non-Commercial / restricted-redistribution terms (`https://go.drugbank.com/terms`). Contains no interaction labels. | Read by local API (`api/app.py`), `src/dataset.py`, external validation scripts (`data/validate_twosides.py`, `data/validate_faers.py`), and `data/build_mimic_multimodal_dataset.py`. Excluded from the hosted Vercel demo (`tools/export_demo_fixtures.py`). | **Not MIT-licensed; recommend untracking and purging from git history before citing the public repo.** Replace with local regeneration via `data/build_tdc_dataset.py` after users agree to TDC/DrugBank academic terms. |
| `data/crediblemeds_qtc.json` | Derived from the CredibleMeds QTdrugs List maintained by AZCERT (`https://crediblemeds.org`), encoding 56 drug names across three QT-prolongation risk tiers (`known_risk`, `possible_risk`, `conditional_risk`). | Copyright AZCERT. Free for individual non-commercial academic/clinical use only after online registration; **AZCERT Terms of Use strictly prohibit copying, republishing, or redistributing the QTdrugs list on external public websites or repositories without written permission**, even for non-commercial projects. | Read by `src/personalization.py` (clinical QT-prolongation risk rule) and checked by `tests/test_audit_stage2_fixes.py`. | **No public redistribution basis; MUST be removed from the public repository and purged from git history** (or replaced by written AZCERT permission or a user-supplied local file downloaded after individual registration) before the manuscript cites the public repository. |

## File-by-file notes

### 1. `data/ChCh-Miner_durgbank-chem-chem.tsv.gz`
- **Contents:** 48,514 undirected DrugBank accession pairs (`DBxxxxx\tDBxxxxx`).
- **Provenance:** Downloaded from Stanford BioSNAP by `data/download_dataset.py`.
- **Status:** Untracked. The file was removed from the index and added to `.gitignore`; `data/download_dataset.py` re-fetches it on demand and no active pipeline step reads it.
- **Action still needed:** Rewrite git history (`git filter-repo` or equivalent) before citing the public repository, because earlier commits still carry the blob and DrugBank's non-commercial terms conflict with public MIT redistribution.

### 2. `data/drugs_tdc.json`
- **Contents:** 1,706 entries mapping `"Common Name (DBxxxxx)"` to canonical SMILES strings (157 KB). No interaction labels or DrugBank clinical descriptions are included.
- **Provenance:** Built by `data/build_tdc_dataset.py` from `tdc.multi_pred.DDI(name="DrugBank")`, with display names fetched from Wikidata (`P715`, CC0 1.0) and PubChem PUG-REST.
- **Action needed:** Although the file omits DDI labels, the DrugBank accession-to-SMILES roster originates from DrugBank via TDC. To avoid redistributing DrugBank-derived assets in an MIT-licensed repository, untrack and purge this file from git history before publication and instruct users to regenerate it locally with `data/build_tdc_dataset.py`.

### 3. `data/crediblemeds_qtc.json`
- **Contents:** 56 generic drug names partitioned into CredibleMeds QT risk categories (`known_risk`, `possible_risk`, `conditional_risk`) with prototype weights.
- **Provenance:** Transcribed from the CredibleMeds QTdrugs List (AZCERT, `https://crediblemeds.org`).
- **Action needed:** **Mandatory removal before public citation.** AZCERT forbids unauthorized republication of QTdrugs lists on public repositories even for non-commercial research. Either obtain explicit written permission from AZCERT (`info@azcert.org`) or remove the file from the working tree and git history, loading a user-provided local QTdrugs export when present.

## Other external data references in `data/`

- **Gitignored raw datasets (never tracked):** Full TDC DrugBank tables (`data/tdc_drugbank_ddi.csv`, `data/tdc_drugbank_ddi_structkeyed.csv`), TwoSides pair tables (`data/twosides_pairs.csv`), openFDA FAERS pair tables (`data/faers_*_pairs.csv`), and all MIMIC-IV v3.1 clinical records are excluded from git and never redistributed.
- **Aggregate summaries:** JSON validation summaries (`data/twosides_validation.json`, `data/faers_*_validation.json`, `data/mimic_*`, `data/delta_calibration.json`) contain only aggregate statistics with small-cell suppression (`n < 11`) in compliance with the PhysioNet Credentialed Health Data Use Agreement.
- **Interaction templates:** `data/tdc_ddi_type_descriptions.json` stores the 86 generic interaction sentence templates (`#Drug1` / `#Drug2`) from TDC DrugBank DDI and shares the same TDC/DrugBank non-commercial attribution terms as `data/drugs_tdc.json`.
