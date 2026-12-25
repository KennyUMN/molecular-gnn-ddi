# Agent Instructions — PharmaGNN (`molecular-gnn-ddi`)

## 1. Active Scope: JMIR Publication Only

Coursework (IF542 UTS/UAS) is complete. All active work in this repository focuses exclusively on preparing, verifying, revising, and publishing the manuscript in `paper/jmir/` for *JMIR Bioinformatics and Biotechnology*, along with the code, experiment artifacts, figures, and regression tests that back the paper's claims.

## 2. Frozen Archive (`archive/`) — Do Not Edit

Everything under `archive/` is preserved for provenance only and is **frozen**:

- `archive/presentation/` — lecturer progress decks (`progress_pak_david/`), UTS/UAS slide decks, Canva slide scripts, study guides, and prototype demo videos
- `archive/uas_submission/` *(gitignored)* — IF542 coursework final submission bundle, peer-review evaluation docs, and UAS notebook
- `archive/progress_parts/` — IF542 coursework progress chapters (`01_`–`07_`) and PDF builders
- `archive/progress_deliverables/` & `archive/generators/` — earlier IF542 reports, slides, master notebook, and one-off generators
- `archive/legacy_papers/` — competing/superseded journal drafts (`csbj/`, `elsevier/`, `ieee/`, `scientific_reports/`, `draft_manuscript.md`, `PRESENTASI_PROGRESS_DEEP_LEARNING.md`, Q1 benchmark reports, legacy plots)
- `archive/deprecated_scripts/`, `archive/legacy_bundles/`, `archive/legacy_runs/`, `archive/scratch_probes/`, `archive/unrelated_ecg_project/`

**Rule for every agent:** Do **not** edit, fix, regenerate, audit, or sync numbers/test counts into any file under `archive/` unless the user explicitly asks to touch archived material. The test-count sweep (`tests/test_advertised_test_count.py`, `tools/sync_advertised_test_count.py`), retracted-claim scanner (`tools/scan_retracted_claims.py`), and dependency guard (`tests/test_declared_dependencies.py`) intentionally skip `archive/`.

## 3. JMIR Manuscript Workflow

Never hand-edit generated deliverables (`paper/jmir/PharmaGNN_JMIR_Bioinformatics_and_Biotechnology.{docx,pdf}` or anything under `paper/jmir/submission_package/`). Edit the source files and rebuild:

- **Macros & citations:** `paper/jmir/numbers.tex`, `paper/jmir/references.bib`
- **Manuscript & bundle builders:** `paper/jmir/build_jmir_docx.py`, `paper/jmir/build_jmir_submission.py`
- **Figures:** regenerate all four 300-DPI panels directly into `paper/jmir/`:
  ```bash
  .venv/bin/python scripts/generate_scientific_reports_figures.py
  ```
- **Submission bundle:** rebuild the DOCX, PDF proof, flattened RGB figures, cover letter, and `SUBMISSION_FORM.md`, then verify freshness:
  ```bash
  make submission
  ```
- **Test-suite count sync:** whenever you add or remove tests, update advertised counts across active docs (`README.md`, `README.en.md`, `paper/jmir/numbers.tex`) and rebuild the JMIR bundle:
  ```bash
  .venv/bin/python tools/sync_advertised_test_count.py
  make submission
  ```

## 4. Verify

- **Full verification gate:** `make check` (runs `.venv/bin/python -m pytest -q`)
- **JMIR upload bundle check:** `make submission`

## 5. Provenance & Repo Guardrails

- **RDKit scaffold provenance:** Scaffold splits and numbers are pinned to RDKit `2023.09.6` (`tests/test_environment_macros_match_runtime.py`, `tests/test_scaffold_same_split_comparison_is_live.py`).
- **No laptop-CPU parity runs:** Do not run GNN head-to-head parity arms on the local CPU; hardware parity uses the Kaggle Tesla T4 kernel (`kaggle/accel_parity/`).
- **README parity & audit citations:** Keep claim-like numbers identical between `README.md` and `README.en.md` (`tests/test_readme_translations_agree.py`), and keep `AUDIT_REPORT.md` §12 line citations aligned (`tests/test_priority_items_are_not_stale.py`).
