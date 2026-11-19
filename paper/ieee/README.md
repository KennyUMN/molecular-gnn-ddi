# PharmaGNN — IEEE conference draft (`paper/ieee/`)

LaTeX source for the IEEE two-column conference paper. Target venue: a
Scopus-indexed IEEE conference (ICACSIS, ICITEE, IEEE CONMEDIA), 6–8 pages.
This draft is the base that will later be expanded into the undergraduate
thesis at Universitas Multimedia Nusantara.

## Files

| File | Purpose |
| :--- | :--- |
| `main.tex` | The manuscript. `\documentclass[conference]{IEEEtran}`. Contains **no** hard-coded result numbers. |
| `numbers.tex` | Every numeric result, as a macro. Grouped by source file. |
| `references.bib` | BibTeX. Only entries checked against the real record; uncertain fields (DOIs, page ranges) are omitted rather than guessed. |

Figures are reused from the parent directory via relative paths
(`../empirical_training_curves.png`, `../split_generalization_comparison.png`,
`../scaffold_leakage_diagram.png`), so keep this folder inside `paper/`.

## All numbers are provisional

**The results in this draft are not final.** The entity-split figures now come
from the five-seed retraining sweep of 19 November 2026
(`runs_kaggle/seed_variance.json`; seeds 42-46 for cold start and scaffold,
42/43/44 for random), and the MIMIC-IV calibration is still crude.

The three-seed macros from the earlier sweep are kept in `numbers.tex` under a
`...Three` suffix rather than deleted, because the three-versus-five comparison
is itself a result: the cold-start spread halved (its n=3 estimate was dominated
by one outlying seed) while the scaffold spread widened 1.7x, so neither
published standard deviation survived the larger sweep.

Every result number lives in `numbers.tex` as a `\newcommand`, for example:

```latex
\newcommand{\aurocColdStart}{0.7590}
```

To update a result, **edit `numbers.tex` only**. Never type a number into
`main.tex` — that is what makes a re-run a one-file change instead of a
proofread of the whole paper. Each macro group carries a comment naming the
artefact it was read from (`runs_kaggle/*/summary.json`,
`runs_kaggle/eval_metrics.json`, `runs_kaggle/onnx_latency.json`,
`runs_kaggle/baseline_ecfp4_xgb.json`, `data/eda_stats.json`,
`data/delta_calibration.json`).

Search `main.tex` for `% TODO cek:` — those mark places where the project
documentation and the code/JSON disagree. The text follows the code, and the
comment says what the docs claim instead.

## Compiling

### Overleaf (easiest)

1. Zip this folder together with the three `.png` files it references, or
   upload the whole `paper/` directory so the `../*.png` paths resolve.
2. Set the main document to `main.tex` and the compiler to pdfLaTeX.
3. `IEEEtran.cls` ships with Overleaf, so nothing else is needed.

### Local

```bash
cd paper/ieee
latexmk -pdf main.tex          # runs pdflatex/bibtex/pdflatex as needed
latexmk -c                     # clean aux files
```

With Tectonic instead of a full TeX Live install:

```bash
cd paper/ieee
tectonic -X compile main.tex
```

On macOS without a TeX distribution: `brew install --cask mactex-no-gui`
(large) or `brew install tectonic` (small).

### Build status

The committed `main.pdf` was rebuilt on 19 November 2026 with Tectonic:

```
tectonic -X compile main.tex
```

That build is clean: **8 pages**, all BibTeX entries resolved, no undefined
citation or reference, no `??` in the rendered text, no overfull lines. A few
underfull (loosely spaced) lines remain, which is normal for a justified
two-column layout.

Page count moved 7 to 8 when the five-seed sweep and the symmetric Welch
comparison against the fingerprint control were written in. The venue target is
6-8 pages, so this is at the limit: check it before submission, and trim the
seed-variance discussion first if a cut is needed.

Tectonic is still the reliable path here. `pdflatex` is now installed via
BasicTeX, but BasicTeX ships no `IEEEtran.cls` (`kpsewhich IEEEtran.cls` finds
nothing) and adding it needs `sudo tlmgr install ieeetran`; Tectonic fetches
what it needs on its own and requires no privileges.

Two notes if you recompile on Overleaf with pdfLaTeX instead: the
`inputenc` warning Tectonic prints disappears, and line breaks may shift
slightly, so re-check the page count before submission.
