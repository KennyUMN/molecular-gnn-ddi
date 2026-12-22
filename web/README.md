# Hosted reviewer preview

A public, install-free copy of the PharmaGNN client for reviewers. It serves the same
single-file UI as `python api/app.py`, but its backend is a stdlib-only serverless
function that replays predictions frozen from this repository's benchmarked checkpoints.

## What it serves

| | Local API (`python api/app.py`) | Hosted preview |
| --- | --- | --- |
| Catalog | 1,726 drugs (DrugBank + TDC) | the 20 curated drugs, 380 ordered pairs |
| Custom SMILES | yes | no, the featuriser needs RDKit and PyTorch |
| Patient context (MIMIC-IV fusion) | yes | yes, ported to pure Python (parity gate 1e-6) |
| Atom attribution, mechanism head, regimen screen | yes | yes, from the frozen fixtures |

The client asks `GET /api/capabilities` which deployment it is talking to and hides
every control the deployment cannot answer, so a reviewer never meets a dead button.
Torch alone is 562 MB against Vercel's 250 MB function budget, which is why the hosted
backend replays fixtures instead of running the model.

## Build

Fixtures and `public/index.html` are build output, not tracked by git. They need the
gitignored checkpoints, so build them on a machine that has them:

```bash
.venv/bin/python tools/build_web_demo.py              # copy the client, export 380 pairs + renders
.venv/bin/python tools/build_web_demo.py --copy-html-only   # after editing api/mock_mobile_client.html
```

`api/mock_mobile_client.html` is the single source of truth for the UI; never edit
`web/public/index.html`, it is a verbatim copy and `tests/test_hosted_demo_parity.py`
fails when the two drift.

## Verify before deploying

```bash
.venv/bin/python -m pytest -q tests/test_hosted_demo_parity.py tests/test_hosted_demo_multimodal.py
```

These compare each frozen fixture against a fresh `build_prediction()` call and the
pure-Python fusion head against `multimodal_predict()`. They skip, rather than fail, on
a clone without checkpoints.

## Deploy

```bash
cd web && npx vercel deploy --prod
```

Project root is `web/`, output directory `public/`, one Python function at
`api/index.py`; `vercel.json` rewrites `/api/*` into it.
