# Hosted reviewer preview

Live at **https://pharmagnn.vercel.app** — a public, install-free copy of the
PharmaGNN client for reviewers. It serves the same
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

Fixtures (`web/demo/`) and `web/public/index.html` are build output, not tracked by
git. They need the gitignored checkpoints, so build them on a machine that has them:

```bash
.venv/bin/python tools/build_web_demo.py              # copy the client, export 380 pairs + renders
.venv/bin/python tools/build_web_demo.py --copy-html-only   # after editing api/mock_mobile_client.html
```

`api/mock_mobile_client.html` is the single source of truth for the UI; never edit
`web/public/index.html`, it is a verbatim copy and `tests/test_hosted_demo_parity.py`
fails when the two drift.

The fixtures live in `web/demo/`, outside the static root. Vercel ships that directory
into the function through `includeFiles`, so the replay set and the fusion-head weights
are reachable only through `/api/*`, never as static downloads.

## Verify before deploying

```bash
.venv/bin/python -m pytest -q tests/test_hosted_demo_parity.py tests/test_hosted_demo_multimodal.py
```

These compare each frozen fixture against a fresh `build_prediction()` call and the
pure-Python fusion head against `multimodal_predict()`. They skip, rather than fail, on
a clone without checkpoints.

Then check that the page still lays out, in a real browser:

```bash
make check-layout
```

This drives all four scenarios at 390, 768 and 1280 px and fails on any element that
overflows horizontally or any descendant rule that matches nothing. Check 1280 px in
particular: a reviewer opens the demo on a laptop, and that is the width where an
over-long SMILES string once pushed `body` itself 158 px into horizontal scroll while
the narrow layouts looked fine. Pair it with a 390 px pass, since the two widths break
in different ways.

To click through the bundle exactly as the deployment serves it:

```bash
.venv/bin/python tools/serve_web_demo.py        # http://127.0.0.1:8081
```

Static files come from `web/public/`, every `/api/*` call goes through
`web/api/index.py`, and `/demo/...` returns 404 the way it will in production.

## Deploy

```bash
cd web && npx vercel deploy --prod
```

`web/` is linked to the Vercel project `pharmagnn` under `kennyumns-projects`
(`web/.vercel/`, gitignored). A fresh machine needs `npx vercel login` first, which
asks for a device code and then a 6-digit code Vercel emails the account owner.

Project root is `web/`, output directory `public/`, one Python function at
`api/index.py`; `vercel.json` rewrites `/api/*` into it.
