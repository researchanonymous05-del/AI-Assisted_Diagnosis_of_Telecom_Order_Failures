# Supplementary material: AI-Assisted Diagnosis of Telecom Order Failures Using Hybrid Search and Dependency-Aware Evidence Retrieval

Anonymized for review. This repository holds the design, generator, runner, figure script, per-case results and environment record for the measured experiment reported in the paper (see "Data and Code Availability").

`Supplementary_Material.pdf` is the supplementary document for the paper: full design, tuning grid, all results with CIs, per-round tests, breakdowns, a worked case and the figures, all generated from the data files below.

## Contents

| Path | What it is |
|---|---|
| `experiments/tod_measured_v2/design.json` | Full experiment design (cases, vocabularies, arms, tuning grid, metrics, statistics), written before any run |
| `experiments/tod_measured_v2/generate.py` | Deterministic case and history generator; ground truth = (origin component, category) |
| `experiments/tod_measured_v2/run.py` | `python run.py dev` tunes on dev seeds 11/12/13; `python run.py test` runs test seeds once |
| `experiments/tod_measured_v2/make_figures.py` | Regenerates the result figures from `data/summary.json` into `figures/` |
| `experiments/tod_measured_v2/data/manifest.json` | SHA-256 of design, generator and runner, and the selected parameters, recorded before the test run |
| `experiments/tod_measured_v2/data/cases.jsonl` | Every test case |
| `experiments/tod_measured_v2/data/results_cases.jsonl` | Every arm's prediction per case |
| `experiments/tod_measured_v2/data/summary.json` | Pooled and per-round metrics with bootstrap CIs, McNemar/Holm tests, breakdowns |
| `experiments/tod_measured_v2/data/dev_grid.json`, `selected_params.json` | Dev-set tuning grid and the selected parameters |
| `experiments/tod_measured_v2/data/environment.json` | Software versions used for the run |

## Verify the pre-registered hashes

`design.json`, `generate.py` and `run.py` are byte-identical to the files hashed before the test run.

```bash
cd experiments/tod_measured_v2
shasum -a 256 design.json generate.py run.py   # or: sha256sum
cat data/manifest.json
```

The three hashes must equal `design_sha256`, `generator_sha256` and `runner_sha256`. Some identifiers in these files (e.g. a source path in `design.json`) were left unchanged so the hashes still verify. Only `README.md`, `make_figures.py` (figure output path) and `environment.json` (host OS string removed) differ from the original run folder.

## Reproduce

Requirements: Docker, Python 3.12, and the packages in `requirements.txt`.

```bash
pip install -r requirements.txt
# run.py sets HF_HUB_OFFLINE=1; download the embedding model once first:
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

cd experiments/tod_measured_v2
python run.py dev            # optional: re-runs dev tuning
python run.py test --force   # starts a throwaway Typesense 30.2 container on port 8132, runs all arms
python make_figures.py       # writes figures/
```

`run.py` starts and removes its own Typesense container (`typesense/typesense:30.2`) and uses no external model API. Note that rerunning `test` overwrites the files in `data/`.
