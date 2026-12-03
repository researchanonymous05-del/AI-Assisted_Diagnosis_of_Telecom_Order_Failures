# tod_measured_v2: measured experiment for the telecom order diagnosis paper (v2)

Replaces the v1 paper's assigned correctness flags, modeled review minutes and assumed coverage
with values computed from running each retrieval arm on generated cases.

## Files
- `design.json`: full experiment design (cases, vocabularies, arms, tuning grid, metrics, statistics). Written before any run.
- `generate.py`: deterministic case and history generator; ground truth = (origin component, category).
- `run.py`: `python run.py dev` tunes DEP on dev seeds 11/12/13; `python run.py test` runs test seeds 101–505 once.
- `data/manifest.json`: sha256 of design, generator and runner, and the selected parameters, written before the test run.
- `data/cases.jsonl`, `data/results_cases.jsonl`: every test case and every arm's prediction.
- `data/summary.json`: pooled and Round-1 metrics with bootstrap CIs, McNemar/Holm, breakdowns.

## Stack
Typesense 30.2 (throwaway container, port 8132) stores all-MiniLM-L6-v2 vectors (exact search via
flat_search_cutoff). BM25 runs in-process because Typesense text match drops tokens on long
queries (checked before the design was written). Hybrid fusion uses the search platform's production RRF constants
(k=60, 0.7 lexical / 0.3 semantic) unchanged.

## Run log
1. design.json written; generator smoke-tested on dev seed 11.
2. `run.py dev`: selected lambda=0.5, gamma_off=0.6, beta_t=1.0 (dev joint acc 64.6%).
3. One debugging pass of all arms on dev seed 11 (no code or parameter changes followed).
4. `run.py test`: single run on test seeds; hashes in data/manifest.json.

## Known design choices that affect results
- DEP orders documents by predicted-component rank, then fused score. This lowers its
  coverage@10 and raises records-to-first-support relative to HYB.
- The Eq. 2 grid did not include lambda=0; the DEP_noProp ablation reports that setting.
- Review time in minutes is not measured.
