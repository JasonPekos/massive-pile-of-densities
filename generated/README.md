# `generated/` — Machine- & CI-Derived Artifacts

> **Do not edit files in this directory by hand.** Everything under `generated/` is derived automatically from `models/` and `samplers/` and is marked `linguist-generated=true` in [`.gitattributes`](../.gitattributes) so GitHub collapses diffs in PRs.

## Contents

| Subdirectory | Produced By | Purpose |
| :--- | :--- | :--- |
| `generated/dags/` | `julia --project=. scripts/build_dags.jl` | Canonical plated DAG JSON (`dag.json`) and Mermaid (`dag.mmd`) extracted directly from Wren's IR (`model.stmts`). Checked for zero drift in CI (`scripts/verify_all.jl`). |
| `generated/benchmarks/` | `julia --project=. scripts/run_sampler.jl <sampler>` or `julia --project=. scripts/build_site.jl --bench` | Cached per-variant sampler benchmark summaries (ESS, samples/s, ESS/s, evaluations) consumed by the static gallery site. |

## Where Authored Files Live

- **User-authored source:** `models/<id>/` (`model.jl`, `data.json`, `meta.json`) and `samplers/<id>/` (`sampler.jl`, `meta.json`).
- **LLM-authored, CI-verified presentation:** `pretty_dag.json` (carries `"provenance": "llm_ir_verified"`, mathematically proven equivalent to Wren's IR in CI) and optional `viz.jl`.
