# massive-pile-of-densities (Prototype)

A benchmark repository of hard, diverse Bayesian posteriors written in [Wren.jl](https://github.com/JuliaBayes/Wren.jl), with:

1. **Constrained-scale verification** (pre-bijector, no Jacobian) via log-density differences $\Delta \log p(\theta_k, \theta_0)$ against independent reference implementations.
2. **Companion plated DAGs** (`dag.json` + `dag.mmd`) extracted directly from Wren's probabilistic IR (`model.stmts`), including collapsed stochastic parent sets for factor-aware / PDMP / Gibbs samplers.
3. **Hard, diverse targets** beyond `posteriordb`'s Stan-friendly GLM bias (astronomy, conditioned SDEs / $h$-transforms, closed-universe procedural textures, etc.).

> **Status:** Early design prototype. Layout, schema, and model conventions are intentionally lightweight so we can iterate before locking them down.

## Repository Layout

```text
massive-pile-of-densities/
├── Project.toml               # Shared base Julia environment (Wren, Distributions, ForwardDiff, JSON)
├── src/
│   ├── DensityPile.jl         # Core library entrypoint
│   ├── dag.jl                 # Wren IR (`model.stmts`) -> plated DAG (JSON + Mermaid)
│   └── verify.jl              # Anti-slop verification harness
├── scripts/
│   ├── build_dags.jl          # Regenerate companion dag.json + dag.mmd for all models
│   ├── build_site.jl          # Build static Gallery + 2x2 Model Inspector into site/
│   └── verify_all.jl          # Run full verification suite (also executed in GitHub Actions CI)
├── web/                       # Static frontend assets (Gallery + 2x2 Inspector UI)
├── .github/workflows/
│   ├── ci.yml                 # CI: schema + constrained parity + AD finite-diff + DAG drift checks
│   └── pages.yml              # GitHub Pages deployment for the gallery
└── models/
    └── <model_id>/
        ├── model.jl           # `@wren` model + `build_model(data)` + `reference_logjoint(params, data)`
        ├── data.json          # Self-contained structured data (+ optional synthetic ground truth)
        ├── meta.json          # Taxonomy, pathologies, scaling knobs, citations, verification config
        ├── dag.json           # Auto-generated plated DAG & stochastic parent map
        ├── dag.mmd            # Auto-generated Mermaid diagram
        ├── viz.jl             # (Optional) per-model visualization payload for the gallery
        └── benchmarks.json    # (Optional) cached sampler benchmark summary (ESS, samples/s, ESS/s)
```

## Starter Prototype Models

| Model | Domain | Tier | Key Pathologies |
| :--- | :--- | :---: | :--- |
| `astro_radial_velocity` | Astronomy | 1 | Periodogram aliasing, periodic wrapping, eccentricity funnel, Newton-Raphson Kepler solver |
| `birthday_gp_fullrank` | Gaussian Processes | 1 | Full-rank $\mathcal{O}(N^3)$ Cholesky quasi-periodic GP, amplitude/lengthscale ridges |
| `eight_schools` | Hierarchical Meta-Analysis | 1 | Centered vs. non-centered small-$\tau$ funnel (exact pushforward verified) |
| `eyam_plague_pomp` | Epidemiology (POMP) | 2 | 1666 Eyam plague $(S, I, R)$ 3-category Multinomial: discrete chain-binomial (mixed/HMC-incompatible) + continuous stochastic-forcing |
| `neals_funnel` | Synthetic Geometry | 1 | Centered vs. non-centered 10D funnel (exact pushforward verified; no observations) |
| `obstacle_brownian_bridge` | Stochastic Processes (SDE / $h$-transform) | 2 | Topological bimodality around obstacle, $O(M/T)$ bridge precision stiffness |
| `texture_gabor_field` | Closed-Universe Texture Synthesis | 1 | $K!$ permutation symmetry, spatial-frequency corrugation, non-convex inverse rendering |

## Quick Start

```bash
# Regenerate companion DAGs from Wren IR
julia --project=. scripts/build_dags.jl

# Run the full anti-slop verification suite
julia --project=. scripts/verify_all.jl

# Build the Gallery + 2x2 Model Inspector site (open site/index.html locally)
julia --project=. scripts/build_site.jl        # reuses cached benchmarks.json
julia --project=. scripts/build_site.jl --bench # re-runs 4-sampler smoke benchmarks
```

## Verification Contract (Anti-Slop CI)

Every model under `models/<id>/` is checked automatically for:

1. **`meta_schema`**: required metadata fields, valid tier (`1|2|3`), support class, and citations.
2. **`prior_and_original_space`**: finite `logprior`, `loglikelihood`, and `logjoint` on seeded prior draws, plus exact round-trip consistency of `logjoint(model, parameters(res))`.
3. **`constrained_reference_parity`**: compares $\log p_{\text{wren}}(\theta_k) - \log p_{\text{wren}}(\theta_0)$ against an independent `reference_logjoint(params, data)` on the **constrained scale** (`OriginalSpace()`, no bijector / no Jacobian).
4. **`ad_gradient_fd_check`**: checks `ForwardDiff` gradients against central finite differences in **both** `UnconstrainedSpace()` (verifying Wren's bijectors + log-Jacobians) and `OriginalSpace()`.
5. **`companion_dag`**: verifies Wren IR extracts a valid DAG and that committed `dag.json` / `dag.mmd` have not drifted.
