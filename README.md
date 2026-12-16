# massive-pile-of-densities (Prototype)

Currently a bit of a slop-pile, but the idea is the construct a benchmark repository of hard, diverse Bayesian posteriors written in [Wren.jl](https://github.com/JuliaBayes/Wren.jl), with:

1. **Some attempt at externally verifiable, model-agnostic CI**: As an example, multi-backend AD cross-checks (`ForwardDiff` vs. central FD, `Mooncake`, and `Enzyme`), checking pushforwards for different parameterizations of the same model, and checking equivalence between the implied inverse and forward processes. 

2. **Companion plated DAGs** extracted directly from Wren's probabilistic IR (`model.stmts`), paired with IR-verified DAGs (`dag.json`) and collapsed stochastic parent sets for structure-aware / Gibbs / PDMP samplers.

3. **3-level sampler plugin interface** (`L0` prior-only, `L1` `LogDensityProblems` black-box, `L2` Wren IR & DAG-aware), with some attempt to catch issues here in CI, as well.

4. **Hard, diverse targets** beyond `posteriordb`'s Stan-friendly GLM bias (astronomy, conditioned SDEs / $h$-transforms, closed-universe procedural textures, GP decomposition families, discrete-state POMPs).

> **Status:** Early design prototype. Layout, schema, and model conventions are intentionally lightweight so we can iterate before locking them down.

## Provenance & File Ownership

Every file in the repository falls into one of three clear ownership buckets so human reviewers on GitHub can distinguish authored model definitions from LLM presentation layers and CI-computed outputs:

| Ownership | Location / Files | Who Edits It | CI Guarantee |
| :--- | :--- | :--- | :--- |
| **User-authored** | `models/<id>/{model.jl, data.json, meta.json}` (and `variants/<v>/model.jl`), `samplers/<id>/{sampler.jl, meta.json}` | Model / sampler author | Schema, multi-backend AD (`ForwardDiff`/FD/`Mooncake`/`Enzyme`), pushforward equivalence, Barker joint calibration, sampler correctness |
| **LLM-authored (CI-verified)** | `models/<id>/[variants/<v>/]dag.json` (`"provenance": "llm_ir_verified"`), optional `viz.jl` | LLM or human (presentation only) | `dag.json` is mathematically proven equivalent to Wren IR ($\text{Pa}_{\text{layout}} = \text{Pa}_{\text{IR}}$, exact node kinds & plates) |
| **Machine / CI-derived** | `generated/ir/**`, `generated/benchmarks/**` (plus gitignored `site/`) | Scripts / GitHub Actions only (never hand-edited; collapsed in GitHub PRs via `.gitattributes`) | Zero-drift check against live Wren IR extraction |

## Repository Layout

```text
massive-pile-of-densities/
├── Project.toml                   # Shared Julia env (Wren, ForwardDiff, Mooncake, Enzyme, OrdinaryDiffEqTsit5, SciMLSensitivity, SimpleNonlinearSolve)
├── .gitattributes                 # Marks generated/** as linguist-generated=true for clean GitHub diffs
├── src/
│   ├── DensityPile.jl             # Core library entrypoint
│   ├── dag.jl                     # Wren IR (`model.stmts`) -> plated DAG (JSON + Mermaid)
│   ├── dag_layout.jl              # Mathematical equivalence proof for LLM-authored dag.json
│   ├── target.jl                  # L0 / L1 (`CountingLogDensity`) / L2 (`WrenTarget`) sampler API
│   ├── sampler_registry.jl        # Sampler plugin loader & anti-slop correctness suite
│   ├── bench.jl                   # Multi-sampler benchmarking runner
│   ├── models.jl                  # Load problems and variant presets
│   ├── calibration.jl             # Compare simulated draws with density ratios
│   └── verify.jl                  # Model tests
├── scripts/
│   ├── build_ir.jl                # Regenerate generated/ir/** from Wren IR
│   ├── verify_all.jl              # Run full model verification suite (CI)
│   ├── verify_samplers.jl         # Run sampler plugin correctness suite (CI)
│   ├── run_sampler.jl             # Incrementally benchmark one sampler into generated/benchmarks/
│   └── build_site.jl              # Build static Gallery + 2x2 Model Inspector into site/
├── models/                        # USER-AUTHORED (+ LLM-authored dag.json / viz.jl)
│   └── <problem_id>/
│       ├── meta.json              # Taxonomy, pathologies, variants/presets, citations, verification config
│       ├── data.json              # Self-contained structured data (+ optional synthetic ground truth)
│       ├── model.jl               # Flat model (`@wren` + `build_model`)
│       ├── dag.json               # [LLM-authored, CI-verified] Bishop-style DAG (`provenance: "llm_ir_verified"`)
│       ├── viz.jl                 # [Optional, LLM/user] Per-model visualization payload for the gallery
│       └── variants/<v>/          # Multi-variant problems (e.g. centered/noncentered, GP factorizations, POMP states)
│           ├── model.jl
│           └── dag.json
├── samplers/                      # USER-AUTHORED sampler plugins (L0 / L1 / L2)
│   └── <sampler_id>/
│       ├── meta.json              # Level, requirements (gradient/differentiable/discrete), citation
│       └── sampler.jl             # `run_sampler(target; n_samples, n_warmup, seed, ...)`
├── generated/                     # MACHINE / CI-DERIVED ONLY (do not edit by hand)
│   ├── ir/                        # Auto-generated ir.json + ir.mmd mirroring models/
│   └── benchmarks/                # Cached per-variant sampler benchmark summaries
├── web/                           # Static frontend assets (Gallery + 2x2 Inspector UI)
└── .github/workflows/
    ├── ci.yml                     # CI: verify_all.jl + verify_samplers.jl
    └── pages.yml                  # GitHub Pages deployment for the gallery
```

## Starter Prototype Problems (7 Problems / 14 Variants)

| Problem | Domain | Tier | Key Pathologies |
| :--- | :--- | :---: | :--- |
| `astro_radial_velocity` | Astronomy | 1 | Periodogram aliasing, periodic wrapping, eccentricity funnel, Newton-Raphson Kepler solver |
| `birthday_gp` | Gaussian Processes | 1 | Full-rank $\mathcal{O}(N^3)$ quasi-periodic GP: `marginal`, `function_space`, `weight_space` (`chol`, `in_sample_orth`, `nystrom_orth`) |
| `eight_schools` | Hierarchical Meta-Analysis | 1 | Centered vs. non-centered small-$\tau$ funnel (exact pushforward verified) |
| `eyam_plague_pomp` | Epidemiology (POMP) | 2 | 1666 Eyam plague $(S, I, R)$ 3-category Multinomial: discrete chain-binomial (mixed/HMC-incompatible) + continuous stochastic-forcing |
| `neals_funnel` | Synthetic Geometry | 1 | Centered vs. non-centered 10D funnel (exact pushforward verified; no observations) |
| `obstacle_brownian_bridge` | Stochastic Processes (SDE / $h$-transform) | 2 | Topological bimodality around obstacle, $O(M/T)$ bridge precision stiffness |
| `texture_gabor_field` | Closed-Universe Texture Synthesis | 1 | $K!$ permutation symmetry, spatial-frequency corrugation, non-convex inverse rendering |

## Quick Start

```bash
# Regenerate derived IR graphs into generated/ir/ from Wren IR
julia --project=. scripts/build_ir.jl

# Run the full model verification suite (14/14 variants; includes ForwardDiff, Mooncake, Enzyme & Barker calibration)
julia --project=. scripts/verify_all.jl
julia --project=. scripts/verify_all.jl --fast  # quick local pass skipping Mooncake/Enzyme compilation

# Run the sampler plugin correctness suite (L0 / L1 / L2)
julia --project=. scripts/verify_samplers.jl

# Incrementally benchmark a single sampler plugin into generated/benchmarks/
julia --project=. scripts/run_sampler.jl dag_block_gibbs

# Build the Gallery + 2x2 Model Inspector site (open site/index.html locally)
julia --project=. scripts/build_site.jl         # reuses cached generated/benchmarks/
julia --project=. scripts/build_site.jl --bench # re-runs sampler smoke benchmarks
```

## Model verification

`scripts/verify_all.jl` runs a Julia test set for each variant. No posterior samples are needed.

- Replay prior draws through `logjoint` in the original parameter space. For exact reparameterizations, compare with the reference density including the log Jacobian.
- For differentiable models, compare ForwardDiff with central differences in both parameter spaces. The full run also checks Mooncake and Enzyme against ForwardDiff.
- Simulate $(\theta,y)$, condition on the simulated $y$, and check that the log joint is unchanged.
- Compare the model's metadata and DAG with its declared observations, saved IR and optional layout. Run `scripts/build_ir.jl` to refresh the IR after a model change.

The Barker check asks whether the simulator and density agree. Perturb one latent coordinate symmetrically, holding $y$ fixed. If $r = \sigma(\ell(\theta',y) - \ell(\theta,y))$, the two possible orderings of the pair have probabilities $1-r$ and $r$. Hence $\mathbb{E}[r(1-2r)] = 0$. We check this within four estimated standard errors over 400 draws and require overlap between draws and proposals.

This assumes the model can simulate its joint distribution. A mistake shared by simulation and scoring can pass every check.
