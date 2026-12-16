# Wren.jl Upstream Issues & Quirks Log

Concrete issues, edge cases, and UX paper cuts encountered while building `massive-pile-of-densities` on **Wren `v0.2.2` / WrenCore `v0.2.8` / WrenDists** (Julia `1.13.4`). Every item below has a verified reproducer and a link to our current workaround.

---

## 1. `WrenDists`: `rand(::Binomial)` returns `Float64`, but `Binomial(n, p)` requires `n::Integer`

* **Severity:** Bug / breaks discrete compartmental POMPs
* **Upstream pointer:** `WrenDists/src/univariate/binomial.jl:11` (`Binomial(::N, ::P) where {N<:Integer, P<:Number}`)
* **Observed:** Sampling from `Binomial` (and `Multinomial`) returns `Float64` (presumably for Reactant/XLA float-array compatibility). In a chain-binomial / Markov POMP where a sampled transition count updates the remaining population `S = S - dSI[k]`, `S` promotes to `Float64` on iteration 2 and `Binomial(S, p_si)` throws:
  ```text
  MethodError: no method matching Binomial(::Float64, ::Float64)
  ```
* **Minimal repro:**
  ```julia
  @wren function chain_binom()
      S = 100
      for k in 1:2
          d ~ Binomial(S, 0.2)
          S = S - d  # S becomes Float64 after k=1 -> crashes at k=2
      end
  end
  simulate(chain_binom())
  ```
* **Expected:** Either `rand(::Binomial)` returns `Int` (outside Reactant), or `Binomial(n, p)` accepts integer-valued `Real` / `Float64` (checking `isinteger(n)` in `insupport`).
* **Our workaround:** `n_si = round(Int, dSI[k])` in `models/eyam_plague_pomp/variants/discrete_chain_binomial/model.jl`.

---

## 2. `WrenCore`: Sequential indexed `~` loops + `ForwardDiff` force a `PartialArray` split

* **Severity:** UX / AD friction for all Markov chains, SSMs, SDE bridges, and AR models
* **Observed:** Preallocating `x = Vector{Float64}(undef, M)` before `for k in 1:M; x[k] ~ Normal(x_prev, σ); end` fails under `ForwardDiff` (`MethodError: no method matching Float64(::ForwardDiff.Dual)`). Splitting out `x1 ~ Normal(...)` and allocating `x = Vector{typeof(x1)}(undef, M); x[1] = x1` restores AD type stability, **but** leaves `x[1]` unset inside Wren's `VarNamedTuple` (`VarNames.PartialArray` with `mask = [false, true, ..., true]`). Accessing `params[@vn(x)]` then throws:
  ```text
  ArgumentError: Cannot extract data from PartialArray because some elements are not set.
  ```
* **Expected:** Idiomatic sequential array construction (e.g., an AD-element-type helper like `Wren.eltype` / `@chain` / auto-allocated sequential `x[k] ~ ...` buffers) so `for k in 1:M; x[k] ~ ...; end` works out of the box with ForwardDiff/Enzyme and produces a dense `Vector` in `VarNamedTuple`.
* **Our workaround:** Sample `x1` separately and index elementwise via `params[@vn(x[k])]` in `models/eyam_plague_pomp/variants/stochastic_forcing/model.jl`.

---

## 3. `WrenCore`: Out-of-support `Sample` (`-Inf` log-prior) still runs downstream statements into `DomainError`

* **Severity:** Subtle sampler pitfall (especially for constrained-space / discrete MH)
* **Observed:** When evaluating `logjoint(model, params)` on a proposed discrete state that violates an earlier `Binomial(S, p)` support bound (`dSI[k] > S`), Wren accumulates `-Inf` into `LogPriorAccumulator` **and continues executing** the rest of the loop body. Downstream state `S = S - n_si` goes negative, causing `Multinomial(N, probs)` to throw `DomainError` inside `xlogy(x, p)` instead of cleanly returning `-Inf`.
* **Expected:** Either document that model authors must guard downstream math against out-of-support values, or provide an opt-in early-exit / short-circuit path (outside Reactant) when `logprior == -Inf`.
* **Our workaround:** Clamp `max(S, 0)` when building `probs` in `models/eyam_plague_pomp/variants/discrete_chain_binomial/model.jl` and catch `DomainError` as `-Inf` in `src/bench.jl`.

---

## 4. `WrenCore.Expressions`: `get_top_level_symbol` missing method for `WrenExpr`

* **Severity:** IR tooling friction
* **Upstream pointer:** `WrenCore/src/model/expr.jl:5-14`
* **Observed:** `WrenCore.Expressions.get_top_level_symbol` only dispatches on `Symbol` and `Expr`, not `WrenCore.Expressions.WrenExpr`. Any external IR analysis pass (like our DAG extractor or future graph rewriters) walking `model.stmts` hits a `MethodError` on `WrenExpr` LHS expressions (e.g. `x[k] = ...`).
* **Fix:** Widen signature from `expr::Expr` to `expr::Union{Expr,WrenExpr}` in `WrenCore/src/model/expr.jl`.
* **Our workaround:** Use `Sample.lhs_top_level_symbol` and convert deterministic assignments’ left-hand sides to `Expr` in `src/dag.jl`.

---

## 5. `WrenCore`: `@wren` assumes `mod.eval` exists during macro expansion

* **Severity:** Minor (affects dynamic model loaders / test harnesses)
* **Upstream pointer:** `WrenCore/src/model/model.jl:481`
* **Observed:** Dynamically `Base.include`-ing a `@wren` file into `Module(:isolated)` fails with `UndefVarError: eval not defined in Main.isolated` because `Module(:name)` does not define `eval` unless created via `@eval module ... end`.
* **Fix:** Use `Core.eval(mod, ...)` instead of `mod.eval(...)` inside `_wren` (if appropriate), or document the requirement.
* **Our workaround:** Create isolated modules via `Core.eval(DensityPile, :(module $sym end))` in `src/verify.jl`.

---

## 6. `Wren` / `FlexiChains`: `Wren.ess(chn)` warns on `Extra(:return_value)` for models returning `NamedTuple`

* **Severity:** UX noise
* **Observed:** Calling `Wren.ess(chn)` on any model with a `return (a=a, b=b)` statement (including Wren's own README Eight Schools pattern) prints:
  ```text
  Warning: skipping key `Extra(:return_value)` as no summary function could be applied to it
  ```
* **Expected:** `Wren.ess` (and other chain summary helpers) should silently skip non-numeric `Extra(:return_value)` keys or filter to parameter keys by default.

---

## 7. Small Ergonomics / API Consistency Paper Cuts

* **`WrenDists.HalfNormal(σ)`:** Only `HalfNormal()` (0 args) and `HalfNormal(μ, σ)` (2 args) exist; a 1-arg `HalfNormal(σ)` convenience constructor (`HalfNormal(0, σ)`) would match `Distributions.jl` / Stan / PyMC ergonomics (same for `HalfCauchy(σ)` and `HalfTDist(ν, σ)`).
* **Dead/stale `WrenCore/src/interface.jl`:** `interface.jl` defines `simulate(latents, model)` / `return_value(latents, model)` while the active `evaluate.jl` uses `(model, latents)`. Removing or reconciling the unused file avoids confusion when reading `WrenCore` source.
* **Public IR traversal docs:** `model.stmts` (`WrenCore.Expressions`) is already super clean and hackable for DAG extraction and graph rewrites—documenting a small stable public IR inspection API would make downstream tools (DAGs, factor splitters, rewrite passes) much less fragile across `0.2.x` releases.

---

## 8. `WrenCore` / `RuntimeGeneratedFunctions`: Array comprehensions inside `@wren` emit `:new_opaque_closure` and break BOTH Mooncake and Enzyme

* **Severity:** High / AD-breaking footgun
* **Observed:** Writing a standard Julia comprehension `[f(t[i], θ) for i in 1:N]` inside a `@wren` model body works under `AutoForwardDiff()`, but because `RuntimeGeneratedFunctions.jl` lowers anonymous closures (`Base.Generator`) inside generated functions to `Expr(:new_opaque_closure, ...)`, **both** `AutoMooncake()` (`Unrecognised expression $(Expr(:new_opaque_closure, ...))`) and `AutoEnzyme()` (`jl_call calling convention not implemented in aug_forward for @jl_new_opaque_closure_jlcall`) fail at AD compile time.
* **Minimal repro:**
  ```julia
  @wren function m(x)
      a ~ Normal(0.0, 1.0)
      mu = [a * x[i] for i in 1:length(x)]
      @batch for i in 1:length(x)
          @observe x[i] ~ Normal(mu[i], 1.0)
      end
  end
  Wren.test_ad(m([1.0, 2.0]), AutoMooncake()) # MooncakeRuleCompilationError
  Wren.test_ad(m([1.0, 2.0]), AutoEnzyme())   # EnzymeRuntimeException
  ```
* **Expected:** Either warn/lint on comprehensions/closures in `@wren`, rewrite simple comprehensions in `@wren`'s IR lowering pass, or document broadcast / helper functions as required for Mooncake & Enzyme compatibility.
* **Our workaround:** Replaced `[... for i in 1:N]` with broadcasting (`_kepler_rv.(t, ...)`, `sqrt.(rv_err .^ 2 .+ sigma_jit^2)`) in `models/astro_radial_velocity/model.jl`, after which both Mooncake and Enzyme pass cleanly.
