# Anti-slop verification harness for Massive Pile of Densities
#
# Supports BOTH:
#   - Flat single-variant models: `models/<id>/model.jl`
#   - Multi-variant problems:     `models/<problem_id>/meta.json` with a `variants`
#     registry pointing to `variants/<variant_dir>/model.jl` + optional `config` presets.
#
# Guarantees checked in CI (all externally verifiable, zero duplicated model code):
#   1. Metadata schema + suite tags (`core`, `battery:*`).
#   2. Prior simulation + `OriginalSpace()` log-joint round-trip.
#   3. Exact pushforward equivalence for `exact_reparameterization` variant pairs:
#      log p_variant(z) == log p_ref(T(z)) + log|det J_T(z)|.
#   4. Multi-backend AD correctness:
#      - ForwardDiff vs. central finite differences (UnconstrainedSpace & OriginalSpace)
#      - Mooncake reverse-mode vs. ForwardDiff (`Wren.test_ad`)
#      - Enzyme LLVM reverse-mode vs. ForwardDiff (`Wren.test_ad`)
#   5. Exact 2-point Barker joint-calibration test (`joint_barker_calibration`):
#      simulates (θ, y) ~ p(θ, y) via `decondition(model)`, applies a symmetric
#      perturbation θ' ~ q(·|θ), and tests exact Bayes calibration of
#      r = σ(ℓ(θ', y) - ℓ(θ, y)) via E[r(1 - 2r)] = 0 (zero burn-in, i.i.d. trials).
#   6. Wren IR companion DAG extraction, drift check (`generated/dags/`), and
#      `pretty_dag.json` IR equivalence proof.

const REQUIRED_META_KEYS = (
    "id",
    "name",
    "domain",
    "tier",
    "support",
    "differentiable",
    "pathologies",
    "sources",
    "verification",
)

const VALID_TIERS = (1, 2, 3)
const VALID_SUPPORTS = ("continuous", "discrete", "mixed", "dynamic")
const VALID_RELATIONS = (
    "canonical",
    "exact_reparameterization",
    "marginalized",
    "approximation",
    "discretization",
)

struct ModelEntry
    id::String                      # Globally unique ID, e.g. "astro_radial_velocity" or "eight_schools/noncentered"
    problem_id::String              # Top-level problem folder name
    variant_id::String              # "default" for single-variant, else variant["id"]
    variant_label::String           # Human label for UI variant switcher
    relation::String                # canonical | exact_reparameterization | marginalized | approximation | discretization
    reference_variant::Union{Nothing,String}
    suites::Vector{String}          # e.g. ["core"], ["battery:gp_decomps"]
    problem_dir::String             # models/<problem_id>
    variant_dir::String             # directory holding model.jl and optional pretty_dag.json
    meta::Dict{String,Any}          # merged problem + variant metadata
    problem_meta::Dict{String,Any}  # raw problem-level meta.json
    config::Dict{String,Any}        # variant-specific config dict passed to build_model
    data::Dict{String,Any}
    mod::Module
    model::Model
end

struct VerificationReport
    id::String
    problem_id::String
    variant_id::String
    suites::Vector{String}
    passed::Bool
    dimension::Int
    checks::Vector{Pair{String,Bool}}
    messages::Vector{String}
end

"""
    discover_problems(repo_root::AbstractString) -> Vector{String}

Return sorted paths to all problem directories under `<repo_root>/models/`.
A problem directory contains `meta.json` and either `model.jl` (single-variant)
or a `variants/` subdirectory (multi-variant).
"""
function discover_problems(repo_root::AbstractString)
    models_root = joinpath(repo_root, "models")
    isdir(models_root) || error("Models directory not found: $models_root")
    dirs = String[]
    for name in sort(readdir(models_root))
        p = joinpath(models_root, name)
        if isdir(p) && isfile(joinpath(p, "meta.json")) &&
           (isfile(joinpath(p, "model.jl")) || isdir(joinpath(p, "variants")))
            push!(dirs, p)
        end
    end
    return dirs
end

# Backwards-compatible alias
discover_models(repo_root::AbstractString) = discover_problems(repo_root)

function _call_build_model(mod::Module, data::AbstractDict, config::AbstractDict)
    Base.invokelatest(isdefined, mod, :build_model) || error("model.jl must define `build_model`")
    build_fn = Base.invokelatest(getfield, mod, :build_model)
    if Base.invokelatest(hasmethod, build_fn, Tuple{AbstractDict,AbstractDict})
        return Base.invokelatest(build_fn, data, config)
    else
        return Base.invokelatest(build_fn, data)
    end
end

function _load_isolated_module(code_path::AbstractString, tag::AbstractString)
    mod_sym = gensym(Symbol("Model_", replace(tag, r"[^A-Za-z0-9_]" => "_")))
    mod = Core.eval(DensityPile, :(module $(mod_sym) end))
    Base.include(mod, code_path)
    return mod
end

"""
    load_problem_entries(problem_dir::AbstractString) -> Vector{ModelEntry}

Load a problem directory (either single-variant flat layout or multi-variant
`variants/` layout) into one `ModelEntry` per variant preset.
"""
function load_problem_entries(problem_dir::AbstractString)
    meta_path = joinpath(problem_dir, "meta.json")
    data_path = joinpath(problem_dir, "data.json")
    isfile(meta_path) || error("Missing meta.json in $problem_dir")
    isfile(data_path) || error("Missing data.json in $problem_dir")

    problem_meta = JSON.parsefile(meta_path; dicttype=Dict{String,Any})
    data = JSON.parsefile(data_path; dicttype=Dict{String,Any})
    problem_id = basename(normpath(problem_dir))

    variants_spec = get(problem_meta, "variants", nothing)

    # Flat single-variant problem
    if variants_spec === nothing
        code_path = joinpath(problem_dir, "model.jl")
        isfile(code_path) || error("Missing model.jl in $problem_dir")
        mod = _load_isolated_module(code_path, problem_id)
        cfg = Dict{String,Any}()
        model = _call_build_model(mod, data, cfg)
        model isa Model || error("`build_model` in $code_path must return a `WrenCore.Model`")
        suites = String.(get(problem_meta, "suites", ["core"]))
        return ModelEntry[
            ModelEntry(
                problem_id,
                problem_id,
                "default",
                "Default",
                "canonical",
                nothing,
                suites,
                problem_dir,
                problem_dir,
                problem_meta,
                problem_meta,
                cfg,
                data,
                mod,
                model,
            ),
        ]
    end

    # Multi-variant problem (share module load across presets pointing to the same variant_dir!)
    entries = ModelEntry[]
    loaded_mods = Dict{String,Module}()

    for v in variants_spec
        vid = String(v["id"])
        vlabel = String(get(v, "label", vid))
        vdir_rel = String(get(v, "variant_dir", vid))
        vdir = joinpath(problem_dir, "variants", vdir_rel)
        code_path = joinpath(vdir, "model.jl")
        isfile(code_path) || error("Missing variant model.jl: $code_path")

        mod = get!(loaded_mods, vdir) do
            _load_isolated_module(code_path, "$(problem_id)_$(vdir_rel)")
        end

        cfg = Dict{String,Any}(String(k) => val for (k, val) in get(v, "config", Dict{String,Any}()))
        model = _call_build_model(mod, data, cfg)
        model isa Model || error("`build_model` in $code_path must return a `WrenCore.Model`")

        # Merge problem metadata with variant overrides
        merged = deepcopy(problem_meta)
        for override_key in ("description", "pathologies", "differentiable", "tier", "support", "verification", "has_observations")
            if haskey(v, override_key)
                merged[override_key] = v[override_key]
            end
        end
        merged["variant_id"] = vid
        merged["variant_label"] = vlabel

        relation = String(get(v, "relation", "canonical"))
        ref_var = get(v, "reference_variant", nothing)
        ref_var_str = ref_var === nothing ? nothing : String(ref_var)
        suites = String.(get(v, "suites", ["core"]))

        push!(
            entries,
            ModelEntry(
                "$(problem_id)/$(vid)",
                problem_id,
                vid,
                vlabel,
                relation,
                ref_var_str,
                suites,
                problem_dir,
                vdir,
                merged,
                problem_meta,
                cfg,
                data,
                mod,
                model,
            ),
        )
    end
    return entries
end

# Backwards-compatible single-entry loader (returns first entry of a problem)
function load_model_entry(problem_dir::AbstractString)
    entries = load_problem_entries(problem_dir)
    return entries[1]
end

# Canonical path helpers separating AUTHORED source (`models/`) from
# MACHINE-DERIVED artifacts (`generated/dags/` and `generated/benchmarks/`).

function _repo_root_from_entry(entry::ModelEntry)
    return normpath(joinpath(entry.problem_dir, "..", ".."))
end

"""
    generated_dag_dir(entry::ModelEntry) -> String

Return `generated/dags/<rel_variant_path>` where machine-computed `dag.json`
and `dag.mmd` live (strictly outside `models/`).
"""
function generated_dag_dir(entry::ModelEntry)
    root = _repo_root_from_entry(entry)
    rel = relpath(entry.variant_dir, joinpath(root, "models"))
    return joinpath(root, "generated", "dags", rel)
end

"""
    generated_bench_path(entry::ModelEntry) -> String

Return `generated/benchmarks/<problem_id>[/<variant_id>].json` where machine-computed
sampler benchmark summaries live (strictly outside `models/`).
"""
function generated_bench_path(entry::ModelEntry)
    root = _repo_root_from_entry(entry)
    if entry.variant_id == "default"
        return joinpath(root, "generated", "benchmarks", "$(entry.problem_id).json")
    else
        return joinpath(root, "generated", "benchmarks", entry.problem_id, "$(entry.variant_id).json")
    end
end

"""
    pretty_dag_path(entry::ModelEntry) -> String

Return the path to the optional LLM-authored, IR-verified `pretty_dag.json`
for this model/variant.
"""
pretty_dag_path(entry::ModelEntry) = joinpath(entry.variant_dir, "pretty_dag.json")

function _central_fd_grad(f, x::AbstractVector{Float64}; eps::Float64=1e-6)
    g = similar(x)
    x_work = copy(x)
    for i in eachindex(x)
        h = eps * max(1.0, abs(x[i]))
        x_work[i] = x[i] + h
        fp = f(x_work)
        x_work[i] = x[i] - h
        fm = f(x_work)
        x_work[i] = x[i]
        g[i] = (fp - fm) / (2h)
    end
    return g
end

function _check_meta_schema(entry::ModelEntry, msgs::Vector{String})
    ok = true
    for k in REQUIRED_META_KEYS
        if !haskey(entry.meta, k)
            push!(msgs, "meta.json missing required key: $k")
            ok = false
        end
    end
    if get(entry.problem_meta, "id", "") != entry.problem_id
        push!(msgs, "meta.json id=$(repr(get(entry.problem_meta, "id", nothing))) does not match directory name $(repr(entry.problem_id))")
        ok = false
    end
    tier = get(entry.meta, "tier", nothing)
    if !(tier in VALID_TIERS)
        push!(msgs, "meta.json tier=$(repr(tier)) must be in $VALID_TIERS")
        ok = false
    end
    support = get(entry.meta, "support", nothing)
    if !(support in VALID_SUPPORTS)
        push!(msgs, "meta.json support=$(repr(support)) must be in $VALID_SUPPORTS")
        ok = false
    end
    if !(entry.relation in VALID_RELATIONS)
        push!(msgs, "variant relation=$(repr(entry.relation)) must be in $VALID_RELATIONS")
        ok = false
    end
    if isempty(entry.suites)
        push!(msgs, "variant $(entry.id) must declare at least one suite (e.g. \"core\" or \"battery:...\")")
        ok = false
    end
    sources = get(entry.meta, "sources", Any[])
    if !(sources isa AbstractVector) || isempty(sources)
        push!(msgs, "meta.json must include at least one entry in `sources`")
        ok = false
    end
    return ok
end

_unwrap_obs(x) = x isa AbstractArray ? collect(x) : x

_logistic(x::Float64) = x >= 0 ? inv(1.0 + exp(-x)) : (ex = exp(x); ex / (1.0 + ex))

function _extract_cond_nt(p_full, cond_keys::Tuple)
    vals = Tuple(_unwrap_obs(p_full[VarName{k}()]) for k in cond_keys)
    return NamedTuple{cond_keys}(vals)
end

function _barker_z_stats(vs::Vector{Float64}, info_vals::Vector{Float64})
    M = length(vs)
    mean_v = sum(vs) / M
    var_v = sum((v - mean_v)^2 for v in vs) / max(M - 1, 1)
    se = sqrt(max(var_v, 1e-16) / M)
    z = mean_v / se
    mean_info = sum(info_vals) / M  # E[r(1 - r)] ∈ [0, 0.25]; >0 means non-degenerate proposals
    return z, mean_v, mean_info
end

"""
    _joint_barker_calibration_check(model, sample_vnt, rng; n_trials=400)

Exact 2-point Barker calibration test of forward simulation vs. log-joint density:
  1. Simulate (θ, y) ~ p(θ, y) from `decondition(model)` (falls back to θ ~ p(θ)
     when the model has no conditioned observations).
  2. Perturb θ' ~ q(· | θ) with a fixed symmetric kernel q(θ'|θ) = q(θ|θ').
  3. Evaluate Δ = ℓ(θ', y) - ℓ(θ, y) and r = σ(Δ) = P(swapped | unordered pair, y).
  4. Under exact consistency ℓ(θ, y) = log p(θ, y) + C, the Rao-Blackwellized
     conditional calibration residual v = r(1 - 2r) is strictly i.i.d. across
     trials with exact mean 0 (zero burn-in, zero MCMC, zero posterior sampling).
"""
function _joint_barker_calibration_check(
    model::Model,
    sample_vnt,
    rng::AbstractRNG;
    n_calib::Int=64,
    n_trials::Int=400,
    z_thresh::Float64=4.0,
)
    cond_keys = keys(conditioned(model))
    has_obs = !isempty(cond_keys)
    unc_model = has_obs ? decondition(model) : model

    vm = VecModel(
        model,
        nothing;
        latent_source=FromValues(sample_vnt),
        lp_function=logjoint_transformed,
        parameter_space=UnconstrainedSpace(),
        reduce_copies=false,
    )
    D = vm.dimension

    # Separate prior calibration draws so covariance preconditioner L_cov is strictly
    # independent of the M test trials (preserving exact symmetry q(x'|x) == q(x|x')).
    n_cal = max(n_calib, 2 * D + 16)
    calib = Matrix{Float64}(undef, D, n_cal)
    for m in 1:n_cal
        calib[:, m] = Float64.(vector_parameters(vm, rng))
    end
    mu = vec(sum(calib; dims=2) ./ n_cal)
    Xc = calib .- mu
    sd = [max(sqrt(sum(abs2, @view Xc[j, :]) / max(n_cal - 1, 1)), 1e-3) for j in 1:D]
    cov_emp = (Xc * Xc') ./ max(n_cal - 1, 1)
    for j in 1:D
        cov_emp[j, j] += 1e-4 * sd[j]^2 + 1e-6
    end
    L_cov = cholesky(Symmetric(cov_emp)).L

    # Symmetric 2-scale proposal mixture; fixed before trials begin.
    s_small = 0.05 / sqrt(max(D, 1))
    s_med = 0.35 / sqrt(max(D, 1))

    vs = Vector{Float64}(undef, n_trials)
    infos = Vector{Float64}(undef, n_trials)
    lls = Float64[]
    x_prop = Vector{Float64}(undef, D)
    z_eps = Vector{Float64}(undef, D)

    for m in 1:n_trials
        res = simulate(unc_model, FromPrior(rng))
        p_full = parameters(res)
        y_sim = has_obs ? _extract_cond_nt(p_full, cond_keys) : NamedTuple()
        x0 = Float64.(vector_parameters(vm, FromValues(p_full)))

        _, accs0 = WrenCore.evaluate(
            unc_model,
            WrenCore.FromVector(x0, vm.vecinfo),
            UnconstrainedSpace(),
            vm.accs,
            WrenCore.EvalContext{false}(),
            y_sim,
        )
        lp0 = Float64(logjoint_transformed(accs0))
        has_obs && push!(lls, Float64(loglikelihood(accs0)))

        eta = rand(rng) < 0.5 ? s_small : s_med
        randn!(rng, z_eps)
        mul!(x_prop, L_cov, z_eps)
        @. x_prop = x0 + eta * x_prop

        lp1 = try
            _, accs1 = WrenCore.evaluate(
                unc_model,
                WrenCore.FromVector(x_prop, vm.vecinfo),
                UnconstrainedSpace(),
                vm.accs,
                WrenCore.EvalContext{false}(),
                y_sim,
            )
            Float64(logjoint_transformed(accs1))
        catch
            -Inf
        end

        d = isfinite(lp1) ? (lp1 - lp0) : -Inf
        r = _logistic(d)
        vs[m] = r * (1.0 - 2.0 * r)
        infos[m] = r * (1.0 - r)
    end

    z, mean_v, mean_info = _barker_z_stats(vs, infos)
    # Guard against dropped likelihood when model has conditioned observations
    lik_active = !has_obs || (maximum(lls) - minimum(lls) > 1e-12)
    ok = lik_active && (mean_info >= 0.005) && (abs(z) < z_thresh)
    return ok, z, mean_info, has_obs, lik_active
end

"""
    _joint_barker_calibration_check_discrete(model, sample_vnt, rng; n_trials=400)

Exact 2-point Barker calibration test in `OriginalSpace()` for mixed/discrete models
using symmetric Gaussian perturbations on continuous parameters and symmetric ±1
integer steps on discrete latent variables (out-of-support proposals contribute r=0,
which preserves exact E[r(1 - 2r)] = 0).
"""
function _joint_barker_calibration_check_discrete(
    model::Model,
    sample_vnt,
    rng::AbstractRNG;
    n_trials::Int=400,
    z_thresh::Float64=4.0,
)
    cond_keys = keys(conditioned(model))
    has_obs = !isempty(cond_keys)
    unc_model = has_obs ? decondition(model) : model

    # Identify latent VarNames and calibrate rough scales from independent prior draws
    latent_vns = collect(keys(sample_vnt))
    n_cal = 64
    cal_vals = Dict(vn => Float64[] for vn in latent_vns)
    is_disc = Dict(vn => true for vn in latent_vns)
    for _ in 1:n_cal
        p = parameters(simulate(model, FromPrior(rng)))
        for vn in latent_vns
            v = Float64(p[vn])
            push!(cal_vals[vn], v)
            is_disc[vn] &= isinteger(v)
        end
    end
    scales = Dict{Any,Float64}()
    for vn in latent_vns
        xs = cal_vals[vn]
        m = sum(xs) / length(xs)
        sd = sqrt(sum((x - m)^2 for x in xs) / max(length(xs) - 1, 1))
        scales[vn] = max(0.25 * sd, 1e-2)
    end

    vs = Vector{Float64}(undef, n_trials)
    infos = Vector{Float64}(undef, n_trials)
    lls = Float64[]
    n_vns = length(latent_vns)

    for m in 1:n_trials
        res = simulate(unc_model, FromPrior(rng))
        p_full = parameters(res)
        y_sim = has_obs ? _extract_cond_nt(p_full, cond_keys) : NamedTuple()
        m_sim = has_obs ? condition(unc_model, y_sim) : unc_model

        # Keep only latent VarNames (or pass p_full, since m_sim conditions cond_keys)
        p0 = deepcopy(sample_vnt)
        for vn in latent_vns
            p0 = VarNames.setindex!!(p0, p_full[vn], vn)
        end
        lp0 = Float64(logjoint(m_sim, p0))
        has_obs && push!(lls, Float64(loglikelihood(m_sim, p0)))

        # Symmetric single-coordinate perturbation (picks vn uniformly at random)
        vn = latent_vns[rand(rng, 1:n_vns)]
        cur = Float64(p0[vn])
        prop = if is_disc[vn]
            cur + (rand(rng) < 0.5 ? -1.0 : 1.0)
        else
            cur + scales[vn] * randn(rng)
        end
        p1 = VarNames.setindex!!(deepcopy(p0), prop, vn)
        lp1 = try
            Float64(logjoint(m_sim, p1))
        catch
            -Inf
        end

        d = isfinite(lp1) ? (lp1 - lp0) : -Inf
        r = _logistic(d)
        vs[m] = r * (1.0 - 2.0 * r)
        infos[m] = r * (1.0 - r)
    end

    z, mean_v, mean_info = _barker_z_stats(vs, infos)
    lik_active = !has_obs || (maximum(lls) - minimum(lls) > 1e-12)
    ok = lik_active && (mean_info >= 0.005) && (abs(z) < z_thresh)
    return ok, z, mean_info, has_obs, lik_active
end

"""
    verify_model(entry::ModelEntry; siblings=Dict(), check_dag_drift=true, check_reverse_ad=true, seed=2026) -> VerificationReport

Run all externally verifiable checks on a loaded `ModelEntry`:
- metadata schema
- prior simulation & `OriginalSpace()` round-trip
- exact pushforward change-of-variables equivalence (`exact_reparameterization` variants)
- multi-backend AD (`ForwardDiff` vs FD, `Mooncake`, `Enzyme`)
- exact 2-point Barker joint-calibration test (`decondition` forward simulator vs `logjoint`)
- Wren IR companion DAG drift + `pretty_dag.json` equivalence proof
"""
function verify_model(
    entry::ModelEntry;
    siblings::AbstractDict{String,ModelEntry}=Dict{String,ModelEntry}(),
    check_dag_drift::Bool=true,
    check_reverse_ad::Bool=true,
    seed::Int=2026,
)
    checks = Pair{String,Bool}[]
    msgs = String[]

    # 1. Schema validation
    schema_ok = _check_meta_schema(entry, msgs)
    push!(checks, "meta_schema" => schema_ok)

    # 2. Prior simulation + OriginalSpace logjoint self-consistency
    rng = Xoshiro(seed)
    ver_cfg = get(entry.meta, "verification", Dict())
    n_pts = Int(get(ver_cfg, "n_test_points", 5))
    tol = Float64(get(ver_cfg, "logdensity_tol", 1e-8))
    samples = Any[]
    wren_lps = Float64[]
    prior_ok = true
    for k in 1:n_pts
        res = simulate(entry.model, FromPrior(rng))
        p = parameters(res)
        lj_sim = logjoint(res)
        lj_eval = logjoint(entry.model, p)
        if !(isfinite(logprior(res)) && isfinite(loglikelihood(res)) && isfinite(lj_sim) && isfinite(lj_eval))
            push!(msgs, "Non-finite log-density on prior draw $k: prior=$(logprior(res)), lik=$(loglikelihood(res))")
            prior_ok = false
        elseif !isapprox(lj_sim, lj_eval; atol=1e-10, rtol=1e-10)
            push!(msgs, "OriginalSpace re-evaluation mismatch on draw $k: sim=$lj_sim vs eval=$lj_eval")
            prior_ok = false
        end
        push!(samples, p)
        push!(wren_lps, lj_eval)
    end
    push!(checks, "prior_and_original_space" => prior_ok)

    # 3. Exact pushforward equivalence for `exact_reparameterization` variants
    if entry.relation == "exact_reparameterization" && entry.reference_variant !== nothing
        pf_ok = true
        ref_entry = get(siblings, entry.reference_variant, nothing)
        if ref_entry === nothing
            push!(msgs, "reference_variant='$(entry.reference_variant)' not found among problem variants")
            pf_ok = false
        elseif !Base.invokelatest(isdefined, entry.mod, :pushforward_to_reference)
            push!(msgs, "exact_reparameterization variant must define `pushforward_to_reference(params, data, config)`")
            pf_ok = false
        else
            pf_fn = Base.invokelatest(getfield, entry.mod, :pushforward_to_reference)
            max_pf_err = 0.0
            for (k, p) in enumerate(samples)
                ref_p, ladj = Base.invokelatest(pf_fn, p, entry.data, entry.config)
                lp_ref = logjoint(ref_entry.model, ref_p)
                err = abs(wren_lps[k] - (lp_ref + ladj))
                max_pf_err = max(max_pf_err, err)
                if !isfinite(err) || err > tol
                    push!(msgs, "Pushforward mismatch vs '$(entry.reference_variant)' at draw $k: lp_var=$(wren_lps[k]) vs lp_ref+ladj=$(lp_ref + ladj) (|err|=$err)")
                    pf_ok = false
                end
            end
            push!(msgs, "exact pushforward vs '$(entry.reference_variant)' max|err| = $(round(max_pf_err; sigdigits=3))")
        end
        push!(checks, "exact_pushforward_equivalence" => pf_ok)
    end

    # 4. Multi-backend AD correctness + Exact 2-point Barker joint-calibration test
    dim = 0
    if !Bool(get(entry.meta, "differentiable", false))
        # Count total scalar latent entries for mixed/discrete targets
        for v in values(samples[1])
            dim += v isa AbstractArray ? length(v) : 1
        end
        barker_ok = true
        try
            barker_ok, z_b, info_b, has_obs, lik_active = _joint_barker_calibration_check_discrete(
                entry.model, samples[1], Xoshiro(seed + 77)
            )
            scope = has_obs ? "joint (θ,y)" : "prior (θ)"
            push!(
                msgs,
                "Barker $scope calibration: z=$(round(z_b; digits=2)), E[r(1-r)]=$(round(info_b; digits=3)), lik_active=$lik_active",
            )
        catch err
            push!(msgs, "Barker discrete calibration check threw exception: $(sprint(showerror, err))")
            barker_ok = false
        end
        push!(checks, "joint_barker_calibration" => barker_ok)
    else
        # 4a. ForwardDiff vs central finite differences (UnconstrainedSpace + OriginalSpace)
        ad_fd_ok = true
        try
            vm_u = VecModel(entry.model, AutoForwardDiff(); latent_source=FromValues(samples[1]))
            dim = vm_u.dimension
            x_u = Float64.(vm_u.sample)
            val_u, grad_u = lp_and_grad(vm_u, x_u)
            fd_u = _central_fd_grad(z -> lp(vm_u, z), x_u)
            if !(isfinite(val_u) && all(isfinite, grad_u))
                push!(msgs, "Non-finite unconstrained lp/grad from ForwardDiff")
                ad_fd_ok = false
            elseif !isapprox(grad_u, fd_u; rtol=1e-4, atol=1e-4)
                err_u = norm(grad_u - fd_u) / max(1.0, norm(fd_u))
                push!(msgs, "Unconstrained ForwardDiff vs FD grad mismatch: rel_err=$err_u")
                ad_fd_ok = false
            end

            vm_c = VecModel(
                entry.model,
                AutoForwardDiff();
                latent_source=FromValues(samples[1]),
                lp_function=logjoint,
                parameter_space=OriginalSpace(),
            )
            x_c = Float64.(vm_c.sample)
            val_c, grad_c = lp_and_grad(vm_c, x_c)
            fd_c = _central_fd_grad(z -> lp(vm_c, z), x_c)
            if !(isfinite(val_c) && all(isfinite, grad_c))
                push!(msgs, "Non-finite constrained lp/grad from ForwardDiff")
                ad_fd_ok = false
            elseif !isapprox(grad_c, fd_c; rtol=1e-4, atol=1e-4)
                err_c = norm(grad_c - fd_c) / max(1.0, norm(fd_c))
                push!(msgs, "Constrained ForwardDiff vs FD grad mismatch: rel_err=$err_c")
                ad_fd_ok = false
            end
        catch err
            push!(msgs, "ForwardDiff vs FD check threw exception: $(sprint(showerror, err))")
            ad_fd_ok = false
        end
        push!(checks, "ad_forwarddiff_fd" => ad_fd_ok)

        # 4b. Reverse-mode AD backends: Mooncake & Enzyme vs ForwardDiff via Wren.test_ad
        if check_reverse_ad
            for (cname, ad) in (("ad_mooncake", AutoMooncake()), ("ad_enzyme", AutoEnzyme()))
                ok_rev = true
                try
                    Wren.test_ad(
                        entry.model,
                        ad;
                        reference=WithBackend(AutoForwardDiff()),
                        latent_source=FromValues(samples[1]),
                        rtol=1e-5,
                        atol=1e-5,
                        verbose=false,
                    )
                catch err
                    first_line = first(split(sprint(showerror, err), "\n"))
                    push!(msgs, "$cname failed: $first_line")
                    ok_rev = false
                end
                push!(checks, cname => ok_rev)
            end
        end

        # 4c. Exact 2-point Barker calibration test (forward (θ,y) simulation vs logjoint)
        barker_ok = true
        try
            barker_ok, z_b, info_b, has_obs, lik_active = _joint_barker_calibration_check(
                entry.model, samples[1], Xoshiro(seed + 77)
            )
            scope = has_obs ? "joint (θ,y)" : "prior (θ)"
            push!(
                msgs,
                "Barker $scope calibration: z=$(round(z_b; digits=2)), E[r(1-r)]=$(round(info_b; digits=3)), lik_active=$lik_active",
            )
        catch err
            push!(msgs, "Barker joint calibration check threw exception: $(sprint(showerror, err))")
            barker_ok = false
        end
        push!(checks, "joint_barker_calibration" => barker_ok)
    end

    # 5. Companion DAG extraction, drift check, and Bishop layout IR equivalence proof
    dag_ok = true
    try
        dag = extract_dag(entry.model)
        n_latent = count(n -> n.kind == "latent", dag.nodes)
        n_obs = count(n -> n.kind in ("observed", "factor"), dag.nodes)
        expects_obs = Bool(get(entry.meta, "has_observations", true))
        if n_latent == 0 || (expects_obs && n_obs == 0)
            push!(msgs, "Extracted DAG looks degenerate: latent=$n_latent, observed/factor=$n_obs")
            dag_ok = false
        end
        if check_dag_drift
            gdir = generated_dag_dir(entry)
            dag_json_path = joinpath(gdir, "dag.json")
            dag_mmd_path = joinpath(gdir, "dag.mmd")
            expected_json = JSON.json(dag_to_dict(dag), 2) * "\n"
            expected_mmd = dag_to_mermaid(dag)
            if !isfile(dag_json_path) || !isfile(dag_mmd_path)
                push!(msgs, "Missing generated dag.json or dag.mmd in $gdir (run scripts/build_dags.jl)")
                dag_ok = false
            else
                if JSON.parsefile(dag_json_path) != JSON.parse(expected_json)
                    push!(msgs, "generated dag.json in $gdir is out of sync with Wren IR")
                    dag_ok = false
                end
                if read(dag_mmd_path, String) != expected_mmd
                    push!(msgs, "generated dag.mmd in $gdir is out of sync with Wren IR")
                    dag_ok = false
                end
            end
        end
        layout_path = pretty_dag_path(entry)
        if isfile(layout_path)
            layout = JSON.parsefile(layout_path; dicttype=Dict{String,Any})
            layout_ok, layout_msgs = verify_dag_layout(dag, layout)
            append!(msgs, layout_msgs)
            push!(checks, "pretty_dag_ir_equivalence" => layout_ok)
        end
    catch err
        push!(msgs, "DAG extraction failed: $(sprint(showerror, err))")
        dag_ok = false
    end
    push!(checks, "companion_dag" => dag_ok)

    passed = all(last, checks)
    return VerificationReport(entry.id, entry.problem_id, entry.variant_id, entry.suites, passed, dim, checks, msgs)
end

function verify_all(repo_root::AbstractString; check_dag_drift::Bool=true, check_reverse_ad::Bool=true, seed::Int=2026)
    pdirs = discover_problems(repo_root)
    reports = VerificationReport[]
    for d in pdirs
        entries = load_problem_entries(d)
        siblings = Dict(e.variant_id => e for e in entries)
        for e in entries
            push!(reports, Base.invokelatest(verify_model, e; siblings, check_dag_drift, check_reverse_ad, seed))
        end
    end
    return reports
end
