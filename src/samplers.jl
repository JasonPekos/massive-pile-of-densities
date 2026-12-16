# Layered Target Interface (`DensityTarget`), Automatic Eval Counting (`LogDensityProblems`),
# Sampler Plugin Registry (`samplers/<id>/`), and Anti-Slop Sampler Correctness Verifier.
#
# Capability Tiers exposed by `DensityTarget`:
#   L0 (Universal Wren):       `model`, `logjoint`, `simulate` in `OriginalSpace` (works on discrete/mixed!)
#   L1 (LogDensityProblems):   `vec_unconstrained` & `vec_constrained` wrapped in `CountingLogDensity`
#   L2 (Wren IR & Structure):  `dag::ModelDAG` (topological order, plates, Markov blankets) + `model.stmts`

using LogDensityProblems
using Statistics: mean, std, var, median

"""
    CountingLogDensity{V}

Thin `LogDensityProblems.jl` proxy wrapping a `WrenCore.VecModel` that automatically
counts `n_lp_evals` and `n_grad_evals` so L1 samplers get hardware-independent
`ESS / eval` metrics for free.
"""
mutable struct CountingLogDensity{V}
    vm::V
    n_lp_evals::Int
    n_grad_evals::Int
end
CountingLogDensity(vm) = CountingLogDensity(vm, 0, 0)

function reset_counts!(c::CountingLogDensity)
    c.n_lp_evals = 0
    c.n_grad_evals = 0
    return c
end

LogDensityProblems.capabilities(::Type{<:CountingLogDensity}) =
    LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(c::CountingLogDensity) = c.vm.dimension
function LogDensityProblems.logdensity(c::CountingLogDensity, x::AbstractVector)
    c.n_lp_evals += 1
    return lp(c.vm, x)
end
function LogDensityProblems.logdensity_and_gradient(c::CountingLogDensity, x::AbstractVector)
    c.n_lp_evals += 1
    c.n_grad_evals += 1
    return lp_and_grad(c.vm, x)
end

"""
    DensityTarget

Uniform target object passed to every sampler plugin (`samplers/<id>/sampler.jl`),
progressively exposing L0 (Wren model), L1 (`LogDensityProblems`), and L2 (Wren IR & DAG).
"""
struct DensityTarget
    id::String
    model::Model
    support::String
    differentiable::Bool
    dim::Int
    # L1 (nothing for non-differentiable / discrete-only targets)
    vec_unconstrained::Union{Nothing,CountingLogDensity}
    vec_constrained::Union{Nothing,CountingLogDensity}
    init_unconstrained::Union{Nothing,Vector{Float64}}
    # L2 (Wren IR & graphical structure)
    dag::ModelDAG
    # Topological ordering of latent IR symbols + Markov blankets (neighbors in moralized DAG)
    latent_order::Vector{Symbol}
    markov_blankets::Dict{Symbol,Vector{Symbol}}
end

"""
    SamplerResult

Uniform return contract for `sample_target(rng, target, config)`.
"""
struct SamplerResult
    draws::Matrix{Float64}             # (n_samples, dim)
    lp_trace::Vector{Float64}          # (n_samples,)
    n_lp_evals::Int
    n_grad_evals::Int
    elapsed_sec::Float64
    diagnostics::Dict{String,Any}
    extra_chain::Any                   # optional FlexiChain (e.g. from Wren.nuts) for viz overlays
end

function SamplerResult(
    draws::Matrix{Float64},
    lp_trace::Vector{Float64},
    n_lp_evals::Int,
    n_grad_evals::Int,
    elapsed_sec::Float64;
    diagnostics::Dict{String,Any}=Dict{String,Any}(),
    extra_chain=nothing,
)
    return SamplerResult(draws, lp_trace, n_lp_evals, n_grad_evals, elapsed_sec, diagnostics, extra_chain)
end

struct SamplerPlugin
    id::String
    dir::String
    meta::Dict{String,Any}
    mod::Module
end

function _compute_latent_order_and_blankets(dag::ModelDAG)
    latent_nodes = [n for n in dag.nodes if n.kind == "latent"]
    latent_ids = Set(n.id for n in latent_nodes)

    # Topological sort over latent IR nodes using `dag.stochastic_parents`
    in_deg = Dict{String,Int}(n.id => 0 for n in latent_nodes)
    children = Dict{String,Vector{String}}(n.id => String[] for n in latent_nodes)
    for n in latent_nodes
        for p in get(dag.stochastic_parents, n.id, String[])
            (p in latent_ids && p != n.id) || continue
            in_deg[n.id] += 1
            push!(children[p], n.id)
        end
    end
    queue = sort!([id for (id, d) in in_deg if d == 0])
    order_ids = String[]
    while !isempty(queue)
        u = popfirst!(queue)
        push!(order_ids, u)
        for v in sort!(children[u])
            in_deg[v] -= 1
            in_deg[v] == 0 && push!(queue, v)
        end
    end
    for n in latent_nodes
        n.id in order_ids || push!(order_ids, n.id)
    end

    # Markov blankets: parents ∪ children ∪ co-parents of children (all stochastic/observed)
    mb = Dict{String,Set{String}}(id => Set{String}() for id in latent_ids)
    for (child_id, plist) in dag.stochastic_parents
        for p in plist
            p in latent_ids || continue
            if child_id in latent_ids && child_id != p
                push!(mb[p], child_id)
                push!(mb[child_id], p)
            end
            # Co-parents sharing this child (moralization)
            for cop in plist
                (cop in latent_ids && cop != p) && push!(mb[p], cop)
            end
        end
    end

    sym_by_id = Dict(n.id => n.symbol for n in latent_nodes)
    latent_order = [sym_by_id[id] for id in order_ids]
    blankets = Dict{Symbol,Vector{Symbol}}(
        sym_by_id[id] => sort!(unique([sym_by_id[m] for m in ms if haskey(sym_by_id, m)]))
        for (id, ms) in mb
    )
    return latent_order, blankets
end

"""
    build_density_target(model::Model; id, support, differentiable, seed=2026) -> DensityTarget

Construct a layered L0/L1/L2 `DensityTarget` around any `WrenCore.Model`.
"""
function build_density_target(
    model::Model;
    id::String=String(model.name),
    support::String="continuous",
    differentiable::Bool=true,
    seed::Int=2026,
)
    rng = Xoshiro(seed)
    res0 = simulate(model, FromPrior(rng))
    p0 = parameters(res0)
    dag = extract_dag(model)
    latent_order, blankets = _compute_latent_order_and_blankets(dag)

    if differentiable
        vm_u = VecModel(model, AutoForwardDiff(); latent_source=FromValues(p0))
        vm_c = VecModel(
            model,
            AutoForwardDiff();
            latent_source=FromValues(p0),
            lp_function=logjoint,
            parameter_space=OriginalSpace(),
        )
        return DensityTarget(
            id,
            model,
            support,
            true,
            vm_u.dimension,
            CountingLogDensity(vm_u),
            CountingLogDensity(vm_c),
            Float64.(vm_u.sample),
            dag,
            latent_order,
            blankets,
        )
    else
        dim = sum(v -> v isa AbstractArray ? length(v) : 1, values(p0); init=0)
        return DensityTarget(
            id,
            model,
            support,
            false,
            dim,
            nothing,
            nothing,
            nothing,
            dag,
            latent_order,
            blankets,
        )
    end
end

"""
    discover_samplers(repo_root::AbstractString) -> Vector{SamplerPlugin}

Load all sampler plugins under `<repo_root>/samplers/<id>/`.
"""
function discover_samplers(repo_root::AbstractString)
    sroot = joinpath(repo_root, "samplers")
    isdir(sroot) || return SamplerPlugin[]
    plugins = SamplerPlugin[]
    for name in sort(readdir(sroot))
        p = joinpath(sroot, name)
        mpath = joinpath(p, "meta.json")
        spath = joinpath(p, "sampler.jl")
        if isdir(p) && isfile(mpath) && isfile(spath)
            meta = JSON.parsefile(mpath; dicttype=Dict{String,Any})
            mod = _load_isolated_module(spath, "Sampler_$(name)")
            Base.invokelatest(isdefined, mod, :sample_target) ||
                error("$spath must define `sample_target(rng, target, config)`")
            push!(plugins, SamplerPlugin(name, p, meta, mod))
        end
    end
    return plugins
end

"""
    is_compatible(plugin::SamplerPlugin, target::DensityTarget) -> (ok::Bool, reason::String)

Check whether a sampler plugin's declared requirements match a `DensityTarget`.
"""
function is_compatible(plugin::SamplerPlugin, target::DensityTarget)
    req = get(plugin.meta, "requires", Dict{String,Any}())
    allowed_supports = String.(get(req, "support", ["continuous"]))
    if !(target.support in allowed_supports)
        return false, "Requires support in $(join(allowed_supports, "/")) (got $(target.support))"
    end
    if Bool(get(req, "differentiable", false)) && !target.differentiable
        return false, "Requires differentiable target / gradients"
    end
    caps = String.(get(req, "capabilities", String[]))
    if ("logdensity" in caps || "logdensity_and_gradient" in caps) && target.vec_unconstrained === nothing
        return false, "Requires LogDensityProblems unconstrained vector interface"
    end
    return true, ""
end

function run_sampler_plugin(
    plugin::SamplerPlugin,
    target::DensityTarget;
    n_warmup::Int=200,
    n_samples::Int=400,
    seed::Int=2026,
    extra_config::AbstractDict=Dict{String,Any}(),
)
    target.vec_unconstrained !== nothing && reset_counts!(target.vec_unconstrained)
    target.vec_constrained !== nothing && reset_counts!(target.vec_constrained)

    cfg = merge(
        Dict{String,Any}("n_warmup" => n_warmup, "n_samples" => n_samples),
        Dict{String,Any}(String(k) => v for (k, v) in get(plugin.meta, "default_config", Dict())),
        Dict{String,Any}(String(k) => v for (k, v) in extra_config),
    )
    fn = Base.invokelatest(getfield, plugin.mod, :sample_target)
    return Base.invokelatest(fn, Xoshiro(seed), target, cfg)::SamplerResult
end

# --- Anti-Slop Sampler Correctness Verifier ---

@wren function _test_corr_gaussian()
    # Exact 3D correlated Gaussian:
    #   x1 ~ N(1.5, 1.0)
    #   x2 | x1 ~ N(-0.5 + 0.6*(x1 - 1.5), 0.8)  => E[x2] = -0.5, Var[x2] = 0.36 + 0.64 = 1.0
    #   x3 | x2 ~ N(0.2 - 0.5*(x2 + 0.5), 0.6)   => E[x3] = 0.2,  Var[x3] = 0.25 + 0.36 = 0.61
    x1 ~ Normal(1.5, 1.0)
    x2 ~ Normal(-0.5 + 0.6 * (x1 - 1.5), 0.8)
    x3 ~ Normal(0.2 - 0.5 * (x2 + 0.5), 0.6)
    return (x1=x1, x2=x2, x3=x3)
end

@wren function _test_positive_param()
    # s lives on (0, ∞), so samplers working in unconstrained space need its log-Jacobian.
    # E[x] = E[s] = 2. Dropping the Jacobian turns s into Gamma(1, 1), giving E[x] = 1.
    s ~ Gamma(2.0, 1.0)
    x ~ Normal(s, 1.0)
    return (s=s, x=x)
end

@wren function _test_mixed_beta_binom(y_obs, n_trials)
    # Exact Beta(2, 2) + Binomial(n_trials, p) posterior + discrete latent k ~ Binomial(8, p)
    p ~ Beta(2.0, 2.0)
    k ~ Binomial(8, p)
    @observe y_obs ~ Binomial(n_trials, p)
    return (p=p, k=k)
end

"""
    verify_sampler(plugin::SamplerPlugin; seed=2026) -> (passed::Bool, checks, messages)

Anti-slop mathematical correctness checks for sampler plugins (designed to gate
agent-submitted sampler PRs before running full benchmarks):
  1. Metadata schema (`id`, `name`, `short_name`, `family`, `tier`, `requires`, `sources`).
  2. Correlated 3D Gaussian convergence check (exact analytical means & variances).
  3. Positive-parameter check (catches a missing change-of-variables Jacobian).
  4. Mixed discrete-continuous check (if sampler declares `"mixed"` support).
"""
function verify_sampler(plugin::SamplerPlugin; seed::Int=2026)
    checks = Pair{String,Bool}[]
    msgs = String[]

    # 1. Meta schema
    req_keys = ("id", "name", "short_name", "family", "tier", "requires", "sources")
    schema_ok = all(k -> haskey(plugin.meta, k), req_keys) &&
                get(plugin.meta, "id", "") == plugin.id &&
                !isempty(get(plugin.meta, "sources", Any[]))
    schema_ok || push!(msgs, "samplers/$(plugin.id)/meta.json missing required fields or id mismatch")
    push!(checks, "meta_schema" => schema_ok)

    # 2. Exact 3D correlated Gaussian convergence check (catches flipped signs / broken MH)
    m_gauss = _test_corr_gaussian()
    t_gauss = build_density_target(m_gauss; id="_test_corr_gaussian", support="continuous", differentiable=true, seed=seed)
    compat, reason = is_compatible(plugin, t_gauss)
    if compat
        gauss_ok = true
        try
            res = run_sampler_plugin(plugin, t_gauss; n_warmup=500, n_samples=1500, seed=seed + 100)
            if size(res.draws) != (1500, 3) || !all(isfinite, res.draws)
                push!(msgs, "Invalid draws shape $(size(res.draws)) or non-finite values on 3D Gaussian")
                gauss_ok = false
            else
                true_means = [1.5, -0.5, 0.2]
                true_vars = [1.0, 1.0, 0.61]
                emp_means = [mean(@view res.draws[:, j]) for j in 1:3]
                emp_vars = [var(@view res.draws[:, j]) for j in 1:3]
                mean_err = maximum(abs.(emp_means .- true_means))
                var_err = maximum(abs.(emp_vars .- true_vars))
                if mean_err > 0.35 || var_err > 0.45
                    push!(msgs, "3D Gaussian moment failure: emp_mean=$(round.(emp_means; digits=2)) vs $true_means, emp_var=$(round.(emp_vars; digits=2)) vs $true_vars")
                    gauss_ok = false
                else
                    push!(msgs, "3D Gaussian OK: max|Δmean|=$(round(mean_err; digits=3)), max|Δvar|=$(round(var_err; digits=3)), lp_evals=$(res.n_lp_evals), grad_evals=$(res.n_grad_evals)")
                end
            end
        catch err
            push!(msgs, "3D Gaussian check threw: $(sprint(showerror, err))")
            gauss_ok = false
        end
        push!(checks, "gaussian_moments_check" => gauss_ok)

        # 3. Missing-Jacobian check. Plugins return draws in different spaces, so only look at
        #    x, which is the same in both.
        jac_ok = false
        try
            t_pos = build_density_target(_test_positive_param(); id="_test_positive_param", seed=seed)
            res = run_sampler_plugin(plugin, t_pos; n_warmup=500, n_samples=20_000, seed=seed + 300)
            ex = mean(@view res.draws[:, 2])
            jac_ok = abs(ex - 2.0) < 0.5
            push!(msgs, "Positive parameter $(jac_ok ? "OK" : "failure"): E[x]=$(round(ex; digits=3)) (true 2.0, 1.0 without Jacobian)")
        catch err
            push!(msgs, "Positive-parameter check threw: $(sprint(showerror, err))")
        end
        push!(checks, "jacobian_check" => jac_ok)
    else
        push!(msgs, "Skipped continuous checks ($reason)")
    end

    # 4. Mixed discrete-continuous check (if sampler claims mixed support)
    allowed_supports = String.(get(get(plugin.meta, "requires", Dict()), "support", ["continuous"]))
    if "mixed" in allowed_supports
        m_mix = _test_mixed_beta_binom(7, 10)
        t_mix = build_density_target(m_mix; id="_test_mixed_beta_binom", support="mixed", differentiable=false, seed=seed)
        mix_ok = true
        try
            res = run_sampler_plugin(plugin, t_mix; n_warmup=300, n_samples=1000, seed=seed + 200)
            # Exact posterior: p | y=7 ~ Beta(9, 5) -> E[p] = 9/14 ≈ 0.6429, E[k] = 8 * 9/14 ≈ 5.143
            if size(res.draws) != (1000, 2) || !all(isfinite, res.draws)
                push!(msgs, "Mixed Beta-Binomial invalid draws shape $(size(res.draws))")
                mix_ok = false
            else
                # Order of parameters in VarNamedTuple: p, k
                ep = mean(@view res.draws[:, 1])
                ek = mean(@view res.draws[:, 2])
                if abs(ep - 9 / 14) > 0.08 || abs(ek - 8 * 9 / 14) > 0.7
                    push!(msgs, "Mixed Beta-Binomial moment failure: E[p]=$(round(ep; digits=3)) (true 0.643), E[k]=$(round(ek; digits=3)) (true 5.143)")
                    mix_ok = false
                else
                    push!(msgs, "Mixed Beta-Binomial OK: E[p]=$(round(ep; digits=3)) (true 0.643), E[k]=$(round(ek; digits=3)) (true 5.143)")
                end
            end
        catch err
            push!(msgs, "Mixed Beta-Binomial check threw: $(sprint(showerror, err))")
            mix_ok = false
        end
        push!(checks, "mixed_discrete_moments_check" => mix_ok)
    end

    return all(last, checks), checks, msgs
end
