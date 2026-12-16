import LogDensityProblems as LDP

mutable struct CountingLogDensity{V}
    vm::V
    n_lp_evals::Int
    n_grad_evals::Int
end

CountingLogDensity(vm) = CountingLogDensity(vm, 0, 0)
LDP.capabilities(::Type{<:CountingLogDensity}) = LDP.LogDensityOrder{1}()
LDP.dimension(c::CountingLogDensity) = c.vm.dimension

function LDP.logdensity(c::CountingLogDensity, x::AbstractVector)
    c.n_lp_evals += 1
    return lp(c.vm, x)
end

function LDP.logdensity_and_gradient(c::CountingLogDensity, x::AbstractVector)
    c.n_lp_evals += 1
    c.n_grad_evals += 1
    return lp_and_grad(c.vm, x)
end

struct DensityTarget
    id::String
    model::Model
    support::String
    differentiable::Bool
    dim::Int
    vec_unconstrained::Union{Nothing,CountingLogDensity}
    init_unconstrained::Union{Nothing,Vector{Float64}}
    dag::ModelDAG
    latent_order::Vector{Symbol}
end

function _latent_order(dag)
    latents = filter(n -> n.kind == "latent", dag.nodes)
    children = Dict(n.id => String[] for n in latents)
    indegree = Dict(n.id => 0 for n in latents)
    for n in latents, parent in dag.stochastic_parents[n.id]
        parent == n.id && continue  # A chain is represented by a single node.
        push!(children[parent], n.id)
        indegree[n.id] += 1
    end

    queue = sort!([id for (id, count) in indegree if count == 0])
    order = Symbol[]
    names = Dict(n.id => n.symbol for n in latents)
    while !isempty(queue)
        id = popfirst!(queue)
        push!(order, names[id])
        for child in sort!(children[id])
            indegree[child] -= 1
            indegree[child] == 0 && push!(queue, child)
        end
    end
    # Mutually dependent chains have no topological order. Keep their source order.
    return union(order, [n.symbol for n in latents])
end

function build_density_target(model; id=string(model.name), support="continuous",
                              differentiable=true, seed=2026)
    draw = parameters(simulate(model, Xoshiro(seed)))
    dag = extract_dag(model)
    if differentiable
        vm = VecModel(model, AutoForwardDiff(); latent_source=FromValues(draw))
        density = CountingLogDensity(vm)
        init = vm.sample
        dim = vm.dimension
    else
        density = init = nothing
        dim = sum(length, values(draw); init=0)
    end
    return DensityTarget(id, model, support, differentiable, dim, density, init, dag, _latent_order(dag))
end

struct SamplerResult
    draws::Matrix{Float64}  # rows are draws
    lp_trace::Vector{Float64}
    n_lp_evals::Int
    n_grad_evals::Int
    elapsed_sec::Float64
    diagnostics::Dict{String,Any}
    extra_chain::Any
end

function SamplerResult(draws, trace, evaluations, gradients, elapsed; diagnostics=Dict(), extra_chain=nothing)
    return SamplerResult(draws, trace, evaluations, gradients, elapsed, diagnostics, extra_chain)
end

struct SamplerPlugin
    id::String
    dir::String
    meta::Dict{String,Any}
    mod::Module
end

function discover_samplers(root)
    plugins = SamplerPlugin[]
    for dir in readdir(joinpath(root, "samplers"); join=true)
        path = joinpath(dir, "sampler.jl")
        isfile(path) || continue
        meta = JSON.parsefile(joinpath(dir, "meta.json"); dicttype=Dict{String,Any})
        mod = _load_isolated_module(path, basename(dir))
        push!(plugins, SamplerPlugin(basename(dir), dir, meta, mod))
    end
    return plugins
end

function is_compatible(plugin, target)
    req = plugin.meta["requires"]
    supports = get(req, "support", ["continuous"])
    target.support in supports || return false, "Requires support in $(join(supports, ", "))"
    if get(req, "differentiable", false) && !target.differentiable
        return false, "Requires differentiable target / gradients"
    end
    caps = get(req, "capabilities", [])
    if isnothing(target.vec_unconstrained) && ("logdensity" in caps || "logdensity_and_gradient" in caps)
        return false, "Requires LogDensityProblems unconstrained vector interface"
    end
    return true, ""
end

function run_sampler_plugin(plugin, target; n_warmup=200, n_samples=400, seed=2026, extra_config=Dict())
    density = target.vec_unconstrained
    if !isnothing(density)
        density.n_lp_evals = density.n_grad_evals = 0
    end
    config = Dict{String,Any}("n_warmup" => n_warmup, "n_samples" => n_samples)
    merge!(config, get(plugin.meta, "default_config", Dict()))
    for (key, value) in extra_config
        config[string(key)] = value
    end
    return Base.invokelatest() do
        plugin.mod.sample_target(Xoshiro(seed), target, config)
    end
end
