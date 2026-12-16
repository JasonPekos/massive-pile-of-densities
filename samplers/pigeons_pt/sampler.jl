using Random
using LinearAlgebra: I
using Distributions: MvNormal
using Pigeons
using LogDensityProblems: dimension, logdensity
using DensityPile: DensityTarget, SamplerResult

struct _PigeonsLDPTarget{P}
    prob::P
    init::Vector{Float64}
end

function (t::_PigeonsLDPTarget)(x::AbstractVector)
    v = try
        Float64(logdensity(t.prob, x))
    catch
        -Inf
    end
    return isfinite(v) ? v : -Inf
end

Pigeons.initialization(t::_PigeonsLDPTarget, rng::AbstractRNG, _::Int64) =
    copy(t.init) .+ 0.1 .* randn(rng, length(t.init))

Pigeons.default_reference(t::_PigeonsLDPTarget) =
    Pigeons.DistributionLogPotential(MvNormal(zeros(length(t.init)), 4.0 * I))

Pigeons.default_explorer(::_PigeonsLDPTarget) = Pigeons.SliceSampler(; n_passes=1)

function sample_target(rng::AbstractRNG, target::DensityTarget, cfg::AbstractDict)
    n_samples = Int(get(cfg, "n_samples", 400))
    n_chains = Int(get(cfg, "n_chains", 4))
    seed = Int(rand(rng, 1:10^8))
    prob = target.vec_unconstrained
    d = dimension(prob)
    pt_target = _PigeonsLDPTarget(prob, Float64.(target.init_unconstrained))
    n_rounds = max(5, ceil(Int, log2(max(n_samples, 32))))

    t0 = time_ns()
    pt = Pigeons.pigeons(;
        target=pt_target,
        n_rounds=n_rounds,
        n_chains=n_chains,
        record=[Pigeons.traces, Pigeons.round_trip],
        seed=seed,
        multithreaded=false,
        show_report=false,
    )
    elapsed = max((time_ns() - t0) / 1e9, 1e-6)

    arr = Pigeons.sample_array(pt)
    n_avail = size(arr, 1)
    idx_start = max(1, n_avail - n_samples + 1)
    draws = Matrix{Float64}(arr[idx_start:n_avail, 1:d, 1])
    lps = Vector{Float64}(arr[idx_start:n_avail, d + 1, 1])

    return SamplerResult(
        draws, lps, prob.n_lp_evals, prob.n_grad_evals, elapsed;
        diagnostics=Dict{String,Any}(
            "n_chains" => n_chains,
            "n_rounds" => n_rounds,
            "round_trips" => round(Float64(Pigeons.n_round_trips(pt)); digits=2),
        ),
    )
end
