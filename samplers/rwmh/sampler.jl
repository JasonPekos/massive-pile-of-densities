using Random
using LogDensityProblems: dimension, logdensity
using DensityPile: DensityTarget, SamplerResult

function sample_target(rng::AbstractRNG, target::DensityTarget, cfg::AbstractDict)
    n_warmup = Int(get(cfg, "n_warmup", 200))
    n_samples = Int(get(cfg, "n_samples", 400))
    prob = target.vec_unconstrained
    d = dimension(prob)
    x = copy(target.init_unconstrained)
    lp_x = logdensity(prob, x)
    step = 2.38 / sqrt(max(d, 1)) * 0.25

    for t in 1:n_warmup
        xp = x .+ step .* randn(rng, d)
        lpp = logdensity(prob, xp)
        acc = isfinite(lpp) && (log(rand(rng)) < lpp - lp_x)
        if acc
            x, lp_x = xp, lpp
        end
        step = clamp(step * exp((0.5 / sqrt(t + 10.0)) * ((acc ? 1.0 : 0.0) - 0.234)), 1e-4, 5.0)
    end

    draws = Matrix{Float64}(undef, n_samples, d)
    lps = Vector{Float64}(undef, n_samples)
    accepted = 0
    t0 = time_ns()
    for t in 1:n_samples
        xp = x .+ step .* randn(rng, d)
        lpp = logdensity(prob, xp)
        if isfinite(lpp) && (log(rand(rng)) < lpp - lp_x)
            x, lp_x = xp, lpp
            accepted += 1
        end
        draws[t, :] = x
        lps[t] = lp_x
    end
    elapsed = max((time_ns() - t0) / 1e9, 1e-6)
    return SamplerResult(
        draws, lps, prob.n_lp_evals, prob.n_grad_evals, elapsed;
        diagnostics=Dict{String,Any}("accept_rate" => round(accepted / n_samples; digits=3)),
    )
end
