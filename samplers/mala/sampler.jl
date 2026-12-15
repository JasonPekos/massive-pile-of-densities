using Random
using LinearAlgebra: norm
using LogDensityProblems: dimension, logdensity_and_gradient
using DensityPile: DensityTarget, SamplerResult

function sample_target(rng::AbstractRNG, target::DensityTarget, cfg::AbstractDict)
    n_warmup = Int(get(cfg, "n_warmup", 200))
    n_samples = Int(get(cfg, "n_samples", 400))
    prob = target.vec_unconstrained
    d = dimension(prob)
    x = copy(target.init_unconstrained)
    lp_x, g_x = logdensity_and_gradient(prob, x)
    step = 0.05 / (max(d, 1)^0.25)

    function _step(x, lp_x, g_x, h)
        gn = norm(g_x)
        g_safe = gn > 1e4 ? g_x .* (1e4 / gn) : g_x
        mean_f = x .+ (0.5 * h * h) .* g_safe
        x_prop = mean_f .+ h .* randn(rng, d)
        lp_p, g_p = logdensity_and_gradient(prob, x_prop)
        if !(isfinite(lp_p) && all(isfinite, g_p))
            return x, lp_x, g_x, false
        end
        gnp = norm(g_p)
        gp_safe = gnp > 1e4 ? g_p .* (1e4 / gnp) : g_p
        mean_b = x_prop .+ (0.5 * h * h) .* gp_safe
        log_qf = -0.5 * sum(abs2, x_prop .- mean_f) / (h * h)
        log_qb = -0.5 * sum(abs2, x .- mean_b) / (h * h)
        if log(rand(rng)) < (lp_p + log_qb) - (lp_x + log_qf)
            return x_prop, lp_p, g_p, true
        end
        return x, lp_x, g_x, false
    end

    for t in 1:n_warmup
        x, lp_x, g_x, acc = _step(x, lp_x, g_x, step)
        step = clamp(step * exp((0.5 / sqrt(t + 10.0)) * ((acc ? 1.0 : 0.0) - 0.574)), 1e-5, 2.0)
    end

    draws = Matrix{Float64}(undef, n_samples, d)
    lps = Vector{Float64}(undef, n_samples)
    accepted = 0
    t0 = time_ns()
    for t in 1:n_samples
        x, lp_x, g_x, acc = _step(x, lp_x, g_x, step)
        accepted += acc ? 1 : 0
        draws[t, :] = x
        lps[t] = lp_x
    end
    elapsed = max((time_ns() - t0) / 1e9, 1e-6)
    return SamplerResult(
        draws, lps, prob.n_lp_evals, prob.n_grad_evals, elapsed;
        diagnostics=Dict{String,Any}("accept_rate" => round(accepted / n_samples; digits=3)),
    )
end
