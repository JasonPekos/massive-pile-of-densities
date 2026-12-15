using Random
using LogDensityProblems: dimension, logdensity
using DensityPile: DensityTarget, SamplerResult

function sample_target(rng::AbstractRNG, target::DensityTarget, cfg::AbstractDict)
    n_warmup = Int(get(cfg, "n_warmup", 200))
    n_samples = Int(get(cfg, "n_samples", 400))
    prob = target.vec_unconstrained
    d = dimension(prob)
    betas = [1.0, 0.45, 0.2, 0.08]
    L = length(betas)
    xs = [copy(target.init_unconstrained) .+ 0.1 .* randn(rng, d) for _ in 1:L]
    lps_cur = [logdensity(prob, xs[j]) for j in 1:L]
    steps = [2.38 / sqrt(max(d, 1)) * (0.25 / sqrt(betas[j])) for j in 1:L]

    for t in 1:n_warmup
        for j in 1:L
            xp = xs[j] .+ steps[j] .* randn(rng, d)
            lpp = logdensity(prob, xp)
            acc = isfinite(lpp) && (log(rand(rng)) < betas[j] * (lpp - lps_cur[j]))
            if acc
                xs[j], lps_cur[j] = xp, lpp
            end
            steps[j] = clamp(steps[j] * exp((0.5 / sqrt(t + 10.0)) * ((acc ? 1.0 : 0.0) - 0.234)), 1e-4, 5.0)
        end
        for j in 1:(L - 1)
            ls = (betas[j] - betas[j + 1]) * (lps_cur[j + 1] - lps_cur[j])
            if isfinite(ls) && log(rand(rng)) < ls
                xs[j], xs[j + 1] = xs[j + 1], xs[j]
                lps_cur[j], lps_cur[j + 1] = lps_cur[j + 1], lps_cur[j]
            end
        end
    end

    draws = Matrix{Float64}(undef, n_samples, d)
    lps = Vector{Float64}(undef, n_samples)
    accepted = 0
    t0 = time_ns()
    for t in 1:n_samples
        for j in 1:L
            xp = xs[j] .+ steps[j] .* randn(rng, d)
            lpp = logdensity(prob, xp)
            if isfinite(lpp) && (log(rand(rng)) < betas[j] * (lpp - lps_cur[j]))
                xs[j], lps_cur[j] = xp, lpp
                j == 1 && (accepted += 1)
            end
        end
        for j in 1:(L - 1)
            ls = (betas[j] - betas[j + 1]) * (lps_cur[j + 1] - lps_cur[j])
            if isfinite(ls) && log(rand(rng)) < ls
                xs[j], xs[j + 1] = xs[j + 1], xs[j]
                lps_cur[j], lps_cur[j + 1] = lps_cur[j + 1], lps_cur[j]
            end
        end
        draws[t, :] = xs[1]
        lps[t] = lps_cur[1]
    end
    elapsed = max((time_ns() - t0) / 1e9, 1e-6)
    return SamplerResult(
        draws, lps, prob.n_lp_evals, prob.n_grad_evals, elapsed;
        diagnostics=Dict{String,Any}("accept_rate" => round(accepted / n_samples; digits=3)),
    )
end
