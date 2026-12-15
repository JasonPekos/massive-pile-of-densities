using Random
using Wren
using DensityPile: DensityTarget, SamplerResult

function _flatten_vnt(vnt)
    vals = Float64[]
    for v in values(vnt)
        if v isa AbstractArray
            for x in v; push!(vals, Float64(x)); end
        else
            push!(vals, Float64(v))
        end
    end
    return vals
end

function sample_target(rng::AbstractRNG, target::DensityTarget, cfg::AbstractDict)
    n_warmup = Int(get(cfg, "n_warmup", 200))
    n_samples = Int(get(cfg, "n_samples", 400))
    m = target.model

    cur = Wren.simulate(m, Wren.FromPrior(rng))
    ll_cur = Wren.loglikelihood(cur)
    lj_cur = Wren.logjoint(cur)
    n_evals = 1

    for _ in 1:n_warmup
        prop = Wren.simulate(m, Wren.FromPrior(rng))
        n_evals += 1
        ll_p = Wren.loglikelihood(prop)
        if isfinite(ll_p) && log(rand(rng)) < (ll_p - ll_cur)
            cur, ll_cur, lj_cur = prop, ll_p, Wren.logjoint(prop)
        end
    end

    draws = Matrix{Float64}(undef, n_samples, target.dim)
    lps = Vector{Float64}(undef, n_samples)
    accepted = 0
    t0 = time_ns()
    for t in 1:n_samples
        prop = Wren.simulate(m, Wren.FromPrior(rng))
        n_evals += 1
        ll_p = Wren.loglikelihood(prop)
        if isfinite(ll_p) && log(rand(rng)) < (ll_p - ll_cur)
            cur, ll_cur, lj_cur = prop, ll_p, Wren.logjoint(prop)
            accepted += 1
        end
        draws[t, :] = _flatten_vnt(Wren.parameters(cur))
        lps[t] = lj_cur
    end
    elapsed = max((time_ns() - t0) / 1e9, 1e-6)
    return SamplerResult(
        draws, lps, n_evals, 0, elapsed;
        diagnostics=Dict{String,Any}("accept_rate" => round(accepted / n_samples; digits=3)),
    )
end
