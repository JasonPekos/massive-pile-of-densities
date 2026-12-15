using Random
using Statistics: median
using Wren
using ForwardDiff
using DensityPile: DensityTarget, SamplerResult

function sample_target(rng::AbstractRNG, target::DensityTarget, cfg::AbstractDict)
    n_samples = Int(get(cfg, "n_samples", 400))
    t0 = time_ns()
    chn = Wren.nuts(
        rng,
        target.model,
        n_samples,
        1;
        adtype=AutoForwardDiff(),
        progress=false,
    )
    elapsed = max((time_ns() - t0) / 1e9, 1e-6)

    # Extract constrained parameter matrix (n_samples, dim) for universal verifier checks
    p_keys = collect(keys(Wren.parameters(Wren.simulate(target.model, Wren.FromPrior(rng)))))
    draws = Matrix{Float64}(undef, n_samples, target.dim)
    for i in 1:n_samples
        col = 1
        for vn in p_keys
            val = chn[vn][i, 1]
            if val isa AbstractArray
                for x in val
                    draws[i, col] = Float64(x)
                    col += 1
                end
            else
                draws[i, col] = Float64(val)
                col += 1
            end
        end
    end

    ess_tbl = Wren.ess(chn)
    ess_vals = Float64[]
    for v in values(ess_tbl)
        if v isa Number && isfinite(v)
            push!(ess_vals, Float64(v))
        elseif v isa AbstractArray
            for x in v
                isfinite(x) && push!(ess_vals, Float64(x))
            end
        end
    end
    min_e = isempty(ess_vals) ? 1.0 : minimum(ess_vals)
    med_e = isempty(ess_vals) ? 1.0 : median(ess_vals)

    return SamplerResult(
        draws,
        Float64[],
        0,
        0,
        elapsed;
        diagnostics=Dict{String,Any}("min_ess" => min_e, "median_ess" => med_e),
        extra_chain=chn,
    )
end
