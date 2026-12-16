# Plugin-driven multi-sampler benchmark runner.
#
# Automatically discovers all sampler plugins under `samplers/<id>/`, checks
# capability compatibility against each model's `DensityTarget`, runs compatible
# samplers, and records ESS, samples/sec, ESS/sec, and hardware-independent
# `n_lp_evals` / `n_grad_evals` / `ess_per_eval`.

using Statistics: mean, std, median

function _chain_ess_summary(draws_mat::AbstractMatrix{Float64})
    n, d = size(draws_mat)
    n < 8 && return (min_ess=Float64(n), median_ess=Float64(n), max_ess=Float64(n))
    raw = MCMCDiagnosticTools.ess(reshape(draws_mat, n, 1, d))
    esses = [isfinite(v) && v > 0 ? clamp(Float64(v), 1.0, Float64(n)) : 1.0 for v in raw]
    return (
        min_ess=minimum(esses),
        median_ess=median(esses),
        max_ess=maximum(esses),
    )
end

const _DEFAULT_REPO_ROOT = normpath(joinpath(@__DIR__, ".."))

"""
    run_smoke_benchmarks(model::Model; repo_root, support, differentiable, n_warmup, n_samples, seed)

Run every compatible sampler plugin under `<repo_root>/samplers/` on `model`,
recording incompatible samplers cleanly as `"status": "unsupported"`.
"""
function run_smoke_benchmarks(
    model::Model;
    repo_root::AbstractString=_DEFAULT_REPO_ROOT,
    support::String="continuous",
    differentiable::Bool=true,
    n_warmup::Int=200,
    n_samples::Int=400,
    seed::Int=2026,
)
    target = build_density_target(model; support, differentiable, seed)
    plugins = discover_samplers(repo_root)

    samplers_out = Dict{String,Any}[]
    lp_traces = Dict{String,Any}()
    nuts_chain = nothing

    for (idx, plugin) in enumerate(plugins)
        m = plugin.meta
        compat, reason = is_compatible(plugin, target)
        if !compat
            push!(
                samplers_out,
                Dict(
                    "id" => plugin.id,
                    "name" => m["name"],
                    "short_name" => m["short_name"],
                    "family" => m["family"],
                    "tier" => m["tier"],
                    "status" => "unsupported",
                    "reason" => reason,
                ),
            )
            continue
        end

        try
            res = run_sampler_plugin(plugin, target; n_warmup, n_samples, seed=seed + idx)
            if plugin.id == "nuts" && res.extra_chain !== nothing
                nuts_chain = res.extra_chain
            end

            # Prefer precomputed ESS if sampler provided one (e.g. Wren.ess for NUTS), else Geyer ESS
            min_e, med_e = if haskey(res.diagnostics, "min_ess") && haskey(res.diagnostics, "median_ess")
                Float64(res.diagnostics["min_ess"]), Float64(res.diagnostics["median_ess"])
            else
                es = _chain_ess_summary(res.draws)
                es.min_ess, es.median_ess
            end

            n_actual = size(res.draws, 1)
            el = max(res.elapsed_sec, 1e-6)
            entry = Dict{String,Any}(
                "id" => plugin.id,
                "name" => m["name"],
                "short_name" => m["short_name"],
                "family" => m["family"],
                "tier" => m["tier"],
                "n_samples" => n_actual,
                "elapsed_sec" => round(el; digits=4),
                "samples_per_sec" => round(n_actual / el; digits=2),
                "min_ess" => round(min_e; digits=2),
                "median_ess" => round(med_e; digits=2),
                "ess_per_sec" => round(med_e / el; digits=2),
                "n_lp_evals" => res.n_lp_evals,
                "n_grad_evals" => res.n_grad_evals,
                "status" => "ok",
            )
            if res.n_lp_evals > 0
                entry["ess_per_1k_evals"] = round(1000.0 * med_e / res.n_lp_evals; digits=3)
            end
            for (dk, dv) in res.diagnostics
                dk in ("min_ess", "median_ess") && continue
                entry[dk] = dv
            end
            push!(samplers_out, entry)

            if !isempty(res.lp_trace)
                lp_traces[m["short_name"]] = round.(res.lp_trace[1:min(end, 200)]; digits=3)
            end
        catch err
            push!(
                samplers_out,
                Dict(
                    "id" => plugin.id,
                    "name" => m["name"],
                    "short_name" => m["short_name"],
                    "family" => m["family"],
                    "tier" => m["tier"],
                    "status" => "error",
                    "reason" => sprint(showerror, err),
                ),
            )
        end
    end

    bench_dict = Dict(
        "note" => "Plugin smoke benchmark ($n_samples post-warmup draws, seed=$seed). Treat single-chain ESS on multimodal targets with caution.",
        "dimension" => target.dim,
        "support" => support,
        "differentiable" => differentiable,
        "n_warmup" => n_warmup,
        "n_samples" => n_samples,
        "samplers" => samplers_out,
        "lp_traces" => lp_traces,
    )
    return bench_dict, nuts_chain
end
