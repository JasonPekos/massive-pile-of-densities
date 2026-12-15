#!/usr/bin/env julia
# Incremental sampler benchmark runner for CI & agent PRs:
# Runs ONE sampler plugin (`samplers/<id>/`) across all compatible models and
# upserts its result into each model's cached benchmarks.json without re-running
# existing samplers!
#
# Usage:
#   julia --project=. scripts/run_sampler.jl dag_block_gibbs

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

using JSON
using DensityPile

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))

function _bench_path_for(entry::ModelEntry)
    if entry.variant_id == "default"
        return joinpath(entry.problem_dir, "benchmarks.json")
    else
        bdir = joinpath(entry.problem_dir, "benchmarks")
        mkpath(bdir)
        return joinpath(bdir, "$(entry.variant_id).json")
    end
end

function main()
    isempty(ARGS) && error("Usage: julia --project=. scripts/run_sampler.jl <sampler_id>")
    target_sid = ARGS[1]
    plugins = discover_samplers(REPO_ROOT)
    idx = findfirst(p -> p.id == target_sid, plugins)
    idx === nothing && error("Unknown sampler '$target_sid'. Available: $(join([p.id for p in plugins], ", "))")
    plugin = plugins[idx]
    m = plugin.meta

    for pd in discover_problems(REPO_ROOT)
        for entry in load_problem_entries(pd)
            supp = String(get(entry.meta, "support", "continuous"))
            is_diff = Bool(get(entry.meta, "differentiable", true))
            target = Base.invokelatest(build_density_target, entry.model; id=entry.id, support=supp, differentiable=is_diff)
            compat, reason = is_compatible(plugin, target)

            bpath = _bench_path_for(entry)
            bench = isfile(bpath) ? JSON.parsefile(bpath; dicttype=Dict{String,Any}) : Dict{String,Any}(
                "note" => "Plugin smoke benchmark",
                "dimension" => target.dim,
                "samplers" => Any[],
                "lp_traces" => Dict{String,Any}(),
            )

            rec = if !compat
                println("[SKIP] $(entry.id): $reason")
                Dict{String,Any}(
                    "id" => plugin.id,
                    "name" => m["name"],
                    "short_name" => m["short_name"],
                    "family" => m["family"],
                    "tier" => m["tier"],
                    "status" => "unsupported",
                    "reason" => reason,
                )
            else
                n_warm, n_samp = (entry.problem_id == "birthday_gp" && entry.variant_id != "marginal") ? (60, 100) : (150, 300)
                res = Base.invokelatest(run_sampler_plugin, plugin, target; n_warmup=n_warm, n_samples=n_samp, seed=2026 + idx)
                es = DensityPile._chain_ess_summary(res.draws)
                el = max(res.elapsed_sec, 1e-6)
                n_actual = size(res.draws, 1)
                println("[DONE] $(entry.id): med_ess=$(round(es.median_ess; digits=2)), samp/s=$(round(n_actual / el; digits=1)), lp_evals=$(res.n_lp_evals)")
                r = Dict{String,Any}(
                    "id" => plugin.id,
                    "name" => m["name"],
                    "short_name" => m["short_name"],
                    "family" => m["family"],
                    "tier" => m["tier"],
                    "n_samples" => n_actual,
                    "elapsed_sec" => round(el; digits=4),
                    "samples_per_sec" => round(n_actual / el; digits=2),
                    "min_ess" => round(es.min_ess; digits=2),
                    "median_ess" => round(es.median_ess; digits=2),
                    "ess_per_sec" => round(es.median_ess / el; digits=2),
                    "n_lp_evals" => res.n_lp_evals,
                    "n_grad_evals" => res.n_grad_evals,
                    "status" => "ok",
                )
                if res.n_lp_evals > 0
                    r["ess_per_1k_evals"] = round(1000.0 * es.median_ess / res.n_lp_evals; digits=3)
                end
                for (dk, dv) in res.diagnostics
                    dk in ("min_ess", "median_ess") && continue
                    r[dk] = dv
                end
                r
            end

            # Upsert by `id` or `short_name`
            samplers_list = Any[s for s in get(bench, "samplers", Any[]) if get(s, "id", "") != plugin.id && get(s, "short_name", "") != m["short_name"]]
            push!(samplers_list, rec)
            bench["samplers"] = samplers_list
            write(bpath, JSON.json(bench, 2) * "\n")
        end
    end
    println("Updated benchmarks across all models for sampler '$(plugin.id)'.")
end

main()
