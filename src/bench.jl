using Statistics: median

function _ess(result)
    d = result.diagnostics
    if haskey(d, "min_ess") && haskey(d, "median_ess")
        return d["min_ess"], d["median_ess"]
    end
    n, dim = size(result.draws)
    n < 8 && return n, n
    raw = MCMCDiagnosticTools.ess(reshape(result.draws, n, 1, dim))
    values = [isfinite(v) ? clamp(v, 1, n) : 1.0 for v in raw]
    return minimum(values), median(values)
end

function _metrics(result)
    low, mid = _ess(result)
    n = size(result.draws, 1)
    seconds = max(result.elapsed_sec, 1e-6)
    evals = result.n_lp_evals
    row = merge(result.diagnostics, Dict(
        "status" => "ok", "n_samples" => n,
        "elapsed_sec" => round(seconds; digits=4),
        "samples_per_sec" => round(n / seconds; digits=2),
        "min_ess" => round(low; digits=2), "median_ess" => round(mid; digits=2),
        "ess_per_sec" => round(mid / seconds; digits=2),
        "n_lp_evals" => evals, "n_grad_evals" => result.n_grad_evals,
    ))
    if evals > 0
        row["ess_per_1k_evals"] = round(1000 * mid / evals; digits=3)
    end
    return row
end

function run_smoke_benchmarks(model; repo_root=dirname(@__DIR__), plugins=discover_samplers(repo_root),
                              support="continuous", differentiable=true, seed=2026,
                              n_warmup=200, n_samples=400, sampler_id=nothing)
    target = build_density_target(model; support, differentiable, seed)
    rows = Dict{String,Any}[]
    traces = Dict{String,Any}()
    chain = nothing
    for (i, plugin) in enumerate(plugins)
        !isnothing(sampler_id) && plugin.id != sampler_id && continue
        meta = plugin.meta
        row = Dict{String,Any}(k => meta[k] for k in ("id", "name", "short_name", "family", "tier"))
        push!(rows, row)
        compatible, reason = is_compatible(plugin, target)
        if !compatible
            row["status"], row["reason"] = "unsupported", reason
            continue
        end

        # A failed plugin should leave the rest of a gallery run usable.
        result = try
            run_sampler_plugin(plugin, target; n_warmup, n_samples, seed=seed + i)
        catch err
            (err isa InterruptException || !isnothing(sampler_id)) && rethrow()
            row["status"], row["reason"] = "error", sprint(showerror, err)
            continue
        end
        merge!(row, _metrics(result))
        plugin.id == "nuts" && (chain = result.extra_chain)
        if !isempty(result.lp_trace)
            traces[meta["short_name"]] = round.(first(result.lp_trace, 200); digits=3)
        end
    end

    return Dict(
        "note" => "Plugin smoke benchmark ($n_samples post-warmup draws, seed=$seed). Treat single-chain ESS on multimodal targets with caution.",
        "dimension" => target.dim, "support" => support, "differentiable" => differentiable,
        "n_warmup" => n_warmup, "n_samples" => n_samples, "samplers" => rows, "lp_traces" => traces,
    ), chain
end

"""Refresh all benchmarks for an entry or replace one sampler and its trace."""
function benchmark!(entry, plugins; sampler_id=nothing)
    path = generated_bench_path(entry)
    short = entry.problem_id == "birthday_gp" && entry.variant_id != "marginal"
    update = !isnothing(sampler_id) && isfile(path)
    old = update ? JSON.parsefile(path; dicttype=Dict{String,Any}) : Dict()
    bench, chain = run_smoke_benchmarks(entry.model; plugins, sampler_id,
        support=entry.meta["support"], differentiable=entry.meta["differentiable"],
        n_warmup=get(old, "n_warmup", short ? 80 : 200), n_samples=get(old, "n_samples", short ? 140 : 400))
    if update
        # Early cache entries only have a short name.
        row = only(bench["samplers"])
        traces = old["lp_traces"]
        filter!(old["samplers"]) do previous
            name = previous["short_name"]
            matches = get(previous, "id", nothing) == sampler_id || name == row["short_name"]
            matches && delete!(traces, name)
            return !matches
        end
        push!(old["samplers"], row)
        merge!(traces, bench["lp_traces"])
        bench = old
    end
    mkpath(dirname(path))
    write(path, JSON.json(bench, 2) * "\n")
    return bench, chain
end
