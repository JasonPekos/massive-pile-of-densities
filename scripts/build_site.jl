#!/usr/bin/env julia
# Build the static GitHub Pages gallery + 2x2 Model Inspector site into `site/`.
#
# Usage:
#   julia --project=. scripts/build_site.jl          # uses cached benchmarks.json if present
#   julia --project=. scripts/build_site.jl --bench  # forces fresh smoke benchmarks & writes benchmarks.json

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

using JSON
using Random
using Dates
using Wren
using DensityPile

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))

function _extract_wren_snippet(full_code::AbstractString)
    # Grab from the first `@wren` block through its matching `end` (column 0 `end`).
    lines = split(full_code, '\n')
    start_idx = findfirst(l -> startswith(strip(l), "@wren"), lines)
    start_idx === nothing && return full_code
    end_idx = findnext(l -> strip(l) == "end" && !startswith(l, " "), lines, start_idx + 1)
    end_idx === nothing && return full_code
    return join(lines[start_idx:end_idx], '\n')
end

function _similarity_score(a::AbstractDict, b::AbstractDict)
    pa = Set(String.(get(a, "pathologies", Any[])))
    pb = Set(String.(get(b, "pathologies", Any[])))
    u = length(union(pa, pb))
    jacc = u == 0 ? 0.0 : length(intersect(pa, pb)) / u
    dom_bonus = get(a, "domain", "") == get(b, "domain", "") ? 0.25 : 0.0
    tier_bonus = get(a, "tier", -1) == get(b, "tier", -2) ? 0.1 : 0.0
    return jacc + dom_bonus + tier_bonus
end

function _generic_viz_fallback(model, seed::Int=999)
    rng = Xoshiro(seed)
    lps = Float64[]
    for _ in 1:60
        res = Wren.simulate(model, Wren.FromPrior(rng))
        lj = Wren.logjoint(res)
        isfinite(lj) && push!(lps, round(lj; digits=3))
    end
    return Dict(
        "kind" => "generic_prior_lp",
        "title" => "Prior Predictive Log-Joint Distribution",
        "prior_lps" => lps,
    )
end

function main()
    force_bench = "--bench" in ARGS
    dirs = discover_models(REPO_ROOT)
    models_payload = Dict{String,Any}[]

    for d in dirs
        entry = load_model_entry(d)
        println("Building site payload for $(entry.id)...")

        bench_path = joinpath(d, "benchmarks.json")
        nuts_chain = nothing
        bench_data = if force_bench || !isfile(bench_path)
            println("  -> Running smoke benchmarks (NUTS, MALA, RWMH, PT-RWMH)...")
            bd, chn = Base.invokelatest(run_smoke_benchmarks, entry.model)
            nuts_chain = chn
            write(bench_path, JSON.json(bd, 2) * "\n")
            bd
        else
            println("  -> Using cached benchmarks.json (pass --bench to refresh)")
            JSON.parsefile(bench_path; dicttype=Dict{String,Any})
        end

        # Optional per-model visualization payload (`models/<id>/viz.jl`)
        viz_path = joinpath(d, "viz.jl")
        viz_data = if isfile(viz_path)
            Base.include(entry.mod, viz_path)
            viz_fn = Base.invokelatest(getfield, entry.mod, :viz_payload)
            # If cached benchmarks were used, optionally run a tiny 120-step NUTS pass just for draw overlays
            if nuts_chain === nothing && Bool(get(entry.meta, "differentiable", false))
                try
                    nuts_chain = Base.invokelatest(
                        Wren.nuts,
                        Xoshiro(2027),
                        entry.model,
                        120,
                        1;
                        adtype=AutoForwardDiff(),
                        progress=false,
                    )
                catch
                    nuts_chain = nothing
                end
            end
            Base.invokelatest(viz_fn, entry.model, entry.data, nuts_chain)
        else
            Base.invokelatest(_generic_viz_fallback, entry.model)
        end

        dag = extract_dag(entry.model)
        dag_mmd = isfile(joinpath(d, "dag.mmd")) ? read(joinpath(d, "dag.mmd"), String) : dag_to_mermaid(dag)
        dag_dict = isfile(joinpath(d, "dag.json")) ? JSON.parsefile(joinpath(d, "dag.json"); dicttype=Dict{String,Any}) : dag_to_dict(dag)
        layout_path = joinpath(d, "dag_layout.json")
        dag_layout = if isfile(layout_path)
            lay = JSON.parsefile(layout_path; dicttype=Dict{String,Any})
            ok, lmsgs = verify_dag_layout(dag, lay)
            ok || error("dag_layout.json failed IR equivalence for $(entry.id): $(join(lmsgs, "; "))")
            lay
        else
            nothing
        end

        full_code = read(joinpath(d, "model.jl"), String)
        wren_code = _extract_wren_snippet(full_code)
        meta_raw = read(joinpath(d, "meta.json"), String)

        push!(
            models_payload,
            Dict(
                "id" => entry.id,
                "meta" => entry.meta,
                "meta_raw" => meta_raw,
                "dimension" => Int(get(bench_data, "dimension", 0)),
                "code_wren" => wren_code,
                "code_full" => full_code,
                "dag_mmd" => dag_mmd,
                "dag" => dag_dict,
                "dag_layout" => dag_layout,
                "benchmarks" => bench_data,
                "viz" => viz_data,
            ),
        )
    end

    # Attach similar-problem recommendations for every model
    for m in models_payload
        scored = Tuple{Float64,Dict{String,Any}}[]
        for other in models_payload
            other["id"] == m["id"] && continue
            s = _similarity_score(m["meta"], other["meta"])
            shared = sort!(collect(intersect(
                Set(String.(get(m["meta"], "pathologies", Any[]))),
                Set(String.(get(other["meta"], "pathologies", Any[]))),
            )))
            push!(
                scored,
                (
                    s,
                    Dict(
                        "id" => other["id"],
                        "name" => other["meta"]["name"],
                        "domain" => other["meta"]["domain"],
                        "tier" => other["meta"]["tier"],
                        "shared_pathologies" => shared,
                        "score" => round(s; digits=2),
                    ),
                ),
            )
        end
        sort!(scored; by=first, rev=true)
        m["similar"] = [last(x) for x in scored[1:min(end, 4)]]
    end

    site_dir = joinpath(REPO_ROOT, "site")
    web_dir = joinpath(REPO_ROOT, "web")
    mkpath(site_dir)

    # Copy static frontend assets
    for fname in readdir(web_dir)
        cp(joinpath(web_dir, fname), joinpath(site_dir, fname); force=true)
    end

    bundle = Dict(
        "repo_name" => "massive-pile-of-densities",
        "repo_url" => "https://github.com/JasonPekos/massive-pile-of-densities",
        "generated_at" => Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
        "wren_version" => string(pkgversion(Wren)),
        "models" => models_payload,
    )

    json_str = JSON.json(bundle)
    write(joinpath(site_dir, "data.json"), json_str * "\n")
    write(joinpath(site_dir, "data.js"), "window.__DENSITY_PILE_DATA__ = " * json_str * ";\n")
    println("Site built cleanly into $(site_dir) ($(length(models_payload)) models).")
end

main()
