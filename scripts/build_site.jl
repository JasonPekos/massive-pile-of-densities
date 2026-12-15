#!/usr/bin/env julia
# Build the static GitHub Pages Gallery (1 card per Problem, with Variant Switcher
# inside the 2x2 Model Inspector) into `site/`.
#
# Usage:
#   julia --project=. scripts/build_site.jl          # uses cached benchmarks if present
#   julia --project=. scripts/build_site.jl --bench  # forces fresh smoke benchmarks

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

using JSON
using Random
using Dates
using Wren
using DensityPile

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))

function _extract_wren_snippet(full_code::AbstractString)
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

function _bench_path_for(entry::ModelEntry)
    if entry.variant_id == "default"
        return joinpath(entry.problem_dir, "benchmarks.json")
    else
        bdir = joinpath(entry.problem_dir, "benchmarks")
        mkpath(bdir)
        return joinpath(bdir, "$(entry.variant_id).json")
    end
end

function _call_viz_payload(mod::Module, model, data, nuts_chain, config)
    viz_fn = Base.invokelatest(getfield, mod, :viz_payload)
    if Base.invokelatest(hasmethod, viz_fn, Tuple{Any,AbstractDict,Any,AbstractDict})
        return Base.invokelatest(viz_fn, model, data, nuts_chain, config)
    else
        return Base.invokelatest(viz_fn, model, data, nuts_chain)
    end
end

function main()
    force_bench = "--bench" in ARGS
    pdirs = discover_problems(REPO_ROOT)
    problems_payload = Dict{String,Any}[]
    loaded_viz_dirs = Set{String}()

    for pd in pdirs
        entries = load_problem_entries(pd)
        first_e = entries[1]
        variants_out = Dict{String,Any}[]

        for entry in entries
            println("Building site payload for $(entry.id)...")
            bench_path = _bench_path_for(entry)
            nuts_chain = nothing
            bench_data = if force_bench || !isfile(bench_path)
                n_warm, n_samp = (entry.problem_id == "birthday_gp" && entry.variant_id != "marginal") ? (80, 140) : (200, 400)
                is_diff = Bool(get(entry.meta, "differentiable", true))
                supp = String(get(entry.meta, "support", "continuous"))
                println("  -> Running plugin benchmarks (support=$supp, differentiable=$is_diff; n=$n_samp)...")
                bd, chn = Base.invokelatest(
                    run_smoke_benchmarks,
                    entry.model;
                    repo_root=REPO_ROOT,
                    support=supp,
                    differentiable=is_diff,
                    n_warmup=n_warm,
                    n_samples=n_samp,
                )
                nuts_chain = chn
                write(bench_path, JSON.json(bd, 2) * "\n")
                bd
            else
                println("  -> Using cached $(relpath(bench_path, REPO_ROOT))")
                JSON.parsefile(bench_path; dicttype=Dict{String,Any})
            end

            viz_path = joinpath(entry.variant_dir, "viz.jl")
            viz_data = if isfile(viz_path)
                if !(entry.variant_dir in loaded_viz_dirs)
                    Base.include(entry.mod, viz_path)
                    push!(loaded_viz_dirs, entry.variant_dir)
                end
                if nuts_chain === nothing && Bool(get(entry.meta, "differentiable", false))
                    try
                        n_draw = (entry.problem_id == "birthday_gp" && entry.variant_id != "marginal") ? 40 : 80
                        quick_warmup = Wren.DynamicHMC.default_warmup_stages(;
                            init_steps=25, middle_steps=40, doubling_stages=2, terminating_steps=25,
                        )
                        nuts_chain = Base.invokelatest(
                            Wren.nuts,
                            Xoshiro(2027),
                            entry.model,
                            n_draw,
                            1;
                            adtype=AutoForwardDiff(),
                            progress=false,
                            warmup_stages=quick_warmup,
                            algorithm=Wren.DynamicHMC.NUTS(; max_depth=8),
                        )
                    catch
                        nuts_chain = nothing
                    end
                end
                _call_viz_payload(entry.mod, entry.model, entry.data, nuts_chain, entry.config)
            else
                Base.invokelatest(_generic_viz_fallback, entry.model)
            end

            dag = extract_dag(entry.model)
            dag_mmd = isfile(joinpath(entry.variant_dir, "dag.mmd")) ?
                read(joinpath(entry.variant_dir, "dag.mmd"), String) : dag_to_mermaid(dag)
            dag_dict = isfile(joinpath(entry.variant_dir, "dag.json")) ?
                JSON.parsefile(joinpath(entry.variant_dir, "dag.json"); dicttype=Dict{String,Any}) : dag_to_dict(dag)

            layout_path = joinpath(entry.variant_dir, "dag_layout.json")
            dag_layout = if isfile(layout_path)
                lay = JSON.parsefile(layout_path; dicttype=Dict{String,Any})
                ok, lmsgs = verify_dag_layout(dag, lay)
                ok || error("dag_layout.json failed IR equivalence for $(entry.id): $(join(lmsgs, "; "))")
                lay
            else
                nothing
            end

            model_rel = relpath(joinpath(entry.variant_dir, "model.jl"), REPO_ROOT)
            meta_rel = relpath(joinpath(entry.problem_dir, "meta.json"), REPO_ROOT)
            full_code = read(joinpath(entry.variant_dir, "model.jl"), String)
            wren_code = _extract_wren_snippet(full_code)

            push!(
                variants_out,
                Dict(
                    "id" => entry.variant_id,
                    "full_id" => entry.id,
                    "label" => entry.variant_label,
                    "relation" => entry.relation,
                    "reference_variant" => entry.reference_variant,
                    "suites" => entry.suites,
                    "config" => entry.config,
                    "dimension" => Int(get(bench_data, "dimension", 0)),
                    "description" => get(entry.meta, "description", ""),
                    "pathologies" => get(entry.meta, "pathologies", Any[]),
                    "model_rel_path" => model_rel,
                    "meta_rel_path" => meta_rel,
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

        all_suites = sort!(unique(vcat([v["suites"] for v in variants_out]...)))
        meta_raw = read(joinpath(first_e.problem_dir, "meta.json"), String)

        push!(
            problems_payload,
            Dict(
                "id" => first_e.problem_id,
                "meta" => first_e.problem_meta,
                "meta_raw" => meta_raw,
                "suites" => all_suites,
                "default_variant" => variants_out[1]["id"],
                "variants" => variants_out,
            ),
        )
    end

    # Problem-level similar recommendations
    for p in problems_payload
        scored = Tuple{Float64,Dict{String,Any}}[]
        for other in problems_payload
            other["id"] == p["id"] && continue
            s = _similarity_score(p["meta"], other["meta"])
            shared = sort!(collect(intersect(
                Set(String.(get(p["meta"], "pathologies", Any[]))),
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
        p["similar"] = [last(x) for x in scored[1:min(end, 4)]]
    end

    site_dir = joinpath(REPO_ROOT, "site")
    web_dir = joinpath(REPO_ROOT, "web")
    mkpath(site_dir)
    for fname in readdir(web_dir)
        cp(joinpath(web_dir, fname), joinpath(site_dir, fname); force=true)
    end

    bundle = Dict(
        "repo_name" => "massive-pile-of-densities",
        "repo_url" => "https://github.com/JasonPekos/massive-pile-of-densities",
        "generated_at" => Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
        "wren_version" => string(pkgversion(Wren)),
        "problems" => problems_payload,
    )

    _sanitize_json(x::Float64) = isfinite(x) ? x : nothing
    _sanitize_json(x::AbstractVector) = [_sanitize_json(v) for v in x]
    _sanitize_json(x::AbstractDict) = Dict(k => _sanitize_json(v) for (k, v) in x)
    _sanitize_json(x) = x

    json_str = JSON.json(_sanitize_json(bundle))
    write(joinpath(site_dir, "data.json"), json_str * "\n")
    write(joinpath(site_dir, "data.js"), "window.__DENSITY_PILE_DATA__ = " * json_str * ";\n")
    n_vars = sum(length(p["variants"]) for p in problems_payload)
    println("Site built cleanly into $(site_dir) ($(length(problems_payload)) problems, $(n_vars) variants).")
end

main()
