#!/usr/bin/env julia
push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using Dates, DensityPile, JSON, Random, Wren

const ROOT = dirname(@__DIR__)

function wren_snippet(code)
    lines = split(code, '\n')
    start = findfirst(line -> startswith(strip(line), "@wren"), lines)
    isnothing(start) && return code
    stop = findnext(==("end"), lines, start + 1)
    return isnothing(stop) ? code : join(lines[start:stop], '\n')
end

function related(a, b)
    pa, pb = Set(get(a, "pathologies", [])), Set(get(b, "pathologies", []))
    shared = sort!(collect(intersect(pa, pb)))
    score = length(shared) / max(length(union(pa, pb)), 1)
    a["domain"] == b["domain"] && (score += 0.25)
    a["tier"] == b["tier"] && (score += 0.1)
    return (; id=b["id"], name=b["name"], domain=b["domain"], tier=b["tier"],
            shared_pathologies=shared, score=round(score; digits=2))
end

function preview_chain(entry)
    n = entry.problem_id == "birthday_gp" && entry.variant_id != "marginal" ? 40 : 80
    stages = Wren.DynamicHMC.default_warmup_stages(;
        init_steps=25, middle_steps=40, doubling_stages=2, terminating_steps=25)
    try
        return Wren.nuts(Xoshiro(2027), entry.model, n, 1; adtype=AutoForwardDiff(), progress=false,
                         warmup_stages=stages, algorithm=Wren.DynamicHMC.NUTS(; max_depth=8))
    catch err
        err isa InterruptException && rethrow()
        @warn "No posterior overlay for $(entry.id)" exception=err
        return nothing
    end
end

function visualization(entry, chain)
    if !isdefined(entry.mod, :viz_payload)
        rng = Xoshiro(999)
        values = [logjoint(simulate(entry.model, rng)) for _ in 1:60]
        return (; kind="generic_prior_lp", title="Prior Predictive Log-Joint Distribution",
                prior_lps=round.(filter(isfinite, values); digits=3))
    end
    if isnothing(chain) && entry.meta["differentiable"]
        chain = preview_chain(entry)
    end
    viz = entry.mod.viz_payload
    args = (entry.model, entry.data, chain)
    return applicable(viz, args..., entry.config) ? viz(args..., entry.config) : viz(args...)
end

function variant_payload(entry, plugins)
    println("Building ", entry.id)
    cache = generated_bench_path(entry)
    bench, chain = if "--bench" in ARGS || !isfile(cache)
        isempty(plugins) && append!(plugins, discover_samplers(ROOT))
        benchmark!(entry, plugins)
    else
        JSON.parsefile(cache), nothing
    end

    dag = extract_dag(entry.model)
    layout = nothing
    if isfile(dag_path(entry))
        layout = JSON.parsefile(dag_path(entry))
        ok, errors = verify_dag_layout(dag, layout)
        ok || error("$(entry.id) layout: $(join(errors, ", "))")
    end

    source = joinpath(entry.variant_dir, "model.jl")
    code = read(source, String)
    return (;
        id=entry.variant_id, full_id=entry.id, label=entry.variant_label,
        relation=entry.relation, reference_variant=entry.reference_variant,
        suites=entry.suites, config=entry.config, dimension=bench["dimension"],
        description=get(entry.meta, "description", ""), pathologies=get(entry.meta, "pathologies", []),
        model_rel_path=relpath(source, ROOT), meta_rel_path=relpath(joinpath(entry.problem_dir, "meta.json"), ROOT),
        code_wren=wren_snippet(code), code_full=code,
        dag_mmd=dag_to_mermaid(dag), dag=dag_to_dict(dag), dag_layout=layout,
        benchmarks=bench, viz=visualization(entry, chain),
    )
end

function problem_payload(dir, plugins)
    entries = load_problem_entries(dir)
    for entry in unique(e -> e.mod, entries)
        path = joinpath(entry.variant_dir, "viz.jl")
        isfile(path) && Base.include(entry.mod, path)
    end
    variants = [Base.invokelatest(variant_payload, entry, plugins) for entry in entries]
    suites = sort!(unique(vcat([v.suites for v in variants]...)))
    return (; id=first(entries).problem_id, meta=first(entries).problem_meta,
            meta_raw=read(joinpath(dir, "meta.json"), String), suites,
            default_variant=first(variants).id, variants)
end

function main()
    plugins = SamplerPlugin[]
    problems = [problem_payload(dir, plugins) for dir in discover_problems(ROOT)]
    payload = map(problems) do problem
        others = [related(problem.meta, p.meta) for p in problems if p.id != problem.id]
        sort!(others; by=p -> p.score, rev=true)
        (; problem..., similar=first(others, 4))
    end
    bundle = (; repo_name="massive-pile-of-densities",
              repo_url="https://github.com/JasonPekos/massive-pile-of-densities",
              generated_at=Dates.format(now(UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ"),
              wren_version=string(pkgversion(Wren)), problems=payload)

    site = mkpath(joinpath(ROOT, "site"))
    for path in readdir(joinpath(ROOT, "web"); join=true)
        cp(path, joinpath(site, basename(path)); force=true)
    end
    data = JSON.json(bundle; allownan=true, nan="null", inf="null", ninf="null")
    write(joinpath(site, "data.json"), data * "\n")
    write(joinpath(site, "data.js"), "window.__DENSITY_PILE_DATA__ = " * data * ";\n")
end

main()
