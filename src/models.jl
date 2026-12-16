"""One runnable model, including the problem data and any variant-specific settings."""
Base.@kwdef struct ModelEntry
    id::String
    problem_id::String
    variant_id::String
    variant_label::String
    relation::String
    reference_variant::Union{Nothing,String}
    suites::Vector{String}
    problem_dir::String
    variant_dir::String
    meta::Dict{String,Any}
    problem_meta::Dict{String,Any}
    config::Dict{String,Any}
    data::Dict{String,Any}
    mod::Module
    model::Model
end

function discover_problems(root)
    dirs = readdir(joinpath(root, "models"); join=true)
    return filter(dirs) do dir
        isfile(joinpath(dir, "meta.json")) &&
            (isfile(joinpath(dir, "model.jl")) || isdir(joinpath(dir, "variants")))
    end
end

function _load_isolated_module(path, tag)
    name = gensym(Symbol("Model_", replace(tag, r"[^A-Za-z0-9_]" => "_")))
    mod = Core.eval(DensityPile, :(module $name end))
    Base.include(mod, abspath(path))
    return mod
end

function _build_model(mod, data, config)
    # The methods defined by include may be newer than the caller's world age.
    return Base.invokelatest() do
        build = mod.build_model
        applicable(build, data, config) ? build(data, config) : build(data)
    end
end

function _variant_meta(problem, variant)
    meta = copy(problem)
    for key in ("description", "pathologies", "differentiable", "tier", "support",
                "verification", "has_observations")
        haskey(variant, key) && (meta[key] = variant[key])
    end
    meta["variant_id"] = variant["id"]
    meta["variant_label"] = get(variant, "label", variant["id"])
    return meta
end

"""Load each preset once, sharing the Julia module for presets that use the same file."""
function load_problem_entries(dir)
    problem = JSON.parsefile(joinpath(dir, "meta.json"); dicttype=Dict{String,Any})
    data = JSON.parsefile(joinpath(dir, "data.json"); dicttype=Dict{String,Any})
    name = basename(normpath(dir))
    modules = Dict{String,Module}()

    # A standalone model is a single default variant in the problem directory.
    flat = !haskey(problem, "variants")
    variants = flat ? [Dict("id" => "default", "label" => "Default")] : problem["variants"]
    entries = ModelEntry[]
    for variant in variants
        vid = variant["id"]
        path = flat ? dir : joinpath(dir, "variants", get(variant, "variant_dir", vid))
        id = flat ? name : "$name/$vid"
        mod = get!(modules, path) do
            _load_isolated_module(joinpath(path, "model.jl"), id)
        end
        config = get(variant, "config", Dict{String,Any}())
        model = _build_model(mod, data, config)
        model isa Model || error("$id: build_model must return a Wren model")

        push!(entries, ModelEntry(;
            id, problem_id=name, variant_id=vid, variant_label=get(variant, "label", vid),
            relation=get(variant, "relation", "canonical"),
            reference_variant=get(variant, "reference_variant", nothing),
            suites=get(flat ? problem : variant, "suites", ["core"]),
            problem_dir=dir, variant_dir=path,
            meta=flat ? problem : _variant_meta(problem, variant), problem_meta=problem,
            config, data, mod, model,
        ))
    end
    return entries
end

discover_models(root) = discover_problems(root)
load_model_entry(dir) = first(load_problem_entries(dir))

_repo_root_from_entry(entry) = normpath(joinpath(entry.problem_dir, "..", ".."))
dag_path(entry) = joinpath(entry.variant_dir, "dag.json")

function generated_ir_dir(entry)
    root = _repo_root_from_entry(entry)
    return joinpath(root, "generated", "ir", relpath(entry.variant_dir, joinpath(root, "models")))
end

function generated_bench_path(entry)
    return joinpath(_repo_root_from_entry(entry), "generated", "benchmarks", entry.id * ".json")
end
