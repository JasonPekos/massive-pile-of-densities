#!/usr/bin/env julia
push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using DensityPile

length(ARGS) == 1 || error("Usage: julia --project=. scripts/run_sampler.jl <sampler_id>")
root = dirname(@__DIR__)
sampler_id = only(ARGS)
plugins = discover_samplers(root)
any(p -> p.id == sampler_id, plugins) || error("Unknown sampler '$sampler_id'")

for dir in discover_problems(root), entry in load_problem_entries(dir)
    bench, _ = Base.invokelatest(benchmark!, entry, plugins; sampler_id)
    println(entry.id, "  ", last(bench["samplers"])["status"])
end
