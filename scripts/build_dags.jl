#!/usr/bin/env julia
# Regenerate machine-derived `generated/dags/<rel_path>/{dag.json, dag.mmd}`
# directly from Wren.jl IR (`model.stmts`) for every model/variant.

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

using JSON
using DensityPile

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))

function main()
    pdirs = discover_problems(REPO_ROOT)
    seen_dirs = Set{String}()
    for d in pdirs
        for entry in load_problem_entries(d)
            entry.variant_dir in seen_dirs && continue
            push!(seen_dirs, entry.variant_dir)
            dag = extract_dag(entry.model)
            gdir = generated_dag_dir(entry)
            mkpath(gdir)
            write(joinpath(gdir, "dag.json"), JSON.json(dag_to_dict(dag), 2) * "\n")
            write(joinpath(gdir, "dag.mmd"), dag_to_mermaid(dag))
            println("Built $(relpath(gdir, REPO_ROOT)): $(length(dag.nodes)) nodes, $(length(dag.edges)) edges, $(length(dag.plates)) plates")
        end
    end
end

main()
