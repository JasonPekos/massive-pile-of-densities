#!/usr/bin/env julia
# Regenerate companion dag.json and dag.mmd files from Wren.jl IR for every
# model / structural variant directory.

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
            json_path = joinpath(entry.variant_dir, "dag.json")
            mmd_path = joinpath(entry.variant_dir, "dag.mmd")
            write(json_path, JSON.json(dag_to_dict(dag), 2) * "\n")
            write(mmd_path, dag_to_mermaid(dag))
            println("Built DAG for $(entry.id) ($(basename(entry.variant_dir))): $(length(dag.nodes)) nodes, $(length(dag.edges)) edges, $(length(dag.plates)) plates")
        end
    end
end

main()
