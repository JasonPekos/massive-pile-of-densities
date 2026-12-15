#!/usr/bin/env julia
# Regenerate companion dag.json and dag.mmd files from Wren.jl IR for every model.

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

using JSON
using DensityPile

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))

function main()
    dirs = discover_models(REPO_ROOT)
    for d in dirs
        entry = load_model_entry(d)
        dag = extract_dag(entry.model)
        json_path = joinpath(d, "dag.json")
        mmd_path = joinpath(d, "dag.mmd")
        write(json_path, JSON.json(dag_to_dict(dag), 2) * "\n")
        write(mmd_path, dag_to_mermaid(dag))
        println("Built DAG for $(entry.id): $(length(dag.nodes)) nodes, $(length(dag.edges)) edges, $(length(dag.plates)) plates")
    end
end

main()
