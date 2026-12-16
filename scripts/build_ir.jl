#!/usr/bin/env julia
push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using DensityPile, JSON

for dir in discover_problems(dirname(@__DIR__))
    # Presets sharing a model file also share a graph.
    for entry in unique(e -> e.variant_dir, load_problem_entries(dir))
        dag = extract_dag(entry.model)
        out = mkpath(generated_ir_dir(entry))
        write(joinpath(out, "ir.json"), JSON.json(dag_to_dict(dag), 2) * "\n")
        write(joinpath(out, "ir.mmd"), dag_to_mermaid(dag))
        println(entry.id, "  ", length(dag.nodes), " nodes, ", length(dag.edges), " edges")
    end
end
