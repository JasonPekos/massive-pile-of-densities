#!/usr/bin/env julia
# Run the anti-slop verification suite across all models in the repository.

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

using DensityPile

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))

function main()
    check_dag_drift = !("--no-dag-drift" in ARGS)
    reports = verify_all(REPO_ROOT; check_dag_drift)
    isempty(reports) && error("No models found under $(joinpath(REPO_ROOT, "models"))")

    all_passed = true
    for r in reports
        status = r.passed ? "PASS" : "FAIL"
        println("[$status] $(r.id) (dim=$(r.dimension))")
        for (name, ok) in r.checks
            mark = ok ? "✓" : "✗"
            println("    $mark $name")
        end
        for m in r.messages
            println("    • $m")
        end
        all_passed &= r.passed
    end

    if !all_passed
        println("\nVerification FAILED.")
        exit(1)
    end
    println("\nAll $(length(reports)) models verified cleanly.")
end

main()
