#!/usr/bin/env julia
# Run the anti-slop verification suite across all problems and variants.

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

using DensityPile

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))

function main()
    check_dag_drift = !("--no-dag-drift" in ARGS)
    check_reverse_ad = !("--fast" in ARGS)
    reports = verify_all(REPO_ROOT; check_dag_drift, check_reverse_ad)
    isempty(reports) && error("No models found under $(joinpath(REPO_ROOT, "models"))")

    all_passed = true
    for r in reports
        status = r.passed ? "PASS" : "FAIL"
        suites_str = join(r.suites, ", ")
        println("[$status] $(r.id) (dim=$(r.dimension), suites=[$suites_str])")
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
    n_probs = length(unique(r.problem_id for r in reports))
    n_core = count(r -> "core" in r.suites, reports)
    println("\nAll $(length(reports)) model variants across $(n_probs) problems verified cleanly ($n_core in core suite).")
end

main()
