#!/usr/bin/env julia
# Run the anti-slop mathematical correctness verifier across all sampler plugins
# under `samplers/<id>/` (3D correlated Gaussian moments + mixed Beta-Binomial checks).

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))

using DensityPile

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))

function main()
    plugins = discover_samplers(REPO_ROOT)
    isempty(plugins) && error("No sampler plugins found under $(joinpath(REPO_ROOT, "samplers"))")

    all_passed = true
    for plugin in plugins
        passed, checks, msgs = Base.invokelatest(verify_sampler, plugin)
        status = passed ? "PASS" : "FAIL"
        tier = get(plugin.meta, "tier", "?")
        println("[$status] $(plugin.id) (tier=$tier, family=$(get(plugin.meta, "family", "?")))")
        for (name, ok) in checks
            mark = ok ? "✓" : "✗"
            println("    $mark $name")
        end
        for m in msgs
            println("    • $m")
        end
        all_passed &= passed
    end

    if !all_passed
        println("\nSampler verification FAILED.")
        exit(1)
    end
    println("\nAll $(length(plugins)) sampler plugins verified cleanly.")
end

main()
