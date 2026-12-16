function _check_metadata(entry)
    meta = entry.meta
    @test meta["id"] == entry.problem_id
    @test haskey(meta, "name") && haskey(meta, "domain")
    @test meta["tier"] in (1, 2, 3)
    @test !isempty(meta["sources"])
    @test meta["support"] in ("continuous", "discrete", "mixed", "dynamic")
    @test meta["differentiable"] isa Bool
    @test entry.relation in ("canonical", "exact_reparameterization", "marginalized",
                             "approximation", "discretization")
end

function _check_densities(entry, siblings, draws, tol)
    for draw in draws
        x = parameters(draw)
        value = logjoint(entry.model, x)
        @test isfinite(value)
        @test value ≈ logjoint(draw) atol=1e-10 rtol=1e-10

        if entry.relation == "exact_reparameterization"
            ref = siblings[entry.reference_variant]
            p, logjac = entry.mod.pushforward_to_reference(x, entry.data, entry.config)
            @test value ≈ logjoint(ref.model, p) + logjac atol=tol rtol=0
        end
    end
end

function _check_forwarddiff(vm)
    x = vm.sample
    value, grad = lp_and_grad(vm, x)
    @test isfinite(value)
    @test all(isfinite, grad)
    fd = FiniteDiff.finite_difference_gradient(z -> lp(vm, z), x)
    @test grad ≈ fd rtol=1e-4 atol=1e-4
    return WithExpectedResult(value, grad)
end

function _check_gradients(model, sample, check_reverse_ad)
    source = FromValues(sample)
    reference = _check_forwarddiff(VecModel(model, AutoForwardDiff(); latent_source=source))
    _check_forwarddiff(VecModel(model, AutoForwardDiff(); latent_source=source,
                                lp_function=logjoint, parameter_space=OriginalSpace()))
    if check_reverse_ad
        @testset "$ad" for ad in (AutoMooncake(), AutoEnzyme())
            Wren.test_ad(model, ad; reference, latent_source=source, rtol=1e-5, atol=1e-5, verbose=false)
        end
    end
end

function _check_dag(entry, check_drift)
    dag = extract_dag(entry.model)
    has_observations = any(n -> n.kind in ("observed", "factor"), dag.nodes)
    @test has_observations == get(entry.meta, "has_observations", true)

    path = dag_path(entry)
    if isfile(path)
        layout = JSON.parsefile(path; dicttype=Dict{String,Any})
        _, errors = verify_dag_layout(dag, layout)
        @test isempty(errors)
    end
    if check_drift
        dir = generated_ir_dir(entry)
        @test JSON.parsefile(joinpath(dir, "ir.json")) == dag_to_dict(dag)
        @test read(joinpath(dir, "ir.mmd"), String) == dag_to_mermaid(dag)
    end
end

function verify_model(entry; siblings=Dict(), check_dag_drift=true, check_reverse_ad=true, seed=2026)
    @testset "$(entry.id)" begin
        @testset "metadata" _check_metadata(entry)
        model = entry.model
        rng = Xoshiro(seed)
        settings = get(entry.meta, "verification", Dict())
        n = get(settings, "n_test_points", 5)
        draws = [simulate(model, rng) for _ in 1:n]
        tol = get(settings, "logdensity_tol", 1e-8)

        @testset "log joint" _check_densities(entry, siblings, draws, tol)
        if entry.meta["differentiable"]
            sample = parameters(first(draws))
            @testset "gradients" _check_gradients(model, sample, check_reverse_ad)
        end
        @testset "calibration" _check_calibration(model, rng)
        @testset "DAG" _check_dag(entry, check_dag_drift)
    end
end

function verify_all(root; kwargs...)
    @testset verbose=true "DensityPile" begin
        dirs = discover_problems(root)
        @test !isempty(dirs)
        for dir in dirs
            entries = load_problem_entries(dir)
            siblings = Dict(e.variant_id => e for e in entries)
            @test length(siblings) == length(entries) > 0
            for entry in entries
                Base.invokelatest(verify_model, entry; siblings, kwargs...)
            end
        end
    end
end
