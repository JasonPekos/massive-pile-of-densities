struct VerificationReport
    id::String
    problem_id::String
    variant_id::String
    suites::Vector{String}
    passed::Bool
    dimension::Int
    checks::Vector{Pair{String,Bool}}
    messages::Vector{String}
end

function _check_metadata(entry)
    meta = entry.meta
    required = ("id", "name", "domain", "tier", "support", "differentiable",
                "pathologies", "sources", "verification")
    missing_keys = [key for key in required if !haskey(meta, key)]
    isempty(missing_keys) || error("Missing metadata: $(join(missing_keys, ", "))")
    entry.problem_meta["id"] == entry.problem_id || error("Model id must match the directory name")
    meta["tier"] in (1, 2, 3) || error("Invalid tier: $(meta["tier"])")
    meta["support"] in ("continuous", "discrete", "mixed", "dynamic") ||
        error("Invalid support: $(meta["support"])")
    entry.relation in ("canonical", "exact_reparameterization", "marginalized",
                       "approximation", "discretization") || error("Invalid relation: $(entry.relation)")
    isempty(entry.suites) && error("Specify at least one suite")
    sources = meta["sources"]
    sources isa AbstractVector && !isempty(sources) || error("Specify at least one source")
end

function _check_prior(model, draws)
    for (i, draw) in enumerate(draws)
        lp = logjoint(model, parameters(draw))
        all(isfinite, (logprior(draw), loglikelihood(draw), logjoint(draw), lp)) ||
            error("Non-finite density at prior draw $i")
        isapprox(logjoint(draw), lp; atol=1e-10, rtol=1e-10) ||
            error("Log joint changed on replay at draw $i: $(logjoint(draw)) vs $lp")
    end
end

function _check_pushforward(entry, siblings, draws, tol)
    ref = entry.reference_variant
    haskey(siblings, ref) || error("Missing reference variant: $ref")
    reference = siblings[ref].model
    transform = entry.mod.pushforward_to_reference
    max_error = 0.0
    for (i, draw) in enumerate(draws)
        x = parameters(draw)
        p, logjac = transform(x, entry.data, entry.config)
        err = abs(logjoint(entry.model, x) - (logjoint(reference, p) + logjac))
        isfinite(err) && err <= tol || error("Mismatch vs $ref at draw $i: $err")
        max_error = max(max_error, err)
    end
    return "exact pushforward vs '$ref' max|err| = $(round(max_error; sigdigits=3))"
end

function _check_gradient(vm)
    x = Float64.(vm.sample)
    value, grad = lp_and_grad(vm, x)
    space = vm.parameter_space
    isfinite(value) && all(isfinite, grad) || error("Non-finite value or gradient in $space")
    fd = FiniteDiff.finite_difference_gradient(z -> lp(vm, z), x)
    if !isapprox(grad, fd; rtol=1e-4, atol=1e-4)
        err = norm(grad - fd) / max(1, norm(fd))
        error("ForwardDiff vs finite differences in $space: relative error $err")
    end
end

function _check_ir(entry, dag, check_drift)
    any(n -> n.kind == "latent", dag.nodes) || error("No latent nodes")
    if get(entry.meta, "has_observations", true)
        any(n -> n.kind in ("observed", "factor"), dag.nodes) || error("No observations or factors")
    end
    check_drift || return
    dir = generated_ir_dir(entry)
    json = joinpath(dir, "ir.json")
    mmd = joinpath(dir, "ir.mmd")
    isfile(json) && JSON.parsefile(json) == dag_to_dict(dag) ||
        error("Missing or stale $json. Run scripts/build_ir.jl")
    isfile(mmd) && read(mmd, String) == dag_to_mermaid(dag) ||
        error("Missing or stale $mmd. Run scripts/build_ir.jl")
end

"""Run the applicable checks on a loaded model and report failures independently."""
function verify_model(entry; siblings=Dict(), check_dag_drift=true, check_reverse_ad=true, seed=2026)
    checks = Pair{String,Bool}[]
    messages = String[]
    function check(f, name)
        try
            f()
            push!(checks, name => true)
        catch err
            err isa InterruptException && rethrow()
            push!(checks, name => false)
            push!(messages, "$name: $(sprint(showerror, err))")
        end
    end

    check("meta_schema") do
        _check_metadata(entry)
    end

    model = entry.model
    settings = get(entry.meta, "verification", Dict())
    rng = Xoshiro(seed)
    n = get(settings, "n_test_points", 5)
    draws = [simulate(model, rng) for _ in 1:n]
    check("prior_and_original_space") do
        _check_prior(model, draws)
    end
    if entry.relation == "exact_reparameterization"
        check("exact_pushforward_equivalence") do
            tol = get(settings, "logdensity_tol", 1e-8)
            push!(messages, _check_pushforward(entry, siblings, draws, tol))
        end
    end

    sample = parameters(first(draws))
    differentiable = get(entry.meta, "differentiable", false)
    dim = 0
    if differentiable
        source = FromValues(sample)
        check("ad_forwarddiff_fd") do
            vm = VecModel(model, AutoForwardDiff(); latent_source=source)
            dim = vm.dimension
            _check_gradient(vm)
            _check_gradient(VecModel(model, AutoForwardDiff(); latent_source=source,
                                     lp_function=logjoint, parameter_space=OriginalSpace()))
        end
        if check_reverse_ad
            for (name, ad) in (("ad_mooncake", AutoMooncake()), ("ad_enzyme", AutoEnzyme()))
                check(name) do
                    Wren.test_ad(model, ad; reference=WithBackend(AutoForwardDiff()),
                                 latent_source=source, rtol=1e-5, atol=1e-5, verbose=false)
                end
            end
        end
    else
        dim = sum(length, values(sample); init=0)
    end

    check("joint_barker_calibration") do
        (; z, info, active) = _barker_calibration(model, sample, Xoshiro(seed + 77), differentiable)
        scope = isempty(conditioned(model)) ? "prior (θ)" : "joint (θ,y)"
        push!(messages, "Barker $scope calibration: z=$(round(z; digits=2)), " *
                        "E[r(1-r)]=$(round(info; digits=3)), lik_active=$active")
        active || error("Log likelihood was constant across joint draws")
        info >= 0.005 || error("Insufficient overlap between draws and proposals")
        abs(z) < 4 || error("Calibration residual exceeds four standard errors")
    end

    check("ir_graph") do
        dag = extract_dag(model)
        path = dag_path(entry)
        if isfile(path)
            layout = JSON.parsefile(path; dicttype=Dict{String,Any})
            ok, details = verify_dag_layout(dag, layout)
            push!(checks, "dag_ir_equivalence" => ok)
            append!(messages, details)
        end
        _check_ir(entry, dag, check_dag_drift)
    end

    return VerificationReport(entry.id, entry.problem_id, entry.variant_id, entry.suites,
                              all(last, checks), dim, checks, messages)
end

function verify_all(root; check_dag_drift=true, check_reverse_ad=true, seed=2026)
    reports = VerificationReport[]
    for dir in discover_problems(root)
        entries = load_problem_entries(dir)
        siblings = Dict(e.variant_id => e for e in entries)
        for entry in entries
            report = Base.invokelatest(verify_model, entry; siblings, check_dag_drift, check_reverse_ad, seed)
            push!(reports, report)
        end
    end
    return reports
end
