# Anti-slop verification harness for Massive Pile of Densities
#
# Philosophy:
#   - Compare models on the CONSTRAINED scale (pre-bijector, no Jacobian) via
#     log-density differences Δlog p(θ_k, θ_0) so normalizing constants and
#     PPL-specific bijector choices never cause false failures.
#   - Verify AD gradients against central finite differences in BOTH constrained
#     (`OriginalSpace`) and unconstrained (`UnconstrainedSpace`) parameterizations.
#   - Verify companion DAG artifacts stay in sync with Wren's IR.

const REQUIRED_META_KEYS = (
    "id",
    "name",
    "domain",
    "tier",
    "support",
    "differentiable",
    "pathologies",
    "sources",
    "verification",
)

const VALID_TIERS = (1, 2, 3)
const VALID_SUPPORTS = ("continuous", "discrete", "mixed", "dynamic")

struct ModelEntry
    id::String
    dir::String
    meta::Dict{String,Any}
    data::Dict{String,Any}
    mod::Module
    model::Model
end

struct VerificationReport
    id::String
    passed::Bool
    dimension::Int
    checks::Vector{Pair{String,Bool}}
    messages::Vector{String}
end

"""
    discover_models(repo_root::AbstractString) -> Vector{String}

Return sorted paths to all model directories under `<repo_root>/models/`.
"""
function discover_models(repo_root::AbstractString)
    models_root = joinpath(repo_root, "models")
    isdir(models_root) || error("Models directory not found: $models_root")
    dirs = String[]
    for name in sort(readdir(models_root))
        p = joinpath(models_root, name)
        if isdir(p) && isfile(joinpath(p, "model.jl"))
            push!(dirs, p)
        end
    end
    return dirs
end

"""
    load_model_entry(model_dir::AbstractString) -> ModelEntry

Load `meta.json`, `data.json`, and `model.jl` into an isolated module and construct
the Wren `Model`.
"""
function load_model_entry(model_dir::AbstractString)
    meta_path = joinpath(model_dir, "meta.json")
    data_path = joinpath(model_dir, "data.json")
    code_path = joinpath(model_dir, "model.jl")

    isfile(meta_path) || error("Missing meta.json in $model_dir")
    isfile(data_path) || error("Missing data.json in $model_dir")
    isfile(code_path) || error("Missing model.jl in $model_dir")

    meta = JSON.parsefile(meta_path; dicttype=Dict{String,Any})
    data = JSON.parsefile(data_path; dicttype=Dict{String,Any})
    id = basename(normpath(model_dir))

    # Load model.jl into a fresh isolated module (with `eval` defined, as required by `@wren`).
    mod_sym = gensym(Symbol("Model_", replace(id, r"[^A-Za-z0-9_]" => "_")))
    mod = Core.eval(DensityPile, :(module $(mod_sym) end))
    Base.include(mod, code_path)
    Base.invokelatest(isdefined, mod, :build_model) || error("$code_path must define `build_model(data)`")

    build_fn = Base.invokelatest(getfield, mod, :build_model)
    model = Base.invokelatest(build_fn, data)
    model isa Model || error("`build_model(data)` in $code_path must return a `WrenCore.Model`")

    return ModelEntry(id, model_dir, meta, data, mod, model)
end

function _central_fd_grad(f, x::AbstractVector{Float64}; eps::Float64=1e-6)
    g = similar(x)
    x_work = copy(x)
    for i in eachindex(x)
        h = eps * max(1.0, abs(x[i]))
        x_work[i] = x[i] + h
        fp = f(x_work)
        x_work[i] = x[i] - h
        fm = f(x_work)
        x_work[i] = x[i]
        g[i] = (fp - fm) / (2h)
    end
    return g
end

function _check_meta_schema(entry::ModelEntry, msgs::Vector{String})
    ok = true
    for k in REQUIRED_META_KEYS
        if !haskey(entry.meta, k)
            push!(msgs, "meta.json missing required key: $k")
            ok = false
        end
    end
    if get(entry.meta, "id", "") != entry.id
        push!(msgs, "meta.json id=$(repr(get(entry.meta, "id", nothing))) does not match directory name $(repr(entry.id))")
        ok = false
    end
    tier = get(entry.meta, "tier", nothing)
    if !(tier in VALID_TIERS)
        push!(msgs, "meta.json tier=$(repr(tier)) must be in $VALID_TIERS")
        ok = false
    end
    support = get(entry.meta, "support", nothing)
    if !(support in VALID_SUPPORTS)
        push!(msgs, "meta.json support=$(repr(support)) must be in $VALID_SUPPORTS")
        ok = false
    end
    sources = get(entry.meta, "sources", Any[])
    if !(sources isa AbstractVector) || isempty(sources)
        push!(msgs, "meta.json must include at least one entry in `sources`")
        ok = false
    end
    return ok
end

"""
    verify_model(entry::ModelEntry; check_dag_drift::Bool=true, seed::Int=2026) -> VerificationReport

Run all anti-slop verification checks on a loaded `ModelEntry`.
"""
function verify_model(entry::ModelEntry; check_dag_drift::Bool=true, seed::Int=2026)
    checks = Pair{String,Bool}[]
    msgs = String[]

    # 1. Schema validation
    schema_ok = _check_meta_schema(entry, msgs)
    push!(checks, "meta_schema" => schema_ok)

    # 2. Prior simulation + OriginalSpace logjoint self-consistency
    rng = Xoshiro(seed)
    n_pts = Int(get(get(entry.meta, "verification", Dict()), "n_test_points", 5))
    tol = Float64(get(get(entry.meta, "verification", Dict()), "logdensity_tol", 1e-8))
    samples = Any[]
    wren_lps = Float64[]
    prior_ok = true
    for k in 1:n_pts
        res = simulate(entry.model, FromPrior(rng))
        p = parameters(res)
        lj_sim = logjoint(res)
        lj_eval = logjoint(entry.model, p)
        if !(isfinite(logprior(res)) && isfinite(loglikelihood(res)) && isfinite(lj_sim) && isfinite(lj_eval))
            push!(msgs, "Non-finite log-density on prior draw $k: prior=$(logprior(res)), lik=$(loglikelihood(res))")
            prior_ok = false
        elseif !isapprox(lj_sim, lj_eval; atol=1e-10, rtol=1e-10)
            push!(msgs, "OriginalSpace re-evaluation mismatch on draw $k: sim=$lj_sim vs eval=$lj_eval")
            prior_ok = false
        end
        push!(samples, p)
        push!(wren_lps, lj_eval)
    end
    push!(checks, "prior_and_original_space" => prior_ok)

    # 3. Constrained-scale (pre-bijector, no Jacobian) reference parity via Δlog p
    if Base.invokelatest(isdefined, entry.mod, :reference_logjoint)
        ref_fn = Base.invokelatest(getfield, entry.mod, :reference_logjoint)
        ref_lps = Float64[]
        ref_ok = true
        for (k, p) in enumerate(samples)
            rlp = Base.invokelatest(ref_fn, p, entry.data)
            if !isfinite(rlp)
                push!(msgs, "Reference logjoint returned non-finite value on draw $k: $rlp")
                ref_ok = false
            end
            push!(ref_lps, Float64(rlp))
        end
        if ref_ok && length(ref_lps) >= 2
            max_diff = 0.0
            for k in 2:length(ref_lps)
                d_wren = wren_lps[k] - wren_lps[1]
                d_ref = ref_lps[k] - ref_lps[1]
                err = abs(d_wren - d_ref)
                max_diff = max(max_diff, err)
                if err > tol
                    push!(msgs, "Constrained Δlogp mismatch at point $k: wren=$d_wren vs ref=$d_ref (|err|=$err > tol=$tol)")
                    ref_ok = false
                end
            end
            push!(msgs, "constrained Δlogp max|err| = $(round(max_diff; sigdigits=3)) across $n_pts points")
        end
        push!(checks, "constrained_reference_parity" => ref_ok)
    else
        push!(msgs, "No `reference_logjoint(params, data)` defined; skipped parity check")
        push!(checks, "constrained_reference_parity" => false)
    end

    # 4. AD gradient consistency (UnconstrainedSpace + OriginalSpace) vs central finite differences
    dim = 0
    if Bool(get(entry.meta, "differentiable", false))
        ad_ok = true
        try
            # Unconstrained space (bijector + log-Jacobian)
            vm_u = VecModel(entry.model, AutoForwardDiff(); latent_source=FromValues(samples[1]))
            dim = vm_u.dimension
            x_u = Float64.(vm_u.sample)
            val_u, grad_u = lp_and_grad(vm_u, x_u)
            fd_u = _central_fd_grad(z -> lp(vm_u, z), x_u)
            if !(isfinite(val_u) && all(isfinite, grad_u))
                push!(msgs, "Non-finite unconstrained lp/grad from ForwardDiff")
                ad_ok = false
            elseif !isapprox(grad_u, fd_u; rtol=1e-4, atol=1e-4)
                err_u = norm(grad_u - fd_u) / max(1.0, norm(fd_u))
                push!(msgs, "Unconstrained ForwardDiff vs FD grad mismatch: rel_err=$err_u")
                ad_ok = false
            end

            # Constrained space (pre-bijector, no Jacobian)
            vm_c = VecModel(
                entry.model,
                AutoForwardDiff();
                latent_source=FromValues(samples[1]),
                lp_function=logjoint,
                parameter_space=OriginalSpace(),
            )
            x_c = Float64.(vm_c.sample)
            val_c, grad_c = lp_and_grad(vm_c, x_c)
            fd_c = _central_fd_grad(z -> lp(vm_c, z), x_c)
            if !(isfinite(val_c) && all(isfinite, grad_c))
                push!(msgs, "Non-finite constrained lp/grad from ForwardDiff")
                ad_ok = false
            elseif !isapprox(grad_c, fd_c; rtol=1e-4, atol=1e-4)
                err_c = norm(grad_c - fd_c) / max(1.0, norm(fd_c))
                push!(msgs, "Constrained ForwardDiff vs FD grad mismatch: rel_err=$err_c")
                ad_ok = false
            end
        catch err
            push!(msgs, "AD check threw exception: $(sprint(showerror, err))")
            ad_ok = false
        end
        push!(checks, "ad_gradient_fd_check" => ad_ok)
    end

    # 5. Companion DAG extraction + optional drift check
    dag_ok = true
    try
        dag = extract_dag(entry.model)
        n_latent = count(n -> n.kind == "latent", dag.nodes)
        n_obs = count(n -> n.kind in ("observed", "factor"), dag.nodes)
        expects_obs = Bool(get(entry.meta, "has_observations", true))
        if n_latent == 0 || (expects_obs && n_obs == 0)
            push!(msgs, "Extracted DAG looks degenerate: latent=$n_latent, observed/factor=$n_obs")
            dag_ok = false
        end
        if check_dag_drift
            dag_json_path = joinpath(entry.dir, "dag.json")
            dag_mmd_path = joinpath(entry.dir, "dag.mmd")
            expected_json = JSON.json(dag_to_dict(dag), 2) * "\n"
            expected_mmd = dag_to_mermaid(dag)
            if !isfile(dag_json_path) || !isfile(dag_mmd_path)
                push!(msgs, "Missing companion dag.json or dag.mmd (run scripts/build_dags.jl)")
                dag_ok = false
            else
                if JSON.parsefile(dag_json_path) != JSON.parse(expected_json)
                    push!(msgs, "dag.json is out of sync with Wren IR (run scripts/build_dags.jl)")
                    dag_ok = false
                end
                if read(dag_mmd_path, String) != expected_mmd
                    push!(msgs, "dag.mmd is out of sync with Wren IR (run scripts/build_dags.jl)")
                    dag_ok = false
                end
            end
        end
        # Optional Bishop-style presentation layout equivalence proof
        layout_path = joinpath(entry.dir, "dag_layout.json")
        if isfile(layout_path)
            layout = JSON.parsefile(layout_path; dicttype=Dict{String,Any})
            layout_ok, layout_msgs = verify_dag_layout(dag, layout)
            append!(msgs, layout_msgs)
            push!(checks, "dag_layout_ir_equivalence" => layout_ok)
        end
    catch err
        push!(msgs, "DAG extraction failed: $(sprint(showerror, err))")
        dag_ok = false
    end
    push!(checks, "companion_dag" => dag_ok)

    passed = all(last, checks)
    return VerificationReport(entry.id, passed, dim, checks, msgs)
end

function verify_all(repo_root::AbstractString; check_dag_drift::Bool=true, seed::Int=2026)
    dirs = discover_models(repo_root)
    reports = VerificationReport[]
    for d in dirs
        entry = load_model_entry(d)
        push!(reports, Base.invokelatest(verify_model, entry; check_dag_drift, seed))
    end
    return reports
end
