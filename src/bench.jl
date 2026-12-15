# Lightweight multi-sampler benchmark runner for populating the gallery's
# sampler comparison dot-strip plots (ESS, samples/sec, ESS/sec) and real draws.
#
# Samplers included in the prototype harness:
#   1. NUTS (Wren.nuts / DynamicHMC + ForwardDiff)
#   2. MALA (Metropolis-Adjusted Langevin with simple warmup step-size tuning)
#   3. RWMH (Isotropic Random-Walk Metropolis-Hastings with warmup tuning)
#   4. PT-RWMH (4-temperature Parallel Tempering RWMH)

using Statistics: mean, std, median

"""
    _ess_1d(x::AbstractVector{<:Real}) -> Float64

Compute univariate effective sample size using Geyer's initial positive sequence
criterion on sample autocorrelations.
"""
function _ess_1d(x::AbstractVector{<:Real})
    n = length(x)
    n < 8 && return Float64(n)
    mu = mean(x)
    xc = x .- mu
    v = sum(abs2, xc) / n
    (v <= 1e-30 || !isfinite(v)) && return 1.0

    max_lag = min(n - 2, 200)
    rho = Vector{Float64}(undef, max_lag)
    for k in 1:max_lag
        s = 0.0
        @inbounds for i in 1:(n - k)
            s += xc[i] * xc[i + k]
        end
        rho[k] = (s / n) / v
    end

    # Geyer initial positive sequence: sum consecutive pairs while positive
    tau = 1.0
    k = 1
    while k + 1 <= max_lag
        pair_sum = rho[k] + rho[k + 1]
        pair_sum <= 0.0 && break
        tau += 2.0 * pair_sum
        k += 2
    end
    return clamp(n / max(tau, 1.0), 1.0, Float64(n))
end

function _chain_ess_summary(draws_mat::AbstractMatrix{Float64})
    # draws_mat is (n_draws, dim)
    d = size(draws_mat, 2)
    esses = [_ess_1d(@view draws_mat[:, j]) for j in 1:d]
    return (
        min_ess=minimum(esses),
        median_ess=median(esses),
        max_ess=maximum(esses),
    )
end

function _run_rwmh(vm::VecModel, x0::Vector{Float64}, n_warmup::Int, n_samples::Int, rng::AbstractRNG)
    d = length(x0)
    x = copy(x0)
    lp_x = lp(vm, x)
    step = 2.38 / sqrt(max(d, 1)) * 0.25

    # Warmup with Robbins-Monro step-size adaptation targeting ~0.234 acceptance
    for t in 1:n_warmup
        x_prop = x .+ step .* randn(rng, d)
        lp_prop = lp(vm, x_prop)
        acc = isfinite(lp_prop) && (log(rand(rng)) < lp_prop - lp_x)
        if acc
            x = x_prop
            lp_x = lp_prop
        end
        step *= exp((0.5 / sqrt(t + 10.0)) * ((acc ? 1.0 : 0.0) - 0.234))
        step = clamp(step, 1e-4, 5.0)
    end

    draws = Matrix{Float64}(undef, n_samples, d)
    lps = Vector{Float64}(undef, n_samples)
    accepted = 0
    t0 = time_ns()
    for t in 1:n_samples
        x_prop = x .+ step .* randn(rng, d)
        lp_prop = lp(vm, x_prop)
        if isfinite(lp_prop) && (log(rand(rng)) < lp_prop - lp_x)
            x = x_prop
            lp_x = lp_prop
            accepted += 1
        end
        draws[t, :] = x
        lps[t] = lp_x
    end
    elapsed = max((time_ns() - t0) / 1e9, 1e-6)
    return draws, lps, accepted / n_samples, elapsed
end

function _run_mala(vm::VecModel, x0::Vector{Float64}, n_warmup::Int, n_samples::Int, rng::AbstractRNG)
    d = length(x0)
    x = copy(x0)
    lp_x, g_x = lp_and_grad(vm, x)
    step = 0.05 / (max(d, 1)^0.25)

    function _mala_step(x, lp_x, g_x, h)
        # Clip extreme gradients to prevent NaN explosions during warmup on stiff targets
        gnorm = norm(g_x)
        g_safe = gnorm > 1e4 ? g_x .* (1e4 / gnorm) : g_x
        mean_f = x .+ (0.5 * h * h) .* g_safe
        x_prop = mean_f .+ h .* randn(rng, d)
        lp_prop, g_prop = lp_and_grad(vm, x_prop)
        if !(isfinite(lp_prop) && all(isfinite, g_prop))
            return x, lp_x, g_x, false
        end
        gnorm_p = norm(g_prop)
        g_prop_safe = gnorm_p > 1e4 ? g_prop .* (1e4 / gnorm_p) : g_prop
        mean_b = x_prop .+ (0.5 * h * h) .* g_prop_safe
        log_q_fwd = -0.5 * sum(abs2, x_prop .- mean_f) / (h * h)
        log_q_bwd = -0.5 * sum(abs2, x .- mean_b) / (h * h)
        log_alpha = (lp_prop + log_q_bwd) - (lp_x + log_q_fwd)
        if isfinite(log_alpha) && log(rand(rng)) < log_alpha
            return x_prop, lp_prop, g_prop, true
        end
        return x, lp_x, g_x, false
    end

    for t in 1:n_warmup
        x, lp_x, g_x, acc = _mala_step(x, lp_x, g_x, step)
        step *= exp((0.5 / sqrt(t + 10.0)) * ((acc ? 1.0 : 0.0) - 0.574))
        step = clamp(step, 1e-5, 2.0)
    end

    draws = Matrix{Float64}(undef, n_samples, d)
    lps = Vector{Float64}(undef, n_samples)
    accepted = 0
    t0 = time_ns()
    for t in 1:n_samples
        x, lp_x, g_x, acc = _mala_step(x, lp_x, g_x, step)
        accepted += acc ? 1 : 0
        draws[t, :] = x
        lps[t] = lp_x
    end
    elapsed = max((time_ns() - t0) / 1e9, 1e-6)
    return draws, lps, accepted / n_samples, elapsed
end

function _run_pt_rwmh(vm::VecModel, x0::Vector{Float64}, n_warmup::Int, n_samples::Int, rng::AbstractRNG)
    d = length(x0)
    betas = [1.0, 0.45, 0.2, 0.08]
    L = length(betas)
    xs = [copy(x0) .+ 0.1 .* randn(rng, d) for _ in 1:L]
    lps_cur = [lp(vm, xs[j]) for j in 1:L]
    steps = [2.38 / sqrt(max(d, 1)) * (0.25 / sqrt(betas[j])) for j in 1:L]

    for t in 1:n_warmup
        for j in 1:L
            xp = xs[j] .+ steps[j] .* randn(rng, d)
            lpp = lp(vm, xp)
            acc = isfinite(lpp) && (log(rand(rng)) < betas[j] * (lpp - lps_cur[j]))
            if acc
                xs[j] = xp
                lps_cur[j] = lpp
            end
            steps[j] *= exp((0.5 / sqrt(t + 10.0)) * ((acc ? 1.0 : 0.0) - 0.234))
            steps[j] = clamp(steps[j], 1e-4, 5.0)
        end
        # Adjacent swap moves
        for j in 1:(L - 1)
            log_swap = (betas[j] - betas[j + 1]) * (lps_cur[j + 1] - lps_cur[j])
            if isfinite(log_swap) && log(rand(rng)) < log_swap
                xs[j], xs[j + 1] = xs[j + 1], xs[j]
                lps_cur[j], lps_cur[j + 1] = lps_cur[j + 1], lps_cur[j]
            end
        end
    end

    draws = Matrix{Float64}(undef, n_samples, d)
    lps = Vector{Float64}(undef, n_samples)
    accepted = 0
    t0 = time_ns()
    for t in 1:n_samples
        for j in 1:L
            xp = xs[j] .+ steps[j] .* randn(rng, d)
            lpp = lp(vm, xp)
            acc = isfinite(lpp) && (log(rand(rng)) < betas[j] * (lpp - lps_cur[j]))
            if acc
                xs[j] = xp
                lps_cur[j] = lpp
                j == 1 && (accepted += 1)
            end
        end
        for j in 1:(L - 1)
            log_swap = (betas[j] - betas[j + 1]) * (lps_cur[j + 1] - lps_cur[j])
            if isfinite(log_swap) && log(rand(rng)) < log_swap
                xs[j], xs[j + 1] = xs[j + 1], xs[j]
                lps_cur[j], lps_cur[j + 1] = lps_cur[j + 1], lps_cur[j]
            end
        end
        draws[t, :] = xs[1]
        lps[t] = lps_cur[1]
    end
    elapsed = max((time_ns() - t0) / 1e9, 1e-6)
    return draws, lps, accepted / n_samples, elapsed
end

"""
    run_smoke_benchmarks(model::Model; differentiable=true, n_warmup=200, n_samples=400, seed=2026)

Run fast reference samplers on `model`:
  - Differentiable continuous targets: `NUTS`, `MALA`, `RWMH`, `PT-RWMH`
  - Mixed / discrete non-differentiable targets: marks `NUTS` & `MALA` as
    `"unsupported"` and runs `Prior-IMH` + `Mixed-MH` in `OriginalSpace()`.
"""
function run_smoke_benchmarks(
    model::Model;
    differentiable::Bool=true,
    n_warmup::Int=200,
    n_samples::Int=400,
    seed::Int=2026,
)
    differentiable || return _run_mixed_smoke_benchmarks(model; n_warmup, n_samples, seed)
    rng = Xoshiro(seed)
    res0 = simulate(model, FromPrior(rng))
    vm = VecModel(model, AutoForwardDiff(); latent_source=FromValues(parameters(res0)))
    x0 = Float64.(vm.sample)
    dim = vm.dimension

    samplers_out = Dict{String,Any}[]
    nuts_chain = nothing

    # 1. Wren NUTS (ForwardDiff)
    try
        t0 = time_ns()
        chn = Wren.nuts(
            Xoshiro(seed + 1),
            model,
            n_samples,
            1;
            adtype=AutoForwardDiff(),
            progress=false,
        )
        elapsed = max((time_ns() - t0) / 1e9, 1e-6)
        nuts_chain = chn
        # Extract constrained parameter matrix from FlexiChain for ESS
        # Fallback to Wren's built-in ess/lp trace if needed
        ess_tbl = Wren.ess(chn)
        ess_vals = Float64[]
        for v in values(ess_tbl)
            if v isa Number && isfinite(v)
                push!(ess_vals, Float64(v))
            elseif v isa AbstractArray
                for x in v
                    isfinite(x) && push!(ess_vals, Float64(x))
                end
            end
        end
        min_e = isempty(ess_vals) ? 1.0 : minimum(ess_vals)
        med_e = isempty(ess_vals) ? 1.0 : median(ess_vals)
        push!(
            samplers_out,
            Dict(
                "name" => "NUTS (Wren / ForwardDiff)",
                "short_name" => "NUTS",
                "family" => "HMC",
                "n_samples" => n_samples,
                "elapsed_sec" => round(elapsed; digits=4),
                "samples_per_sec" => round(n_samples / elapsed; digits=2),
                "min_ess" => round(min_e; digits=2),
                "median_ess" => round(med_e; digits=2),
                "ess_per_sec" => round(med_e / elapsed; digits=2),
                "status" => "ok",
            ),
        )
    catch err
        push!(
            samplers_out,
            Dict(
                "name" => "NUTS (Wren / ForwardDiff)",
                "short_name" => "NUTS",
                "family" => "HMC",
                "status" => "error",
                "error" => sprint(showerror, err),
            ),
        )
    end

    # 2. MALA
    draws_m, lps_m, acc_m, el_m = _run_mala(vm, x0, n_warmup, n_samples, Xoshiro(seed + 2))
    ess_m = _chain_ess_summary(draws_m)
    push!(
        samplers_out,
        Dict(
            "name" => "MALA (Adaptive)",
            "short_name" => "MALA",
            "family" => "Gradient",
            "n_samples" => n_samples,
            "elapsed_sec" => round(el_m; digits=4),
            "samples_per_sec" => round(n_samples / el_m; digits=2),
            "min_ess" => round(ess_m.min_ess; digits=2),
            "median_ess" => round(ess_m.median_ess; digits=2),
            "ess_per_sec" => round(ess_m.median_ess / el_m; digits=2),
            "accept_rate" => round(acc_m; digits=3),
            "status" => "ok",
        ),
    )

    # 3. Isotropic RWMH
    draws_r, lps_r, acc_r, el_r = _run_rwmh(vm, x0, n_warmup, n_samples, Xoshiro(seed + 3))
    ess_r = _chain_ess_summary(draws_r)
    push!(
        samplers_out,
        Dict(
            "name" => "Random-Walk MH",
            "short_name" => "RWMH",
            "family" => "Zero-Order",
            "n_samples" => n_samples,
            "elapsed_sec" => round(el_r; digits=4),
            "samples_per_sec" => round(n_samples / el_r; digits=2),
            "min_ess" => round(ess_r.min_ess; digits=2),
            "median_ess" => round(ess_r.median_ess; digits=2),
            "ess_per_sec" => round(ess_r.median_ess / el_r; digits=2),
            "accept_rate" => round(acc_r; digits=3),
            "status" => "ok",
        ),
    )

    # 4. Parallel Tempering RWMH (4 ladders)
    draws_p, lps_p, acc_p, el_p = _run_pt_rwmh(vm, x0, n_warmup, n_samples, Xoshiro(seed + 4))
    ess_p = _chain_ess_summary(draws_p)
    push!(
        samplers_out,
        Dict(
            "name" => "Parallel Tempering RWMH (4x)",
            "short_name" => "PT-RWMH",
            "family" => "Tempered",
            "n_samples" => n_samples,
            "elapsed_sec" => round(el_p; digits=4),
            "samples_per_sec" => round(n_samples / el_p; digits=2),
            "min_ess" => round(ess_p.min_ess; digits=2),
            "median_ess" => round(ess_p.median_ess; digits=2),
            "ess_per_sec" => round(ess_p.median_ess / el_p; digits=2),
            "accept_rate" => round(acc_p; digits=3),
            "status" => "ok",
        ),
    )

    # Also save trace of log-joint values from MALA / RWMH / PT-RWMH for trace plots!
    bench_dict = Dict(
        "note" => "Prototype single-chain smoke benchmark ($n_samples post-warmup draws, seed=$seed). Treat ESS on multimodal targets with caution (single-mode trapping is expected!).",
        "dimension" => dim,
        "n_warmup" => n_warmup,
        "n_samples" => n_samples,
        "samplers" => samplers_out,
        "lp_traces" => Dict(
            "MALA" => round.(lps_m[1:min(end, 200)]; digits=3),
            "RWMH" => round.(lps_r[1:min(end, 200)]; digits=3),
            "PT-RWMH" => round.(lps_p[1:min(end, 200)]; digits=3),
        ),
    )
    return bench_dict, nuts_chain
end

function _flatten_vnt_values(vnt)
    vals = Float64[]
    for v in values(vnt)
        if v isa AbstractArray
            for x in v
                push!(vals, Float64(x))
            end
        else
            push!(vals, Float64(v))
        end
    end
    return vals
end

function _run_mixed_smoke_benchmarks(model::Model; n_warmup::Int=200, n_samples::Int=400, seed::Int=2026)
    rng = Xoshiro(seed)
    res0 = simulate(model, FromPrior(rng))
    p0 = parameters(res0)
    dim = length(_flatten_vnt_values(p0))

    samplers_out = Dict{String,Any}[
        Dict(
            "name" => "NUTS (Wren / ForwardDiff)",
            "short_name" => "NUTS",
            "family" => "HMC",
            "status" => "unsupported",
            "reason" => "Discrete/non-differentiable latents",
        ),
        Dict(
            "name" => "MALA (Adaptive)",
            "short_name" => "MALA",
            "family" => "Gradient",
            "status" => "unsupported",
            "reason" => "Requires gradients",
        ),
    ]

    # 1. Universal Prior Independence MH (exact acceptance on likelihood ratio log L' - log L)
    rng_imh = Xoshiro(seed + 10)
    cur = simulate(model, FromPrior(rng_imh))
    ll_cur = loglikelihood(cur)
    lj_cur = logjoint(cur)
    for _ in 1:n_warmup
        prop = simulate(model, FromPrior(rng_imh))
        ll_p = loglikelihood(prop)
        if isfinite(ll_p) && log(rand(rng_imh)) < (ll_p - ll_cur)
            cur, ll_cur, lj_cur = prop, ll_p, logjoint(prop)
        end
    end
    draws_imh = Matrix{Float64}(undef, n_samples, dim)
    lps_imh = Vector{Float64}(undef, n_samples)
    acc_imh = 0
    t0 = time_ns()
    for t in 1:n_samples
        prop = simulate(model, FromPrior(rng_imh))
        ll_p = loglikelihood(prop)
        if isfinite(ll_p) && log(rand(rng_imh)) < (ll_p - ll_cur)
            cur, ll_cur, lj_cur = prop, ll_p, logjoint(prop)
            acc_imh += 1
        end
        draws_imh[t, :] = _flatten_vnt_values(parameters(cur))
        lps_imh[t] = lj_cur
    end
    el_imh = max((time_ns() - t0) / 1e9, 1e-6)
    ess_imh = _chain_ess_summary(draws_imh)
    push!(
        samplers_out,
        Dict(
            "name" => "Prior Independence MH",
            "short_name" => "Prior-IMH",
            "family" => "Zero-Order",
            "n_samples" => n_samples,
            "elapsed_sec" => round(el_imh; digits=4),
            "samples_per_sec" => round(n_samples / el_imh; digits=2),
            "min_ess" => round(ess_imh.min_ess; digits=2),
            "median_ess" => round(ess_imh.median_ess; digits=2),
            "ess_per_sec" => round(ess_imh.median_ess / el_imh; digits=2),
            "accept_rate" => round(acc_imh / n_samples; digits=3),
            "status" => "ok",
        ),
    )

    # 2. Mixed Coordinate-wise MH in OriginalSpace (multiplicative log-RW on positive scalars, ±1/±2 on integer arrays)
    rng_mmh = Xoshiro(seed + 11)
    # Start from best of 50 prior draws so chain starts in a reasonable region
    best_res = simulate(model, FromPrior(rng_mmh))
    for _ in 1:50
        cand = simulate(model, FromPrior(rng_mmh))
        if logjoint(cand) > logjoint(best_res)
            best_res = cand
        end
    end
    cur_vnt = parameters(best_res)
    vns = collect(keys(cur_vnt))
    # Detect which VarNames are discrete integers vs continuous floats (heuristic: check if values are exact integers across 5 prior draws)
    is_discrete_vn = Dict{Any,Bool}()
    probe_vnts = [parameters(simulate(model, FromPrior(rng_mmh))) for _ in 1:5]
    for vn in vns
        is_discrete_vn[vn] = all(pv -> isinteger(pv[vn]), probe_vnts)
    end
    _safe_lj(v) = try
        Float64(logjoint(model, v))
    catch err
        err isa DomainError ? -Inf : rethrow(err)
    end
    lj_m = _safe_lj(cur_vnt)

    function _mmh_sweep(vnt, lj)
        accepted_any = false
        for vn in vns
            old_v = Float64(vnt[vn])
            if is_discrete_vn[vn]
                prop_v = old_v + rand(rng_mmh, (-2.0, -1.0, 1.0, 2.0))
                prop_v < 0.0 && continue
                cand_vnt = Wren.WrenCore.VarNames.setindex!!(deepcopy(vnt), prop_v, vn)
                lj_p = _safe_lj(cand_vnt)
                if isfinite(lj_p) && log(rand(rng_mmh)) < (lj_p - lj)
                    vnt, lj = cand_vnt, lj_p
                    accepted_any = true
                end
            else
                if old_v > 0.0
                    prop_v = old_v * exp(0.15 * randn(rng_mmh))
                    cand_vnt = Wren.WrenCore.VarNames.setindex!!(deepcopy(vnt), prop_v, vn)
                    lj_p = _safe_lj(cand_vnt)
                    if isfinite(lj_p) && log(rand(rng_mmh)) < (lj_p - lj + log(prop_v / old_v))
                        vnt, lj = cand_vnt, lj_p
                        accepted_any = true
                    end
                else
                    prop_v = old_v + 0.15 * randn(rng_mmh)
                    cand_vnt = Wren.WrenCore.VarNames.setindex!!(deepcopy(vnt), prop_v, vn)
                    lj_p = _safe_lj(cand_vnt)
                    if isfinite(lj_p) && log(rand(rng_mmh)) < (lj_p - lj)
                        vnt, lj = cand_vnt, lj_p
                        accepted_any = true
                    end
                end
            end
        end
        return vnt, lj, accepted_any
    end

    for _ in 1:n_warmup
        cur_vnt, lj_m, _ = _mmh_sweep(cur_vnt, lj_m)
    end
    draws_m = Matrix{Float64}(undef, n_samples, dim)
    lps_m = Vector{Float64}(undef, n_samples)
    acc_m = 0
    t0 = time_ns()
    for t in 1:n_samples
        cur_vnt, lj_m, acc = _mmh_sweep(cur_vnt, lj_m)
        acc && (acc_m += 1)
        draws_m[t, :] = _flatten_vnt_values(cur_vnt)
        lps_m[t] = lj_m
    end
    el_m = max((time_ns() - t0) / 1e9, 1e-6)
    ess_m = _chain_ess_summary(draws_m)
    push!(
        samplers_out,
        Dict(
            "name" => "Mixed Coordinate MH",
            "short_name" => "Mixed-MH",
            "family" => "Discrete+Cont",
            "n_samples" => n_samples,
            "elapsed_sec" => round(el_m; digits=4),
            "samples_per_sec" => round(n_samples / el_m; digits=2),
            "min_ess" => round(ess_m.min_ess; digits=2),
            "median_ess" => round(ess_m.median_ess; digits=2),
            "ess_per_sec" => round(ess_m.median_ess / el_m; digits=2),
            "accept_rate" => round(acc_m / n_samples; digits=3),
            "status" => "ok",
        ),
    )

    bench_dict = Dict(
        "note" => "Mixed discrete-continuous non-differentiable target: gradient samplers (NUTS, MALA) are unsupported. Smoke benchmark ($n_samples sweeps, seed=$seed).",
        "dimension" => dim,
        "n_warmup" => n_warmup,
        "n_samples" => n_samples,
        "samplers" => samplers_out,
        "lp_traces" => Dict(
            "Prior-IMH" => round.(lps_imh[1:min(end, 200)]; digits=3),
            "Mixed-MH" => round.(lps_m[1:min(end, 200)]; digits=3),
        ),
    )
    return bench_dict, nothing
end
