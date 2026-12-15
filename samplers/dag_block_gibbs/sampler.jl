# L2 Structure-Aware Sampler: DAG-Ordered Block / Coordinate Metropolis-within-Gibbs
#
# Exploits Wren's IR-extracted DAG (`target.dag`, `target.latent_order`,
# `target.markov_blankets`) to:
#   1. Schedule updates in topological DAG order (parents -> children).
#   2. Assign an independent Robbins-Monro adapted proposal scale per IR variable
#      node (so hyperparameters, scales, and latent vectors adapt independently).
#   3. Handle scalar continuous, scalar/array discrete (symmetric integer jumps),
#      and vector continuous blocks (coordinate-wise for small vectors, joint
#      block MH for large multivariate nodes like MvNormalScale GP latents).

using Random
using Wren
using DensityPile: DensityTarget, SamplerResult

const _VN = Wren.WrenCore.VarNames

function _flatten_vnt_order(vnt, vns)
    vals = Float64[]
    for vn in vns
        v = vnt[vn]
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

_is_all_int(x::Number) = isinteger(x)
_is_all_int(x::AbstractArray) = all(isinteger, x)

_first_scalar(x::Number) = Float64(x)
_first_scalar(x::AbstractArray) = Float64(first(x))

function sample_target(rng::AbstractRNG, target::DensityTarget, cfg::AbstractDict)
    n_warmup = Int(get(cfg, "n_warmup", 200))
    n_samples = Int(get(cfg, "n_samples", 400))
    m = target.model

    probes = [Wren.simulate(m, Wren.FromPrior(rng)) for _ in 1:12]
    best_res = probes[argmax([Wren.logjoint(r) for r in probes])]
    cur_vnt = Wren.parameters(best_res)
    all_vns = collect(keys(cur_vnt))

    # Group VarNames by top-level IR symbol in topological DAG order (`target.latent_order`)
    vns_by_sym = Dict{Symbol,Vector{Any}}()
    for vn in all_vns
        sym = _VN.getsym(vn)
        push!(get!(Vector{Any}, vns_by_sym, sym), vn)
    end

    ordered_blocks = Vector{Tuple{Symbol,Vector{Any}}}()
    seen_syms = Set{Symbol}()
    for sym in target.latent_order
        if haskey(vns_by_sym, sym)
            push!(ordered_blocks, (sym, vns_by_sym[sym]))
            push!(seen_syms, sym)
        end
    end
    for (sym, vlist) in vns_by_sym
        sym in seen_syms || push!(ordered_blocks, (sym, vlist))
    end

    is_discrete = Dict{Symbol,Bool}()
    scales = Dict{Symbol,Float64}()
    probe_vnts = [Wren.parameters(r) for r in probes]
    for (sym, vlist) in ordered_blocks
        vn0 = vlist[1]
        is_discrete[sym] = all(pv -> _is_all_int(pv[vn0]), probe_vnts)
        vals = [_first_scalar(pv[vn0]) for pv in probe_vnts]
        spread = maximum(vals) - minimum(vals)
        scales[sym] = clamp(0.35 * max(spread, 0.1), 1e-2, 5.0)
    end

    n_evals = 0
    function _safe_lj(vnt)
        n_evals += 1
        try
            return Float64(Wren.logjoint(m, vnt))
        catch err
            err isa DomainError && return -Inf
            rethrow(err)
        end
    end

    lj_cur = _safe_lj(cur_vnt)

    function _gibbs_sweep(vnt, lj, adapt_step::Int)
        n_acc = 0
        n_tot = 0
        for (sym, vlist) in ordered_blocks
            disc = is_discrete[sym]
            s = scales[sym]
            block_acc = 0
            block_tot = 0
            for vn in vlist
                cur_val = vnt[vn]
                if cur_val isa AbstractArray
                    arr = collect(Float64, cur_val)
                    L = length(arr)
                    if !disc && L > 12
                        # Joint block MH for high-dimensional multivariate IR nodes (e.g. GP f / z)
                        step = s / sqrt(L)
                        prop_arr = arr .+ step .* randn(rng, L)
                        cand_vnt = _VN.setindex!!(deepcopy(vnt), prop_arr, vn)
                        lj_p = _safe_lj(cand_vnt)
                        block_tot += 1
                        n_tot += 1
                        if isfinite(lj_p) && log(rand(rng)) < (lj_p - lj)
                            vnt, lj = cand_vnt, lj_p
                            block_acc += 1
                            n_acc += 1
                        end
                    else
                        # Coordinate-wise update over small / discrete vector elements
                        for j in 1:L
                            old_j = arr[j]
                            prop_j = if disc
                                jump = max(1, round(Int, s))
                                old_j + Float64(rand(rng, (-jump, -1, 1, jump)))
                            else
                                old_j + s * randn(rng)
                            end
                            if disc && prop_j < 0.0
                                block_tot += 1
                                n_tot += 1
                                continue
                            end
                            prop_arr = copy(arr)
                            prop_arr[j] = prop_j
                            cand_vnt = _VN.setindex!!(deepcopy(vnt), prop_arr, vn)
                            lj_p = _safe_lj(cand_vnt)
                            block_tot += 1
                            n_tot += 1
                            if isfinite(lj_p) && log(rand(rng)) < (lj_p - lj)
                                vnt, lj = cand_vnt, lj_p
                                arr[j] = prop_j
                                block_acc += 1
                                n_acc += 1
                            end
                        end
                    end
                else
                    old_v = Float64(cur_val)
                    prop_v = if disc
                        jump = max(1, round(Int, s))
                        old_v + Float64(rand(rng, (-jump, -1, 1, jump)))
                    else
                        old_v + s * randn(rng)
                    end
                    if disc && prop_v < 0.0
                        block_tot += 1
                        n_tot += 1
                        continue
                    end
                    cand_vnt = _VN.setindex!!(deepcopy(vnt), prop_v, vn)
                    lj_p = _safe_lj(cand_vnt)
                    block_tot += 1
                    n_tot += 1
                    if isfinite(lj_p) && log(rand(rng)) < (lj_p - lj)
                        vnt, lj = cand_vnt, lj_p
                        block_acc += 1
                        n_acc += 1
                    end
                end
            end

            if adapt_step > 0 && block_tot > 0
                rate = block_acc / block_tot
                scales[sym] = clamp(
                    s * exp((0.6 / sqrt(adapt_step + 10.0)) * (rate - 0.35)),
                    disc ? 1.0 : 1e-4,
                    disc ? 10.0 : 20.0,
                )
            end
        end
        return vnt, lj, n_acc, n_tot
    end

    for t in 1:n_warmup
        cur_vnt, lj_cur, _, _ = _gibbs_sweep(cur_vnt, lj_cur, t)
    end

    draws = Matrix{Float64}(undef, n_samples, target.dim)
    lps = Vector{Float64}(undef, n_samples)
    total_acc = 0
    total_props = 0
    t0 = time_ns()
    for t in 1:n_samples
        cur_vnt, lj_cur, na, nt = _gibbs_sweep(cur_vnt, lj_cur, 0)
        total_acc += na
        total_props += nt
        draws[t, :] = _flatten_vnt_order(cur_vnt, all_vns)
        lps[t] = lj_cur
    end
    elapsed = max((time_ns() - t0) / 1e9, 1e-6)

    return SamplerResult(
        draws, lps, n_evals, 0, elapsed;
        diagnostics=Dict{String,Any}(
            "accept_rate" => round(total_acc / max(total_props, 1); digits=3),
            "dag_blocks" => length(ordered_blocks),
            "latent_order" => String.(first.(ordered_blocks)),
        ),
    )
end
