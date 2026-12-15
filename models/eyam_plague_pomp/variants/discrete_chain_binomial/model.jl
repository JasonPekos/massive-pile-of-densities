# 1666 Eyam Plague — Discrete Chain-Binomial SIR POMP (Mixed Discrete-Continuous)
#
# True non-differentiable POMP with continuous epidemiological rates (beta, gamma, eps)
# and discrete integer latent transition counts (dSI[k], dIR[k]) conserved on S+I+R = 261,
# observed jointly through a 3-category Multinomial(N, probs) over (S_k, I_k, R_k).
#
# Upstream Wren.jl note: WrenDists `rand(::Binomial)` returns Float64 while
# `Binomial(n, p)` requires `n::Integer`, so we cast via `round(Int, ...)`.

using Wren
using Wren.Dists
import Distributions as D

@wren function eyam_discrete_pomp(obs_mat, dt, S0, I0, R0, N)
    beta ~ LogNormal(1.2, 0.7)
    gamma ~ LogNormal(0.8, 0.7)
    eps ~ Beta(1.0, 25.0)

    T = length(dt)
    dSI = Vector{Float64}(undef, T)
    dIR = Vector{Float64}(undef, T)
    S_traj = Vector{Int}(undef, T)
    I_traj = Vector{Int}(undef, T)
    R_traj = Vector{Int}(undef, T)

    S = S0
    I_cur = I0
    R = R0
    for k in 1:T
        p_si = clamp(1.0 - exp(-beta * I_cur * dt[k] / N), 1e-12, 1.0 - 1e-12)
        p_ir = clamp(1.0 - exp(-gamma * dt[k]), 1e-12, 1.0 - 1e-12)

        dSI[k] ~ Binomial(S, p_si)
        dIR[k] ~ Binomial(I_cur, p_ir)

        n_si = round(Int, dSI[k])
        n_ir = round(Int, dIR[k])
        S = S - n_si
        I_cur = I_cur + n_si - n_ir
        R = R + n_ir
        S_traj[k] = S
        I_traj[k] = I_cur
        R_traj[k] = R

        # Guard probability simplex when a sampler proposes out-of-support dSI/dIR
        # (Binomial already contributes -Inf to logprior; this prevents DomainError in Multinomial).
        s_pos = max(S, 0)
        i_pos = max(I_cur, 0)
        r_pos = max(R, 0)
        tot = max(s_pos + i_pos + r_pos, 1)
        probs = [
            (1.0 - eps) * (s_pos / tot) + eps / 3.0,
            (1.0 - eps) * (i_pos / tot) + eps / 3.0,
            (1.0 - eps) * (r_pos / tot) + eps / 3.0,
        ]
        @observe obs_mat[:, k] ~ Multinomial(N, probs)
    end

    return (S=S_traj, I=I_traj, R=R_traj)
end

function _eyam_obs_matrix(data::AbstractDict)
    S_o = Int.(data["S_obs"])
    I_o = Int.(data["I_obs"])
    R_o = Int.(data["R_obs"])
    return Matrix{Int}(vcat(S_o', I_o', R_o'))
end

function build_model(data::AbstractDict, _cfg::AbstractDict=Dict())
    obs_mat = _eyam_obs_matrix(data)
    dt = Float64.(data["dt"])
    return eyam_discrete_pomp(obs_mat, dt, Int(data["S0"]), Int(data["I0"]), Int(data["R0"]), Int(data["N"]))
end

function reference_logjoint(params, data::AbstractDict, _cfg::AbstractDict=Dict())
    obs_mat = _eyam_obs_matrix(data)
    dt = Float64.(data["dt"])
    S = Int(data["S0"])
    I_cur = Int(data["I0"])
    R = Int(data["R0"])
    N = Int(data["N"])

    beta = Float64(params[@vn(beta)])
    gamma = Float64(params[@vn(gamma)])
    eps = Float64(params[@vn(eps)])

    lp = D.logpdf(D.LogNormal(1.2, 0.7), beta) +
         D.logpdf(D.LogNormal(0.8, 0.7), gamma) +
         D.logpdf(D.Beta(1.0, 25.0), eps)

    for k in eachindex(dt)
        p_si = clamp(1.0 - exp(-beta * I_cur * dt[k] / N), 1e-12, 1.0 - 1e-12)
        p_ir = clamp(1.0 - exp(-gamma * dt[k]), 1e-12, 1.0 - 1e-12)
        n_si = round(Int, params[@vn(dSI[k])])
        n_ir = round(Int, params[@vn(dIR[k])])

        (0 <= n_si <= S && 0 <= n_ir <= I_cur) || return -Inf
        lp += D.logpdf(D.Binomial(S, p_si), n_si)
        lp += D.logpdf(D.Binomial(I_cur, p_ir), n_ir)

        S = S - n_si
        I_cur = I_cur + n_si - n_ir
        R = R + n_ir

        probs = [
            (1.0 - eps) * (S / N) + eps / 3.0,
            (1.0 - eps) * (I_cur / N) + eps / 3.0,
            (1.0 - eps) * (R / N) + eps / 3.0,
        ]
        lp += D.logpdf(D.Multinomial(N, probs), obs_mat[:, k])
    end
    return lp
end
