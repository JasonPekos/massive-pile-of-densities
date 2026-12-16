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

@wren function eyam_discrete_pomp(dt, S0, I0, R0, N)
    beta ~ LogNormal(1.2, 0.7)
    gamma ~ LogNormal(0.8, 0.7)
    eps ~ Beta(1.0, 25.0)

    T = length(dt)
    dSI = Vector{Float64}(undef, T)
    dIR = Vector{Float64}(undef, T)
    S_traj = Vector{Int}(undef, T)
    I_traj = Vector{Int}(undef, T)
    R_traj = Vector{Int}(undef, T)
    obs_mat = Matrix{Float64}(undef, 3, T)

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
        obs_mat[:, k] ~ Multinomial(N, probs)
    end

    return (S=S_traj, I=I_traj, R=R_traj)
end

function _eyam_obs_matrix(data::AbstractDict)
    S_o = Float64.(data["S_obs"])
    I_o = Float64.(data["I_obs"])
    R_o = Float64.(data["R_obs"])
    return Matrix{Float64}(vcat(S_o', I_o', R_o'))
end

function build_model(data::AbstractDict, _cfg::AbstractDict=Dict())
    obs_mat = _eyam_obs_matrix(data)
    dt = Float64.(data["dt"])
    return eyam_discrete_pomp(dt, Int(data["S0"]), Int(data["I0"]), Int(data["R0"]), Int(data["N"])) |
           (obs_mat=obs_mat,)
end
