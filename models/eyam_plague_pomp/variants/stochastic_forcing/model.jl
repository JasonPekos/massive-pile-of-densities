# 1666 Eyam Plague — Continuous Stochastic-Forcing SIR POMP (Multinomial)
#
# Differentiable continuous-latent POMP where a log-transmission random walk
# log_beta[1..T] drives sub-stepped SIR dynamics over the 7 historical intervals,
# observed jointly via a 3-category Multinomial(N, probs) over (S_k, I_k, R_k).

using Wren
using Wren.Dists
import Distributions as D

function _sir_step_interval(S, I_cur, R, beta, gamma, dt, N; substeps::Int=8)
    h = dt / substeps
    s_c, i_c, r_c = S, I_cur, R
    for _ in 1:substeps
        # Smooth discrete-time competing-hazard Euler step preserving S+I+R = N and non-negativity
        p_si = 1.0 - exp(-beta * max(i_c, 0.0) * h / N)
        p_ir = 1.0 - exp(-gamma * h)
        inf_flow = s_c * p_si
        rem_flow = i_c * p_ir
        s_c = s_c - inf_flow
        i_c = i_c + inf_flow - rem_flow
        r_c = r_c + rem_flow
    end
    return s_c, i_c, r_c
end

@wren function eyam_stochastic_forcing(obs_mat, dt, S0, I0, R0, N)
    gamma ~ LogNormal(0.8, 0.7)
    sigma_beta ~ HalfNormal(0.0, 0.6)
    eps ~ Beta(1.0, 25.0)

    T = length(dt)
    log_beta1 ~ Normal(1.2, 0.7)
    log_beta = Vector{typeof(log_beta1)}(undef, T)
    log_beta[1] = log_beta1
    for k in 2:T
        log_beta[k] ~ Normal(log_beta[k - 1], sigma_beta * sqrt(dt[k]))
    end

    T_el = promote_type(typeof(gamma), typeof(sigma_beta), typeof(eps), typeof(log_beta1))
    S = convert(T_el, S0)
    I_cur = convert(T_el, I0)
    R = convert(T_el, R0)
    S_traj = Vector{T_el}(undef, T)
    I_traj = Vector{T_el}(undef, T)
    R_traj = Vector{T_el}(undef, T)

    for k in 1:T
        S, I_cur, R = _sir_step_interval(S, I_cur, R, exp(log_beta[k]), gamma, dt[k], N)
        S_traj[k] = S
        I_traj[k] = I_cur
        R_traj[k] = R
        probs = [
            (1.0 - eps) * (S / N) + eps / 3.0,
            (1.0 - eps) * (I_cur / N) + eps / 3.0,
            (1.0 - eps) * (R / N) + eps / 3.0,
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
    return eyam_stochastic_forcing(obs_mat, dt, Int(data["S0"]), Int(data["I0"]), Int(data["R0"]), Int(data["N"]))
end

function reference_logjoint(params, data::AbstractDict, _cfg::AbstractDict=Dict())
    obs_mat = _eyam_obs_matrix(data)
    dt = Float64.(data["dt"])
    N = Int(data["N"])
    T = length(dt)

    gamma = Float64(params[@vn(gamma)])
    sigma_beta = Float64(params[@vn(sigma_beta)])
    eps = Float64(params[@vn(eps)])
    lb = Vector{Float64}(undef, T)
    lb[1] = Float64(params[@vn(log_beta1)])
    for k in 2:T
        lb[k] = Float64(params[@vn(log_beta[k])])
    end

    lp = D.logpdf(D.LogNormal(0.8, 0.7), gamma) +
         D.logpdf(D.truncated(D.Normal(0.0, 0.6); lower=0.0), sigma_beta) +
         D.logpdf(D.Beta(1.0, 25.0), eps) +
         D.logpdf(D.Normal(1.2, 0.7), lb[1])
    for k in 2:T
        lp += D.logpdf(D.Normal(lb[k - 1], sigma_beta * sqrt(dt[k])), lb[k])
    end

    S = Float64(data["S0"])
    I_cur = Float64(data["I0"])
    R = Float64(data["R0"])
    for k in 1:T
        S, I_cur, R = _sir_step_interval(S, I_cur, R, exp(lb[k]), gamma, dt[k], N)
        probs = [
            (1.0 - eps) * (S / N) + eps / 3.0,
            (1.0 - eps) * (I_cur / N) + eps / 3.0,
            (1.0 - eps) * (R / N) + eps / 3.0,
        ]
        lp += D.logpdf(D.Multinomial(N, probs), obs_mat[:, k])
    end
    return lp
end
