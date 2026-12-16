# 1666 Eyam Plague — Continuous Stochastic-Forcing SIR POMP (Multinomial)
#
# Differentiable continuous-latent POMP where a log-transmission random walk
# log_beta[1..T] drives continuous-time Kermack-McKendrick SIR ODE dynamics
# solved via OrdinaryDiffEqTsit5.Tsit5() (+ SciMLSensitivity for reverse-mode AD)
# over the 7 historical intervals, observed jointly via Multinomial(N, probs).

using Wren
using Wren.Dists
using OrdinaryDiffEqTsit5
using SciMLSensitivity

function _sir_ode!(du, u, p, _t)
    S, I_c, _R = u
    beta, gamma, N = p
    S_pos = max(S, zero(S))
    I_pos = max(I_c, zero(I_c))
    inf_rate = beta * S_pos * I_pos / N
    rem_rate = gamma * I_pos
    du[1] = -inf_rate
    du[2] = inf_rate - rem_rate
    du[3] = rem_rate
    return nothing
end

function _sir_step_interval(S, I_cur, R, beta, gamma, dt, N)
    T = promote_type(typeof(S), typeof(I_cur), typeof(R), typeof(beta), typeof(gamma))
    u0 = T[S, I_cur, R]
    p = T[beta, gamma, N]
    dt_T = convert(T, dt)
    prob = ODEProblem(_sir_ode!, u0, (zero(T), dt_T), p)
    sol = solve(prob, Tsit5(); saveat=[dt_T], abstol=1e-8, reltol=1e-8)
    u_end = Array(sol)[:, end]
    s_p = max(u_end[1], zero(T))
    i_p = max(u_end[2], zero(T))
    r_p = max(u_end[3], zero(T))
    inv_tot = convert(T, N) / (s_p + i_p + r_p)
    return s_p * inv_tot, i_p * inv_tot, r_p * inv_tot
end

@wren function eyam_stochastic_forcing(dt, S0, I0, R0, N)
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
    obs_mat = Matrix{Float64}(undef, 3, T)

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
    return eyam_stochastic_forcing(dt, Int(data["S0"]), Int(data["I0"]), Int(data["R0"]), Int(data["N"])) |
           (obs_mat=obs_mat,)
end
