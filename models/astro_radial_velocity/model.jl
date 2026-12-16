# Astronomy: 1-Planet Eccentric Keplerian Exoplanet Radial Velocity Model
#
# Irregularly spaced RV epochs induce severe periodogram aliasing (sharp
# needle-like modes in log_P), periodic phase wrapping (omega, M0), and
# high-eccentricity funnels — a classic torture test for vanilla HMC/NUTS.

using Wren
using Wren.Dists
using SimpleNonlinearSolve

_kepler_residual(E, p) = E - p[2] * sin(E) - p[1]

function _solve_kepler(M, e)
    # Solve Kepler's equation E - e*sin(E) = M via SimpleNonlinearSolve.SimpleNewtonRaphson.
    # Passing a mutable 2-vector parameter T[M, e] keeps ForwardDiff, Mooncake, and Enzyme all happy.
    T = promote_type(typeof(M), typeof(e))
    E0 = convert(T, M + e * sin(M))
    prob = NonlinearProblem(_kepler_residual, E0, T[M, e])
    sol = solve(prob, SimpleNewtonRaphson(); abstol=1e-12, reltol=1e-12)
    return sol.u
end

function _kepler_rv(t, gamma, K, P, e, omega, M0)
    M = (2.0 * pi / P) * t + M0
    E = _solve_kepler(M, e)
    cosE = cos(E)
    sinE = sin(E)
    denom = 1.0 - e * cosE
    cos_nu = (cosE - e) / denom
    sin_nu = sqrt(1.0 - e * e) * sinE / denom
    cos_w = cos(omega)
    sin_w = sin(omega)
    return gamma + K * (cos_w * cos_nu - sin_w * sin_nu + e * cos_w)
end

function _kepler_rv_vec(t, gamma, K, P, e, omega, M0)
    T = promote_type(typeof(gamma), typeof(K), typeof(P), typeof(e), typeof(omega), typeof(M0))
    out = Vector{T}(undef, length(t))
    for i in eachindex(t)
        out[i] = _kepler_rv(t[i], gamma, K, P, e, omega, M0)
    end
    return out
end

@wren function astro_radial_velocity(t, rv_err)
    gamma ~ Normal(0.0, 20.0)
    K ~ HalfNormal(0.0, 50.0)
    log_P ~ Normal(log(10.0), 1.0)
    e ~ Beta(1.0, 3.0)
    omega ~ Uniform(-pi, pi)
    M0 ~ Uniform(-pi, pi)
    sigma_jit ~ HalfCauchy(0.0, 5.0)

    P = exp(log_P)
    N = length(t)
    v_pred = _kepler_rv_vec(t, gamma, K, P, e, omega, M0)
    total_sd = sqrt.(rv_err .^ 2 .+ sigma_jit^2)

    rv = Vector{Float64}(undef, N)
    @batch for i in 1:N
        rv[i] ~ Normal(v_pred[i], total_sd[i])
    end

    return (P=P, K=K, e=e)
end

function build_model(data::AbstractDict)
    t = Float64.(data["t"])
    rv = Float64.(data["rv"])
    rv_err = Float64.(data["rv_err"])
    return astro_radial_velocity(t, rv_err) | (rv=rv,)
end
