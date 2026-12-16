# Astronomy: 1-Planet Eccentric Keplerian Exoplanet Radial Velocity Model
#
# Irregularly spaced RV epochs induce severe periodogram aliasing (sharp
# needle-like modes in log_P), periodic phase wrapping (omega, M0), and
# high-eccentricity funnels — a classic torture test for vanilla HMC/NUTS.

using Wren
using Wren.Dists

function _solve_kepler(M, e)
    # 8 fixed Newton-Raphson iterations on E - e*sin(E) = M.
    # Branchless and smooth for ForwardDiff / Enzyme (accurate to < 1e-14 for e < 0.95).
    E = M + e * sin(M)
    for _ in 1:8
        f = E - e * sin(E) - M
        fp = 1.0 - e * cos(E)
        E = E - f / fp
    end
    return E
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
    v_pred = _kepler_rv.(t, gamma, K, P, e, omega, M0)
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
