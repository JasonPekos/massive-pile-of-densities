# Birthday Problem GP — Function-Space (Centered Latent f + Forecast Block)
#
#   f_{1:T} ~ MvNormal(μ₀, K_TT)   (in-sample 1..N_obs + forecast N_obs+1..T)
#   y_i     ~ Normal(f_i, σ),      i = 1..N_obs

using Wren
using Wren.Dists

include(joinpath(@__DIR__, "..", "..", "kernels.jl"))

@wren function birthday_gp_function_space(t_all, n_obs, period)
    intercept ~ Normal(0.0, 1.0)
    alpha_trend ~ HalfNormal(0.0, 1.0)
    ell_trend ~ LogNormal(0.6, 0.6)
    alpha_qp ~ HalfNormal(0.0, 1.0)
    ell_per ~ LogNormal(-0.1, 0.5)
    ell_decay ~ LogNormal(1.4, 0.7)
    sigma ~ HalfNormal(0.0, 0.5)

    K = _gp_latent_cov(t_all, alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, period)
    L = cholesky(Symmetric(K)).L
    mu = fill(intercept, length(t_all))
    f ~ MvNormalScale(mu, L)

    y_obs = Vector{Float64}(undef, n_obs)
    @batch for i in 1:n_obs
        y_obs[i] ~ Normal(f[i], sigma)
    end

    return (f=f, sigma=sigma)
end

build_model(data::AbstractDict, _cfg::AbstractDict=Dict()) =
    birthday_gp_function_space(
        Float64.(data["t_all"]),
        Int(data["N_obs"]),
        Float64(data["period"]),
    ) | (y_obs=Float64.(data["y_obs"]),)
