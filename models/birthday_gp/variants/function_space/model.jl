# Birthday Problem GP — Function-Space (Centered Latent f + Forecast Block)
#
#   f_{1:T} ~ MvNormal(μ₀, K_TT)   (in-sample 1..N_obs + forecast N_obs+1..T)
#   y_i     ~ Normal(f_i, σ),      i = 1..N_obs

using Wren
using Wren.Dists
import Distributions as D

include(joinpath(@__DIR__, "..", "..", "kernels.jl"))

@wren function birthday_gp_function_space(t_all, y_obs, n_obs, period)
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

    @batch for i in 1:n_obs
        @observe y_obs[i] ~ Normal(f[i], sigma)
    end

    return (f=f, sigma=sigma)
end

build_model(data::AbstractDict, _cfg::AbstractDict=Dict()) =
    birthday_gp_function_space(
        Float64.(data["t_all"]),
        Float64.(data["y_obs"]),
        Int(data["N_obs"]),
        Float64(data["period"]),
    )

function reference_logjoint(params, data::AbstractDict, _cfg::AbstractDict=Dict())
    t_all = Float64.(data["t_all"])
    y_obs = Float64.(data["y_obs"])
    n_obs = Int(data["N_obs"])
    period = Float64(data["period"])

    intercept = params[@vn(intercept)]
    a1 = params[@vn(alpha_trend)]
    l1 = params[@vn(ell_trend)]
    a2 = params[@vn(alpha_qp)]
    lper = params[@vn(ell_per)]
    ldec = params[@vn(ell_decay)]
    sigma = params[@vn(sigma)]
    f = params[@vn(f)]

    lp = D.logpdf(D.Normal(0.0, 1.0), intercept) +
         D.logpdf(D.truncated(D.Normal(0.0, 1.0); lower=0.0), a1) +
         D.logpdf(D.LogNormal(0.6, 0.6), l1) +
         D.logpdf(D.truncated(D.Normal(0.0, 1.0); lower=0.0), a2) +
         D.logpdf(D.LogNormal(-0.1, 0.5), lper) +
         D.logpdf(D.LogNormal(1.4, 0.7), ldec) +
         D.logpdf(D.truncated(D.Normal(0.0, 0.5); lower=0.0), sigma)

    K = _gp_latent_cov(t_all, a1, l1, a2, lper, ldec, period)
    lp += D.logpdf(D.MvNormal(fill(intercept, length(t_all)), Symmetric(K)), f)
    for i in 1:n_obs
        lp += D.logpdf(D.Normal(f[i], sigma), y_obs[i])
    end
    return lp
end
