# Birthday Problem GP — Marginalized Full-Rank Variant (7D)
using Wren
using Wren.Dists
import Distributions as D

include(joinpath(@__DIR__, "..", "..", "kernels.jl"))

@wren function birthday_gp_marginal(t_obs, y_obs, period)
    intercept ~ Normal(0.0, 1.0)
    alpha_trend ~ HalfNormal(0.0, 1.0)
    ell_trend ~ LogNormal(0.6, 0.6)
    alpha_qp ~ HalfNormal(0.0, 1.0)
    ell_per ~ LogNormal(-0.1, 0.5)
    ell_decay ~ LogNormal(1.4, 0.7)
    sigma ~ HalfNormal(0.0, 0.5)

    K = _gp_latent_cov(t_obs, alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, period)
    K_obs = copy(K)
    s2 = sigma * sigma
    for i in eachindex(t_obs)
        K_obs[i, i] += s2
    end
    L = cholesky(Symmetric(K_obs)).L
    mu = fill(intercept, length(t_obs))

    @observe y_obs ~ MvNormalScale(mu, L)
    return (alpha_trend=alpha_trend, alpha_qp=alpha_qp, sigma=sigma)
end

build_model(data::AbstractDict, _cfg::AbstractDict=Dict()) =
    birthday_gp_marginal(Float64.(data["t_obs"]), Float64.(data["y_obs"]), Float64(data["period"]))

function reference_logjoint(params, data::AbstractDict, _cfg::AbstractDict=Dict())
    t_obs = Float64.(data["t_obs"])
    y_obs = Float64.(data["y_obs"])
    period = Float64(data["period"])

    intercept = params[@vn(intercept)]
    a1 = params[@vn(alpha_trend)]
    l1 = params[@vn(ell_trend)]
    a2 = params[@vn(alpha_qp)]
    lper = params[@vn(ell_per)]
    ldec = params[@vn(ell_decay)]
    sigma = params[@vn(sigma)]

    lp = D.logpdf(D.Normal(0.0, 1.0), intercept) +
         D.logpdf(D.truncated(D.Normal(0.0, 1.0); lower=0.0), a1) +
         D.logpdf(D.LogNormal(0.6, 0.6), l1) +
         D.logpdf(D.truncated(D.Normal(0.0, 1.0); lower=0.0), a2) +
         D.logpdf(D.LogNormal(-0.1, 0.5), lper) +
         D.logpdf(D.LogNormal(1.4, 0.7), ldec) +
         D.logpdf(D.truncated(D.Normal(0.0, 0.5); lower=0.0), sigma)

    K_obs = _gp_latent_cov(t_obs, a1, l1, a2, lper, ldec, period)
    for i in eachindex(t_obs)
        K_obs[i, i] += sigma * sigma
    end
    lp += D.logpdf(D.MvNormal(fill(intercept, length(t_obs)), Symmetric(K_obs)), y_obs)
    return lp
end
