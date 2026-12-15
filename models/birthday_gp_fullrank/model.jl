# Birthday Problem: Full-Rank Quasi-Periodic Gaussian Process (Vehtari / BDA3)
#
# Full-rank marginal GP time-series decomposition inspired by Gelman et al.
# (BDA3, Ch. 21) and Aki Vehtari's Stan Birthdays case study:
#   K(t, t') = K_trend(t, t') + K_quasiperiodic(t, t') + (sigma^2 + jitter) I
#   K_trend(t, t') = alpha_trend^2 * exp(-0.5 * (t - t')^2 / ell_trend^2)
#   K_qp(t, t')    = alpha_qp^2 * exp(-2 * sin^2(pi * |t - t'| / period) / ell_per^2)
#                               * exp(-0.5 * (t - t')^2 / ell_decay^2)
#
# Full-rank Cholesky evaluation scales as O(N^3) per log-density/gradient eval
# and exhibits strong GP hyperparameter ridges between amplitude and lengthscales.

using LinearAlgebra: Symmetric, cholesky
using Wren
using Wren.Dists
import Distributions as D

function _gp_trend_cov(t1, t2, alpha_trend, ell_trend)
    T_el = promote_type(eltype(t1), eltype(t2), typeof(alpha_trend), typeof(ell_trend))
    K = Matrix{T_el}(undef, length(t1), length(t2))
    a2 = alpha_trend * alpha_trend
    inv_2l2 = 0.5 / (ell_trend * ell_trend)
    @inbounds for j in eachindex(t2), i in eachindex(t1)
        d = t1[i] - t2[j]
        K[i, j] = a2 * exp(-(d * d) * inv_2l2)
    end
    return K
end

function _gp_qp_cov(t1, t2, alpha_qp, ell_per, ell_decay, period)
    T_el = promote_type(
        eltype(t1), eltype(t2), typeof(alpha_qp), typeof(ell_per), typeof(ell_decay), typeof(period)
    )
    K = Matrix{T_el}(undef, length(t1), length(t2))
    a2 = alpha_qp * alpha_qp
    inv_lper2 = 2.0 / (ell_per * ell_per)
    inv_2ldec2 = 0.5 / (ell_decay * ell_decay)
    pi_over_p = pi / period
    @inbounds for j in eachindex(t2), i in eachindex(t1)
        d = t1[i] - t2[j]
        s = sin(pi_over_p * d)
        K[i, j] = a2 * exp(-(s * s) * inv_lper2 - (d * d) * inv_2ldec2)
    end
    return K
end

function _quasiperiodic_cov(t, alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, sigma, period)
    K = _gp_trend_cov(t, t, alpha_trend, ell_trend) .+
        _gp_qp_cov(t, t, alpha_qp, ell_per, ell_decay, period)
    diag_add = sigma * sigma + 1e-6
    @inbounds for i in eachindex(t)
        K[i, i] += diag_add
    end
    return K
end

@wren function birthday_gp_fullrank(t, y, period)
    intercept ~ Normal(0.0, 1.0)
    alpha_trend ~ HalfNormal(0.0, 1.0)
    ell_trend ~ LogNormal(0.6, 0.6)
    alpha_qp ~ HalfNormal(0.0, 1.0)
    ell_per ~ LogNormal(-0.1, 0.5)
    ell_decay ~ LogNormal(1.4, 0.7)
    sigma ~ HalfNormal(0.0, 0.5)

    K = _quasiperiodic_cov(t, alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, sigma, period)
    L = cholesky(Symmetric(K)).L
    mu = fill(intercept, length(t))

    @observe y ~ MvNormalScale(mu, L)

    return (
        alpha_trend=alpha_trend,
        ell_trend=ell_trend,
        alpha_qp=alpha_qp,
        ell_per=ell_per,
        ell_decay=ell_decay,
        sigma=sigma,
    )
end

function build_model(data::AbstractDict)
    t = Float64.(data["t"])
    y = Float64.(data["y"])
    period = Float64(data["period"])
    return birthday_gp_fullrank(t, y, period)
end

function reference_logjoint(params, data::AbstractDict)
    t = Float64.(data["t"])
    y = Float64.(data["y"])
    period = Float64(data["period"])

    intercept = params[@vn(intercept)]
    alpha_trend = params[@vn(alpha_trend)]
    ell_trend = params[@vn(ell_trend)]
    alpha_qp = params[@vn(alpha_qp)]
    ell_per = params[@vn(ell_per)]
    ell_decay = params[@vn(ell_decay)]
    sigma = params[@vn(sigma)]

    lp = 0.0
    lp += D.logpdf(D.Normal(0.0, 1.0), intercept)
    lp += D.logpdf(D.truncated(D.Normal(0.0, 1.0); lower=0.0), alpha_trend)
    lp += D.logpdf(D.LogNormal(0.6, 0.6), ell_trend)
    lp += D.logpdf(D.truncated(D.Normal(0.0, 1.0); lower=0.0), alpha_qp)
    lp += D.logpdf(D.LogNormal(-0.1, 0.5), ell_per)
    lp += D.logpdf(D.LogNormal(1.4, 0.7), ell_decay)
    lp += D.logpdf(D.truncated(D.Normal(0.0, 0.5); lower=0.0), sigma)

    K = _quasiperiodic_cov(t, alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, sigma, period)
    lp += D.logpdf(D.MvNormal(fill(intercept, length(t)), Symmetric(K)), y)
    return lp
end
