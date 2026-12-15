# Birthday Problem GP — Parameterized Weight-Space Latent GP (+ Forecast Block)
#
# One single Wren IR supporting multiple Φ decompositions & rotations via `config`:
#   - decomp="cholesky", rotate="none"             (exact reparam of function_space)
#   - decomp="cholesky", rotate="in_sample_orth"   (exact orthogonal rotation Φ̃ = L·diag(V,I);
#                                                   diagonalizes in-sample conditional Hessian!)
#   - decomp="nystrom",  rotate="in_sample_orth"   (low-rank M-inducing basis + orthogonal rotation)

using Wren
using Wren.Dists
import Distributions as D

include(joinpath(@__DIR__, "..", "..", "kernels.jl"))

@wren function birthday_gp_weight_space(
    t_all, y_obs, n_obs, period, decomp, V_rot, u_inducing, r_dim
)
    intercept ~ Normal(0.0, 1.0)
    alpha_trend ~ HalfNormal(0.0, 1.0)
    ell_trend ~ LogNormal(0.6, 0.6)
    alpha_qp ~ HalfNormal(0.0, 1.0)
    ell_per ~ LogNormal(-0.1, 0.5)
    ell_decay ~ LogNormal(1.4, 0.7)
    sigma ~ HalfNormal(0.0, 0.5)

    @iid z ~ Normal(0.0, 1.0) size=r_dim
    Phi = _compute_phi(
        t_all, n_obs, alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, period,
        decomp, V_rot, u_inducing,
    )
    f = intercept .+ Phi * z

    @batch for i in 1:n_obs
        @observe y_obs[i] ~ Normal(f[i], sigma)
    end

    return (f=f, sigma=sigma)
end

function _parse_ws_config(data::AbstractDict, cfg::AbstractDict)
    t_all = Float64.(data["t_all"])
    y_obs = Float64.(data["y_obs"])
    n_obs = Int(data["N_obs"])
    period = Float64(data["period"])
    decomp = Symbol(get(cfg, "decomp", "cholesky"))
    rotate = Symbol(get(cfg, "rotate", "none"))
    m_ind = Int(get(cfg, "m_inducing", 16))
    u_inducing = collect(range(minimum(t_all), maximum(t_all); length=m_ind))
    r_dim = decomp === :cholesky ? length(t_all) : m_ind
    V_rot = rotate === :in_sample_orth ?
        _reference_in_sample_rotation(t_all, n_obs, period, decomp, u_inducing) : nothing
    return t_all, y_obs, n_obs, period, decomp, V_rot, u_inducing, r_dim
end

function build_model(data::AbstractDict, cfg::AbstractDict=Dict())
    args = _parse_ws_config(data, cfg)
    return birthday_gp_weight_space(args...)
end

function reference_logjoint(params, data::AbstractDict, cfg::AbstractDict=Dict())
    t_all, y_obs, n_obs, period, decomp, V_rot, u_inducing, r_dim = _parse_ws_config(data, cfg)

    intercept = params[@vn(intercept)]
    a1 = params[@vn(alpha_trend)]
    l1 = params[@vn(ell_trend)]
    a2 = params[@vn(alpha_qp)]
    lper = params[@vn(ell_per)]
    ldec = params[@vn(ell_decay)]
    sigma = params[@vn(sigma)]
    z = params[@vn(z)]

    lp = D.logpdf(D.Normal(0.0, 1.0), intercept) +
         D.logpdf(D.truncated(D.Normal(0.0, 1.0); lower=0.0), a1) +
         D.logpdf(D.LogNormal(0.6, 0.6), l1) +
         D.logpdf(D.truncated(D.Normal(0.0, 1.0); lower=0.0), a2) +
         D.logpdf(D.LogNormal(-0.1, 0.5), lper) +
         D.logpdf(D.LogNormal(1.4, 0.7), ldec) +
         D.logpdf(D.truncated(D.Normal(0.0, 0.5); lower=0.0), sigma)

    for j in 1:r_dim
        lp += D.logpdf(D.Normal(0.0, 1.0), z[j])
    end

    Phi = _compute_phi(t_all, n_obs, a1, l1, a2, lper, ldec, period, decomp, V_rot, u_inducing)
    f = intercept .+ Phi * z
    for i in 1:n_obs
        lp += D.logpdf(D.Normal(f[i], sigma), y_obs[i])
    end
    return lp
end

# Exact pushforward map T(θ, z) = (θ, μ₀ + Φ(θ) z) to `function_space` for full-rank presets!
# Because any orthogonal rotation V satisfies |det V| = 1, log|det J_T| = sum(log(diag(L)))
# identically for both `rotate="none"` and `rotate="in_sample_orth"`!
function pushforward_to_reference(params, data::AbstractDict, cfg::AbstractDict=Dict())
    t_all, _, n_obs, period, decomp, V_rot, u_inducing, _ = _parse_ws_config(data, cfg)
    decomp === :cholesky || error("pushforward_to_reference only applies to exact full-rank decompositions")

    intercept = params[@vn(intercept)]
    a1 = params[@vn(alpha_trend)]
    l1 = params[@vn(ell_trend)]
    a2 = params[@vn(alpha_qp)]
    lper = params[@vn(ell_per)]
    ldec = params[@vn(ell_decay)]
    sigma = params[@vn(sigma)]
    z = params[@vn(z)]

    Phi = _compute_phi(t_all, n_obs, a1, l1, a2, lper, ldec, period, decomp, V_rot, u_inducing)
    f_val = intercept .+ Phi * z

    K = _gp_latent_cov(t_all, a1, l1, a2, lper, ldec, period)
    L = cholesky(Symmetric(K)).L
    logabsdetjac = sum(log, diag(L))

    ref_params = @vnt begin
        intercept := intercept
        alpha_trend := a1
        ell_trend := l1
        alpha_qp := a2
        ell_per := lper
        ell_decay := ldec
        sigma := sigma
        f := f_val
    end
    return ref_params, logabsdetjac
end
