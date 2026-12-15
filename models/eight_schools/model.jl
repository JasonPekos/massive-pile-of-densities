# Eight Schools (Rubin 1981; Gelman et al. BDA3) — Centered Parameterization
#
# Classic hierarchical meta-analysis of SAT coaching effects across J = 8 schools.
# Kept intentionally in the CENTERED parameterization (theta_j ~ Normal(mu, tau))
# so the small-tau funnel pathology is preserved as a baseline and as a canonical
# target for future automatic non-centering IR graph rewrites.

using Wren
using Wren.Dists
import Distributions as D

@wren function eight_schools(y, sigma, J)
    mu ~ Normal(0.0, 5.0)
    tau ~ HalfCauchy(0.0, 5.0)
    @iid theta ~ Normal(mu, tau) size=J

    @batch for j in 1:J
        @observe y[j] ~ Normal(theta[j], sigma[j])
    end

    return (mu=mu, tau=tau, theta=theta)
end

function build_model(data::AbstractDict)
    y = Float64.(data["y"])
    sigma = Float64.(data["sigma"])
    J = Int(data["J"])
    return eight_schools(y, sigma, J)
end

function reference_logjoint(params, data::AbstractDict)
    y = Float64.(data["y"])
    sigma = Float64.(data["sigma"])
    J = Int(data["J"])

    mu = params[@vn(mu)]
    tau = params[@vn(tau)]
    theta = params[@vn(theta)]

    lp = 0.0
    lp += D.logpdf(D.Normal(0.0, 5.0), mu)
    lp += D.logpdf(D.truncated(D.Cauchy(0.0, 5.0); lower=0.0), tau)
    for j in 1:J
        lp += D.logpdf(D.Normal(mu, tau), theta[j])
        lp += D.logpdf(D.Normal(theta[j], sigma[j]), y[j])
    end
    return lp
end
