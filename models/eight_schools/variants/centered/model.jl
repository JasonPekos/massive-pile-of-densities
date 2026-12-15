# Eight Schools — Centered Parameterization
using Wren
using Wren.Dists
import Distributions as D

@wren function eight_schools_centered(y, sigma, J)
    mu ~ Normal(0.0, 5.0)
    tau ~ HalfCauchy(0.0, 5.0)
    @iid theta ~ Normal(mu, tau) size=J

    @batch for j in 1:J
        @observe y[j] ~ Normal(theta[j], sigma[j])
    end

    return (mu=mu, tau=tau, theta=theta)
end

build_model(data::AbstractDict, _cfg::AbstractDict=Dict()) =
    eight_schools_centered(Float64.(data["y"]), Float64.(data["sigma"]), Int(data["J"]))

function reference_logjoint(params, data::AbstractDict, _cfg::AbstractDict=Dict())
    y = Float64.(data["y"])
    sigma = Float64.(data["sigma"])
    J = Int(data["J"])
    mu = params[@vn(mu)]
    tau = params[@vn(tau)]
    theta = params[@vn(theta)]
    lp = D.logpdf(D.Normal(0.0, 5.0), mu) + D.logpdf(D.truncated(D.Cauchy(0.0, 5.0); lower=0.0), tau)
    for j in 1:J
        lp += D.logpdf(D.Normal(mu, tau), theta[j]) + D.logpdf(D.Normal(theta[j], sigma[j]), y[j])
    end
    return lp
end
