# Eight Schools — Centered Parameterization
using Wren
using Wren.Dists

@wren function eight_schools_centered(sigma, J)
    mu ~ Normal(0.0, 5.0)
    tau ~ HalfCauchy(0.0, 5.0)
    @iid theta ~ Normal(mu, tau) size=J

    y = Vector{Float64}(undef, J)
    @batch for j in 1:J
        y[j] ~ Normal(theta[j], sigma[j])
    end

    return (mu=mu, tau=tau, theta=theta)
end

build_model(data::AbstractDict, _cfg::AbstractDict=Dict()) =
    eight_schools_centered(Float64.(data["sigma"]), Int(data["J"])) | (y=Float64.(data["y"]),)
