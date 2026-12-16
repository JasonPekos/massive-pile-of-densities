# Eight Schools — Non-Centered Parameterization (Exact Diffeomorphism)
#
#   mu ~ Normal(0, 5)
#   tau ~ HalfCauchy(0, 5)
#   z_j ~ Normal(0, 1),  j = 1..J
#   theta_j = mu + tau * z_j
#   y_j ~ Normal(theta_j, sigma_j)
#
# Pushforward T(mu, tau, z) = (mu, tau, mu + tau * z) has log|det J_T| = J * log(tau).

using Wren
using Wren.Dists

@wren function eight_schools_noncentered(sigma, J)
    mu ~ Normal(0.0, 5.0)
    tau ~ HalfCauchy(0.0, 5.0)
    @iid z ~ Normal(0.0, 1.0) size=J
    theta = mu .+ tau .* z

    y = Vector{Float64}(undef, J)
    @batch for j in 1:J
        y[j] ~ Normal(theta[j], sigma[j])
    end

    return (mu=mu, tau=tau, theta=theta)
end

build_model(data::AbstractDict, _cfg::AbstractDict=Dict()) =
    eight_schools_noncentered(Float64.(data["sigma"]), Int(data["J"])) | (y=Float64.(data["y"]),)

# Exact change-of-variables map to `centered` variant for CI pushforward proof!
function pushforward_to_reference(params, data::AbstractDict, _cfg::AbstractDict=Dict())
    J = Int(data["J"])
    mu = params[@vn(mu)]
    tau = params[@vn(tau)]
    z = params[@vn(z)]
    theta_val = mu .+ tau .* z
    ref_params = @vnt begin
        mu := mu
        tau := tau
        theta := theta_val
    end
    logabsdetjac = J * log(tau)
    return ref_params, logabsdetjac
end
