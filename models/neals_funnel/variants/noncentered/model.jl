# Neal's Funnel — Non-Centered Parameterization (Exact Diffeomorphism)
#
#   v ~ Normal(0, v_sd)
#   z_i ~ Normal(0, 1),  i = 1..D
#   x_i = exp(v / 2) * z_i
#
# Pushforward T(v, z) = (v, exp(v/2) * z) has log|det J_T| = (D / 2) * v.

using Wren
using Wren.Dists
import Distributions as D

@wren function neals_funnel_noncentered(D_dim, v_sd)
    v ~ Normal(0.0, v_sd)
    @iid z ~ Normal(0.0, 1.0) size=D_dim
    x = exp(0.5 * v) .* z
    return (v=v, x=x)
end

build_model(data::AbstractDict, _cfg::AbstractDict=Dict()) =
    neals_funnel_noncentered(Int(data["D"]), Float64(data["v_sd"]))

function reference_logjoint(params, data::AbstractDict, _cfg::AbstractDict=Dict())
    D_dim = Int(data["D"])
    v_sd = Float64(data["v_sd"])
    v = params[@vn(v)]
    z = params[@vn(z)]
    lp = D.logpdf(D.Normal(0.0, v_sd), v)
    for i in 1:D_dim
        lp += D.logpdf(D.Normal(0.0, 1.0), z[i])
    end
    return lp
end

# Exact change-of-variables map to `centered` variant for CI pushforward proof!
function pushforward_to_reference(params, data::AbstractDict, _cfg::AbstractDict=Dict())
    D_dim = Int(data["D"])
    v = params[@vn(v)]
    z = params[@vn(z)]
    x_val = exp(0.5 * v) .* z
    ref_params = @vnt begin
        v := v
        x := x_val
    end
    logabsdetjac = 0.5 * D_dim * v
    return ref_params, logabsdetjac
end
