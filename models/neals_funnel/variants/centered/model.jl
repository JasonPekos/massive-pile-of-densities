# Neal's Funnel — Centered Parameterization
using Wren
using Wren.Dists
import Distributions as D

@wren function neals_funnel_centered(D_dim, v_sd)
    v ~ Normal(0.0, v_sd)
    @iid x ~ Normal(0.0, exp(0.5 * v)) size=D_dim
    return (v=v, x=x)
end

build_model(data::AbstractDict, _cfg::AbstractDict=Dict()) =
    neals_funnel_centered(Int(data["D"]), Float64(data["v_sd"]))

function reference_logjoint(params, data::AbstractDict, _cfg::AbstractDict=Dict())
    D_dim = Int(data["D"])
    v_sd = Float64(data["v_sd"])
    v = params[@vn(v)]
    x = params[@vn(x)]
    lp = D.logpdf(D.Normal(0.0, v_sd), v)
    sd_x = exp(0.5 * v)
    for i in 1:D_dim
        lp += D.logpdf(D.Normal(0.0, sd_x), x[i])
    end
    return lp
end
