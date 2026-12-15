# Neal's Funnel (Neal 2003)
#
# The canonical hierarchical geometry pathology:
#   v ~ Normal(0, 3)
#   x_i | v ~ Normal(0, exp(v / 2)),  i = 1..D
#
# In the centered parameterization, step sizes adapted for the wide mouth (v > 0)
# catastrophically overshoot the exponentially narrow neck (v < -3), causing
# vanilla HMC/NUTS to diverge and severely underestimate the negative tail of v.

using Wren
using Wren.Dists
import Distributions as D

@wren function neals_funnel(D_dim, v_sd)
    v ~ Normal(0.0, v_sd)
    @iid x ~ Normal(0.0, exp(0.5 * v)) size=D_dim
    return (v=v, x1=x[1])
end

function build_model(data::AbstractDict)
    D_dim = Int(data["D"])
    v_sd = Float64(data["v_sd"])
    return neals_funnel(D_dim, v_sd)
end

function reference_logjoint(params, data::AbstractDict)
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
