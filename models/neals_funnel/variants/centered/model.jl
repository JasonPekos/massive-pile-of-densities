# Neal's Funnel — Centered Parameterization
using Wren
using Wren.Dists

@wren function neals_funnel_centered(D_dim, v_sd)
    v ~ Normal(0.0, v_sd)
    @iid x ~ Normal(0.0, exp(0.5 * v)) size=D_dim
    return (v=v, x=x)
end

build_model(data::AbstractDict, _cfg::AbstractDict=Dict()) =
    neals_funnel_centered(Int(data["D"]), Float64(data["v_sd"]))
