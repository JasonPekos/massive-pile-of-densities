using Random: Xoshiro

function viz_payload(model, data::AbstractDict, nuts_chain, _cfg::AbstractDict=Dict())
    D_dim = Int(data["D"])
    v_sd = Float64(data["v_sd"])

    x_grid = collect(range(-7.5, 7.5; length=48))
    v_grid = collect(range(-7.5, 6.5; length=44))
    lp_grid = [
        [
            round(max(-0.5 * (vv / v_sd)^2 - log(v_sd) - 0.5 * (xx / exp(0.5 * vv))^2 - 0.5 * vv - log(2pi), -24.0); digits=3)
            for xx in x_grid
        ] for vv in v_grid
    ]

    rng = Xoshiro(904)
    exact_pts = Vector{Vector{Float64}}()
    for _ in 1:120
        res = simulate(model, Wren.FromPrior(rng))
        rv = return_value(res)
        push!(exact_pts, [round(clamp(rv.x[1], -7.5, 7.5); digits=3), round(clamp(rv.v, -7.5, 6.5); digits=3)])
    end

    # Pushforward NUTS draws from (v, z) -> (x1 = exp(v/2)*z1, v) to compare directly in funnel space!
    nuts_pts = Vector{Vector{Float64}}()
    if nuts_chain !== nothing
        try
            n_it = size(nuts_chain, 1)
            for idx in round.(Int, range(1, n_it; length=min(160, n_it)))
                vv = Float64(nuts_chain[@vn(v)][idx, 1])
                z1 = Float64(nuts_chain[@vn(z)][idx, 1][1])
                x1 = exp(0.5 * vv) * z1
                push!(nuts_pts, [round(clamp(x1, -7.5, 7.5); digits=3), round(clamp(vv, -7.5, 6.5); digits=3)])
            end
        catch
        end
    end

    v_slice = collect(range(-8.0, 6.0; length=200))
    z_fixed = fill(0.08, D_dim)
    lp_slice = [round(Wren.logjoint(model, @vnt begin v := vv; z := z_fixed end); digits=3) for vv in v_slice]

    return Dict(
        "kind" => "funnel_2d",
        "title" => "Neal's Funnel (Non-Centered): Pushforward (x₁, v) NUTS Coverage",
        "x_grid" => round.(x_grid; digits=3),
        "v_grid" => round.(v_grid; digits=3),
        "lp_grid" => lp_grid,
        "exact_pts" => exact_pts,
        "nuts_pts" => nuts_pts,
        "slice" => Dict(
            "param" => "Log-scale v (non-centered, fixed z₁..z₉ = 0.08)",
            "x" => round.(v_slice; digits=3),
            "logp" => lp_slice,
            "truth_x" => 0.0,
            "caption" => "Non-centered parameterization: perfectly quadratic Gaussian parabola — NUTS glides smoothly into the deep funnel neck.",
        ),
    )
end
