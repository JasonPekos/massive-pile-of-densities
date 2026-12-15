# Per-model visualization payload for Neal's Funnel (2D marginal contour + exact vs NUTS scatter).

using Random: Xoshiro
using Statistics: quantile

function viz_payload(model, data::AbstractDict, nuts_chain)
    D_dim = Int(data["D"])
    v_sd = Float64(data["v_sd"])

    # Exact 2D marginal log-density grid over (x1, v)
    nx, ny = 48, 44
    x_grid = collect(range(-7.5, 7.5; length=nx))
    v_grid = collect(range(-7.5, 6.5; length=ny))
    lp_grid = Vector{Vector{Float64}}()
    for vv in v_grid
        sd_x = exp(0.5 * vv)
        row = Float64[]
        for xx in x_grid
            lp = -0.5 * (vv / v_sd)^2 - log(v_sd) - 0.5 * (xx / sd_x)^2 - 0.5 * vv - log(2pi)
            push!(row, round(max(lp, -24.0); digits=3))
        end
        push!(lp_grid, row)
    end

    # Exact i.i.d. draws from the funnel (prior = target here!)
    rng = Xoshiro(904)
    exact_pts = Vector{Vector{Float64}}()
    for _ in 1:120
        p = parameters(simulate(model, Wren.FromPrior(rng)))
        push!(exact_pts, [round(clamp(p[@vn(x)][1], -7.5, 7.5); digits=3), round(clamp(p[@vn(v)], -7.5, 6.5); digits=3)])
    end

    # NUTS draws (visually shows whether centered NUTS enters the funnel neck v < -3!)
    nuts_pts = Vector{Vector{Float64}}()
    if nuts_chain !== nothing
        try
            n_it = size(nuts_chain, 1)
            idxs = round.(Int, range(1, n_it; length=min(160, n_it)))
            for idx in idxs
                vv = Float64(nuts_chain[@vn(v)][idx, 1])
                x1 = Float64(nuts_chain[@vn(x)][idx, 1][1])
                push!(nuts_pts, [round(clamp(x1, -7.5, 7.5); digits=3), round(clamp(vv, -7.5, 6.5); digits=3)])
            end
        catch
        end
    end

    # Constrained log-joint slice along v with x_i = 0.08 (exposing the asymmetric funnel cliff!)
    v_slice = collect(range(-8.0, 6.0; length=200))
    lp_slice = Float64[]
    x_fixed = fill(0.08, D_dim)
    for vv in v_slice
        vnt = @vnt begin
            v := vv
            x := x_fixed
        end
        push!(lp_slice, round(Wren.logjoint(model, vnt); digits=3))
    end

    return Dict(
        "kind" => "funnel_2d",
        "title" => "Neal's Funnel (x₁, v) Density & Centered NUTS Coverage",
        "x_grid" => round.(x_grid; digits=3),
        "v_grid" => round.(v_grid; digits=3),
        "lp_grid" => lp_grid,
        "exact_pts" => exact_pts,
        "nuts_pts" => nuts_pts,
        "slice" => Dict(
            "param" => "Log-scale v (with x₁..x₉ = 0.08)",
            "x" => round.(v_slice; digits=3),
            "logp" => lp_slice,
            "truth_x" => 0.0,
            "caption" => "Constrained log-joint slice along v at fixed small x_i = 0.08 — steep wall as v → -∞ where exp(-v) explodes.",
        ),
    )
end
