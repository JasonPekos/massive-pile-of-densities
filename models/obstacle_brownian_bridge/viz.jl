# Per-model visualization payload for the 2D Obstacle-Avoidance Brownian Bridge.

using Random: Xoshiro

function viz_payload(model, data::AbstractDict, nuts_chain)
    x_start = Float64(data["x_start"])
    y_start = Float64(data["y_start"])
    x_end = Float64(data["x_end"])
    y_end = Float64(data["y_end"])
    M = Int(data["M"])
    lambda_x = Float64(data["lambda_x"])
    lambda_y = Float64(data["lambda_y"])
    obs_amp = Float64(data["obs_amp"])
    obs_width = Float64(data["obs_width"])

    # Potential energy surface V(x, y) over [-1.6, 1.6] x [-1.35, 1.35]
    nx, ny = 44, 38
    xs_grid = collect(range(-1.6, 1.6; length=nx))
    ys_grid = collect(range(-1.35, 1.35; length=ny))
    V_mat = Vector{Vector{Float64}}()
    inv_2w2 = 0.5 / (obs_width * obs_width)
    for y in ys_grid
        row = Float64[]
        for x in xs_grid
            v = lambda_x * (x^2 - 1.0)^2 + lambda_y * y^2 + obs_amp * exp(-(x^2 + y^2) * inv_2w2)
            push!(row, round(min(v, 8.0); digits=3))
        end
        push!(V_mat, row)
    end

    # Forward unconditioned prior paths from Wren.simulate
    rng = Xoshiro(902)
    prior_paths = Vector{Dict{String,Any}}()
    for _ in 1:6
        res = simulate(model, Wren.FromPrior(rng))
        rv = return_value(res)
        px = vcat([x_start], Float64.(rv.x))
        py = vcat([y_start], Float64.(rv.y))
        push!(prior_paths, Dict("x" => round.(px; digits=3), "y" => round.(py; digits=3)))
    end

    # Posterior bridge trajectories from NUTS chain (if available)
    posterior_paths = Vector{Dict{String,Any}}()
    if nuts_chain !== nothing
        try
            n_it = size(nuts_chain, 1)
            idxs = round.(Int, range(max(1, n_it ÷ 3), n_it; length=min(10, n_it)))
            for idx in idxs
                px = Float64[x_start, Float64(nuts_chain[@vn(x1)][idx, 1])]
                py = Float64[y_start, Float64(nuts_chain[@vn(y1)][idx, 1])]
                for k in 2:M
                    push!(px, Float64(nuts_chain[@vn(x[k])][idx, 1]))
                    push!(py, Float64(nuts_chain[@vn(y[k])][idx, 1]))
                end
                push!(px, x_end)
                push!(py, y_end)
                push!(posterior_paths, Dict("x" => round.(px; digits=3), "y" => round.(py; digits=3)))
            end
        catch
        end
    end

    # Constrained log-joint slice along arch height h (y(t) = h * sin(pi * t / T))
    # Directly exposes the symmetric bimodal barrier above (h > 0) vs below (h < 0)!
    h_grid = collect(range(-1.3, 1.3; length=160))
    lp_slice = Float64[]
    ts = [k / (M + 1) for k in 1:M]
    base_x = [x_start + (x_end - x_start) * tk for tk in ts]
    for h in h_grid
        ys_arch = [h * sin(pi * tk) for tk in ts]
        vnt = @vnt begin
            x1 := base_x[1]
            y1 := ys_arch[1]
            x := base_x
            y := ys_arch
        end
        push!(lp_slice, round(Wren.logjoint(model, vnt); digits=3))
    end

    return Dict(
        "kind" => "bridge_2d",
        "title" => "2D Obstacle Potential & Conditioned Bridge Paths",
        "x_grid" => round.(xs_grid; digits=3),
        "y_grid" => round.(ys_grid; digits=3),
        "V_grid" => V_mat,
        "start" => [x_start, y_start],
        "finish" => [x_end, y_end],
        "prior_paths" => prior_paths,
        "posterior_paths" => posterior_paths,
        "slice" => Dict(
            "param" => "Bridge Midpoint Arch Height h",
            "x" => round.(h_grid; digits=3),
            "logp" => lp_slice,
            "truth_x" => nothing,
            "caption" => "Constrained log-joint along smooth arches y(t) = h sin(πt/T) — reveals the symmetric double-mode topological barrier around the obstacle.",
        ),
    )
end
