# Per-model visualization payload for the gallery's Top-Left quadrant.
# Evaluated inside the model's isolated module during `scripts/build_site.jl`.

using Random: Xoshiro

function viz_payload(model, data::AbstractDict, nuts_chain)
    t = Float64.(data["t"])
    rv = Float64.(data["rv"])
    rv_err = Float64.(data["rv_err"])
    gt = data["ground_truth"]

    t_min, t_max = minimum(t) - 1.5, maximum(t) + 1.5
    t_grid = collect(range(t_min, t_max; length=220))

    truth_curve = [
        _kepler_rv(
            ti,
            Float64(gt["gamma"]),
            Float64(gt["K"]),
            Float64(gt["P"]),
            Float64(gt["e"]),
            Float64(gt["omega"]),
            Float64(gt["M0"]),
        ) for ti in t_grid
    ]

    # 5 prior predictive curves drawn directly from the Wren model
    rng = Xoshiro(901)
    prior_curves = Vector{Vector{Float64}}()
    for _ in 1:5
        p = parameters(simulate(model, Wren.FromPrior(rng)))
        P = exp(p[@vn(log_P)])
        curve = [
            _kepler_rv(ti, p[@vn(gamma)], p[@vn(K)], P, p[@vn(e)], p[@vn(omega)], p[@vn(M0)])
            for ti in t_grid
        ]
        push!(prior_curves, round.(curve; digits=3))
    end

    # Posterior draw curves from NUTS chain (if available)
    posterior_curves = Vector{Vector{Float64}}()
    if nuts_chain !== nothing
        try
            n_it = size(nuts_chain, 1)
            idxs = round.(Int, range(max(1, n_it ÷ 3), n_it; length=min(8, n_it)))
            for idx in idxs
                g_v = Float64(nuts_chain[@vn(gamma)][idx, 1])
                K_v = Float64(nuts_chain[@vn(K)][idx, 1])
                P_v = exp(Float64(nuts_chain[@vn(log_P)][idx, 1]))
                e_v = Float64(nuts_chain[@vn(e)][idx, 1])
                w_v = Float64(nuts_chain[@vn(omega)][idx, 1])
                M0_v = Float64(nuts_chain[@vn(M0)][idx, 1])
                curve = [_kepler_rv(ti, g_v, K_v, P_v, e_v, w_v, M0_v) for ti in t_grid]
                push!(posterior_curves, round.(curve; digits=3))
            end
        catch
        end
    end

    # Real constrained log-density slice along orbital period P (exposing periodogram aliasing!)
    P_grid = collect(range(2.5, 40.0; length=260))
    lp_slice = Float64[]
    for P_val in P_grid
        vnt = @vnt begin
            gamma := Float64(gt["gamma"])
            K := Float64(gt["K"])
            log_P := log(P_val)
            e := Float64(gt["e"])
            omega := Float64(gt["omega"])
            M0 := Float64(gt["M0"])
            sigma_jit := Float64(gt["sigma_jit"])
        end
        push!(lp_slice, round(Wren.logjoint(model, vnt); digits=3))
    end

    return Dict(
        "kind" => "rv_timeseries",
        "title" => "Radial Velocity Time Series & Periodogram Profile",
        "t" => round.(t; digits=3),
        "rv" => round.(rv; digits=3),
        "rv_err" => round.(rv_err; digits=3),
        "t_grid" => round.(t_grid; digits=3),
        "truth_curve" => round.(truth_curve; digits=3),
        "prior_curves" => prior_curves,
        "posterior_curves" => posterior_curves,
        "slice" => Dict(
            "param" => "Orbital Period P (days)",
            "x" => round.(P_grid; digits=3),
            "logp" => lp_slice,
            "truth_x" => Float64(gt["P"]),
            "caption" => "Constrained log-joint slice varying P with other parameters fixed at ground truth — irregular cadence creates sharp aliased modes.",
        ),
    )
end
