using Statistics: median

function viz_payload(model, data::AbstractDict, nuts_chain, cfg::AbstractDict=Dict())
    t_all, y_obs, n_obs, period, decomp, V_rot, u_inducing, r_dim = _parse_ws_config(data, cfg)
    rotate = get(cfg, "rotate", "none")
    t_obs = Float64.(data["t_obs"])
    T = length(t_all)

    f_draws = Vector{Vector{Float64}}()
    f_med = zeros(T)
    if nuts_chain !== nothing
        try
            n_it = size(nuts_chain, 1)
            f_mat = Matrix{Float64}(undef, n_it, T)
            for i in 1:n_it
                mu0 = Float64(nuts_chain[@vn(intercept)][i, 1])
                a1 = Float64(nuts_chain[@vn(alpha_trend)][i, 1])
                l1 = Float64(nuts_chain[@vn(ell_trend)][i, 1])
                a2 = Float64(nuts_chain[@vn(alpha_qp)][i, 1])
                lper = Float64(nuts_chain[@vn(ell_per)][i, 1])
                ldec = Float64(nuts_chain[@vn(ell_decay)][i, 1])
                zv = Float64.(nuts_chain[@vn(z)][i, 1])
                Phi = _compute_phi(t_all, n_obs, a1, l1, a2, lper, ldec, period, decomp, V_rot, u_inducing)
                f_mat[i, :] = mu0 .+ Phi * zv
            end
            f_med = [median(@view f_mat[:, j]) for j in 1:T]
            for idx in round.(Int, range(max(1, n_it ÷ 3), n_it; length=min(8, n_it)))
                push!(f_draws, round.(f_mat[idx, :]; digits=3))
            end
        catch
        end
    end

    # Constrained log-joint slice along alpha_qp at fixed whitened z (no funnel cliff!)
    a_grid = collect(range(0.05, 1.8; length=120))
    z_fixed = zeros(r_dim)
    z_fixed[1] = 0.5
    lp_slice = [
        round(
            Wren.logjoint(
                model,
                @vnt begin
                    intercept := 0.0
                    alpha_trend := 0.5
                    ell_trend := 1.5
                    alpha_qp := av
                    ell_per := 0.8
                    ell_decay := 4.0
                    sigma := 0.18
                    z := z_fixed
                end
            );
            digits=3,
        ) for av in a_grid
    ]

    return Dict(
        "kind" => "gp_latent_draws",
        "title" => "Weight-Space GP ($(decomp), $(rotate)): Latent Draws + Forecast",
        "t_obs" => round.(t_obs; digits=3),
        "y_obs" => round.(y_obs; digits=3),
        "t_all" => round.(t_all; digits=3),
        "t_split" => round(maximum(t_obs); digits=3),
        "f_median" => round.(f_med; digits=3),
        "f_draws" => f_draws,
        "slice" => Dict(
            "param" => "Seasonal Amplitude α₂ (weight-space, fixed whitened z)",
            "x" => round.(a_grid; digits=3),
            "logp" => lp_slice,
            "truth_x" => nothing,
            "caption" => "Whitened weight-space GP (decomp=$(decomp), rotate=$(rotate)): completely smooth as α₂ → 0!",
        ),
    )
end
