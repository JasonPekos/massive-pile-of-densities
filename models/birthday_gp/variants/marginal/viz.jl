using Statistics: median

function viz_payload(model, data::AbstractDict, nuts_chain, _cfg::AbstractDict=Dict())
    t_obs = Float64.(data["t_obs"])
    y_obs = Float64.(data["y_obs"])
    t_all = Float64.(data["t_all"])
    period = Float64(data["period"])
    t_grid = collect(range(minimum(t_all), maximum(t_all); length=150))

    mu0_h, a1_h, l1_h, a2_h, lper_h, ldec_h, sig_h = 0.0, 0.5, 1.5, 0.6, 0.8, 4.0, 0.18
    if nuts_chain !== nothing
        try
            n_it = size(nuts_chain, 1)
            mu0_h = median(Float64(nuts_chain[@vn(intercept)][i, 1]) for i in 1:n_it)
            a1_h = median(Float64(nuts_chain[@vn(alpha_trend)][i, 1]) for i in 1:n_it)
            l1_h = median(Float64(nuts_chain[@vn(ell_trend)][i, 1]) for i in 1:n_it)
            a2_h = median(Float64(nuts_chain[@vn(alpha_qp)][i, 1]) for i in 1:n_it)
            lper_h = median(Float64(nuts_chain[@vn(ell_per)][i, 1]) for i in 1:n_it)
            ldec_h = median(Float64(nuts_chain[@vn(ell_decay)][i, 1]) for i in 1:n_it)
            sig_h = median(Float64(nuts_chain[@vn(sigma)][i, 1]) for i in 1:n_it)
        catch
        end
    end

    K_obs = _gp_latent_cov(t_obs, a1_h, l1_h, a2_h, lper_h, ldec_h, period)
    for i in eachindex(t_obs); K_obs[i, i] += sig_h^2; end
    alpha_vec = cholesky(Symmetric(K_obs)) \ (y_obs .- mu0_h)
    f_trend = mu0_h .+ _gp_trend_cov(t_grid, t_obs, a1_h, l1_h) * alpha_vec
    f_qp = _gp_qp_cov(t_grid, t_obs, a2_h, lper_h, ldec_h, period) * alpha_vec
    f_total = f_trend .+ f_qp

    lper_grid = collect(range(0.15, 3.0; length=140))
    lp_slice = [
        round(
            Wren.logjoint(
                model,
                @vnt begin
                    intercept := mu0_h
                    alpha_trend := a1_h
                    ell_trend := l1_h
                    alpha_qp := a2_h
                    ell_per := lv
                    ell_decay := ldec_h
                    sigma := sig_h
                end
            );
            digits=3,
        ) for lv in lper_grid
    ]

    return Dict(
        "kind" => "gp_decomp",
        "title" => "Birthday GP (Marginal): Analytical Decomposition + Forecast",
        "t" => round.(t_obs; digits=3),
        "y" => round.(y_obs; digits=3),
        "t_split" => round(maximum(t_obs); digits=3),
        "t_grid" => round.(t_grid; digits=3),
        "f_total" => round.(f_total; digits=3),
        "f_trend" => round.(f_trend; digits=3),
        "f_qp" => round.(f_qp; digits=3),
        "slice" => Dict(
            "param" => "Periodic Lengthscale ℓ_per",
            "x" => round.(lper_grid; digits=3),
            "logp" => lp_slice,
            "truth_x" => nothing,
            "caption" => "Marginal full-rank GP log-joint profile over ℓ_per.",
        ),
    )
end
