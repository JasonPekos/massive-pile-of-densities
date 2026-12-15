# Per-model visualization payload for Birthday Problem Full-Rank Quasi-Periodic GP
# Computes exact analytical GP posterior decomposition: f_total = mu0 + f_trend + f_qp.

using LinearAlgebra: Symmetric, cholesky
using Statistics: median

function viz_payload(model, data::AbstractDict, nuts_chain)
    t = Float64.(data["t"])
    y = Float64.(data["y"])
    period = Float64(data["period"])
    gt = data["ground_truth"]
    t_grid = collect(range(minimum(t), maximum(t); length=160))

    # Extract posterior median hyperparameters from NUTS (or fallback to sensible values)
    mu0_h, a1_h, l1_h, a2_h, lper_h, ldec_h, sig_h = 0.0, 0.5, 1.5, 0.6, 0.8, 4.0, 0.18
    if nuts_chain !== nothing
        try
            n_it = size(nuts_chain, 1)
            mu0_h = median([Float64(nuts_chain[@vn(intercept)][i, 1]) for i in 1:n_it])
            a1_h = median([Float64(nuts_chain[@vn(alpha_trend)][i, 1]) for i in 1:n_it])
            l1_h = median([Float64(nuts_chain[@vn(ell_trend)][i, 1]) for i in 1:n_it])
            a2_h = median([Float64(nuts_chain[@vn(alpha_qp)][i, 1]) for i in 1:n_it])
            lper_h = median([Float64(nuts_chain[@vn(ell_per)][i, 1]) for i in 1:n_it])
            ldec_h = median([Float64(nuts_chain[@vn(ell_decay)][i, 1]) for i in 1:n_it])
            sig_h = median([Float64(nuts_chain[@vn(sigma)][i, 1]) for i in 1:n_it])
        catch
        end
    end

    # Analytical GP posterior mean decomposition at t_grid given posterior median hyperparameters
    K_obs = _quasiperiodic_cov(t, a1_h, l1_h, a2_h, lper_h, ldec_h, sig_h, period)
    alpha_vec = cholesky(Symmetric(K_obs)) \ (y .- mu0_h)
    K_star_trend = _gp_trend_cov(t_grid, t, a1_h, l1_h)
    K_star_qp = _gp_qp_cov(t_grid, t, a2_h, lper_h, ldec_h, period)

    f_trend = mu0_h .+ K_star_trend * alpha_vec
    f_qp = K_star_qp * alpha_vec
    f_total = f_trend .+ f_qp

    # Constrained log-joint slice along periodic lengthscale ell_per
    lper_grid = collect(range(0.15, 3.0; length=140))
    lp_slice = Float64[]
    for lp_val in lper_grid
        vnt = @vnt begin
            intercept := mu0_h
            alpha_trend := a1_h
            ell_trend := l1_h
            alpha_qp := a2_h
            ell_per := lp_val
            ell_decay := ldec_h
            sigma := sig_h
        end
        push!(lp_slice, round(Wren.logjoint(model, vnt); digits=3))
    end

    return Dict(
        "kind" => "gp_decomp",
        "title" => "Full-Rank Quasi-Periodic GP Decomposition (Trend + Yearly Cycle)",
        "t" => round.(t; digits=3),
        "y" => round.(y; digits=3),
        "t_grid" => round.(t_grid; digits=3),
        "f_total" => round.(f_total; digits=3),
        "f_trend" => round.(f_trend; digits=3),
        "f_qp" => round.(f_qp; digits=3),
        "truth_trend" => Float64.(gt["trend"]),
        "slice" => Dict(
            "param" => "Periodic Lengthscale ℓ_per",
            "x" => round.(lper_grid; digits=3),
            "logp" => lp_slice,
            "truth_x" => nothing,
            "caption" => "Constrained full-rank GP marginal log-joint varying ℓ_per — illustrates flat right tail / weak lengthscale identifiability.",
        ),
    )
end
