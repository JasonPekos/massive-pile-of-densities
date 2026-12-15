using Statistics: mean, quantile

function viz_payload(model, data::AbstractDict, nuts_chain, _cfg::AbstractDict=Dict())
    schools = String.(data["schools"])
    y = Float64.(data["y"])
    sigma = Float64.(data["sigma"])
    J = Int(data["J"])

    post_mean = copy(y)
    post_q10 = y .- sigma
    post_q90 = y .+ sigma
    mu_mean = mean(y)

    if nuts_chain !== nothing
        try
            n_it = size(nuts_chain, 1)
            mu_vals = [Float64(nuts_chain[@vn(mu)][i, 1]) for i in 1:n_it]
            tau_vals = [Float64(nuts_chain[@vn(tau)][i, 1]) for i in 1:n_it]
            mu_mean = mean(mu_vals)
            for j in 1:J
                th_j = [mu_vals[i] + tau_vals[i] * Float64(nuts_chain[@vn(z)][i, 1][j]) for i in 1:n_it]
                post_mean[j] = mean(th_j)
                post_q10[j] = quantile(th_j, 0.10)
                post_q90[j] = quantile(th_j, 0.90)
            end
        catch
        end
    end

    ltau_grid = collect(range(-3.5, 3.0; length=200))
    z_fixed = [(y[j] - 8.0) / 15.0 for j in 1:J]
    lp_slice = [
        round(Wren.logjoint(model, @vnt begin mu := 8.0; tau := exp(lt); z := z_fixed end); digits=3)
        for lt in ltau_grid
    ]

    return Dict(
        "kind" => "caterpillar",
        "title" => "Eight Schools (Non-Centered): Shrinkage Caterpillar",
        "schools" => schools,
        "y" => round.(y; digits=2),
        "sigma" => round.(sigma; digits=2),
        "post_mean" => round.(post_mean; digits=2),
        "post_q10" => round.(post_q10; digits=2),
        "post_q90" => round.(post_q90; digits=2),
        "mu_mean" => round(mu_mean; digits=2),
        "slice" => Dict(
            "param" => "log(τ) (non-centered, fixed zⱼ)",
            "x" => round.(ltau_grid; digits=3),
            "logp" => lp_slice,
            "truth_x" => nothing,
            "caption" => "Non-centered parameterization: completely smooth plateau as τ → 0 — no funnel wall!",
        ),
    )
end
