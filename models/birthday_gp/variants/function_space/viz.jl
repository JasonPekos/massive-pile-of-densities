using Statistics: median

function viz_payload(model, data::AbstractDict, nuts_chain, _cfg::AbstractDict=Dict())
    t_obs = Float64.(data["t_obs"])
    y_obs = Float64.(data["y_obs"])
    t_all = Float64.(data["t_all"])
    T = length(t_all)

    f_draws = Vector{Vector{Float64}}()
    f_med = zeros(T)
    if nuts_chain !== nothing
        try
            n_it = size(nuts_chain, 1)
            f_mat = [Float64(nuts_chain[@vn(f)][i, 1][j]) for i in 1:n_it, j in 1:T]
            f_med = [median(@view f_mat[:, j]) for j in 1:T]
            for idx in round.(Int, range(max(1, n_it ÷ 3), n_it; length=min(8, n_it)))
                push!(f_draws, round.(f_mat[idx, :]; digits=3))
            end
        catch
        end
    end

    # Constrained log-joint slice along alpha_qp at fixed latent f (exposing the centered GP funnel!)
    a_grid = collect(range(0.05, 1.8; length=120))
    f_ref = isempty(f_draws) ? vcat(y_obs, zeros(T - length(y_obs))) : f_med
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
                    f := f_ref
                end
            );
            digits=3,
        ) for av in a_grid
    ]

    return Dict(
        "kind" => "gp_latent_draws",
        "title" => "Function-Space GP: Sampled Latent Trajectories (In-Sample + Forecast)",
        "t_obs" => round.(t_obs; digits=3),
        "y_obs" => round.(y_obs; digits=3),
        "t_all" => round.(t_all; digits=3),
        "t_split" => round(maximum(t_obs); digits=3),
        "f_median" => round.(f_med; digits=3),
        "f_draws" => f_draws,
        "slice" => Dict(
            "param" => "Seasonal Amplitude α₂ (centered, fixed latent f)",
            "x" => round.(a_grid; digits=3),
            "logp" => lp_slice,
            "truth_x" => nothing,
            "caption" => "Centered function-space GP: holding f fixed creates a steep funnel cliff as α₂ → 0.",
        ),
    )
end
