# Per-model visualization payload for 1666 Eyam Continuous Stochastic-Forcing SIR POMP

function viz_payload(model, data::AbstractDict, nuts_chain, _cfg::AbstractDict=Dict())
    times = Float64.(data["times"])
    S0, I0, R0, N = Float64(data["S0"]), Float64(data["I0"]), Float64(data["R0"]), Int(data["N"])
    S_obs = vcat([Int(S0)], Int.(data["S_obs"]))
    I_obs = vcat([Int(I0)], Int.(data["I_obs"]))
    R_obs = vcat([Int(R0)], Int.(data["R_obs"]))
    dt = Float64.(data["dt"])
    T = length(dt)

    S_draws, I_draws, R_draws = Vector{Vector{Float64}}(), Vector{Vector{Float64}}(), Vector{Vector{Float64}}()
    if nuts_chain !== nothing
        try
            n_it = size(nuts_chain, 1)
            for idx in round.(Int, range(max(1, n_it ÷ 3), n_it; length=min(8, n_it)))
                g_v = Float64(nuts_chain[@vn(gamma)][idx, 1])
                lb = Vector{Float64}(undef, T)
                lb[1] = Float64(nuts_chain[@vn(log_beta1)][idx, 1])
                for k in 2:T
                    lb[k] = Float64(nuts_chain[@vn(log_beta[k])][idx, 1])
                end
                s_c, i_c, r_c = S0, I0, R0
                sd, id, rd = Float64[S0], Float64[I0], Float64[R0]
                for k in 1:T
                    s_c, i_c, r_c = _sir_step_interval(s_c, i_c, r_c, exp(lb[k]), g_v, dt[k], N)
                    push!(sd, round(s_c; digits=2))
                    push!(id, round(i_c; digits=2))
                    push!(rd, round(r_c; digits=2))
                end
                push!(S_draws, sd)
                push!(I_draws, id)
                push!(R_draws, rd)
            end
        catch
        end
    end

    # Constrained log-joint slice along log(sigma_beta) (exposing process-noise funnel!)
    ls_grid = collect(range(-3.5, 0.8; length=160))
    lb_ref = fill(log(4.5), T)
    lp_slice = [
        round(
            Wren.logjoint(
                model,
                @vnt begin
                    gamma := 2.6
                    sigma_beta := exp(ls)
                    eps := 0.02
                    log_beta1 := lb_ref[1]
                    log_beta := lb_ref
                end
            );
            digits=3,
        ) for ls in ls_grid
    ]

    return Dict(
        "kind" => "sir_multinomial",
        "title" => "1666 Eyam Plague (Stochastic-Forcing): S, I, R Multinomial Fit",
        "N" => N,
        "times" => times,
        "S_obs" => S_obs,
        "I_obs" => I_obs,
        "R_obs" => R_obs,
        "S_draws" => S_draws,
        "I_draws" => I_draws,
        "R_draws" => R_draws,
        "sampler_label" => "NUTS draws",
        "slice" => Dict(
            "param" => "log(σ_β) (process-noise scale of log β_k)",
            "x" => round.(ls_grid; digits=3),
            "logp" => lp_slice,
            "truth_x" => nothing,
            "caption" => "Constrained log-joint slice over log(σ_β) — exhibits the classic POMP process-noise funnel when log β_k varies across intervals.",
        ),
    )
end
