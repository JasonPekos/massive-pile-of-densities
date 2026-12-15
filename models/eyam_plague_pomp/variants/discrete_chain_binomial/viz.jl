# Per-model visualization payload for 1666 Eyam Discrete Chain-Binomial SIR POMP
# Runs a fast mixed discrete-continuous MH pass to overlay real discrete compartment trajectories.

using Random: Xoshiro

function viz_payload(model, data::AbstractDict, _nuts_chain, _cfg::AbstractDict=Dict())
    times = Float64.(data["times"])
    S0, I0, R0, N = Int(data["S0"]), Int(data["I0"]), Int(data["R0"]), Int(data["N"])
    S_obs = vcat([S0], Int.(data["S_obs"]))
    I_obs = vcat([I0], Int.(data["I_obs"]))
    R_obs = vcat([R0], Int.(data["R_obs"]))
    T = length(data["dt"])

    # Build a sensible starting discrete trajectory matching observed increments
    dSI_cur = [max(0, S_obs[k] - S_obs[k + 1]) for k in 1:T]
    dIR_cur = [max(0, R_obs[k + 1] - R_obs[k]) for k in 1:T]
    beta_c, gamma_c, eps_c = 4.2, 2.5, 0.02

    function make_vnt(b, g, e, dsi, dir)
        return @vnt begin
            beta := b
            gamma := g
            eps := e
            dSI := Float64.(dsi)
            dIR := Float64.(dir)
        end
    end

    # Short mixed discrete-continuous MH to collect realistic posterior trajectories
    rng = Xoshiro(1666)
    lp_cur = Wren.logjoint(model, make_vnt(beta_c, gamma_c, eps_c, dSI_cur, dIR_cur))
    S_draws, I_draws, R_draws = Vector{Vector{Float64}}(), Vector{Vector{Float64}}(), Vector{Vector{Float64}}()
    for step in 1:600
        # Continuous proposal on (log beta, log gamma, logit eps)
        b_p = beta_c * exp(0.12 * randn(rng))
        g_p = gamma_c * exp(0.12 * randn(rng))
        e_p = 1.0 / (1.0 + exp(-(log(eps_c / (1.0 - eps_c)) + 0.25 * randn(rng))))
        lp_p = Wren.logjoint(model, make_vnt(b_p, g_p, e_p, dSI_cur, dIR_cur))
        # Hastings ratio for log-normal / logit-normal proposals
        log_q = log(b_p / beta_c) + log(g_p / gamma_c) + log((e_p * (1.0 - e_p)) / (eps_c * (1.0 - eps_c)))
        if isfinite(lp_p) && log(rand(rng)) < (lp_p - lp_cur + log_q)
            beta_c, gamma_c, eps_c, lp_cur = b_p, g_p, e_p, lp_p
        end
        # Discrete integer ±1/±2 sweep across k = 1..T
        for k in 1:T
            dsi_p = copy(dSI_cur)
            dsi_p[k] += rand(rng, (-2, -1, 1, 2))
            if dsi_p[k] >= 0
                lp_d = Wren.logjoint(model, make_vnt(beta_c, gamma_c, eps_c, dsi_p, dIR_cur))
                if isfinite(lp_d) && log(rand(rng)) < (lp_d - lp_cur)
                    dSI_cur, lp_cur = dsi_p, lp_d
                end
            end
            dir_p = copy(dIR_cur)
            dir_p[k] += rand(rng, (-2, -1, 1, 2))
            if dir_p[k] >= 0
                lp_d = Wren.logjoint(model, make_vnt(beta_c, gamma_c, eps_c, dSI_cur, dir_p))
                if isfinite(lp_d) && log(rand(rng)) < (lp_d - lp_cur)
                    dIR_cur, lp_cur = dir_p, lp_d
                end
            end
        end
        if step >= 200 && step % 60 == 0
            rv = return_value(model, Wren.FromValues(make_vnt(beta_c, gamma_c, eps_c, dSI_cur, dIR_cur)))
            push!(S_draws, Float64.(vcat([S0], rv.S)))
            push!(I_draws, Float64.(vcat([I0], rv.I)))
            push!(R_draws, Float64.(vcat([R0], rv.R)))
        end
    end

    # Constrained log-joint slice along transmission rate beta (holding discrete trajectory fixed)
    b_grid = collect(range(1.0, 10.0; length=160))
    lp_slice = [round(Wren.logjoint(model, make_vnt(bv, gamma_c, eps_c, dSI_cur, dIR_cur)); digits=3) for bv in b_grid]

    return Dict(
        "kind" => "sir_multinomial",
        "title" => "1666 Eyam Plague (Discrete Chain-Binomial): S, I, R Multinomial Fit",
        "N" => N,
        "times" => times,
        "S_obs" => S_obs,
        "I_obs" => I_obs,
        "R_obs" => R_obs,
        "S_draws" => S_draws,
        "I_draws" => I_draws,
        "R_draws" => R_draws,
        "sampler_label" => "Mixed-MH draws",
        "slice" => Dict(
            "param" => "Transmission rate β (months⁻¹, fixed discrete path)",
            "x" => round.(b_grid; digits=3),
            "logp" => lp_slice,
            "truth_x" => nothing,
            "caption" => "Constrained log-joint slice over β conditional on a posterior discrete transition path (dSI, dIR).",
        ),
    )
end
