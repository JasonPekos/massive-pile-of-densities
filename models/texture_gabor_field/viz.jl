# Per-model visualization payload for the Closed-Universe 2D Gabor Texture Field.

using Random: Xoshiro

function viz_payload(model, data::AbstractDict, nuts_chain)
    H = Int(data["H"])
    W = Int(data["W"])
    K = Int(data["K"])
    gx = Float64.(data["gx"])
    gy = Float64.(data["gy"])
    pixels = Float64.(data["pixels"])
    gt = data["ground_truth"]

    truth_img = _render_gabor_patch(
        gx,
        gy,
        Float64(gt["mu0"]),
        Float64.(gt["amp"]),
        Float64.(gt["freq"]),
        Float64.(gt["theta"]),
        Float64.(gt["phase"]),
        Float64.(gt["cx"]),
        Float64.(gt["cy"]),
        Float64.(gt["scale"]),
    )

    # Prior predictive texture draws
    rng = Xoshiro(903)
    prior_imgs = Vector{Vector{Float64}}()
    for _ in 1:3
        res = simulate(model, Wren.FromPrior(rng))
        push!(prior_imgs, round.(Float64.(return_value(res)); digits=3))
    end

    # Posterior draw reconstructions from NUTS chain (if available)
    posterior_imgs = Vector{Vector{Float64}}()
    if nuts_chain !== nothing
        try
            n_it = size(nuts_chain, 1)
            idxs = round.(Int, range(max(1, n_it ÷ 2), n_it; length=min(3, n_it)))
            for idx in idxs
                mu0_v = Float64(nuts_chain[@vn(mu0)][idx, 1])
                amp_v = Float64.(nuts_chain[@vn(amp)][idx, 1])
                freq_v = Float64.(nuts_chain[@vn(freq)][idx, 1])
                theta_v = Float64.(nuts_chain[@vn(theta)][idx, 1])
                phase_v = Float64.(nuts_chain[@vn(phase)][idx, 1])
                cx_v = Float64.(nuts_chain[@vn(cx)][idx, 1])
                cy_v = Float64.(nuts_chain[@vn(cy)][idx, 1])
                scale_v = Float64.(nuts_chain[@vn(scale)][idx, 1])
                img = _render_gabor_patch(gx, gy, mu0_v, amp_v, freq_v, theta_v, phase_v, cx_v, cy_v, scale_v)
                push!(posterior_imgs, round.(img; digits=3))
            end
        catch
        end
    end

    # Constrained log-joint slice along spatial frequency freq[1] (exposing corrugated local modes!)
    f_grid = collect(range(0.35, 4.2; length=200))
    lp_slice = Float64[]
    base_freq = Float64.(gt["freq"])
    for fv in f_grid
        f_vec = copy(base_freq)
        f_vec[1] = fv
        vnt = @vnt begin
            mu0 := Float64(gt["mu0"])
            sigma := Float64(gt["sigma"])
            amp := Float64.(gt["amp"])
            freq := f_vec
            theta := Float64.(gt["theta"])
            phase := Float64.(gt["phase"])
            cx := Float64.(gt["cx"])
            cy := Float64.(gt["cy"])
            scale := Float64.(gt["scale"])
        end
        push!(lp_slice, round(Wren.logjoint(model, vnt); digits=3))
    end

    return Dict(
        "kind" => "gabor_2d",
        "title" => "2D Gabor Texture Patch & Spatial-Frequency Profile",
        "H" => H,
        "W" => W,
        "observed_img" => round.(pixels; digits=3),
        "truth_img" => round.(truth_img; digits=3),
        "prior_imgs" => prior_imgs,
        "posterior_imgs" => posterior_imgs,
        "slice" => Dict(
            "param" => "Component-1 Spatial Frequency freq[1]",
            "x" => round.(f_grid; digits=3),
            "logp" => lp_slice,
            "truth_x" => Float64(gt["freq"][1]),
            "caption" => "Constrained log-joint slice varying freq[1] — shows corrugated local minima from sinusoidal phase/frequency interference.",
        ),
    )
end
