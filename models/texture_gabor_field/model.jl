# Closed-Universe Procedural Texture Synthesis: 2D Oriented Gabor Field
#
# Inverse rendering of a fixed-K superposition of localized 2D oriented Gabor
# wavelets observed on an H x W pixel grid under Gaussian sensor noise.
#
# Pathologies:
#   - Exact K! component permutation symmetry (label switching)
#   - Orientation/phase symmetries
#   - Severe spatial-frequency corrugation (many sharp local minima in freq/theta/phase)

using Wren
using Wren.Dists
import Distributions as D

function _render_gabor_patch(gx, gy, mu0, amp, freq, theta, phase, cx, cy, scale)
    K = length(amp)
    n_pix = length(gx)
    T_el = promote_type(
        typeof(mu0),
        eltype(amp),
        eltype(freq),
        eltype(theta),
        eltype(phase),
        eltype(cx),
        eltype(cy),
        eltype(scale),
    )
    img = fill(convert(T_el, mu0), n_pix)
    for k in 1:K
        ct = cos(theta[k])
        st = sin(theta[k])
        inv_2s2 = 0.5 / (scale[k] * scale[k])
        ak = amp[k]
        two_pi_fk = 2.0 * pi * freq[k]
        pk = phase[k]
        ux = cx[k]
        uy = cy[k]
        for i in 1:n_pix
            dx = gx[i] - ux
            dy = gy[i] - uy
            env = exp(-(dx * dx + dy * dy) * inv_2s2)
            proj = dx * ct + dy * st
            img[i] += ak * env * cos(two_pi_fk * proj + pk)
        end
    end
    return img
end

@wren function texture_gabor_field(gx, gy, pixels, K)
    mu0 ~ Normal(0.0, 1.0)
    sigma ~ HalfNormal(0.0, 0.5)

    @iid amp ~ HalfNormal(0.0, 1.5) size=K
    @iid freq ~ LogNormal(0.4, 0.6) size=K
    @iid theta ~ Uniform(-pi / 2, pi / 2) size=K
    @iid phase ~ Uniform(-pi, pi) size=K
    @iid cx ~ Normal(0.0, 0.6) size=K
    @iid cy ~ Normal(0.0, 0.6) size=K
    @iid scale ~ LogNormal(-0.3, 0.4) size=K

    img_pred = _render_gabor_patch(gx, gy, mu0, amp, freq, theta, phase, cx, cy, scale)

    @batch for i in eachindex(pixels)
        @observe pixels[i] ~ Normal(img_pred[i], sigma)
    end

    return img_pred
end

function build_model(data::AbstractDict)
    gx = Float64.(data["gx"])
    gy = Float64.(data["gy"])
    pixels = Float64.(data["pixels"])
    K = Int(data["K"])
    return texture_gabor_field(gx, gy, pixels, K)
end

function reference_logjoint(params, data::AbstractDict)
    gx = Float64.(data["gx"])
    gy = Float64.(data["gy"])
    pixels = Float64.(data["pixels"])
    K = Int(data["K"])

    mu0 = params[@vn(mu0)]
    sigma = params[@vn(sigma)]
    amp = params[@vn(amp)]
    freq = params[@vn(freq)]
    theta = params[@vn(theta)]
    phase = params[@vn(phase)]
    cx = params[@vn(cx)]
    cy = params[@vn(cy)]
    scale = params[@vn(scale)]

    lp = 0.0
    lp += D.logpdf(D.Normal(0.0, 1.0), mu0)
    lp += D.logpdf(D.truncated(D.Normal(0.0, 0.5); lower=0.0), sigma)
    for k in 1:K
        lp += D.logpdf(D.truncated(D.Normal(0.0, 1.5); lower=0.0), amp[k])
        lp += D.logpdf(D.LogNormal(0.4, 0.6), freq[k])
        lp += D.logpdf(D.Uniform(-pi / 2, pi / 2), theta[k])
        lp += D.logpdf(D.Uniform(-pi, pi), phase[k])
        lp += D.logpdf(D.Normal(0.0, 0.6), cx[k])
        lp += D.logpdf(D.Normal(0.0, 0.6), cy[k])
        lp += D.logpdf(D.LogNormal(-0.3, 0.4), scale[k])
    end

    img_pred = _render_gabor_patch(gx, gy, mu0, amp, freq, theta, phase, cx, cy, scale)
    for i in eachindex(pixels)
        lp += D.logpdf(D.Normal(img_pred[i], sigma), pixels[i])
    end
    return lp
end
