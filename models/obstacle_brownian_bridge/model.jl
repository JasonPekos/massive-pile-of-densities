# Path-Space / Conditioned SDE: 2D Obstacle-Avoidance Brownian Bridge (h-transform)
#
# Discretized Euler-Maruyama bridge for the 2D Langevin diffusion
#   dX_t = -∇V(X_t) dt + sigma dW_t,  X_0 = (-1, 0),  X_T = (+1, 0)
# with double-well + central Gaussian obstacle potential:
#   V(x, y) = lambda_x * (x^2 - 1)^2 + lambda_y * y^2 + obs_amp * exp(-(x^2 + y^2) / (2 * obs_width^2))
#
# Destroys vanilla HMC via two distinct mechanisms:
#   1. Topological bimodality: two symmetric homotopy classes passing above (y > 0)
#      vs. below (y < 0) the central repulsive obstacle.
#   2. Multiscale stiffness: tridiagonal bridge precision scales as O(1/dt) = O(M/T).

using Wren
using Wren.Dists
import Distributions as D

function _obstacle_drift(x, y, lambda_x, lambda_y, obs_amp, obs_width)
    inv_w2 = 1.0 / (obs_width * obs_width)
    bump = obs_amp * exp(-0.5 * (x * x + y * y) * inv_w2)
    # -∂V/∂x and -∂V/∂y
    bx = -4.0 * lambda_x * x * (x * x - 1.0) + bump * x * inv_w2
    by = -2.0 * lambda_y * y + bump * y * inv_w2
    return bx, by
end

@wren function obstacle_brownian_bridge(
    x_start, y_start, x_end, y_end, T, M, sigma, lambda_x, lambda_y, obs_amp, obs_width
)
    dt = T / (M + 1)
    step_sd = sigma * sqrt(dt)

    # Step 1 from fixed start endpoint (x_start, y_start)
    bx0, by0 = _obstacle_drift(x_start, y_start, lambda_x, lambda_y, obs_amp, obs_width)
    x1 ~ Normal(x_start + dt * bx0, step_sd)
    y1 ~ Normal(y_start + dt * by0, step_sd)

    # Interior Markov chain steps 2..M (type-stable allocation for AD)
    x = Vector{typeof(x1)}(undef, M)
    y = Vector{typeof(y1)}(undef, M)
    x[1] = x1
    y[1] = y1
    for k in 2:M
        bx, by = _obstacle_drift(x[k - 1], y[k - 1], lambda_x, lambda_y, obs_amp, obs_width)
        x[k] ~ Normal(x[k - 1] + dt * bx, step_sd)
        y[k] ~ Normal(y[k - 1] + dt * by, step_sd)
    end

    # Bridge conditioning at terminal endpoint (x_end, y_end)
    bxM, byM = _obstacle_drift(x[M], y[M], lambda_x, lambda_y, obs_amp, obs_width)
    @observe x_end ~ Normal(x[M] + dt * bxM, step_sd)
    @observe y_end ~ Normal(y[M] + dt * byM, step_sd)

    return (x=x, y=y)
end

function build_model(data::AbstractDict)
    return obstacle_brownian_bridge(
        Float64(data["x_start"]),
        Float64(data["y_start"]),
        Float64(data["x_end"]),
        Float64(data["y_end"]),
        Float64(data["T"]),
        Int(data["M"]),
        Float64(data["sigma"]),
        Float64(data["lambda_x"]),
        Float64(data["lambda_y"]),
        Float64(data["obs_amp"]),
        Float64(data["obs_width"]),
    )
end

function reference_logjoint(params, data::AbstractDict)
    x_start = Float64(data["x_start"])
    y_start = Float64(data["y_start"])
    x_end = Float64(data["x_end"])
    y_end = Float64(data["y_end"])
    T = Float64(data["T"])
    M = Int(data["M"])
    sigma = Float64(data["sigma"])
    lambda_x = Float64(data["lambda_x"])
    lambda_y = Float64(data["lambda_y"])
    obs_amp = Float64(data["obs_amp"])
    obs_width = Float64(data["obs_width"])

    dt = T / (M + 1)
    step_sd = sigma * sqrt(dt)

    xs = Vector{Float64}(undef, M)
    ys = Vector{Float64}(undef, M)
    xs[1] = params[@vn(x1)]
    ys[1] = params[@vn(y1)]
    for k in 2:M
        xs[k] = params[@vn(x[k])]
        ys[k] = params[@vn(y[k])]
    end

    lp = 0.0
    bx0, by0 = _obstacle_drift(x_start, y_start, lambda_x, lambda_y, obs_amp, obs_width)
    lp += D.logpdf(D.Normal(x_start + dt * bx0, step_sd), xs[1])
    lp += D.logpdf(D.Normal(y_start + dt * by0, step_sd), ys[1])

    for k in 2:M
        bx, by = _obstacle_drift(xs[k - 1], ys[k - 1], lambda_x, lambda_y, obs_amp, obs_width)
        lp += D.logpdf(D.Normal(xs[k - 1] + dt * bx, step_sd), xs[k])
        lp += D.logpdf(D.Normal(ys[k - 1] + dt * by, step_sd), ys[k])
    end

    bxM, byM = _obstacle_drift(xs[M], ys[M], lambda_x, lambda_y, obs_amp, obs_width)
    lp += D.logpdf(D.Normal(xs[M] + dt * bxM, step_sd), x_end)
    lp += D.logpdf(D.Normal(ys[M] + dt * byM, step_sd), y_end)
    return lp
end
