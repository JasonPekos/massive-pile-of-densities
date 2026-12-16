# Shared Quasi-Periodic GP Kernels (KernelFunctions.jl) & Φ Factorizations / Rotations
#
# Supports:
#   - Full-rank Cholesky:      Φ = chol(K)
#   - In-sample orthogonalized: Φ̃ = Φ · V where V diagonalizes Φ_obs' Φ_obs
#     (exact orthogonal rotation: Φ̃ Φ̃' = Φ Φ', diagonalizing conditional Hessian!)
#   - Low-rank Nyström:        Φ = K_{TM} · chol(K_{MM} + εI)^{-T} (+ optional rotation)

using LinearAlgebra: Symmetric, LowerTriangular, cholesky, eigen, diag, I
using KernelFunctions: SqExponentialKernel, PeriodicKernel, ScaleTransform, with_lengthscale, kernelmatrix

const _GP_JITTER = 1e-4

function _gp_kernel(alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, period)
    k_trend = (alpha_trend^2) * with_lengthscale(SqExponentialKernel(), ell_trend)
    k_per = PeriodicKernel(; r=[0.5 * ell_per]) ∘ ScaleTransform(1.0 / period)
    k_qp = (alpha_qp^2) * (k_per * with_lengthscale(SqExponentialKernel(), ell_decay))
    return k_trend + k_qp
end

function _gp_trend_cov(t1, t2, alpha_trend, ell_trend)
    k = (alpha_trend^2) * with_lengthscale(SqExponentialKernel(), ell_trend)
    return kernelmatrix(k, t1, t2)
end

function _gp_qp_cov(t1, t2, alpha_qp, ell_per, ell_decay, period)
    k_per = PeriodicKernel(; r=[0.5 * ell_per]) ∘ ScaleTransform(1.0 / period)
    k = (alpha_qp^2) * (k_per * with_lengthscale(SqExponentialKernel(), ell_decay))
    return kernelmatrix(k, t1, t2)
end

function _gp_latent_cov(t, alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, period; jitter::Float64=_GP_JITTER)
    K = kernelmatrix(_gp_kernel(alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, period), t)
    @inbounds for i in eachindex(t)
        K[i, i] += jitter
    end
    return K
end

function _gp_cross_cov(t1, t2, alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, period)
    return kernelmatrix(_gp_kernel(alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, period), t1, t2)
end

"""
    _reference_in_sample_rotation(t_all, n_obs, period, decomp, u_inducing) -> Matrix{Float64}

Precompute an exact orthogonal matrix `V0` diagonalizing `Φ_obs(θ₀)' Φ_obs(θ₀)` at
reference hyperparameters `θ₀` via `LinearAlgebra.eigen`. Right-multiplying `Φ(θ) * V0`
preserves `Φ(θ) Φ(θ)' = K(θ)` identically for all `θ` while avoiding `1/(λ_i - λ_j)` AD
singularities from coalescing trailing GP eigenvalues.
"""
function _reference_in_sample_rotation(t_all, n_obs::Int, period::Float64, decomp::Symbol, u_inducing)
    a1_0, l1_0, a2_0, lper_0, ldec_0 = 0.65, 1.8, 0.65, 0.9, 4.0
    if decomp === :cholesky
        K0 = _gp_latent_cov(t_all, a1_0, l1_0, a2_0, lper_0, ldec_0, period)
        L0 = Matrix(cholesky(Symmetric(K0)).L)
        L_oo = @view L0[1:n_obs, 1:n_obs]
        return Matrix{Float64}(eigen(Symmetric(L_oo' * L_oo)).vectors)
    elseif decomp === :nystrom
        K_mm = _gp_latent_cov(u_inducing, a1_0, l1_0, a2_0, lper_0, ldec_0, period; jitter=1e-3)
        K_tm = _gp_cross_cov(t_all, u_inducing, a1_0, l1_0, a2_0, lper_0, ldec_0, period)
        L_mm = LowerTriangular(cholesky(Symmetric(K_mm)).L)
        Phi0 = Matrix((L_mm \ K_tm')')
        Phi_obs = @view Phi0[1:n_obs, :]
        return Matrix{Float64}(eigen(Symmetric(Phi_obs' * Phi_obs)).vectors)
    else
        error("Unknown GP decomposition: $decomp")
    end
end

"""
    _compute_phi(t_all, n_obs, a1, l1, a2, lper, ldec, period, decomp, V_rot, u_inducing)

Construct the weight-space basis matrix `Φ` (`T × R`) such that `f = μ₀ + Φ z`
with `z ~ N(0, I_R)`:
  - `decomp == :cholesky`: exact full-rank `Φ = L` (`T × T`), `Φ Φ' = K`
  - `decomp == :nystrom`:  low-rank `Φ = K_{TM} L_{MM}^{-T}` (`T × M`)
  - When `V_rot !== nothing`: applies the exact orthogonal right-rotation `V_rot`
    to the in-sample block, preserving `Φ Φ'` identically while improving HMC conditioning.
"""
function _compute_phi(
    t_all, n_obs::Int, a1, l1, a2, lper, ldec, period, decomp::Symbol, V_rot, u_inducing
)
    if decomp === :cholesky
        K = _gp_latent_cov(t_all, a1, l1, a2, lper, ldec, period)
        L = Matrix(cholesky(Symmetric(K)).L)
        if V_rot !== nothing
            Phi = copy(L)
            Phi[:, 1:n_obs] = L[:, 1:n_obs] * V_rot
            return Phi
        end
        return L
    elseif decomp === :nystrom
        K_mm = _gp_latent_cov(u_inducing, a1, l1, a2, lper, ldec, period; jitter=1e-3)
        K_tm = _gp_cross_cov(t_all, u_inducing, a1, l1, a2, lper, ldec, period)
        L_mm = LowerTriangular(cholesky(Symmetric(K_mm)).L)
        Phi = Matrix((L_mm \ K_tm')')
        return V_rot !== nothing ? (Phi * V_rot) : Phi
    else
        error("Unknown GP decomposition: $decomp")
    end
end
