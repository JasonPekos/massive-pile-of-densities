# Shared Quasi-Periodic GP Kernels & AD-Safe Φ Factorizations / Rotations
#
# Supports:
#   - Full-rank Cholesky:      Φ = chol(K)
#   - In-sample orthogonalized: Φ̃ = Φ · V where V diagonalizes Φ_obs' Φ_obs
#     (exact orthogonal rotation: Φ̃ Φ̃' = Φ Φ', diagonalizing conditional Hessian!)
#   - Low-rank Nyström:        Φ = K_{TM} · chol(K_{MM} + εI)^{-T} (+ optional rotation)

using LinearAlgebra: Symmetric, LowerTriangular, cholesky, diag, I

const _GP_JITTER = 1e-4

function _gp_trend_cov(t1, t2, alpha_trend, ell_trend)
    T_el = promote_type(eltype(t1), eltype(t2), typeof(alpha_trend), typeof(ell_trend))
    K = Matrix{T_el}(undef, length(t1), length(t2))
    a2 = alpha_trend * alpha_trend
    inv_2l2 = 0.5 / (ell_trend * ell_trend)
    @inbounds for j in eachindex(t2), i in eachindex(t1)
        d = t1[i] - t2[j]
        K[i, j] = a2 * exp(-(d * d) * inv_2l2)
    end
    return K
end

function _gp_qp_cov(t1, t2, alpha_qp, ell_per, ell_decay, period)
    T_el = promote_type(
        eltype(t1), eltype(t2), typeof(alpha_qp), typeof(ell_per), typeof(ell_decay), typeof(period)
    )
    K = Matrix{T_el}(undef, length(t1), length(t2))
    a2 = alpha_qp * alpha_qp
    inv_lper2 = 2.0 / (ell_per * ell_per)
    inv_2ldec2 = 0.5 / (ell_decay * ell_decay)
    pi_over_p = pi / period
    @inbounds for j in eachindex(t2), i in eachindex(t1)
        d = t1[i] - t2[j]
        s = sin(pi_over_p * d)
        K[i, j] = a2 * exp(-(s * s) * inv_lper2 - (d * d) * inv_2ldec2)
    end
    return K
end

function _gp_latent_cov(t, alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, period; jitter::Float64=_GP_JITTER)
    K = _gp_trend_cov(t, t, alpha_trend, ell_trend) .+
        _gp_qp_cov(t, t, alpha_qp, ell_per, ell_decay, period)
    @inbounds for i in eachindex(t)
        K[i, i] += jitter
    end
    return K
end

function _gp_cross_cov(t1, t2, alpha_trend, ell_trend, alpha_qp, ell_per, ell_decay, period)
    return _gp_trend_cov(t1, t2, alpha_trend, ell_trend) .+
           _gp_qp_cov(t1, t2, alpha_qp, ell_per, ell_decay, period)
end

# Pure-Julia fixed-sweep cyclic Jacobi symmetric eigensolver (ForwardDiff-safe!)
function _jacobi_sym_eig(A_in::AbstractMatrix{T}; sweeps::Int=8) where {T}
    n = size(A_in, 1)
    A = Matrix{T}(A_in)
    V = Matrix{T}(I, n, n)
    for _ in 1:sweeps
        @inbounds for p in 1:(n - 1), q in (p + 1):n
            apq = A[p, q]
            if abs(apq) > 1e-13
                app = A[p, p]
                aqq = A[q, q]
                tau = (aqq - app) / (2 * apq)
                t = tau >= 0 ? 1 / (tau + sqrt(1 + tau * tau)) : -1 / (-tau + sqrt(1 + tau * tau))
                c = 1 / sqrt(1 + t * t)
                s = t * c
                A[p, p] = app - t * apq
                A[q, q] = aqq + t * apq
                A[p, q] = zero(T)
                A[q, p] = zero(T)
                for r in 1:n
                    (r == p || r == q) && continue
                    arp, arq = A[r, p], A[r, q]
                    A[r, p] = c * arp - s * arq
                    A[p, r] = A[r, p]
                    A[r, q] = s * arp + c * arq
                    A[q, r] = A[r, q]
                end
                for r in 1:n
                    vrp, vrq = V[r, p], V[r, q]
                    V[r, p] = c * vrp - s * vrq
                    V[r, q] = s * vrp + c * vrq
                end
            end
        end
    end
    return diag(A), V
end

"""
    _reference_in_sample_rotation(t_all, n_obs, period, decomp, u_inducing) -> Matrix{Float64}

Precompute an exact orthogonal matrix `V0` diagonalizing `Φ_obs(θ₀)' Φ_obs(θ₀)` at
reference hyperparameters `θ₀`. Because `V0` is strictly orthogonal (`V0 V0' = I`),
right-multiplying `Φ(θ) * V0` preserves `Φ(θ) Φ(θ)' = K(θ)` identically for ALL `θ`
while avoiding `1/(λ_i - λ_j)` AD singularities from coalescing trailing GP eigenvalues.
"""
function _reference_in_sample_rotation(t_all, n_obs::Int, period::Float64, decomp::Symbol, u_inducing)
    # Prior-median reference hyperparameters
    a1_0, l1_0, a2_0, lper_0, ldec_0 = 0.65, 1.8, 0.65, 0.9, 4.0
    if decomp === :cholesky
        K0 = _gp_latent_cov(t_all, a1_0, l1_0, a2_0, lper_0, ldec_0, period)
        L0 = Matrix(cholesky(Symmetric(K0)).L)
        L_oo = @view L0[1:n_obs, 1:n_obs]
        _, V0 = _jacobi_sym_eig(L_oo' * L_oo; sweeps=10)
        return V0
    elseif decomp === :nystrom
        K_mm = _gp_latent_cov(u_inducing, a1_0, l1_0, a2_0, lper_0, ldec_0, period; jitter=1e-3)
        K_tm = _gp_cross_cov(t_all, u_inducing, a1_0, l1_0, a2_0, lper_0, ldec_0, period)
        L_mm = LowerTriangular(cholesky(Symmetric(K_mm)).L)
        Phi0 = Matrix((L_mm \ K_tm')')
        Phi_obs = @view Phi0[1:n_obs, :]
        _, V0 = _jacobi_sym_eig(Phi_obs' * Phi_obs; sweeps=10)
        return V0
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
