################################################################################################
#Finite-correlation-length extrapolations
################################################################################################

#least-squares line y = y₀ + k x; residual = root mean square of the misfit
function _linear_fit(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    length(x) == length(y) >= 2 || throw(ArgumentError("need at least two points of equal length"))
    X = hcat(ones(length(x)), x)
    c = X \ y
    return (; intercept = c[1], slope = c[2], residual = norm(X * c - y) / sqrt(length(y)))
end

"""
    extrapolate_energy(ξ, e)

Least-squares fit e = e∞ + α/ξ³ of energies per site `e` against correlation lengths `ξ`, the law of
a state that breaks a continuous symmetry at finite correlation length (Rader & Läuchli,
arXiv:1803.08566). Each pair (ξ, e) belongs to one state and one environment; ξ is underestimated
at small χ, which biases e∞: converge it in χ or refine it with
[`extrapolate_correlation_length`](@ref). Returns `(; intercept = e∞, slope = α, residual)`, the
residual being the rms misfit.
"""
extrapolate_energy(ξ::AbstractVector{<:Real}, e::AbstractVector{<:Real}) = _linear_fit(ξ .^ -3, e)

"""
    extrapolate_condensate(ξ, n₀)

Least-squares fit n₀ = n₀∞ + β/ξ of a condensate density (|⟨a⟩|² or n₀) against correlation lengths
`ξ`, linear in 1/ξ (Rader & Läuchli, arXiv:1803.08566). Returns `(; intercept, slope, residual)`.
"""
extrapolate_condensate(ξ::AbstractVector{<:Real}, n0::AbstractVector{<:Real}) = _linear_fit(1 ./ ξ, n0)

"""
    extrapolate_correlation_length(ε, δ)

Rams–Czarnik–Cincio refinement (arXiv:1801.08554): fit ε = 1/ξ∞ + k δ with ε = −ln|λ₁/λ₀| = 1/ξ and
δ = ln|λ₁/λ₂| from the transfer-matrix spectra at several χ (fields `ε` and `δ` of
[`measure`](@ref)). Returns `(; ξ = 1/intercept, intercept, slope, residual)`; ξ = Inf when the
intercept vanishes or is negative (a gapless extrapolation).
"""
function extrapolate_correlation_length(ε::AbstractVector{<:Real}, δ::AbstractVector{<:Real})
    f = _linear_fit(δ, ε)
    return (; ξ = f.intercept > 0 ? 1 / f.intercept : Inf, f...)
end
