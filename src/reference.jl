################################################################################################
#References on the plane: mean field and the exact Gaussian state of the Bogoliubov Hamiltonian
#H2 of the lattice. None of them uses a tensor network.
#
#H2 = Σ b⁺(T + μ)b + (μ/2) Σ (bb + b⁺b⁺), T the kinetic matrix of symbol e(q) = [ε(qₓΔ) + ε(q_yΔ)]/Δ².
#With b_q = (x + ip)/√2, each pair (q, -q) is (e + 2μ)x²/2 + e p²/2 - (e + μ)/2: in the ground state
#⟨x²⟩ = X = ½√(e/(e+2μ)), ⟨p²⟩ = P = ½√((e+2μ)/e), and with s = √(e/(e+2μ))
#
#    energy  ½[E - e - μ] = -μ²/2(E + e + μ),   E = √(e(e+2μ)),
#    ⟨b⁺b⟩   (X + P - 1)/2 = (1 - s)²/4s,
#    ⟨bb⟩    (X - P)/2 = -μ/2s(e + 2μ),
#
#per mode, all free of cancellation. ⟨b⁺b⟩ and ⟨bb⟩ diverge as 1/|q| at q = 0 (Goldstone mode):
#integrable, and smooth in polar coordinates, where the Jacobian r absorbs it. The Brillouin-zone
#integrals are therefore done on polar Gauss nodes graded around q = 0 (the sound branch point of E
#is at |θ| ≈ √(2μ)Δ), which converge exponentially; test_reference checks them against the
#trapezoidal sum with the Epstein-zeta correction of the zero mode used by the design note.
################################################################################################

"""
    gross_pitaevskii(gas::PlaneGas)

Mean field of the lattice model at its bare coupling: `(; Ω, n, α)` with Ω/A = -μ²/4c, n = μ/2c and
α = √(μΔ²/2c) the coherent amplitude of a site. A product of coherent states |α⟩ gives exactly this
energy, since Σₛ Kₛ = 0 and (for `:galerkin`) Γ4 sums to 1 per axis. It is not the physics: only
mean field plus fluctuations is independent of Δ.
"""
function gross_pitaevskii(gas::PlaneGas)
    (; μ, c) = gas
    return (; Ω = -μ^2 / (4c), n = μ / (2c), α = sqrt(μ * lattice_spacing(gas)^2 / (2c)))
end

#mean over the Brillouin zone [-π, π]² of f(e(θ), θ₁, θ₂) for f even in θ₁ and θ₂, with e(θ) the
#kinetic symbol in physical units at spacing Δ; `scale` is the infrared scale in units 1/Δ
function zone_mean(f, Δ::Real, scale::Real; wavelet::Symbol = :D6, nθ::Integer = 96, nr::Integer = 24)
    K = kinetic(wavelet)
    q1, q2, w = polar_rule(nθ, nr; scale)
    total = 0.0
    for i in eachindex(w)
        e = (dispersion(q1[i]; K) + dispersion(q2[i]; K)) / Δ^2
        total += w[i] * f(e, q1[i], q2[i])
    end
    return total / π^2
end

"""
    lattice_fluctuation(r::Integer; μ, wavelet=:D6)

Gaussian correction e_fl to the mean-field grand potential per unit area of the lattice model at
resolution `r` (Δ = 2⁻ʳ) on the plane,

    e_fl = ½ ∫_BZ d²q/(2π)² [E - e - μ],   E = √(e(e + 2μ)),   e = [ε(qₓΔ) + ε(q_yΔ)]/Δ²,

so that Ω/A = -μ²/4c + e_fl at Bogoliubov level. It is the exact ground-state energy per site of H2
in code units (H_code = 4ʳ H). It does not depend on c, and decreases by μ² ln2/8π each time Δ is
halved. -0.069069, -0.095188, -0.122322 μ² at r = 1, 2, 3 and μ = 1.
"""
lattice_fluctuation(r::Integer; μ::Real, wavelet::Symbol = :D6) =
    zone_mean((e, _, _) -> -μ^2 / (2 * (sqrt(e * (e + 2μ)) + e + μ)), 2.0^(-r), sqrt(2μ) * 2.0^(-r); wavelet) * 4.0^r

"""
    bogoliubov(gas::PlaneGas)

Bogoliubov estimate of the lattice model: `(; Ω, n)` with Ω/A = -μ²/4c + e_fl
([`lattice_fluctuation`](@ref)) and n = -∂(Ω/A)/∂μ at fixed bare coupling,
n = μ/2c + ½∫_BZ d²q/(2π)² [1 - √(e/(e + 2μ))]. At a fixed matching point κ the calibrated c does
not depend on μ, and this is also -∂Ω/∂μ at fixed a. If the matching point follows μ (κ² = μ, as
the design note suggests), dc/dμ = c²ρ'Δ²/2π from C_κ ≈ C + ρ'(κΔ)², and -dΩ/dμ at fixed a is
smaller than this n by μ²ρ'Δ²/8π (ρ' ≈ 0.27: 0.2 % at ξ/4).
"""
function bogoliubov(gas::PlaneGas)
    (; μ, c, r, wavelet) = gas
    Δ = lattice_spacing(gas)
    #-∂e_fl/∂μ: the c-independent part of the density, larger than the depletion ⟨b⁺b⟩/Δ²
    fluctuation_density = zone_mean((e, _, _) -> (1 - sqrt(e / (e + 2μ))) / 2, Δ, sqrt(2μ) * Δ; wavelet) / Δ^2
    return (; Ω = -μ^2 / (4c) + lattice_fluctuation(r; μ, wavelet), n = μ / (2c) + fluctuation_density)
end

"""
    h2_reference(r; μ, R=0:16, wavelet=:D6)

Exact Gaussian ground state of the Bogoliubov Hamiltonian H2 (see the header of this file) on the
lattice of spacing Δ = 2⁻ʳ, per site: `(; e, nb, pair, G, F)` with `e` the energy per site in code
units (= e_fl per unit area, [`lattice_fluctuation`](@ref)), `nb` = ⟨b⁺b⟩, `pair` = ⟨bb⟩ (real),
and `G[i]` = ⟨b⁺₀ b_R⟩, `F[i]` = ⟨b₀ b_R⟩ for R = `R[i]` sites along an axis. At μ = 1 and r = 2:
e = -0.095188, ⟨b⁺b⟩ = 2.451e-3, ⟨bb⟩ = -1.314e-2. G(R) ≈ -F(R) ≈ (√2/8π)(Δ/ξ)/R at large R.
"""
function h2_reference(r::Integer; μ::Real, R = 0:16, wavelet::Symbol = :D6)
    Δ = 2.0^(-r)
    scale = sqrt(2μ) * Δ
    Rmax = maximum(R; init = 0)
    #cos(qₓR) oscillates: the rule grows with the largest distance
    nθ, nr = 96 + 6 * Rmax, 24 + Rmax ÷ 2
    occupation(e) = (s = sqrt(e / (e + 2μ)); (1 - s)^2 / (4s))
    anomalous(e) = -μ / (2 * sqrt(e / (e + 2μ)) * (e + 2μ))
    G = [zone_mean((e, q1, _) -> occupation(e) * cos(q1 * j), Δ, scale; wavelet, nθ, nr) for j in R]
    F = [zone_mean((e, q1, _) -> anomalous(e) * cos(q1 * j), Δ, scale; wavelet, nθ, nr) for j in R]
    return (; e = lattice_fluctuation(r; μ, wavelet),
            nb = zone_mean((e, _, _) -> occupation(e), Δ, scale; wavelet),
            pair = zone_mean((e, _, _) -> anomalous(e), Δ, scale; wavelet), G, F)
end

#½[(e+2μ)X_m + eP_m - E] ≥ 0, the excess energy of the mode under H2 when its state is the ground
#state of the gapped quadratic form (e + m² + 2μ)x²/2 + (e + m²)p²/2, written as a square
function gap_penalty(e::Real, m::Real, μ::Real)
    V, W = e + m^2 + 2μ, e + m^2
    return (2μ * m^2)^2 / (4 * sqrt(V * W) * (sqrt((e + 2μ) * W) + sqrt(e * V))^2)
end

"""
    gapped_h2_energy(r, m; μ, wavelet=:D6)

Energy per site (code units, = per unit area) of H2 on the lattice of spacing Δ = 2⁻ʳ in the
Gaussian ground state of the same Hamiltonian with a Goldstone mass `m` (physical units: the
dispersion becomes √((e + m²)(e + m² + 2μ))). It is the proxy for a state of finite correlation
length ξ_D = 1/m, as an iPEPS at finite (D, χ); the excess over [`lattice_fluctuation`](@ref)
tends to [`infrared_penalty`](@ref)(1/m) as Δ → 0.
"""
function gapped_h2_energy(r::Integer, m::Real; μ::Real, wavelet::Symbol = :D6)
    m > 0 || throw(ArgumentError("the Goldstone mass must be positive, got $m"))
    Δ = 2.0^(-r)
    excess = zone_mean((e, _, _) -> gap_penalty(e, m, μ), Δ, min(m, sqrt(2μ)) * Δ; wavelet) / Δ^2
    return lattice_fluctuation(r; μ, wavelet) + excess
end

"""
    infrared_penalty(ξD; μ)

Excess energy per unit area, in the continuum (e = q²), of the Gaussian state whose Goldstone mode
has the mass m = 1/`ξD`, over the ground state of H2: ½∫d²q/(2π)² [(e+2μ)X_m + eP_m - E]. It is
UV-finite and tends to √(μ/2)/(12π ξD³) = μ²(ξ/ξD)³/(12√2 π) = 0.018757 μ²(ξ/ξD)³ for ξD ≫ ξ
(scaling q = m x, x = sinh t, the integral is ∫sinh t e^{-2t} dt = 1/3).
"""
function infrared_penalty(ξD::Real; μ::Real)
    ξD > 0 || throw(ArgumentError("ξD must be positive, got $ξD"))
    m = 1 / ξD
    f(q) = q * gap_penalty(q^2, m, μ) / (2π)
    #panels graded from the smallest of the two infrared scales m and √(2μ), up to Q, then q = Q/t
    small, Q = min(m, sqrt(2μ)), 40 * max(m, sqrt(2μ))
    edges = [0.0]
    b = small / 4
    while b < Q
        push!(edges, b)
        b *= 2
    end
    push!(edges, Q)
    total = sum(integrate(f, lo, hi; n = 40) for (lo, hi) in zip(edges[1:(end - 1)], edges[2:end]))
    return total + integrate(t -> f(Q / t) * Q / t^2, 0, 1; n = 40)
end
