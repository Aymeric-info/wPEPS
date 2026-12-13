################################################################################################
#Two-body problem of the projected contact on the plane, scaling functions s ⊗ s of spacing Δ
#
#Units Δ = 1. A pair at rest is described by its amplitude on the functions of the diagonal
#f_A(x, y) = f_α(x) f_β(y), |α|, |β| ≤ w, f_α(x) = Σₘ s(x-m) s(x-m-α), whose Gram matrix is
#Σ = S ⊗ S with S = contact_matrix(Γ4) (rank 16 for D6). With u the vector of ones (Σu = e₀) and
#
#    g(j₁, j₂; -2κ²) = -(1/2π²) ∫_{[0,π]²} cos(q₁j₁) cos(q₂j₂) / (κ² + E(q)),   E = ε(q₁) + ε(q₂),
#
#the T-matrix of the projected contact 2c δ is T = uᵀΣ[1/(2c) - gΣ]⁻¹u, and 2D matching reads
#1/T(-2κ²) = ln(4e^{-2γ}/κ²a²)/8π. Two regulators:
#
#  * `:galerkin`: Σ = S ⊗ S, the exact projection Γ4 ⊗ Γ4;
#  * `:local`: Σ = e₀e₀ᵀ, the on-site term U a⁺a⁺aa with U = c/Δ² (it keeps the mean-field
#    energy of a uniform condensate since ΣΓ4 = 1 per axis).
#
#κ → 0 (exact, Sherman-Morrison): g = g₀11ᵀ + d with d(j) = g(j) - g(0) finite and 1ᵀΣ = e₀ᵀ, so
#1/T = 1/t̂ - g₀, t̂ = uᵀΣ[1/(2c) - dΣ]⁻¹u, and -8πg₀ = -2 ln κ + L_ε + o(1) with
#
#    L_ε = 2 ln π + (2π ln 2 - 4G)/π + (4/π) ∫_{[0,π]²} [1/E - 1/q²],
#
#hence ln(Δ/a) = 4π/t̂ + L_ε/2 - ln 2 + γ. For `:local`, t̂ = 2c and C = L_ε/2 - ln 2 + γ for all c.
#κ > 0 (direct): ln(Δ/a) = 4π/T + ln κ + γ - ln 2 with the full g(κ).
#
#On the image of Σ = WΛWᵀ, t̂(u) = wᵀ[uΛ⁻¹ - Q]⁻¹w with u = 1/(2c), Q = WᵀdW and w = Wᵀu, solved
#directly. The eigenvalues of Λ go down to 1.4e-14 for D6: the symmetric form Λ^½QΛ^½ of
#`wMixedBasisMPS.TwoBodyKernel` resolves its small eigenvalues only to 1e-16 absolute, which shifts
#C(∞) by 3e-4. Unlike the mixed basis, the physical branch of the Galerkin model crosses the pole of
#t̂ (where a = e^{-C(0)}Δ) and ends at c = ∞ with t̂ < 0: couplings are solved for in 1/t̂, which is
#continuous and increasing in u on [0, ∞).
################################################################################################

const CATALAN = Base.MathConstants.catalan

"""
    pair_dispersion(wavelet)

The symbol ε(q) of the kinetic matrix along one axis and its excess ε(q) - q² (computed without
cancellation), for `:D6`, `:D8` or `:parabolic` (the square lattice with ε = q² on [-π, π], the
validation case of Mora and Castin).
"""
function pair_dispersion(wavelet::Symbol)
    wavelet === :parabolic && return (q -> q^2, q -> 0.0)
    K = kinetic(wavelet)
    return (q -> dispersion(q; K), q -> dispersion_excess(q; K))
end

#Gauss-Legendre nodes on the square [0, Rmax]² in polar coordinates (two triangles), weights
#including the Jacobian r: an integrand ∝ 1/|q| at the origin becomes smooth. With scale > 0 the
#radial direction is split into panels graded geometrically from scale/4, nr points per panel
function polar_rule(nθ::Integer, nr::Integer; scale::Real = 0.0, Rmax::Real = π)
    xθ, wθ = gauss_legendre(nθ)
    xr, wr = gauss_legendre(nr)
    q1, q2, w = Float64[], Float64[], Float64[]
    for tri in 0:1, (x, wx) in zip(xθ, wθ)
        θ = (x + 1) * π / 8 + tri * π / 4
        Rθ = tri == 0 ? Rmax / cos(θ) : Rmax / sin(θ)
        edges = collect(range(0, Rθ; length = 9))
        if scale > 0
            b = scale / 4
            while b < Rθ
                push!(edges, b)
                b *= 3
            end
            edges = sort(unique(edges))
        end
        for (lo, hi) in zip(edges[1:(end - 1)], edges[2:end]), (y, wy) in zip(xr, wr)
            ρ = (y + 1) * (hi - lo) / 2 + lo
            push!(q1, ρ * cos(θ))
            push!(q2, ρ * sin(θ))
            push!(w, wx * π / 8 * wy * (hi - lo) / 2 * ρ)
        end
    end
    return q1, q2, w
end

#d(j₁, j₂) = (1/2π²)∫_{[0,π]²}[1 - cos q₁j₁ cos q₂j₂]/E and L_ε at κ = 0, for j = 0..J. 1/E - 1/q² is
#formed from the excess, never as a difference (E - q² = O(q⁶) loses every digit near q = 0)
function zero_energy_propagator(wavelet::Symbol, J::Integer; n::Integer = 24)
    ε, excess = pair_dispersion(wavelet)
    q1, q2, w = polar_rule(48, n)
    E = ε.(q1) .+ ε.(q2)
    d = zeros(J + 1, J + 1)
    for j1 in 0:J, j2 in 0:J
        d[j1 + 1, j2 + 1] = sum(w .* (1 .- cos.(q1 .* j1) .* cos.(q2 .* j2)) ./ E) / (2π^2)
    end
    correction = -sum(w .* (excess.(q1) .+ excess.(q2)) ./ (E .* (q1 .^ 2 .+ q2 .^ 2)))
    Lε = 2 * log(π) + (2π * log(2) - 4 * CATALAN) / π + 4 * correction / π
    return d, Lε
end

#g(j₁, j₂; -2κ²) for j = 0..J with radial panels graded from κ
function finite_energy_propagator(wavelet::Symbol, J::Integer, κ::Real)
    ε, _ = pair_dispersion(wavelet)
    q1, q2, w = polar_rule(96, 20; scale = κ)
    p = w ./ (κ^2 .+ ε.(q1) .+ ε.(q2))
    return [-sum(p .* cos.(q1 .* j1) .* cos.(q2 .* j2)) / (2π^2) for j1 in 0:J, j2 in 0:J]
end

#t̂(u) = wᵀ[uΛ⁻¹ - Q]⁻¹w on the image of the Gram Σ = WΛWᵀ
struct PairKernel
    λ::Vector{Float64}
    Q::Matrix{Float64}
    w::Vector{Float64}
end

"""
    contact_image(w)

Orthonormal basis (columns) of the image of the contact matrix S of a wavelet with offsets -w:w:
the even vectors orthogonal to (α²)_α. Since φ_{-α} = φ_α, the odd vectors are in the kernel, and
Σ_α α² φ_α = 0 is the only relation among the even φ_α (rank 4 for D6, 6 for D8). No eigenvalue
threshold can find it: the smallest eigenvalue of S on this image is 1.2e-7 for D6 and 3.2e-13 for
D8, a genuine direction that a cut at 1e-12 max(S) drops.
"""
function contact_image(w::Integer)
    α = collect((-w):w)
    even = hcat([Float64.((α .== a) .| (α .== -a)) for a in 0:w]...)
    E = even ./ sqrt.(sum(even; dims = 1))
    v = E' * (α .^ 2)
    return E * nullspace(v')
end

#for the Gram S ⊗ S and the propagator G[1+|j₁|, 1+|j₂|], on the exact image of S per axis. The
#products of the small eigenvalues (down to 1.4e-14 for D6, 1e-25 for D8) are genuine directions
#that open at c ≳ 1/λ; at c = ∞ only the image matters, not its eigenvalues
function galerkin_kernel(S::AbstractMatrix, G::AbstractMatrix)
    n = size(S, 1)
    P = contact_image((n - 1) ÷ 2)
    F = eigen(Symmetric(P' * S * P))
    minimum(F.values) > 0 || error("the contact matrix is not positive on its image: check Γ4")
    V, λ = P * F.vectors, F.values
    W = kron(V, V)
    sites = [(i1, i2) for i1 in 1:n for i2 in 1:n]
    Gfull = [G[1 + abs(A[1] - B[1]), 1 + abs(A[2] - B[2])] for A in sites, B in sites]
    return PairKernel(kron(λ, λ), Symmetric(W' * Gfull * W), W' * ones(n^2))
end

#(t̂, 1/t̂ - u) at u = 1/(2c). With y = [uΛ⁻¹ - Q]⁻¹w and wᵀΛw = uᵀΣu = 1, 1/t̂ - u = -wᵀΛQy/t̂:
#no cancellation of two terms ∝ 1/c, and finite through the pole of t̂
function pair_amplitude(kernel::PairKernel, u::Real)
    (; λ, Q, w) = kernel
    length(λ) == 1 && return w[1]^2 / (u / λ[1] - Q[1, 1]), -Q[1, 1] * λ[1]
    y = (Diagonal(u ./ λ) - Q) \ w
    that = dot(w, y)
    return that, -dot(λ .* w, Q * y) / that
end

#one entry per (regulator, wavelet, κΔ), each at most 36×36 numbers: even a scan over thousands of
#matching points stays below a few tens of MB, so the cache is not bounded
const PAIR_CACHE = Dict{Tuple{Symbol, Symbol, Float64}, NamedTuple}()

#(; kernel, offset) such that ln(Δ/a) = 4π/t̂(c) + offset, for κ in units 1/Δ
function pair_kernel(regulator::Symbol, wavelet::Symbol, κ::Real)
    regulator in (:local, :galerkin) || throw(ArgumentError("unknown regulator $regulator (use :local or :galerkin)"))
    regulator === :galerkin && wavelet === :parabolic &&
        throw(ArgumentError("the :galerkin regulator needs scaling functions (:D6 or :D8)"))
    κ >= 0 || throw(ArgumentError("the matching point κ must be ≥ 0, got $κ"))
    return get!(PAIR_CACHE, (regulator, wavelet, Float64(κ))) do
        S = regulator === :local ? ones(1, 1) : contact_matrix(overlaps(wavelet))
        J = size(S, 1) - 1
        if iszero(κ)
            G, Lε = zero_energy_propagator(wavelet, J)
            offset = Lε / 2 - log(2) + EULER_GAMMA
        else
            G = finite_energy_propagator(wavelet, J, κ)
            offset = log(κ) + EULER_GAMMA - log(2)
        end
        kernel = regulator === :local ? PairKernel([1.0], fill(G[1, 1], 1, 1), [1.0]) : galerkin_kernel(S, G)
        (; kernel, offset)
    end
end

#1/t̂ at u = 1/(2c), continuous through the pole of t̂
inverse_that(kernel::PairKernel, u::Real) = (x = pair_amplitude(kernel, u); x[2] + u)

"""
    lattice_constant(c; regulator=:local, wavelet=:D6, κ=0.0)

C(c) = ln(Δ/a) - 2π/c for the contact of bare coupling `c` projected on the square lattice of
scaling functions `wavelet` ⊗ `wavelet` of spacing Δ, from the exact two-body T-matrix matched to
the continuum at the pair energy -2κ² (`κ` in units 1/Δ; κ = 0 is the exact Sherman-Morrison limit,
κ > 0 a direct graded quadrature). `regulator` is `:local` (on-site U a⁺a⁺aa, U = c/Δ²: C does not
depend on c at κ = 0, C = 0.778240 for D6) or `:galerkin` (the exact projection Γ4 ⊗ Γ4: C decreases
from 0.778240 at c → 0 to -0.448707 at c = ∞ for D6). `wavelet = :parabolic` is the square lattice
with ε = q², whose constant is Mora and Castin's ln π + γ - 2G/π = 1.1388237427. `c = Inf` is allowed.
"""
function lattice_constant(c::Real; regulator::Symbol = :local, wavelet::Symbol = :D6, κ::Real = 0.0)
    c > 0 || throw(ArgumentError("the bare coupling must be positive, got $c"))
    (; kernel, offset) = pair_kernel(regulator, wavelet, κ)
    return offset + 4π * pair_amplitude(kernel, 1 / (2c))[2]
end

"""
    lattice_scattering_length(c; regulator=:local, wavelet=:D6, κ=0.0)

Scattering length a/Δ of the projected contact of bare coupling `c` (see [`lattice_constant`](@ref)):
a/Δ = exp(-2π/c - C(c)). It saturates at the pole a_max = e^{-C(∞)}Δ (0.459 Δ for `:local`, D6).
"""
lattice_scattering_length(c::Real; regulator::Symbol = :local, wavelet::Symbol = :D6, κ::Real = 0.0) =
    exp(-2π / c - lattice_constant(c; regulator, wavelet, κ))

"""
    plane_coupling(a; r, regulator=:local, wavelet=:D6, κ=0.0)

Bare coupling c of the lattice model at resolution `r` (Δ = 2⁻ʳ) whose two-body T-matrix is that
of a 2D gas of scattering length `a` at the pair energy -2κ² (`a` and `κ` in physical units):
the root of ln(Δ/a) = 2π/c + C(c), see [`lattice_constant`](@ref). Throws beyond the pole of the
coupling, a > a_max = e^{-C(∞)}Δ, where no bare c reaches `a` (0.459 Δ for `:local`, D6).
"""
function plane_coupling(a::Real; r::Integer, regulator::Symbol = :local, wavelet::Symbol = :D6, κ::Real = 0.0)
    a > 0 || throw(ArgumentError("the scattering length must be positive, got $a"))
    Δ = 2.0^(-r)
    (; kernel, offset) = pair_kernel(regulator, wavelet, κ * Δ)
    target = (log(Δ / a) - offset) / (4π)
    #the branch u ∈ [0, ∞) must hold at most one pole of t̂ and no zero of it; by inertia the poles
    #u > 0 are the positive eigenvalues of Q
    npoles = count(>(0), eigvals(Symmetric(kernel.Q)))
    (npoles == 0 || (npoles == 1 && pair_amplitude(kernel, 0.0)[1] < 0)) ||
        error("the two-body kernel has no single physical branch: check the quadrature")
    h0 = inverse_that(kernel, 0.0)
    if target < h0
        amax = exp(-(4π * h0 + offset)) * Δ
        throw(ArgumentError("a = $a > a_max = $amax = $(amax / Δ) Δ: beyond the pole of the coupling, no bare c " *
                            "reaches this scattering length with the $regulator regulator at r = $r"))
    end
    lo, hi = 0.0, max(1.0, 2 * abs(target))
    while inverse_that(kernel, hi) < target
        hi *= 2
    end
    for _ in 1:200
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        inverse_that(kernel, mid) < target ? (lo = mid) : (hi = mid)
    end
    u = (lo + hi) / 2
    return iszero(u) ? Inf : 1 / (2u)
end
