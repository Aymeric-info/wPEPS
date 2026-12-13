################################################################################################
#Parameters of the gas on the plane: the scattering length a is the input, the coupling c an output
################################################################################################

"""
    PlaneGas(r; μ, a, d=4, wavelet=:D6, regulator=:local, κ=0.0)
    PlaneGas(r; μ, c, d=4, wavelet=:D6, regulator=:local)

The 2D Bose gas with contact repulsion on the infinite plane, in units ħ = 2m = 1,

    H = ∫d²x [∇ψ⁺·∇ψ + c ψ⁺ψ⁺ψψ - μ ψ⁺ψ],

projected on the scaling functions `wavelet` ⊗ `wavelet` of spacing Δ = 2⁻ʳ, with the contact
replaced by `regulator` (`:local` on-site U a⁺a⁺aa, U = c/Δ², or `:galerkin`, the exact Γ4 ⊗ Γ4) and
`d` Fock states per site. The model is defined by the 2D scattering length `a`: the bare coupling
`c` is computed by [`plane_coupling`](@ref), matched at the pair energy -2κ² (`κ` in physical
units), and has to be recomputed whenever r changes ([`recalibrate`](@ref)). The second form fixes
the bare coupling instead (`a = NaN`): it has no continuum limit in 2D and is only meant for tests
and ablations.

Fields: `r`, `d`, `μ`, `a`, `c`, `wavelet`, `regulator`, `κ`.
"""
struct PlaneGas
    r::Int
    d::Int
    μ::Float64
    a::Float64
    c::Float64
    wavelet::Symbol
    regulator::Symbol
    κ::Float64
end
function PlaneGas(r::Integer; μ::Real, a::Union{Real, Nothing} = nothing, c::Union{Real, Nothing} = nothing,
                  d::Integer = 4, wavelet::Symbol = :D6, regulator::Symbol = :local, κ::Real = 0.0)
    isnothing(a) == isnothing(c) && throw(ArgumentError("give either the scattering length a or the bare coupling c"))
    d >= 2 || throw(ArgumentError("the Fock cutoff d must be at least 2, got $d"))
    regulator in (:local, :galerkin) || throw(ArgumentError("unknown regulator $regulator (use :local or :galerkin)"))
    wavelet in (:D6, :D8) || throw(ArgumentError("unknown wavelet $wavelet (use :D6 or :D8)"))
    if isnothing(a)
        c > 0 && isfinite(c) || throw(ArgumentError("the bare coupling must be positive and finite, got $c"))
        return check_window(PlaneGas(r, d, μ, NaN, c, wavelet, regulator, 0.0))
    end
    cal = plane_coupling(a; r, regulator, wavelet, κ)
    return check_window(PlaneGas(r, d, μ, a, cal, wavelet, regulator, κ))
end

"""
    lattice_spacing(gas::PlaneGas)

Δ = 2⁻ʳ, the spacing of the scaling functions along both axes.
"""
lattice_spacing(gas::PlaneGas) = 2.0^(-gas.r)

"""
    recalibrate(gas::PlaneGas, r)

The same gas (μ, a, d, wavelet, regulator, κ) at resolution `r`, with its coupling recomputed. A gas
at fixed bare coupling keeps it.
"""
recalibrate(gas::PlaneGas, r::Integer) =
    isnan(gas.a) ? PlaneGas(r; gas.μ, gas.c, gas.d, gas.wavelet, gas.regulator) :
    PlaneGas(r; gas.μ, gas.a, gas.d, gas.wavelet, gas.regulator, gas.κ)

"""
    filling(gas::PlaneGas)

Expected mean occupation nΔ² of a site. For a calibrated gas, n is the density of Mora and Castin's
equation of state at (μ, a) (valid for μa² < 0.93); at fixed bare coupling, or outside that range,
the Bogoliubov density of the lattice model, μ/2c plus its c-independent fluctuation part
([`bogoliubov`](@ref)). Zero for μ ≤ 0.
"""
function filling(gas::PlaneGas)
    gas.μ > 0 || return 0.0
    if !isnan(gas.a)
        n = mora_castin(gas.μ, gas.a).n
        gas.μ * gas.a^2 * exp(2 * EULER_GAMMA + 1) < 8 && n > 0 && return n * lattice_spacing(gas)^2
    end
    return bogoliubov(gas).n * lattice_spacing(gas)^2
end

#largest Poisson weight beyond the Fock cutoff tolerated by check_window: the "truncated weight 1e-4"
#column of the design note (the squeezing of the real state only lowers it in the displaced basis)
const FOCK_TAIL = 1.0e-4

#couplings above which the cutoff scale is strongly coupled and Bogoliubov unreliable (design note:
#the point na² = 1e-3 at ξ/8, c = 41, leaves the GP + Bogoliubov trend)
const STRONG_COUPLING = 10.0

#P(N ≥ d) for a Poisson law of mean λ, summed from the tail (1 - Σ_{k<d} cancels)
function poisson_tail(λ::Real, d::Integer)
    λ >= 0 || throw(ArgumentError("a Poisson mean must be non-negative, got $λ"))
    term = exp(-λ) * λ^d / prod(1.0:d; init = 1.0)
    total, k = 0.0, d
    while term > 1.0e-17 * max(total, floatmin())
        total += term
        k += 1
        term *= λ / k
    end
    return total
end

"""
    check_window(gas::PlaneGas)

Validity window of the lattice model. Throws if the coupling is not positive and finite (a
calibrated gas beyond the pole a_max never gets here: [`plane_coupling`](@ref) throws). Warns if

  * Δ > ξ/2 with ξ = 1/√μ (ξ/2 is the coarsest resolution of the design note, used for debugging);
  * a > 0.3 Δ: the scattering length is not small on the cutoff scale (as in wMixedBasisMPS);
  * c > 10: the cutoff scale is strongly coupled, Bogoliubov is unreliable there (design note);
  * κΔ > 0.5: the matching point is not a low energy of the lattice (C_κ - C ≈ 0.27(κΔ)²);
  * the Fock cutoff is too small for the expected filling: the Poisson weight P(N ≥ d) of a site of
    mean occupation [`filling`](@ref) exceeds 1e-4.

Returns `gas`.
"""
function check_window(gas::PlaneGas)
    gas.c > 0 && isfinite(gas.c) || throw(ArgumentError("calibration gave the coupling c = $(gas.c)"))
    isnan(gas.a) || gas.a > 0 || throw(ArgumentError("the scattering length must be positive, got $(gas.a)"))
    Δ = lattice_spacing(gas)
    gas.μ <= 0 || Δ <= 1 / (2 * sqrt(gas.μ)) || @warn "Δ = $Δ is coarser than ξ/2 = $(1 / (2 * sqrt(gas.μ)))"
    isnan(gas.a) || gas.a <= 0.3 * Δ || @warn "a = $(gas.a) > 0.3 Δ = $(0.3 * Δ): the scattering length is not small on the cutoff scale"
    gas.c <= STRONG_COUPLING || @warn "c = $(gas.c) > $STRONG_COUPLING: the cutoff scale is strongly coupled, Bogoliubov is unreliable"
    gas.κ * Δ <= 0.5 || @warn "κΔ = $(gas.κ * Δ) > 0.5: the matching point is not a low energy of the lattice"
    if gas.μ > 0
        tail = poisson_tail(filling(gas), gas.d)
        tail <= FOCK_TAIL || @warn "Fock cutoff d = $(gas.d) too small for the filling nΔ² = $(filling(gas)): P(N ≥ d) = $tail"
    end
    return gas
end
