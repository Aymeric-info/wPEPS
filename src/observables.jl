################################################################################################
#Observables of a converged state
################################################################################################

"""
    transfer_spectrum(peps, env; num_vals=4)

Moduli of the leading eigenvalues of the row (east) channel transfer matrix of `env`, normalised by
the largest, with the correlation length ξ = −1/ln|λ₁/λ₀| in sites and the Rams–Czarnik–Cincio
quantities ε = 1/ξ and δ = ln|λ₁/λ₂| (arXiv:1801.08554, see
[`extrapolate_correlation_length`](@ref)); λ₂ is the first eigenvalue of smaller modulus than λ₁
(a twisted state has complex-conjugate pairs). ξ belongs to this `env`: it grows with χ and is an
underestimate at small χ. Returns `(; ξ, ε, δ, λ)`.
"""
function transfer_spectrum(peps::InfinitePEPS, env::CTMRGEnv; num_vals::Integer = 4)
    n = dim(space(env.edges[PEPSKit.NORTH, 1, 1], 1))^2   #dimension of the channel
    #a channel of dimension 1 (product state, χ = 1) has a single eigenvalue: ξ = 0
    n == 1 && return (; ξ = 0.0, ε = Inf, δ = NaN, λ = [1.0, 0.0, 0.0])
    _, _, λh, _ = correlation_length(peps, env; num_vals = min(max(num_vals, 3), n))
    λ = abs.(only(λh))
    λ = vcat(λ, zeros(max(0, 3 - length(λ))))
    ε = -log(λ[2])
    k = findfirst(<(λ[2] * (1 - 1.0e-8)), λ)
    return (; ξ = 1 / ε, ε, δ = isnothing(k) ? NaN : log(λ[2] / λ[k]), λ)
end

#|⟨a⁺ − a⟩|: the expectation value of an antisymmetric real matrix, zero in any real state
imbalance(model::AxialModel, peps::InfinitePEPS, env::CTMRGEnv) =
    abs(onsite_expectation(model.a' - model.a, peps, env))

"""
    measure(model, peps, env; R=hop_range(model), c4v=true)

Observables of the 1×1 `peps` with the environment `env`, in lattice units:

- `energy`: energy per site ([`energy`](@ref), with the same `c4v`);
- `density` ⟨a⁺a⟩, `amplitude` ⟨a⟩, `pair` ⟨aa⟩ on one site;
- `G[s]` = ⟨a⁺₀aₛ⟩ and `F[s]` = ⟨a₀aₛ⟩ along x for s = 1..`R`, from one strip sweep;
- `ξ` (sites), `ε`, `δ`, `λ` from [`transfer_spectrum`](@ref);
- `imbalance` = |⟨a⁺ − a⟩|, zero for a real state with a sound environment: a value above round-off
  means that the real environment does not describe a state (non-injective tensor, see
  [`C4vSymmetry`](@ref)) and that none of the numbers above can be trusted.
"""
function measure(model::AxialModel, peps::InfinitePEPS, env::CTMRGEnv; R::Integer = hop_range(model),
                 c4v::Bool = true)
    a = physical_operator(model.a, peps)
    density, C = strip_sweep(peps, env, a' * a, ((a', a), (a, a)), R)
    amplitude = onsite_expectation(a, peps, env)
    pair = onsite_expectation(a * a, peps, env)
    ts = transfer_spectrum(peps, env)
    return (; energy = energy(model, peps, env; c4v), density = real(density),
            amplitude = real(amplitude), pair = real(pair), G = real.(C[1, :]), F = real.(C[2, :]),
            ts..., imbalance = imbalance(model, peps, env))
end

"""
    measure(gas::PlaneGas, peps, env; kwargs...)

[`measure`](@ref) for `lattice_model(gas)`, converted to physical units with Δ = `lattice_spacing(gas)`:
`Ω_A` = Ω/A = energy per site (code units), `n` = ⟨a⁺a⟩/Δ², `n0` = ⟨a⟩²/Δ² (⟨a⟩ = ψ₀Δ by the partition
of unity), `ξ` = ξ_sites Δ; the lattice values are kept under `lattice`.
"""
function measure(gas::PlaneGas, peps::InfinitePEPS, env::CTMRGEnv; kwargs...)
    m = measure(lattice_model(gas), peps, env; kwargs...)
    Δ = lattice_spacing(gas)
    return (; Ω_A = m.energy, n = m.density / Δ^2, n0 = m.amplitude^2 / Δ^2, ξ = m.ξ * Δ, lattice = m)
end
