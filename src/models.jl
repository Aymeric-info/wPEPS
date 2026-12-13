################################################################################################
#Lattice Hamiltonians as plain data: an on-site term and axial hoppings of range R
################################################################################################

"""
    AxialModel(onsite, hop, a)

A translation-invariant Hamiltonian on the square lattice with axial hoppings,

    H = Σᵢ onsiteᵢ + Σᵢ Σ_{e ∈ {x, y}} Σ_{s=1}^R hop[s] (a⁺ᵢ a_{i+se} + h.c.),

on the truncated Fock space |0⟩..|d-1⟩ of each site: `onsite` is the d×d on-site term, `a` the
d×d matrix of the mode operator entering the hoppings (the truncated annihilation operator). In
code units the energy per site is the grand potential per unit area Ω/A.
"""
struct AxialModel
    onsite::Matrix{Float64}
    hop::Vector{Float64}
    a::Matrix{Float64}
end

"""
    localdim(model::AxialModel)

Dimension d of the local Fock space.
"""
localdim(model::AxialModel) = size(model.onsite, 1)

"""
    hop_range(model)

Range R of the hoppings (4 for D6).
"""
hop_range(model::AxialModel) = length(model.hop)

#truncated annihilation operator on |0⟩..|d-1⟩
annihilation(d::Integer) = diagm(1 => sqrt.(1.0:(d - 1)))

"""
    lattice_model(gas::PlaneGas)

The lattice model of `gas` with the `:local` regulator in code units (H_code = 4ʳ H_r, so that the
energy per site is Ω/A), with Δ = 2⁻ʳ and K the kinetic coefficients of the wavelet:

    onsite = 16ʳ (2K₀ a⁺a + c a⁺a⁺aa) - 4ʳ μ a⁺a,   hop[s] = 16ʳ Kₛ,  s = 1..4.

A product of coherent states of amplitude α = √(μΔ²/2c) gives Ω/A = -μ²/4c. The Galerkin regulator
(Γ4 ⊗ Γ4 on windows up to 5×5) has no lattice model here.
"""
function lattice_model(gas::PlaneGas)
    gas.regulator === :local ||
        throw(ArgumentError("the many-body lattice model of the :galerkin regulator (Γ4 ⊗ Γ4, terms on windows up to 5×5) " *
                            "is not implemented: use regulator = :local"))
    K, a = kinetic(gas.wavelet), annihilation(gas.d)
    n = a' * a
    onsite = 16.0^gas.r * (2 * K[1] * n + gas.c * (a')^2 * a^2) - 4.0^gas.r * gas.μ * n
    return AxialModel(onsite, 16.0^gas.r .* K[2:end], a)
end

"""
    h2_model(r; μ, d=4, wavelet=:D6)

The Bogoliubov Hamiltonian H2 = Σ b⁺(T + μ)b + (μ/2) Σ (bb + b⁺b⁺) at resolution `r`, in code units:

    onsite = 16ʳ 2K₀ b⁺b + 4ʳ μ b⁺b + 4ʳ (μ/2)(bb + b⁺b⁺),   hop[s] = 16ʳ Kₛ.

Its exact ground-state energy per site tends to [`lattice_fluctuation`](@ref) (`h2_reference`) as
d → ∞; at finite d the truncation raises it.
"""
function h2_model(r::Integer; μ::Real, d::Integer = 4, wavelet::Symbol = :D6)
    K, b = kinetic(wavelet), annihilation(d)
    n = b' * b
    onsite = 16.0^r * 2 * K[1] * n + 4.0^r * μ * n + 4.0^r * (μ / 2) * (b^2 + (b')^2)
    return AxialModel(onsite, 16.0^r .* K[2:end], b)
end

"""
    bose_hubbard(; t=1.0, U, μ, d)

The Bose-Hubbard model H = -t Σ_⟨ij⟩ (a⁺ᵢaⱼ + h.c.) + (U/2) Σ n(n-1) - μ Σ n with nearest-neighbour
hopping, on `d` Fock states per site. `U = Inf` with `d = 2` gives hard-core bosons.
"""
function bose_hubbard(; t::Real = 1.0, U::Real, μ::Real, d::Integer)
    a = annihilation(d)
    n = a' * a
    if isinf(U)
        U > 0 && d == 2 || throw(ArgumentError("U = Inf describes hard-core bosons: use d = 2"))
        return AxialModel(-μ * n, [-t], a)
    end
    return AxialModel(U / 2 * (a')^2 * a^2 - μ * n, [-t], a)
end

"""
    coherent_state(α, d)

The coherent state |α⟩ truncated to |0⟩..|d-1⟩ and normalised.
"""
function coherent_state(α::Real, d::Integer)
    φ = ones(d)
    for k in 2:d
        φ[k] = φ[k - 1] * α / sqrt(k - 1)
    end
    return φ / norm(φ)
end

"""
    product_energy(model, φ)

Exact energy per site of the product state ⊗ᵢ|φ⟩ (`φ` normalised inside):
⟨φ|onsite|φ⟩ + 4 Σₛ hop[s] |⟨φ|a|φ⟩|², each site having two bonds of each range.
"""
function product_energy(model::AxialModel, φ::AbstractVector)
    ψ = φ / norm(φ)
    return real(dot(ψ, model.onsite * ψ)) + 4 * sum(model.hop) * abs2(dot(ψ, model.a * ψ))
end

"""
    product_minimum(model; grid=400)

Best real product state ⊗ᵢ|φ⟩ of `model`: `(; e, φ)` with `e` = [`product_energy`](@ref)(model, φ)
and ⟨φ|a|φ⟩ ≥ 0 when the model is even under a → -a. With ν = -4 Σₛ hop[s] ≥ 0 (unfrustrated
hopping) and x = (a + a⁺)/2 the energy is φᵀOφ - ν(φᵀxφ)², whose minimum is exactly

    min_λ [νλ² + λ_min(O - 2νλ x)],

a one-dimensional minimisation (grid of `grid` points on |λ| ≤ ‖x‖, then golden section) of exact
eigenvalues. For `lattice_model` it lies below Gross-Pitaevskii: a product state also squeezes each
site, which gains a fraction of order c/2K₀ of the mean-field energy.
"""
function product_minimum(model::AxialModel; grid::Integer = 400)
    ν = -4 * sum(model.hop)
    ν >= 0 || throw(ArgumentError("product_minimum needs Σ hop ≤ 0 (unfrustrated hopping), got $(-ν / 4)"))
    O = Symmetric((model.onsite + model.onsite') / 2)
    x = Symmetric((model.a + model.a') / 2)
    f(λ) = ν * λ^2 + eigmin(Symmetric(O - 2ν * λ * x))
    λmax = opnorm(x)
    λs = range(-λmax, λmax; length = 2 * (grid ÷ 2) + 1)
    k = argmin(f.(λs))
    lo, hi = λs[max(k - 1, 1)], λs[min(k + 1, length(λs))]
    golden = (sqrt(5) - 1) / 2
    for _ in 1:200
        hi - lo <= 1.0e-13 * max(1.0, λmax) && break
        m1, m2 = hi - golden * (hi - lo), lo + golden * (hi - lo)
        f(m1) < f(m2) ? (hi = m2) : (lo = m1)
    end
    #polish on the fixed point λ = ⟨x⟩, where f(λ) is the energy of the state itself: the golden
    #section only locates λ to the round-off of eigenvalues of size ‖onsite‖ ∝ 16ʳ
    ground(λ) = eigen(Symmetric(O - 2ν * λ * x)).vectors[:, 1]
    λ = (lo + hi) / 2
    for _ in 1:1000
        φ = ground(λ)
        λnew = dot(φ, x * φ)
        done = abs(λnew - λ) <= 1.0e-15 * max(1.0, λmax)
        λ = λnew
        done && break
    end
    φ = ground(λ)
    #the parity (-1)ⁿ maps ⟨a⟩ to -⟨a⟩; it is a symmetry when onsite only couples n to n ± 2k. At
    #the symmetric point ⟨a⟩ = 0 the state is projected on its parity sector, exactly
    parity = [(-1.0)^n for n in 0:(length(φ) - 1)]
    even = all(iszero(model.onsite[i, j]) for i in axes(φ, 1), j in axes(φ, 1) if isodd(i + j))
    if even && abs(λ) <= 1.0e-8 * max(1.0, λmax)
        φ = ground(0.0)
        sector = sign(dot(φ, parity .* φ))
        φ = φ .* (parity .== sector)
        φ /= norm(φ)
    end
    even && dot(φ, model.a * φ) < 0 && (φ = parity .* φ)
    φ[findmax(abs, φ)[2]] < 0 && (φ = -φ)
    return (; e = product_energy(model, φ), φ)
end
