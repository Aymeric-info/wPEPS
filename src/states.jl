################################################################################################
#States: real 1×1 iPEPS, their C4v symmetry and the seeds of the optimisation
################################################################################################

"""
    peps_tensor(B)

The real PEPS tensor `P ← N ⊗ E ⊗ S ⊗ W` (PEPSKit convention, P = ℂᵈ, N = E = ℂᴰ, S = W = (ℂᴰ)')
whose entries are the array `B[p, n, e, s, w]`.
"""
function peps_tensor(B::AbstractArray{<:Real, 5})
    d, D = size(B, 1), size(B, 2)
    V = ℂ^D
    return TensorMap(Array{Float64}(B), ℂ^d ← V ⊗ V ⊗ V' ⊗ V')
end

"""
    peps_array(peps)

The entries `B[p, n, e, s, w]` of the tensor of the 1×1 `peps`, as a dense array.
"""
peps_array(peps::InfinitePEPS) = convert(Array, peps[1, 1])

"""
    bonddim(peps)

Virtual bond dimension D of the 1×1 `peps`.
"""
bonddim(peps::InfinitePEPS) = dim(space(peps[1, 1], 2))

"""
    product_state(φ; D=1)

The product state ⊗ᵢ|φ⟩ as a real 1×1 `InfinitePEPS` of bond dimension `D`: `φ/‖φ‖` on the
virtual configuration (1, 1, 1, 1), zero elsewhere. This is exact at any `D`.
"""
function product_state(φ::AbstractVector{<:Real}; D::Integer = 1)
    B = zeros(length(φ), D, D, D, D)
    B[:, 1, 1, 1, 1] .= φ / norm(φ)
    return InfinitePEPS(peps_tensor(B))
end

####################################################################################################
#C4v symmetry, with a sign representation on the virtual space

"""
    C4vSymmetry(parity)
    C4vSymmetry(D; twisted=true)

Symmetry of a real 1×1 PEPS tensor under the point group C4v of the square lattice, acting on the
virtual index k of a leg with the sign `parity[k] = ±1`: a reflection that exchanges north and
south multiplies the entries by `parity[n] parity[s]`, and the rotation by `parity[e] parity[w]`
after moving the legs. These signs cancel on every bond (the two ends of a bond carry the same
sign), so the state is C4v symmetric whatever `parity`.

With `parity = ones(D)` this is PEPSKit's `RotateReflect` for a real tensor: the tensor is invariant
under Hermitian reflections, the state is reflection positive and `C4vCTMRG` applies. Reflection
positivity forces ⟨θ(O) O⟩ ≥ 0 for every operator O on one side of a plane that cuts bonds, θ the
reflection: for real a and X = a + a⁺, P = i(a⁺ - a), ⟨X₀Xₛ⟩ ≥ 0 and ⟨P₀Pₛ⟩ ≤ 0 at odd s. A
condensate has ⟨P₀P₁⟩ > 0 (phase coherence; for H2, ⟨X₀X₁⟩ < 0 as well), so these ground states lie
outside this family at every D: for hard-core bosons at μ = 0 its energy is bounded by the
mean-field −1 (E = −⟨X₀X₁⟩ − ⟨P₀P₁⟩ ≥ −1).

A parity with p signs +1 and q signs −1 is a real tensor with the bond metric of signature (p, q),
or, in the gauge diag(1, i), a complex tensor symmetric (not Hermitian) under reflections. The
families (p, q) and (q, p) are the same, and (p, q) contains (p₀, q₀) only for p ≥ p₀, q ≥ q₀: at
a given D the signatures are different ansätze, e.g. (2, 2) and (3, 1) at D = 4. The `twisted`
parity (+1, −1, +1, −1, …) is the balanced one; its odd indices carry the negative bond weight that
these ground states need already at leading order around the product state, and the parity of a
smaller D is a prefix of that of a larger one ([`expand_bonds`](@ref)). A tensor with q ≥ 1 is not
Hermitian-reflection invariant: contract it with a generic CTMRG. The family also contains states
that are not injective (sums of a state and its complex conjugate), where a real environment
returns unphysical values: see the `imbalance` of [`measure`](@ref).
"""
struct C4vSymmetry <: PEPSKit.SymmetrizationStyle
    parity::Vector{Float64}
end
C4vSymmetry(D::Integer; twisted::Bool = true) =
    C4vSymmetry(twisted ? [isodd(k) ? 1.0 : -1.0 for k in 1:D] : ones(D))

istwisted(sym::C4vSymmetry) = any(<(0), sym.parity)

_randn(rng, dims...) = isnothing(rng) ? randn(dims...) : randn(rng, dims...)

_rot(B) = permutedims(B, (1, 3, 4, 5, 2))
_refl(B) = permutedims(B, (1, 4, 3, 2, 5))
_signs_ns(B, σ) = B .* reshape(σ, 1, :, 1, 1, 1) .* reshape(σ, 1, 1, 1, :, 1)
_signs_ew(B, σ) = B .* reshape(σ, 1, 1, :, 1, 1) .* reshape(σ, 1, 1, 1, 1, :)

"""
    c4v_project(B, parity)

Orthogonal projection of the array `B[p, n, e, s, w]` on the tensors invariant under
[`C4vSymmetry`](@ref)`(parity)`: the average over the eight elements of C4v.
"""
function c4v_project(B::AbstractArray{<:Real, 5}, σ::AbstractVector{<:Real})
    r(X) = _signs_ew(_rot(X), σ)
    X, Y = Array{Float64}(B), _signs_ns(_refl(B), σ)
    acc = X + Y
    for _ in 1:3
        X, Y = r(X), r(Y)
        acc += X + Y
    end
    return acc / 8
end

"""
    symmetrize_c4v(peps, sym)

The real 1×1 PEPS whose tensor is the projection of that of `peps` (real part) on the invariant
subspace of `sym`. As `PEPSKit.symmetrize!(peps, sym)` it returns a new state, which is what
`fixedpoint` uses after each step.
"""
function symmetrize_c4v(peps::InfinitePEPS, sym::C4vSymmetry)
    return InfinitePEPS(peps_tensor(c4v_project(real.(peps_array(peps)), sym.parity)))
end
PEPSKit.symmetrize!(peps::InfinitePEPS, sym::C4vSymmetry) = symmetrize_c4v(peps, sym)

"""
    isc4v(peps, sym; rtol=1e-12)

Whether the tensor of `peps` is real and invariant under `sym`, to the relative tolerance `rtol`.
"""
function isc4v(peps::InfinitePEPS, sym::C4vSymmetry; rtol::Real = 1.0e-12)
    B = peps_array(peps)
    return norm(imag.(B)) <= rtol * norm(B) && norm(c4v_project(real.(B), sym.parity) - B) <= rtol * norm(B)
end

"""
    c4v_dimension(d, D)

Number of free real parameters of a C4v-invariant tensor: d (D⁴ + 2D³ + 3D² + 2D)/8, d times the
number of orbits of C4v on the virtual configurations (Burnside). The same for every parity.
"""
c4v_dimension(d::Integer, D::Integer) = d * (D^4 + 2D^3 + 3D^2 + 2D) ÷ 8

"""
    random_c4v_peps(d, D, sym=C4vSymmetry(D); rng=nothing)

A random normalised real 1×1 PEPS invariant under `sym`.
"""
function random_c4v_peps(d::Integer, D::Integer, sym::C4vSymmetry = C4vSymmetry(D); rng = nothing)
    B = c4v_project(_randn(rng, d, D, D, D, D), sym.parity)
    return InfinitePEPS(peps_tensor(B / norm(B)))
end

####################################################################################################
#Bond growth and seeds

"""
    expand_bonds(peps, D; sym=C4vSymmetry(D), noise=0.0, rng=nothing)

The 1×1 `peps` embedded in bond dimension `D` by zero padding (the same state), plus `noise` times
‖B‖ times a random normalised tensor invariant under `sym`. The parity of the old bond must be a
prefix of `sym.parity` (always true for the alternating parity).
"""
function expand_bonds(peps::InfinitePEPS, D::Integer; sym::C4vSymmetry = C4vSymmetry(D),
                      noise::Real = 0.0, rng = nothing)
    B0 = real.(peps_array(peps))
    d, D0 = size(B0, 1), size(B0, 2)
    D >= D0 || throw(ArgumentError("cannot shrink the bond from $D0 to $D"))
    B = zeros(d, D, D, D, D)
    B[:, 1:D0, 1:D0, 1:D0, 1:D0] .= B0
    if noise > 0
        X = c4v_project(_randn(rng, d, D, D, D, D), sym.parity)
        B .+= noise * norm(B0) / norm(X) .* X
    end
    return InfinitePEPS(peps_tensor(B))
end

"""
    pair_channels(model, φ)

Leading-order bond correlations around the product state ⊗|φ⟩ of `model`: first-order perturbation
theory in the nearest-neighbour hopping, with the mean-field site Hamiltonian
h = onsite + 4 Σₛ hop[s] ⟨a⟩ (a + a⁺) as unperturbed Hamiltonian (eigenvectors uₖ, energies εₖ).
The two-site correction is |φφ⟩ + Σ cₖₗ |uₖuₗ⟩ with

    cₖₗ = −hop[1] (⟨uₖ|a⁺|φ⟩⟨uₗ|a|φ⟩ + ⟨uₖ|a|φ⟩⟨uₗ|a⁺|φ⟩) / (εₖ + εₗ − 2ε₀),   k, l ≥ 1,

a symmetric matrix M = Σ cₖₗ uₖuₗᵀ on the site space. Returns `(; λ, x)`, its eigenvalues and
eigenvectors sorted by decreasing |λ|: a bond index of parity sign(λ) carrying the leg vector
√|λ| x reproduces one channel.
"""
function pair_channels(model::AxialModel, φ::AbstractVector{<:Real})
    a = model.a
    φ = φ / norm(φ)
    α = dot(φ, a * φ)
    h = Symmetric((model.onsite + model.onsite') / 2 + 4 * sum(model.hop) * α * (a + a'))
    ε, U = eigen(h)
    k0 = argmax(abs.(U' * φ))
    ex = setdiff(1:length(ε), k0)
    up, dn = U[:, ex]' * (a' * φ), U[:, ex]' * (a * φ)
    c = -model.hop[1] .* (up * dn' + dn * up') ./ (ε[ex] .+ ε[ex]' .- 2ε[k0])
    M = Symmetric(U[:, ex] * c * U[:, ex]')
    λ, X = eigen(M)
    order = sortperm(abs.(λ); rev = true)
    return (; λ = λ[order], x = X[:, order])
end

"""
    perturbative_peps(model, φ, D; sym=C4vSymmetry(D), scale=1.0)

Seed of bond dimension `D` from the product state ⊗|φ⟩: the virtual index 1 carries φ, and each
further index k carries on its four legs the vector √|λ| x of the strongest [`pair_channels`](@ref)
channel of sign `sym.parity[k]` not yet used (`scale` multiplies them). The state is the product
state times a correction of every nearest-neighbour bond that reproduces, to leading order, the
perturbative correlations of the kept channels. With the untwisted parity only the positive
channels are available, and for unfrustrated hoppings these are weak or absent (see
[`C4vSymmetry`](@ref)).
"""
function perturbative_peps(model::AxialModel, φ::AbstractVector{<:Real}, D::Integer;
                           sym::C4vSymmetry = C4vSymmetry(D), scale::Real = 1.0)
    d = length(φ)
    ch = pair_channels(model, φ)
    B = zeros(d, D, D, D, D)
    B[:, 1, 1, 1, 1] .= φ / norm(φ)
    used = falses(length(ch.λ))
    for k in 2:D
        j = findfirst(i -> !used[i] && sign(ch.λ[i]) == sym.parity[k], eachindex(ch.λ))
        isnothing(j) && continue
        used[j] = true
        B[:, k, 1, 1, 1] .= 4 * scale * sqrt(abs(ch.λ[j])) .* ch.x[:, j]
    end
    B = c4v_project(B, sym.parity)
    B[:, 1, 1, 1, 1] .= φ / norm(φ)
    return InfinitePEPS(peps_tensor(B))
end
