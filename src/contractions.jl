################################################################################################
#Strip contractions: one-site values and axial correlators from a CTMRG environment
################################################################################################

"""
    physical_operator(O, peps)

The d×d matrix `O` as a `TensorMap` `P ← P` on the physical space of `peps` (a `TensorMap` is
returned unchanged).
"""
physical_operator(O::AbstractMatrix, peps::InfinitePEPS) =
    TensorMap(Matrix{Float64}(O), physicalspace(peps[1, 1]) ← physicalspace(peps[1, 1]))
physical_operator(O::AbstractTensorMap, ::InfinitePEPS) = O

#left end of a row strip: [χS DWt DWb; χN], open towards the east
function _strip_start(env::CTMRGEnv)
    C_sw = env.corners[PEPSKit.SOUTHWEST, 1, 1]
    E_w = env.edges[PEPSKit.WEST, 1, 1]
    C_nw = env.corners[PEPSKit.NORTHWEST, 1, 1]
    return @autoopt @tensor L[χS DWt DWb; χN] := C_sw[χS; χ1] * E_w[χ1 DWt DWb; χ2] * C_nw[χ2; χN]
end

#one column of the double layer between the north and south edges, with or without an operator
function _strip_absorb(L, A, env::CTMRGEnv)
    E_n = env.edges[PEPSKit.NORTH, 1, 1]
    E_s = env.edges[PEPSKit.SOUTH, 1, 1]
    return @autoopt @tensor L′[χSE DEt DEb; χNE] := L[χSW DWt DWb; χNW] * E_n[χNW DNt DNb; χNE] *
        E_s[χSE DSt DSb; χSW] * A[d; DNt DEt DSt DWt] * conj(A[d; DNb DEb DSb DWb])
end
function _strip_absorb(L, A, O, env::CTMRGEnv)
    E_n = env.edges[PEPSKit.NORTH, 1, 1]
    E_s = env.edges[PEPSKit.SOUTH, 1, 1]
    return @autoopt @tensor L′[χSE DEt DEb; χNE] := L[χSW DWt DWb; χNW] * E_n[χNW DNt DNb; χNE] *
        E_s[χSE DSt DSb; χSW] * A[d1; DNt DEt DSt DWt] * O[d2; d1] * conj(A[d2; DNb DEb DSb DWb])
end

#right end of the strip
function _strip_close(L, env::CTMRGEnv)
    C_ne = env.corners[PEPSKit.NORTHEAST, 1, 1]
    E_e = env.edges[PEPSKit.EAST, 1, 1]
    C_se = env.corners[PEPSKit.SOUTHEAST, 1, 1]
    return @autoopt @tensor L[χS DEt DEb; χN] * C_ne[χN; χ1] * E_e[χ1 DEt DEb; χ2] * C_se[χ2; χS]
end

_rescale(x) = PEPSKit.ignore_derivatives(() -> norm(x))

"""
    strip_sweep(peps, env, onsite, pairs, R)

One sweep along a row of the 1×1 `peps` (towards the east) with the CTMRG environment `env`.
`peps` may also be the tensor itself. Returns `(e0, C)`: `e0 = ⟨onsite⟩` and the
`length(pairs) × R` matrix `C[k, s] = ⟨O1_0 O2_s⟩` for `pairs[k] = (O1, O2)` (`TensorMap`s
`P ← P`), all normalised.

The strip of length s + 1 is closed with the corners and the east edge; the norm comes from the same
sweep without operators, so that every distance is divided by the norm of its own strip. The
partial strips are rescaled after each column by one common factor (a constant for AD): the ratios,
and hence the cancellations between distances in the kinetic energy, are untouched. Never forms
more than one open column: the cost is O(χ³D⁴ + χ²D⁶d) per column and operator. Written without
mutation so that Zygote differentiates it.
"""
strip_sweep(peps::InfinitePEPS, env::CTMRGEnv, onsite, pairs, R::Integer) =
    strip_sweep(peps[1, 1], env, onsite, pairs, R)
function strip_sweep(A::AbstractTensorMap, env::CTMRGEnv, onsite, pairs, R::Integer)
    L0 = _strip_start(env)
    Ln = _strip_absorb(L0, A, env)
    e0 = _strip_close(_strip_absorb(L0, A, onsite, env), env) / _strip_close(Ln, env)
    Los = map(p -> _strip_absorb(L0, A, p[1], env), pairs)
    C = zeros(scalartype(A), length(pairs), 0)
    for s in 1:R
        nums = map((Lo, p) -> _strip_close(_strip_absorb(Lo, A, p[2], env), env), Los, pairs)
        Ln = _strip_absorb(Ln, A, env)
        C = hcat(C, collect(nums) ./ _strip_close(Ln, env))
        if s < R
            λ = _rescale(Ln)
            Los = map(Lo -> _strip_absorb(Lo, A, env) / λ, Los)
            Ln = Ln / λ
        end
    end
    return e0, C
end

#the tensor and the environment seen from a frame where `direction` points east; for :y the frame is
#turned by 90°, without `rotl90(::InfinitePEPS)`, which Zygote cannot differentiate
function _rotate(peps::InfinitePEPS, env::CTMRGEnv, direction::Symbol)
    direction === :x && return peps[1, 1], env
    direction === :y || throw(ArgumentError("direction must be :x or :y, got $direction"))
    turn = [2, 3, 4, 1]
    return rotl90(peps[1, 1]), CTMRGEnv(env.corners[turn, :, :], env.edges[turn, :, :])
end

"""
    onsite_expectation(O, peps, env)

⟨O⟩ on one site of the 1×1 `peps`, from the 3×3 environment of `env`.
"""
function onsite_expectation(O, peps::InfinitePEPS, env::CTMRGEnv)
    A = peps[1, 1]
    L0 = _strip_start(env)
    return _strip_close(_strip_absorb(L0, A, physical_operator(O, peps), env), env) /
        _strip_close(_strip_absorb(L0, A, env), env)
end

"""
    axial_correlators(O1, O2, peps, env, R; direction=:x)

Normalised ⟨O1_0 O2_s⟩ for s = 1..R along a lattice axis, from one [`strip_sweep`](@ref).
`direction = :x` goes east along a row (increasing column), `:y` south along a column (increasing
row, through `rotl90` of the state and of the environment). `O1`, `O2` are d×d matrices or
`TensorMap`s. Returns a `Vector` of length `R`.
"""
function axial_correlators(O1, O2, peps::InfinitePEPS, env::CTMRGEnv, R::Integer; direction::Symbol = :x)
    A, e = _rotate(peps, env, direction)
    O1t, O2t = physical_operator(O1, peps), physical_operator(O2, peps)
    _, C = strip_sweep(A, e, O1t, ((O1t, O2t),), R)
    return vec(C)
end

"""
    energy(model, peps, env; c4v=true)

Energy per site of `model` in the 1×1 `peps`, contracted with `env`:
⟨onsite⟩ + Σ_{e ∈ {x,y}} Σₛ hop[s] ⟨a⁺₀aₛ + a₀a⁺ₛ⟩. The on-site term and all distances come from one
sweep per direction ([`strip_sweep`](@ref)), so that the strong cancellation between the on-site
2K₀ n and the hoppings of `lattice_model` (Σ Kₛ = 0) is between numbers normalised in the same way.

With `c4v = true` (a real state invariant under rotations and reflections) only the x direction is
contracted and ⟨a₀a⁺ₛ⟩ = ⟨a⁺₀aₛ⟩ (real state): the hopping energy is 4 Σₛ hop[s] ⟨a⁺₀aₛ⟩. With
`c4v = false` both directions and both orderings are contracted, as needed with a generic
environment. Returns a real number.
"""
function energy(model::AxialModel, peps::InfinitePEPS, env::CTMRGEnv; c4v::Bool = true)
    a = physical_operator(model.a, peps)
    h = physical_operator(model.onsite, peps)
    R = hop_range(model)
    if c4v
        e0, C = strip_sweep(peps, env, h, ((a', a),), R)
        return real(e0 + 4 * sum(model.hop .* vec(C)))
    end
    pairs = ((a', a), (a, a'))
    ex, Cx = strip_sweep(peps, env, h, pairs, R)
    A, e = _rotate(peps, env, :y)
    _, Cy = strip_sweep(A, e, h, pairs, R)
    return real(ex + sum(model.hop' .* (Cx + Cy)))
end

PEPSKit.cost_function(peps::InfinitePEPS, env::CTMRGEnv, model::AxialModel) = energy(model, peps, env)

"""
    local_operator(model)

`model` as a PEPSKit `LocalOperator` on a 1×1 cell: the on-site term and, for every range s and
both axes, the two-site term hop[s] (a⁺ ⊗ a + a ⊗ a⁺). `expectation_value(peps, local_operator(model),
env)` contracts each term on its bounding rectangle (1×(s+1)): an independent path for tests,
too costly for production.
"""
function local_operator(model::AxialModel)
    d = localdim(model)
    P = ℂ^d
    a = TensorMap(model.a, P ← P)
    ad = TensorMap(Matrix(model.a'), P ← P)
    @tensor hop2[i1 i2; j1 j2] := ad[i1; j1] * a[i2; j2] + a[i1; j1] * ad[i2; j2]
    terms = Pair[(CartesianIndex(1, 1),) => TensorMap(model.onsite, P ← P)]
    for (s, t) in enumerate(model.hop)
        push!(terms, (CartesianIndex(1, 1), CartesianIndex(1, 1 + s)) => t * hop2)
        push!(terms, (CartesianIndex(1, 1), CartesianIndex(1 + s, 1)) => t * hop2)
    end
    return LocalOperator(fill(P, 1, 1), terms...)
end
