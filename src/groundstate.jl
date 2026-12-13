################################################################################################
#Environments and ground-state optimisation
################################################################################################

"""
    environment(peps; χ, alg=:c4v, projector=:eigh, tol=1e-10, maxiter=200, env0=nothing,
                eltype=Float64, verbosity=0)

CTMRG environment of the 1×1 `peps` with boundary dimension `χ`. `alg = :c4v` runs PEPSKit's
`C4vCTMRG` (one corner and one edge; the tensor must be real and Hermitian-reflection invariant, i.e.
[`C4vSymmetry`](@ref) untwisted), with `projector = :eigh` (default) or `:qr` (pays off only at
χ ≳ 100, Zhang, Yang & Corboz arXiv:2505.00494). `alg = :generic` runs `SimultaneousCTMRG` (four
directions, any tensor, environment of element type `eltype`). `env0` warm-starts the iteration,
and is grown or cut to `χ` if its dimension differs. Without it the generic CTMRG starts from the
identity between the bra and ket layers and grows to `χ`: a random real start can stall or converge
to an environment that describes nothing (energies off by factors, x and y correlators different).
A tensor that is not Hermitian-reflection invariant is refused by `alg = :c4v`, which would
contract another state without any error. Returns `(env, info)` with `info.converged` and
`info.convergence_error` from `leading_boundary`.
"""
function environment(peps::InfinitePEPS; χ::Integer, alg::Symbol = :c4v, projector::Symbol = :eigh,
                     tol::Real = 1.0e-10, maxiter::Integer = 200, env0 = nothing,
                     eltype::Type{<:Number} = Float64, verbosity::Integer = 0)
    if alg === :c4v
        isc4v(peps, C4vSymmetry(bonddim(peps); twisted = false); rtol = 1.0e-8) ||
            throw(ArgumentError("alg = :c4v needs a real tensor invariant under the untwisted C4vSymmetry; use alg = :generic"))
        projector_alg = projector === :eigh ? :C4vEighProjector :
                        projector === :qr ? :C4vQRProjector :
                        throw(ArgumentError("projector must be :eigh or :qr, got $projector"))
        e0 = isnothing(env0) ? initialize_random_c4v_env(peps, ℂ^χ) : env0
        return leading_boundary(e0, peps; alg = :C4vCTMRG, projector_alg, tol, maxiter, verbosity)
    elseif alg === :generic
        e0 = isnothing(env0) ? PEPSKit.initialize_ctmrg_environment(eltype, peps, PEPSKit.IdentityInitialization()) : env0
        resize = dim(space(e0.corners[1], 1)) == χ ? (;) : (; trunc = truncrank(χ))
        return leading_boundary(e0, peps; alg = :SimultaneousCTMRG, tol, maxiter, verbosity, resize...)
    end
    throw(ArgumentError("alg must be :c4v or :generic, got $alg"))
end

#cost, CTMRG and symmetrisation of the AD optimisation (untwisted symmetry only)
function _options(; ctmrg_tol::Real = 1.0e-10, ctmrg_maxiter::Integer = 200, projector::Symbol = :eigh)
    projector_alg = projector === :eigh ? :C4vEighProjector : :C4vQRProjector
    return (; env = (; alg = :c4v, projector, tol = ctmrg_tol, maxiter = ctmrg_maxiter),
            boundary_alg = (; alg = :C4vCTMRG, projector_alg, tol = ctmrg_tol, maxiter = ctmrg_maxiter))
end

"""
    energy_gradient(model, peps, env₀; gradtol=1e-6, ctmrg_tol=1e-10, ctmrg_maxiter=200, projector=:eigh)

Energy per site of `model` in the real, untwisted C4v `peps` and its gradient with respect to the
tensor, by the code path of one step of [`groundstate`](@ref): `C4vCTMRG` from `env₀`, cost
[`energy`](@ref), Zygote with PEPSKit's fixed-point rule for the environment (linear solve to
`1e-2 gradtol`). Returns `(E, g)` with `g` an `InfinitePEPS` (not symmetrised).
"""
function energy_gradient(model::AxialModel, peps::InfinitePEPS, env₀::CTMRGEnv; gradtol::Real = 1.0e-6,
                         ctmrg_tol::Real = 1.0e-10, ctmrg_maxiter::Integer = 200, projector::Symbol = :eigh)
    o = _options(; ctmrg_tol, ctmrg_maxiter, projector)
    alg = PEPSKit.select_algorithm(fixedpoint, env₀; tol = gradtol, verbosity = 0, o.boundary_alg,
                                   symmetrization = RotateReflect())
    E, gs = PEPSKit.Zygote.withgradient(peps) do ψ
        env, = PEPSKit.hook_pullback(leading_boundary, env₀, ψ, alg.boundary_alg; alg_rrule = alg.gradient_alg)
        return PEPSKit.cost_function(ψ, env, model)
    end
    return E, only(gs)
end

"""
    c4v_basis(d, D, sym)

Orthonormal basis (columns, of length d D⁴) of the real tensors invariant under `sym`: the
eigenvectors of eigenvalue 1 of [`c4v_project`](@ref), [`c4v_dimension`](@ref)`(d, D)` of them.
"""
function c4v_basis(d::Integer, D::Integer, sym::C4vSymmetry)
    n = d * D^4
    P = reduce(hcat, [vec(c4v_project(reshape(Float64.(1:n .== k), d, D, D, D, D), sym.parity)) for k in 1:n])
    F = eigen(Symmetric((P + P') / 2))
    return F.vectors[:, F.values .> 0.5]
end

"""
    twisted_energy_gradient(model, x, basis, shape, env; χ, h=1e-4, ctmrg_tol=1e-9, ctmrg_maxiter=100)

Energy per site of the twisted state of coordinates `x` in `basis` (tensor `reshape(basis * x,
shape)`) and its gradient in these coordinates by central differences of step `h ‖x‖`, each point
with a generic CTMRG of dimension `χ` warm-started from `env`. Returns `(E, g, env)`, `env` the
environment of `x` itself.

Finite differences because the reverse-mode gradient of PEPSKit through `SimultaneousCTMRG`, the
only CTMRG for a twisted tensor, is not usable here (its pullback does not finish compiling). The
cost is 2n + 1 warm-started contractions for n = `c4v_dimension(d, D)` coordinates (6d at D = 2,
21d at D = 3), spread over the Julia threads: affordable at D = 2, a wall at D ≥ 3. The error of
the gradient is about h²E‴ plus the CTMRG noise over h; with the defaults it is below 1e-7, enough
for a gradient tolerance of 1e-5 and not for 1e-7. A tighter `ctmrg_tol` buys nothing: the generic
CTMRG of these symmetric states converges slowly below ~1e-11.
"""
function twisted_energy_gradient(model::AxialModel, x::AbstractVector, basis::AbstractMatrix, shape, env::CTMRGEnv;
                                 χ::Integer, h::Real = 1.0e-4, ctmrg_tol::Real = 1.0e-9,
                                 ctmrg_maxiter::Integer = 100)
    state(y) = InfinitePEPS(peps_tensor(reshape(basis * y, shape)))
    function e(y, env0)
        ψ = state(y)
        envy, = environment(ψ; χ, alg = :generic, env0, tol = ctmrg_tol, maxiter = ctmrg_maxiter)
        return energy(model, ψ, envy; c4v = false), envy
    end
    E, envx = e(x, env)
    step = h * norm(x)
    g = zeros(length(x))
    Threads.@threads for i in eachindex(x)
        δ = zeros(length(x))
        δ[i] = step
        g[i] = (e(x + δ, envx)[1] - e(x - δ, envx)[1]) / 2step
    end
    return E, g, envx
end

#the energy does not depend on the norm of the tensor: L-BFGS on the unit sphere of the coordinates,
#with the geodesic retraction and its parallel transport (as PEPSKit's `peps_retract`); a flat
#retraction lets the norm drift and the line search overshoot
function _sphere_retract(x, η, α)
    nη = norm(η)
    nη == 0 && return x, η
    θ = α * nη
    return cos(θ) * x + (sin(θ) / nη) * η, cos(θ) * η - (sin(θ) * nη) * x
end
function _sphere_transport!(ξ, x, η, α, x′)
    nη = norm(η)
    nη == 0 && return ξ
    θ = α * nη
    η̂ = η / nη
    ξ .+= dot(η̂, ξ) .* ((cos(θ) - 1) .* η̂ .- sin(θ) .* x)
    return ξ
end

#L-BFGS over the coordinates of a twisted tensor, finite-difference gradient
function _optimize_twisted(model, ψ₀, sym; χ, gradtol, maxiter, ctmrg_tol, ctmrg_maxiter, memory, verbosity, h)
    B₀ = real.(peps_array(ψ₀))
    shape = size(B₀)
    basis = c4v_basis(shape[1], shape[2], sym)
    x₀ = basis' * vec(B₀)
    x₀ /= norm(x₀)
    env = Ref(first(environment(InfinitePEPS(peps_tensor(reshape(basis * x₀, shape))); χ, alg = :generic,
                                tol = ctmrg_tol, maxiter = ctmrg_maxiter)))
    times = Float64[]
    function fg(x)
        t = @elapsed (E, g, env[]) = twisted_energy_gradient(model, x, basis, shape, env[]; χ, h, ctmrg_tol, ctmrg_maxiter)
        push!(times, t)
        return E, g - dot(g, x) * x
    end
    alg = OptimKit.LBFGS(memory; gradtol, maxiter, verbosity)
    x, E, g, numfg, history = OptimKit.optimize(fg, x₀, alg; retract = _sphere_retract,
                                                transport! = _sphere_transport!)
    ψ = InfinitePEPS(peps_tensor(reshape(basis * x / norm(x), shape)))
    envψ, = environment(ψ; χ, alg = :generic, env0 = env[], tol = ctmrg_tol, maxiter = ctmrg_maxiter)
    info = (; last_gradient = g, fg_evaluations = numfg, costs = history[:, 1], gradnorms = history[:, 2], times)
    return ψ, envψ, energy(model, ψ, envψ; c4v = false), info
end

"""
    groundstate(model, peps₀; χ, sym=C4vSymmetry(bonddim(peps₀)), gradtol=1e-5, maxiter=100,
                ctmrg_tol, ctmrg_maxiter, projector=:eigh, memory=20, h=1e-4, verbosity=0)

Minimise the energy per site of `model` over real 1×1 PEPS invariant under `sym`, from `peps₀`, by
L-BFGS (history `memory`, gradient norm `gradtol`, at most `maxiter` steps) with CTMRG environments
of dimension `χ` and the energy of [`energy`](@ref).

- Untwisted `sym`: PEPSKit's `fixedpoint` with `C4vCTMRG` (real, eigh or QR `projector`), the
  fixed-point gradient of the environment and `RotateReflect` symmetrisation after every step
  (CTMRG tolerance `ctmrg_tol = 1e-10` by default).
- Twisted `sym`: the tensor is not Hermitian-reflection invariant, so `SimultaneousCTMRG` (both
  directions, real environment); the gradient is [`twisted_energy_gradient`](@ref), by central
  differences of step `h` over the invariant subspace (`ctmrg_tol = 1e-9` by default).

At D = 1 the environment is exact with χ = 1, which is used whatever `χ`. Returns
`(; peps, env, energy, info)` with `info` from `fixedpoint` or OptimKit (`costs`, `gradnorms`,
`times`, `fg_evaluations`, …) plus

- `converged`: final gradient norm ≤ `gradtol`;
- `energy_2χ`: the energy of the same state with a fresh environment of dimension 2χ
  ([`reevaluate`](@ref); NaN if that environment did not converge). The energy of a truncated environment is not a bound, and an optimiser
  can exploit the truncation (Tang, Vanderstraeten & Haegeman, arXiv:2508.10822): the difference
  with `energy` is the error bar of the contraction;
- `ctmrg_error`, the convergence error of the final environment, and `imbalance` = |⟨a⁺ − a⟩|
  ([`measure`](@ref)); `reliable` is false, with a warning, when one of them exceeds 1e-6.
"""
function groundstate(model::AxialModel, peps₀::InfinitePEPS; χ::Integer,
                     sym::C4vSymmetry = C4vSymmetry(bonddim(peps₀)), gradtol::Real = 1.0e-5,
                     maxiter::Integer = 100, ctmrg_tol::Union{Real, Nothing} = nothing,
                     ctmrg_maxiter::Integer = 200, projector::Symbol = :eigh, memory::Integer = 20,
                     h::Real = 1.0e-4, verbosity::Integer = 0)
    D = bonddim(peps₀)
    length(sym.parity) == D || throw(ArgumentError("the parity has length $(length(sym.parity)), the bond $D"))
    χ = D == 1 ? 1 : χ
    ψ₀ = symmetrize_c4v(peps₀, sym)
    if istwisted(sym)
        tol = something(ctmrg_tol, 1.0e-9)
        ψ, env, E, info = _optimize_twisted(model, ψ₀, sym; χ, gradtol, maxiter, ctmrg_tol = tol, ctmrg_maxiter,
                                            memory, verbosity, h)
    else
        tol = something(ctmrg_tol, 1.0e-10)
        o = _options(; ctmrg_tol = tol, ctmrg_maxiter, projector)
        env₀, = environment(ψ₀; χ, o.env...)
        optimizer_alg = (; tol = gradtol, maxiter, verbosity, lbfgs_memory = memory)
        ψ, env, E, info = fixedpoint(model, ψ₀, env₀; tol = gradtol, verbosity, optimizer_alg,
                                     o.boundary_alg, symmetrization = RotateReflect())
    end
    converged = info.gradnorms[end] <= gradtol
    alg = istwisted(sym) ? :generic : :c4v
    _, envinfo = environment(ψ; χ, alg, env0 = env, tol, maxiter = ctmrg_maxiter)
    ctmrg_error, unbalance = envinfo.convergence_error, imbalance(model, ψ, env)
    reliable = ctmrg_error <= 1.0e-6 && unbalance <= 1.0e-6
    reliable || @warn "the environment does not describe the state: energy and observables are not reliable" ctmrg_error imbalance = unbalance
    energy_2χ = E
    if D > 1
        check = reevaluate(model, ψ; χ = 2χ, sym, tol, maxiter = ctmrg_maxiter)
        energy_2χ = check.info.convergence_error <= 1.0e-6 ? check.energy : NaN
        isnan(energy_2χ) && @warn "the environment of dimension 2χ did not converge" check.info.convergence_error
    end
    return (; peps = ψ, env, energy = E,
            info = (; info..., converged, energy_2χ, ctmrg_error, imbalance = unbalance, reliable))
end

"""
    reevaluate(model, peps; χ, sym, tol=1e-10, maxiter=400)

Energy per site of `model` in `peps` with a fresh environment of dimension `χ`: the check of an
optimised state at a larger χ than that of the optimisation (a large difference signals that the
optimiser exploited the truncation of the environment). `sym` is the symmetry of `peps`: a twisted
one uses the generic CTMRG and both directions. Returns `(; energy, env, info)`.
"""
function reevaluate(model::AxialModel, peps::InfinitePEPS; χ::Integer, sym::C4vSymmetry, tol::Real = 1.0e-10,
                    maxiter::Integer = 400)
    twisted = istwisted(sym)
    env, info = environment(peps; χ, alg = twisted ? :generic : :c4v, tol, maxiter)
    return (; energy = energy(model, peps, env; c4v = !twisted), env, info)
end

"""
    groundstate(model; D, χ, twisted=true, parity=nothing, seeds=1, scale=1.0, noise=1e-2, rng=nothing,
                kwargs...)

Ground state of `model` by a climb in bond dimension. D = 1: the best product state
`product_minimum(model)`. D = 2: `seeds` optimisations from [`perturbative_peps`](@ref) (the first
with `scale`, the others with random factors in [0.5, 1.5]); the lowest energy is kept. D ≥ 3: the
previous optimum embedded with [`expand_bonds`](@ref) and `noise`. The symmetry is
`C4vSymmetry(D; twisted)`, or `C4vSymmetry(parity[1:D])` when the signs `parity` of the virtual
indices are given (another signature of the bond metric, see [`C4vSymmetry`](@ref)); `kwargs` go to
the optimisation ([`groundstate`](@ref) with a state).

The twisted symmetry is the default because the untwisted family cannot leave the product state
for unfrustrated hoppings (reflection positivity, see [`C4vSymmetry`](@ref)): the product state is
then a critical point that the optimiser does not leave. Returns the result of the last
optimisation, with `history`, the results for D = 2..`D`, in its `info`.
"""
function groundstate(model::AxialModel; D::Integer, χ::Integer, twisted::Bool = true, parity = nothing,
                     seeds::Integer = 1, scale::Real = 1.0, noise::Real = 1.0e-2, rng = nothing, kwargs...)
    isnothing(parity) || length(parity) >= D || throw(ArgumentError("parity must have at least D = $D signs"))
    φ = product_minimum(model).φ
    best = (; peps = product_state(φ), energy = product_energy(model, φ))
    history = []
    for Dk in 2:D
        sym = isnothing(parity) ? C4vSymmetry(Dk; twisted) : C4vSymmetry(Float64.(parity[1:Dk]))
        starts = if Dk == 2
            [perturbative_peps(model, φ, 2; sym, scale = k == 1 ? scale : scale * (0.5 + _rand(rng)))
             for k in 1:seeds]
        else
            [expand_bonds(best.peps, Dk; sym, noise, rng)]
        end
        results = [groundstate(model, ψ; χ, sym, kwargs...) for ψ in starts]
        best = results[argmin([r.energy for r in results])]
        push!(history, best)
    end
    D == 1 && return (; best..., env = environment(best.peps; χ = 1)[1], info = (; history))
    return (; best..., info = (; best.info..., history))
end

_rand(rng) = isnothing(rng) ? rand() : rand(rng)
