################################################################################################
#Exact diagonalisation on an L×L torus, sectors of one and two particles
################################################################################################

#true if onsite is diagonal and a only lowers the occupation by one (U(1) symmetric model)
function number_conserving(model::AxialModel)
    d = localdim(model)
    return all(iszero(model.onsite[i, j]) for i in 1:d, j in 1:d if i != j) &&
           all(iszero(model.a[i, j]) for i in 1:d, j in 1:d if j != i + 1)
end

#configurations of N particles on n sites with at most d-1 per site, as sorted site lists
function torus_basis(n::Integer, N::Integer, d::Integer)
    N == 1 && return [[i] for i in 1:n]
    return [[i, j] for i in 1:n for j in i:n if i != j || d >= 3]
end

"""
    torus_levels(model, L, N; nev=1)

Lowest `nev` eigenvalues of `model` (an [`AxialModel`](@ref) that conserves the particle number)
on the L×L torus in the sector of N = 1 or 2 particles, all momenta together; a bond of range s
joins i and i + s e modulo L. They include the energy L² onsite[1, 1] of the empty sites. Dense
diagonalisation up to 2000 states; beyond, only the ground level (`nev = 1`), by Lanczos (KrylovKit,
tolerance 1e-13) from a start vector with weight in every momentum sector: Lanczos does not resolve
the multiplicity of degenerate levels, so `nev > 1` throws there.
"""
function torus_levels(model::AxialModel, L::Integer, N::Integer; nev::Integer = 1)
    number_conserving(model) || throw(ArgumentError("torus_levels needs a number-conserving model"))
    N in (1, 2) || throw(ArgumentError("only the sectors N = 1 and N = 2 are implemented, got N = $N"))
    d, n = localdim(model), L^2
    d >= 2 || throw(ArgumentError("the local dimension must be at least 2"))
    basis = torus_basis(n, N, d)
    index = Dict(c => k for (k, c) in enumerate(basis))
    E = [model.onsite[k, k] for k in 1:d]
    site(x, y) = 1 + mod(x, L) + L * mod(y, L)
    rows, cols, vals = Int[], Int[], Float64[]
    for (k, conf) in enumerate(basis)
        occ = Dict{Int, Int}()
        for i in conf
            occ[i] = get(occ, i, 0) + 1
        end
        push!(rows, k); push!(cols, k)
        push!(vals, (n - length(occ)) * E[1] + sum(E[m + 1] for m in values(occ)))
        #a⁺_p a_q for both orientations of each bond (p, q): moves one particle from q to p
        for (q, nq) in occ, s in 1:hop_range(model), (dx, dy) in ((1, 0), (0, 1)), sgn in (1, -1)
            x, y = (q - 1) % L, (q - 1) ÷ L
            p = site(x + sgn * s * dx, y + sgn * s * dy)
            amp = model.a[nq, nq + 1]
            np = get(occ, p, 0) - (p == q)
            np + 1 <= d - 1 || continue
            amp *= model.a[np + 1, np + 2] * model.hop[s]
            iszero(amp) && continue
            new = copy(conf)
            new[findfirst(==(q), new)] = p
            push!(rows, index[sort!(new)]); push!(cols, k); push!(vals, amp)
        end
    end
    dim = length(basis)
    nev = min(nev, dim)
    if dim <= 2000
        H = zeros(dim, dim)
        for (i, j, v) in zip(rows, cols, vals)
            H[i, j] += v
        end
        return eigvals(Symmetric(H))[1:nev]
    end
    nev == 1 || throw(ArgumentError("$dim states > 2000: only the ground level (nev = 1) is available, " *
                                    "Lanczos would miss copies of degenerate levels"))
    apply(v) = (w = zeros(dim); for (i, j, h) in zip(rows, cols, vals); w[i] += h * v[j]; end; w)
    #a uniform vector lies in the sector P = 0 and would miss a ground state elsewhere
    start = [sin(1.0 + 0.7548776662 * k^1.5) for k in 1:dim]
    λ, _, info = eigsolve(apply, start / norm(start), 1, :SR; ishermitian = true, tol = 1.0e-13,
                          krylovdim = 60, maxiter = 500)
    info.converged >= 1 || @warn "torus_levels: Lanczos did not converge"
    return [minimum(λ)]
end

"""
    torus_pair_energy(model, L; P=(0, 0))

Lowest two-particle level at total momentum P = 2π(P₁, P₂)/L of a number-conserving `model` of
canonical bosons (`model.a` the truncated annihilation operator) with an on-site interaction, on the
L×L torus, from the secular equation of the same discrete momentum sum (no diagonalisation). With
ω(q) = E₁ - E₀ + 2Σₛ hop[s] [cos(qₓs) + cos(q_ys)] the one-particle band, W = E₂ - 2E₁ + E₀ the
energy of a doubly occupied site (Eₙ = onsite[n+1, n+1]) and Ω_q = ω(q) + ω(P - q), the bosonic
pair ψ(x₁, x₂) obeys (E - Ω_q)ψ̃(q) = (W/L²) Σ_q' ψ̃(q'). Its levels are

  * the roots of 1/W = (1/L²) Σ_q 1/(E - Ω_q), the lowest one between the two lowest distinct Ω_q
    for W > 0 (d = 2 is W = ∞);
  * the free levels Ω carried by at least two pairs {q, P - q}, whose combinations with
    Σ_q ψ̃(q) = 0 never meet on a site.

Returns the lowest of them, plus L² E₀: the lowest free level Ω_min when it is degenerate (e.g.
P = (1, 1), where Ω(0, 0) = Ω(1, 0)), the lowest root otherwise.
"""
function torus_pair_energy(model::AxialModel, L::Integer; P::NTuple{2, Integer} = (0, 0))
    number_conserving(model) || throw(ArgumentError("torus_pair_energy needs a number-conserving model"))
    d = localdim(model)
    model.a ≈ annihilation(d) || throw(ArgumentError("torus_pair_energy needs canonical bosons, a = annihilation(d)"))
    E = [model.onsite[k, k] for k in 1:d]
    ω(qx, qy) = E[2] - E[1] + 2 * sum(model.hop[s] * (cos(qx * s) + cos(qy * s)) for s in 1:hop_range(model))
    W = d >= 3 ? E[3] - 2 * E[2] + E[1] : Inf
    W > 0 || throw(ArgumentError("torus_pair_energy needs a repulsive on-site interaction, W = $W"))
    k = 2π / L
    Ω = vec([ω(k * i, k * j) + ω(k * (P[1] - i), k * (P[2] - j)) for i in 0:(L - 1), j in 0:(L - 1)])
    lowest = minimum(Ω)
    tol = 1.0e-12 * max(1.0, maximum(abs, Ω))
    #the unordered pairs {q, P - q} at the lowest free level, q = (i, j) stored as 1 + i + L j
    partner(m) = 1 + mod(P[1] - (m - 1) % L, L) + L * mod(P[2] - (m - 1) ÷ L, L)
    pairs = Set(minmax(m, partner(m)) for m in eachindex(Ω) if Ω[m] <= lowest + tol)
    length(pairs) >= 2 && return lowest + L^2 * E[1]
    next = minimum(filter(>(lowest + tol), Ω))
    F(e) = sum(1 ./ (e .- Ω)) / L^2 - 1 / W
    lo, hi = lowest, next
    for _ in 1:200
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        F(mid) > 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2 + L^2 * E[1]
end
