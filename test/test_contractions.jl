#Strip contractions against exact values (product states, decoupled chains) and against PEPSKit's
#rectangle contractions on the same environment (an independent path through the same network)

gas_model = lattice_model(PlaneGas(1; μ = 1.0, c = 2.0, d = 3))   #range 4, coefficients 16 Kₛ
models_D1 = [
    "hard-core" => bose_hubbard(; U = Inf, μ = 0.3, d = 2),
    "soft-core" => bose_hubbard(; U = 2.0, μ = 0.5, d = 4),
    "H2, r = 1" => h2_model(1; μ = 1.0, d = 4),
    "gas, r = 1" => gas_model,
]

@testset "D = 1: strip energy = product_energy ($name)" for (name, m) in models_D1
    rng = MersenneTwister(3)
    φ = abs.(randn(rng, localdim(m)))
    ψ = product_state(φ)
    env, = environment(ψ; χ = 1)
    @test energy(m, ψ, env) ≈ product_energy(m, φ) atol = 1e-10
    env_g, = environment(ψ; χ = 1, alg = :generic)
    @test energy(m, ψ, env_g; c4v = false) ≈ product_energy(m, φ) atol = 1e-10
    #the same state at D = 2 (zero padding): exact embedding through a χ = 4 environment
    ψ2 = product_state(φ; D = 2)
    env2, = environment(ψ2; χ = 4)
    @test energy(m, ψ2, env2) ≈ product_energy(m, φ) atol = 1e-10
end

function two_site(O1, O2)
    @tensor op[i1 i2; j1 j2] := O1[i1; j1] * O2[i2; j2]
    return op
end

#correlators and energy of the strip path against PEPSKit's `expectation_value` on the same `env`:
#both contract exactly the network of the 1×(s+1) rectangle with the same corners and edges, so they
#agree to round-off whatever the convergence of the CTMRG
function compare_with_localoperator(m, ψ, env; c4v)
    P = physicalspace(ψ[1, 1])
    a = physical_operator(m.a, ψ)
    lattice = fill(P, 1, 1)
    for direction in (c4v ? (:x,) : (:x, :y))
        G = axial_correlators(a', a, ψ, env, 4; direction)
        F = axial_correlators(a, a, ψ, env, 4; direction)
        for s in 1:4
            j = direction === :x ? CartesianIndex(1, 1 + s) : CartesianIndex(1 + s, 1)
            Gref = expectation_value(ψ, LocalOperator(lattice, (CartesianIndex(1, 1), j) => two_site(a', a)), env)
            Fref = expectation_value(ψ, LocalOperator(lattice, (CartesianIndex(1, 1), j) => two_site(a, a)), env)
            @test G[s] ≈ Gref atol = 1e-12
            @test F[s] ≈ Fref atol = 1e-12
        end
    end
    @test energy(m, ψ, env; c4v) ≈ real(expectation_value(ψ, local_operator(m), env)) atol = 1e-9
end

@testset "random D = 2 states: strip = LocalOperator" begin
    rng = MersenneTwister(11)
    #real C4v (untwisted), C4vCTMRG
    ψ = random_c4v_peps(3, 2, C4vSymmetry(2; twisted = false); rng)
    env, info = environment(ψ; χ = 16)
    @test info.converged
    compare_with_localoperator(gas_model, ψ, env; c4v = true)
    #the C4v shortcut against both directions and both orderings
    @test energy(gas_model, ψ, env) ≈ energy(gas_model, ψ, env; c4v = false) atol = 1e-9
    #twisted C4v and a generic tensor, generic CTMRG with a real environment
    for ψg in (random_c4v_peps(3, 2, C4vSymmetry(2); rng),
               InfinitePEPS(peps_tensor(randn(rng, 3, 2, 2, 2, 2))))
        envg, infog = environment(ψg; χ = 16, alg = :generic)
        @test infog.converged
        compare_with_localoperator(gas_model, ψg, envg; c4v = false)
    end
end

@testset "decoupled chains: exact MPS correlators" begin
    #vertical bonds of dimension 1: the state is a stack of independent injective MPS along x, whose
    #correlators come from the dense transfer matrix of one chain
    rng = MersenneTwister(5)
    d, D = 3, 3
    M = randn(rng, d, D, D)                                #M[p, w, e]
    V1, V = ℂ^1, ℂ^D
    B = zeros(d, 1, D, 1, D)
    for p in 1:d
        B[p, 1, :, 1, :] .= M[p, :, :]'                    #B[p, n, e, s, w]
    end
    ψ = InfinitePEPS(TensorMap(B, ℂ^d ← V1 ⊗ V ⊗ V1' ⊗ V'))
    #the exact environment has rank 1, where the convergence measure of CTMRG (singular values) is
    #blind and stops after a few power iterations: a random full-rank start keeps it iterating
    env, info = environment(ψ; χ = 8, alg = :generic, tol = 1e-12, maxiter = 400,
                            env0 = CTMRGEnv(randn, Float64, ψ, ℂ^8))
    @test info.converged
    a = randn(rng, d, d)
    b = randn(rng, d, d)
    E(O) = sum(kron(M[p, :, :], M[q, :, :]) * O[q, p] for p in 1:d, q in 1:d)   #⟨q|O|p⟩ weights
    T = E(Matrix(1.0I, d, d))
    vals, vecsR = eigen(T)
    k = argmax(abs.(vals))
    λ, r = vals[k], vecsR[:, k]
    valsL, vecsL = eigen(transpose(T))
    l = vecsL[:, argmax(abs.(valsL))]
    exact = [real((transpose(l) * E(a) * T^(s - 1) * E(b) * r) / (λ^(s + 1) * (transpose(l) * r))) for s in 1:4]
    @test axial_correlators(a, b, ψ, env, 4) ≈ exact rtol = 1e-9
end

#complete elliptic integral of the first kind K(k), by the arithmetic-geometric mean
function elliptic_k(k)
    a, b = 1.0, sqrt(1 - k^2)
    for _ in 1:40
        a, b = (a + b) / 2, sqrt(a * b)
    end
    return π / 2a
end

#|ψ⟩ = Σ_s exp((β/2) Σ_⟨ij⟩ sᵢsⱼ)|s⟩, s the eigenvalue of X: the bond factor cosh(β/2) + sᵢsⱼ sinh(β/2)
#is a bond of dimension 2, and a negative sinh (antiferromagnet) is a negative bond weight, carried
#by the south and west legs
function ising_peps(β)
    X = [0.0 1.0; 1.0 0.0]
    w = [sqrt(cosh(β / 2)), sqrt(abs(sinh(β / 2)))]
    σ = [1.0, sign(β)]
    B = zeros(2, 2, 2, 2, 2)
    for n in 1:2, e in 1:2, s in 1:2, v in 1:2
        B[:, n, e, s, v] .= w[n] * w[e] * w[s] * w[v] * σ[s] * σ[v] .* (X^(n + e + s + v) * [1.0, 0.0])
    end
    return InfinitePEPS(peps_tensor(B))
end

@testset "Ising PEPS: Onsager's nearest-neighbour correlation and correlation length" begin
    #⟨X₀X₁⟩ is the energy per bond of the square-lattice Ising model at coupling β < β_c = 0.4407,
    #and the transfer matrix has the correlation length 1/ξ = ln coth β − 2β. The gap is the edge of
    #a band, which a finite χ resolves into levels: ξ(χ) lies below ξ (1.4 % at χ = 16) and the
    #extrapolation in the level spacing δ recovers it
    β = 0.3
    X = [0.0 1.0; 1.0 0.0]
    u = coth(2β) / 2 * (1 + (2 / π) * (2 * tanh(2β)^2 - 1) * elliptic_k(2 * sinh(2β) / cosh(2β)^2))
    ξ = 1 / (log(coth(β)) - 2β)
    ψ = ising_peps(β)
    @test isc4v(ψ, C4vSymmetry(2; twisted = false))
    env, = environment(ψ; χ = 16, tol = 1e-12, maxiter = 1000)
    envg, = environment(ψ; χ = 16, alg = :generic, tol = 1e-12, maxiter = 1000)
    @test axial_correlators(X, X, ψ, env, 1)[1] ≈ u atol = 1e-10
    @test axial_correlators(X, X, ψ, envg, 1)[1] ≈ u atol = 1e-10
    @test axial_correlators(X, X, ψ, envg, 1; direction = :y)[1] ≈ u atol = 1e-10
    spectra = [transfer_spectrum(ψ, environment(ψ; χ, tol = 1e-12, maxiter = 1000)[1]) for χ in (8, 12, 16)]
    @test issorted([s.ξ for s in spectra])
    @test 0.98ξ < spectra[end].ξ < ξ
    @test transfer_spectrum(ψ, envg).ξ ≈ spectra[end].ξ rtol = 1e-6
    @test extrapolate_correlation_length([s.ε for s in spectra], [s.δ for s in spectra]).ξ ≈ ξ rtol = 1e-3
    #the antiferromagnet is a twisted state: C4vCTMRG would contract another state
    ψt = ising_peps(-β)
    @test isc4v(ψt, C4vSymmetry(2))
    @test !isc4v(ψt, C4vSymmetry(2; twisted = false))
    @test_throws ArgumentError environment(ψt; χ = 16)
    envt, = environment(ψt; χ = 16, alg = :generic, tol = 1e-12, maxiter = 1000)
    @test axial_correlators(X, X, ψt, envt, 1)[1] ≈ -u atol = 1e-10
    @test axial_correlators(X, X, ψt, envt, 1; direction = :y)[1] ≈ -u atol = 1e-10
    @test transfer_spectrum(ψt, envt).ξ ≈ spectra[end].ξ rtol = 1e-6
end
