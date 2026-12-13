#Ground-state optimisation: gradient against finite differences, D = 1 against the exact product
#minimum, the reflection-positivity bound of the untwisted family, hard-core bosons and H2 at D = 2

#central finite difference of the energy along X, each point with its own converged environment
function fd_derivative(model, ψ, X, env₀; h, alg, c4v, tol)
    shifted(t) = InfinitePEPS(peps_tensor(peps_array(ψ) + t * peps_array(X)))
    χ = dim(space(env₀.corners[1], 1))
    e(t) = energy(model, shifted(t), environment(shifted(t); χ, alg, env0 = env₀, tol, maxiter = 1000)[1]; c4v)
    return (e(h) - e(-h)) / 2h
end

@testset "gradient = central finite differences" begin
    rng = MersenneTwister(21)
    m = lattice_model(PlaneGas(1; μ = 1.0, c = 2.0, d = 3))
    φ = product_minimum(m).φ
    #untwisted: PEPSKit's fixed-point AD gradient through C4vCTMRG
    sym = C4vSymmetry(2; twisted = false)
    ψ = InfinitePEPS(peps_tensor(peps_array(product_state(φ; D = 2)) + 0.1 * peps_array(random_c4v_peps(3, 2, sym; rng))))
    env, = environment(ψ; χ = 8, tol = 1e-13, maxiter = 1000)
    E, g = energy_gradient(m, ψ, env; gradtol = 1e-8, ctmrg_tol = 1e-13, ctmrg_maxiter = 1000)
    @test E ≈ energy(m, ψ, env) atol = 1e-10
    for _ in 1:2
        X = random_c4v_peps(3, 2, sym; rng)
        @test real(dot(g, X)) ≈ fd_derivative(m, ψ, X, env; h = 1e-4, alg = :c4v, c4v = true, tol = 1e-13) rtol = 1e-4
    end
    #the finite-difference gradient in the invariant coordinates, with the generic CTMRG, against AD
    basis = c4v_basis(3, 2, sym)
    envg, = environment(ψ; χ = 8, alg = :generic, tol = 1e-12, maxiter = 1000)
    Eg, gfd, = twisted_energy_gradient(m, basis' * vec(peps_array(ψ)), basis, (3, 2, 2, 2, 2), envg; χ = 8,
                                       ctmrg_tol = 1e-12, ctmrg_maxiter = 1000)
    @test Eg ≈ E atol = 1e-8
    @test gfd ≈ basis' * vec(peps_array(g)) rtol = 1e-4
    #twisted: the finite-difference gradient in the invariant coordinates, against a directional
    #difference with another step (checks the basis, the reshaping and the warm-started CTMRG)
    sym = C4vSymmetry(2)
    ψt = perturbative_peps(m, φ, 2; sym)
    basis = c4v_basis(3, 2, sym)
    x = basis' * vec(peps_array(ψt))
    envt, = environment(ψt; χ = 8, alg = :generic, tol = 1e-11, maxiter = 1000)
    Et, gt, = twisted_energy_gradient(m, x, basis, (3, 2, 2, 2, 2), envt; χ = 8)
    @test Et ≈ energy(m, ψt, envt; c4v = false) atol = 1e-8
    u = normalize(randn(rng, length(x)))
    X = InfinitePEPS(peps_tensor(reshape(basis * u, 3, 2, 2, 2, 2)))
    @test dot(gt, u) ≈ fd_derivative(m, ψt, X, envt; h = 5e-4, alg = :generic, c4v = false, tol = 1e-11) rtol = 1e-3
end

@testset "D = 1: the optimiser reaches the best product state" begin
    gas = PlaneGas(1; μ = 1.0, c = 2.0, d = 3)
    m = lattice_model(gas)
    Δ = lattice_spacing(gas)
    ψ₀ = product_state(coherent_state(sqrt(gas.μ * Δ^2 / (2 * gas.c)), gas.d))   #Gross-Pitaevskii
    res = groundstate(m, ψ₀; χ = 1, gradtol = 1e-7)
    @test res.info.converged
    @test res.energy ≈ product_minimum(m).e atol = 1e-10
    @test res.energy < gross_pitaevskii(gas).Ω   #the best product state also squeezes each site
end

hardcore = bose_hubbard(; U = Inf, μ = 0.0, d = 2)   #exact (QMC) energy per site -1.097648, mean field -1

@testset "untwisted C4v cannot beat mean field (reflection positivity)" begin
    sym = C4vSymmetry(2; twisted = false)
    ψ₀ = expand_bonds(product_state(product_minimum(hardcore).φ), 2; sym, noise = 0.3, rng = MersenneTwister(4))
    res = groundstate(hardcore, ψ₀; χ = 8, sym, gradtol = 1e-6, maxiter = 60)
    @test res.energy >= -1 - 1e-8
    @test res.energy < -0.999
end

@testset "hard-core bosons at μ = 0, D = 2, default driver" begin
    results = [groundstate(hardcore; D = 2, χ = 8, scale) for scale in (1.0, 0.6)]
    for res in results
        obs = measure(hardcore, res.peps, res.env; c4v = false)
        println("hard-core D = 2 χ = 8: e = ", res.energy, ", |⟨a⟩|² = ", obs.amplitude^2, ", ξ = ", obs.ξ,
                ", steps = ", length(res.info.costs))
        @test -1.0977 < res.energy < -1.07
        @test 0.19 <= obs.amplitude^2 <= 0.25
    end
    @test results[1].energy ≈ results[2].energy atol = 1e-5
    res = results[1]
    @test res.info.converged && res.info.reliable
    @test res.info.energy_2χ ≈ res.energy atol = 1e-6
    @test reevaluate(hardcore, res.peps; χ = 16, sym = C4vSymmetry(2)).energy ≈ res.info.energy_2χ atol = 1e-7
    @test_throws ArgumentError reevaluate(hardcore, res.peps; χ = 16, sym = C4vSymmetry(2; twisted = false))
end

@testset "H2 at r = 1, D = 2" begin
    m = h2_model(1; μ = 1.0, d = 3)
    eexact = h2_reference(1; μ = 1.0).e
    eprod = product_minimum(m).e
    res = groundstate(m; D = 2, χ = 8, gradtol = 1e-4, maxiter = 40)
    frac = (eprod - res.energy) / (eprod - eexact)
    println("H2 r = 1 d = 3 D = 2 χ = 8: e = ", res.energy, " (exact ", eexact, ", product ", eprod,
            "), fraction of the correlation energy ", frac)
    @test eexact < res.energy < eprod
    #a fresh environment gives the energy of the one carried along the optimisation
    @test reevaluate(m, res.peps; χ = 8, sym = C4vSymmetry(2)).energy ≈ res.energy atol = 1e-7
    @test eexact < res.info.energy_2χ < eprod
    @test res.info.energy_2χ ≈ res.energy atol = 1e-3
    @test res.info.reliable
end
