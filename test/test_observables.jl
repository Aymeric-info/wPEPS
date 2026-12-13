#measure: exact values on product states, consistency with the strip correlators, physical units

@testset "product state: exact local values and correlators" begin
    gas = PlaneGas(1; μ = 1.0, c = 2.0, d = 3)
    m = lattice_model(gas)
    φ = product_minimum(m).φ
    ψ = product_state(φ)
    env, = environment(ψ; χ = 1)
    obs = measure(m, ψ, env)
    a = m.a
    α = dot(φ, a * φ)
    @test obs.energy ≈ product_minimum(m).e atol = 1e-10
    @test obs.density ≈ dot(φ, a' * a * φ) atol = 1e-13
    @test obs.amplitude ≈ α atol = 1e-13
    @test obs.pair ≈ dot(φ, a * a * φ) atol = 1e-13
    @test obs.G ≈ fill(α^2, 4) atol = 1e-13
    @test obs.F ≈ fill(α^2, 4) atol = 1e-13
    @test obs.imbalance <= 1e-13
    Δ = lattice_spacing(gas)
    phys = measure(gas, ψ, env)
    @test phys.Ω_A == obs.energy
    @test phys.n ≈ obs.density / Δ^2
    @test phys.n0 ≈ α^2 / Δ^2
end

@testset "random C4v D = 2: G and F from the strip, spectrum" begin
    m = bose_hubbard(; U = 2.0, μ = 0.5, d = 3)
    ψ = random_c4v_peps(3, 2, C4vSymmetry(2; twisted = false); rng = MersenneTwister(2))
    env, = environment(ψ; χ = 12)
    obs = measure(m, ψ, env; R = 3)
    a = m.a
    @test obs.G ≈ axial_correlators(a', a, ψ, env, 3) atol = 1e-13
    @test obs.F ≈ axial_correlators(a, a, ψ, env, 3) atol = 1e-13
    @test obs.density ≈ onsite_expectation(a' * a, ψ, env) atol = 1e-13
    @test obs.λ[1] ≈ 1
    @test 1 > obs.λ[2] >= obs.λ[3]
    @test obs.ξ ≈ only(correlation_length(ψ, env)[1]) rtol = 1e-8
    @test obs.ε ≈ 1 / obs.ξ
end

@testset "physical units of a correlated state" begin
    gas = PlaneGas(2; μ = 1.0, c = 2.0, d = 3)
    ψ = random_c4v_peps(3, 2, C4vSymmetry(2; twisted = false); rng = MersenneTwister(3))
    env, = environment(ψ; χ = 12)
    lat, phys = measure(lattice_model(gas), ψ, env), measure(gas, ψ, env)
    @test phys.Ω_A == lat.energy
    @test phys.n ≈ 16 * lat.density
    @test phys.n0 ≈ 16 * lat.amplitude^2
    @test phys.ξ ≈ lat.ξ / 4
    @test lat.imbalance <= 1e-10
end
