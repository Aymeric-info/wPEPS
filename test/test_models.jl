#lattice models as plain data, product states (exact oracles of the PEPS layer)
@testset "coefficients and conventions" begin
    gas = PlaneGas(2; μ = 1.0, c = 2.0, d = 4)
    m = lattice_model(gas)
    K = wMPS.K6
    @test localdim(m) == 4 && hop_range(m) == 4
    @test m.hop == 16.0^2 .* K[2:5]
    @test m.a == diagm(1 => sqrt.(1.0:3.0))
    @test m.onsite ≈ m.onsite' && isdiag(m.onsite)
    #E(n) = n(16ʳ 2K₀ - 4ʳ μ) + 16ʳ c n(n-1): normal ordered, nothing on the vacuum
    @test diag(m.onsite) ≈ [n * (256 * 2 * K[1] - 16) + 256 * 2.0 * n * (n - 1) for n in 0:3]
    #Σₛ Kₛ = 0: a uniform state feels no kinetic energy
    @test 2 * K[1] + 4 * sum(K[2:5]) ≈ 0 atol = 1e-13
    h = h2_model(3; μ = 1.0, d = 5)
    b = h.a
    @test h.onsite ≈ 64^2 * 2 * K[1] * b' * b + 64 * b' * b + 32 * (b^2 + (b')^2)
    @test h.hop == 64.0^2 .* K[2:5]
    bh = bose_hubbard(; t = 1.0, U = 4.0, μ = 0.5, d = 3)
    @test diag(bh.onsite) ≈ [0, -0.5, 4 - 1] && bh.hop == [-1.0]
    @test_throws ArgumentError bose_hubbard(; U = Inf, μ = 0.0, d = 3)
    @test_throws ArgumentError lattice_model(PlaneGas(2; μ = 1.0, c = 2.0, regulator = :galerkin))
end

@testset "product states" begin
    #coherent state: normalised, ⟨a⟩ = α when the truncation is negligible
    φ = coherent_state(0.3, 12)
    @test norm(φ) ≈ 1
    @test dot(φ, diagm(1 => sqrt.(1.0:11.0)) * φ) ≈ 0.3 rtol = 1e-12
    #D = 1 gives Gross-Pitaevskii exactly: Ω/A = -μ²/4c at α = √(μΔ²/2c), for any r and c
    for (r, c) in ((1, 1.2), (2, 3.3), (3, 9.3))
        gas = PlaneGas(r; μ = 1.0, c, d = 14)
        gp = gross_pitaevskii(gas)
        @test product_energy(lattice_model(gas), coherent_state(gp.α, 14)) ≈ gp.Ω rtol = 1e-12
    end
    m = lattice_model(PlaneGas(2; μ = 1.0, c = 2.0, d = 4))
    ψ = randn(4)
    @test product_energy(m, ψ) ≈ product_energy(m, -3 * ψ)
    #the best product state also squeezes each site: below GP by a fraction c/2K₀ at small c
    #(derived at leading order: gain (Uβ²)²/A against Uβ⁴ with U/A = c/2K₀)
    for c in (0.1, 1.0)
        gas = PlaneGas(2; μ = 1.0, c, d = 12)
        best = product_minimum(lattice_model(gas))
        gp = gross_pitaevskii(gas)
        @test best.e <= product_energy(lattice_model(gas), coherent_state(gp.α, 12))
        @test (best.e / gp.Ω - 1) / (c / (2 * wMPS.K6[1])) ≈ 1 atol = 0.02
        @test best.e ≈ product_energy(lattice_model(gas), best.φ)
    end
    #brute force on the sphere at d = 3: a grid search zoomed in three times around its best point
    m3 = lattice_model(PlaneGas(1; μ = 1.0, c = 2.0, d = 3))
    E(θ, ϕ) = product_energy(m3, [cos(θ), sin(θ) * cos(ϕ), sin(θ) * sin(ϕ)])
    θ0, ϕ0, hθ, hϕ = π / 2, π, π / 2, π
    for _ in 1:4
        grid = [(θ, ϕ) for θ in range(θ0 - hθ, θ0 + hθ; length = 201), ϕ in range(ϕ0 - hϕ, ϕ0 + hϕ; length = 201)]
        θ0, ϕ0 = grid[argmin([E(x...) for x in grid])]
        hθ, hϕ = hθ / 20, hϕ / 20
    end
    best = product_minimum(m3)
    @test best.e <= E(θ0, ϕ0) + 1e-12
    @test E(θ0, ϕ0) - best.e < 1e-9
    #the lattice model is even under a → -a: the returned state has ⟨a⟩ ≥ 0
    @test dot(best.φ, m3.a * best.φ) >= 0
    #hard-core bosons: E(x) = -μx - 4t x(1-x), minimum -(4t + μ)²/16t for |μ| < 4t
    for μ in (-1.0, 0.0, 1.0, 3.0)
        @test product_minimum(bose_hubbard(; t = 1.0, U = Inf, μ, d = 2)).e ≈ -(4 + μ)^2 / 16 atol = 1e-12
    end
    #H2: a product state is an upper bound of the exact Gaussian energy
    @test lattice_fluctuation(2; μ = 1.0) < product_minimum(h2_model(2; μ = 1.0, d = 6)).e < 0
    #with ⟨b⟩ = 0 (a displacement β costs 4ʳ 2μβ²) the best product state of H2 is the single-site
    #Gaussian ground state of 4ʳ[(e₀ + μ)b⁺b + (μ/2)(bb + b⁺b⁺)], e₀ = 2K₀4ʳ: energy
    #(4ʳ/2)[√(e₀(e₀ + 2μ)) - e₀ - μ]. d = 24 truncates nothing visible; the round-off of eigenvalues
    #of size 16ʳ d sets the tolerance. The state is exactly even
    for r in 1:3, μ in (1.0, 2.5)
        m = h2_model(r; μ, d = 24)
        best = product_minimum(m)
        e0 = 2 * wMPS.K6[1] * 4.0^r
        @test best.e ≈ 4.0^r / 2 * (sqrt(e0 * (e0 + 2μ)) - e0 - μ) rtol = 1e-10
        @test all(iszero, best.φ[2:2:end]) && dot(best.φ, m.a * best.φ) == 0
    end
end
