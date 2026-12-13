#step É1 of the design note: exact diagonalisation on small tori, N = 1 and N = 2
@testset "symbol of the kinetic matrix" begin
    @test abs(WP.dispersion(0.1) / 0.01 - 1.0000146) < 5e-8
    @test WP.dispersion(π) ≈ 1472 / 105 atol = 1e-13                     # -4(K₁ + K₃) = 14.019
end

@testset "N = 1: the band 4ʳ[ε(qₓΔ) + ε(q_yΔ)]/Δ² - 4ʳμ" begin
    for (r, L) in ((1, 10), (2, 7))
        m = lattice_model(PlaneGas(r; μ = 1.0, c = 2.0, d = 3))
        levels = torus_levels(m, L, 1; nev = L^2)
        band = sort(vec([16.0^r * (WP.dispersion(2π * i / L) + WP.dispersion(2π * j / L)) - 4.0^r
                         for i in 0:(L - 1), j in 0:(L - 1)]))
        @test levels ≈ band rtol = 1e-12 atol = 1e-9
    end
    m = lattice_model(PlaneGas(2; μ = 1.0, c = 2.0, d = 3))
    @test maximum(torus_levels(m, 10, 1; nev = 100)) ≈ 256 * 2 * 1472 / 105 - 16 rtol = 1e-13
    @test_throws ArgumentError torus_levels(h2_model(2; μ = 1.0), 9, 1)
end

@testset "N = 2: secular equation of the same discrete sum" begin
    #dense (L = 6: 666 states) and Lanczos (L = 9: 3321, L = 10: 5050); L ≥ 9: range-4 hops do not alias
    for (r, c, L) in ((2, 2.0, 6), (2, 2.0, 9), (1, 8.0, 9), (2, 2.0, 10))
        m = lattice_model(PlaneGas(r; μ = 1.0, c, d = 3))
        @test abs(torus_levels(m, L, 2)[1] - torus_pair_energy(m, L)) <= 1e-8
    end
    #the total momentum P = 0 holds the ground state
    m = lattice_model(PlaneGas(2; μ = 1.0, c = 2.0, d = 3))
    @test all(torus_pair_energy(m, 9; P) > torus_pair_energy(m, 9) for P in ((1, 0), (2, 3)))
    #Bose-Hubbard, finite U and hard-core (W = ∞, d = 2)
    for model in (bose_hubbard(; U = 4.0, μ = 0.3, d = 3), bose_hubbard(; U = Inf, μ = 0.0, d = 2))
        @test abs(torus_levels(model, 6, 2)[1] - torus_pair_energy(model, 6)) <= 1e-8
    end
    #every sector: its lowest level is an eigenvalue of the full spectrum (5×5, 325 states, dense),
    #including P = (1, 1), where Ω(0, 0) = Ω(1, 0) carries a level without double occupancy below the
    #root of the secular equation (-4.8573399746): -2 - 2cos(2π/5) - 2(1 + cos(2π/5)) = -3 - √5
    for model in (bose_hubbard(; U = 4.0, μ = 0.0, d = 3), bose_hubbard(; U = Inf, μ = 0.0, d = 2))
        spectrum = torus_levels(model, 5, 2; nev = 325)
        sectors = [torus_pair_energy(model, 5; P = (i, j)) for i in 0:4, j in 0:4]
        @test all(minimum(abs, spectrum .- e) < 1e-10 for e in sectors)
        @test minimum(sectors) ≈ spectrum[1] atol = 1e-10
    end
    @test torus_pair_energy(bose_hubbard(; U = 4.0, μ = 0.0, d = 3), 5; P = (1, 1)) ≈ -3 - sqrt(5) atol = 1e-12
    #beyond the dense limit Lanczos gives the ground level only: it would miss degenerate copies
    @test_throws ArgumentError torus_levels(bose_hubbard(; U = 4.0, μ = 0.0, d = 3), 9, 2; nev = 6)
    @test_throws ArgumentError torus_pair_energy(AxialModel(diagm([0.0, 0.0, 1.0]), [-1.0], 2 * diagm(1 => [1.0, sqrt(2)])), 5)
end

@testset "the torus pair level gives the calibrated scattering length" begin
    #two bosons of the D6 lattice (Δ = 1, μ = 0, on-site c) on the L×L torus: the level of the
    #secular equation is converted to a scattering length by the zero-range quantisation on a torus
    #of side L, E = 2k²,
    #   ln(a)/2π = -1/(L²k²) + (1/L²)Σ'_q [1/(q² - k²) - 1/q²] + ln L/2π + c_T,
    #with c_T = -ln(2π η(i)²)/2π the regular part of the torus Green function (η(i) = Γ(¼)/2π^¾,
    #reviewer's torus_check.py), and must tend to the two-body calibration a = exp(-2π/c - C_loc) as
    #1/L². The q sum is cut at |n| ≤ 1500 with the tail of its square shell
    ηi = 0.76822542232605665900
    cT = -log(2π * ηi^2) / 2π
    function torus_scattering_length(E, L; nmax = 1500)
        k2, h = E / 2, (2π / L)^2
        s = 0.0
        for i in (-nmax):nmax, j in (-nmax):nmax
            (i, j) == (0, 0) && continue
            q2 = h * (i^2 + j^2)
            s += k2 / (q2 * (q2 - k2))
        end
        s = s / L^2 + k2 * (π / 2 + 1) / (4π^2 * (2π * (nmax + 0.5) / L)^2)
        return exp(2π * (-1 / (L^2 * k2) + s + log(L) / 2π + cT))
    end
    for c in (0.5, 2.0, 8.0)
        m = lattice_model(PlaneGas(0; μ = 0.0, c, d = 3))
        dev = [log(torus_scattering_length(torus_pair_energy(m, L), L) / lattice_scattering_length(c)) for L in (128, 256)]
        @test abs(dev[2]) < 1e-5                                   # 1.5e-6 to 4.5e-6
        @test 3.5 < dev[1] / dev[2] < 5                            # O(1/L²)
    end
    #the test sees the factor W = 2c of the on-site term: the model at c/2 is off by -2π/c
    m = lattice_model(PlaneGas(0; μ = 0.0, c = 1.0, d = 3))
    @test log(torus_scattering_length(torus_pair_energy(m, 256), 256) / lattice_scattering_length(2.0)) ≈ -π atol = 1e-4
end

@testset "the zero-energy lattice sum carries L_ε" begin
    #(4π/L²) Σ_{q≠0} [1/E(q) - 1/|q|²], q ∈ (2π/L)Z² ∩ (-π, π]², tends to L_ε - L_par: a check of the
    #quadrature of L_ε by a lattice sum, not of the secular equation
    _, Lε = WP.zero_energy_propagator(:D6, 0)
    Lpar = 2 * log(2π) - 4 * WP.CATALAN / π
    function lattice_constant_sum(L)
        q = [2π * (k > L ÷ 2 ? k - L : k) / L for k in 0:(L - 1)]
        ε = WP.dispersion.(q)
        excess = WP.dispersion_excess.(q)
        total = 0.0
        for i in 1:L, j in 1:L
            (i, j) == (1, 1) && continue
            q2 = q[i]^2 + q[j]^2
            total -= (excess[i] + excess[j]) / ((ε[i] + ε[j]) * q2)
        end
        return 4π * total / L^2
    end
    #the error is O(1/L²) (1/q² has a kink at the zone edge): 1.7e-5 at L = 256, and the Richardson
    #extrapolation of L = 128, 256 removes it
    S128, S256 = lattice_constant_sum(128), lattice_constant_sum(256)
    @test abs(S256 - (Lε - Lpar)) < 2e-5
    @test (S128 - (Lε - Lpar)) / (S256 - (Lε - Lpar)) ≈ 4 rtol = 0.01
    @test (4 * S256 - S128) / 3 ≈ Lε - Lpar atol = 1e-7
end
