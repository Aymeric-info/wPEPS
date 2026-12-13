#step É0 of the design note: two-body calculator on the plane, against twobody_2d.py and Mora-Castin
#printed values of the notes are tested to half a unit of their last digit (plus 1e-9 of quadrature)
printed(x, ref, digits) = abs(x - ref) <= 0.5 * 10.0^(-digits) + 1e-9

@testset "square lattice, parabolic dispersion: Mora-Castin" begin
    Cpar = log(π) + WP.EULER_GAMMA - 2 * WP.CATALAN / π
    @test Cpar ≈ 1.1388237427 atol = 1e-10
    @test exp(-Cpar) ≈ 0.3201954 atol = 1e-7                       # K2
    #direct finite-κ quadrature: C_κ - C = 0.0415 κ² for this lattice, 4e-12 at κ = 1e-5
    @test lattice_constant(1.0; wavelet = :parabolic, κ = 1e-5) ≈ Cpar atol = 1e-9
    @test lattice_constant(7.0; wavelet = :parabolic, κ = 1e-5) ≈ Cpar atol = 1e-9
    #the κ = 0 path is exact here (ε - q² = 0)
    @test lattice_constant(1.0; wavelet = :parabolic) ≈ Cpar atol = 1e-12
end

@testset "D6 ⊗ D6: L_ε, local regulator, pole" begin
    _, Lε = WP.zero_energy_propagator(:D6, 0)
    @test printed(Lε, 1.7883438884, 10)
    Cloc = lattice_constant(1.0)
    @test printed(Cloc, 0.778240, 6)
    @test Cloc == lattice_constant(37.0)                               # c-independent
    @test Cloc ≈ Lε / 2 - log(2) + WP.EULER_GAMMA atol = 1e-14
    #two quadratures of L_ε agree (twobody_2d.py: 8.9e-16 between 96² and 160² nodes)
    @test WP.zero_energy_propagator(:D6, 0; n = 40)[2] ≈ Lε atol = 1e-13
    @test printed(exp(-Cloc), 0.4592, 4)                               # a_max/Δ
    #direct finite-κ check of the extraction (twobody_2d.py: 0.7782407 at κ = 1e-3)
    @test printed(lattice_constant(1.0; κ = 1e-3), 0.7782407, 7)
    @test printed((lattice_constant(1.0; κ = 0.01) - Cloc) / 0.01^2, 0.2729, 4)   # ρ' of the note: 0.273
    @test printed(lattice_constant(1.0; wavelet = :D8), 0.974129, 6)
end

@testset "D6 ⊗ D6: Galerkin C(c)" begin
    cs = (0.5, 1, 2, 4, 8, 16, 64, 256, Inf)
    ref = (0.771010, 0.763978, 0.750472, 0.725501, 0.682398, 0.616073, 0.438420, 0.293455, -0.448707)
    for (c, C) in zip(cs, ref)
        @test printed(lattice_constant(c; regulator = :galerkin), C, 6)
    end
    #c → 0: C → C_loc linearly (twobody_2d.py: 0.77822577 and 0.77809384 at c = 1e-3, 1e-2)
    @test printed(lattice_constant(1e-3; regulator = :galerkin), 0.77822577, 8)
    @test printed(lattice_constant(1e-2; regulator = :galerkin), 0.77809384, 8)
    @test printed(exp(-lattice_constant(Inf; regulator = :galerkin)), 1.56629, 5)
    @test printed(lattice_constant(16.0; regulator = :galerkin, wavelet = :D8), 0.893818, 6)
    #direct finite-κ quadrature without Sherman-Morrison, converging as κ² to the extraction
    @test printed(lattice_constant(1.0; regulator = :galerkin, κ = 0.1), 0.766702, 6)
    @test printed(lattice_constant(1.0; regulator = :galerkin, κ = 0.01), 0.764006, 6)
    @test printed(lattice_constant(1.0; regulator = :galerkin, κ = 1e-3), 0.763978, 6)
    @test printed(lattice_constant(4.0; regulator = :galerkin, κ = 0.1), 0.728377, 6)
    @test printed(lattice_constant(Inf; regulator = :galerkin, κ = 0.1), -0.434204, 6)
end

@testset "exact image of the contact matrix (D8: rank 6, smallest eigenvalue 3.2e-13)" begin
    for (wavelet, w, rank) in ((:D6, 4, 4), (:D8, 6, 6))
        S = WP.contact_matrix(WP.overlaps(wavelet))
        P = WP.contact_image(w)
        @test size(P) == (2w + 1, rank) && P' * P ≈ I
        @test S ≈ P * (P' * S * P) * P' atol = 2e-13                    # S vanishes off the image
        @test all(eigvals(Symmetric(P' * S * P)) .> 0)
    end
    @test eigmin(Symmetric(WP.contact_image(6)' * WP.contact_matrix(WP.overlaps(:D8)) * WP.contact_image(6))) ≈ 3.16e-13 rtol = 0.01
    #C(∞) of D8 needs the sixth direction: twobody_2d.py, which cuts it at 1e-12 max(S), prints
    #-0.646436. Independent route: the direct finite-κ path (no Sherman-Morrison), extrapolated in κ²
    #(Richardson on κ = 0.01, 0.005), gives -0.824819, as the reviewer's script d8_cinf.py
    CD8 = lattice_constant(Inf; regulator = :galerkin, wavelet = :D8)
    @test printed(CD8, -0.824819, 6)
    Cκ = [lattice_constant(Inf; regulator = :galerkin, wavelet = :D8, κ) for κ in (0.01, 0.005)]
    @test (4 * Cκ[2] - Cκ[1]) / 3 ≈ CD8 atol = 2e-6
    #the same extrapolation reproduces the D6 value
    Cκ6 = [lattice_constant(Inf; regulator = :galerkin, κ) for κ in (0.01, 0.005)]
    @test (4 * Cκ6[2] - Cκ6[1]) / 3 ≈ lattice_constant(Inf; regulator = :galerkin) atol = 2e-6
end

@testset "scattering length at given c" begin
    cs = (8, 16, 32, 64, 256, 1e3, 1e4, 1e8)
    full = (0.230, 0.365, 0.484, 0.585, 0.728, 0.817, 0.943, 1.305)
    loc = (0.209, 0.310, 0.377, 0.416, 0.448, 0.456, 0.4589, 0.4592)
    for (c, f, l) in zip(cs, full, loc)
        @test printed(lattice_scattering_length(c; regulator = :galerkin), f, 3)
        @test printed(lattice_scattering_length(c), l, c >= 1e4 ? 4 : 3)
    end
    #round trip a → c → a, on both sides of the pole of t̂ for Galerkin (a = 0.459 Δ)
    for a in (1e-3, 0.1, 0.3, 0.45), regulator in (:local, :galerkin)
        c = plane_coupling(a; r = 0, regulator)
        @test lattice_scattering_length(c; regulator) ≈ a rtol = 1e-10
    end
    for a in (0.6, 1.2)
        c = plane_coupling(a; r = 0, regulator = :galerkin)
        @test lattice_scattering_length(c; regulator = :galerkin) ≈ a rtol = 1e-10
    end
    @test_throws ArgumentError plane_coupling(0.46; r = 0)
    @test_throws ArgumentError plane_coupling(1.6; r = 0, regulator = :galerkin)
    #physical units: a and κ scale with Δ
    @test plane_coupling(0.02; r = 2, regulator = :galerkin, κ = 0.4) ≈ plane_coupling(0.08; r = 0, regulator = :galerkin, κ = 0.1)
end

@testset "bare couplings of the targets (design note, 3 decimals)" begin
    #a/ξ from the (na², n/μ) of the table, with μ = 1: a/ξ = √(na²/(n/μ))
    targets = ((1e-6, 0.529), (1e-5, 0.432), (1e-4, 0.333), (1e-3, 0.235))
    @test [round(sqrt(na2 / nμ); sigdigits = 4) for (na2, nμ) in targets] == [0.001375, 0.004811, 0.01733, 0.06523]
    full = ((1.224, 1.414, 1.673), (1.616, 1.964, 2.500), (2.401, 3.248, 4.980), (4.760, 9.326, 40.955))
    loc = ((1.228, 1.420, 1.684), (1.625, 1.981, 2.534), (2.432, 3.323, 5.246), (4.993, 11.116, nothing))
    for (k, (na2, nμ)) in enumerate(targets), r in 1:3
        a = sqrt(na2 / nμ)
        @test printed(plane_coupling(a; r, regulator = :galerkin), full[k][r], 3)
        if isnothing(loc[k][r])
            #the inaccessible point: na² = 1e-3 at Δ = ξ/8, a = 0.522 Δ > 0.459 Δ
            @test a / 2.0^-r > exp(-lattice_constant(1.0))
            @test_throws ArgumentError plane_coupling(a; r)
        else
            @test printed(plane_coupling(a; r), loc[k][r], 3)
        end
    end
end
