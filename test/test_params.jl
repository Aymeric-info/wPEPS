#PlaneGas: calibration, window, filling
@testset "calibrated and fixed-coupling gas" begin
    a = sqrt(1e-4 / 0.333)
    gas = PlaneGas(2; μ = 1.0, a)
    @test gas.c == plane_coupling(a; r = 2)
    @test (gas.r, gas.d, gas.wavelet, gas.regulator, gas.κ) == (2, 4, :D6, :local, 0.0)
    @test lattice_spacing(gas) == 0.25
    @test lattice_scattering_length(gas.c) * lattice_spacing(gas) ≈ a rtol = 1e-10
    #recalibration moves c and keeps a; it is idempotent
    g3 = recalibrate(gas, 3)
    @test g3.a == a && g3.c == plane_coupling(a; r = 3) && g3.c > gas.c
    @test recalibrate(g3, 2).c == gas.c
    gk = PlaneGas(2; μ = 1.0, a, regulator = :galerkin, κ = 1.0)
    @test gk.c == plane_coupling(a; r = 2, regulator = :galerkin, κ = 1.0)
    fixed = PlaneGas(2; μ = 1.0, c = 2.0)
    @test isnan(fixed.a) && recalibrate(fixed, 3).c == 2.0
    @test_throws ArgumentError PlaneGas(2; μ = 1.0)
    @test_throws ArgumentError PlaneGas(2; μ = 1.0, a, c = 1.0)
    @test_throws ArgumentError PlaneGas(2; μ = 1.0, c = -1.0)
    @test_throws ArgumentError PlaneGas(2; μ = 1.0, a = 0.1, regulator = :gaussian)
    #beyond the pole: na² = 1e-3 at ξ/8 with the local regulator
    @test_throws ArgumentError PlaneGas(3; μ = 1.0, a = sqrt(1e-3 / 0.235))
end

@testset "filling and window" begin
    a = sqrt(1e-6 / 0.529)
    #nΔ² = (n/μ)(Δ/ξ)²: 0.132, 0.033, 0.0083 at na² = 1e-6 (design note), n from Mora-Castin
    @test [round(filling(PlaneGas(r; μ = 1.0, a)); sigdigits = 2) for r in 1:3] ≈ [0.13, 0.033, 0.0083]
    #at fixed c: the Bogoliubov density, μ/2c plus the fluctuation part -∂e_fl/∂μ (0.171 μ at ξ/4)
    fixed = PlaneGas(2; μ = 1.0, c = 3.0)
    @test filling(fixed) == bogoliubov(fixed).n / 16
    @test filling(fixed) * 16 - 1 / 6 ≈ 0.171 atol = 1e-3
    @test filling(PlaneGas(2; μ = -1.0, c = 3.0)) == 0
    @test_throws ArgumentError WP.poisson_tail(-0.1, 3)
    #Poisson tail against the direct sum 1 - Σ_{k<d} at a filling where the latter is accurate
    λ = 0.7
    @test WP.poisson_tail(λ, 3) ≈ 1 - exp(-λ) * (1 + λ + λ^2 / 2) rtol = 1e-12
    #P(N ≥ 3) = e^{-λ}λ³/6 (1 + λ/4 + λ²/20 + …) = 5.89e-6 at ξ/4 (λ = 0.03309): d = 3 passes the
    #1e-4 threshold, d = 2 does not
    @test WP.poisson_tail(filling(PlaneGas(2; μ = 1.0, a)), 3) ≈ 5.89e-6 rtol = 0.005
    @test_logs PlaneGas(2; μ = 1.0, a, d = 3)
    @test_logs (:warn, r"Fock cutoff") PlaneGas(2; μ = 1.0, a, d = 2)
    #weak-coupling bench c = 0.1 (n/μ = 5): d ≈ 5-6 at ξ/4
    @test_logs (:warn, r"Fock cutoff") PlaneGas(2; μ = 1.0, c = 0.1, d = 4)
    @test_logs PlaneGas(2; μ = 1.0, c = 0.1, d = 6)
    #ξ/2 is a legitimate resolution, ξ coarser warns
    @test_logs PlaneGas(1; μ = 1.0, a, d = 5)
    @test_logs (:warn, r"coarser than ξ/2") match_mode = :any PlaneGas(0; μ = 1.0, a, d = 8)
    #a > 0.3Δ, c > 10 and κΔ > 0.5 warn: na² = 1e-3 at ξ/4 (local c = 11.1) and ξ/8 (Galerkin c = 41,
    #a = 0.52Δ); a calibrated beyond 0.3Δ with c = 9.3e8 at ξ/2
    a3 = sqrt(1e-3 / 0.235)
    @test_logs (:warn, r"strongly coupled") PlaneGas(2; μ = 1.0, a = a3)
    @test_logs PlaneGas(2; μ = 1.0, a = a3, regulator = :galerkin)                  # c = 9.33
    @test_logs (:warn, r"0.3 Δ") (:warn, r"strongly coupled") PlaneGas(3; μ = 1.0, a = a3, regulator = :galerkin)
    @test_logs (:warn, r"0.3 Δ") (:warn, r"strongly coupled") PlaneGas(1; μ = 1.0, a = 0.7, regulator = :galerkin)
    @test_logs (:warn, r"strongly coupled") PlaneGas(2; μ = 1.0, c = 12.0)
    @test_logs (:warn, r"κΔ") PlaneGas(2; μ = 1.0, a, κ = 2.5)
    @test_logs PlaneGas(2; μ = 1.0, a, κ = 1.0)
    #the lattice model needs scaling functions
    @test_throws ArgumentError PlaneGas(2; μ = 1.0, c = 1.0, wavelet = :parabolic)
end
