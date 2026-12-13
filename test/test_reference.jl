#references without tensor network: e_fl, the exact Gaussian state of H2, GP + Bogoliubov, the
#infrared penalty. Printed values of the notes are tested to half a unit of their last digit
near(x, ref, digits; extra = 1e-12) = abs(x - ref) <= 0.5 * 10.0^(-digits) + extra

#independent method of plane_local.py: trapezoidal sum on an N×N grid without the zero mode, whose
#P ≈ A/|θ| singularity is restored with the Epstein zeta constant Σ'1/|n| = 4ζ(½)β(½) of Z²
function h2_lattice_sum(r, R; μ = 1.0, N = 512)
    Δ = 2.0^-r
    θ = 2π .* (0:(N - 1)) ./ N
    ε = WP.dispersion.(θ)
    Z = 4 * (-1.4603545088095868) * 0.6676914571896091
    A, h = sqrt(2μ) * Δ / 2, 2π / N
    X, P = 0.0, 0.0
    for i in 1:N, j in 1:N
        (i, j) == (1, 1) && continue
        e = (ε[i] + ε[j]) / Δ^2
        X += sqrt(e / (e + 2μ)) / 2 * cos(θ[i] * R)
        P += sqrt((e + 2μ) / e) / 2 * cos(θ[i] * R)
    end
    X, P = X / N^2, P / N^2 - A * h * Z / (2π)^2
    return (; G = (X + P) / 2 - (R == 0) / 2, F = (X - P) / 2)
end

@testset "Bogoliubov fluctuation energy of the D6 ⊗ D6 lattice" begin
    efl = [lattice_fluctuation(r; μ = 1.0) for r in 1:5]
    for (r, ref) in zip(1:4, (-0.069069, -0.095188, -0.122322, -0.149780))   # h2_energy.out.txt
        @test near(efl[r], ref, 6)
    end
    #halving Δ adds -μ² ln2/8π in the limit (design note §2)
    inc = diff(efl)
    for (k, ref) in enumerate((-0.02612, -0.02713, -0.02746, -0.02755))
        @test near(inc[k], ref, 5)
    end
    @test all(diff(abs.(inc .+ log(2) / 8π)) .< 0) && abs(inc[end] + log(2) / 8π) < 4e-5
    #exponential convergence of the graded polar rule: a finer rule changes nothing
    for r in (1, 3)
        Δ = 2.0^-r
        fine = WP.zone_mean((e, _, _) -> -1 / (2 * (sqrt(e * (e + 2)) + e + 1)), Δ, sqrt(2) * Δ; nθ = 160, nr = 40) / Δ^2
        @test fine ≈ efl[r] atol = 1e-12
    end
    #homogeneity: e_fl(μ, Δ) = μ² f(μΔ²)
    @test lattice_fluctuation(3; μ = 4.0) ≈ 16 * lattice_fluctuation(2; μ = 1.0) rtol = 1e-11
end

@testset "H2: exact Gaussian ground state" begin
    #design note, table of the H2 bench
    nb = (9.485e-3, 2.451e-3, 6.192e-4)
    pair = (-3.948e-2, -1.314e-2, -4.133e-3)
    e = (-0.069069, -0.095188, -0.122322)
    G1 = (8.91e-3, 2.39e-3, 6.14e-4); G4 = (5.61e-3, 1.94e-3, 5.65e-4); G16 = (1.74e-3, 8.32e-4, 3.51e-4)
    F1 = (-2.55e-2, -9.43e-3, -3.18e-3)
    #plane_local_out.txt (FFT N = 2048 with the zero-mode correction, converged to about 1e-8)
    G1f = (8.9060e-03, 2.3914e-03, 6.1390e-04); G4f = (5.6101e-03, 1.9355e-03, 5.6455e-04)
    G16f = (1.7370e-03, 8.3174e-04, 3.5130e-04); F1f = (-2.5498e-02, -9.4265e-03, -3.1824e-03)
    for r in 1:3
        h = h2_reference(r; μ = 1.0, R = 0:16)
        @test h.e == lattice_fluctuation(r; μ = 1.0)
        @test near(h.e, e[r], 6)
        sig(x, n) = n - 1 - floor(Int, log10(abs(x)))      # last decimal of n significant digits
        @test near(h.nb, nb[r], sig(nb[r], 4))
        @test near(h.pair, pair[r], sig(pair[r], 4))
        @test h.G[1] ≈ h.nb && h.F[1] ≈ h.pair
        for (j, ref, reff) in ((2, G1, G1f), (5, G4, G4f), (17, G16, G16f))
            @test near(h.G[j], ref[r], sig(ref[r], 3))
            @test near(h.G[j], reff[r], sig(reff[r], 5); extra = 2e-8)
        end
        @test near(h.F[2], F1[r], sig(F1[r], 3))
        @test near(h.F[2], F1f[r], sig(F1f[r], 5); extra = 2e-8)
        #|⟨bb⟩| > ⟨b⁺b⟩: the local state is squeezed
        @test abs(h.pair) > h.nb
    end
    #independent method: trapezoidal sum with the Epstein correction of the Goldstone mode. Its
    #error is O(h³) after the correction (plane_local.py: 1e-8 at N = 512)
    h = h2_reference(2; μ = 1.0, R = [0, 1])
    for (k, R) in enumerate((0, 1))
        s = h2_lattice_sum(2, R)
        @test s.G ≈ h.G[k] atol = 3e-8
        @test s.F ≈ h.F[k] atol = 3e-8
    end
    #Goldstone tail: R G(R) → A = (√2/8π) Δ/ξ with corrections O((ξ/RΔ)²), from the next term of
    #P(q) ∝ |q|⁻¹(1 + e/4μ). plane_local.py prints G(100) = 1.4054e-4 at ξ/4, off by 3.5e-8: our
    #value 1.40505e-4 is unchanged to 1e-17 by doubling the rule, the FFT grid (N = 2048) is not
    far = h2_reference(2; μ = 1.0, R = [100, 200])
    A = sqrt(2) / 8π * 0.25
    @test abs(far.G[1] - 1.4054e-4) < 5e-8
    @test (A - 100 * far.G[1]) / (A - 200 * far.G[2]) ≈ 4 rtol = 0.01
    @test 200 * far.G[2] ≈ A rtol = 5e-4
end

@testset "mean field and Bogoliubov against Mora-Castin" begin
    targets = ((1e-6, 0.529, -0.2745), (1e-5, 0.432, -0.2256), (1e-4, 0.333, -0.1761), (1e-3, 0.235, -0.1265))
    #gpb.out.txt: -1/4c + e_fl with the Galerkin couplings rounded to 3 decimals, hence 2e-4
    gpb = ((-0.2733, -0.2720, -0.2718), (-0.2238, -0.2225, -0.2223), (-0.1732, -0.1722, -0.1725), (-0.1216, -0.1220, -0.1284))
    for (k, (na2, nμ, Ω)) in enumerate(targets)
        a = sqrt(na2 / nμ)
        @test near(mora_castin(1.0, a).Ω, Ω, 4)
        @test near(mora_castin(1.0, a).n, nμ, 3)
        for r in 1:3
            gas = PlaneGas(r; μ = 1.0, a, regulator = :galerkin, d = 6)
            b = bogoliubov(gas)
            @test abs(b.Ω - gpb[k][r]) < 2e-4
            @test abs(b.Ω / Ω - 1) < 0.04                      # the 1-4 % beyond Bogoliubov
        end
    end
    #n = -∂(Ω/A)/∂μ at fixed c, analytic against a finite difference
    gas = PlaneGas(2; μ = 1.0, c = 3.0)
    Ω(μ) = -μ^2 / 12 + lattice_fluctuation(2; μ)
    @test bogoliubov(gas).n ≈ -(Ω(1 + 1e-4) - Ω(1 - 1e-4)) / 2e-4 rtol = 1e-7
    gp = gross_pitaevskii(gas)
    @test gp.Ω == -1 / 12 && gp.n == 1 / 6 && gp.α^2 ≈ 1 / 96                 # μΔ²/2c
    @test filling(gas) > gp.α^2                                    # + fluctuation density
end

@testset "infrared penalty of a finite correlation length" begin
    #ir_gap_energy.out.txt (scipy quad, 4 digits)
    for (ξD, ref) in ((1, 6.306e-3), (2, 1.356e-3), (3, 4.833e-4), (5, 1.209e-4), (10, 1.685e-5), (20, 2.223e-6))
        @test abs(infrared_penalty(ξD; μ = 1.0) / ref - 1) < 0.5e-3 / 1.2
    end
    #derived limit μ²(ξ/ξD)³/(12√2π) = 0.018757, approached as 1/ξD
    @test 1 / (12 * sqrt(2) * π) ≈ 0.0187566 atol = 1e-7
    @test infrared_penalty(1000; μ = 1.0) * 1000^3 ≈ 1 / (12 * sqrt(2) * π) rtol = 2e-3
    #the same excess on the lattice (2D zone integral), converging to the continuum as Δ → 0
    gap(r, m) = gapped_h2_energy(r, m; μ = 1.0) - lattice_fluctuation(r; μ = 1.0)
    @test gap(5, 1.0) ≈ infrared_penalty(1.0; μ = 1.0) rtol = 1e-5
    @test abs(gap(5, 1.0) - infrared_penalty(1.0; μ = 1.0)) < abs(gap(3, 1.0) - infrared_penalty(1.0; μ = 1.0))
    #at ξD = 50 ir_gap_energy.out.txt prints 1.486e-7: its quadrature misses 1 %; the lattice agrees with ours
    @test gap(4, 1 / 50) ≈ infrared_penalty(50; μ = 1.0) rtol = 1e-4
    @test infrared_penalty(50; μ = 1.0) ≈ 1.469e-7 rtol = 1e-3
end
