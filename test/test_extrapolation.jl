#Least-squares extrapolations on synthetic data with known intercepts

@testset "energy: e∞ + α/ξ³" begin
    ξ = [1.3, 2.1, 3.4, 5.0, 8.4]
    f = extrapolate_energy(ξ, -0.095188 .+ 0.019 ./ ξ .^ 3)
    @test f.intercept ≈ -0.095188 atol = 1e-13
    @test f.slope ≈ 0.019 atol = 1e-12
    @test f.residual < 1e-14
    noise = [1, -1, 1, -1, 1] .* 1e-6
    g = extrapolate_energy(ξ, -0.095188 .+ 0.019 ./ ξ .^ 3 .+ noise)
    @test abs(g.intercept + 0.095188) < 1e-5
    @test g.residual ≈ norm(noise - [ones(5) ξ .^ -3] * ([ones(5) ξ .^ -3] \ noise)) / sqrt(5)
end

@testset "condensate: n₀∞ + β/ξ" begin
    ξ = [1.5, 2.5, 4.0, 7.0]
    f = extrapolate_condensate(ξ, 0.191 .+ 0.05 ./ ξ)
    @test f.intercept ≈ 0.191 atol = 1e-13
    @test f.slope ≈ 0.05 atol = 1e-12
    @test_throws ArgumentError extrapolate_condensate([2.0], [0.2])
end

@testset "Rams–Czarnik–Cincio: 1/ξ = 1/ξ∞ + k δ" begin
    δ = [0.9, 0.6, 0.4, 0.25]
    f = extrapolate_correlation_length(1 / 12 .+ 0.3 .* δ, δ)
    @test f.ξ ≈ 12 rtol = 1e-12
    @test f.slope ≈ 0.3 atol = 1e-12
    @test extrapolate_correlation_length(0.3 .* δ, δ).ξ == Inf || extrapolate_correlation_length(0.3 .* δ, δ).ξ > 1e10
end
