using wPEPS
using Test, Random, LinearAlgebra
using TensorKit, PEPSKit
import wMPS, wMixedBasisMPS

const WP = wPEPS

Random.seed!(1234)

@testset "wPEPS" begin
    @testset "two-body calculator" begin include("test_twobody.jl") end
    @testset "parameters" begin include("test_params.jl") end
    @testset "references" begin include("test_reference.jl") end
    @testset "lattice models" begin include("test_models.jl") end
    @testset "exact diagonalisation" begin include("test_ed.jl") end
    @testset "states" begin include("test_states.jl") end
    @testset "contractions" begin include("test_contractions.jl") end
    @testset "ground state" begin include("test_groundstate.jl") end
    @testset "observables" begin include("test_observables.jl") end
    @testset "extrapolation" begin include("test_extrapolation.jl") end
end
