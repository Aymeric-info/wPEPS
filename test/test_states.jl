#C4v projector, parameter count, embeddings and the perturbative seed (cheap: no CTMRG)

rank_of_projector(d, D, σ) = rank(reduce(hcat, [vec(WP.c4v_project(reshape(Matrix(1.0I, d * D^4, d * D^4)[:, k], d, D, D, D, D), σ))
                                                for k in 1:(d * D^4)]))

@testset "c4v_dimension = rank of the symmetriser" begin
    for (d, D) in ((2, 1), (2, 2), (3, 2), (2, 3))
        for twisted in (false, true)
            @test rank_of_projector(d, D, C4vSymmetry(D; twisted).parity) == c4v_dimension(d, D)
        end
    end
    @test c4v_dimension(3, 6) == 693   #design note, table of the ansatz
end

@testset "projector: idempotent, PEPSKit's RotateReflect when untwisted" begin
    rng = MersenneTwister(7)
    B = randn(rng, 3, 3, 3, 3, 3)
    for twisted in (false, true)
        σ = C4vSymmetry(3; twisted).parity
        PB = WP.c4v_project(B, σ)
        @test norm(WP.c4v_project(PB, σ) - PB) <= 1e-14 * norm(PB)
        @test isc4v(InfinitePEPS(peps_tensor(PB)), C4vSymmetry(σ))
    end
    ψ = InfinitePEPS(peps_tensor(B))
    @test !isc4v(ψ, C4vSymmetry(3; twisted = false))
    ref = symmetrize!(InfinitePEPS(peps_tensor(B)), RotateReflect())
    @test norm(peps_array(symmetrize_c4v(ψ, C4vSymmetry(3; twisted = false))) - convert(Array, ref[1, 1])) <= 1e-14 * norm(B)
    @test C4vSymmetry(4).parity == [1, -1, 1, -1]
end

@testset "embeddings" begin
    φ = [0.6, 0.7, 0.3]
    ψ1 = product_state(φ)
    ψ3 = product_state(φ; D = 3)
    B3 = peps_array(ψ3)
    @test B3[:, 1, 1, 1, 1] ≈ φ / norm(φ)
    @test norm(B3) ≈ 1
    @test peps_array(expand_bonds(ψ1, 3)) == B3
    ψn = expand_bonds(ψ1, 3; noise = 0.1, rng = MersenneTwister(1))
    @test isc4v(ψn, C4vSymmetry(3))
    @test norm(peps_array(ψn) - B3) ≈ 0.1 rtol = 1e-12
end

@testset "perturbative seed" begin
    #hard-core bosons at μ = 0: φ = (1, 1)/√2, one excitation v = (1, −1)/√2 of energy 4 above φ in the
    #mean-field field h = −2(a + a⁺); ⟨v|a⁺|φ⟩ = −1/2, ⟨v|a|φ⟩ = 1/2, so c = −(−1)(2 · (−1/4))/(2 · 4) = −1/16
    hc = bose_hubbard(; U = Inf, μ = 0.0, d = 2)
    φ = product_minimum(hc).φ
    @test abs.(φ) ≈ [1, 1] / sqrt(2)
    ch = pair_channels(hc, φ)
    @test ch.λ ≈ [-1 / 16, 0] atol = 1e-14
    @test abs.(ch.x[:, 1]) ≈ [1, 1] / sqrt(2)
    ψ = perturbative_peps(hc, φ, 2)
    @test isc4v(ψ, C4vSymmetry(2))
    B = peps_array(ψ)
    @test B[:, 2, 1, 1, 1] ≈ -B[:, 1, 1, 2, 1] ≈ sqrt(1 / 16) * ch.x[:, 1]
    #the untwisted bond has no negative channel: the seed is the product state
    ψu = perturbative_peps(hc, φ, 2; sym = C4vSymmetry(2; twisted = false))
    @test peps_array(ψu) ≈ peps_array(product_state(φ; D = 2))
end
