using Test
using Chmy

@testset "fields on walls" begin
    d = StaggeredCentralDifference()
    grad, divg = Gradient(d), Divergence(d)
    @scalars h φ p @uniform(η)
    @vectors v tb @uniform(ρg)
    # a cell of the bottom wall in 3D, and the samples next to it
    wall = (1 // 2, 1 // 2, ↓)
    ghost = ((:, 1 // 2), (:, 1 // 2), (↓, -1 // 2))
    inner = ((:, 1 // 2), (:, 1 // 2), (↓, 1 // 2))

    @testset "index spaces" begin
        # derivatives take the axes of the wall, and fields, the identity and traces those of the domain; the identity
        # of the wall is `𝒫 ⋅ 𝒫'`
        @test tr(ℐ(2))[wall...] ==ᵤ Literal(3)
        @test tr(trace(ℐ(2)))[wall...] ==ᵤ Literal(3)
        @test tr(𝒫 ⋅ 𝒫')[wall...] ==ᵤ Literal(2)
        @tensors 2 A
        @test tr(inv(A) ⋅ A)[wall...] ==ᵤ Literal(3)
        @test tr(ℐ(2))[1 // 2, 1 // 2, 1 // 2] ==ᵤ Literal(3)
        # the projection selects the tangential components
        @test divg(𝒫 ⋅ v)[wall...] ==ᵤ v[1][1, 1 // 2, ↓] - v[1][0, 1 // 2, ↓] + v[2][1 // 2, 1, ↓] - v[2][1 // 2, 0, ↓]
        # ambient and tangential indices are not mixed without the projection
        @test_throws DimensionMismatch divg(v)[wall...]
        @test_throws DimensionMismatch divg(grad(h) + ρg)[wall...]
        @test_throws DimensionMismatch det(grad(v))[wall...]
        # fields of the wall have no derivative across it, also when the component is chosen explicitly
        @test_throws ArgumentError d[3](h)[wall...]
        @test_throws ArgumentError (grad(h) + ρg)[3][wall...]
        @test trace(d[3](h))[wall...] ==ᵤ h[1 // 2, 1 // 2, (↓, 1 // 2)] - h[1 // 2, 1 // 2, (↓, -1 // 2)]
        # a film on the bottom wall in 2D, with gravity along the wall
        @test divg(h * (grad(h) - 𝒫 ⋅ ρg))[1 // 2, ↓] ==ᵤ
            h[1, ↓] * (h[3 // 2, ↓] - h[1 // 2, ↓] - ρg[1]) - h[0, ↓] * (h[1 // 2, ↓] - h[-1 // 2, ↓] - ρg[1])
    end

    @testset "wall data" begin
        σ = -p * ℐ(2) + 2η * sym(grad(v))
        # the traction is an ambient vector of the wall
        σ̄ = override(σ, (BottomWall, (𝐧, :)) => WallValue(tb))
        @test σ̄[3, 1][ghost...] ==ᵤ -2 * tb[1][wall...] - σ[3, 1][inner...]
        @test σ̄[3, 3][ghost...] ==ᵤ -2 * tb[3][wall...] - σ[3, 3][inner...]
        # the gradient of a potential of the domain has the normal derivative
        σ̄ = override(σ, (BottomWall, (𝐧, :)) => WallValue(trace(grad(φ))))
        @test σ̄[3, 3][ghost...] ==ᵤ -2 * (φ[1 // 2, 1 // 2, (↓, 1 // 2)] - φ[1 // 2, 1 // 2, (↓, -1 // 2)]) - σ[3, 3][inner...]
        # the gradient of a potential of the wall is tangential, and only its projection is an ambient vector
        σ̄ = override(σ, (BottomWall, (𝐧, :)) => WallValue(grad(φ)))
        @test σ̄[3, 1][ghost...] ==ᵤ -2 * (φ[1, 1 // 2, ↓] - φ[0, 1 // 2, ↓]) - σ[3, 1][inner...]
        @test_throws BoundsError σ̄[3, 3][ghost...]
        σ̄ = override(σ, (BottomWall, (𝐧, :)) => WallValue(𝒫' ⋅ grad(φ)))
        @test σ̄[3, 3][ghost...] ==ᵤ -σ[3, 3][inner...]
    end

    @testset "induced metric" begin
        # on an unmapped grid, the frame of the wall selects its axes, and the metric is the identity
        X = pack([ξ¹, ξ², ξ³])
        J = grad(trace(X))
        @test J[1, 1][wall...] ==ᵤ Literal(1)
        @test J[1, 3][wall...] ==ᵤ Literal(0)
        @test det(J ⋅ J')[wall...] ==ᵤ Literal(1)
        @test_throws DimensionMismatch det(J)[wall...]
    end

    @testset "normal of the wall" begin
        σ = -p * ℐ(2) + 2η * sym(grad(v))
        # outside the data of rules, `𝐧` is the outward normal of the wall collapsed by the sample, also in traces
        @test trace(𝐧 ⋅ σ ⋅ 𝐧)[wall...] ==ᵤ trace(σ[3, 3])[wall...]
        @test (𝐧 ⋅ trace(σ) ⋅ 𝐧)[wall...] ==ᵤ trace(σ[3, 3])[wall...]
        @test (𝐧 ⋅ trace(v))[↓, 1 // 2, 1 // 2] ==ᵤ -trace(v[1])[↓, 1 // 2, 1 // 2]
        @test (𝐧 ⋅ trace(v))[1 // 2, ↑, 1 // 2] ==ᵤ trace(v[2])[1 // 2, ↑, 1 // 2]
        # it is not defined inside the domain, nor on edges
        @test_throws ArgumentError (𝐧 ⋅ v)[1 // 2, 1 // 2, 1 // 2]
        @test_throws ArgumentError trace(𝐧 ⋅ v)[↓, ↓, 1 // 2]
        # a film on the bed with a flux condition on its edges: each normal is that of its own wall
        q = override(h * grad(h + trace(𝐧 ⋅ σ ⋅ 𝐧)), (AnyWall, 𝐧) => WallValue(φ))
        q₃₃ = override(h * grad(h + trace(σ[3, 3])), (AnyWall, 𝐧) => WallValue(φ))
        edge = ((↓, 1 // 2), 1 // 2, ↓)
        @test divg(q)[edge...] ==ᵤ divg(q₃₃)[edge...]
        @test q[1][(↓, 0), 1 // 2, ↓] ==ᵤ -φ[↓, 1 // 2, ↓]
    end

    @testset "manifolds on their own grids" begin
        # a surface in 3D sampled on its own 2D grid: the embedding has 3 components, and the frame is 2 × 3
        X = pack([ξ¹, ξ², ξ¹])
        J = grad(X)
        c = (1 // 2, 1 // 2)
        @test J[1, 3][c...] ==ᵤ Literal(1)
        @test det(J ⋅ J')[c...] ==ᵤ Literal(2)
        @test tr(ℐ(2))[c...] ==ᵤ Literal(2)
        # tangent and physical indices are not contracted with each other
        @test_throws DimensionMismatch tr(J ⋅ J)[c...]
        # the fields of the embedding are bound on the grid of the surface
        @vectors Y
        @test bindings(det(grad(components(Y, 3)) ⋅ grad(components(Y, 3))')[c...]) ==
            (Y[1][𝓅, 𝓈], Y[2][𝓅, 𝓈], Y[3][𝓅, 𝓈], Y[1][𝓈, 𝓅], Y[2][𝓈, 𝓅], Y[3][𝓈, 𝓅])
    end
end
