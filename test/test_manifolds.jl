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
        # derivatives take the axes of the wall, and fields and the ambient identity those of the box; the identity
        # of the wall is `𝒫 ⋅ 𝒫'`
        @test tr(ℐ(2))[wall...] == Scalar(3)
        @test tr(𝒫 ⋅ 𝒫')[wall...] == Scalar(2)
        @test tr(ℐ(2))[1 // 2, 1 // 2, 1 // 2] == Scalar(3)
        # the projection selects the tangential components
        @test divg(𝒫 ⋅ v)[wall...] == v[1][1, 1 // 2, ↓] - v[1][0, 1 // 2, ↓] + v[2][1 // 2, 1, ↓] - v[2][1 // 2, 0, ↓]
        # ambient and tangential indices are not mixed without the projection
        @test_throws SpaceMismatch divg(v)[wall...]
        @test_throws SpaceMismatch divg(grad(h) + ρg)[wall...]
        @test_throws DimensionMismatch det(grad(v))[wall...]
        # fields of the wall have no derivative across it, also when the component is chosen explicitly
        @test_throws ArgumentError d[3](h)[wall...]
        @test_throws ComponentError grad(h)[3][wall...]
        # a film on the bottom wall in 2D, with gravity along the wall
        @test divg(h * (grad(h) - 𝒫 ⋅ ρg))[1 // 2, ↓] ==
            h[1, ↓] * (h[3 // 2, ↓] - h[1 // 2, ↓] - ρg[1][0, ↓]) - h[0, ↓] * (h[1 // 2, ↓] - h[-1 // 2, ↓] - ρg[1][0, ↓])
    end

    @testset "traces" begin
        # the trace reads a term of the domain on the wall, while a field sampled on the wall is a field of the wall
        @test (@inferred trace(p)[wall...]) == p[1 // 2, 1 // 2, (↓, 0)]
        @test p[wall...] != trace(p)[wall...]
        # inside the trace the tensors are those of the domain: the gradient has the normal derivative
        @test trace(grad(φ)).slots == (𝒟,)
        @test trace(grad(φ))[3][wall...] == φ[1 // 2, 1 // 2, (↓, 1 // 2)] - φ[1 // 2, 1 // 2, (↓, -1 // 2)]
        @test trace(d[3](h))[wall...] == h[1 // 2, 1 // 2, (↓, 1 // 2)] - h[1 // 2, 1 // 2, (↓, -1 // 2)]
        # on a wall of the box, the space of the domain is the ambient one
        @test tr(ℐ(𝒟))[wall...] == Scalar(3)
        @test (trace(grad(φ)) ⋅ tb)[wall...] == sum(trace(grad(φ))[i][wall...] * tb[i][wall...] for i in 1:3)
        @test tr(trace(ℐ(2)))[wall...] == Scalar(3)
        # a trace leads one domain up: inside the box nothing is left to open
        @test trace(trace(p))[wall...] == trace(p)[wall...]
        @test trace(p)[1 // 2, 1 // 2, 1 // 2] == p[1 // 2, 1 // 2, 1 // 2]
        # on an edge of the box both walls are opened
        @test trace(p)[1 // 2, ↓, ↑] == p[1 // 2, (↓, 0), (↑, 0)]
        # an axis that the sample is independent of is outside of every domain, and is kept
        @test trace(p)[↓, :] == p[(↓, 0), :]
    end

    @testset "projections" begin
        @scalars f B S c
        o = ((:, 0), (:, 0))
        # a projection replaces the position along its axis, and the innermost one wins
        @test (@inferred Project(↓, 1)(f)[(:, 1 // 2), (:, 0)]) == f[↓, (:, 0)]
        @test Project(↑, 1)(Project(↓, 1)(f))[o...] == f[↓, (:, 0)]
        @test Project(↓, 2)(Project(:, 1)(f))[(:, 0), (:, 1 // 2)] == f[:, ↓]
        e = divg(grad(f)) * Project(↓, 2)(f)
        @test Project(↑, 1)(e)[(↓, 1 // 2), (:, -1 // 2)] == e[↑, (:, -1 // 2)]
        # a projection is constant along its axis, so its normal derivative vanishes, and not along the other axes
        @test d[1](Project(↓, 1)(f))[(:, 0), (:, 1 // 2)] == Scalar(0)
        @test d[2](Project(↓, 1)(f))[(:, 0), (:, 1 // 2)] == f[↓, (:, 1)] - f[↓, (:, 0)]
        # surfaces at the bottom and the top, extruded with a vertical coordinate
        Z = Project(:, 1)(c) * Project(↑, 2)(S) + (1 - Project(:, 1)(c)) * Project(↓, 2)(B)
        @test Z[o...] == c[:, (:, 0)] * S[(:, 0), ↑] + (1 - c[:, (:, 0)]) * B[(:, 0), ↓]
        @test_throws ArgumentError Project(↓, 3)(f)[o...]
        @test_throws ArgumentError Project(↓, 0)
    end

    @testset "coordinates" begin
        @scalars f
        # a coordinate is the distance from the lower wall in grid steps: the coordinate of the origin of the frame
        # plus the offset
        @test (@inferred ξ¹[(↓, 1 // 2)]) == Scalar(1 // 2)
        @test ξ¹[(↑, -1 // 2)] == ξ¹[(↑, 0)] - 1 // 2
        @test ξ¹[↓, (:, 0)] == Scalar(0)
        @test ξ¹[↑, (:, 0)] == ξ¹[(↑, 0), (:, 0)]
        @test (ξ² * f)[(:, 1 // 2), (:, 0)] == ξ²[(:, 0), (:, 0)] * f[(:, 1 // 2), (:, 0)]
        @test d[1](ξ¹)[(:, 0)] == Scalar(1)
        @test d[2](ξ¹)[(:, 0), (:, 1 // 2)] == Scalar(0)
        # a coordinate varies along its axis, and exists in as many dimensions as the sample
        @test_throws ArgumentError ξ¹[:, (:, 0)]
        @test_throws ArgumentError (ξ³ * f)[(:, 0)]
    end

    @testset "induced metric" begin
        # on an unmapped grid, the frame of the wall selects its axes, and the metric is the identity
        X = pack([ξ¹, ξ², ξ³])
        J = grad(trace(X))
        @test J[1, 1][wall...] == Scalar(1)
        @test J[1, 3][wall...] == Scalar(0)
        @test det(J ⋅ J')[wall...] == Scalar(1)
        @test_throws DimensionMismatch det(J)[wall...]
        # the metric contracted with its inverse is the identity of the wall
        g = J ⋅ J'
        @test inv(g) ⋅ g === ℐ(𝒯)
        @test tr(inv(g) ⋅ g)[wall...] == Scalar(2)
        # the frame of the unmapped box is the projection
        @test (grad(trace(X)) - 𝒫 ⋅ trace(grad(X)))[1, 3][wall...] == Scalar(0)
    end

    @testset "normal of the wall" begin
        σ = -p * ℐ(2) + 2η * sym(grad(v))
        # the conormal is that of the wall of the sample, an ambient vector pointing outwards
        @test (𝐧 ⋅ trace(σ) ⋅ 𝐧)[wall...] == trace(σ[3, 3])[wall...]
        @test (𝐧 ⋅ trace(v))[↓, 1 // 2, 1 // 2] == -trace(v[1])[↓, 1 // 2, 1 // 2]
        @test (𝐧 ⋅ trace(v))[1 // 2, ↑, 1 // 2] == trace(v[2])[1 // 2, ↑, 1 // 2]
        @test (2 * 𝐧)[3][wall...] == Scalar(-2)
        @test (-𝐧)[3][wall...] == Scalar(1)
        # the conormal is a term like any other
        @test 𝐧[3][wall...] == Scalar(-1)
        @test (𝐧 .* 2)[1][wall...] == Scalar(0)
        # it is not defined inside the domain, on edges, and inside the trace, which leaves the wall
        @test_throws ArgumentError (𝐧 ⋅ v)[1 // 2, 1 // 2, 1 // 2]
        @test_throws ArgumentError (𝐧 ⋅ trace(v))[↓, ↓, 1 // 2]
        @test_throws ArgumentError trace(𝐧 ⋅ v)[wall...]
    end

    @testset "manifolds on their own grids" begin
        @scalars f
        c = (1 // 2, 1 // 2)
        # a surface in 3D sampled on its own 2D grid: the embedding has 3 components, and the frame is 2 × 3
        X = pack([ξ¹, ξ², ξ¹])
        J = grad(X)
        @test J[1, 3][c...] == Scalar(1)
        @test det(J ⋅ J')[c...] == Scalar(2)
        @test tr(ℐ(2))[c...] == Scalar(2)
        # the components of an embedding are in a space of their own
        ℰ = Components(:x, 3)
        Y = field(:Y, (ℰ,))
        w = field(:w, (ℰ,))
        JY = grad(Y)
        @test JY.slots == (𝒯, ℰ)
        @test (JY ⋅ JY').slots == (𝒯, 𝒯)
        @test (inv(JY) ⋅ grad(f)).slots == (ℰ,)
        @test (w ⋅ inv(JY)).slots == (𝒯,)
        # tangent and physical indices are not mixed, in any number of dimensions
        @test_throws SpaceMismatch tr(JY)
        @test_throws SpaceMismatch JY ⋅ JY
        @test_throws SpaceMismatch divg(w)
        # a frame is square where the dimensions agree
        @test det(JY)[1 // 2, 1 // 2, 1 // 2] isa Scalar
        @test_throws DimensionMismatch det(JY)[c...]
        @test sqrt(det(JY ⋅ JY'))[c...] isa Scalar
        # the normal of a wall of the mapped box, a physical vector
        N = inv(trace(JY)) ⋅ 𝐧
        @test N.slots == (ℰ,)
        @test N[3][wall...] isa Scalar
        # the fields of the embedding are bound on the grid of the surface
        @test Set(bindings(det(JY ⋅ JY')[c...])) ==
            Set((Y[1][𝓅, 𝓈], Y[2][𝓅, 𝓈], Y[3][𝓅, 𝓈], Y[1][𝓈, 𝓅], Y[2][𝓈, 𝓅], Y[3][𝓈, 𝓅]))
    end
end
