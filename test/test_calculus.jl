using Test
using Chmy

@testset "calculus" begin
    @scalars a f p
    @uniform @scalars η
    @vectors u v @uniform(ρg)
    @tensors 2 A
    d, s = CentralDifference(), StaggeredCentralDifference()
    grad, divg, curl = Gradient(d), Divergence(d), Curl(d)
    o = ((:, 0), (:, 0))
    c = ((:, 0), (:, 0), (:, 0))

    @testset "operators" begin
        # the gradient prepends a tangent slot, and the divergence contracts the first slot
        @test (@inferred grad(u)).slots == (𝒯, 𝒜)
        @test (@inferred divg(grad(a))).slots == ()
        # the first index of a gradient is the axis of the derivative, in any number of dimensions
        @test (@inferred grad(a)[2][o...]) == d[2](a)[o...]
        @test grad(u)[1, 2][o...] == d[1](u[2])[o...]
        @test grad(u)[2, 1][o...] == d[2](u[1])[o...]
        @test divg(u)[o...] == (d[1](u[1]) + d[2](u[2]))[o...]
        @test divg(A)[2][o...] == (d[1](A[1, 2]) + d[2](A[2, 2]))[o...]
        @test curl(u)[1][c...] == (d[2](u[3]) - d[3](u[2]))[c...]
        @test curl(u)[2][c...] == (d[3](u[1]) - d[1](u[3]))[c...]
        @test curl(u)[3][c...] == (d[1](u[2]) - d[2](u[1]))[c...]
        @test divg(grad(a))[o...] == (d[1](d[1](a)) + d[2](d[2](a)))[o...]
        @test grad(divg(u))[1][o...] == d[1](d[1](u[1]) + d[2](u[2]))[o...]
        @test_throws ArgumentError divg(a)
        @test_throws ArgumentError curl(A)
        @test_throws DimensionMismatch curl(u)[1][o...]
        # the derivatives can be restricted to a space
        horizontal = Gradient(d, Axes((1, 2)))
        @test horizontal(a).slots == (Axes((1, 2)),)
        @test horizontal(a)[2][c...] == d[2](a)[c...]
        @test_throws ComponentError horizontal(a)[3][c...]
        @test Divergence(d, Axes((1, 2)))(horizontal(a))[c...] == (d[1](d[1](a)) + d[2](d[2](a)))[c...]
    end

    @testset "laplacian" begin
        Δ = Divergence(s)(Gradient(s)(f))
        @test (@inferred Δ[(:, 1 // 2)]) == f[(:, -1 // 2)] - 2 * f[(:, 1 // 2)] + f[(:, 3 // 2)]
        # next to a wall the samples are in the frame of the wall
        @test Δ[(↓, 1 // 2)] == f[(↓, -1 // 2)] - 2 * f[(↓, 1 // 2)] + f[(↓, 3 // 2)]
        @test Δ[o...] == f[(:, -1), (:, 0)] + f[(:, 1), (:, 0)] + f[(:, 0), (:, -1)] + f[(:, 0), (:, 1)] - 4 * f[o...]
    end

    @testset "stokes" begin
        r = Divergence(s)(-p * ℐ(2) + 2η * sym(Gradient(s)(v))) + ρg
        # in 1D, the stress at the cell centres and the residual at the grid points
        σ(x) = -p[(:, x)] + 2 * η[] * (v[1][(:, x + 1 // 2)] - v[1][(:, x - 1 // 2)])
        @test (@inferred r[1][(:, 0)]) == σ(1 // 2) - σ(-1 // 2) + ρg[1][(:, 0)]
        # in 2D, the first component on the faces normal to the first axis
        σ₁₁(x, y) = -p[(:, x), (:, y)] + 2 * η[] * (v[1][(:, x + 1 // 2), (:, y)] - v[1][(:, x - 1 // 2), (:, y)])
        σ₂₁(x, y) = η[] * (v[1][(:, x), (:, y + 1 // 2)] - v[1][(:, x), (:, y - 1 // 2)] + v[2][(:, x + 1 // 2), (:, y)] - v[2][(:, x - 1 // 2), (:, y)])
        @test r[1][(:, 0), (:, 1 // 2)] == σ₁₁(1 // 2, 1 // 2) - σ₁₁(-1 // 2, 1 // 2) + σ₂₁(0, 1) - σ₂₁(0, 0) + ρg[1][o...]
    end
end
