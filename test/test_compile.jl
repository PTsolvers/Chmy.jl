using Test
using Chmy
using Chmy: askey

@testset "bindings" begin
    @scalars u g
    @uniform @scalars a
    @tensors 2 @sym(S)
    # samples are bound by the locations of their positions, whatever the frame, and uniform fields by themselves
    @test Set(bindings(a[] * u[(:, 1 // 2), (↓, 3 // 2)] + u[(↑, -1 // 2), (:, 1 // 2)])) == Set((u[𝓈, 𝓈], askey(a)))
    # samples on walls are bound by their element, and coordinates are not bound
    @test Set(bindings(g[↓, :] + u[(:, 1), (:, 1)])) == Set((askey(g[↓, :]), u[𝓅, 𝓅]))
    @test bindings((ξ¹ * u)[(:, 0)]) == (u[𝓅],)
    # the keys are fields, or components of fields, at locations
    @test u[𝓈, ↓] == u[𝓈, ↓]
    @test u[𝓈, ↓] != u[𝓈, ↑]
    @test S[2, 1][𝓅, 𝓅] == S[1, 2][𝓅, 𝓅]
    @test sprint(show, (u[𝓈, :], S[1, 2][𝓅, ↓], askey(a))) == "(u[𝓈, :], S[1, 2][𝓅, ↓], a)"
    @test_throws ArgumentError (u + g)[𝓈, 𝓈]
    @test_throws ArgumentError S[𝓅, 𝓅]
end

@testset "binding" begin
    @scalars u g
    @uniform @scalars a
    U = [1.0 2.0; 3.0 4.0]
    b = @inferred Binding(u[𝓈, 𝓈] => U, a => 2.0)
    @test b[u[𝓈, 𝓈]] === U
    @test b[a] == 2.0
    @test haskey(b, a)
    @test !haskey(b, g[↓, 𝓈])
    @test isnothing(get(b, g[↓, 𝓈], nothing))
    @test findkey(b, a) == 2
    @test keys(b) == (u[𝓈, 𝓈], askey(a))
    @test values(b) == (U, 2.0)
    @test pairstuple(b) == (u[𝓈, 𝓈] => U, askey(a) => 2.0)
    # new pairs are inserted, and the values of present keys are replaced
    c = push(b, g[↓, 𝓈] => [5.0, 7.0], a => 3.0)
    @test keys(c) == (u[𝓈, 𝓈], askey(a), g[↓, 𝓈])
    @test c[a] == 3.0
    # a sample on walls only is its own key
    @test Binding(g[↓, :] => 5.0)[g[↓, :]] == 5.0
    @test sprint(show, MIME"text/plain"(), Binding(a => 2.0, g[↓, 𝓈] => [5.0, 7.0])) == "Binding:\n a       => 2.0\n g[↓, 𝓈] => [5.0, 7.0]"
end

@testset "compilation" begin
    @scalars a g u
    @uniform @scalars α
    @tensors 2 A B
    N = (4, 4)
    o = ((:, 0), (:, 0))
    D = StaggeredCentralDifference()

    sampled = (sin.(A .+ a) .* B .^ 2)[1, 2][o...]
    binding = Binding(A[1, 2][𝓅, 𝓅] => fill(0.2, 2, 2), a[𝓅, 𝓅] => fill(0.3, 2, 2), B[1, 2][𝓅, 𝓅] => fill(2.0, 2, 2))
    f = compile(sampled, binding)
    @test (@inferred f(binding.data, (1, 2), N)) ≈ sin(0.5) * 4

    # a sample at the coordinate `(frame, offset)` reads the index `o + floor(offset)` from the origin of the frame
    binding = Binding(a[𝓈] => [1.0, 3.0, 7.0])
    f = compile(D[1](a)[(:, 0)], binding; inbounds = true)
    @test (@inferred f(binding.data, (2,), (4,))) == 2.0

    # the laplacian with a zero outward derivative, indexed from the origin of the frame
    Δ = Divergence(D)(Gradient(D)(override(u, WallDerivative(0))))
    U = [1.0, 2.0, 4.0, 8.0]
    for (x, expected) in (
            ((:, 1 // 2), U[1] - 2U[2] + U[3]),
            ((↓, 1 // 2), U[2] - U[1]),
            ((↓, 3 // 2), U[1] - 2U[2] + U[3]),
            ((↑, -1 // 2), U[3] - U[4]),
        )
        f = compile(Δ[x], Binding(u[𝓈] => U))
        @test (@inferred f((U,), (2,), (5,))) == expected
    end

    # data stored along the left wall are indexed along the second axis only
    left = D[1](override(a, LeftWall => WallValue(g)))[(↓, 0), (:, 1 // 2)]
    @test Set(bindings(left)) == Set((a[𝓈, 𝓈], g[↓, 𝓈]))
    binding = Binding(a[𝓈, 𝓈] => [1.0 2.0; 3.0 4.0], g[↓, 𝓈] => [5.0, 7.0])
    f = compile(left, binding)
    @test (@inferred f(binding.data, (99, 2), N)) == 2.0 - 2 * 7.0 + 2.0
    @test_throws ArgumentError compile(left, Binding(a[𝓈, 𝓈] => [1.0 2.0; 3.0 4.0]))
    # a single value for the whole wall, a number or an array without dimensions
    left = D[1](override(a, LeftWall => WallValue(Project(:, 2)(g))))[(↓, 0), (:, 1 // 2)]
    for G in (5.0, fill(5.0))
        binding = Binding(a[𝓈, 𝓈] => [1.0 2.0; 3.0 4.0], g[↓, :] => G)
        @test compile(left, binding)(binding.data, (1, 2), N) == 2.0 - 2 * 5.0 + 2.0
    end

    # surfaces at the bottom and the top extruded with a vertical coordinate
    @scalars B S c
    Z = Project(:, 1)(c) * Project(↑, 2)(S) + (1 - Project(:, 1)(c)) * Project(↓, 2)(B)
    binding = Binding(c[:, 𝓅] => [0.0, 0.5, 1.0], S[𝓅, ↑] => [10.0, 20.0], B[𝓅, ↓] => [1.0, 2.0])
    f = compile(Z[o...], binding)
    @test f(binding.data, (2, 2), (2, 3)) == 0.5 * 20.0 + 0.5 * 2.0

    # coordinates count from the lower wall, and the upper wall is the point `N`
    f = compile((ξ¹ * a)[(↑, -1 // 2)], Binding(a[𝓈] => [1.0, 1.0, 1.0]))
    @test f(([1.0, 1.0, 1.0],), (1,), (4,)) == 5 // 2
    f = compile((ξ¹ * a)[(:, 1 // 2)], Binding(a[𝓈] => [1.0, 1.0, 1.0]))
    @test f(([1.0, 1.0, 1.0],), (2,), (4,)) == 3 // 2
    f = compile(ξ¹[↑], Binding())
    @test f((), (1,), (4,)) == 3

    # exact constants do not promote the data, and uniform fields are bound to numbers
    binding = Binding(u[𝓅] => Float32[1, 2, 4], α => 3.0f0)
    f = compile(CentralDifference()[1](α * u)[(:, 0)] / 3, binding)
    @test (@inferred f(binding.data, (2,), (3,))) === 1.5f0
    @test_throws ArgumentError compile(α[] * u[(:, 0)], Binding(u[𝓅] => Float32[1], α => Float32[3]))
    # neither do irrationals and rational powers, and the branches of a condition have one type
    f = compile(π * (u[(:, 0)] / 2 + u[(:, 1)] / 2)^(1 // 2) / α[], binding)
    @test (@inferred f(binding.data, (2,), (3,))) ≈ Float32(π * sqrt(3) / 3)
    @test f(binding.data, (2,), (3,)) isa Float32
    f = compile(ifelse(u[(:, 0)] > 9, u[(:, 0)], 0), binding)
    @test (@inferred f(binding.data, (2,), (3,))) === 0.0f0
    # the data of a key have one dimension for every axis along which its samples vary
    @test_throws ArgumentError compile(u[(:, 1)], Binding(u[𝓅] => Float32[1 2; 3 4]))

    # conditions written in a stencil
    upwind = ifelse(α > 0, BackwardDifference()[1](u), ForwardDifference()[1](u))[(:, 0)]
    @test compile(upwind, binding)(binding.data, (2,), (3,)) === 1.0f0
    @test compile(upwind, Binding(u[𝓅] => Float32[1, 2, 4], α => -1.0f0))((Float32[1, 2, 4], -1.0f0), (2,), (3,)) === 2.0f0
end

@testset "generated code agrees with the scalar" begin
    @scalars f g
    @uniform @scalars a
    F, G, A = [0.3, 1.7, 2.9, 4.1, 5.3], [1.1, 0.7, 2.3, 3.1, 0.9], 1.9
    binding = Binding(f[𝓅] => F, g[𝓅] => G, a => A)
    # the samples around the third point, and their values
    x(k) = f[(:, k)]
    y(k) = g[(:, k)]
    α = a[]
    env(h) = h.name === :a ? A : (h.name === :f ? F : G)[3 + Int(only(h.x).offset)]
    for s in (
            x(1) - x(-1),
            -x(1) - y(0),
            2x(0) - 2y(1) + 3x(1) - 3y(-1) + 1,
            (x(1) - x(-1)) / 2 - (y(1) - y(-1)) / 3 - 1 // 7,
            -(x(0) + y(0)) * α,
            x(0) * y(1)^2 / (α * x(1)),
            1 / x(0)^2 - 2 / (x(1) - y(1)),
            (x(0) + 1)^(1 // 2) * y(0)^-1.5,
            (y(1) - x(0)) * (x(0) - y(1)) * (2x(1) - 4y(2)),
            sqrt(x(0)^2 + y(0)^2) - sin(α * x(1))^3,
            ifelse(x(0) > y(0), x(0) - y(0), max(y(0), 2) ÷ 1),
            0.1 * x(0) - 0.1 * y(0) + 0.25,
        )
        @test compile(s, binding)(binding.data, (3,), (5,)) ≈ Chmy.evaluate(s, env)
    end
end

@testset "kernels" begin
    s = StaggeredCentralDifference()
    grad, divg = Gradient(s), Divergence(s)

    @testset "diffusion with boundary conditions" begin
        @scalars f
        n = 8
        N = (n + 1, n + 1)
        # every cell along an axis belongs to one block: the first cell, the interior, or the last cell, sampled in
        # the frame of the lower wall, of the kernel, or of the upper wall
        blocks = (((↓, 1 // 2), 1:1), ((:, 1 // 2), 2:(n - 1)), ((↑, -1 // 2), n:n))
        # fixed values on the left and right walls, no flux through the others
        r = divg(grad(override(f, LeftWall => WallValue(1), RightWall => WallValue(0), WallDerivative(0))))
        u = zeros(n, n)
        binding = Binding(f[𝓈, 𝓈] => u)
        # one kernel per block of cells, none of them reads a ghost
        kernels = [(compile(r[px, py], binding), rx, ry) for (px, rx) in blocks, (py, ry) in blocks]
        @test all(k -> bindings(r[k...]) == (f[𝓈, 𝓈],), [(px, py) for (px, _) in blocks, (py, _) in blocks])
        for _ in 1:3000
            v = copy(u)
            for (kernel, rx, ry) in kernels, i in rx, j in ry
                v[i, j] = u[i, j] + 0.2 * kernel((u,), (i, j), N)
            end
            u = v
        end
        # the steady state is linear between the walls
        @test u ≈ [1 - (i - 1 / 2) / n for i in 1:n, j in 1:n]
    end

    @testset "a wall field with its own conditions" begin
        @scalars u h c
        # the value of `u` on the left wall is a field of the wall with values at its ends, and no flux elsewhere
        ũ = override(u, LeftWall => WallValue(override(h, WallValue(c))), WallDerivative(0))
        # the ghost next to the left and the bottom wall: `u` is mirrored through the wall field, which is mirrored
        # through its end value
        sampled = ũ[(↓, -1 // 2), (↓, -1 // 2)]
        @test Set(bindings(sampled)) == Set((u[𝓈, 𝓈], h[↓, 𝓈], askey(c[↓, ↓])))
        U, H, C = [1.0 2.0; 3.0 4.0], [5.0, 7.0], 11.0
        f = compile(sampled, Binding(u[𝓈, 𝓈] => U, h[↓, 𝓈] => H, c[↓, ↓] => C))
        @test (@inferred f((U, H, C), (9, 9), (3, 3))) == 2 * (2C - H[1]) - U[1, 1]
        # the laplacian in the corner cell reads the wall field inside the wall only
        Δ = divg(grad(ũ))[(↓, 1 // 2), (↓, 1 // 2)]
        f = compile(Δ, Binding(u[𝓈, 𝓈] => U, h[↓, 𝓈] => H))
        @test f((U, H), (9, 9), (3, 3)) == U[2, 1] + U[1, 2] - 4U[1, 1] + 2H[1]
    end

    @testset "laplace-beltrami on a sphere" begin
        @scalars f
        X = field(:X, (Components(:x, 3),))
        # the embedding is stored at the nodes and the unknown at the cell centres
        J = grad(interpolate(X, 𝓅))
        g = J ⋅ J'
        Δ = divg(sqrt(det(g)) * (inv(g) ⋅ grad(interpolate(f, 𝓈)))) / sqrt(det(g))
        sampled = Δ[1 // 2, 1 // 2]
        keys = (X[1][𝓅, 𝓅], X[2][𝓅, 𝓅], X[3][𝓅, 𝓅], f[𝓈, 𝓈])
        @test Set(bindings(sampled)) == Set(keys)

        # a patch of the unit sphere away from the poles, where `sin θ cos φ` is an eigenfunction with the eigenvalue -2
        function maxerror(n)
            θ(ξ) = π / 4 + (π / 2) * ξ / n
            φ(ξ) = (π / 2) * ξ / n
            embedding = (
                [sin(θ(i - 1)) * cos(φ(j - 1)) for i in 1:(n + 1), j in 1:(n + 1)],
                [sin(θ(i - 1)) * sin(φ(j - 1)) for i in 1:(n + 1), j in 1:(n + 1)],
                [cos(θ(i - 1)) for i in 1:(n + 1), j in 1:(n + 1)],
            )
            values = [sin(θ(i - 1 / 2)) * cos(φ(j - 1 / 2)) for i in 1:n, j in 1:n]
            data = (embedding..., values)
            kernel = compile(sampled, Binding(map(Pair, keys, data)...))
            return maximum(abs(kernel(data, (i, j), (n + 1, n + 1)) + 2 * values[i, j]) for i in 2:(n - 1), j in 2:(n - 1))
        end
        # second order in the grid spacing
        @test 3.8 < maxerror(32) / maxerror(64) < 4.2
    end
end
