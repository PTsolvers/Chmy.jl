using Test
using Chmy

@testset "tensors" begin
    @scalars a b
    @vectors u v
    @tensors 2 A B @sym(S) @alt(K) @diag(D)
    # the grid point of the kernel in 2D and in 3D
    o = ((:, 0), (:, 0))
    c = ((:, 0), (:, 0), (:, 0))

    @testset "terms" begin
        @test tensorrank(a) == 0
        @test tensorrank(A) == 2
        @test u.slots == (𝒜,)
        # terms compare by content
        @test (@inferred u ⋅ v) === u ⋅ v
        @test u ⋅ v !== v ⋅ u
        # integers take a component, a scalar term, and positions sample a scalar
        @test (@inferred A[1, 2]) isa Term
        @test (@inferred a[o...]) isa Scalar
        @test_throws ArgumentError A[1]
        @test_throws ArgumentError u[o...]
        # a component must be in the space of its slot at the sample
        @test_throws ComponentError u[3][o...]
        @test u[3][c...] isa Scalar
    end

    @testset "fields" begin
        # the symmetries of a field are those of its samples
        @test S[2, 1][o...] == S[1, 2][o...]
        @test K[2, 1][o...] == -K[1, 2][o...]
        @test K[1, 1][o...] == Scalar(0)
        @test D[1, 2][o...] == Scalar(0)
        # uniform fields are the same at every position
        @uniform @scalars α
        @test α[o...] == α[]
        # the slots of a field are ambient, or given
        @test field(:q, (𝒯,)).slots == (𝒯,)
        @test_throws ArgumentError field(:S, (𝒯, 𝒜); symmetry = :sym)
        @test_throws ArgumentError field(:S, 2; symmetry = :hermitian)
    end

    @testset "arithmetic" begin
        @test (@inferred u + v)[1][o...] == u[1][o...] + v[1][o...]
        @test (2 * A - B / a)[1, 2][o...] == 2 * A[1, 2][o...] - B[1, 2][o...] / a[o...]
        @test (-u)[2][o...] == -u[2][o...]
        @test (a * u)[2][o...] == a[o...] * u[2][o...]
        @test_throws ArgumentError u + A
        @test_throws ArgumentError u * v
        @test_throws ArgumentError u / v
        # functions of scalars, and broadcasts over the components of tensors
        @test (@inferred sin(a))[o...] == sin(a[o...])
        @test max(a, 1)[o...] == max(a[o...], 1)
        @test ifelse(a > 0, a, b)[o...] == ifelse(a[o...] > 0, a[o...], b[o...])
        @test_throws ArgumentError sin(u)
        @test sin.(A)[1, 2][o...] == sin(A[1, 2][o...])
        @test (sin.(A .+ a) .* B .^ 2)[1, 2][o...] == sin(A[1, 2][o...] + a[o...]) * B[1, 2][o...]^2
        @test (a .+ b)[o...] == a[o...] + b[o...]
        @test_throws ArgumentError A .+ u
    end

    @testset "algebra" begin
        @test (@inferred u ⊗ v)[1, 2][o...] == u[1][o...] * v[2][o...]
        @test (u ⋅ v)[o...] == u[1][o...] * v[1][o...] + u[2][o...] * v[2][o...]
        @test (A ⋅ u)[2][o...] == A[2, 1][o...] * u[1][o...] + A[2, 2][o...] * u[2][o...]
        @test (A ⋅ B)[1, 2][o...] == A[1, 1][o...] * B[1, 2][o...] + A[1, 2][o...] * B[2, 2][o...]
        @test (A ⊡ B)[o...] == sum(A[i, j][o...] * B[i, j][o...] for i in 1:2, j in 1:2)
        @test A'[1, 2][o...] == A[2, 1][o...]
        @test transpose(A) === A'
        @test sym(A)[1, 2][o...] == (A[1, 2][o...] + A[2, 1][o...]) / 2
        @test asym(A)[1, 2][o...] == (A[1, 2][o...] - A[2, 1][o...]) / 2
        @test tr(A)[o...] == A[1, 1][o...] + A[2, 2][o...]
        @test diag(A)[2][o...] == A[2, 2][o...]
        @test det(A)[o...] == A[1, 1][o...] * A[2, 2][o...] - A[1, 2][o...] * A[2, 1][o...]
        @test cof(A)[1, 2][o...] == -A[2, 1][o...]
        @test adj(A)[1, 2][o...] == -A[1, 2][o...]
        @test inv(A)[1, 2][o...] == -A[1, 2][o...] / det(A)[o...]
        @test gram(A) === A' ⋅ A
        @test cogram(A) === A ⋅ A'
        # in three dimensions
        @test (u × v)[1][c...] == u[2][c...] * v[3][c...] - u[3][c...] * v[2][c...]
        @test det(A)[c...] == sum(A[1, j][c...] * cof(A)[1, j][c...] for j in 1:3)
        @test_throws DimensionMismatch (u × v)[1][o...]
        # matrix functions of scalars
        @test tr(a) === a
        @test det(a) === a
        @test a' === a
        @test gram(a) === a^2
    end

    @testset "index spaces" begin
        grad = Gradient(StaggeredCentralDifference())
        bulk, wall, edge = (1 // 2, 1 // 2, 1 // 2), (1 // 2, 1 // 2, ↓), (1 // 2, ↓, ↓)
        # the identity belongs to a space, and its trace is the dimension of the space at the sample
        @test tr(ℐ(𝒯))[bulk...] == Scalar(3)
        @test tr(ℐ(𝒯))[wall...] == Scalar(2)
        @test tr(ℐ(𝒯))[edge...] == Scalar(1)
        @test tr(ℐ(𝒜))[edge...] == Scalar(3)
        @test tr(ℐ(𝒟))[wall...] == Scalar(3)
        @test ℐ(2) === ℐ(𝒜)
        @test_throws ArgumentError ℐ(3)
        # the axes of a space are in increasing order
        @test_throws ArgumentError Axes((2, 1, 3))
        # a tensor contracted with its inverse is the identity of its own space
        g = field(:g, (𝒯, 𝒯))
        @test inv(g) ⋅ g === ℐ(𝒯)
        @test g ⋅ inv(g) === ℐ(𝒯)
        @test inv(A) ⋅ A === ℐ(𝒜)
        @test tr(inv(g) ⋅ g)[wall...] == Scalar(2)
        # unless its slots are in different spaces
        J = field(:J, (𝒯, 𝒜))
        @test inv(J) ⋅ J !== ℐ(𝒜)
        # the zero tensor belongs to every space
        @test (grad(a) + 𝒪(1))[1][wall...] == grad(a)[1][wall...]
        @test 𝒪(1)[3][wall...] == Scalar(0)
        @test (𝒪(2) ⋅ u)[1][wall...] == Scalar(0)
        # but it has no axes of its own
        @test_throws ArgumentError tr(𝒪(2))[wall...]
        @test (grad(a) - grad(a))[1][wall...] == Scalar(0)
        # spaces spanned by axes are compared at the sample: the tangent and the ambient space coincide inside
        # the domain, and not on a wall
        T = ℐ(𝒜) + ℐ(𝒯)
        @test tr(T)[bulk...] == Scalar(6)
        @test_throws SpaceMismatch tr(T)[wall...]
        @test_throws SpaceMismatch T[1, 1][wall...]
        @test_throws SpaceMismatch (grad(a) - u)[1][wall...]
        @test_throws SpaceMismatch (ℐ(2) ⋅ grad(a))[1][wall...]
        @test ((2 * ℐ(𝒯)) ⋅ grad(a))[1][wall...] == 2 * grad(a)[1][wall...]
        # other spaces never match
        ℰ = Components(:x, 3)
        w = field(:w, (ℰ,))
        @test_throws SpaceMismatch u + w
        @test_throws SpaceMismatch u ⋅ w
        @test_throws SpaceMismatch ℐ(ℰ, 𝒜)
        # a component outside of the space of its slot
        @test_throws ComponentError grad(a)[3][wall...]
        @test u[3][wall...] isa Scalar
        # the unit tensor between two spaces spanned by axes restricts a vector, and extends it by zero
        @test 𝒫 === ℐ(𝒯, 𝒜)
        @test (𝒫 ⋅ u)[1][wall...] == u[1][wall...]
        @test_throws ComponentError (𝒫 ⋅ u)[3][wall...]
        @test (grad(a) ⋅ 𝒫)[3][wall...] == Scalar(0)
        @test (grad(a) ⋅ 𝒫)[1][wall...] == grad(a)[1][wall...]
    end

    @testset "components" begin
        X = pack([ξ¹, ξ², a])
        @test X.slots == (Axes((1, 2, 3)),)
        @test X[3][o...] == a[o...]
        P = pack([a 2; 0 b], 𝒜, 𝒜)
        @test P[1, 2][o...] == Scalar(2)
        @test (P ⋅ u)[1][o...] == a[o...] * u[1][o...] + 2 * u[2][o...]
        # the labels of a slot are the positions in the array
        @test ((u + pack([0, -1])) ⋅ u)[o...] == u[1][o...]^2 + (u[2][o...] - 1) * u[2][o...]
        @test_throws ArgumentError pack([u, v])
        # one space per dimension of the array, with as many axes at the sample as the array has entries
        @test_throws ArgumentError pack([a b; b a], 𝒜)
        @test_throws DimensionMismatch pack([a, b], 𝒜)[1][c...]
        @test_throws DimensionMismatch pack([a, b, a], 𝒜)[1][o...]
        @test pack(fill(a))[o...] == a[o...]
        @test_throws SpaceMismatch (u + pack([a, a, a]))[1][o...]
    end
end
