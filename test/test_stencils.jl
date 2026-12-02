using Test
using Chmy

# a difference written by a user: one method, called along axes where the sample varies
struct Jump <: Stencil end
Chmy.stencil(::Jump, (f,), i) = f(i + 1 // 2) - f(i - 1 // 2)

# a stencil with two arguments that depends on the wall: an upwind difference, one-sided next to the walls
struct Upwind <: Stencil end
function Chmy.stencil(::Upwind, (f, v), i)
    isghost(i - 1) && return f(i + 1) - f(i)
    isghost(i + 1) && return f(i) - f(i - 1)
    return ifelse(v(i) > 0, f(i) - f(i - 1), f(i + 1) - f(i))
end

# a stencil along two axes
struct Diagonal <: Stencil end
Chmy.stencil(::Diagonal, (f,), i, j) = f(i + 1, j) - f(i, j - 1)

# a stencil reading the distance from the wall
struct Weighted <: Stencil end
Chmy.stencil(::Weighted, (f,), i) = distance(i) * f(i)

@testset "fornberg" begin
    # columns are the weights of the derivatives at zero, from the 0th to the `m`-th
    @test (@inferred Chmy.fornberg([-1 // 1, 0, 1], 2)) == [0 -1 // 2 1; 1 0 -2; 0 1 // 2 1]
    @test Chmy.fornberg((-2 // 1):2, 2)[:, 2:3] == [1 // 12 -1 // 12; -2 // 3 4 // 3; 0 -5 // 2; 2 // 3 4 // 3; -1 // 12 -1 // 12]
    @test Chmy.fornberg([-1 // 1, 0, 1, 2], 1)[:, 2] == [-1 // 3, -1 // 2, 1, -1 // 6]
    @test Chmy.fornberg([-1 // 2, 1 // 2], 0) == reshape([1 // 2, 1 // 2], 2, 1)
    # derivatives above the degree of the polynomial vanish
    @test Chmy.fornberg([0 // 1, 1], 3)[:, 3:4] == zeros(2, 2)
end

@testset "interpolation" begin
    @scalars f u g a b
    @uniform @scalars α
    o = (:, 0)

    @testset "constructors" begin
        @test (@inferred Interpolate((-1 // 2, 1 // 2))) == Interpolate(0, [-1 // 2, 1 // 2])
        @test (@inferred Interpolate(2, -1:1)).weights == (1, -2, 1)
        @test Interpolate(1, (-1, 0, 1, 2)).weights == (-1 // 3, -1 // 2, 1, -1 // 6)
        # the values at the position of the Lagrange basis polynomials, of the evaluation point first
        @test map(first, (@inferred Extrapolate(1 // 2, (1, 2))).weights) == (3 // 8, 3 // 4, -1 // 8)
    end

    @testset "values and derivatives" begin
        @test (@inferred Interpolate((-1 // 2, 1 // 2))[1](f)[o]) == (1 // 2) * (f[(:, 1 // 2)] + f[(:, -1 // 2)])
        @test Interpolate(2, -1:1)[1](f)[o] == f[(:, 1)] + f[(:, -1)] - 2 * f[(:, 0)]
        @test Interpolate((1 // 2, 3 // 2))[1](f)[o] == (3 // 2) * f[(:, 1 // 2)] - (1 // 2) * f[(:, 3 // 2)]
        # nodes with zero weights are not sampled
        @test Interpolate((-1, 0, 1, 2))[1](f)[o] == f[(:, 0)]
        @test Interpolate(1, (-1 // 2, 1 // 2, 3 // 2))[1](f)[o] == f[(:, 1 // 2)] - f[(:, -1 // 2)]
    end

    @testset "extrapolation" begin
        # the ghost next to the lower wall, half a spacing away
        x = (↓, -1 // 2)
        e = Extrapolate(1 // 2, (1,))
        # the value on the wall, and the derivative along the axis
        @test (@inferred e[1](u, g, 1)[x]) == 2 * g[(↓, 0)] - u[(↓, 1 // 2)]
        @test e[1](u, g, 0, 1)[x] == u[(↓, 1 // 2)] - g[(↓, 0)]
        @test Extrapolate(1 // 2, (1, 2))[1](u, g, 1)[x] == (8 // 3) * g[(↓, 0)] - 2 * u[(↓, 1 // 2)] + (1 // 3) * u[(↓, 3 // 2)]
        # symbolic coefficients of a Robin condition, sampled on the wall
        r0, r1 = a[(↓, 0)] / 2 - b[(↓, 0)], a[(↓, 0)] / 2 + b[(↓, 0)]
        @test e[1](u, g, a, b)[x] == g[(↓, 0)] / r0 - r1 / r0 * u[(↓, 1 // 2)]
        @test e[1](u, g, α, 1)[x] == g[(↓, 0)] / (α[] / 2 - 1) - (α[] / 2 + 1) / (α[] / 2 - 1) * u[(↓, 1 // 2)]
    end

    @testset "from a location" begin
        avg(a, b) = (1 // 2) * (a + b)
        # the argument itself at the location
        @test (@inferred InterpolateFrom(𝓅)[1](f)[(↓, 1)]) == f[(↓, 1)]
        # elsewhere, the polynomial on the nearest positions at the location
        @test InterpolateFrom(𝓅)[1](f)[(:, 1 // 2)] == avg(f[(:, 1)], f[(:, 0)])
        @test InterpolateFrom(𝓈; order = 4)[1](f)[o] ==
            (9 // 16) * (f[(:, 1 // 2)] + f[(:, -1 // 2)]) - (1 // 16) * (f[(:, 3 // 2)] + f[(:, -3 // 2)])
        # by default, nodes outside the domain are dropped, down to the nearest node inside at both walls
        @test InterpolateFrom(𝓈)[1](f)[(↓, 0)] == f[(↓, 1 // 2)]
        @test InterpolateFrom(𝓈)[1](f)[(↑, 0)] == f[(↑, -1 // 2)]
        @test InterpolateFrom(𝓈; order = 4)[1](f)[(↓, 1)] == (3 // 8) * f[(↓, 1 // 2)] + (3 // 4) * f[(↓, 3 // 2)] - (1 // 8) * f[(↓, 5 // 2)]
        @test InterpolateFrom(𝓅; order = 4)[1](f)[(↓, -1 // 2)] == (3 // 2) * f[(↓, 0)] - (1 // 2) * f[(↓, 1)]
        @test InterpolateFrom(𝓅)[1](f)[(↓, -5 // 2)] == f[(↓, 0)]
        @test InterpolateFrom(𝓅)[1](f)[(↑, 5 // 2)] == f[(↑, 0)]
        # or shifted inside the domain, keeping their number
        @test InterpolateFrom(𝓈; wall = KeepOrder)[1](f)[(↓, 0)] == (3 // 2) * f[(↓, 1 // 2)] - (1 // 2) * f[(↓, 3 // 2)]
        @test InterpolateFrom(𝓈; wall = KeepOrder)[1](f)[(↑, 0)] == (3 // 2) * f[(↑, -1 // 2)] - (1 // 2) * f[(↑, -3 // 2)]
        @test InterpolateFrom(𝓈; order = 4, wall = KeepOrder)[1](f)[(↓, 1)] ==
            (5 // 16) * f[(↓, 1 // 2)] + (15 // 16) * f[(↓, 3 // 2)] - (5 // 16) * f[(↓, 5 // 2)] + (1 // 16) * f[(↓, 7 // 2)]
        @test InterpolateFrom(𝓅; wall = KeepOrder)[1](f)[(↓, -5 // 2)] == (7 // 2) * f[(↓, 0)] - (5 // 2) * f[(↓, 1)]
        # or kept, reading the ghosts of the argument
        @test InterpolateFrom(𝓈; wall = ReadGhosts)[1](f)[(↓, 0)] == avg(f[(↓, 1 // 2)], f[(↓, -1 // 2)])
    end

    @testset "invalid parameters" begin
        @test_throws ArgumentError Interpolate((0, 0))
        @test_throws ArgumentError Interpolate((0, 1 // 3))
        @test_throws ArgumentError Interpolate(2, (0, 1))
        @test_throws ArgumentError Interpolate(-1, (0, 1))
        @test_throws ArgumentError Extrapolate(1 // 2, (0, 1))
        @test_throws ArgumentError Extrapolate(1 // 3, (1,))
        # the order of an interpolation from a location is the number of nodes, even
        @test_throws ArgumentError InterpolateFrom(𝓅; order = 3)
        @test_throws ArgumentError InterpolateFrom(𝓅; order = 0)
        # the coefficients of the constraint of an extrapolation
        e = Extrapolate(1 // 2, (1,))
        @test_throws ArgumentError e[1](u, g, a, b, a)[(:, 0)]
        # the value on a node does not depend on the extrapolated value
        @test_throws ArgumentError Extrapolate(1, (1,))[1](u, g, 1)[(:, 0)]
    end
end

@testset "finite differences" begin
    @scalars f
    o = (:, 0)

    @testset "constructors" begin
        @test (@inferred CentralDifference()) == Interpolate(1, [-1, 0, 1])
        @test (@inferred StaggeredCentralDifference()) == Interpolate(1, (-1 // 2, 1 // 2))
        @test ForwardDifference() == Interpolate(1, 0:1)
        @test BackwardDifference() == Interpolate(1, -1:0)
        @test StaggeredForwardDifference() == Interpolate(1, (1 // 2, 3 // 2))
        @test StaggeredBackwardDifference() == Interpolate(1, (-3 // 2, -1 // 2))
        @test CentralDifference(5).weights == (1 // 12, -2 // 3, 0, 2 // 3, -1 // 12)
        @test StaggeredCentralDifference(4).weights == (1 // 24, -9 // 8, 9 // 8, -1 // 24)
        @test ForwardDifference(3).weights == (-3 // 2, 2, -1 // 2)
        @test BackwardDifference(3).weights == (1 // 2, -2, 3 // 2)
        @test_throws ArgumentError CentralDifference(2)
        @test_throws ArgumentError StaggeredCentralDifference(3)
        @test_throws ArgumentError ForwardDifference(1)
        @test_throws ArgumentError StaggeredBackwardDifference(1)
    end

    @testset "stencils" begin
        @test (@inferred CentralDifference()[1](f)[o]) == (1 // 2) * (f[(:, 1)] - f[(:, -1)])
        @test CentralDifference(5)[1](f)[o] == (2 // 3) * (f[(:, 1)] - f[(:, -1)]) - (1 // 12) * (f[(:, 2)] - f[(:, -2)])
        @test StaggeredCentralDifference()[1](f)[o] == f[(:, 1 // 2)] - f[(:, -1 // 2)]
        @test StaggeredCentralDifference(4)[1](f)[o] == (9 // 8) * (f[(:, 1 // 2)] - f[(:, -1 // 2)]) - (1 // 24) * (f[(:, 3 // 2)] - f[(:, -3 // 2)])
        @test ForwardDifference()[1](f)[o] == f[(:, 1)] - f[(:, 0)]
        @test BackwardDifference()[1](f)[o] == f[(:, 0)] - f[(:, -1)]
        @test ForwardDifference(3)[1](f)[o] == 2 * f[(:, 1)] - (3 // 2) * f[(:, 0)] - (1 // 2) * f[(:, 2)]
        @test StaggeredForwardDifference()[1](f)[o] == f[(:, 3 // 2)] - f[(:, 1 // 2)]
        @test StaggeredBackwardDifference(3)[1](f)[o] == f[(:, -5 // 2)] + 2 * f[(:, -1 // 2)] - 3 * f[(:, -3 // 2)]
        # in the frame of a wall
        @test StaggeredCentralDifference()[1](f)[(↓, 1 // 2)] == f[(↓, 1)] - f[(↓, 0)]
    end
end

@testset "lifting" begin
    @scalars f g
    @vectors u
    d, s = CentralDifference(), StaggeredCentralDifference()
    o = ((:, 0), (:, 0))

    @testset "along one axis" begin
        @test (@inferred d[2](f)[o...]) == (1 // 2) * (f[(:, 0), (:, 1)] - f[(:, 0), (:, -1)])
        @test s[1](f)[o...] == f[(:, 1 // 2), (:, 0)] - f[(:, -1 // 2), (:, 0)]
        @test Interpolate((-1 // 2, 1 // 2))[2](f)[(:, 0), (↓, -1 // 2)] == (1 // 2) * (f[(:, 0), (↓, 0)] + f[(:, 0), (↓, -1)])
        @test Extrapolate(1 // 2, (1,))[2](f, g, 1)[(:, 0), (↓, -1 // 2)] == 2 * g[(:, 0), (↓, 0)] - f[(:, 0), (↓, 1 // 2)]
        # stencils act on every component of a tensor, and on expressions
        @test s[1](u)[2][o...] == s[1](u[2])[o...]
        @test d[1](sin(f) * g)[o...] == (1 // 2) * (sin(f[(:, 1), (:, 0)]) * g[(:, 1), (:, 0)] - sin(f[(:, -1), (:, 0)]) * g[(:, -1), (:, 0)])
        @test_throws ArgumentError d[3](f)[o...]
        @test_throws ArgumentError d[0]
        @test_throws ArgumentError d[1, 1]
    end

    @testset "without lifting" begin
        # a stencil that is not lifted acts along every axis of the sample
        @test (@inferred d(f)[(:, 0)]) == d[1](f)[(:, 0)]
        @test Diagonal()(f)[o...] == f[(:, 1), (:, 0)] - f[(:, 0), (:, -1)]
        # so a stencil along one axis must be lifted in more dimensions
        @test_throws ArgumentError d(f)[o...]
    end

    @testset "along several axes" begin
        x = ((:, 0), (:, 0), (:, 0))
        @test (@inferred Diagonal()[1, 2](f)[o...]) == Diagonal()(f)[o...]
        @test Diagonal()[2, 1](f)[o...] == f[(:, 0), (:, 1)] - f[(:, -1), (:, 0)]
        @test Diagonal()[3, 1](sin(f))[x...] == sin(f[(:, 0), (:, 0), (:, 1)]) - sin(f[(:, -1), (:, 0), (:, 0)])
        # every position is in the frame of its own axis
        y = ((↓, 1 // 2), (↑, -1 // 2), (:, 1 // 2))
        @test Diagonal()[1, 2](f)[y...] == f[(↓, 3 // 2), (↑, -1 // 2), (:, 1 // 2)] - f[(↓, 1 // 2), (↑, -3 // 2), (:, 1 // 2)]
        @test_throws ArgumentError Diagonal()[1, 3](f)[o...]
    end

    @testset "stencils of users" begin
        @test (@inferred Jump()[1](f)[o...]) == s[1](f)[o...]
        # the wall next to a position
        y = ((↓, 1 // 2), (↑, -1 // 2))
        @test Weighted()[1](f)[y...] == (1 // 2) * f[y...]
        @test Weighted()[2](f)[y...] == (1 // 2) * f[y...]
        # conditions on the arguments, and on the wall
        @test Upwind()[1](f, g)[(:, 0)] == ifelse(g[(:, 0)] > 0, f[(:, 0)] - f[(:, -1)], f[(:, 1)] - f[(:, 0)])
        @test Upwind()[1](f, g)[(↓, 0)] == f[(↓, 1)] - f[(↓, 0)]
        @test Upwind()[1](f, g)[(↑, 0)] == f[(↑, 0)] - f[(↑, -1)]
    end

    @testset "axes where the sample does not vary" begin
        wall = (1 // 2, ↓)
        # interpolations read the value, which is constant along the axis
        @test (@inferred Interpolate((-1 // 2, 1 // 2))[2](f)[wall...]) == f[wall...]
        @test InterpolateFrom(𝓈)[2](f)[wall...] == f[wall...]
        # and other stencils are not defined there, also those of users
        @test_throws ArgumentError s[2](f)[wall...]
        @test_throws ArgumentError Jump()[2](f)[wall...]
        @test_throws ArgumentError Diagonal()[1, 2](f)[wall...]
        @test Jump()[1](f)[wall...] == f[1, ↓] - f[0, ↓]
        # the derivatives of the domain on a wall are taken inside the trace
        @test trace(Jump()[2](f))[wall...] == f[1 // 2, (↓, 1 // 2)] - f[1 // 2, (↓, -1 // 2)]
    end
end
