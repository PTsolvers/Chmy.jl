using Test
using Chmy
using Chmy: apply, evaluate, samples

# two functions with the same name
module Linear
    viscosity(x) = x
end
module Quadratic
    viscosity(x) = x^2
end

@testset "scalars" begin
    @scalars f g
    @uniform @scalars a
    x, y, z = f[(:, 0)], g[(:, 1 // 2)], a[]

    @testset "numbers" begin
        # integers, rationals and integer-valued floats are exact
        @test Scalar(2.0) == Scalar(2) == Scalar(2 // 1) == Scalar(2.0 + 0.0im)
        @test Scalar(-0.0) == Scalar(0)
        @test Scalar(0.5) != Scalar(1 // 2)
        # other numbers keep their type, and booleans are kept, so that conditions stay valid
        @test Scalar(0.5f0).head.value === 0.5f0
        @test Scalar(1.0e30).head.value === 1.0e30
        @test Scalar(true).head.value === true
        @test_throws InexactError Scalar(big(typemax(Int)) + 1)
        # irrationals are kept as they are, so that they take the type of the data in a kernel
        @test sprint(show, π * x + π) == "π + π * f[0]"
        @test Scalar(π) / Scalar(π) == Scalar(1)
        # functions of numbers are evaluated
        @test (@inferred sqrt(Scalar(4))) == Scalar(2)
        @test sin(Scalar(π)) == Scalar(0)
        @test_throws DivideError Scalar(1) / Scalar(0)
        @test sin(Scalar(0)) == Scalar(0)
        @test Scalar(1) / Scalar(2) == Scalar(1 // 2)
        @test (Scalar(1) < Scalar(2)) == Scalar(true)
    end

    @testset "canonical form" begin
        # like terms are collected, whatever the order of the operations
        @test (@inferred x + y) == y + x
        @test x + x == 2x
        @test x - x == Scalar(0)
        @test 2 * (x + y) - x == x + 2y
        @test (x + y) + z == x + (y + z)
        @test x + 0 == x
        @test -(-x) == x
        # and the powers of like factors
        @test (@inferred x * y) == y * x
        @test x * x == x^2
        @test x / x == Scalar(1)
        @test (x * y)^2 / x == x * y^2
        @test (2x)^2 == 4 * x^2
        @test x^0.5 * x^1.5 == x^2
        @test x / 2 == (1 // 2) * x
        @test 0 * x == Scalar(0)
        @test 1 * x == x
        @test_throws DivideError x / (y - y)
        # inexact coefficients are collected like exact ones
        @test 0.5 * x * y == x * y * 0.5
        @test (0.5x) / x == Scalar(0.5)
        # a power that is not an integer does not distribute over a product or a power: `(a ^ 2) ^ (1//2)` is `|a|`
        @test (x^2)^(1 // 2) != x
        @test (x * y)^0.5 != x^0.5 * y^0.5
        @test (2x)^(1 // 2) != Scalar(2)^(1 // 2) * x^(1 // 2)
        # until it becomes an integer again
        @test ((x * y)^(3 // 2))^2 == x^3 * y^3
        @test ((2x + 2y)^0.5)^4 == 4 * (x + y)^2
        # products of sums are not expanded, and the common factor of a sum is taken out of a product
        @test (x + y) * (x - y) != x^2 - y^2
        @test (x + y) * (x - y) == (x - y) * (x + y)
        @test x * (y - z) == -x * (z - y)
        @test (2x + 2y) * z == 2 * (x + y) * z
        @test (x - y)^2 == (y - x)^2
    end

    @testset "functions" begin
        @test (@inferred sin(x)) == sin(x)
        @test sin(x) != cos(x)
        @test max(x, 1) == max(x, Scalar(1))
        @test x^y == x^y
        @test x^Scalar(2) == x^2
        # conditions are symbolic, and a condition that is a number selects its branch
        @test (@inferred ifelse(x > 0, x, -x)) == ifelse(x > 0, x, -x)
        @test ifelse(Scalar(true), x, y) == x
        @test ifelse(Scalar(1) > 2, x, y) == y
        # functions with the same name are different, and their order does not depend on the order of the operations
        l, q = apply(Linear.viscosity, x), apply(Quadratic.viscosity, x)
        @test l != q
        @test l + q + y == y + q + l
        @test l * q == q * l
    end

    @testset "evaluation" begin
        env(h) = h.name === :f ? 3.0 : h.name === :g ? 2.0 : 5.0
        @test evaluate(x * y^2 / (z + 1) - 1, env) == 3.0 * 4.0 / 6.0 - 1
        @test evaluate(ifelse(x > y, x, y), env) == 3.0
        @test evaluate(((y - x)^2)^0.5, env) == 1.0
        @test evaluate(x / π, env) ≈ 3 / π
        @test map(h -> h.name, samples(x * y + sin(x))) == [:f, :g]
    end

    @testset "printing" begin
        # the terms of a sum with the same magnitude of the coefficient are grouped
        @test sprint(show, (x - y) / 2) == "1//2 * (f[0] - g[1//2])"
        @test sprint(show, 2x + 2y - z + 1) == "-a + 2 * (f[0] + g[1//2]) + 1"
        @test sprint(show, -x - y) == "-f[0] - g[1//2]"
        # negative powers are in the denominator
        @test sprint(show, x * y^2 / (z * sin(x))) == "f[0] * g[1//2] ^ 2 / (a * sin(f[0]))"
        @test sprint(show, 1 / x) == "1 / f[0]"
        @test sprint(show, 2 / x - 3x / y) == "2 / f[0] - 3 * f[0] / g[1//2]"
        # powers associate to the right, and a negative base is parenthesized
        @test sprint(show, (x^y)^z) == "(f[0] ^ g[1//2]) ^ a"
        @test sprint(show, x^(y^z)) == "f[0] ^ g[1//2] ^ a"
        @test sprint(show, Scalar(-2)^x) == "(-2) ^ f[0]"
        @test sprint(show, (x^2)^(1 // 2)) == "(f[0] ^ 2) ^ (1//2)"
        # operators that bind like a product are parenthesized in a product
        @test sprint(show, y * ((x > 0) & (z > 0))) == "g[1//2] * ((f[0] > 0) & (a > 0))"
        @test sprint(show, (x + y)^2 * z) == "a * (f[0] + g[1//2]) ^ 2"
        @test sprint(show, ifelse(x > 0, x, max(y, 1))) == "ifelse(f[0] > 0, f[0], max(g[1//2], 1))"
    end
end
