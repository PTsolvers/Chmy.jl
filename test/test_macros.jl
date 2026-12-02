using Test
using Chmy

@testset "macros" begin
    scalars = @scalars a b @uniform(c)
    @test scalars == (a, b, c)
    @test scalars == (field(:a), field(:b), field(:c; uniform = true))

    u, v = @vectors p q
    @test (u, v) == (p, q)
    @test (p, q) == (field(:p, 1), field(:q, 1))

    tensors = @tensors 2 A @sym(S, R) @diag(D) @alt(K)
    @test tensors == (A, S, R, D, K)
    @test tensors == (
        field(:A, 2),
        field(:S, 2; symmetry = :sym),
        field(:R, 2; symmetry = :sym),
        field(:D, 2; symmetry = :diag),
        field(:K, 2; symmetry = :alt),
    )

    @test (@uniform @vectors w) == (field(:w, 1; uniform = true),)
    uniforms = @uniform begin
        @scalars x
        @tensors 2 @sym(T)
    end
    @test uniforms == (x, T)
    @test uniforms == (field(:x; uniform = true), field(:T, 2; symmetry = :sym, uniform = true))
    @test (@tensors 2 B @uniform(@diag(E))) == (field(:B, 2), field(:E, 2; symmetry = :diag, uniform = true))

    @test_throws ArgumentError @macroexpand @tensors R A
    @test_throws ArgumentError @macroexpand @scalars @sym(a)
    @test_throws ArgumentError @macroexpand @sym a
end
