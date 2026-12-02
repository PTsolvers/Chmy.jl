using Test
using Chmy
using Chmy: field

@testset "macros" begin
    scalars = @scalars a b @uniform(c)
    @test scalars == (a, b, c)
    @test scalars == (field(:a, ()), field(:b, ()), field(:c, (); uniform = true))

    u, v = @vectors p q
    @test (u, v) == (p, q)
    @test (p, q) == (field(:p, (𝒜,)), field(:q, (𝒜,)))

    tensors = @tensors 2 A @sym(S, R) @diag(D) @alt(K)
    @test tensors == (A, S, R, D, K)
    @test tensors == (
        field(:A, (𝒜, 𝒜)),
        field(:S, (𝒜, 𝒜); symmetry = :sym),
        field(:R, (𝒜, 𝒜); symmetry = :sym),
        field(:D, (𝒜, 𝒜); symmetry = :diag),
        field(:K, (𝒜, 𝒜); symmetry = :alt),
    )

    @test (@uniform @vectors w) == (field(:w, (𝒜,); uniform = true),)
    uniforms = @uniform begin
        @scalars x
        @tensors 2 @sym(T)
    end
    @test uniforms == (x, T)
    @test uniforms == (field(:x, (); uniform = true), field(:T, (𝒜, 𝒜); symmetry = :sym, uniform = true))
    @test (@tensors 2 B @uniform(@diag(E))) == (field(:B, (𝒜, 𝒜)), field(:E, (𝒜, 𝒜); symmetry = :diag, uniform = true))

    # the index spaces of the slots: one space for every slot, or one space per slot
    @test (@vectors y::𝒯 z) == (field(:y, (𝒯,)), field(:z, (𝒜,)))
    @test (@tensors 2 @uniform(g::(𝒯, 𝒯)) G::𝒜 @sym(H::𝒯) J::(𝒯, 𝒜)) == (
        field(:g, (𝒯, 𝒯); uniform = true),
        field(:G, (𝒜, 𝒜)),
        field(:H, (𝒯, 𝒯); symmetry = :sym),
        field(:J, (𝒯, 𝒜)),
    )
    ℰ = Components(:x, 3)
    @test (@vectors X::ℰ) == (field(:X, (ℰ,)),)

    @test_throws ArgumentError @macroexpand @tensors R A
    @test_throws ArgumentError @macroexpand @scalars @sym(a)
    @test_throws ArgumentError @macroexpand @sym a
    # a scalar has no slots, a target is a name, and the spaces fit the slots
    @test_throws ArgumentError @macroexpand @scalars a::𝒯
    @test_throws ArgumentError @macroexpand @vectors 1::𝒯
    @test_throws ArgumentError @tensors 2 M::(𝒯,)
    @test_throws ArgumentError @tensors 2 @sym(N::(𝒯, 𝒜))
end
