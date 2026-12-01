using Test
using Chmy
using Chmy: Kind
import LinearAlgebra

@testset "tensor components" begin
    @scalars a b c
    @vectors u v w
    @tensors 2 A B @sym(S) @alt(K) @diag(D)

    @testset "storage and indexing" begin
        uc = @inferred components(u, 2)
        @test isequal(entries(uc), (u[1], u[2]))
        for (leaf, kind, data) in (
                (A, Kind.None(), (A[1, 1], A[2, 1], A[1, 2], A[2, 2])),
                (S, Kind.Sym(), (S[1, 1], S[1, 2], S[2, 2])),
                (K, Kind.Alt(), (K[1, 2],)),
                (D, Kind.Diag(), (D[1, 1], D[2, 2])),
            )
            tc = @inferred components(leaf, 2)
            @test tensorkind(tc) == kind
            @test isequal(entries(tc), data)
            @test (@inferred tc[1, 1]) ==ₛ leaf[1, 1]
            @test (@inferred tc[2, 1]) ==ₛ leaf[2, 1]
        end
        identity = @inferred components(ℐ(2), 2)
        @test identity[1, 1] ==ₛ Literal(1)
        @test identity[1, 2] ==ₛ Literal(0)
        zero = @inferred components(𝒪(1), 2)
        @test isequal(entries(zero), (Literal(0), Literal(0)))
        @test_throws ArgumentError components(A, 2)[1]
        # a tensor of rank zero is its only entry
        @test (@inferred pack(I -> a, Kind.None(), 0, 2)) ==ₛ a
        @test_throws BoundsError uc[3]
    end

    @testset "expressions" begin
        # tensor-valued calls are evaluated with the component forms of their arguments
        product = @inferred components(A ⋅ B, 2)
        @test tensorkind(product) == Kind.None()
        @test product[1, 2] ==ₛ A[1, 1] * B[1, 2] + A[1, 2] * B[2, 2]
        @test tensorkind(components(sym(A), 2)) == Kind.Sym()
        @test (@inferred components(inv(A), 2)[1, 1]) ==ₛ A[2, 2] / (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])
        # components of calls not depending on the number of dimensions are read right away, and those depending on
        # it are kept
        @test (@inferred (A + B)[1, 2]) ==ₛ A[1, 2] + B[1, 2]
        @test (@inferred (A + B)[1, 2] - A[1, 2]) ==ₛ B[1, 2]
        @test (@inferred (a * u)[2]) ==ₛ a * u[2]
        @test (@inferred A'[1, 2]) ==ₛ A[2, 1]
        @test (@inferred sym(A)[2, 1]) ==ₛ (1 // 2) * (A[1, 2] + A[2, 1])
        @test (@inferred asym(A)[1, 1]) ==ₛ Literal(0)
        @test (@inferred diag(A)[2]) ==ₛ A[2, 2]
        @test (@inferred (u ⊗ v)[1, 2]) ==ₛ u[1] * v[2]
        @test (@inferred (sin.(u))[1]) ==ₛ sin(u[1])
        @test iscomp(@inferred (A ⋅ B)[1, 2])
        # scalar calls of tensors are evaluated in component form, also inside other terms
        @test (@inferred components(tr(A), 2)) ==ₛ A[1, 1] + A[2, 2]
        @test (@inferred components(a * tr(A), 2)) ==ₛ a * (A[1, 1] + A[2, 2])
        @test (@inferred components(tr(A) * u, 2)[1]) ==ₛ (A[1, 1] + A[2, 2]) * u[1]
        @test (@inferred components(tr(ℐ(2)), 3)) ==ₛ Literal(3)
        # terms in component form are returned unchanged
        scalar = sin(a) + b * u[1]
        @test (@inferred components(scalar, 2)) === scalar
        uc = components(u, 2)
        @test (@inferred components(uc, 2)) === uc
        # the indices of tensors in component form may range over other axes than those of the samples
        @test (@inferred components(components(u, 3), 2)) ==ₛ components(u, 3)
    end

    @testset "kind promotion and detection" begin
        Sc, Kc, Dc = components(S, 2), components(K, 2), components(D, 2)
        @test tensorkind(Sc + Dc) == Kind.Sym()
        @test tensorkind(Sc + Kc) == Kind.None()
        # the symmetry is detected from the canonical components
        Ac = components(A, 2)
        @test tensorkind(Ac + Ac') == Kind.Sym()
        @test tensorkind(Ac - Ac') == Kind.Alt()
        @test tensorkind(0 * Sc) == Kind.Diag()
        z = Literal(0)
        for (data, kind) in (
                (DTerm[a, b, b, c], Kind.Sym()),
                (DTerm[z, -a, a, z], Kind.Alt()),
                (DTerm[a, z, z, c], Kind.Diag()),
                (DTerm[a, b, c, a], Kind.None()),
            )
            tc = @inferred pack(reshape(data, 2, 2))
            @test tensorkind(tc) == kind
            @test isequal(DTerm[tc[i, j] for i in 1:2, j in 1:2], reshape(data, 2, 2))
        end
    end

    @testset "arithmetic and contractions" begin
        # operations on tensors in component form are evaluated right away
        uc, vc, wc = components(u, 2), components(v, 2), components(w, 2)
        Ac, Bc = components(A, 2), components(B, 2)
        for (input, expected) in (
                (-vc, -v[1]),
                (uc - vc, u[1] - v[1]),
                (uc + vc + wc, u[1] + v[1] + w[1]),
                (a * vc, a * v[1]),
                (vc / a, v[1] / a),
                (vc // a, v[1] // a),
                (vc ÷ a, v[1] ÷ a),
                ((Ac + Bc) ⋅ vc, (A[1, 1] + B[1, 1]) * v[1] + (A[1, 2] + B[1, 2]) * v[2]),
                (uc ⋅ Ac, u[1] * A[1, 1] + u[2] * A[2, 1]),
            )
            @test input[1] ==ₛ expected
        end
        @test (@inferred uc ⋅ vc) ==ₛ u[1] * v[1] + u[2] * v[2]
        product = @inferred Ac ⋅ Bc
        @test product[1, 2] ==ₛ A[1, 1] * B[1, 2] + A[1, 2] * B[2, 2]
        outer = @inferred uc ⊗ vc
        @test outer[1, 2] ==ₛ u[1] * v[2]
        @test (@inferred Ac ⊡ Bc) ==ₛ A[1, 1] * B[1, 1] + A[2, 1] * B[2, 1] + A[1, 2] * B[1, 2] + A[2, 2] * B[2, 2]

        cross = @inferred components(u, 3) × components(v, 3)
        @test cross[1] ==ₛ u[2] * v[3] - u[3] * v[2]
        @test cross[2] ==ₛ u[3] * v[1] - u[1] * v[3]
        @test cross[3] ==ₛ u[1] * v[2] - u[2] * v[1]
        @test_throws ArgumentError uc × vc
    end

    @testset "matrix operations" begin
        matrix = [4 1; 2 3]
        tc = pack(matrix)
        @test value(@inferred tr(tc)) == LinearAlgebra.tr(matrix)
        diagonal = @inferred diag(tc)
        @test [value(diagonal[i]) for i in 1:2] == LinearAlgebra.diag(matrix)
        for (op, expected) in (
                (transpose, transpose(matrix)),
                (sym, (matrix + transpose(matrix)) / 2),
                (asym, (matrix - transpose(matrix)) / 2),
                (gram, transpose(matrix) * matrix),
                (cogram, matrix * transpose(matrix)),
                (inv, LinearAlgebra.inv(matrix)),
            )
            result = @inferred op(tc)
            @test [value(result[i, j]) for i in 1:2, j in 1:2] ≈ expected
        end

        complex_matrix = [1 + im 2 - im; 3 + 2im 4 - im]
        complex_tc = pack(complex_matrix)
        transposed = @inferred adjoint(complex_tc)
        @test value(transposed[1, 2]) == complex_matrix[2, 1]
    end

    @testset "dimension-specific determinant, cofactor, and adjugate" begin
        matrix = [4 1 2; 0 3 1; 2 0 5]
        for dims in 1:3
            m = matrix[1:dims, 1:dims]
            tc = pack(m)
            @test value(@inferred det(tc)) ≈ LinearAlgebra.det(m)
            cofactor = @inferred cof(tc)
            @test [value(cofactor[i, j]) for i in 1:dims, j in 1:dims] ≈ LinearAlgebra.det(m) * transpose(LinearAlgebra.inv(m))
            adjugate = @inferred adj(tc)
            @test [value(adjugate[i, j]) for i in 1:dims, j in 1:dims] ≈ LinearAlgebra.det(m) * LinearAlgebra.inv(m)
        end
    end
end
