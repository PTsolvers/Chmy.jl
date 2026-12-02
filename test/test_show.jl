using Test
using Chmy

# a field read at offsets from a point, as its samples are printed
struct Shifted
    data::Vector{Float64}
    point::Int
end
Base.getindex(s::Shifted, k) = s.data[s.point + Int(k)]

@testset "printing" begin
    @scalars f g
    @uniform @scalars a
    @vectors u v
    @tensors 2 A
    d = StaggeredCentralDifference()
    grad, divg = Gradient(d), Divergence(d)

    @testset "terms" begin
        # terms print as they are written, with the parentheses that the precedence requires
        @test sprint(show, divg(f * grad(g))) == "divg(f * grad(g))"
        @test sprint(show, -f * ℐ(2) + 2a * sym(grad(u))) == "-f * ℐ(𝒜) + 2 * a * sym(grad(u))"
        @test sprint(show, (f + g) * (f - g) / a^2) == "(f + g) * (f - g) / a ^ 2"
        @test sprint(show, f - (g - a)) == "f - (g - a)"
        @test sprint(show, A ⋅ u + u × v) == "A ⋅ u + u × v"
        @test sprint(show, (u ⊗ v)' ⊡ A) == "(u ⊗ v)' ⊡ A"
        @test sprint(show, A[1, 2] + inv(A)[2, 1]) == "A[1, 2] + inv(A)[2, 1]"
        @test sprint(show, sin.(A) .+ 1) == "sin.(A) .+ 1"
        @test sprint(show, ifelse(f > 0, f, max(g, 1))) == "ifelse(f > 0, f, max(g, 1))"
        # powers associate to the right, and comparisons do not associate
        @test sprint(show, (-f)^2 + (f^g)^a + f^(g^a)) == "(-f) ^ 2 + (f ^ g) ^ a + f ^ g ^ a"
        @test sprint(show, (-u) .^ 2) == "(-u) .^ 2"
        @test sprint(show, ifelse((f < g) & (g < a), f, g)) == "ifelse((f < g) & (g < a), f, g)"
        # derivatives print with their order and their axes
        @test sprint(show, d[1](f) + Interpolate(2, -1:1)[2](g)) == "∂₁(f) + ∂²₂(g)"
        @test sprint(show, trace(f) * 𝐧 + Project(↓, 1)(u)) == "trace(f) * 𝐧 + Project(↓, 1)(u)"
        @test sprint(show, interpolate(u, Grids.MAC)[1]) == "interpolate(u)[1]"
        @test sprint(show, ξ¹ * 𝒫 + 𝒪(2) + pack([f 1; 0 g], 𝒯, 𝒜)) == "ξ¹ * 𝒫 + 𝒪 + [[f, 1], [0, g]]"
        @test sprint(show, ℐ(𝒟, 𝒜) ⋅ ℐ(𝒯)) == "ℐ(𝒟, 𝒜) ⋅ ℐ(𝒯)"
        # an override prints as the overridden term
        @test sprint(show, override(f, WallValue(1)) + g) == "f + g"
        # the slots of a term
        @test sprint(show, MIME"text/plain"(), grad(u)) == "Tensor term with the slots (𝒯, 𝒜):\n grad(u)"
        @test sprint(show, MIME"text/plain"(), divg(u)) == "Scalar term:\n divg(u)"
        @test sprint(show, trace(grad(trace(grad(f)))).slots) == "(𝒟, trace(𝒟))"
    end

    @testset "the printed form has the value of the scalar" begin
        F, G, A = [0.3, 1.7, 2.9, 4.1, 5.3], [1.1, 0.7, 2.3, 3.1, 0.9], 1.9
        x(k) = f[(:, k)]
        y(k) = g[(:, k)]
        α = a[]
        env(h) = h.name === :a ? A : (h.name === :f ? F : G)[3 + Int(only(h.x).offset)]
        # the names of the fields as they are printed
        scope = Module()
        Core.eval(scope, :(f = $(Shifted(F, 3)); g = $(Shifted(G, 3)); a = $A))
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
                -(x(0) - y(0))^2 / (-α),
                (x(0)^y(0))^α - x(0)^(y(0)^α),
                1 / (0.5 * x(0)) + 2 / x(1) - 3 * x(0) / y(0),
                y(0) * ((x(0) > 0) & (α > 0)) + ((y(1) - x(0))^2)^0.5,
            )
            @test Core.eval(scope, Meta.parse(sprint(show, s))) ≈ Chmy.evaluate(s, env)
        end
    end

    @testset "samples" begin
        # samples print as they are written, in the canonical order, and the terms with the same magnitude of the
        # coefficient other than one are grouped
        @test sprint(show, divg(grad(f))[(↓, 1 // 2), 1 // 2]) ==
            "f[(↓, -1//2), 1//2] + f[(↓, 1//2), -1//2] - 4 * f[(↓, 1//2), 1//2] + f[(↓, 1//2), 3//2] + f[(↓, 3//2), 1//2]"
        @test sprint(show, divg(grad(f))[(:, 0)]) == "f[-1] - 2 * f[0] + f[1]"
        @test sprint(show, CentralDifference()[1](f)[(:, 0)]) == "1//2 * (f[1] - f[-1])"
        @test sprint(show, (ξ¹ * u[1])[(↑, -1 // 2), ↓]) == "u[1][(↑, -1//2), ↓] * (ξ¹[(↑, 0)] - 1//2)"
        @test sprint(show, (a * f)[↓, :]) == "a * f[↓, :]"
    end
end
