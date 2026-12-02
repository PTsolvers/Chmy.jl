using Test
using Chmy
using Chmy: askey

@testset "nonuniforms" begin
    @scalars f g
    @uniform @scalars a
    @vectors u
    s = StaggeredCentralDifference()
    divg, grad = Divergence(s), Gradient(s)

    nu = @inferred nonuniforms(divg(grad(f)), 0, 0)
    @test nu.position == (Coord(:, 0), Coord(:, 0))
    @test map(first, nu.samples) == [askey(f)]
    @test issetequal(
        last(only(nu.samples)),
        [(Coord(:, x), Coord(:, y)) for (x, y) in ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))],
    )
    # each component is a field of its own
    nu = Dict(nonuniforms(divg(u), 1 // 2, 1 // 2).samples)
    @test issetequal(nu[askey(u[1])], [(Coord(:, 1), Coord(:, 1 // 2)), (Coord(:, 0), Coord(:, 1 // 2))])
    @test issetequal(nu[askey(u[2])], [(Coord(:, 1 // 2), Coord(:, 1)), (Coord(:, 1 // 2), Coord(:, 0))])
    # coordinates and uniform terms are not fields
    @test map(first, nonuniforms(a * ξ¹ * f, 0).samples) == [askey(f)]
    # samples next to a wall are in the frame of the wall, and samples on a wall are at its element
    @test issetequal(last(only(nonuniforms(divg(grad(f)), (↓, 1 // 2)).samples)), [(Coord(↓, x),) for x in (-1 // 2, 1 // 2, 3 // 2)])
    @test last(only(nonuniforms(f, 0, ↓).samples)) == [(Coord(:, 0), ↓)]

    @test sprint(show, nonuniforms(f + g, 0, 0)) == "Nonuniforms(f, g) at [0, 0]"
    # the stencil of every field is drawn on the staggered grid
    drawn = sprint(show, MIME"text/plain"(), nonuniforms(divg(grad(f)) + g, 0, 0))
    @test startswith(drawn, "Nonuniforms at [0, 0]:")
    @test all(label -> occursin(label, drawn), ("variable", "stencil", "all", " f ", " g "))
    # also at an output position on a wall
    @test startswith(sprint(show, MIME"text/plain"(), nonuniforms(grad(f)[1], 1 // 2, ↓)), "Nonuniforms at [1//2, ↓]:")
end
