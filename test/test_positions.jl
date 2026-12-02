using Test
using Chmy
using Chmy: asposition, deepened, address, varying, Collapse, Open

@testset "positions" begin
    # positions are written as tuples of a frame and an offset, as offsets from the grid point of the kernel, or as
    # elements of the axis
    @test asposition((↓, 1 // 2)) == Coord(↓, 1 // 2)
    @test asposition(1) == Coord(:, 1)
    @test asposition(↑) == Collapsed(↑)
    @test asposition(:) == Collapsed(:)
    # offsets are multiples of 1//2
    @test_throws ArgumentError Coord(:, 1 // 3)
    # coordinates move along the axis
    @test Coord(↑, -1 // 2) + 1 == Coord(↑, 1 // 2)
    @test Coord(:, 0) - 1 // 2 == Coord(:, -1 // 2)
    # integer offsets are points, half-integer offsets are segments, and collapsed positions are at their element
    @test location(Coord(:, 1)) == 𝓅
    @test location(Coord(↓, 1 // 2)) == 𝓈
    @test location(Collapsed(↑)) == ↑
    @test sprint(show, (Coord(↓, 1 // 2), Coord(:, -1), Collapsed(↑), Collapsed(:), Collapsed(↓, 2))) == "((↓, 1//2), -1, ↑, :, ↓′′)"
end

@testset "walls" begin
    # the distance from the wall of the frame is measured into the domain, and is negative in the ghost region
    @test distance(Coord(↓, 1 // 2)) == 1 // 2
    @test distance(Coord(↓, -1 // 2)) == -1 // 2
    @test distance(Coord(↑, 1 // 2)) == -1 // 2
    @test distance(Coord(↑, 0)) == 0
    # positions that are not measured from a wall have no distance
    @test isnothing(distance(Coord(:, 1 // 2)))
    @test isnothing(distance(Collapsed(↓)))
    @test isghost(Coord(↑, 1))
    @test !isghost(Coord(↑, 0))
    @test !isghost(Coord(:, -5))
    @test map(frame, (Coord(↓, 1), Coord(:, 0), Collapsed(↑))) == (↓, :, :)
end

@testset "domains" begin
    x = (Coord(↓, -1 // 2), Collapsed(↓), Collapsed(:), Collapsed(↑, 1))
    # a sample varies along the axes with coordinates
    @test varying(x) == (1,)
    # one domain down, the walls of the sample hold the domain
    @test map(deepened, x) == (Coord(↓, -1 // 2), Collapsed(↓, 1), Collapsed(:), Collapsed(↑, 2))
    # one domain up, the walls of the domain are opened, and the walls holding it become its walls
    @test Open()(x) == (Coord(↓, -1 // 2), Coord(↓, 0), Collapsed(:), Collapsed(↑))
    @test Open()(map(deepened, x)) == x
    # a projection replaces the element of its axis, and keeps the depth of a position that is collapsed already
    @test Collapse(↑, 1)(x)[1] == Collapsed(↑)
    @test Collapse(↓, 4)(x)[4] == Collapsed(↓, 1)
    @test Collapse(:, 2)(x)[2] == Collapsed(:)
    @test_throws ArgumentError Collapse(↓, 5)(x)
    # samples store where the data are, whatever the domain
    @test map(address, x) == (Coord(↓, -1 // 2), ↓, :, ↑)
    # only walls have a depth
    @test_throws ArgumentError Collapsed(:, 1)
    @test_throws ArgumentError Collapsed(↓, -1)
end
