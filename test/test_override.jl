using Test
using Chmy
using Chmy: Predicate, DefaultRegion, Conormal, Line, candidates, matches, askey

# a rule written by a user: a penalty weighted by the distance from the wall, on the samples next to it
struct Penalty <: BoundaryRule end
Chmy.boundary_rule(::Penalty, u, (δ,), i) = distance(i) > 1 ? u(i) : u(i) + δ(i) / (1 + 2 * distance(i))

@testset "predicates" begin
    # a ghost segment by the left wall, on the bottom wall
    x = (Coord(↓, -1 // 2), Coord(↓, 0))
    left, bottom = Line(x, 1), Line(x, 2)
    # a predicate matches a wall, the region of the sample next to it, and the component
    @test matches(Predicate(LeftWall, Ghost, ()), (), left)
    @test !matches(Predicate(LeftWall, Ghost, ()), (), bottom)
    @test !matches(Predicate(BottomWall, Ghost, ()), (), bottom)
    @test matches(Predicate(BottomWall, Boundary, ()), (), bottom)
    @test !matches(Predicate(AnyWall, Interior, ()), (), left)
    # without a region, the wall and the ghosts
    @test matches(Predicate(AnyWall, DefaultRegion(), ()), (), left)
    @test matches(Predicate(AnyWall, DefaultRegion(), ()), (), bottom)
    # the component along the normal of the wall, and the others
    @test matches(Predicate(LeftWall, Ghost, (Conormal(),)), (1,), left)
    @test !matches(Predicate(LeftWall, Ghost, (Conormal(),)), (2,), left)
    @test matches(Predicate(LeftWall, Ghost, (𝐭,)), (2,), left)
    @test matches(Predicate(LeftWall, Ghost, (Conormal(), :)), (1, 2), left)

    # the walls of a box with `n` axes matched by a pattern
    walls(p, n) = [(a, s) for a in 1:n for s in (↓, ↑) if matches(p, a, s, n)]
    @test walls(AnyWall, 2) == [(1, ↓), (1, ↑), (2, ↓), (2, ↑)]
    @test walls(LeftWall, 3) == [(1, ↓)]
    @test walls(RightWall, 1) == [(1, ↑)]
    # the last axis points up
    @test walls(BottomWall, 2) == [(2, ↓)]
    @test walls(TopWall, 3) == [(3, ↑)]
    @test walls(BottomWall, 1) == []
    @test walls(BackWall, 3) == [(2, ↓)]
    @test walls(FrontWall, 3) == [(2, ↑)]
    @test walls(BackWall, 2) == []
    @test walls(Wall(2, ↑), 3) == [(2, ↑)]
    @test walls(AlongAxis(1), 2) == [(1, ↓), (1, ↑)]
    @test walls(LeftWall | TopWall, 2) == [(1, ↓), (2, ↑)]
    @test walls(AlongAxis(1) & !LeftWall, 2) == [(1, ↑)]
end

@testset "candidates" begin
    x = (Coord(↓, 0), Coord(↑, 0))
    walls = Predicate(AnyWall, Boundary, ())
    # every wall next to the sample takes its first matching predicate, ordered by the predicate
    @test candidates((walls,), (), x) == [(1, 1), (1, 2)]
    @test candidates((Predicate(TopWall, Boundary, ()), walls), (), x) == [(1, 2), (2, 1)]
    # a later predicate of the same wall is shadowed
    @test candidates((walls, Predicate(LeftWall, Boundary, ())), (), x) == [(1, 1), (1, 2)]
    # no walls next to coordinates relative to the grid point, or to collapsed positions
    @test candidates((walls,), (), (Coord(:, 0), Coord(:, 0))) == []
    @test candidates((walls,), (), (Collapsed(↓), Collapsed(↑))) == []
end

@testset "override" begin
    @scalars u v
    @uniform @scalars p q
    o = ((:, 0), (:, 0))

    @testset "regions" begin
        # not overridden in the frame of the grid point
        @test (@inferred override(u, LeftWall => Add(p))[o...]) == u[o...]
        # without a region, a predicate matches the wall and the ghosts
        ũ = override(u, LeftWall => Add(p))
        @test ũ[(↓, -1), (:, 0)] == u[(↓, -1), (:, 0)] + p[]
        @test ũ[(↓, 0), (:, 0)] == u[(↓, 0), (:, 0)] + p[]
        @test ũ[(↓, 1), (:, 0)] == u[(↓, 1), (:, 0)]
        # the regions are the signs of the distance into the domain
        @test override(u, (LeftWall, Ghost) => Add(p))[(↓, 0), (:, 0)] == u[(↓, 0), (:, 0)]
        @test override(u, (LeftWall, Boundary) => Add(p))[(↓, -1), (:, 0)] == u[(↓, -1), (:, 0)]
        @test override(u, (RightWall, Interior) => Add(p))[(↑, -1), (:, 0)] == u[(↑, -1), (:, 0)] + p[]
        @test override(u, (RightWall, Interior) => Add(p))[(↑, 0), (:, 0)] == u[(↑, 0), (:, 0)]
        # collapsed positions have no distance from a wall
        @test override(u, (LeftWall, Boundary) => Add(p))[↓, (:, 0)] == u[↓, (:, 0)]
    end

    @testset "rules" begin
        # only the bottom wall is next to the sample, so the left predicate never applies
        x = ((:, 0), (↓, 0))
        @test override(u, (LeftWall, Boundary) => Add(p), (BottomWall, Boundary) => Add(q))[x...] == u[x...] + q[]
        # a term or a number that is not a rule call replaces the overridden term; the data are terms of the wall, and
        # the domain is read there with a trace
        @test override(u, Boundary => v)[x...] == v[(:, 0), ↓]
        @test override(u, Boundary => trace(v))[x...] == v[x...]
        @test override(u, Boundary => 0)[x...] == Scalar(0)
        @test override(1, Boundary => Scale(1 // 2))[x...] == Scalar(1 // 2)
        # data in expressions, and with stencils along the wall
        D = StaggeredCentralDifference()
        w = ((↓, 0), (:, 1 // 2))
        @test override(u, (LeftWall, Boundary) => 2v * trace(u))[w...] == 2 * v[↓, (:, 1 // 2)] * u[w...]
        @test override(u, (LeftWall, Boundary) => D[2](v))[w...] == v[↓, (:, 1)] - v[↓, (:, 0)]
        @test_throws ArgumentError override(u, (LeftWall, Boundary) => D[1](v))[w...]
        # a single value for the whole wall
        @test override(u, (LeftWall, Boundary) => Project(:, 2)(v))[w...] == v[↓, :]
        # a sample on the wall is overridden through stencils
        @test D[2](override(u, (BottomWall, Boundary) => Add(q)))[(:, 1 // 2), (↓, 1 // 2)] == u[(:, 1 // 2), (↓, 1)] - (u[(:, 1 // 2), (↓, 0)] + q[])
        @test D[2](override(u, (TopWall, Boundary) => Add(q)))[(:, 1 // 2), (↑, -1 // 2)] == (u[(:, 1 // 2), (↑, 0)] + q[]) - u[(:, 1 // 2), (↑, -1)]
        # a rule of a user that reads the distance from the wall
        r = override(u, (LeftWall, Interior) => Penalty()(p - trace(v)))
        @test r[(↓, 1 // 2), (:, 0)] == u[(↓, 1 // 2), (:, 0)] + (p[] - v[(↓, 0), (:, 0)]) / 2
        @test r[(↓, 3 // 2), (:, 0)] == u[(↓, 3 // 2), (:, 0)]
        @test_throws ArgumentError override(u, 1 => 0)
    end

    @testset "several walls" begin
        c = ((↓, 0), (↓, 0))
        r = u[c...]
        # the rules of the walls next to a sample compose in the order of the predicates, the first one outermost
        @test override(u, (LeftWall, Boundary) => Add(p), (BottomWall, Boundary) => Scale(2))[c...] == 2r + p[]
        @test override(u, (BottomWall, Boundary) => Scale(2), (LeftWall, Boundary) => Add(p))[c...] == 2 * (r + p[])
        # a predicate applies once for every wall that it matches
        c3 = ((↑, 0), (↓, 0), (↑, 0))
        @test override(u, Boundary => Add(p))[c3...] == u[c3...] + 3 * p[]
    end
end

@testset "wall rules" begin
    @scalars u
    @uniform @scalars g gL gB uL ĝ α β
    G = g[]

    # a ghost segment: the wall is half a cell away, the mirror sample half a cell inside
    @test (@inferred override(u, LeftWall => WallValue(g))[(↓, -1 // 2)]) == 2G - u[(↓, 1 // 2)]
    @test override(u, RightWall => WallValue(g))[(↑, 1 // 2)] == 2G - u[(↑, -1 // 2)]
    # a ghost point, and the wall point
    @test override(u, LeftWall => WallValue(g))[(↓, -1)] == 2G - u[(↓, 1)]
    @test override(u, LeftWall => WallValue(g))[(↓, 0)] == G
    # deeper ghosts extrapolate from their mirror image
    @test override(u, LeftWall => WallValue(g))[(↓, -3 // 2)] == 2G - u[(↓, 3 // 2)]
    # and from more points inside the domain
    @test override(u, LeftWall => WallValue(g; npoints = 2))[(↓, -1 // 2)] == (8 // 3) * G - 2u[(↓, 1 // 2)] + (1 // 3) * u[(↓, 3 // 2)]
    # the data are read on the wall, at both walls
    @test override(u, LeftWall => WallValue(cos(ξ¹)))[(↓, -1 // 2)] == 2 - u[(↓, 1 // 2)]
    @test override(u, RightWall => WallValue(cos(ξ¹)))[(↑, 1 // 2)] == 2cos(ξ¹[(↑, 0)]) - u[(↑, -1 // 2)]
    # an outward derivative gives the same expression at both walls, and is one-sided on the wall
    @test override(u, WallDerivative(g))[(↓, -1 // 2)] == u[(↓, 1 // 2)] + G
    @test override(u, WallDerivative(g))[(↑, 1 // 2)] == u[(↑, -1 // 2)] + G
    @test override(u, WallDerivative(g))[(↓, -1)] == u[(↓, 1)] + 2G
    @test override(u, WallDerivative(g))[(↓, 0)] == u[(↓, 1)] + G
    # a Robin condition `αu + β∂ₙu = g`, the same at both walls
    robin(v) = G / (α[] / 2 + β[]) - (α[] / 2 - β[]) / (α[] / 2 + β[]) * v
    @test override(u, WallData(g, α, β))[(↓, -1 // 2)] == robin(u[(↓, 1 // 2)])
    @test override(u, WallData(g, α, β))[(↑, 1 // 2)] == robin(u[(↑, -1 // 2)])
    # one point determines a constraint up to the first derivative
    @test_throws ArgumentError override(u, WallData(g, 0, 0, 1))
    @test_throws ArgumentError WallData(g, 1; npoints = 0)
    # inside the domain the wall rules throw
    @test_throws ArgumentError override(u, (LeftWall, Interior) => WallValue(g))[(↓, 1 // 2)]
    # a diagonal ghost: the left rule moves the sample inside, where the bottom rule applies
    ũ = override(u, LeftWall => WallValue(gL), BottomWall => WallValue(gB))
    @test ũ[(↓, -1 // 2), (↓, -1 // 2)] == 2 * gL[] - (2 * gB[] - u[(↓, 1 // 2), (↓, 1 // 2)])

    # the laplacian next to the wall with a zero outward derivative, at both walls
    D = StaggeredCentralDifference()
    Δ(x) = Divergence(D)(Gradient(D)(x))
    ũ = override(u, WallDerivative(0))
    @test Δ(ũ)[(↓, 1 // 2)] == u[(↓, 3 // 2)] - u[(↓, 1 // 2)]
    @test Δ(ũ)[(↑, -1 // 2)] == u[(↑, -3 // 2)] - u[(↑, -1 // 2)]
    # or with a zero normal flux on the wall
    q̃ = override(Gradient(D)(u), (Boundary, 𝐧) => 0)
    @test Divergence(D)(q̃)[(↓, 1 // 2)] == u[(↓, 3 // 2)] - u[(↓, 1 // 2)]
    # the laplacian in the corner cell
    ũ = override(u, LeftWall => WallValue(uL), WallDerivative(ĝ))
    c = ((↓, 1 // 2), (↓, 1 // 2))
    @test (@inferred Δ(ũ)[c...]) == u[(↓, 3 // 2), (↓, 1 // 2)] + u[(↓, 1 // 2), (↓, 3 // 2)] - 4 * u[c...] + 2 * uL[] + ĝ[]
end

@testset "tensors" begin
    @vectors V t v
    @tensors 2 σ
    @uniform @scalars g h β
    # the bottom and the top wall
    x, y = ((:, 0), (↓, 0)), ((:, 0), (↑, 0))

    @testset "vectors" begin
        # the slot matched by `𝐧` is contracted with the outward conormal, so the component changes sign at the lower
        # wall
        V̄ = override(V, (Boundary, 𝐧) => WallValue(g))
        @test V̄[2][x...] == -g[]
        @test V̄[2][y...] == g[]
        @test V̄[1][x...] == V[1][x...]
        @test override(V, (Boundary, 𝐧) => g)[2][x...] == -g[]
        # a later predicate applies to the components that the earlier one does not match
        V̄ = override(V, (BottomWall, Boundary, 𝐧) => WallValue(g), (BottomWall, Boundary, 𝐭) => Add(h))
        @test V̄[1][x...] == V[1][x...] + h[]
        @test V̄[2][x...] == -g[]
        # without a tensor pattern, scalar data apply to every component as they are
        V̄ = override(V, (BottomWall, Boundary) => WallValue(g))
        @test V̄[1][x...] == g[]
        @test V̄[2][x...] == g[]
    end

    @testset "rank 2" begin
        # vector data are indexed by the free slot, and are terms of the wall
        σ̄ = override(σ, (Ghost, (𝐧, :)) => WallValue(t))
        @test σ̄[2, 1][(:, 1 // 2), (↑, 1 // 2)] == 2 * t[1][(:, 1 // 2), ↑] - σ[2, 1][(:, 1 // 2), (↑, -1 // 2)]
        @test σ̄[2, 1][(:, 1 // 2), (↓, -1 // 2)] == -2 * t[1][(:, 1 // 2), ↓] - σ[2, 1][(:, 1 // 2), (↓, 1 // 2)]
        @test σ̄[2, 2][(:, 1 // 2), (↓, -1 // 2)] == -2 * t[2][(:, 1 // 2), ↓] - σ[2, 2][(:, 1 // 2), (↓, 1 // 2)]
        # the traces of fields of the domain
        σ̄ = override(σ, (Ghost, (𝐧, :)) => WallValue(trace(t)))
        @test σ̄[2, 1][(:, 1 // 2), (↑, 1 // 2)] == 2 * t[1][(:, 1 // 2), (↑, 0)] - σ[2, 1][(:, 1 // 2), (↑, -1 // 2)]
        # the components that the pattern does not match are not overridden
        @test σ̄[1, 2][(:, 1 // 2), (↓, -1 // 2)] == σ[1, 2][(:, 1 // 2), (↓, -1 // 2)]
    end

    @testset "stokes" begin
        @scalars P
        @uniform @scalars η
        grad = Gradient(StaggeredCentralDifference())
        # no penetration on the bottom wall
        V̄ = override(V, (BottomWall, Boundary, 𝐧) => 0)
        τ = -P * ℐ(2) + 2η * sym(grad(V̄))
        # free slip on the bottom wall, free surface on the top wall
        τ̄ = override(τ, (BottomWall, Boundary, (𝐧, 𝐭)) => WallValue(0), (TopWall, (𝐧, :)) => WallValue(𝒪(1)))
        @test τ̄[2, 1][x...] == Scalar(0)
        @test τ̄[1, 1][x...] == τ[1, 1][x...]
        # the ghost value mirrors the value inside the domain
        @test τ̄[2, 2][(:, 1 // 2), (↑, 1 // 2)] == -τ[2, 2][(:, 1 // 2), (↑, -1 // 2)]
    end

    @testset "the conormal in the data" begin
        @uniform @vectors W
        # the conormal points outwards, so the normal component of an ambient vector is the same at both walls
        V̄ = override(V, (Boundary, 𝐧) => WallValue(W ⋅ 𝐧))
        @test V̄[2][x...] == W[2][x...]
        @test V̄[2][y...] == W[2][y...]
        # a vector along the conormal
        V̄ = override(V, Boundary => WallValue(g * 𝐧))
        @test V̄[2][x...] == -g[]
        @test V̄[2][y...] == g[]
        @test V̄[1][x...] == Scalar(0)
        # partial slip: the tangential traction is proportional to the tangential velocity, a tangent vector
        σ̄ = override(σ, (Ghost, (𝐧, 𝐭)) => WallValue(β * (𝒫 ⋅ trace(v))))
        @test σ̄[2, 1][(:, 1 // 2), (↓, -1 // 2)] == -2 * β[] * v[1][(:, 1 // 2), (↓, 0)] - σ[2, 1][(:, 1 // 2), (↓, 1 // 2)]
        @test σ̄[2, 1][(:, 1 // 2), (↑, 1 // 2)] == 2 * β[] * v[1][(:, 1 // 2), (↑, 0)] - σ[2, 1][(:, 1 // 2), (↑, -1 // 2)]
        @test σ̄[1, 2][(↓, -1 // 2), (:, 1 // 2)] == -2 * β[] * v[2][(↓, 0), (:, 1 // 2)] - σ[1, 2][(↓, 1 // 2), (:, 1 // 2)]
        # the tangential part of a vector
        vᵗ = trace(v) - (trace(v) ⋅ 𝐧) * 𝐧
        V̄ = override(V, (Boundary, :) => vᵗ)
        @test V̄[1][x...] == v[1][x...]
        @test V̄[2][x...] == Scalar(0)
        # in 3D, every tangential component has its own datum
        σ̄ = override(σ, (BottomWall, Ghost, (𝐧, 𝐭)) => WallValue(β * (𝒫 ⋅ trace(v))))
        for c in (1, 2)
            @test σ̄[3, c][(:, 1 // 2), (:, 1 // 2), (↓, -1 // 2)] ==
                -2 * β[] * v[c][(:, 1 // 2), (:, 1 // 2), (↓, 0)] - σ[3, c][(:, 1 // 2), (:, 1 // 2), (↓, 1 // 2)]
        end
    end

    @testset "spaces of the data" begin
        @scalars φ
        grad = Gradient(StaggeredCentralDifference())
        ghost, inner = ((:, 1 // 2), (↓, -1 // 2)), ((:, 1 // 2), (↓, 1 // 2))
        # tensor data for a free slot span the axes of the slot on the wall: a gradient along the wall does not
        @test_throws DimensionMismatch override(σ, (BottomWall, (𝐧, :)) => WallValue(grad(φ)))[2, 1][ghost...]
        # extended by zero to the ambient space, it does
        σ̄ = override(σ, (BottomWall, (𝐧, :)) => WallValue(grad(φ) ⋅ 𝒫))
        @test σ̄[2, 1][ghost...] == -2 * (φ[(:, 1), ↓] - φ[(:, 0), ↓]) - σ[2, 1][inner...]
        @test σ̄[2, 2][ghost...] == -σ[2, 2][inner...]
        # and so does the gradient of the domain on the wall, which has the normal derivative
        σ̄ = override(σ, (BottomWall, (𝐧, :)) => WallValue(trace(grad(φ))))
        @test σ̄[2, 2][ghost...] == -2 * (φ[(:, 1 // 2), (↓, 1 // 2)] - φ[(:, 1 // 2), (↓, -1 // 2)]) - σ[2, 2][inner...]
        # tensor data for a tangential slot span the axes of the wall
        @test_throws DimensionMismatch override(σ, (BottomWall, (𝐧, 𝐭)) => WallValue(t))[2, 1][ghost...]
        @test override(σ, (BottomWall, (𝐧, 𝐭)) => WallValue(𝒫 ⋅ t))[2, 1][ghost...] == -2 * t[1][(:, 1 // 2), ↓] - σ[2, 1][inner...]
    end

    @testset "malformed patterns" begin
        # the tensor pattern has one index pattern per slot, and tensor data one slot per free slot
        @test_throws ArgumentError override(V, (LeftWall, ()) => WallValue(g))
        @test_throws ArgumentError override(σ, (LeftWall, 𝐧) => WallValue(g))
        @test_throws ArgumentError override(σ, (LeftWall, (𝐧, 𝐭)) => WallValue(σ))
        # the conormal selects components along the axes of the grid
        @vectors w::Components(:x, 3)
        @test_throws ArgumentError override(w, 𝐧 => 0)
        # every part of a predicate is given once: walls are combined with `|`
        @test_throws ArgumentError override(V, (LeftWall, RightWall) => 0)
        @test_throws ArgumentError override(V, (Ghost, Boundary) => 0)
        @test_throws ArgumentError override(σ, (Boundary, 𝐧, 𝐭) => 0)
        @test override(V, (LeftWall | RightWall, Boundary) => 0)[1][(↑, 0), (:, 0)] == Scalar(0)
        # tensor data are in a space of the kind of the free slot
        @vectors w₂::Components(:x, 2)
        @test_throws SpaceMismatch override(V, Boundary => WallValue(w₂))
    end
end

@testset "nested overrides" begin
    @scalars u h c k p e d
    @uniform @scalars a
    @vectors v hv
    s = StaggeredCentralDifference()
    grad, divg = Gradient(s), Divergence(s)
    z = (:, 1 // 2)
    # a ghost of the left wall field beyond its back edge
    w = (↓, (↓, -1 // 2), z)
    # a field of the left wall with a value on its back edge, which is the value of a field of the box on that wall
    h̃ = override(h, BackWall => WallValue(c))
    ũ = override(u, LeftWall => WallValue(h̃))

    @testset "values" begin
        # away from the edge, the wall field is read on the wall
        @test (@inferred ũ[(↓, -1 // 2), 1 // 2, z]) == 2 * h[↓, 1 // 2, z] - u[(↓, 1 // 2), 1 // 2, z]
        # at a ghost next to both walls, the wall field is read at its own ghost, where its rule applies
        @test ũ[(↓, -1 // 2), (↓, -1 // 2), z] == 2 * (2 * c[↓, ↓, z] - h[↓, (↓, 1 // 2), z]) - u[(↓, 1 // 2), (↓, -1 // 2), z]
        # the wall field sampled on the wall is the datum of the rule
        @test h̃[w...] == 2 * c[↓, ↓, z] - h[↓, (↓, 1 // 2), z]
        @test override(h, BackWall => WallDerivative(c))[w...] == h[↓, (↓, 1 // 2), z] + c[↓, ↓, z]
        # three levels: the box, a wall, an edge and a vertex
        ẽ = override(e, BottomWall => WallValue(d))
        ũ₃ = override(u, LeftWall => WallValue(override(h, BackWall => WallValue(ẽ))))
        g = (↓, -1 // 2)
        @test ũ₃[g, g, g] == 8 * d[↓, ↓, ↓] - 4 * e[↓, ↓, (↓, 1 // 2)] - 2 * h[↓, (↓, 1 // 2), g] - u[(↓, 1 // 2), g, g]
        # every field is bound on its own face of the box
        @test Set(bindings(ũ₃[g, g, g])) == Set((askey(d[↓, ↓, ↓]), e[↓, ↓, 𝓈], h[↓, 𝓈, 𝓈], u[𝓈, 𝓈, 𝓈]))
    end

    @testset "the conormal and traces in the data" begin
        # in the data of a rule of the wall field the domain is the wall: the conormal is that of the edge in the wall
        @test override(h, BackWall => WallValue(c * (𝐧 ⋅ 𝐧)))[w...] == 2 * c[↓, ↓, z] - h[↓, (↓, 1 // 2), z]
        @test override(hv, (BackWall, Boundary) => WallValue(a * 𝐧))[2][↓, (↓, 0), z] == -a[]
        @test override(hv, (BackWall, Boundary) => WallValue(a * 𝐧))[1][↓, (↓, 0), z] == Scalar(0)
        # and a trace reads a field of the wall on the edge
        @test override(h, BackWall => WallValue(trace(k)))[w...] == 2 * k[↓, (↓, 0), z] - h[↓, (↓, 1 // 2), z]
        # every trace leads one domain up: two traces read a field of the box on the edge
        @test override(h, BackWall => WallValue(trace(trace(p))))[w...] == 2 * p[(↓, 0), (↓, 0), z] - h[↓, (↓, 1 // 2), z]
        # so a term of the wall that reaches the box keeps its meaning in the data
        P, N = trace(p), 𝐧 ⋅ trace(v)
        @test P[↓, 1 // 2, z] == p[(↓, 0), 1 // 2, z]
        @test override(h, BackWall => WallValue(trace(P)))[w...] == 2 * p[(↓, 0), (↓, 0), z] - h[↓, (↓, 1 // 2), z]
        @test override(h, BackWall => WallValue(trace(N)))[w...] == -2 * v[1][(↓, 0), (↓, 0), z] - h[↓, (↓, 1 // 2), z]
        # the same through the override of the box
        ũₖ = override(u, LeftWall => WallValue(override(h, BackWall => WallValue(trace(k)))))
        @test ũₖ[(↓, -1 // 2), (↓, -1 // 2), z] == 2 * (2 * k[↓, (↓, 0), z] - h[↓, (↓, 1 // 2), z]) - u[(↓, 1 // 2), (↓, -1 // 2), z]
        # a projection on the wall that holds the domain keeps the domain
        @test override(h, BackWall => WallValue(Project(↓, 1)(trace(k))))[w...] == 2 * k[↓, (↓, 0), z] - h[↓, (↓, 1 // 2), z]
        # at top level, a term of a wall is sampled on its edge with the depth of the wall
        @test (trace(k) * (𝐧 ⋅ 𝐧))[Collapsed(↓, 1), ↓, z] == k[↓, (↓, 0), z]
        @test_throws ArgumentError (trace(k) * (𝐧 ⋅ 𝐧))[↓, ↓, z]
    end

    @testset "tensors in the data" begin
        # the gradient of a wall field on the edge is in the space of the wall, which lacks the axis across the wall,
        # and the conormal is ambient
        @test trace(grad(k)).slots == (𝒟,)
        @test_throws SpaceMismatch override(h, BackWall => WallDerivative(trace(grad(k)) ⋅ 𝐧))[w...]
        flux = trace(grad(k)) ⋅ ℐ(𝒟, 𝒜) ⋅ 𝐧
        @test override(h, BackWall => WallDerivative(flux))[w...] == h[↓, (↓, 1 // 2), z] + k[↓, (↓, -1 // 2), z] - k[↓, (↓, 1 // 2), z]
        # declared fields are ambient, and meet the conormal as they are
        @test override(h, BackWall => WallValue(v ⋅ 𝐧))[w...] == -2 * v[2][↓, ↓, z] - h[↓, (↓, 1 // 2), z]
        # two traces of the gradient of the box have all the derivatives on the edge
        ḡ = override(hv, (BackWall, Boundary) => trace(trace(grad(u))))
        @test ḡ[1][↓, (↓, 0), z] == u[(↓, 1 // 2), (↓, 0), z] - u[(↓, -1 // 2), (↓, 0), z]
        # a normal pattern on the edge of a tangent vector of the wall
        @vectors q::𝒯
        @test override(q, (AnyWall, 𝐧) => WallValue(c))[2][↓, (↓, 0), z] == -c[↓, ↓, z]
        # the normal and the tangential pattern cover every component of an ambient vector of the wall
        h̄ = override(hv, (BackWall, Boundary, 𝐧) => 0, (BackWall, Boundary, 𝐭) => 1)
        @test map(i -> h̄[i][↓, (↓, 0), z], (1, 2, 3)) == (Scalar(1), Scalar(0), Scalar(1))
    end

    @testset "a film on the bed" begin
        @scalars φ P
        @uniform @scalars η
        σ = -P * ℐ(2) + 2η * sym(grad(v))
        # the film reads the stress of the box with the conormal of the bed, and has a flux condition on its edges,
        # where the conormal is that of the edge
        q = override(h * grad(h + 𝐧 ⋅ trace(σ) ⋅ 𝐧), (AnyWall, 𝐧) => WallValue(φ))
        q₃₃ = override(h * grad(h + trace(σ[3, 3])), (AnyWall, 𝐧) => WallValue(φ))
        edge = ((↓, 1 // 2), 1 // 2, ↓)
        @test divg(q)[edge...] == divg(q₃₃)[edge...]
        @test q[1][(↓, 0), 1 // 2, ↓] == -φ[↓, 1 // 2, ↓]
    end
end
