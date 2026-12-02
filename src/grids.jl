# interpolation on staggered grids: a grid says where every component of a tensor is stored

"""
    locations(grid, comps, dims)

The locations where the component `comps` of tensors is stored on the `grid` in `dims` dimensions, a tuple of
locations with one `𝓅` or `𝓈` per axis, e.g. `((𝓅, 𝓈),)` for the first component of vectors on [`Grids.MAC`](@ref)
in 2D. A grid is any object implementing this method: `𝓅` and `𝓈` store every component at this location along every
axis, and a tuple of them every component at these locations, in as many dimensions as there are locations.
"""
function locations end

locations(l::Union{Point, Segment}, comps, dims) = (ntuple(_ -> l, dims),)

function locations(l::Tuple{Vararg{Union{Point, Segment}}}, comps, dims)
    length(l) == dims || throw(DimensionMismatch(LazyString("the grid ", l, " has ", length(l), " dimensions, got ", dims)))
    return (l,)
end

"""
Grids storing the components of tensors at the locations given by [`locations`](@ref), see
[`interpolate`](@ref).
"""
module Grids

    using ..Chmy: 𝓅, 𝓈
    import ..Chmy: locations

    export MAC, FullyStaggered

    struct MACGrid end

    """
    The marker-and-cell grid, the Arakawa C grid in 2D: a component is at points along the axes appearing an odd number
    of times in its indices, and at segments along the other axes, e.g. scalars at the cell centres, the component `i` of
    vectors on the faces normal to the axis `i`, and the components `(i, j)` of rank-2 tensors at the cell centres for
    `i = j`, otherwise at the vertices in 2D and on the edges in 3D. Staggered differences of the components land at the
    locations of the components of the result.
    """
    const MAC = MACGrid()

    locations(::MACGrid, comps, dims) = (ntuple(a -> isodd(count(==(a), comps)) ? 𝓅 : 𝓈, dims),)

    struct FullyStaggeredGrid end

    """
    The fully staggered grid, the Arakawa E grid in 2D: every component of a tensor is at all locations whose number of
    points has the parity of the rank, e.g. scalars and rank-2 tensors at the cell centres and the vertices in 2D, and at
    the cell centres and on the edges in 3D, and vectors on the faces and at the vertices in 3D.
    """
    const FullyStaggered = FullyStaggeredGrid()

    function locations(::FullyStaggeredGrid, comps, dims)
        lattice = Iterators.product(ntuple(_ -> (𝓅, 𝓈), dims)...)
        return Tuple(l for l in lattice if iseven(count(==(𝓅), l) + length(comps)))
    end

end # module Grids

# the term read only at the locations where it is stored on the grid, and interpolated elsewhere, every component
# of a tensor from its own locations
struct GridInterpolate <: Operator
    grid::Any
    order::Int
    wall::WallPolicy
end

slots(::GridInterpolate, (t,)::Tuple{Term}) = t.slots

# only the indices in spaces spanned by the axes of the grid place a component on it
gridcomps(t::Term, I) = Tuple(i for (s, i) in zip(t.slots, I) if isreference(s))

function rule(op::GridInterpolate, (t,)::Tuple{Term}, I, x)
    homes = locations(op.grid, gridcomps(t, I), length(x))
    return reconstruct(homes, op, y -> value(t, I, y), x)
end

# a single location: the tensor product of the interpolations from the location along every axis
function reconstruct((home,)::Tuple{Any}, op, f, x)
    g = foldl(eachindex(x); init = f) do g, a
        r = InterpolateFrom(home[a], op.order, op.wall)
        return y -> along(r, (a,), (i -> g(i.x),), y)
    end
    return g(x)
end

# positions where the sample does not vary are at every location
athome(l, c::Coord) = location(c) == l
athome(l, ::Collapsed) = true

# several locations: the argument is read at one of them, and cannot be interpolated between them yet
function reconstruct(homes::Tuple, op, f, x)
    any(home -> all(map(athome, home, x)), homes) || throw(ArgumentError(LazyString("cannot interpolate between the locations ", homes)))
    return f(x)
end

"""
    interpolate(u, grid; order = 2, wall = ReduceOrder)

The term `u` read only at the locations where it is stored on the `grid`, see [`locations`](@ref), and interpolated
elsewhere, every component of a tensor from its own locations. A component stored at one location is interpolated
along every axis with [`InterpolateFrom`](@ref) on `order` positions, 2 for linear and 4 for cubic interpolation, with
the nodes next to the walls chosen by the [`WallPolicy`](@ref) `wall`. A component stored at several locations is
only read at them. At its locations, and along the axes where a sample does not vary, `u` is read as it is, so a
field of the domain is interpolated inside the trace, `trace(interpolate(u, grid))`.

```julia
interpolate(η, 𝓈)                        # a scalar at the cell centres
interpolate(v, Grids.MAC; order = 4)     # every component from its faces, cubic
interpolate(k, (𝓅, 𝓈); wall = ReadGhosts)
```
"""
function interpolate(u, grid; order = 2, wall = ReduceOrder)
    return GridInterpolate(grid, checkorder(order), wall)(u)
end
