# the index spaces of the slots of tensors, symbolic until the positions of a sample are known

"""
Abstract supertype of the index spaces of the slots of tensors. A space tells which values an index takes at the
positions of a sample, so that only indices of the same space are added, contracted or compared: [`𝒯`](@ref),
[`𝒟`](@ref), [`𝒜`](@ref), [`Axes`](@ref) and [`Components`](@ref).
"""
abstract type IndexSpace end

struct Tangent <: IndexSpace end
struct Ambient <: IndexSpace end

# a space at the positions mapped by `map`, e.g. the tangent space of the domain seen from its wall through `trace`
struct Pulled <: IndexSpace
    map::PositionMap
    space::IndexSpace
end

"""
    Axes(labels)

The index space spanned by the fixed axes `labels`, e.g. `Gradient(d, Axes((1, 2)))` for the horizontal gradient.
"""
struct Axes <: IndexSpace
    labels::Tuple{Vararg{Int}}
    function Axes(labels::Tuple{Vararg{Integer}})
        (all(>(0), labels) && issorted(labels) && allunique(labels)) || throw(ArgumentError(LazyString("the axes of a space are positive and in increasing order, got ", labels)))
        return new(labels)
    end
end

"""
    Components(name, dims)

An index space with its own basis of `dims` components, unrelated to the axes of the grid, e.g. the physical space
`Components(:x, 3)` of an embedding `X`, whose frame `grad(X)` has one tangent and one physical slot.
"""
struct Components <: IndexSpace
    name::Symbol
    dims::Int
end

# the space of the slots of a zero tensor, which belongs to every space
struct AnySpace <: IndexSpace end

# spaces spanned by axes that were identified, and must coincide at the positions of a sample
struct Joined <: IndexSpace
    spaces::Tuple{Vararg{IndexSpace}}
end

"""
    𝒯

The tangent space of a sample, spanned by the axes along which its positions vary: every axis inside the domain, and
the axes of a wall for a sample on the wall. The derivatives of [`Gradient`](@ref) and [`Divergence`](@ref) are in
this space.
"""
const 𝒯 = Tangent()

"""
    𝒜

The ambient space, spanned by every axis of the grid. Declared fields and the conormal [`𝐧`](@ref) are in this space,
e.g. a traction on a wall has a component along every axis.
"""
const 𝒜 = Ambient()

"""
    𝒟

The tangent space of the domain seen from its walls, spanned by the axes of the wall and the axes across the walls of
the domain: the space of the slots that [`trace`](@ref) brings from the domain, e.g. `trace(grad(φ))` on a wall has
the normal derivative. On a wall of the box it coincides with [`𝒜`](@ref), and for a field of a wall on its own edge
it lacks the axis across the wall.
"""
const 𝒟 = Pulled(Open(), 𝒯)

"""
    SpaceMismatch(a, b)

Thrown when two slots in the index spaces `a` and `b` are added, contracted or compared: spaces are never converted
implicitly, see [`ℐ`](@ref) and [`𝒫`](@ref).
"""
struct SpaceMismatch <: Exception
    a::IndexSpace
    b::IndexSpace
end

function Base.showerror(io::IO, e::SpaceMismatch)
    print(io, "SpaceMismatch: the index spaces ", e.a, " and ", e.b, " do not match; convert between them explicitly, e.g. with `𝒫` on a wall, or with a frame such as `grad(X)`")
    return
end

# the labels of a space at the positions `x`: the only place where a space becomes axes
labels(::Tangent, x::Positions) = varying(x)
labels(::Ambient, x::Positions) = ntuple(identity, length(x))
labels(s::Pulled, x::Positions) = labels(s.space, s.map(x))
labels(s::Axes, x::Positions) = s.labels
labels(s::Components, x::Positions) = ntuple(identity, s.dims)
function labels(::AnySpace, x::Positions)
    throw(ArgumentError("the zero tensor belongs to every index space and has no axes of its own; add it to a tensor or contract it with one first"))
end
function labels(s::Joined, x::Positions)
    all = map(m -> labels(m, x), s.spaces)
    k = findfirst(!=(first(all)), all)
    isnothing(k) || throw(SpaceMismatch(first(s.spaces), s.spaces[k]))
    return first(all)
end

# the spaces spanned by axes of the grid; they may coincide on some samples, e.g. `𝒯` and `𝒜` where no axis is
# collapsed, which is only known with the positions
const Reference = Union{Tangent, Ambient, Pulled, Axes, Joined}

isreference(::Reference) = true
isreference(::IndexSpace) = false

members(s::Joined) = s.spaces
members(s::IndexSpace) = (s,)

# the spaces are kept in the order of their printed form, which does not depend on the session
function joined(a::IndexSpace, b::IndexSpace)
    spaces = unique!(IndexSpace[members(a)..., members(b)...])
    length(spaces) == 1 && return only(spaces)
    return Joined(Tuple(sort!(spaces; by = string)))
end

# the space of two slots that must be the same: spaces spanned by axes are compared at the positions of a sample,
# and different spaces of other kinds never match
unify(a::IndexSpace, b::IndexSpace) = a == b ? a : throw(SpaceMismatch(a, b))
unify(a::Reference, b::Reference) = joined(a, b)
unify(::AnySpace, b::IndexSpace) = b
unify(a::IndexSpace, ::AnySpace) = a
unify(a::AnySpace, ::AnySpace) = a

# the space of a slot of a term read at the positions mapped by `m`: the spaces that depend on the positions are
# transported with them, and the others are the same everywhere
transport(m::PositionMap, s::Union{Tangent, Pulled}) = Pulled(m, s)
transport(m::PositionMap, s::Joined) = reduce(joined, map(t -> transport(m, t), s.spaces))
transport(::PositionMap, s::IndexSpace) = s

Base.show(io::IO, ::Tangent) = print(io, '𝒯')
Base.show(io::IO, ::Ambient) = print(io, '𝒜')
Base.show(io::IO, s::Pulled) = s == 𝒟 ? print(io, '𝒟') : print(io, s.map, '(', s.space, ')')
Base.show(io::IO, s::Axes) = print(io, "Axes(", s.labels, ')')
Base.show(io::IO, s::Components) = print(io, "Components(:", s.name, ", ", s.dims, ')')
Base.show(io::IO, ::AnySpace) = print(io, '⋆')
Base.show(io::IO, s::Joined) = join(io, s.spaces, " ≡ ")
