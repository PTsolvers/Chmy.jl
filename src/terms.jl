# layer 3: tensor terms with typed slots; every term answers one query, its component `I` at the positions `x`

"""
Abstract supertype of the heads of terms. An operator implements the typing rule [`slots`](@ref) and the query rule
[`rule`](@ref), and is called on terms and numbers to build a [`Term`](@ref), e.g. `Gradient(d)(f)`.

```julia
struct Reversed <: Operator end
Chmy.slots(::Reversed, (t,)) = reverse(t.slots)
Chmy.rule(::Reversed, (t,), I, x) = value(t, reverse(I), x)
```
"""
abstract type Operator end

"""
    slots(op, args)

The index spaces of the slots of the call `op(args...)`, a tuple with one [`IndexSpace`](@ref) per tensor index, and
`()` for a scalar. The rule is called once, when the term is built, with the tuple of the argument terms: it checks
that they fit together, e.g. with their ranks and the spaces `a.slots`, and throws if they do not.
"""
function slots end

"""
    rule(op, args, I, x)

The component `I` of the call `op(args...)` at the positions `x`, a [`Scalar`](@ref). The rule asks its arguments for
the components and the positions it needs with [`value`](@ref), and combines the scalars, e.g.
`value(a, I, x) + value(b, I, x)`.
"""
function rule end

"""
    Term

A tensor expression: an [`Operator`](@ref) applied to terms, with the index space of every slot in `slots`. Terms are
built from fields, see [`@scalars`](@ref), [`@vectors`](@ref), [`@tensors`](@ref) and [`field`](@ref), with the tensor
algebra and the calculus operators, and compare by content with `==`.

Indexing with integers takes a component, a scalar term, e.g. `σ[1, 2]`. Indexing a scalar term with positions
samples it, which gives a [`Scalar`](@ref) of samples, e.g. `divg(grad(f))[(↓, 1//2), 0]`: a position is a tuple
`(frame, offset)` or an offset from the grid point of the kernel, see [`Coord`](@ref), or a wall `↓`, `↑` or `:`, see
[`Collapsed`](@ref). Integers alone are components, so a scalar is sampled at integer offsets with `(:, 0)`.
"""
struct Term
    head::Operator
    args::Tuple{Vararg{Term}}
    slots::Tuple{Vararg{IndexSpace}}
    hash::UInt
    function Term(head::Operator, args::Tuple{Vararg{Term}})
        return new(head, args, slots(head, args), hash(args, hash(head)))
    end
end

# heads and arguments are immutable, so terms compare by content with `===`, and the hash is cached
Base.hash(t::Term, h::UInt) = hash(t.hash, h)

"""
    tensorrank(term)

The rank of the term, the number of its slots.
"""
tensorrank(t::Term) = length(t.slots)

# numbers are terms in mixed operations
struct Literal <: Operator
    value::Number
end

slots(::Literal, ::Tuple{}) = ()
rule(l::Literal, ::Tuple{}, ::Tuple{}, x) = Scalar(l.value)

asterm(t::Term) = t
asterm(x::Number) = Term(Literal(exact(x)), ())

(op::Operator)(args...) = Term(op, map(asterm, args))

# the query

"""
    ComponentError

Thrown when a component of a term is asked along an axis that is not in the space of its slot at the positions of
the sample, e.g. the component of a tangent vector across the wall it is sampled on.
"""
struct ComponentError <: Exception
    index::Int
    space::IndexSpace
    x::Positions
end

function Base.showerror(io::IO, e::ComponentError)
    print(io, "ComponentError: the component ", e.index, " is not in the space ", e.space, " with the axes ", labels(e.space, e.x), " at the positions ", e.x)
    return
end

checkindex(::AnySpace, i, x) = nothing
checkindex(s::IndexSpace, i, x) = i in labels(s, x) || throw(ComponentError(i, s, x))

function checkindices(t::Term, I, x)
    length(I) == tensorrank(t) || throw(ArgumentError(LazyString("a term of rank ", tensorrank(t), " has no component ", I)))
    foreach((s, i) -> checkindex(s, i, x), t.slots, I)
    return
end

# the scalars of the queries answered while sampling, shared by repeated subterms
const CACHE = ScopedValue{Union{Nothing, Dict{Any, Scalar}}}(nothing)

"""
    value(term, I, x)

The component `I` of `term` at the positions `x`, a [`Scalar`](@ref) of samples: the one query that every term
answers, with the [`rule`](@ref) of its operator. `I` is a tuple with one index per slot, each a label of the space
of its slot at `x`, and `x` a tuple with one [`Position`](@ref) per axis.
"""
function value(t::Term, I::Tuple{Vararg{Int}}, x::Positions)::Scalar
    checkindices(t, I, x)
    cache = CACHE[]
    isnothing(cache) && return rule(t.head, t.args, I, x)
    return get!(() -> rule(t.head, t.args, I, x), cache, (t, I, x))
end

# the scalar term `t` sampled at the positions `x`
function sample(t::Term, x::Positions)::Scalar
    tensorrank(t) == 0 || throw(ArgumentError("only scalars can be sampled, take a component of the tensor first"))
    return with(() -> value(t, (), x), CACHE => Dict{Any, Scalar}())
end

# the component `I` of a term, a scalar term
struct Component <: Operator
    I::Tuple{Vararg{Int}}
end

function slots(c::Component, (t,)::Tuple{Term})
    length(c.I) == tensorrank(t) || throw(ArgumentError(LazyString("a term of rank ", tensorrank(t), " has no component ", c.I)))
    return ()
end

rule(c::Component, (t,)::Tuple{Term}, ::Tuple{}, x) = value(t, c.I, x)

# integers are the indices of a component, and positions sample a scalar; without positions, a uniform term is
# sampled as it is
Base.getindex(t::Term) = sample(t, ())
Base.getindex(t::Term, I::Vararg{Integer}) = Component(map(Int, I))(t)
Base.getindex(t::Term, positions::Vararg{PositionLike}) = sample(t, map(asposition, positions))
Base.getindex(t::Term, elements::Vararg{Element}) = sample(t, map(asposition, elements))

# fields

abstract type Symmetry end
struct NoSymmetry <: Symmetry end
struct Symmetric <: Symmetry end
struct Alternating <: Symmetry end
struct Diagonal <: Symmetry end

const SYMMETRIES = Dict(:none => NoSymmetry(), :sym => Symmetric(), :alt => Alternating(), :diag => Diagonal())

inversions(I) = count(I[i] > I[j] for i in eachindex(I) for j in (i + 1):length(I))

# the sign and the stored component of the component `I`
canonical(::NoSymmetry, I) = (1, I)
canonical(::Symmetric, I) = (1, sort(I))
canonical(::Alternating, I) = allunique(I) ? (iseven(inversions(I)) ? 1 : -1, sort(I)) : (0, I)
canonical(::Diagonal, I) = (allequal(I) ? 1 : 0, I)

# a named field: its samples are the data of a kernel, one array per component and per face of the box; uniform
# fields are the same at every position
struct Field <: Operator
    name::Symbol
    slots::Tuple{Vararg{IndexSpace}}
    symmetry::Symmetry
    uniform::Bool
end

slots(f::Field, ::Tuple{}) = f.slots

# a sample stores where the data are, whatever the domain it is read from
function rule(f::Field, ::Tuple{}, I, x)
    sign, J = canonical(f.symmetry, I)
    return sign * Scalar(Sample(f.name, J, f.uniform ? () : map(address, x)))
end

"""
    field(name, rank = 0; symmetry = :none, uniform = false)
    field(name, spaces; symmetry = :none, uniform = false)

A named field, the leaf of terms: a tensor of the given `rank` with ambient slots, see [`𝒜`](@ref), or with the tuple
of index spaces `spaces`, e.g. `field(:q, (𝒯,))` for a tangent vector and `field(:X, (Components(:x, 3),))` for an
embedding. The `symmetry` of its components is `:none`, `:sym`, `:alt` or `:diag`, and a `uniform` field is the same
at every position. See [`@scalars`](@ref), [`@vectors`](@ref) and [`@tensors`](@ref).
"""
function field(name::Symbol, spaces::Tuple{Vararg{IndexSpace}}; symmetry::Symbol = :none, uniform::Bool = false)
    haskey(SYMMETRIES, symmetry) || throw(ArgumentError(LazyString("the symmetry must be one of :none, :sym, :alt and :diag, got :", symmetry)))
    symmetry === :none || allequal(spaces) || throw(ArgumentError("the slots of a tensor with a symmetry must be in the same space"))
    return Term(Field(name, spaces, SYMMETRIES[symmetry], uniform), ())
end
field(name::Symbol, rank::Integer = 0; kwargs...) = field(name, ntuple(_ -> 𝒜, rank); kwargs...)

# a reference coordinate, in grid steps from the lower wall
struct Coordinate <: Operator
    axis::Int
end

slots(::Coordinate, ::Tuple{}) = ()

function rule(c::Coordinate, ::Tuple{}, ::Tuple{}, x)
    c.axis <= length(x) || throw(ArgumentError(LazyString("the coordinate ξ", c.axis, " exceeds the number of dimensions ", length(x))))
    return coordinate(c.axis, x[c.axis])
end

# the coordinate of the origin of the frame plus the offset, and the coordinate of the wall at a collapsed position
coordinate(axis, c::Coord) = origin(axis, c.frame) + c.offset
coordinate(axis, t::Collapsed) = wallcoordinate(axis, t.element)

wallcoordinate(axis, side::Side) = origin(axis, side)
wallcoordinate(axis, ::Colon) = throw(ArgumentError(LazyString("the coordinate ξ", axis, " varies along its axis")))

origin(axis, ::Lower) = ZERO
origin(axis, frame::Union{Colon, Upper}) = Scalar(Origin(axis, frame))

"The reference coordinate along the first axis, in grid steps from the lower wall."
const ξ¹ = Term(Coordinate(1), ())
"The reference coordinate along the second axis, in grid steps from the lower wall."
const ξ² = Term(Coordinate(2), ())
"The reference coordinate along the third axis, in grid steps from the lower wall."
const ξ³ = Term(Coordinate(3), ())

# a tensor given by its components, scalar terms in column-major order; the labels of a slot are the positions in
# the array
struct Pack <: Operator
    size::Tuple{Vararg{Int}}
    spaces::Tuple{Vararg{IndexSpace}}
end

function slots(p::Pack, entries::Tuple)
    all(e -> tensorrank(e) == 0, entries) || throw(ArgumentError("the entries of a tensor in component form must be scalars"))
    return p.spaces
end

function rule(p::Pack, entries::Tuple, I, x)
    axes = map(s -> labels(s, x), p.spaces)
    map(length, axes) == p.size || throw(DimensionMismatch(LazyString("the spaces ", p.spaces, " have ", map(length, axes), " components at the sample, and the array has the size ", p.size)))
    J = map((l, i) -> findfirst(==(i), l)::Int, axes, I)
    return value(entries[LinearIndices(p.size)[J...]], (), x)
end

"""
    pack(array)
    pack(array, spaces...)

A tensor given by its components, the scalar terms or numbers in `array`, e.g. the embedding `pack([ξ¹, ξ², h])`.
The slot `k` is in the space `spaces[k]`, whose `i`-th label reads the `i`-th entry along the dimension `k` of the
array, and by default in `Axes(1:size(array, k))`.
"""
pack(array::AbstractArray) = packed(array, ntuple(k -> Axes(ntuple(identity, size(array, k))), ndims(array)))
pack(array::AbstractArray, space::IndexSpace, spaces::IndexSpace...) = packed(array, (space, spaces...))

function packed(array, spaces)
    length(spaces) == ndims(array) || throw(ArgumentError(LazyString("an array with ", ndims(array), " dimensions requires as many index spaces, got ", length(spaces))))
    return Pack(size(array), spaces)(array...)
end
