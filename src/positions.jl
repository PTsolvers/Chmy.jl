# positions along the axes of the grid: where a sample is, and how each axis relates to the domain of the sampled term

struct Lower end
struct Upper end
struct Point end
struct Segment end

"The lower wall of an axis, and the frame of the positions measured from it."
const ↓ = Lower()
"The upper wall of an axis, and the frame of the positions measured from it."
const ↑ = Upper()
"The location of the grid points along an axis."
const 𝓅 = Point()
"The location of the segments between the grid points along an axis."
const 𝓈 = Segment()

# the elements of an axis: the lower wall, the upper wall, and the whole axis
const Element = Union{Lower, Upper, Colon}
const Side = Union{Lower, Upper}
const Location = Union{Point, Segment, Lower, Upper, Colon}
const Offset = Union{Integer, Rational}

# offsets along an axis are multiples of 1//2, as the positions on a staggered grid
function checkoffset(x)
    y = Rational{Int}(x)
    denominator(y) <= 2 || throw(ArgumentError(LazyString("offsets must be multiples of 1//2, got ", y)))
    return y
end

"""
    Coord(frame, offset)

The position at `offset` along an axis from the origin of the `frame`: the grid point of the kernel for `:`, the lower
wall for `↓`, and the upper wall for `↑`. Integer offsets are points and half-integer offsets are segments, e.g.
`Coord(↑, -1//2)` is the last segment. Written `(frame, offset)` in samples, or just `offset` for the frame `:`.
"""
struct Coord
    frame::Element
    offset::Rational{Int}
    Coord(frame::Element, offset::Offset) = new(frame, checkoffset(offset))
end

"""
    Collapsed(element, depth = 0)

The position of a sample that does not vary along an axis: on the lower wall `↓` or the upper wall `↑`, or independent
of the axis for `:`. Written `↓`, `↑` and `:` in samples.

The `depth` relates a wall to the domain of the sampled term: 0 for a wall of the domain, and `k` for a wall that holds
the domain `k` levels up, e.g. `Collapsed(↓, 1)` along the axis of the bed for a field of the bed sampled on its own
edge. An override deepens the walls of its sample when it samples the data of its rules, and [`trace`](@ref) brings
them one level up, so the depth is only written in samples of fields of a wall on their own walls.
"""
struct Collapsed
    element::Element
    depth::Int
    function Collapsed(element::Element, depth::Integer = 0)
        checkdepth(element, depth)
        return new(element, depth)
    end
end

checkdepth(::Side, depth) = depth >= 0 || throw(ArgumentError("the depth of a collapsed position must be nonnegative"))
checkdepth(::Colon, depth) = iszero(depth) || throw(ArgumentError("a position independent of its axis has no depth"))

"""
The position of a sample along an axis, a [`Coord`](@ref) or a [`Collapsed`](@ref).
"""
const Position = Union{Coord, Collapsed}
const Positions = Tuple{Vararg{Position}}

# positions as given by users: tuples `(frame, offset)` are coordinates, numbers are offsets from the grid point of
# the kernel, and the elements of an axis are collapsed positions
const PositionLike = Union{Element, Position, Offset, Tuple{Element, Offset}}

asposition(p::Position) = p
asposition(e::Element) = Collapsed(e)
asposition((frame, offset)::Tuple{Element, Offset}) = Coord(frame, offset)
asposition(offset::Offset) = Coord(:, offset)

# the direction of the outward normal of a wall, and zero off the walls
outward(::Lower) = -1
outward(::Upper) = 1
outward(::Colon) = 0

"""
    frame(i)

The frame of the position `i`: `↓` or `↑` for a coordinate measured from a wall, and `:` otherwise.
"""
frame(c::Coord) = c.frame
frame(::Collapsed) = (:)

"""
    distance(i)

The distance of the position `i` from the wall of its frame, measured into the domain: negative in the ghost region,
zero on the wall, and positive inside the domain. `nothing` for positions that are not measured from a wall.
"""
distance(c::Coord) = distance(c.frame, c.offset)
distance(::Collapsed) = nothing
distance(::Colon, offset) = nothing
distance(side::Side, offset) = -outward(side) * offset

"""
    isghost(i)

Whether the position `i` lies outside the domain, beyond the wall of its frame.
"""
isghost(p::Position) = something(distance(p), 0 // 1) < 0

"""
    location(i)

The location of the position `i`: `𝓅` at integer offsets, `𝓈` at half-integer offsets, and the element of a collapsed
position.
"""
location(c::Coord) = isinteger(c.offset) ? 𝓅 : 𝓈
location(t::Collapsed) = t.element
location(e::Element) = e

Base.:+(c::Coord, s::Offset) = Coord(c.frame, c.offset + s)
Base.:-(c::Coord, s::Offset) = c + (-s)

isvarying(::Coord) = true
isvarying(::Collapsed) = false

# the axes along which the positions vary: the axes of the tangent space of a sample
varying(x::Positions) = Tuple(findall(isvarying, x))

# the outward direction of the wall of the domain that a position is on, and zero elsewhere
walldirection(::Coord) = 0
walldirection(t::Collapsed) = iszero(t.depth) ? outward(t.element) : 0

# a position one domain up: the walls of the domain become coordinates on the wall, and the walls holding the domain
# become walls of the domain
opened(c::Coord) = c
opened(t::Collapsed) = opened(t, t.element)
opened(t::Collapsed, side::Side) = iszero(t.depth) ? Coord(side, 0) : Collapsed(side, t.depth - 1)
opened(t::Collapsed, ::Colon) = t

# a position one domain down: the walls of the sample hold the new domain
deepened(c::Coord) = c
deepened(t::Collapsed) = deepened(t, t.element)
deepened(t::Collapsed, side::Side) = Collapsed(side, t.depth + 1)
deepened(t::Collapsed, ::Colon) = t

# a position collapsed to an element of its axis; a position that is collapsed already keeps its depth
collapsed(::Coord, element::Element) = Collapsed(element)
collapsed(t::Collapsed, side::Side) = Collapsed(side, t.depth)
collapsed(::Collapsed, ::Colon) = Collapsed(:)

# what a sample stores along an axis: a coordinate, or the element where the data are, whatever the domain
const Address = Union{Coord, Lower, Upper, Colon}

address(c::Coord) = c
address(t::Collapsed) = t.element

# maps between the positions of samples, along which terms are pulled back

abstract type PositionMap end

# the retraction onto an element of an axis: a wall, or the quotient forgetting the axis for `:`
struct Collapse <: PositionMap
    element::Element
    axis::Int
    function Collapse(element::Element, axis::Integer)
        axis > 0 || throw(ArgumentError("the collapsed axis must be positive"))
        return new(element, axis)
    end
end

function (m::Collapse)(x::Positions)
    m.axis <= length(x) || throw(ArgumentError(LazyString("the collapsed axis ", m.axis, " exceeds the number of dimensions ", length(x))))
    return Base.setindex(x, collapsed(x[m.axis], m.element), m.axis)
end

# the inclusion of the walls of the domain, which leads one domain up
struct Open <: PositionMap end

(::Open)(x::Positions) = map(opened, x)

# printing: positions print as they are written in samples

Base.show(io::IO, ::Lower) = print(io, '↓')
Base.show(io::IO, ::Upper) = print(io, '↑')
Base.show(io::IO, ::Point) = print(io, '𝓅')
Base.show(io::IO, ::Segment) = print(io, '𝓈')

# `:` is printed without piracy of `show(::Colon)`
showelement(io, x) = show(io, x)
showelement(io, ::Colon) = print(io, ':')

shownumber(io, x::Rational) = isone(denominator(x)) ? print(io, numerator(x)) : print(io, numerator(x), "//", denominator(x))
shownumber(io, x) = print(io, x)

showcoord(io, ::Colon, offset) = shownumber(io, offset)
function showcoord(io, side::Side, offset)
    print(io, '(', side, ", ")
    shownumber(io, offset)
    print(io, ')')
    return
end

Base.show(io::IO, c::Coord) = showcoord(io, c.frame, c.offset)

# a wall that holds the domain is primed once per level
function Base.show(io::IO, t::Collapsed)
    showelement(io, t.element)
    print(io, '′'^t.depth)
    return
end

Base.show(io::IO, ::Open) = print(io, "trace")
function Base.show(io::IO, m::Collapse)
    print(io, "Project(")
    showelement(io, m.element)
    print(io, ", ", m.axis, ')')
    return
end
