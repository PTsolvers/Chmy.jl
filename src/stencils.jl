# layer 2: positions along an axis and stencils along axes; no tensors here

"""
    Line

The position of a sample along one axis, which remembers the positions along the other axes: shifted with `i + 1//2`
and passed to the samplers of a stencil, see [`stencil`](@ref), it reads their arguments in any number of dimensions.
The wall next to it is described by [`frame`](@ref), [`distance`](@ref) and [`isghost`](@ref), and its place on the
staggered grid by [`location`](@ref).
"""
struct Line
    x::Positions
    axis::Int
end

# the coordinate along the axis of the line
coord(i::Line) = i.x[i.axis]::Coord

Base.:+(i::Line, s::Offset) = Line(Base.setindex(i.x, coord(i) + s, i.axis), i.axis)
Base.:-(i::Line, s::Offset) = i + (-s)

frame(i::Line) = frame(i.x[i.axis])
distance(i::Line) = distance(i.x[i.axis])
isghost(i::Line) = isghost(i.x[i.axis])
location(i::Line) = location(i.x[i.axis])

# the positions of lines through the same sample along different axes, each with its own coordinate
place(i::Line) = i.x
place(i::Line, rest::Line...) = Base.setindex(place(rest...), i.x[i.axis], i.axis)

"""
Abstract supertype of the operators acting along axes of the grid, e.g. differences and interpolations. A stencil
implements [`stencil`](@ref), and is lifted along axes with `op[axes...]`.
"""
abstract type Stencil end

"""
    stencil(op, fs, i)
    stencil(op, fs, i, j, ...)

The value of the operator `op` at the position `i` along an axis, a [`Line`](@ref), where every `f` in the tuple `fs`
samples one argument of the operator at a position along the axis, e.g. `f(i + 1//2) - f(i - 1//2)`. An operator
along several axes takes one position per axis and samples its arguments with `f(i, j)`.

The positions are along axes where the sample varies, so a stencil never sees a collapsed position. A stencil that
depends on the wall reads `frame(i)` and `distance(i)`. The result is a [`Scalar`](@ref).

```julia
struct Upwind <: Stencil end
Chmy.stencil(::Upwind, (f, v), i) = ifelse(v(i) > 0, f(i) - f(i - 1), f(i + 1) - f(i))
```
"""
function stencil end

function stencil(op::Stencil, fs, lines...)
    throw(ArgumentError(LazyString("`", op, "` is not defined for ", length(fs), " arguments along ", length(lines), " axes; a stencil is lifted along the axes it acts on with `op[axes...]`")))
end

# the operator along axes where the sample does not vary, e.g. across the wall of a field of the wall; its arguments
# are constant along them, and only the operators that say so are defined there
function offaxis(op::Stencil, fs::Tuple, lines::Line...)
    throw(ArgumentError(LazyString("`", op, "` is not defined along an axis where the sample does not vary, at the positions ", first(lines).x, "; the operators of the domain on a wall are taken inside `trace`")))
end

# the operator `op` along the `axes` at the positions `x`
function along(op::Stencil, axes::Tuple{Vararg{Int}}, fs::Tuple, x::Positions)
    all(a -> 1 <= a <= length(x), axes) || throw(ArgumentError(LazyString("the axes ", axes, " exceed the number of dimensions ", length(x))))
    lines = map(a -> Line(x, a), axes)
    all(a -> isvarying(x[a]), axes) || return offaxis(op, fs, lines...)::Scalar
    return stencil(op, fs, lines...)::Scalar
end
