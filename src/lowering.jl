"""
    lower_rule(op, args, inds)

Expand the scalar call `op(args...)` at the absolute positions `inds`, one [`Position`](@ref) per axis, into a scalar
expression of samples. The arguments are in component form, see [`components`](@ref), and the rule samples them with
`getindex`, which lowers them in turn, e.g. `f[i + 1//2] - f[i - 1//2]`; a term read at the evaluation point is
`f[inds...]`. Rules depending on the boundary read the frames of the positions, see [`Coord`](@ref).

The rule of an operator with one argument can be a method of `lower_rule(op, arg::DTerm, inds)`, a rule in one
dimension a method of `lower_rule(op, args, i::Position)`, and both `lower_rule(op, arg::DTerm, i::Position)`. The
argument is unwrapped before the position, and the unwrapped parameters must be typed as shown.
"""
lower_rule(op::Operator, args, inds) = _lower_rule(op, args, inds)

# the rule of the only argument, then the rule at the only position
_lower_rule(op, (arg,)::Tuple{DTerm}, inds::Tuple) = lower_rule(op, arg, inds)
_lower_rule(op, args::Union{DTerm, Tuple}, (i,)::Tuple{Position}) = lower_rule(op, args, i)
_lower_rule(op, (arg,)::Tuple{DTerm}, inds::Tuple{Position}) = lower_rule(op, arg, inds)
_lower_rule(op, args, inds) = no_rule_error(op, args, inds)

# a pointwise function is the function of its arguments sampled at the evaluation point
lower_rule(op::Fun, args::Tuple, inds::Tuple) = makecall(op, map(a -> a[inds...], args))

"""
    Project(element, axis)

Projects its argument, which may be a tensor, on the element `element` of `axis`: the lower wall `↓`, the upper wall
`↑`, or the value independent of the axis `:`, see [`Collapsed`](@ref), e.g. `Project(↑, 2)(S)` is `S` on the top wall in
2D. The other axes are read at the evaluation point, and the projection is constant along `axis`.
"""
struct Project <: Operator
    element::Global
    axis::Int
    function Project(element::Global, axis::Integer)
        axis > 0 || throw(ArgumentError("the projected axis must be positive"))
        return new(element, axis)
    end
end

# the argument is expanded on the projection, where the projected axis is collapsed
expandcall(p::Project, t, space) = expandat(p, t, Space(space.ambient, filter(!=(p.axis), space.intrinsic)))

function lower_rule(p::Project, t::DTerm, inds::NTuple{N, Position}) where {N}
    p.axis <= N || throw(ArgumentError(LazyString("the projected axis ", p.axis, " exceeds the number of dimensions ", N)))
    return t[Base.setindex(inds, Collapsed(p.element), p.axis)...]
end

"""
    trace(term)

The trace of `term` on the walls of the sample: `term` is read on the walls along the axes collapsed to a wall, e.g.
`trace(p)[1//2, ↓]` is `p[1//2, (↓, 0)]`, the field `p` of the domain on its bottom wall, while `p[1//2, ↓]` is a field
of the bottom wall. Inside the trace, the tensors are those of the domain, e.g. `trace(grad(p))` has the derivatives
along every axis, while the derivatives of `grad(p)` on a wall are along the wall. Throws on axes collapsed to `:`,
which are not walls.
"""
trace(t) = Trace()(t)

"""
    Trace()

The operator of [`trace`](@ref), reading its argument in the domain at the walls of the collapsed axes.
"""
struct Trace <: Operator end

expandcall(a::Trace, t, space) = expandat(a, t, Space(space.ambient, space.ambient))
print_opname(io, ::Trace) = print(io, "trace")

# projections and traces read every component of their only argument at other positions, and constants are the same
# at every position
const Resample = Union{Project, Trace}
tensorrank(::Resample, args) = tensorrank(only(args))
checkranks(op::Resample, args::Tuple{Vararg{DTerm}}) = length(args) == 1 || throw(ArgumentError(LazyString("'", op, "' requires one argument")))
evaluate(::Resample, (t,)::Tuple{DTerm}) = isconstant(t) ? t : nothing
component(op::Resample, args, I) = componentwise(op, args, I)

# the normals in the trace are those of the wall it is read on, see `wall_normal`
lower_rule(::Trace, t::DTerm, inds::Tuple) = resolve_normals(t, inds)[map(onwall, inds)...]

# the position on the wall of a collapsed axis, coordinates are kept
onwall(c::Coord) = c
onwall(t::Collapsed) = wallcoord(t.element)
wallcoord(side::Side) = Coord(side, 0)
wallcoord(::Colon) = throw(ArgumentError("the trace on `:` is not defined, it is not a wall"))

# the term in component form sampled at the positions `x`: calls are expanded with their rules, constants are kept,
# and a coordinate is the sum of the coordinate of the origin of the frame and the offset
function sample(term::DTerm, x::NTuple{N, Position})::DTerm where {N}
    return @match term begin
        DExpr(Inds(_), _) || DExpr(At(_), _) => resample_error()
        DExpr(Call(op), args) => sample_call(op, args, x)
        AddMul(_, _, _) => mapentries(t -> sample(t, x), term)
        # the components of fields are scalar fields, also those beyond the axes of the domain, e.g. the physical
        # components of an embedding, and the components of calls kept in component form are sampled by their operator
        DExpr(Comp(I), (arg,)) => iscall(arg) ? sample_component(operation(arg), term, I, x) : sample_leaf(term, x)
        Coordinate(_) => coordinate_value(term, x)
        _ => sample_leaf(term, x)
    end
end

# components of calls kept in component form have no value at the evaluation point, e.g. `𝐭[1]` outside the data of
# override rules
sample_component(op, term, I, x) = unknown_component_error(term)

# constants are the same at every position
sample_leaf(term, x) = isconstant(term) ? term : makeinds_unchecked(term, x)

# a call is the scalar of samples returned by its rule
function sample_call(op, args, x)::DTerm
    term = lower_rule(op, args, x)::DTerm
    tensorrank(term) == 0 || rule_rank_error(op)
    return term
end

"""
    unwrap(term)

Remove the `At` heads recording the positions at which the expressions in `term` are sampled, see
[`getindex`](@ref), and rebuild it in canonical form, so that the samples of different expressions are combined.
"""
unwrap(term::DTerm) = Postwalk(unwrap_at)(term)

unwrap_at(term) = @match term begin
    DExpr(At(_), (arg,)) => arg
    _ => nothing
end

"""
    ==ᵤ(a, b)

Test whether two Chmy terms are structurally equal after [`unwrap`](@ref), see [`==ₛ`](@ref).
"""
(==ᵤ)(a::DTerm, b::DTerm) = unwrap(a) ==ₛ unwrap(b)

# a coordinate is the distance from the lower wall in grid units, the coordinate of the origin of the frame plus the
# offset, and the coordinate of the wall at a collapsed position
function coordinate_value(ξ, x::NTuple{N, Position}) where {N}
    1 <= value(ξ) <= N || coordinate_dims_error(value(ξ), N)
    return coordinate_value(ξ, x[value(ξ)], Val(N))
end
coordinate_value(ξ, c::Coord, n) = origin(ξ, c.frame, n) + c.offset
coordinate_value(ξ, t::Collapsed, n) = collapsed_coordinate(ξ, t.element, n)

collapsed_coordinate(ξ, side::Side, n) = origin(ξ, side, n)
collapsed_coordinate(ξ, ::Colon, n) = throw(ArgumentError(LazyString("the coordinate `", ξ, "` varies along its axis")))

# the coordinate of the origin of the frame: zero at the lower wall, and otherwise a sample of the coordinate, which is
# constant along the other axes, built unchecked as it is lowered already
origin(ξ, ::Lower, n) = ZERO
origin(ξ, frame::Union{Colon, Upper}, n) = makeinds_unchecked(ξ, Base.setindex(ntuple(_ -> Collapsed(:), n), Coord(frame, 0), value(ξ)))

@noinline resample_error() = throw(ArgumentError("samples cannot be sampled again"))
@noinline unknown_component_error(term) = throw(ArgumentError(LazyString("the component `", term, "` has no value at the evaluation point")))
@noinline function coordinate_dims_error(a, n)
    throw(ArgumentError(LazyString("coordinate `", Coordinate(a), "` exceeds the number of dimensions ", n)))
end
@noinline rule_rank_error(op) = throw(ArgumentError(LazyString("the lowering rule of '", op, "' must return a scalar")))
@noinline function no_rule_error(op, args, inds)
    throw(ArgumentError(LazyString("operator '", op, "' has no lowering rule for ", count_of(args), " arguments in ", count_of(inds), " dimensions")))
end

count_of(x::Tuple) = length(x)
count_of(x) = 1
