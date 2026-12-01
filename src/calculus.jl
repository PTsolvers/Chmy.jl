abstract type DifferentialOperator <: Operator end

"""
    Gradient(op)

Gradient differential operator, with the derivative `op` along each axis. The gradient prepends an index along the
axes where the samples vary, e.g. the two axes of a wall in 3D, see [`components`](@ref). Derivatives and indices are
those of the reference space, the index space of the grid: on a mapped grid with the coordinates `X`, the frame of the
samples is `J = grad(trace(X))` and the metric `J ⋅ J'`.
"""
struct Gradient{Op} <: DifferentialOperator
    op::Op
end

"""
    Divergence(op)

Divergence differential operator, with the derivative `op` along each axis. It contracts the first index of its
argument, which must run along the axes where the samples vary, e.g. `divg(𝒫 ⋅ v)` for a vector of the domain `v` on
a wall, see [`𝒫`](@ref).
"""
struct Divergence{Op} <: DifferentialOperator
    op::Op
end

"""
    Curl(op)

Curl differential operator, with the derivative `op` along each axis, for vectors of 3D samples.
"""
struct Curl{Op} <: DifferentialOperator
    op::Op
end

tensorrank(::Gradient, args) = tensorrank(only(args)) + 1
tensorrank(::Divergence, args) = tensorrank(only(args)) - 1
tensorrank(::Curl, args) = 1

function checkranks(::Gradient, ::NTuple{N, DTerm}) where {N}
    N == 1 || throw(ArgumentError("gradient requires exactly one argument"))
    return
end
function checkranks(::Divergence, args::NTuple{N, DTerm}) where {N}
    N == 1 || throw(ArgumentError("divergence requires exactly one argument"))
    tensorrank(only(args)) > 0 || throw(ArgumentError("divergence requires a tensor of positive rank"))
    return
end
function checkranks(::Curl, args::NTuple{N, DTerm}) where {N}
    N == 1 || throw(ArgumentError("curl requires exactly one argument"))
    tensorrank(only(args)) == 1 || throw(ArgumentError("curl requires a rank-1 tensor (vector)"))
    return
end

# the component `I` of the gradient differentiates the component `tail(I)` of the argument along the axis `first(I)`
component(grad::Gradient, (t,)::Tuple{DTerm}, I) = grad.op[first(I)](component(t, Base.tail(I)))

# the derivatives are along the axes where the samples vary
slotaxes(::Gradient, (t,)::Tuple{DTerm}, space) = isnothing(space) ? nothing : (space.intrinsic, slotsof(t)...)

# the first index of the argument is contracted with the derivatives, which are along the axes where the samples vary
function evaluate(divg::Divergence, (t,)::Tuple{DTerm}, space)
    isnothing(space) && return nothing
    slots = packslots(t)
    first(slots) == space.intrinsic || contraction_error(space.intrinsic, first(slots))
    return pack(I -> sum((divg.op[i](t[i, I...]) for i in space.intrinsic); init = ZERO), Kind.None(), Base.tail(slots))
end

function evaluate(curl::Curl, (v,)::Tuple{DTerm}, space)
    isnothing(space) && return nothing
    axes = (1, 2, 3)
    packslots(v) == (axes,) && space.intrinsic == axes ||
        throw(ArgumentError(LazyString("curl is only supported for 3D vector fields in 3D, got the axes ", packslots(v), " and the derivatives along ", space.intrinsic)))
    return pack(Kind.None(), 1, axes) do (i,)
        j, k = mod1(i + 1, 3), mod1(i + 2, 3)
        curl.op[j](v[k]) - curl.op[k](v[j])
    end
end
