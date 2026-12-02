# stencils lifted to terms, the differential operators, and the pullbacks of terms along maps of positions

# a stencil lifted along axes, acting on every component of its arguments alike; without axes, it acts along every
# axis of the sample, in their order
struct Along <: Operator
    op::Stencil
    axes::Tuple{Vararg{Int}}
    function Along(op::Stencil, axes::Tuple{Vararg{Integer}})
        all(>(0), axes) || throw(ArgumentError("the lifted axes must be positive"))
        allunique(axes) || throw(ArgumentError("the lifted axes must be unique"))
        return new(op, map(Int, axes))
    end
end

"""
    getindex(op::Stencil, axes::Integer...)

The stencil `op` lifted along the `axes` of the grid, an operator on terms: `d[2](f)` differentiates along the second
axis, and `op[3, 1]` applies the first position of a stencil along two axes to the third axis and the second to the
first. A stencil called without lifting, `d(f)`, acts along every axis of the sample, so a stencil along one axis is
only defined in 1D.
"""
Base.getindex(op::Stencil, axis::Integer, axes::Integer...) = Along(op, (axis, axes...))

(op::Stencil)(args...) = Along(op, ())(args...)

liftedaxes(l::Along, x::Positions) = isempty(l.axes) ? labels(𝒜, x) : l.axes

# the component `I` of a term as a function of positions along axes
sampler(t::Term, I) = (lines::Line...) -> entry(t, I, place(lines...))

slots(::Along, args::Tuple) = common(args)
rule(l::Along, args::Tuple, I, x) = along(l.op, liftedaxes(l, x), map(a -> sampler(a, I), args), x)

"""
    Gradient(op, space = 𝒯)

The gradient with the derivative `op` along each axis, a [`Stencil`](@ref). It prepends a slot in `space`: by default
the tangent space of the sample, so that the derivatives run along the axes where the sample varies, e.g. the two
axes of a wall in 3D, and `trace(grad(φ))` has the derivatives of the domain on a wall. Derivatives and indices are
those of the reference space, the index space of the grid: on a mapped grid with the coordinates `X`, the frame is
`grad(X)` and the metric `grad(X) ⋅ grad(X)'`.
"""
struct Gradient <: Operator
    op::Stencil
    space::Reference
end
Gradient(op::Stencil) = Gradient(op, 𝒯)

slots(g::Gradient, (t,)::Tuple{Term}) = (g.space, t.slots...)

# the first index asks for the axis of the derivative
rule(g::Gradient, (t,)::Tuple{Term}, I, x) = along(g.op, (first(I),), (sampler(t, Base.tail(I)),), x)

"""
    Divergence(op, space = 𝒯)

The divergence with the derivative `op` along each axis, a [`Stencil`](@ref). It contracts the first slot of its
argument with the derivatives, so the slot must be in `space`, by default the tangent space of the sample, e.g.
`divg(𝒫 ⋅ v)` for an ambient vector `v` on a wall, see [`𝒫`](@ref).
"""
struct Divergence <: Operator
    op::Stencil
    space::Reference
end
Divergence(op::Stencil) = Divergence(op, 𝒯)

function slots(d::Divergence, (t,)::Tuple{Term})
    tensorrank(t) > 0 || throw(ArgumentError("the divergence requires a tensor of positive rank"))
    unify(first(t.slots), d.space)
    return Base.tail(t.slots)
end

function rule(d::Divergence, (t,)::Tuple{Term}, I, x)
    derivatives = labels(unify(first(t.slots), d.space), x)
    return total(along(d.op, (i,), (sampler(t, (i, I...)),), x) for i in derivatives)
end

"""
    Curl(op)

The curl with the derivative `op` along each axis, a [`Stencil`](@ref), for vectors in the tangent space of samples
that vary along three axes.
"""
struct Curl <: Operator
    op::Stencil
end

function slots(::Curl, (t,)::Tuple{Term})
    tensorrank(t) == 1 || throw(ArgumentError("the curl requires a vector"))
    return (unify(only(t.slots), 𝒯),)
end

function rule(c::Curl, (t,)::Tuple{Term}, (i,)::Tuple{Int}, x)
    j, k = cyclic(unify(only(t.slots), 𝒯), i, x)
    return along(c.op, (j,), (sampler(t, (k,)),), x) - along(c.op, (k,), (sampler(t, (j,)),), x)
end

# a term read at the positions mapped by `map`; the spaces of its slots are transported with the positions
struct Pull <: Operator
    map::PositionMap
end

slots(p::Pull, (t,)::Tuple{Term}) = map(s -> transport(p.map, s), t.slots)
rule(p::Pull, (t,)::Tuple{Term}, I, x) = value(t, I, p.map(x))

"""
    Project(element, axis)

An operator that reads its argument, which may be a tensor, on the element `element` of `axis`: the lower wall `↓`,
the upper wall `↑`, or the value independent of the axis `:`, see [`Collapsed`](@ref), e.g. `Project(↑, 2)(S)` is `S`
on the top wall in 2D. The other axes are read at the sample, and the projection is constant along `axis`.
"""
Project(element::Element, axis::Integer) = Pull(Collapse(element, axis))

"""
    trace(term)

The trace of a term of the domain on its walls: `term` is read with the walls of the sample opened, e.g.
`trace(p)[1//2, ↓]` is `p[1//2, (↓, 0)]`, the field `p` of the domain on its bottom wall, while `p[1//2, ↓]` is a field
of the bottom wall. Inside the trace the tensors are those of the domain, e.g. `trace(grad(p))` has the derivatives
along every axis of the domain, in the space [`𝒟`](@ref), while the derivatives of `grad(p)` on a wall are along the
wall.

A trace leads one domain up. In the data of a rule of an override of a field of a wall, the domain is the wall, so
`trace(k)` reads a field `k` of the wall on its edge, and `trace(trace(p))` reads a field `p` of the box there.
Axes collapsed to `:` are outside of every domain, and are kept.
"""
trace(t) = Pull(Open())(t)
