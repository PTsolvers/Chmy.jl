# Fornberg recurrence for the weights of the derivatives up to the order `m` at zero
#
# the weights are derivatives at zero of the Lagrange basis polynomials over the nodes `x`; the recurrence builds them
# incrementally, adding one node per outer iteration, and `c[j, k + 1]` holds the weight of node `j` for the `k`-th
# derivative using nodes `1:i`; `c1` and `c2` are the products of distances from the previous and the new node to all
# preceding nodes, `c4` and `c5` are the new and the previous node positions
function fornberg(x, m)
    T = eltype(x)
    n = length(x)
    c = zeros(T, n, m + 1)
    c[1, 1] = 1
    c1 = one(T)
    c4 = x[1]
    for i in 2:n
        mn = min(i, m + 1)
        c2 = one(T)
        c5, c4 = c4, x[i]
        for j in 1:(i - 1)
            c3 = x[i] - x[j]
            c2 *= c3
            if j == i - 1
                for k in mn:-1:2
                    c[i, k] = c1 * ((k - 1) * c[i - 1, k - 1] - c5 * c[i - 1, k]) / c2
                end
                c[i, 1] = -c1 * c5 * c[i - 1, 1] / c2
            end
            for k in mn:-1:2
                c[j, k] = (c4 * c[j, k] - (k - 1) * c[j, k - 1]) / c3
            end
            c[j, 1] = c4 * c[j, 1] / c3
        end
        c1 = c2
    end
    return c
end

# `n` nodes with unit spacing centred on the evaluation point, on half-integer offsets for even `n`
centred(n) = ((1 - n) // 2):((n - 1) // 2)

# the nodes as offsets from the evaluation point
function offsets(nodes)
    x = Tuple(checkoffset(n) for n in nodes)
    allunique(x) || throw(ArgumentError("the nodes must be unique"))
    return x
end

"""
    Interpolate(order, nodes)

The `order`-th derivative at the evaluation point of the polynomial interpolating the argument at `nodes`, the offsets
from the evaluation point in grid units, e.g. `Interpolate(2, (-1, 0, 1))`. Along an axis where the sample does not
vary, see [`Collapsed`](@ref), the value is the argument there, and derivatives throw.
"""
struct Interpolate <: Stencil
    order::Int
    nodes::Tuple{Vararg{Rational{Int}}}
    weights::Tuple{Vararg{Rational{Int}}}
    function Interpolate(order::Integer, nodes)
        order >= 0 || throw(ArgumentError("the order of the derivative must be nonnegative"))
        x = offsets(nodes)
        length(x) > order || throw(ArgumentError(LazyString("a derivative of order ", order, " requires more than ", order, " nodes")))
        return new(order, x, Tuple(fornberg(collect(x), order)[:, order + 1]))
    end
end

"""
    Interpolate(nodes)

The value at the evaluation point of the polynomial interpolating the argument at `nodes`, see
[`Interpolate(order, nodes)`](@ref Interpolate).
"""
Interpolate(nodes) = Interpolate(0, nodes)

# the weighted sum of the samples at the nodes, nodes with zero weights are not sampled
function stencil(d::Interpolate, (f,)::Tuple{Any}, i::Line)
    return sumof(0, ((f(i + x), w) for (x, w) in zip(d.nodes, d.weights) if !iszero(w)))
end

# an argument that is constant along the axis is interpolated as it is, and has no derivatives
function offaxis(d::Interpolate, (f,)::Tuple{Any}, i::Line)
    iszero(d.order) || throw(ArgumentError(LazyString("derivatives along an axis where the sample does not vary are not defined, at the positions ", i.x, "; take the derivatives of the domain on a wall inside `trace`")))
    return f(i)
end

"""
    Extrapolate(position, nodes)

Called as `Extrapolate(position, nodes)[axis](u, g, a₀, a₁, …)`, the value at the evaluation point of the polynomial
equal to `u` at `nodes` and satisfying the constraint `Σₖ aₖ p⁽ᵏ⁾ = g` at `position`, with the derivatives along the
axis. The position and the nodes are offsets from the evaluation point in grid units, and `g` and the coefficients `aₖ`
are sampled at the position, e.g. the value `g` on a wall half a spacing away is `Extrapolate(1//2, (1, 2))[1](u, g, 1)`,
the derivative `(u, g, 0, 1)`, and the Robin condition `(u, g, a, b)`.
"""
struct Extrapolate <: Stencil
    position::Rational{Int}
    nodes::Tuple{Vararg{Rational{Int}}}
    # the weights of the derivatives at the position: the rows for the evaluation point and then the nodes, the
    # columns for the orders from zero
    weights::Tuple{Vararg{Tuple{Vararg{Rational{Int}}}}}
    function Extrapolate(position, nodes)
        y = checkoffset(position)
        x = offsets(nodes)
        0 in x && throw(ArgumentError("the evaluation point cannot be a node of the extrapolation"))
        n = length(x) + 1
        c = fornberg([p - y for p in (0 // 1, x...)], n - 1)
        return new(y, x, Tuple(Tuple(c[j, :]) for j in 1:n))
    end
end

# the constraint applied to the Lagrange basis polynomials gives `r₀ p(0) + Σⱼ rⱼ u(i + xⱼ) = g`, solved for `p(0)`
function stencil(e::Extrapolate, (u, g, a...)::Tuple, i::Line)
    1 <= length(a) <= length(e.nodes) + 1 ||
        throw(ArgumentError(LazyString("an extrapolation on ", length(e.nodes), " nodes requires a field, the data, and 1 to ", length(e.nodes) + 1, " coefficients")))
    y = i + e.position
    coeffs = map(c -> c(y), a)
    row(j) = sum((coeffs[k] * e.weights[j][k] for k in eachindex(coeffs)); init = ZERO)
    r0 = row(1)
    r0 == ZERO && throw(ArgumentError("the constraint of the extrapolation does not depend on the extrapolated value"))
    known = ZERO
    for (j, x) in enumerate(e.nodes)
        r = row(j + 1)
        # nodes with zero weights in the constraint are not sampled
        r == ZERO || (known += r / r0 * u(i + x))
    end
    return g(y) / r0 - known
end

"""
Abstract supertype of the policies choosing the nodes of [`InterpolateFrom`](@ref) next to the walls. A policy
implements `Chmy.wallnodes(policy, nodes, c)`, which returns the nodes used at the coordinate `c`, given the vector of
the `nodes` centred on `c`, as offsets from `c` to the positions of the argument.
"""
abstract type WallPolicy end

struct ReduceOrderPolicy <: WallPolicy end
struct KeepOrderPolicy <: WallPolicy end
struct ReadGhostsPolicy <: WallPolicy end

"Drops the nodes outside the domain, down to the nearest node inside, which lowers the order next to the walls."
const ReduceOrder = ReduceOrderPolicy()
"Shifts the nodes inside the domain, which keeps the order next to the walls."
const KeepOrder = KeepOrderPolicy()
"Keeps the nodes outside the domain, whose samples are read from the argument, e.g. from halos or an override."
const ReadGhosts = ReadGhostsPolicy()

wallnodes(::ReadGhostsPolicy, nodes, c::Coord) = nodes

# the nodes move inward until the outermost one is the outermost position of the argument inside the domain, as the
# nodes are on the lattice of these positions
function wallnodes(::KeepOrderPolicy, nodes, c::Coord)
    any(x -> isghost(c + x), nodes) || return nodes
    shift = ceil(Int, -minimum(x -> distance(c + x), nodes))
    return map(x -> x - outward(c.frame) * shift, nodes)
end

# the nodes inside the domain, or the outermost position of the argument inside the domain if no node is inside
function wallnodes(::ReduceOrderPolicy, nodes, c::Coord)
    inside = filter(x -> !isghost(c + x), nodes)
    isempty(inside) || return inside
    return [argmin(x -> distance(c + x), wallnodes(KeepOrder, nodes, c))]
end

# the number of nodes of interpolations on the staggered grid, even so that they are centred on the evaluation point
function checkorder(order::Integer)
    (order >= 2 && iseven(order)) || throw(ArgumentError(LazyString("the order of interpolation must be even and at least 2, got ", order)))
    return Int(order)
end

"""
    InterpolateFrom(location; order = 2, wall = ReduceOrder)

The value at the evaluation point of the polynomial interpolating the argument at the `order` positions nearest to
it at the `location`, `𝓅` or `𝓈`, and the argument itself at the `location`, e.g. `InterpolateFrom(𝓈)` interpolates
linearly from the segments. Next to the walls, the nodes are chosen by the [`WallPolicy`](@ref) `wall`. Along an axis
where the sample does not vary, the argument is read as it is.
"""
struct InterpolateFrom <: Stencil
    location::Union{Point, Segment}
    order::Int
    wall::WallPolicy
    function InterpolateFrom(location::Union{Point, Segment}, order::Integer, wall::WallPolicy)
        return new(location, checkorder(order), wall)
    end
end
InterpolateFrom(location; order = 2, wall = ReduceOrder) = InterpolateFrom(location, order, wall)

# away from the location, the nodes are the positions at the location centred on the coordinate, as chosen by the
# wall policy
function stencil(r::InterpolateFrom, (f,)::Tuple{Any}, i::Line)
    location(i) == r.location && return f(i)
    return stencil(Interpolate(wallnodes(r.wall, collect(centred(r.order)), coord(i))), (f,), i)
end

offaxis(::InterpolateFrom, (f,)::Tuple{Any}, i::Line) = f(i)
