# boundary overrides: a term defined piecewise next to the walls of its domain

# wall patterns

"""
Abstract supertype of the patterns of the walls of a domain, used in the predicates of [`override`](@ref): `AnyWall`,
`LeftWall`, `RightWall`, `BottomWall`, `TopWall`, `BackWall`, `FrontWall`, [`Wall`](@ref) and [`AlongAxis`](@ref),
combined with `|`, `&` and `!`.
"""
abstract type WallPattern end

struct AnyWallPattern <: WallPattern end

"""
    AlongAxis(axis)

Matches both walls normal to `axis`.
"""
struct AlongAxis <: WallPattern
    axis::Int
end

"""
    Wall(axis, side)

Matches the wall normal to `axis` on the `side`, `↓` or `↑`.
"""
struct Wall <: WallPattern
    axis::Int
    side::Side
end

# the wall normal to the axis `back` axes before the last one, which points up, in a box where this is not the
# first axis
struct WallFromLast <: WallPattern
    back::Int
    side::Side
end

"Matches every wall."
const AnyWall = AnyWallPattern()
"Matches the lower wall of the first axis."
const LeftWall = Wall(1, ↓)
"Matches the upper wall of the first axis."
const RightWall = Wall(1, ↑)
"Matches the lower wall of the last axis in 2D and 3D."
const BottomWall = WallFromLast(0, ↓)
"Matches the upper wall of the last axis in 2D and 3D."
const TopWall = WallFromLast(0, ↑)
"Matches the lower wall of the second axis in 3D."
const BackWall = WallFromLast(1, ↓)
"Matches the upper wall of the second axis in 3D."
const FrontWall = WallFromLast(1, ↑)

# whether the pattern matches the wall normal to `axis` on the `side` of a box with `n` axes
matches(::AnyWallPattern, axis, side, n) = true
matches(p::AlongAxis, axis, side, n) = axis == p.axis
matches(p::Wall, axis, side, n) = axis == p.axis && side == p.side
matches(p::WallFromLast, axis, side, n) = n >= p.back + 2 && axis == n - p.back && side == p.side

struct EitherWall <: WallPattern
    p::WallPattern
    q::WallPattern
end
struct BothWalls <: WallPattern
    p::WallPattern
    q::WallPattern
end
struct NotWall <: WallPattern
    p::WallPattern
end

"""
    |(p::WallPattern, q::WallPattern)

Matches the walls matched by `p` or `q`.
"""
Base.:|(p::WallPattern, q::WallPattern) = EitherWall(p, q)

"""
    &(p::WallPattern, q::WallPattern)

Matches the walls matched by both `p` and `q`.
"""
Base.:&(p::WallPattern, q::WallPattern) = BothWalls(p, q)

"""
    !(p::WallPattern)

Matches the walls not matched by `p`.
"""
Base.:!(p::WallPattern) = NotWall(p)

matches(e::EitherWall, axis, side, n) = matches(e.p, axis, side, n) || matches(e.q, axis, side, n)
matches(b::BothWalls, axis, side, n) = matches(b.p, axis, side, n) && matches(b.q, axis, side, n)
matches(neg::NotWall, axis, side, n) = !matches(neg.p, axis, side, n)

# the regions next to a wall, by the sign of the distance of a sample into the domain

abstract type Region end

struct GhostRegion <: Region end
struct BoundaryRegion <: Region end
struct InteriorRegion <: Region end

# the region of the predicates that give none: the ghosts and the wall
struct DefaultRegion <: Region end

"Matches the samples outside the domain, at a negative distance from the wall."
const Ghost = GhostRegion()
"Matches the samples on the wall."
const Boundary = BoundaryRegion()
"Matches the samples inside the domain that are written in the frame of the wall, at a positive distance from it."
const Interior = InteriorRegion()

matches(::GhostRegion, d::Rational) = d < 0
matches(::BoundaryRegion, d::Rational) = iszero(d)
matches(::InteriorRegion, d::Rational) = d > 0
matches(::DefaultRegion, d::Rational) = d <= 0

# tensor patterns hold one index pattern per slot of the overridden term

struct Tangential end

"""
    𝐭

In the tensor pattern of a rule of [`override`](@ref), selects the components of a slot along every axis but the
normal of the wall. The slot is free: tensor data of the rule have one slot for it, in the tangent space of the wall,
e.g. `(𝐧, 𝐭) => WallValue(β * (𝒫 ⋅ trace(v)))` for a tangential traction proportional to the velocity.
"""
const 𝐭 = Tangential()

const IndexPattern = Union{Colon, Conormal, Tangential}
const TensorPattern = Tuple{Vararg{IndexPattern}}

# whether the component `c` of a slot matches at the wall normal to the axis of the line `i`
matches(::Colon, c, i::Line) = true
matches(::Conormal, c, i::Line) = c == i.axis
matches(::Tangential, c, i::Line) = c != i.axis

# the slot matched by `𝐧` is contracted with the conormal, and the other slots index the tensor data of the rule
isnormal(::Conormal) = true
isnormal(::Union{Colon, Tangential}) = false

# the components along the normal and the others are only defined for slots spanned by axes
checkslot(::Colon, ::IndexSpace) = nothing
checkslot(::Union{Conormal, Tangential}, ::Reference) = nothing
function checkslot(::Union{Conormal, Tangential}, s::IndexSpace)
    throw(ArgumentError(LazyString("`𝐧` and `𝐭` select components along the axes of the grid, and the slot is in the space ", s)))
end

# a predicate: the walls, the region next to them, and the components of the overridden term
struct Predicate
    wall::WallPattern
    region::Region
    comps::TensorPattern
end

# whether the component `I` of the sample is overridden at the wall next to it along the line `i`
function matches(p::Predicate, I, i::Line)
    matches(p.wall, i.axis, frame(i), length(i.x)) || return false
    return matches(p.region, distance(i)) && all(map((s, c) -> matches(s, c, i), p.comps, I))
end

# the first matching predicate of every wall next to the sample, ordered by the predicate: the walls are next to the
# axes whose positions are written in the frame of a wall
function candidates(predicates, I, x::Positions)
    found = Tuple{Int, Int}[]
    for axis in eachindex(x)
        isnothing(distance(x[axis])) && continue
        k = findfirst(p -> matches(p, I, Line(x, axis)), predicates)
        isnothing(k) || push!(found, (k, axis))
    end
    return sort!(found)
end

# rules

"""
Abstract supertype of the rules of [`override`](@ref). A rule is called on its data, e.g. `Add()(p)`, and
implements [`boundary_rule`](@ref).
"""
abstract type BoundaryRule end

"""
    boundary_rule(rule, u, data, i)

The value of the overridden component at a sample, a [`Scalar`](@ref). `i` is the [`Line`](@ref) through the sample
along the normal of the matched wall, with the wall on the side `frame(i)` at the distance `distance(i)`. `u` samples
the overridden component along the line, e.g. `u(i + 1)`, and every datum in the tuple `data` samples a datum of the
rule on the wall, e.g. `g(i)`.

At the sample itself, `u(i)` has the rules of the other walls next to the sample applied, and elsewhere `u` is the
whole override, e.g. the mirror image of a ghost next to another wall. So a rule matched inside the domain that reads
`u` at other positions inside must stop by itself, e.g. beyond some `distance(i)`. With `𝐧` slots in the tensor
pattern, `u` is the component along the outward conormal.

```julia
struct Penalty <: BoundaryRule end
Chmy.boundary_rule(::Penalty, u, (δ,), i) = u(i) + δ(i) / (1 + 2 * distance(i))
```
"""
function boundary_rule end

# a rule with its data, an item of `override`
struct RuleCall
    rule::BoundaryRule
    data::Tuple{Vararg{Term}}
end

(r::BoundaryRule)(data...) = RuleCall(r, map(asterm, data))

"""
    Add(p)

Adds `p` to the overridden term.
"""
struct Add <: BoundaryRule end
Add(p) = Add()(p)

"""
    Scale(w)

Multiplies the overridden term by `w`.
"""
struct Scale <: BoundaryRule end
Scale(w) = Scale()(w)

# a term that is not a rule call replaces the overridden term
struct Replace <: BoundaryRule end

boundary_rule(::Add, u, (p,)::Tuple{Any}, i) = u(i) + p(i)
boundary_rule(::Scale, u, (w,)::Tuple{Any}, i) = w(i) * u(i)
boundary_rule(::Replace, u, (v,)::Tuple{Any}, i) = v(i)

"""
    WallData(g, a₀, coeffs...; npoints = 1)
    WallData(npoints)(g, a₀, coeffs...)

Imposes the constraint `Σₖ aₖ ∂ₙᵏ u = g` on the wall, with the outward normal derivatives `∂ₙ` and the coefficients
`(a₀, coeffs...)`, at most `npoints + 1` of them. The sample is extrapolated with [`Extrapolate`](@ref) from `npoints`
samples inside the domain, starting at the mirror image of the sample through the wall, or at the next sample for a
sample on the wall. The data and the coefficients are terms of the wall, see [`override`](@ref).
"""
struct WallData <: BoundaryRule
    npoints::Int
    function WallData(npoints::Integer)
        npoints >= 1 || throw(ArgumentError("wall data require at least one extrapolation point"))
        return new(npoints)
    end
end

function (w::WallData)(g, a₀, coeffs...)
    length(coeffs) <= w.npoints || throw(ArgumentError(LazyString(w.npoints, " points determine a constraint up to the derivative of order ", w.npoints)))
    return RuleCall(w, map(asterm, (g, a₀, coeffs...)))
end

WallData(g, a₀, coeffs...; npoints = 1) = WallData(npoints)(g, a₀, coeffs...)

"""
    WallValue(g; npoints = 1)

Imposes the value `g` on the wall, see [`WallData`](@ref).
"""
WallValue(g; npoints = 1) = WallData(g, 1; npoints)

"""
    WallDerivative(g; npoints = 1)

Imposes the outward normal derivative `g` on the wall, see [`WallData`](@ref).
"""
WallDerivative(g; npoints = 1) = WallData(g, 0, 1; npoints)

function boundary_rule(w::WallData, u, (g, coeffs...)::Tuple, i)
    d, s = distance(i), outward(frame(i))
    d <= 0 || throw(ArgumentError(LazyString("wall data can only be imposed on the wall or in the ghost region, got the distance ", d, " into the domain")))
    # the nodes start at the mirror image of the sample, or at the next sample on the wall, against the outward normal
    start = iszero(d) ? 1 : -2d
    nodes = [-s * (start + k) for k in 0:(w.npoints - 1)]
    # the derivatives along the outward normal are the derivatives along the axis times `sᵏ`
    scaled = ntuple(k -> (j -> s^(k - 1) * coeffs[k](j)), length(coeffs))
    return stencil(Extrapolate(s * d, nodes), (u, g, scaled...), i)
end

# overrides

# the term `u` overridden next to the walls, called on `u` and the data of the rules, `counts[k]` of them for the
# rule `k`
struct Override <: Operator
    predicates::Tuple{Vararg{Predicate}}
    rules::Tuple{Vararg{BoundaryRule}}
    counts::Tuple{Vararg{Int}}
end

# the data of the rule `k`
function ruledata(o::Override, args::Tuple, k)
    offset = 1 + sum(o.counts[1:(k - 1)]; init = 0)
    return args[(offset + 1):(offset + o.counts[k])]
end

# the tensor pattern has one index pattern per slot, and the data are scalars, applied to every matched component,
# or tensors with one slot per free slot of the pattern
function slots(o::Override, args::Tuple)
    u = first(args)
    for (k, p) in enumerate(o.predicates)
        length(p.comps) == tensorrank(u) || throw(ArgumentError(LazyString("the tensor pattern ", p.comps, " does not match the rank ", tensorrank(u), " of the overridden term")))
        foreach(checkslot, p.comps, u.slots)
        free = freeslots(p, u.slots)
        for g in ruledata(o, args, k)
            tensorrank(g) in (0, length(free)) || throw(ArgumentError(LazyString("the data of a rule must be scalars or tensors of rank ", length(free))))
            # tensor data are in spaces of the kind of the free slots, and spaces spanned by axes are compared at
            # the matched sample, see `checkdata`
            tensorrank(g) == 0 || foreach(unify, g.slots, free)
        end
    end
    return u.slots
end

# the items of the free slots, e.g. the components indexing the tensor data of a rule, and the sign of the
# constrained component: the product of the outward directions of the slots contracted with the conormal
freeslots(p::Predicate, items) = Tuple(c for (s, c) in zip(p.comps, items) if !isnormal(s))
orientation(p::Predicate, i::Line) = outward(frame(i))^count(isnormal, p.comps)

# the positions on the wall next to a line, where the data of a rule are sampled: the walls of the sample hold the
# domain of the override, and the wall of the line is a wall of this domain
wallplace(i::Line) = Collapse(frame(i), i.axis)(map(deepened, i.x))

# the axes that a slot of tensor data must span on the wall: those of the free slot at the sample, without the
# normal axis for a tangential slot
required(::Colon, s::IndexSpace, i::Line) = labels(s, i.x)
required(::Tangential, s::IndexSpace, i::Line) = filter(!=(i.axis), labels(s, i.x))

spans(::AnySpace, axes, y) = true
spans(s::IndexSpace, axes, y) = issetequal(labels(s, y), axes)

function checkdata(p::Predicate, u::Term, g::Term, i::Line)
    tensorrank(g) == 0 && return
    y = wallplace(i)
    for (s, space, dataspace) in zip(freeslots(p, p.comps), freeslots(p, u.slots), g.slots)
        axes = required(s, space, i)
        spans(dataspace, axes, y) || throw(DimensionMismatch(LazyString("the data of the rule are in the space ", dataspace, " on the wall, and the overridden slot requires the axes ", axes, "; convert them explicitly, e.g. with `𝒫` or `trace`")))
    end
    return
end

# a rule reads the whole override at other positions, so the rule of the override needs its term
rule(o::Override, args::Tuple, I, x) = overridden(o, Term(o, args), I, x, candidates(o.predicates, I, x))

# the overridden component at the sample, with the rules of the candidates applied, the first one outermost
function overridden(o::Override, t::Term, I, x, cands)
    isempty(cands) && return value(first(t.args), I, x)
    k, axis = first(cands)
    p, i = o.predicates[k], Line(x, axis)
    data = ruledata(o, t.args, k)
    foreach(g -> checkdata(p, first(t.args), g, i), data)
    s = orientation(p, i)
    # the constrained component seen by the rule: the rules applied later at the sample, and the whole override
    # elsewhere, e.g. at the mirror image of a ghost
    u(j) = s * (j.x == x ? overridden(o, t, I, x, cands[2:end]) : value(t, I, j.x))
    # the data are terms of the wall, indexed by the free components
    free = freeslots(p, I)
    samplers = map(g -> (j -> entry(g, free, wallplace(j))), data)
    return s * boundary_rule(o.rules[k], u, samplers, i)
end

# the user interface

asrule(r::RuleCall) = r
asrule(r) = Replace()(r)

splititem(item::Pair) = (first(item), last(item))
splititem(rule) = (AnyWall, rule)

# an index pattern as it is written: `:`, `𝐭`, or the conormal `𝐧`, a term
const IndexItem = Union{Colon, Tangential, Term}

indexpattern(x::Union{Colon, Tangential}) = x
indexpattern(t::Term) = indexpattern(t.head, t)
indexpattern(c::Conormal, t) = c
indexpattern(::Operator, t) = throw(ArgumentError(LazyString(t, " is not an index pattern, `𝐧`, `𝐭` or `:`")))

# a predicate given as a pattern, or a tuple of a wall pattern, a region, and a tensor or index pattern; the missing
# parts default to every wall, the ghosts and the wall, and every component
aspredicate(t::Tuple, rank) = predicate(foldl(setpattern, t; init = (nothing, nothing, nothing)), rank)
aspredicate(t::Tuple{Vararg{IndexItem}}, rank) = aspredicate((t,), rank)
aspredicate(x, rank) = aspredicate((x,), rank)

setpattern((w, r, c), x::WallPattern) = (given(w, x), r, c)
setpattern((w, r, c), x::Region) = (w, given(r, x), c)
setpattern((w, r, c), x::IndexItem) = (w, r, given(c, (indexpattern(x),)))
setpattern((w, r, c), x::Tuple{Vararg{IndexItem}}) = (w, r, given(c, map(indexpattern, x)))
setpattern(spec, x) = throw(ArgumentError(LazyString(x, " is not a wall pattern, a region, or a tensor pattern")))

# every part of a predicate is given at most once
given(::Nothing, x) = x
function given(first, x)
    throw(ArgumentError(LazyString("a predicate has one wall pattern, one region and one tensor pattern, got both ", first, " and ", x, "; wall patterns are combined with `|`, and index patterns are given in one tuple")))
end

function predicate((w, r, c), rank)
    return Predicate(something(w, AnyWall), something(r, DefaultRegion()), something(c, ntuple(_ -> (:), rank)))
end

"""
    override(u, items...)

The term `u` overridden next to the walls of its domain. Every item is a rule, or a pair `predicate => rule`. A
predicate is a wall pattern, see [`WallPattern`](@ref), a region `Ghost`, `Boundary` or `Interior`, a tensor pattern,
or a tuple of them; without a wall pattern it matches every wall, without a region the ghosts and the wall, and
without a tensor pattern every component. A rule is a rule call, e.g. `WallValue(g)`, see [`BoundaryRule`](@ref), or
a term or a number, which replaces `u`.

```julia
override(u, LeftWall => WallValue(1), WallDerivative(0))
override(V, (Boundary, 𝐧) => 0)
override(σ, (TopWall, (𝐧, :)) => WallValue(t), (BottomWall, (𝐧, 𝐭)) => WallValue(0))
override(r, (AnyWall, Interior) => Penalty()(g - trace(u)))
```

A sample is next to the walls of the axes whose positions are written in the frame of a wall, e.g. `(↓, -1//2)`. At
each of these walls the first matching predicate selects its rule, and the rules are applied in the order of the
predicates, the first one outermost.

A tensor pattern has one index pattern per slot of `u`: `𝐧` selects the component along the normal of the wall, and
the rule constrains the component contracted with the outward conormal, so `𝐧 => WallValue(g)` is `V ⋅ 𝐧 = g` on
every wall; [`𝐭`](@ref) selects the other components, and `:` every component. The slots of `𝐭` and `:` are free:
scalar data apply to every matched component as they are, and tensor data have one slot per free slot.

The data of a rule are terms of the matched wall: a field `g` is sampled on the wall, e.g. `g[↓, 1//2]`, its
derivatives run along the wall, and `𝐧` is the conormal of the wall. Values of the domain are read with
[`trace`](@ref), e.g. `WallValue(trace(v) ⋅ 𝐧)`. The domain of the data is the wall, so a datum may be overridden
next to the walls of the wall, which is how conditions on edges and corners are given:

```julia
h̃ = override(h, BackWall => WallValue(c))    # a field of the left wall, with a value on its back edge
ũ = override(u, LeftWall => WallValue(h̃))    # the value of `u` on the left wall
```

At a ghost next to two walls, the datum of the first rule is sampled at a ghost position of its wall, so data that
vary along the wall need such an override there.
"""
function override(u, items...)
    term = asterm(u)
    parts = map(splititem, items)
    predicates = map(p -> aspredicate(first(p), tensorrank(term)), parts)
    calls = map(p -> asrule(last(p)), parts)
    data = (Iterators.flatten(map(c -> c.data, calls))...,)
    return Override(predicates, map(c -> c.rule, calls), map(c -> length(c.data), calls))(term, data...)
end
