# pointwise functions, unit tensors, and the tensor algebra

# the slots shared by the tensor arguments
function common(args)
    tensors = filter(a -> tensorrank(a) > 0, args)
    isempty(tensors) && return ()
    allequal(map(tensorrank, tensors)) || throw(ArgumentError("the tensor arguments must have the same rank"))
    return reduce((a, b) -> map(unify, a, b), map(t -> t.slots, tensors))
end

# the component `I` of a tensor argument, and a scalar argument as it is: scalars apply to every component
entry(a::Term, I, x) = value(a, tensorrank(a) == 0 ? () : I, x)

# a function applied to every component of its tensor arguments alike, and to its scalar arguments
pointwise(f, args, I, x) = apply(f, map(a -> entry(a, I, x), args)...)

"""
    Fun(f)

The function `f` of scalars as an operator, e.g. `Fun(viscosity)(T, p)`: its value at a sample is `f` of the values of
its arguments there. Sums and differences, and products and quotients by scalars, also act on tensors, component by
component; other functions are broadcast over the components of tensors, e.g. `sin.(A)`.
"""
struct Fun <: Operator
    f::Any
end

slots(op::Fun, args::Tuple) = funslots(op.f, args)
rule(op::Fun, args::Tuple, I, x) = pointwise(op.f, args, I, x)

function funslots(f, args)
    all(a -> tensorrank(a) == 0, args) || throw(ArgumentError(LazyString("the arguments of `", f, "` must be scalars, broadcast it over tensors")))
    return ()
end
function funslots(::Union{typeof(+), typeof(-)}, args)
    allequal(map(tensorrank, args)) || throw(ArgumentError("the terms of a sum must have the same rank"))
    return common(args)
end
function funslots(::typeof(*), args)
    count(a -> tensorrank(a) > 0, args) <= 1 || throw(ArgumentError("at most one tensor in a product, use `⋅`, `⊡` or `⊗`"))
    return common(args)
end
function funslots(::Union{typeof(/), typeof(//)}, (a, b)::Tuple{Term, Term})
    tensorrank(b) == 0 || throw(ArgumentError("the denominator must be a scalar"))
    return a.slots
end

# a function broadcast over the components of tensors
struct Elementwise <: Operator
    f::Any
end

slots(::Elementwise, args::Tuple) = common(args)
rule(op::Elementwise, args::Tuple, I, x) = pointwise(op.f, args, I, x)

# unit tensors

# the unit tensor between two spaces: the identity of a space, or the inclusion between spaces spanned by axes
struct Identity <: Operator
    row::IndexSpace
    col::IndexSpace
    function Identity(row::IndexSpace, col::IndexSpace)
        row == col || (isreference(row) && isreference(col)) || throw(SpaceMismatch(row, col))
        return new(row, col)
    end
end

slots(op::Identity, ::Tuple{}) = (op.row, op.col)
rule(::Identity, ::Tuple{}, (i, j)::Tuple{Int, Int}, x) = i == j ? ONE : ZERO

# the zero tensor, which belongs to every space
struct Zero <: Operator
    rank::Int
end

slots(op::Zero, ::Tuple{}) = ntuple(_ -> AnySpace(), op.rank)
rule(::Zero, ::Tuple{}, I, x) = ZERO

# the outward conormal of the only wall of the domain that the sample is on
struct Conormal <: Operator end

slots(::Conormal, ::Tuple{}) = (𝒜,)

function wallaxis(x::Positions)
    walls = findall(!iszero ∘ walldirection, x)
    length(walls) == 1 || throw(ArgumentError(LazyString("the conormal `𝐧` is defined at samples on exactly one wall of the domain, got the positions ", x)))
    return only(walls)
end

function rule(::Conormal, ::Tuple{}, (i,)::Tuple{Int}, x)
    a = wallaxis(x)
    return i == a ? Scalar(walldirection(x[a])) : ZERO
end

"""
    𝐧

The outward unit conormal of the wall that a sample is on, an ambient vector: in the data of a rule of
[`override`](@ref) the wall matched by the rule, and in a term sampled on a wall, e.g. `(𝐧 ⋅ trace(σ) ⋅ 𝐧)[1//2, ↓]`,
the wall of the sample. It is defined where exactly one wall of the domain is collapsed, so not inside the domain,
not on edges, and not inside [`trace`](@ref), which leaves the wall. In the tensor pattern of a rule, `𝐧` selects
the slot contracted with the conormal, see [`override`](@ref).
"""
const 𝐧 = Term(Conormal(), ())

"""
    ℐ(space)
    ℐ(row, col)
    ℐ(rank)

The unit tensor of an index space, e.g. `ℐ(𝒯)`, whose trace is the dimension of the space at a sample. With two
spaces spanned by axes, the unit tensor between them: one for equal axes and zero otherwise, which restricts a
vector to a smaller space, or extends it by zero to a larger one, e.g. `ℐ(𝒟, 𝒜)`, see [`𝒫`](@ref). `ℐ(2)` is the
ambient identity `ℐ(𝒜)`, and `ℐ(0)` is one.
"""
ℐ(space::IndexSpace) = ℐ(space, space)
ℐ(row::IndexSpace, col::IndexSpace) = Term(Identity(row, col), ())
function ℐ(rank::Integer)
    rank == 0 && return asterm(1)
    rank == 2 || throw(ArgumentError(LazyString("the identity is a tensor of rank 2, got the rank ", rank)))
    return ℐ(𝒜)
end

"""
    𝒪(rank)

The zero tensor of the given rank, which belongs to every index space; `𝒪(0)` is zero.
"""
𝒪(rank::Integer) = rank == 0 ? asterm(0) : Term(Zero(rank), ())

"""
    𝒫

The unit tensor `ℐ(𝒯, 𝒜)` between the tangent space of a sample and the ambient space, the differential of the
inclusion of the wall in the box: `𝒫 ⋅ v` is the tangential part of an ambient vector `v`, and `w ⋅ 𝒫` the ambient
vector of a tangent vector `w`. `𝒫 ⋅ 𝒫'` is the identity of the tangent space, and inside the domain `𝒫` is `ℐ(2)`.
"""
const 𝒫 = ℐ(𝒯, 𝒜)

# arithmetic and functions of terms and numbers

for f in (:+, :-, :*, :/, ://, :^, BINARY...)
    @eval begin
        Base.$f(a::Term, b::Union{Term, Number}) = Fun($f)(a, b)
        Base.$f(a::Number, b::Term) = Fun($f)(a, b)
    end
end
Base.:+(a::Term) = a
Base.:-(a::Term) = Fun(-)(a)

for f in UNARY
    @eval Base.$f(a::Term) = Fun($f)(a)
end

Base.ifelse(c::Term, a::Union{Term, Number}, b::Union{Term, Number}) = Fun(ifelse)(c, a, b)

# broadcasting over terms builds the term of the function applied to every component, e.g. `sin.(A)` and `A .^ 2`
struct TermStyle <: Base.Broadcast.BroadcastStyle end

Base.BroadcastStyle(::Type{Term}) = TermStyle()
Base.BroadcastStyle(style::TermStyle, ::Base.Broadcast.BroadcastStyle) = style
Base.BroadcastStyle(style::TermStyle, ::Base.Broadcast.Unknown) = style
Base.broadcastable(t::Term) = t

Base.Broadcast.broadcasted(::TermStyle, f, args...) = Elementwise(f)(args...)

# a literal power arrives with the function and the exponent in references
function Base.Broadcast.broadcasted(::TermStyle, ::typeof(Base.literal_pow), f::Base.RefValue, a::Term, ::Base.RefValue{Val{N}}) where {N}
    return Elementwise(f[])(a, N)
end

# tensor algebra

struct Outer <: Operator end

slots(::Outer, (a, b)::Tuple{Term, Term}) = (a.slots..., b.slots...)
function rule(::Outer, (a, b)::Tuple{Term, Term}, I, x)
    return value(a, I[1:tensorrank(a)], x) * value(b, I[(tensorrank(a) + 1):end], x)
end

# the contraction of the last `n` slots of the first argument with the first `n` slots of the second
struct Dot <: Operator
    n::Int
end

# the spaces of the contracted slots
contracted(d::Dot, a, b) = map(unify, a.slots[(tensorrank(a) - d.n + 1):end], b.slots[1:d.n])

function slots(d::Dot, (a, b)::Tuple{Term, Term})
    (tensorrank(a) >= d.n && tensorrank(b) >= d.n) || throw(ArgumentError(LazyString("a contraction of ", d.n, " slots requires tensors of at least this rank")))
    contracted(d, a, b)
    return (a.slots[1:(tensorrank(a) - d.n)]..., b.slots[(d.n + 1):end]...)
end

# the sum over the labels of the contracted spaces at the positions of the sample
function rule(d::Dot, (a, b)::Tuple{Term, Term}, I, x)
    free = tensorrank(a) - d.n
    ranges = map(s -> labels(s, x), contracted(d, a, b))
    left, right = I[1:free], I[(free + 1):end]
    return total(value(a, (left..., K...), x) * value(b, (K..., right...), x) for K in Iterators.product(ranges...))
end

# the slots of a matrix, and the space of both of them if they are in one
function matrixslots(t::Term)
    tensorrank(t) == 2 || throw(ArgumentError("a tensor of rank 2 is required"))
    return t.slots
end
square(t::Term) = unify(matrixslots(t)...)

struct Transpose <: Operator end

slots(::Transpose, (t,)::Tuple{Term}) = reverse(matrixslots(t))
rule(::Transpose, (t,)::Tuple{Term}, I, x) = value(t, reverse(I), x)

# the symmetric part for the sign 1, and the antisymmetric part for -1
struct SymmetricPart <: Operator
    sign::Int
end

slots(::SymmetricPart, (t,)::Tuple{Term}) = (square(t), square(t))
rule(p::SymmetricPart, (t,)::Tuple{Term}, (i, j)::Tuple{Int, Int}, x) = (value(t, (i, j), x) + p.sign * value(t, (j, i), x)) / 2

struct MatrixTrace <: Operator end

slots(::MatrixTrace, (t,)::Tuple{Term}) = (square(t); ())
rule(::MatrixTrace, (t,)::Tuple{Term}, ::Tuple{}, x) = total(value(t, (k, k), x) for k in labels(square(t), x))

struct DiagonalPart <: Operator end

slots(::DiagonalPart, (t,)::Tuple{Term}) = (square(t),)
rule(::DiagonalPart, (t,)::Tuple{Term}, (i,)::Tuple{Int}, x) = value(t, (i, i), x)

# the rows and the columns of a matrix, which may be in different spaces of the same dimension, e.g. a frame
function rowscols(t::Term, x)
    rows, cols = labels(t.slots[1], x), labels(t.slots[2], x)
    length(rows) == length(cols) || throw(DimensionMismatch(LazyString("the matrix is not square, its slots ", t.slots, " have the labels ", rows, " and ", cols)))
    return rows, cols
end

dropat(c, k) = (c[1:(k - 1)]..., c[(k + 1):end]...)

# the determinant of the components with the rows `r` and the columns `c`, expanded along the first row
function minor(t::Term, r, c, x)
    isempty(r) && return ONE
    return total((-1)^(k + 1) * value(t, (first(r), c[k]), x) * minor(t, Base.tail(r), dropat(c, k), x) for k in eachindex(c))
end

function cofactor(t::Term, i, j, x)
    rows, cols = rowscols(t, x)
    pi, pj = findfirst(==(i), rows), findfirst(==(j), cols)
    return (-1)^(pi + pj) * minor(t, dropat(rows, pi), dropat(cols, pj), x)
end

struct Determinant <: Operator end

slots(::Determinant, (t,)::Tuple{Term}) = (matrixslots(t); ())
rule(::Determinant, (t,)::Tuple{Term}, ::Tuple{}, x) = minor(t, rowscols(t, x)..., x)

struct Cofactor <: Operator end

slots(::Cofactor, (t,)::Tuple{Term}) = matrixslots(t)
rule(::Cofactor, (t,)::Tuple{Term}, (i, j)::Tuple{Int, Int}, x) = cofactor(t, i, j, x)

struct Inverse <: Operator end

slots(::Inverse, (t,)::Tuple{Term}) = reverse(matrixslots(t))
rule(::Inverse, (t,)::Tuple{Term}, (i, j)::Tuple{Int, Int}, x) = cofactor(t, j, i, x) / value(det(t), (), x)

# the cross product in any space with three labels
struct Cross <: Operator end

function slots(::Cross, (a, b)::Tuple{Term, Term})
    (tensorrank(a) == 1 && tensorrank(b) == 1) || throw(ArgumentError("the cross product requires two vectors"))
    return (unify(only(a.slots), only(b.slots)),)
end

# the labels after `i` in the cyclic order of the three labels of a space
function cyclic(space::IndexSpace, i, x)
    l = labels(space, x)
    length(l) == 3 || throw(DimensionMismatch(LazyString("the space ", space, " has the labels ", l, ", three are required")))
    k = findfirst(==(i), l)
    return l[mod1(k + 1, 3)], l[mod1(k + 2, 3)]
end

function rule(::Cross, (a, b)::Tuple{Term, Term}, (i,)::Tuple{Int}, x)
    j, k = cyclic(unify(only(a.slots), only(b.slots)), i, x)
    return value(a, (j,), x) * value(b, (k,), x) - value(a, (k,), x) * value(b, (j,), x)
end

# the operators of the tensor algebra

# a tensor contracted with its inverse is the identity of its space, if both of its slots are in one space
inverted(::Inverse, t::Term) = only(t.args)
inverted(::Operator, t::Term) = nothing
cancels(a::Term, b::Term) = inverted(a.head, a) === b && allequal(b.slots)

function contract(a::Term, b::Term, n::Int)
    n == 1 && (cancels(a, b) || cancels(b, a)) && return ℐ(first(a.slots))
    return Dot(n)(a, b)
end

"""
    ⋅(a::Term, b::Term)

The contraction of the last slot of `a` with the first slot of `b`, which must be in the same index space. A tensor
contracted with its inverse is the identity of its space, e.g. `inv(g) ⋅ g` is `ℐ(𝒯)` for a metric `g`.
"""
⋅(a::Term, b::Term) = contract(a, b, 1)

"""
    ⊡(a, b)

The double contraction of the last two slots of `a` with the first two slots of `b`.
"""
⊡(a::Term, b::Term) = contract(a, b, 2)

"""
    ⊗(a, b)

The tensor product, with the slots of `a` followed by the slots of `b`.
"""
⊗(a::Term, b::Term) = Outer()(a, b)

"""
    ×(a::Term, b::Term)

The cross product of two vectors in a space with three axes.
"""
×(a::Term, b::Term) = Cross()(a, b)

"""
    adjoint(t::Term)

The transpose of a tensor of rank 2, written `t'`, without complex conjugation.
"""
Base.adjoint(t::Term) = tensorrank(t) == 0 ? t : Transpose()(t)

"""
    transpose(t::Term)

The transpose of a tensor of rank 2, the same as `t'`.
"""
transpose(t::Term) = t'

"""
    sym(t)

The symmetric part `(t + t') / 2` of a tensor of rank 2, whose slots must be in the same space.
"""
sym(t::Term) = tensorrank(t) == 0 ? t : SymmetricPart(1)(t)

"""
    asym(t)

The antisymmetric part `(t - t') / 2` of a tensor of rank 2, whose slots must be in the same space.
"""
asym(t::Term) = tensorrank(t) == 0 ? asterm(0) : SymmetricPart(-1)(t)

"""
    tr(t::Term)

The trace of a tensor of rank 2, the sum of its diagonal components over the axes of the space of its slots.
"""
tr(t::Term) = tensorrank(t) == 0 ? t : MatrixTrace()(t)

"""
    diag(t::Term)

The vector of the diagonal components of a tensor of rank 2, whose slots must be in the same space.
"""
diag(t::Term) = DiagonalPart()(t)

"""
    det(t::Term)

The determinant of a tensor of rank 2. Its slots may be in different spaces of the same dimension, e.g. a frame
`grad(X)` with one tangent and one physical slot.
"""
det(t::Term) = tensorrank(t) == 0 ? t : Determinant()(t)

"""
    cof(t)

The cofactor tensor of a tensor of rank 2, with the slots of `t`.
"""
cof(t::Term) = tensorrank(t) == 0 ? asterm(1) : Cofactor()(t)

"""
    adj(t)

The adjugate of a tensor of rank 2, the transpose of its cofactor tensor.
"""
adj(t::Term) = cof(t)'

"""
    inv(t::Term)

The inverse of a tensor of rank 2, with the slots of `t` in the reverse order, or the reciprocal of a scalar.
"""
Base.inv(t::Term) = tensorrank(t) == 0 ? Fun(inv)(t) : Inverse()(t)

"""
    gram(t)

The Gramian `t' ⋅ t` of a tensor of rank 2.
"""
gram(t::Term) = tensorrank(t) == 0 ? t^2 : t' ⋅ t

"""
    cogram(t)

The co-Gramian `t ⋅ t'` of a tensor of rank 2, e.g. the metric `cogram(grad(X))` of an embedding `X`.
"""
cogram(t::Term) = tensorrank(t) == 0 ? t^2 : t ⋅ t'
