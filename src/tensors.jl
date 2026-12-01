"""
    components(term, space)
    components(term, dims)

Return `term` in component form for samples with the index spaces `space`, the axes of the domain and the axes where
the samples vary, or in `dims` dimensions: tensors are a [`pack`](@ref) of their components `term[I...]`, and every
subterm is expanded the same way.
Fields have indices along the axes of the domain, and the operators creating indices choose their axes, e.g. the
derivatives of `grad` are along the axes where the samples vary. Calls are evaluated with the component forms of their
arguments, see [`evaluate`](@ref), so that nested operations are expanded at once, e.g. `sym(grad(u))`, or scalars
`tr(A)` and `divg(grad(u))`. Scalar calls without such a rule are kept with their arguments in component form, and
tensor-valued calls without a rule throw an error. The arguments of operators that sample them at other positions,
e.g. [`Project`](@ref), are expanded for those positions.
"""
function components(t::DTerm, space::Space)::DTerm
    expand(x) = components(x, space)
    return @match t begin
        # the indices of tensors in component form may range over other spaces than the domain, e.g. the 3 physical
        # components of the embedding of a surface sampled in 2D
        DExpr(Pack(_, _, _), _) => walkargs(expand, t)
        # fields have the indices of the domain
        Tensor(_, _, _, _) || Opaque(_) => pack(I -> component(t, I), tensorkind(t), tensorrank(t), space.ambient)
        DExpr(Call(op), _) => expandcall(op, t, space)
        # the components of named tensors are scalar fields, also along collapsed axes, e.g. the normal component of
        # boundary data on a wall
        DExpr(Comp(_), (Tensor(_, _, _, _),)) => t
        # sums and products of tensors in component form are in component form, or zero tensors
        AddMul(_, _, _) => begin
            mapped = mapentries(expand, t)
            tensorrank(t) == 0 || ispack(mapped) ? mapped : expand(mapped)
        end
        # components are read from their argument in component form
        _ => walkargs(expand, t)
    end
end

components(t::DTerm, dims::Integer) = components(t, Space(dims))

# rules build their results from the expanded arguments, and scalar calls without a rule are kept with them
function expandcall(op::Operator, t, space)
    args = arguments(t)
    expanded = map(x -> components(x, space), args)
    result = evaluate(op, expanded, space)::Union{Nothing, DTerm}
    if isnothing(result)
        tensorrank(t) == 0 || expansion_error(op)
        result = expanded === args ? t : makecall(op, expanded)
    end
    return result
end

# the call of an operator sampling its only argument at other positions, with the index spaces `inner`: the operator
# applied to the components of the argument expanded there
function expandat(op::Operator, t, inner::Space)
    arg = components(only(arguments(t)), inner)
    return pack(I -> op(componentof(arg, I)), Kind.None(), slotsof(arg))
end

@noinline function expansion_error(op)
    throw(
        ArgumentError(
            LazyString(
                "tensor-valued operator '", op, "' has no component form, ",
                "see `Chmy.component(op, args, I)` and `Chmy.evaluate(op, args, space)`",
            )
        )
    )
end

"""
    pack(array)
    pack(f, kind, rank, axes)
    pack(f, kind, slots)

Construct a tensor in component form. The first method stores the entries of `array`, whose axes must have equal
lengths, converting numbers to literals; its indices take the values `1:size(array, 1)`. The other methods call `f(I)`
at each canonical index tuple `I` of a tensor with symmetry `kind`, whose indices take the values `axes`, or `1:axes`
for an integer, or whose index `k` takes the values `slots[k]`; a tensor of rank zero is its only entry `f(())`.
"""
function pack(f::F, kind::TensorKind, slots::Tuple{Vararg{Tuple{Vararg{Int}}}}) where {F}
    isempty(slots) && return f(())::DTerm
    rank = length(slots)
    data = DTerm[]
    sizehint!(data, ncomponents(kind, slotdims(kind, slots), rank))
    foreach_component(kind, slots) do I
        push!(data, f(I))
    end
    return makepack(rank, slots, kind, Tuple(data))
end
pack(f::F, kind::TensorKind, rank::Integer, axes::Tuple{Vararg{Int}}) where {F} = pack(f, kind, ntuple(_ -> axes, rank))
pack(f::F, kind::TensorKind, rank::Integer, dims::Integer) where {F} = pack(f, kind, rank, ntuple(identity, dims))
function pack(array::AbstractArray)
    allequal(size(array)) || throw(DimensionMismatch("all axes of a packed array must have the same length"))
    # column-major order matches the linear indices of the tensors with no symmetry
    data = map(asterm, vec(array))
    axes = ntuple(identity, size(array, 1))
    return makepack(ndims(array), ntuple(_ -> axes, ndims(array)), Kind.None(), Tuple(data))
end

asterm(x::DTerm) = x
asterm(x::Number) = canonical_literal(x)
asterm(v::Union{AnyNormal, AnyTangent}) = v()

"""
    𝒫

The projection onto the tangent space of the samples, a tensor of rank 2 whose first index runs along the axes where
the samples vary and the second along all axes: `𝒫 ⋅ v` is the tangential part of a vector of the domain `v`, and
`𝒫' ⋅ w` the vector of the domain of a tangent vector `w`. `𝒫 ⋅ 𝒫'` is the identity of the tangent space, and in
the domain `𝒫` is `ℐ(2)`.
"""
const 𝒫 = TangentProjector()()

# the indices of a tensor in component form, and none for scalars
slotsof(t::DTerm) = tensorrank(t) == 0 ? () : packslots(t)

# the axes of both indices of a tensor of rank 2 in component form, which must be equal
function squareaxes(t::DTerm)
    s1, s2 = packslots(t)
    s1 == s2 || throw(DimensionMismatch(LazyString("the indices of the matrix take the values ", s1, " and ", s2, "; bring them to the same axes, e.g. with `𝒫` on a wall")))
    return s1
end

ncomponents(::Kind.None, dims::Int, rank) = dims^rank
ncomponents(::Kind.None, dims::Tuple, rank) = prod(dims; init = 1)
ncomponents(::Kind.Sym, dims, rank) = binomial(dims + rank - 1, rank)
ncomponents(::Kind.Alt, dims, rank) = binomial(dims, rank)
ncomponents(::Kind.Diag, dims, rank) = iszero(rank) ? 1 : dims

# the storage of the indices `slots`: the numbers of values of each index, or of all indices, which are equal for
# tensors with symmetries
slotdims(::Kind.None, slots) = map(length, slots)
slotdims(kind, slots) = length(first(slots))

# the entry of a tensor in component form at the index tuple `I` of values of `slots`, stored at the positions of the
# values in their slots, which are increasing
function slot_entry(kind, slots, data, I)
    return pack_entry(kind, slotdims(kind, slots), data, map((s, i) -> findfirst(==(i), s)::Int, slots, I))
end
pack_entry(kind::Union{Kind.None, Kind.Sym}, dims, data, I) = data[linear_index(kind, dims, I)]
function pack_entry(kind::Kind.Alt, dims::Int, data, I)
    allunique(I) || return ZERO
    v = data[linear_index(kind, dims, I)]
    return iseven(inversion_count(I)) ? v : -v
end
pack_entry(::Kind.Diag, dims::Int, data, I) = allequal(I) ? data[I[1]] : ZERO

# the component `I` of a call acting on every component of its tensor arguments alike, e.g. broadcasting
componentwise(op::Operator, args, I) = op(map(x -> componentof(x, I), args)...)
componentof(x, I) = tensorrank(x) == 0 ? x : component(x, I)

component(op::BroadcastedFun, args, I) = componentwise(Fun(op), args, I)
for op in (:+, :-, :*, :/, ://, :÷)
    @eval component(::typeof($op), args, I) = componentwise(Fun($op), args, I)
end

function component(::typeof(⊗), (a, b)::Tuple{DTerm, DTerm}, I)
    ra = tensorrank(a)
    return component(a, I[1:ra]) * component(b, I[(ra + 1):end])
end

"""
    slotaxes(op, args, space)

The axes of the indices of the call `op(args...)` evaluated component by component, see [`evaluate`](@ref), with its
arguments in component form, for samples with the index spaces `space`, or `nothing` if they are not known, e.g. when
`space` is `nothing` outside of [`components`](@ref). By default, the call acts alike on every component of its tensor
arguments, which must have the same indices. Operators creating indices choose their axes, e.g. the gradient prepends
an index along the axes where the samples vary.
"""
slotaxes(op, args, space) = commonslots(args)
slotaxes(op::Fun, args, space) = slotaxes(op.f, args, space)
slotaxes(::typeof(⊗), (a, b)::Tuple{DTerm, DTerm}, space) = (slotsof(a)..., slotsof(b)...)
slotaxes(::typeof(adjoint), (t,)::Tuple{DTerm}, space) = reverse(packslots(t))
slotaxes(::typeof(diag), (t,)::Tuple{DTerm}, space) = (squareaxes(t),)

# the indices shared by the tensor arguments, which must be the same, or `nothing` without tensor arguments
function commonslots(args)
    slots = nothing
    for x in args
        tensorrank(x) == 0 && continue
        s = packslots(x)
        isnothing(slots) || slots == s || slots_error(slots, s)
        slots = s
    end
    return slots
end

@noinline function slots_error(a, b)
    throw(DimensionMismatch(LazyString("tensors in component form must have the same indices, got the axes ", a, " and ", b, "; bring them to the same axes, e.g. with `𝒫` on a wall, or with a frame such as `grad(X)`")))
end

# Chmy's symbolic adjoint is a transpose, without complex conjugation
component(::typeof(adjoint), (t,)::Tuple{DTerm}, (i, j)) = t[j, i]
component(::typeof(diag), (t,)::Tuple{DTerm}, (i,)) = t[i, i]
component(::typeof(sym), (t,)::Tuple{DTerm}, (i, j)) = (1 // 2) * (t[i, j] + t[j, i])
component(::typeof(asym), (t,)::Tuple{DTerm}, (i, j)) = (1 // 2) * (t[i, j] - t[j, i])

# only the stored components of the symmetric and antisymmetric parts are evaluated
evaluate(f::typeof(sym), (t,)::Tuple{DTerm}, space) = pack(I -> component(f, (t,), I), Kind.Sym(), 2, squareaxes(t))
evaluate(f::typeof(asym), (t,)::Tuple{DTerm}, space) = pack(I -> component(f, (t,), I), Kind.Alt(), 2, squareaxes(t))

evaluate(::typeof(⋅), (a, b)::Tuple{DTerm, DTerm}, space) = contract_components(a, b, 1)
evaluate(::typeof(⊡), (a, b)::Tuple{DTerm, DTerm}, space) = contract_components(a, b, 2)

function evaluate(::typeof(×), (a, b)::Tuple{DTerm, DTerm}, space)
    axes = ((1, 2, 3),)
    packslots(a) == packslots(b) == axes || throw(ArgumentError("cross product requires vectors along the axes (1, 2, 3)"))
    data = (
        a[2] * b[3] - a[3] * b[2],
        a[3] * b[1] - a[1] * b[3],
        a[1] * b[2] - a[2] * b[1],
    )
    return makepack_unchecked(1, axes, Kind.None(), data)
end

evaluate(::typeof(tr), (t,)::Tuple{DTerm}, space) = sum((t[i, i] for i in squareaxes(t)); init = ZERO)

function evaluate(::typeof(det), (t,)::Tuple{DTerm}, space)
    axes = squareaxes(t)
    1 <= length(axes) <= 3 || throw(ArgumentError("determinant is supported only in dimensions 1–3"))
    length(axes) == 1 && return t[axes..., axes...]
    if length(axes) == 2
        i, j = axes
        return t[i, i] * t[j, j] - t[i, j] * t[j, i]
    end
    i, j, k = axes
    #! format: off
    return t[i, i] * (t[j, j] * t[k, k] - t[j, k] * t[k, j]) +
           t[i, j] * (t[j, k] * t[k, i] - t[j, i] * t[k, k]) +
           t[i, k] * (t[j, i] * t[k, j] - t[j, j] * t[k, i])
    #! format: on
end

function evaluate(::typeof(cof), (t,)::Tuple{DTerm}, space)
    axes = squareaxes(t)
    1 <= length(axes) <= 3 || throw(ArgumentError("cofactor matrix is supported only in dimensions 1–3"))
    length(axes) == 1 && return literal_pack(ONE, axes, 2)
    return pack(Kind.None(), 2, axes) do (i, j)
        length(axes) == 2 || return cofactor3(t, axes, i, j)
        # the other axis
        o(k) = axes[3 - findfirst(==(k), axes)]
        return i == j ? t[o(i), o(j)] : -t[o(i), o(j)]
    end
end

# the adjugate and the determinant are evaluated right away, since `t` is in component form
evaluate(::typeof(inv), (t,)::Tuple{DTerm}, space) = adj(t) / det(t)

# the Gramian `t' ⋅ t` and the co-Gramian `t ⋅ t'`
function evaluate(::typeof(gram), (t,)::Tuple{DTerm}, space)
    s1, s2 = packslots(t)
    return pack(((i, j),) -> sum((t[k, i] * t[k, j] for k in s1); init = ZERO), Kind.Sym(), 2, s2)
end
function evaluate(::typeof(cogram), (t,)::Tuple{DTerm}, space)
    s1, s2 = packslots(t)
    return pack(((i, j),) -> sum((t[i, k] * t[j, k] for k in s2); init = ZERO), Kind.Sym(), 2, s1)
end

function linear_index(::Kind.Sym, dims, I)
    J = sort(I)
    idx = 1
    for k in eachindex(J)
        idx += binomial(J[k] + k - 2, k)
    end
    return idx
end
function linear_index(::Kind.Alt, dims, I)
    J = sort(I)
    idx = 1
    for k in eachindex(J)
        idx += binomial(J[k] - 1, k)
    end
    return idx
end
function linear_index(::Kind.None, dims, I)
    idx = 1
    stride = 1
    for r in eachindex(I)
        idx += (I[r] - 1) * stride
        stride *= slotsize(dims, r)
    end
    return idx
end
linear_index(::Kind.Diag, dims, I) = I[1]

foreach_component(f, kind, slots) = visit_components((I, _) -> (f(I); true), kind, slots)

# the canonical index tuples whose index `k` takes the values `slots[k]`, visited as the tuples of their positions in
# the slots
function visit_components(f, kind, slots::Tuple{Vararg{Tuple}})
    return visit_components((J, state) -> f(map((s, j) -> s[j], slots, J), state), kind, slotdims(kind, slots), length(slots))
end
visit_components(f, ::Kind.Diag, dims::Int, rank) = diagonal(f, dims, rank)
visit_components(f, ::Kind.Sym, dims::Int, rank) = nondecreasing(f, dims, rank)
visit_components(f, ::Kind.Alt, dims::Int, rank) = increasing(f, dims, rank)
visit_components(f, ::Kind.None, dims, rank) = cartesian(f, dims, rank)

function literal_pack(x::DTerm, axes::Tuple{Vararg{Int}}, rank)
    kind = rank < 2 ? Kind.None() : Kind.Diag()
    return makepack_unchecked(rank, ntuple(_ -> axes, rank), kind, ntuple(_ -> x, ncomponents(kind, length(axes), rank)))
end

# a tensor in component form with the most structured storage supported by its entries, symmetries need equal slots
function canonical_pack(rank, slots, kind, data)
    allequal(slots) || return makepack_unchecked(rank, slots, kind, data)
    detected = detect_kind(kind, length(first(slots)), rank, data)
    kind == detected && return makepack_unchecked(rank, slots, kind, data)
    return pack(I -> slot_entry(kind, slots, data, I), detected, slots)
end

function detect_kind(kind::TensorKind, dims, rank, data)
    rank < 2 && return kind
    kind == Kind.Diag() && return kind
    if kind == Kind.Alt()
        # Empty alternating storage (rank > dims) also represents a zero tensor.
        return all(isstaticzero, data) ? Kind.Diag() : kind
    end
    isdiag(kind, dims, rank, data) && return Kind.Diag()
    kind == Kind.Sym() && return kind
    issym(dims, rank, data) && return Kind.Sym()
    isalt(dims, rank, data) && return Kind.Alt()
    return kind
end

function issym(dims, rank, data)
    rank < 2 && return false
    return cartesian(dims, rank) do I, state
        J = sort(I)
        i = linear_index(Kind.None(), dims, I)
        j = linear_index(Kind.None(), dims, J)
        return state && data[i] ==ₛ data[j]
    end
end

function isalt(dims, rank, data)
    rank < 2 && return false
    return cartesian(dims, rank) do I, state
        x = data[linear_index(Kind.None(), dims, I)]
        allunique(I) || return state && isstaticzero(x)
        y = data[linear_index(Kind.None(), dims, sort(I))]
        return state && x ==ₛ (iseven(inversion_count(I)) ? y : -y)
    end
end

function isdiag(kind::TensorKind, dims, rank, data)
    rank < 2 && return false
    return visit_components(kind, dims, rank) do I, state
        i = linear_index(kind, dims, I)
        return state && (allequal(I) || isstaticzero(data[i]))
    end
end

function contraction_component(a, b, I, n, contracted)
    free = tensorrank(a) - n
    left, right = I[1:free], I[(free + 1):end]
    terms = DTerm[]
    foreach_component(Kind.None(), contracted) do K
        push!(terms, a[left..., K...] * b[K..., right...])
    end
    return sum(terms; init = ZERO)
end

# the last `n` indices of `a` and the first `n` of `b` are contracted, and must take the same values: an ambient index
# is contracted with an intrinsic one only after projecting it with `𝒫`
function contract_components(a, b, n)
    sa, sb = packslots(a), packslots(b)
    free = length(sa) - n
    contracted = sa[(free + 1):end]
    contracted == sb[1:n] || contraction_error(contracted, sb[1:n])
    return pack(I -> contraction_component(a, b, I, n, contracted), Kind.None(), (sa[1:free]..., sb[(n + 1):end]...))
end

@noinline function contraction_error(a, b)
    throw(DimensionMismatch(LazyString("contracted indices take the values ", a, " and ", b, "; bring them to the same axes, e.g. with `𝒫` on a wall, or with a frame such as `grad(X)`")))
end

function cofactor3(t, axes, row, col)
    # remaining rows and columns in increasing order
    r1, r2 = (a for a in axes if a != row)
    c1, c2 = (a for a in axes if a != col)
    minor = t[r1, c1] * t[r2, c2] - t[r1, c2] * t[r2, c1]
    return iseven(findfirst(==(row), axes) + findfirst(==(col), axes)) ? minor : -minor
end
