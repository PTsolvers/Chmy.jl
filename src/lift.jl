struct Lifted{O <: Operator, K} <: Operator
    op::O
    axes::NTuple{K, Int}

    """
        Lifted(op, axes)
        Lifted(op, axes...)

    Wraps kD operator `op` so that, when lowered at nD positions, the k-th position of `op` is taken along `axes[k]`.
    The axes may be in any order, e.g. `Lifted(op, 3, 1)` applies the first dimension of `op` along the third axis and
    the second along the first.
    """
    function Lifted(op::O, axes::NTuple{K, Integer}) where {O <: Operator, K}
        K > 0 || throw(ArgumentError("at least one lifted axis is required"))
        all(>(0), axes) || throw(ArgumentError("the lifted axes must be positive"))
        allunique(axes) || throw(ArgumentError("the lifted axes must be unique"))
        return new{O, K}(op, map(Int, axes))
    end
end
Lifted(op::Operator, axes::Vararg{Integer, N}) where {N} = Lifted(op, axes)

Base.getindex(op::Operator, axes::Vararg{Integer, N}) where {N} = Lifted(op, axes)

tensorrank(lf::Lifted, args) = tensorrank(lf.op, args)
checkranks(lf::Lifted, args::NTuple{N, DTerm}) where {N} = checkranks(lf.op, args)

function lower_rule(lf::Lifted, args::Tuple, inds::NTuple{N, Position}) where {N}
    maximum(lf.axes) <= N || throw(ArgumentError("the lifted axes exceed the number of dimensions"))
    # tensor components are not mapped to the lifted axes yet, so only scalars can be lifted
    checkscalar(lf, args)
    # the arguments are opaque, so that the rule samples them as leaves at the positions along the lifted axes
    term = lower_rule(lf.op, map(opaque, args), map(a -> inds[a], lf.axes))::DTerm
    return Unlift(inds, lf.axes)(term)
end

# the term lowered by the rule of a lifted operator at the positions along the lifted `axes`, with the positions
# inserted at `inds`: the expressions are sampled at the inserted positions, and the sampled opaque arguments are
# replaced by their arguments sampled there; the rules are assumed not to sample opaque terms of their own
struct Unlift{N, K}
    inds::NTuple{N, Position}
    axes::NTuple{K, Int}
end

# the term is rewritten top-down, and the samples of the arguments are not visited: a bottom-up walk would rewrite
# them again when a rebuilt expression collapses to one of them, e.g. a sum with a zero sample on a wall
function (u::Unlift)(term::DTerm)::DTerm
    return @match term begin
        DExpr(At(y), (arg,)) => makeat(u(arg), insert_positions(u.inds, u.axes, y))
        DExpr(Inds(y), (Opaque(arg),)) => arg[insert_positions(u.inds, u.axes, y)...]
        _ => walkargs(u, term)
    end
end

# the samples of the rule have one position per lifted axis
function insert_positions(inds::NTuple{N, Position}, axes::NTuple{K, Int}, positions::NTuple{K, Position}) where {N, K}
    return ntuple(Val(N)) do a
        j = findfirst(==(a), axes)
        return isnothing(j) ? inds[a] : positions[j]
    end
end
