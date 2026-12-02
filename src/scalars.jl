# layer 1: scalar expressions of samples in canonical form; nothing here knows about tensors or domains

abstract type ScalarHead end

# a number, exact when it is an integer or a rational
struct Num <: ScalarHead
    value::Number
end

# a sample of the component `comp` of the field `name` at the addresses `x`, one per axis; uniform fields have none
struct Sample <: ScalarHead
    name::Symbol
    comp::Tuple{Vararg{Int}}
    x::Tuple{Vararg{Address}}
end

# the coordinate of the origin of a frame along an axis, in grid steps from the lower wall
struct Origin <: ScalarHead
    axis::Int
    frame::Union{Colon, Upper}
end

# a call of a function outside of the canonical form
struct Apply <: ScalarHead
    f::Any
end

# the sum `constant + Σ coeffs[k] * args[k]`, whose arguments are neither sums nor numbers that fold into the constant
struct Sum <: ScalarHead
    constant::Number
    coeffs::Tuple{Vararg{Number}}
end

# the product `Π args[k] ^ powers[k]`; an argument that is a product, or a sum with a common factor, has a power that
# is not an integer, and no argument is a number that folds into the coefficient
struct Prod <: ScalarHead
    powers::Tuple{Vararg{Number}}
end

"""
    Scalar

A scalar expression of samples in canonical form, the result of sampling a scalar term at positions, e.g.
`divg(grad(f))[1//2]` is `f[-1//2] - 2 * f[1//2] + f[3//2]`. Like terms of sums and like factors of products are
collected, and numbers are folded, so that equal expressions are equal scalars, compared with `==`. Scalars are
combined with the arithmetic operators and the elementary functions, and compiled with [`compile`](@ref).
"""
struct Scalar
    head::ScalarHead
    args::Tuple{Vararg{Scalar}}
    hash::UInt
    function Scalar(head::ScalarHead, args::Tuple{Vararg{Scalar}} = ())
        return new(head, args, hash(args, hash(head)))
    end
end

# heads and arguments are immutable, so scalars compare by content with `===`, and the hash is cached
Base.hash(s::Scalar, h::UInt) = hash(s.hash, h)

# numbers in canonical form: integers, rationals and integer-valued floats are exact, other numbers keep their type,
# and booleans are kept, so that conditions stay valid
exact(x::Bool) = x
exact(x::Union{Integer, Rational}) = Rational{Int}(x)
exact(x::AbstractFloat) = isinteger(x) && abs(x) <= maxintfloat(typeof(x)) ? Rational{Int}(x) : x
exact(x::Complex) = iszero(imag(x)) ? exact(real(x)) : x
exact(x::Number) = x

Scalar(x::Number) = Scalar(Num(exact(x)))

asscalar(s::Scalar) = s
asscalar(x::Number) = Scalar(x)

const ZERO = Scalar(0)
const ONE = Scalar(1)

Base.zero(::Type{Scalar}) = ZERO
Base.one(::Type{Scalar}) = ONE

numvalue(h::Num) = h.value
numvalue(::ScalarHead) = nothing

isnegative(x::Real) = x < 0
isnegative(x) = false

# the magnitude and the sign of a number
magnitude(x) = isnegative(x) ? (-x, -1) : (x, 1)

# the numeric power `x ^ p`, exact for integer powers
function numpow(x, p)
    isinteger(p) || return float(x)^float(p)
    p < 0 || return x^Int(p)
    iszero(x) && throw(DivideError())
    return inv(x)^Int(-p)
end

# a total order of scalars that does not depend on the session: by the kind of the head, then by its content, then
# by the arguments; it fixes the order of the terms of sums and of the factors of products

# numbers are ordered by value, and equal numbers of different types by the name of their type; types with the same
# name are ordered within the session only
numberkey(x::Number) = (real(x), imag(x), nameof(typeof(x)), objectid(typeof(x)))

framekey(::Colon) = 0
framekey(::Lower) = 1
framekey(::Upper) = 2

addresskey(c::Coord) = (framekey(c.frame), c.offset)
addresskey(e::Element) = (3 + framekey(e), 0 // 1)

# the key of a head starts with the number of its kind, so that the keys of different kinds are told apart at once
sortkey(h::Num) = (1, numberkey(h.value))
sortkey(h::Origin) = (2, h.axis, framekey(h.frame))
sortkey(h::Sample) = (3, h.name, h.comp, map(addresskey, h.x))
# functions are ordered by the name of their type; functions with the same name are different, and are ordered
# within the session only
sortkey(h::Apply) = (4, nameof(typeof(h.f)), objectid(h.f))
sortkey(h::Prod) = (5, map(numberkey, h.powers))
sortkey(h::Sum) = (6, numberkey(h.constant), map(numberkey, h.coeffs))

function precedes(a::Scalar, b::Scalar)
    a === b && return false
    ka, kb = sortkey(a.head), sortkey(b.head)
    isequal(ka, kb) || return isless(ka, kb)
    for k in 1:min(length(a.args), length(b.args))
        a.args[k] === b.args[k] || return precedes(a.args[k], b.args[k])
    end
    return length(a.args) < length(b.args)
end

# the arguments of a sum or a product in the canonical order, and their coefficients or powers
function ordered(table::Dict)
    sorted = sort!(collect(table); by = first, lt = precedes)
    return Tuple(first.(sorted)), Tuple(exact.(last.(sorted)))
end

# sums

function accumulate!(terms, t, c)
    v = get(terms, t, 0) + c
    if iszero(v)
        delete!(terms, t)
    else
        terms[t] = v
    end
    return
end

# keep `s` as an argument of a sum with the coefficient `v`, or of a product with the power `v`, and return the
# number `c` that the numeric arguments fold into
function keep!(table, c, s, v)
    accumulate!(table, s, v)
    return c
end

# add `c * s` to the terms of a sum, and return its constant
addto!(terms, c0, s::Scalar, c) = addto!(terms, c0, s.head, s, c)
addto!(terms, c0, h::Num, s, c) = addnumber!(terms, c0, h.value, s, c)
addto!(terms, c0, ::ScalarHead, s, c) = keep!(terms, c0, s, c)
function addto!(terms, c0, h::Sum, s, c)
    for k in eachindex(h.coeffs)
        accumulate!(terms, s.args[k], c * h.coeffs[k])
    end
    return c0 + c * h.constant
end

# numbers fold into the constant, except irrationals, which are kept as they are: in a kernel they take the type of
# the data, e.g. `π * x` for `Float32` data
addnumber!(terms, c0, x::Number, s, c) = c0 + c * x
addnumber!(terms, c0, ::AbstractIrrational, s, c) = keep!(terms, c0, s, c)

# the canonical sum `c0 + Σ c * s` of the pairs `(s, c)`: like terms are collected, and numbers distribute over sums
function sumof(c0, pairs)
    terms = Dict{Scalar, Number}()
    for (s, c) in pairs
        c0 = addto!(terms, c0, s, c)
    end
    isempty(terms) && return Scalar(c0)
    if iszero(c0) && length(terms) == 1
        t, c = only(terms)
        isone(c) && return t
    end
    args, coeffs = ordered(terms)
    return Scalar(Sum(exact(c0), coeffs), args)
end

scaled(c, s::Scalar) = isone(c) ? s : sumof(0, ((s, c),))

# the sum of scalars, collected at once
total(scalars) = sumof(0, ((s, 1) for s in scalars))

# products

# a sum of one scaled term, e.g. `2a`
isterm(h::Sum) = iszero(h.constant) && length(h.coeffs) == 1

# the content of a sum: the coefficient of a scaled term, and otherwise the common factor of exact coefficients, with
# the sign of the first one, so that the sum divided by its content, its primitive part, has coprime coefficients
# and a positive first one
content(h::Sum) = isterm(h) ? only(h.coeffs) : flipsign(commonfactor(h.coeffs), last(magnitude(first(h.coeffs))))

commonfactor(numbers::Tuple{Vararg{Rational}}) = gcd(numbers...)
commonfactor(numbers::Tuple) = 1

# the terms of the primitive part are those of the sum, in the same order
function primitive(h::Sum, s, k)
    isterm(h) && return only(s.args)
    return Scalar(Sum(exact(h.constant / k), map(x -> exact(x / k), h.coeffs)), s.args)
end

# whether the integer powers of a base are kept as they are: those of a product distribute over its factors, and
# those of a sum with a content over the content and the primitive part
isexpanded(::Prod) = false
isexpanded(h::Sum) = isone(content(h))
isexpanded(::ScalarHead) = true

# multiply the factors of a product by `s ^ p`, and return its numeric coefficient; a power that is not an integer
# does not distribute over a product or a sum with a content: `(a ^ 2) ^ (1//2)` is not `a` for a negative `a`
mulby!(factors, c, s::Scalar, p) = mulby!(factors, c, s.head, s, p)
mulby!(factors, c, h::Num, s, p) = mulnumber!(factors, c, h.value, s, p)
mulby!(factors, c, ::ScalarHead, s, p) = keep!(factors, c, s, p)
function mulby!(factors, c, h::Prod, s, p)
    isinteger(p) || return keep!(factors, c, s, p)
    for k in eachindex(h.powers)
        accumulate!(factors, s.args[k], h.powers[k] * p)
    end
    return c
end
function mulby!(factors, c, h::Sum, s, p)
    (isinteger(p) && !isexpanded(h)) || return keep!(factors, c, s, p)
    # a sum is the product of its content and its primitive part, e.g. `-2 * (a - b)` for `2b - 2a`
    k = content(h)
    return mulby!(factors, c * numpow(k, p), primitive(h, s, k), p)
end

# numbers fold into the coefficient, except irrationals, see `addnumber!`
mulnumber!(factors, c, x::Number, s, p) = c * numpow(x, p)
mulnumber!(factors, c, ::AbstractIrrational, s, p) = keep!(factors, c, s, p)

# the canonical product `Π s ^ p` of the pairs `(s, p)`: the powers of like bases are collected, and the numeric
# coefficient scales the product, a sum of one term
function prodof(pairs)
    factors = Dict{Scalar, Number}()
    c = 1
    for (s, p) in pairs
        c = mulby!(factors, c, s, p)
    end
    iszero(c) && return ZERO
    isempty(factors) && return Scalar(c)
    # a power that became an integer distributes over its base, e.g. the square of `(a * b) ^ (3//2)`
    if any(f -> isinteger(last(f)) && !isexpanded(first(f).head), factors)
        return prodof(((Scalar(c), 1), factors...))
    end
    if length(factors) == 1
        b, p = only(factors)
        isone(p) && return scaled(c, b)
    end
    args, powers = ordered(factors)
    return scaled(c, Scalar(Prod(powers), args))
end

Base.:+(a::Scalar) = a
Base.:+(a::Scalar, b::Scalar) = sumof(0, ((a, 1), (b, 1)))
Base.:-(a::Scalar, b::Scalar) = sumof(0, ((a, 1), (b, -1)))
Base.:-(a::Scalar) = scaled(-1, a)
Base.:*(a::Scalar, b::Scalar) = prodof(((a, 1), (b, 1)))
Base.:/(a::Scalar, b::Scalar) = prodof(((a, 1), (b, -1)))
Base.://(a::Scalar, b::Scalar) = a / b
Base.inv(a::Scalar) = prodof(((a, -1),))

for op in (:+, :-, :*, :/, ://)
    @eval Base.$op(a::Scalar, b::Number) = $op(a, Scalar(b))
    @eval Base.$op(a::Number, b::Scalar) = $op(Scalar(a), b)
end

Base.:^(a::Scalar, p::Number) = prodof(((a, exact(p)),))
Base.:^(a::Scalar, p::Scalar) = apply(^, a, p)
Base.:^(a::Number, p::Scalar) = apply(^, Scalar(a), p)

# functions

# the call `f(args...)`: functions of numbers are evaluated, and arithmetic is canonical
function apply(f, args::Scalar...)
    values = map(a -> numvalue(a.head), args)
    any(isnothing, values) && return Scalar(Apply(f), args)
    return Scalar(f(values...)::Number)
end
apply(::typeof(+), args::Scalar...) = total(args)
apply(::typeof(*), args::Scalar...) = prodof(map(a -> (a, 1), args))
apply(::typeof(-), a::Scalar) = -a
apply(::typeof(-), a::Scalar, b::Scalar) = a - b
apply(::Union{typeof(/), typeof(//)}, a::Scalar, b::Scalar) = a / b
apply(::typeof(inv), a::Scalar) = inv(a)
apply(::typeof(^), a::Scalar, p::Scalar) = power(a, p.head, p)
apply(::typeof(ifelse), c::Scalar, a::Scalar, b::Scalar) = choose(c.head, c, a, b)

power(a, h::Num, p) = a^h.value
power(a, ::ScalarHead, p) = Scalar(Apply(^), (a, p))

# a condition that is a number selects its branch
choose(h::Num, c, a, b) = h.value ? a : b
choose(::ScalarHead, c, a, b) = Scalar(Apply(ifelse), (c, a, b))

# the functions of one argument, and of two, that are defined on scalars and on terms alike
const UNARY = (
    :sqrt, :abs,
    :sin, :cos, :tan,
    :asin, :acos, :atan,
    :sind, :cosd, :tand,
    :asind, :acosd, :atand,
    :sinh, :cosh, :tanh,
    :asinh, :acosh, :atanh,
    :sinpi, :cospi, :tanpi,
    :cis, :cispi,
    :log, :log1p, :log2, :log10,
    :exp, :expm1, :exp2, :exp10,
)
const BINARY = (:max, :min, :<, :<=, :>, :>=, :&, :|, :xor, :÷)

for f in UNARY
    @eval Base.$f(a::Scalar) = apply($f, a)
end
for f in BINARY
    @eval begin
        Base.$f(a::Scalar, b::Union{Scalar, Number}) = apply($f, a, asscalar(b))
        Base.$f(a::Number, b::Scalar) = apply($f, Scalar(a), b)
    end
end

function Base.ifelse(c::Scalar, a::Union{Scalar, Number}, b::Union{Scalar, Number})
    return apply(ifelse, c, asscalar(a), asscalar(b))
end

# evaluation

# an integer power of a value, by its inverse for a negative power, which is defined for every number
function integerpow(x, p)
    isinteger(p) || return x^p
    return p < 0 ? inv(x^Int(-p)) : x^Int(p)
end

# the numeric value of a scalar, with the values of the samples and of the origins given by `env`
evaluate(s::Scalar, env) = evaluate(s.head, s.args, env)
evaluate(h::Num, args, env) = h.value
evaluate(h::Union{Sample, Origin}, args, env) = env(h)
evaluate(h::Apply, args, env) = h.f(map(a -> evaluate(a, env), args)...)
evaluate(h::Sum, args, env) = h.constant + sum(c * evaluate(a, env) for (c, a) in zip(h.coeffs, args))
evaluate(h::Prod, args, env) = prod(integerpow(evaluate(a, env), p) for (p, a) in zip(h.powers, args))

# the samples that a scalar reads, in the order of their first appearance
function samples(s::Scalar)
    heads = Sample[]
    foreachsample(h -> push!(heads, h), s)
    return unique!(heads)
end

visit(f, h::Sample) = f(h)
visit(f, ::ScalarHead) = nothing

function foreachsample(f, s::Scalar)
    visit(f, s.head)
    foreach(a -> foreachsample(f, a), s.args)
    return
end

# views of the canonical form, shared by the printed form and the generated code

# the terms of a sum in groups that share the magnitude of their coefficient: a vector of pairs of the coefficient of
# a group and its members, each a sign and a term, e.g. `w => [(1, a), (-1, b)]` for `w * (a - b)`; this keeps the
# samples of mirrored stencils in pairs; terms with a unit coefficient have nothing to factor out, and stay single in
# the canonical order, e.g. `u[-1] - 2 * u[0] + u[1]`
function groups(h::Sum, args)
    out = Pair{Number, Vector{Tuple{Int, Scalar}}}[]
    for (c, a) in zip(h.coeffs, args)
        m, sign = magnitude(c)
        k = isone(m) ? nothing : findfirst(g -> first(g) === m, out)
        if isnothing(k)
            push!(out, m => [(sign, a)])
        else
            push!(last(out[k]), (sign, a))
        end
    end
    return map(normalized, out)
end

# a group whose members are all negative carries the sign in its coefficient, and the first member of a group is
# positive
function normalized((m, members))
    all(s -> first(s) < 0, members) && return -m => [(1, a) for (_, a) in members]
    k = findfirst(s -> first(s) > 0, members)
    return m => pushfirst!(members, popat!(members, k))
end

# the factors of a product with positive powers, and with negative ones, each with the magnitude of its power
function fraction(h::Prod, args)
    num = [(a, p) for (a, p) in zip(args, h.powers) if !isnegative(p)]
    den = [(a, -p) for (a, p) in zip(args, h.powers) if isnegative(p)]
    return num, den
end
