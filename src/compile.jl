# exact numbers are integers where they can be, and rationals otherwise, so that they do not promote the data
constant(x::Rational) = isone(denominator(x)) ? numerator(x) : x
constant(x) = x

"""
    compile(scalar, binding; inbounds = false)

Compile a [`Scalar`](@ref) into a function `f(data, I, N)`, where `data` are the values of the `binding`, `I` is the
grid point of the kernel and `N` the number of grid points along each axis. A sample at the coordinate
`(frame, offset)` reads the index `o + floor(offset)` along its axis, where the origin `o` of the frame is `I[a]` for
`:`, `1` for `↓`, and `N[a]` for `↑`; the axes where a sample does not vary select the binding, e.g. `g[↓, 𝓈]`, and
are not indexed. With `inbounds`, the bounds of the arrays are not checked. See [`bindings`](@ref).

```julia
r = divg(grad(u))[1//2, 1//2]
f = compile(r, Binding(u[𝓈, 𝓈] => U))
f((U,), (i, j), size(U) .+ 1)
```
"""
function compile(s::Scalar, b::Binding; inbounds = false)
    body = Expr(:block, Expr(:meta, :inline))
    inbounds && push!(body.args, Expr(:inbounds, true))
    result = toexpr(s, Emitter(binding_types(b), Dict{Scalar, Symbol}(), body.args))
    push!(body.args, Expr(:return, result))
    return drop_expr(@RuntimeGeneratedFunction(Expr(:function, Expr(:tuple, :data, :I, :N), body)))
end

# the statements of a kernel and the names of the scalars they compute: a scalar that is read several times is
# computed once
struct Emitter
    types::Binding
    names::Dict{Scalar, Symbol}
    statements::Vector{Any}
end

# a scalar with arguments is assigned to a variable, numbered in the order of the statements
function toexpr(s::Scalar, e::Emitter)
    isempty(s.args) && return toexpr(s.head, s.args, e)
    return get!(e.names, s) do
        expr = toexpr(s.head, s.args, e)
        name = Symbol(:t, length(e.statements))
        push!(e.statements, :($name = $expr))
        return name
    end
end

toexpr(h::Num, args, e) = constant(h.value)
toexpr(h::Apply, args, e) = callexpr(h.f, map(a -> toexpr(a, e), args))

# the branches of a condition are promoted to a common type, so that the kernel returns one type
callexpr(f, args) = Expr(:call, f, args...)
callexpr(::typeof(ifelse), (c, x, y)) = :(ifelse($c, promote($x, $y)...))

# coordinates are the distance from the lower wall, one less than the index of the point
toexpr(h::Origin, args, e) = offsetexpr(originexpr(h.frame, h.axis), -1)

function toexpr(h::Sample, args, e)
    key, b = Key(h), e.types
    k = findkey(b, key)
    isnothing(k) && throw(ArgumentError(LazyString("the binding does not contain the key ", key)))
    datum = :(data[$k])
    b.data[k] <: AbstractArray || return datum
    isempty(h.x) && throw(ArgumentError(LazyString("the uniform term ", key, " cannot be bound to an array")))
    indices = collect(Iterators.flatten(indexexpr(p, a) for (a, p) in enumerate(h.x)))
    ndims(b.data[k]) == length(indices) || throw(ArgumentError(LazyString("the key ", key, " is bound to an array with ", ndims(b.data[k]), " dimensions, and its samples vary along ", length(indices), " axes")))
    return Expr(:ref, datum, indices...)
end

# the index of a sample along the axis `a`, the axes where the sample does not vary are not indexed
indexexpr(c::Coord, a) = (offsetexpr(originexpr(c.frame, a), floor(Int, c.offset)),)
indexexpr(::Element, a) = ()

# the index of the origin of a frame
originexpr(::Colon, a) = :(I[$a])
originexpr(::Lower, a) = 1
originexpr(::Upper, a) = :(N[$a])

offsetexpr(o::Integer, k) = o + k
function offsetexpr(o::Expr, k)
    iszero(k) && return o
    return k < 0 ? :($o - $(-k)) : :($o + $k)
end

function toexpr(h::Sum, args, e)
    terms = Any[groupexpr(c, members, e) for (c, members) in groups(h, args)]
    iszero(h.constant) || push!(terms, constant(h.constant))
    return foldl((acc, t) -> :($acc + $t), terms)
end

function groupexpr(c, members, e)
    inner = foldl(members[2:end]; init = toexpr(last(first(members)), e)) do acc, (sign, a)
        return Expr(:call, sign < 0 ? :- : :+, acc, toexpr(a, e))
    end
    isone(c) && return inner
    isone(-c) && return :(-$inner)
    return :($(constant(c)) * $inner)
end

function toexpr(h::Prod, args, e)
    num, den = fraction(h, args)
    n = isempty(num) ? 1 : productexpr(num, e)
    return isempty(den) ? n : :($n / $(productexpr(den, e)))
end

productexpr(factors, e) = foldl((acc, f) -> :($acc * $f), [powerexpr(toexpr(a, e), p) for (a, p) in factors])
powerexpr(e, p) = isone(p) ? e : exponentexpr(e, constant(p))

exponentexpr(e, p) = :($e^$p)
exponentexpr(e, p::Rational) = :($rationalpower($e, $p))

# a rational power keeps the type of the base, e.g. of `Float32` data
rationalpower(x, p::Rational) = x^convert(float(typeof(x)), p)
