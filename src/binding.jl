# the data read by the samples of a scalar, and the bindings of data to them

# the key of the data read by a sample: the field, the component, and the locations of the sample, e.g. `u[𝓈, 𝓈]`
# for all samples at half-integer offsets, `g[↓, 𝓈]` for the samples on the lower wall of the first axis, and `a`
# for a uniform field
struct Key
    name::Symbol
    comp::Tuple{Vararg{Int}}
    locations::Tuple{Vararg{Location}}
end

Key(h::Sample) = Key(h.name, h.comp, map(location, h.x))

# the name and the stored component of a scalar field, or of a component of a field
fieldof(t::Term) = fieldof(t.head, t)
fieldof(f::Field, t::Term) = componentof(f, (), t)
fieldof(c::Component, t::Term) = componentof(only(t.args).head, c.I, t)
fieldof(::Operator, t::Term) = unbound(t)

function componentof(f::Field, I, t)
    length(I) == length(f.slots) || unbound(t)
    return (f.name, last(canonical(f.symmetry, I)))
end
componentof(::Operator, I, t) = unbound(t)

unbound(t) = throw(ArgumentError(LazyString("only scalar fields and components of fields are bound to data, got ", t)))

# a scalar field, or a component of a field, indexed with locations is the key of its data there
Base.getindex(t::Term, locations::Vararg{Location}) = Key(fieldof(t)..., locations)

# the keys of bindings are given as keys, as samples at walls only, e.g. `g[↓, :]`, or as uniform fields
askey(k::Key) = k
askey(t::Term) = Key(fieldof(t)..., ())
askey(s::Scalar) = samplekey(s.head, s)
samplekey(h::Sample, s) = Key(h)
samplekey(::ScalarHead, s) = throw(ArgumentError(LazyString("only samples are bound to data, got ", s)))

"""
    bindings(scalar)

The tuple of the keys of the data that `scalar` reads, in the order of their first appearance: the fields at the
locations of their samples, e.g. `u[𝓈, 𝓈]` for `u[1//2, (↓, 3//2)]` and `g[↓, 𝓈]` for a sample on a wall, and the
uniform fields. Coordinates are not bound. See [`Binding`](@ref).
"""
bindings(s::Scalar) = Tuple(unique!(map(Key, samples(s))))

struct Binding{K, D}
    keys::K
    data::D
end

"""
    Binding(pairs...)

An immutable dictionary binding the fields read by a [`Scalar`](@ref) to data, see [`bindings`](@ref). A key is a
scalar field, or a component of a field, at locations, e.g. `u[𝓈, 𝓈] => U` and `σ[1, 2][𝓅, 𝓅] => S`, with the elements
of the axes where the data do not vary, e.g. `g[↓, 𝓈] => G` for an array along the left wall; a uniform field is its
own key, e.g. `a => 1.0`.
"""
Binding(kvs::Vararg{Pair, N}) where {N} = Binding(map(kv -> askey(first(kv)), kvs), map(last, kvs))
Binding() = Binding((), ())

"""
    findkey(binding, key)

The index of the key in the binding, or `nothing` if the key is not in the binding.
"""
findkey(b::Binding, key) = findfirst(==(askey(key)), b.keys)

"""
    getindex(b::Binding, key)

Return the value associated with `key` in `b`.
"""
Base.getindex(b::Binding, key) = b.data[findkey(b, key)]

"""
    haskey(b::Binding, key)

Return `true` if `b` contains a value for `key`, and `false` otherwise.
"""
Base.haskey(b::Binding, key) = !isnothing(findkey(b, key))

"""
    get(b::Binding, key, default)

Return the value associated with `key` in `b`, or `default` if `key` is not present.
"""
Base.get(b::Binding, key, default) = haskey(b, key) ? b[key] : default

"""
    keys(b::Binding)

Return the tuple of keys in `b`.
"""
Base.keys(b::Binding) = b.keys

"""
    values(b::Binding)

Return the tuple of values stored in `b`.
"""
Base.values(b::Binding) = b.data

"""
    pairstuple(binding)

Return the contents of the binding as a tuple of `key => value` pairs.
"""
pairstuple(b::Binding) = map(Pair, b.keys, b.data)

"""
    push(binding, pairs...)

Return a new binding with the given pairs inserted. If a key is already present, its value is replaced.
"""
function push(b::Binding, kv::Pair)
    key = askey(first(kv))
    idx = findkey(b, key)
    isnothing(idx) && return Binding((b.keys..., key), (b.data..., last(kv)))
    return Binding(b.keys, Base.setindex(b.data, last(kv), idx))
end
push(b::Binding, kvs::Vararg{Pair, N}) where {N} = push(push(b, first(kvs)), Base.tail(kvs)...)

# the binding with every value replaced by its type, which is all that the generated code depends on
binding_types(b::Binding) = Binding(b.keys, map(typeof, b.data))
