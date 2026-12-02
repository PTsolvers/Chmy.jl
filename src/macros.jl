"""
    @scalars x y ...

Declare named, rank-zero [`Term`](@ref) fields in the caller's scope and return
them as a tuple in declaration order. A single name returns a one-element tuple.
Fields are spatially varying unless marked with [`@uniform`](@ref).

```julia
fields = @scalars a b # returns (a, b)
@scalars c           # returns (c,)
@scalars a @uniform(b, c)
```
"""
macro scalars(args...)
    return expand_declaration(Symbol("@scalars"), args)
end

"""
    @vectors u v ...
    @vectors u::space ...

Declare named, rank-one [`Term`](@ref) fields in the caller's scope and return
them as a tuple in declaration order, including for a single name.
The slot is in the ambient space [`𝒜`](@ref) unless an [`IndexSpace`](@ref) is
given with `name::space`.
Fields are spatially varying unless marked with [`@uniform`](@ref).

```julia
fields = @vectors u v # returns (u, v)
@uniform @vectors u v
@vectors q::𝒯 X::Components(:x, 3)
```
"""
macro vectors(args...)
    return expand_declaration(Symbol("@vectors"), args)
end

"""
    @tensors R x y ...
    @tensors R x::space y::(space1, space2, ...) ...

Declare named [`Term`](@ref) tensors of rank `R` in the caller's scope and return
them as a tuple in declaration order, including for a single name.
The rank must be a nonnegative integer literal.

The slots are in the ambient space [`𝒜`](@ref) unless given with `name::space`:
one [`IndexSpace`](@ref) for every slot, or a tuple with one space per slot.
Plain names create generic tensors. Qualifiers such as [`@sym`](@ref),
[`@diag`](@ref), and [`@alt`](@ref) select specialized tensor kinds.
Tensors are spatially varying unless marked with [`@uniform`](@ref).

```julia
tensors = @tensors 2 A @sym(B, C) @diag(D) # returns (A, B, C, D)
@uniform @tensors 2 @sym(U)
@tensors 2 @uniform(g::(𝒯, 𝒯)) T::𝒜 J::(𝒯, 𝒜)
```
"""
macro tensors(args...)
    return expand_declaration(Symbol("@tensors"), args)
end

"""
    @uniform decl
    @uniform begin ... end

Mark declarations as spatially uniform.

`@uniform` can wrap a declaration macro, appear inline inside another declaration,
or wrap a `begin ... end` block containing declaration macros. The result is a
tuple of all declared tensors in source order. Blocks, including nested
`begin ... end` blocks, return one flat tuple; an empty block returns `()`.

```julia
@uniform @scalars a b
@scalars a @uniform(b, c)
fields = @uniform begin
    @scalars a b
    @vectors u v
end # returns (a, b, u, v)
```
"""
macro uniform(args...)
    if length(args) == 1 && Meta.isexpr(args[1], :macrocall) && args[1].args[1] in DECLARATION_MACROS
        expr = args[1]
        return expand_declaration(expr.args[1], macro_args(expr); uniform = true)
    end
    if length(args) == 1 && Meta.isexpr(args[1], :block)
        return emit_declarations(parse_uniform_block!(Declaration[], args[1]))
    end
    declaration_error("`@uniform` must wrap a declaration macro like `@uniform @scalars x y` or appear inline as `@scalars @uniform(x, y)`.")
end

"""
    @sym x
    @sym(x, y, ...)

Mark tensors as symmetric.

This qualifier is only valid inside [`@tensors`](@ref).

```julia
@tensors 2 @sym(A, B)
@uniform @tensors 2 @sym(C)
```
"""
macro sym(args...)
    declaration_error("`@sym` can only be used inside `@tensors`.")
end

"""
    @diag x
    @diag(x, y, ...)

Mark tensors as diagonal.

This qualifier is only valid inside [`@tensors`](@ref).

```julia
@tensors 2 @diag(D)
@tensors 2 A @uniform(@diag(E))
```
"""
macro diag(args...)
    declaration_error("`@diag` can only be used inside `@tensors`.")
end

"""
    @alt x
    @alt(x, y, ...)

Mark tensors as alternating.

This qualifier is only valid inside [`@tensors`](@ref).

```julia
@tensors 2 @alt(W, Z)
@uniform @tensors 2 @alt(A)
```
"""
macro alt(args...)
    declaration_error("`@alt` can only be used inside `@tensors`.")
end

struct Declaration
    name::Symbol
    spaces::Any
    kind::Symbol
    uniform::Bool
end

const DECLARATION_MACROS = (Symbol("@scalars"), Symbol("@vectors"), Symbol("@tensors"))
const KIND_MACROS = Dict(
    Symbol("@sym") => :sym,
    Symbol("@diag") => :diag,
    Symbol("@alt") => :alt
)

const FIELD_REF = GlobalRef(@__MODULE__, :field)
const SLOTSPACES_REF = GlobalRef(@__MODULE__, :slotspaces)

macro_args(expr::Expr) = expr.args[3:end]

declaration_error(message) = throw(ArgumentError(message))

function parse_rank(rank)
    (rank isa Integer && rank >= 0) || declaration_error("`@tensors` rank must be a nonnegative integer literal, got `$rank`.")
    return Int(rank)
end

# the spaces of the slots of a declared tensor: one space for every slot, or one space per slot
slotspaces(rank, space::IndexSpace) = ntuple(_ -> space, rank)
function slotspaces(rank, spaces::Tuple{Vararg{IndexSpace}})
    length(spaces) == rank || throw(ArgumentError(LazyString("a tensor of rank ", rank, " requires as many index spaces, got ", spaces)))
    return spaces
end

target_error(arg) = declaration_error("declaration targets must be names, or names with index spaces like `x::𝒯`, got `$arg`.")

# a declared name, with ambient slots, or with the index spaces given after `::`, evaluated in the scope of the caller
declaration(name::Symbol, rank, kind, uniform) = Declaration(name, slotspaces(rank, 𝒜), kind, uniform)
function declaration(arg::Expr, rank, kind, uniform)
    (Meta.isexpr(arg, :(::), 2) && arg.args[1] isa Symbol) || target_error(arg)
    name, space = arg.args
    rank == 0 && declaration_error("a scalar has no slots, so `$name` cannot be given the index space `$space`.")
    return Declaration(name, Expr(:call, SLOTSPACES_REF, rank, esc(space)), kind, uniform)
end
declaration(arg, rank, kind, uniform) = target_error(arg)

function parse_annotation(expr, rank, uniform)
    args = macro_args(expr)
    macro_name = expr.args[1]
    isempty(args) && declaration_error("`$macro_name(...)` requires at least one name.")
    kind = KIND_MACROS[macro_name]
    return map(arg -> declaration(arg, rank, kind, uniform), args)
end

function parse_declaration_item!(decls, arg, rank, allow_kinds, uniform)
    # `@uniform(...)` only changes the flag for the wrapped declarations
    if Meta.isexpr(arg, :macrocall) && arg.args[1] === Symbol("@uniform")
        uniform = true
        inner_args = macro_args(arg)
        isempty(inner_args) && declaration_error("`@uniform(...)` requires at least one name.")
        for inner_arg in inner_args
            parse_declaration_item!(decls, inner_arg, rank, allow_kinds, uniform)
        end
        return
    end

    if Meta.isexpr(arg, :macrocall) && haskey(KIND_MACROS, arg.args[1])
        allow_kinds || declaration_error("tensor kind qualifiers like `$(arg.args[1])(...)` are only valid inside `@tensors`.")
        append!(decls, parse_annotation(arg, rank, uniform))
        return
    end

    push!(decls, declaration(arg, rank, :none, uniform))
    return
end

function parse_declarations(args, rank, allow_kinds, uniform)
    decls = Declaration[]
    for arg in args
        parse_declaration_item!(decls, arg, rank, allow_kinds, uniform)
    end
    return decls
end

# the declared field, see `field`
function constructor_expr(decl::Declaration)
    keywords = Expr(:parameters, Expr(:kw, :symmetry, QuoteNode(decl.kind)), Expr(:kw, :uniform, decl.uniform))
    return Expr(:call, FIELD_REF, keywords, QuoteNode(decl.name), decl.spaces)
end

function emit_declarations(decls)
    body = Expr(:block)
    result = Expr(:tuple)
    # plain assignments, so that the declared names bind in the scope of the caller
    for decl in decls
        push!(body.args, Expr(:(=), esc(decl.name), constructor_expr(decl)))
        push!(result.args, esc(decl.name))
    end
    push!(body.args, result)
    return body
end

function expand_declaration(macro_name, args; uniform = false)
    return emit_declarations(parse_declaration(macro_name, args; uniform))
end

function parse_declaration(macro_name, args; uniform = false)
    if macro_name === Symbol("@scalars")
        isempty(args) && declaration_error("`@scalars` requires at least one name.")
        return parse_declarations(args, 0, false, uniform)
    elseif macro_name === Symbol("@vectors")
        isempty(args) && declaration_error("`@vectors` requires at least one name.")
        return parse_declarations(args, 1, false, uniform)
    elseif macro_name === Symbol("@tensors")
        isempty(args) && declaration_error("`@tensors` requires a rank followed by at least one name.")
        length(args) == 1 && declaration_error("`@tensors` requires at least one name after the tensor rank.")
        rank = parse_rank(first(args))
        return parse_declarations(args[2:end], rank, true, uniform)
    end

    declaration_error("Unsupported declaration macro `$macro_name`.")
end

function parse_uniform_block!(decls, expr)
    for item in expr.args
        if item isa LineNumberNode
            continue
        elseif Meta.isexpr(item, :macrocall) && item.args[1] in DECLARATION_MACROS
            append!(decls, parse_declaration(item.args[1], macro_args(item); uniform = true))
        elseif Meta.isexpr(item, :block)
            parse_uniform_block!(decls, item)
        else
            declaration_error("`@uniform begin ... end` may only contain declaration macros.")
        end
    end
    return decls
end
