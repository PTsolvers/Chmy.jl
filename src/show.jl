# printing: scalars and terms print as they are written, with the parentheses that the precedence requires

const PLUS = Base.operator_precedence(:+)
const TIMES = Base.operator_precedence(:*)
const POWER = Base.operator_precedence(:^)
const RATIONAL = Base.operator_precedence(://)

# the precedence of the printed form, or 0 if it is self-delimiting, e.g. a function call; an operand is
# parenthesized if its precedence is positive and not higher than the precedence of the enclosing operator
function printoperand(io, x, prec)
    wrap = 0 < printprec(x) <= prec
    wrap && print(io, '(')
    show(io, x)
    wrap && print(io, ')')
    return
end

function printlist(io, open, list, close)
    print(io, open)
    join(io, list, ", ")
    print(io, close)
    return
end

const SUBSCRIPTS = Tuple("₀₁₂₃₄₅₆₇₈₉")
const SUPERSCRIPTS = Tuple("⁰¹²³⁴⁵⁶⁷⁸⁹")

# a nonnegative integer printed with the given glyphs of the digits
printdigits(io, i::Integer, glyphs) = foreach(d -> print(io, glyphs[d + 1]), reverse!(digits(i)))

numberprec(x::Rational) = isone(denominator(x)) ? signprec(x) : RATIONAL
numberprec(x::Real) = signprec(x)
numberprec(x) = 0
signprec(x) = isnegative(x) ? POWER : 0

# a function prints in operator form if it is a binary operator called on two arguments
operatorname(f) = Symbol(f)
isinfix(f, args) = length(args) == 2 && Base.isbinaryoperator(operatorname(f))
callprec(f, args) = isinfix(f, args) ? Base.operator_precedence(operatorname(f)) : 0

# the precedences up to which the left and the right operand of an infix operator are parenthesized: operators of
# the same precedence associate to the left, except powers, which associate to the right, and comparisons, which do
# not associate
function operandprecs(operator)
    prec, associativity = Base.operator_precedence(operator), Base.operator_associativity(operator)
    associativity === :right && return (prec, prec - 1)
    (associativity === :left || operator in (:+, :*)) && return (prec - 1, prec)
    return (prec, prec)
end

function printinfix(io, name, (a, b), (left, right) = operandprecs(:*))
    printoperand(io, a, left)
    print(io, ' ', name, ' ')
    printoperand(io, b, right)
    return
end

printnamed(io, name, args) = (print(io, name); printlist(io, '(', args, ')'))

function printcall(io, name, f, args)
    isinfix(f, args) || return printnamed(io, name, args)
    return printinfix(io, name, args, operandprecs(operatorname(f)))
end

# a name indexed by a component and by positions, each printed with `showelement`
function printindexed(io, name, comp, x)
    print(io, name)
    isempty(comp) || printlist(io, '[', comp, ']')
    isempty(x) || printlist(io, '[', map(p -> sprint(showelement, p), x), ']')
    return
end

# scalars

Base.show(io::IO, s::Scalar) = showscalar(io, s.head, s.args)

printprec(s::Scalar) = printprec(s.head, s.args)
printprec(h::Num, args) = numberprec(h.value)
printprec(::Union{Sample, Origin}, args) = 0
printprec(h::Apply, args) = callprec(h.f, args)
printprec(h::Prod, args) = length(args) == 1 && !isnegative(only(h.powers)) ? POWER : TIMES

# a sum that prints as one group binds like the product of the group and its coefficient
function printprec(h::Sum, args)
    iszero(h.constant) || return PLUS
    printed = groups(h, args)
    length(printed) == 1 || return PLUS
    c, members = only(printed)
    return (isone(c) || isone(-c)) && length(members) > 1 ? PLUS : TIMES
end

showscalar(io, h::Num, args) = shownumber(io, h.value)
showscalar(io, h::Apply, args) = printcall(io, operatorname(h.f), h.f, args)

showscalar(io, h::Sample, args) = printindexed(io, h.name, h.comp, h.x)

# the coordinate of the origin of a frame prints as the sample of the coordinate there
function showscalar(io, h::Origin, args)
    print(io, 'ξ')
    printdigits(io, h.axis, SUPERSCRIPTS)
    print(io, '[', Coord(h.frame, 0), ']')
    return
end

# a sum prints its groups of terms with the same magnitude of the coefficient, see `groups`
function showscalar(io, h::Sum, args)
    leading = true
    for (c, members) in groups(h, args)
        m, s = magnitude(c)
        if isone(m)
            for (sign, a) in members
                printsign(io, s * sign, leading)
                printoperand(io, a, PLUS)
                leading = false
            end
        else
            printsign(io, s, leading)
            printscaled(io, m, members)
        end
        leading = false
    end
    iszero(h.constant) && return
    m, s = magnitude(h.constant)
    printsign(io, s, false)
    shownumber(io, m)
    return
end

printsign(io, sign, leading) = print(io, leading ? (sign < 0 ? "-" : "") : (sign < 0 ? " - " : " + "))

# a group of terms scaled by the magnitude `c` of its coefficient
function printscaled(io, c, members)
    length(members) == 1 && return printscaled(io, c, last(only(members)).head, last(only(members)))
    shownumber(io, c)
    print(io, " * (")
    for (k, (sign, a)) in enumerate(members)
        printsign(io, sign, k == 1)
        printoperand(io, a, PLUS)
    end
    print(io, ')')
    return
end

# the coefficient of a product is its first factor, e.g. `2 / a`
printscaled(io, c, h::Prod, a) = printfraction(io, c, fraction(h, a.args)...)
function printscaled(io, c, ::ScalarHead, a)
    shownumber(io, c)
    print(io, " * ")
    printoperand(io, a, TIMES)
    return
end

# a product prints the factors with negative powers in the denominator
showscalar(io, h::Prod, args) = printfraction(io, 1, fraction(h, args)...)

function printfraction(io, c, num, den)
    (isone(c) && !isempty(num)) || shownumber(io, c)
    (isone(c) || isempty(num)) || print(io, " * ")
    printfactors(io, num)
    isempty(den) && return
    print(io, " / ")
    length(den) > 1 && print(io, '(')
    printfactors(io, den)
    length(den) > 1 && print(io, ')')
    return
end

function printfactors(io, factors)
    for (k, (a, p)) in enumerate(factors)
        k > 1 && print(io, " * ")
        if isone(p)
            printoperand(io, a, TIMES)
        else
            printoperand(io, a, POWER)
            print(io, " ^ ")
            numberprec(p) > 0 && print(io, '(')
            shownumber(io, p)
            numberprec(p) > 0 && print(io, ')')
        end
    end
    return
end

# terms

Base.show(io::IO, t::Term) = showterm(io, t.head, t.args)

printprec(t::Term) = printprec(t.head, t.args)
printprec(::Operator, args) = 0
printprec(l::Literal, args) = numberprec(l.value)
printprec(op::Union{Fun, Elementwise}, args) = length(args) == 1 && op.f === (-) ? POWER : callprec(op.f, args)
printprec(::Union{Outer, Dot, Cross}, args) = TIMES

# the default form: the name of the operator called on its arguments
showterm(io, op::Operator, args) = printnamed(io, nameof(typeof(op)), args)

showterm(io, l::Literal, args) = shownumber(io, l.value)

# tensors are bold and underlined
function showterm(io, f::Field, args)
    isempty(f.slots) ? print(io, f.name) : printstyled(io, f.name; bold = true, underline = true)
    return
end

function showterm(io, c::Coordinate, args)
    printstyled(io, 'ξ'; italic = true)
    printdigits(io, c.axis, SUPERSCRIPTS)
    return
end

# indexing binds tighter than any operator
function showterm(io, c::Component, args)
    printoperand(io, only(args), typemax(Int))
    printlist(io, '[', c.I, ']')
    return
end

function showterm(io, op::Fun, args)
    if length(args) == 1 && op.f === (-)
        print(io, '-')
        printoperand(io, only(args), POWER)
    else
        printcall(io, operatorname(op.f), op.f, args)
    end
    return
end

# a broadcast function prints with its dot
function showterm(io, op::Elementwise, args)
    name = operatorname(op.f)
    printcall(io, isinfix(op.f, args) ? Symbol('.', name) : Symbol(name, '.'), op.f, args)
    return
end

showterm(io, ::Outer, args) = printinfix(io, '⊗', args)
showterm(io, d::Dot, args) = printinfix(io, d.n == 1 ? '⋅' : '⊡', args)
showterm(io, ::Cross, args) = printinfix(io, '×', args)

function showterm(io, ::Transpose, args)
    printoperand(io, only(args), typemax(Int))
    print(io, '\'')
    return
end

showterm(io, p::SymmetricPart, args) = printnamed(io, p.sign > 0 ? "sym" : "asym", args)
showterm(io, ::MatrixTrace, args) = printnamed(io, "tr", args)
showterm(io, ::DiagonalPart, args) = printnamed(io, "diag", args)
showterm(io, ::Determinant, args) = printnamed(io, "det", args)
showterm(io, ::Cofactor, args) = printnamed(io, "cof", args)
showterm(io, ::Inverse, args) = printnamed(io, "inv", args)
showterm(io, ::Gradient, args) = printnamed(io, "grad", args)
showterm(io, ::Divergence, args) = printnamed(io, "divg", args)
showterm(io, ::Curl, args) = printnamed(io, "curl", args)
showterm(io, ::GridInterpolate, args) = printnamed(io, "interpolate", args)
showterm(io, p::Pull, args) = printnamed(io, p.map, args)

showterm(io, ::Zero, args) = print(io, '𝒪')
showterm(io, ::Conormal, args) = print(io, '𝐧')
function showterm(io, op::Identity, args)
    op.row == op.col && return print(io, "ℐ(", op.row, ')')
    (op.row, op.col) == (𝒯, 𝒜) && return print(io, '𝒫')
    return print(io, "ℐ(", op.row, ", ", op.col, ')')
end

# a lifted stencil prints its name with the axes as subscripts, and a derivative as `∂`
stencilname(io, op::Stencil) = print(io, nameof(typeof(op)))
function stencilname(io, d::Interpolate)
    print(io, '∂')
    d.order == 1 || printdigits(io, d.order, SUPERSCRIPTS)
    return
end

function showterm(io, l::Along, args)
    stencilname(io, l.op)
    foreach(a -> printdigits(io, a, SUBSCRIPTS), l.axes)
    printlist(io, '(', args, ')')
    return
end

# a tensor in component form prints its entries in nested lists, the outer list runs over the first index
function showterm(io, p::Pack, entries)
    printentries(io, reshape(collect(entries), p.size))
    return
end

printentries(io, entries::AbstractVector) = printlist(io, '[', entries, ']')
function printentries(io, entries::AbstractArray)
    print(io, '[')
    for (k, slice) in enumerate(eachslice(entries; dims = 1))
        k > 1 && print(io, ", ")
        printentries(io, slice)
    end
    print(io, ']')
    return
end

# an override prints as the overridden term, highlighted in red
showterm(io, ::Override, args) = printstyled(io, first(args); color = :red)
printprec(::Override, args) = printprec(first(args))

function Base.show(io::IO, ::MIME"text/plain", t::Term)
    print(io, isempty(t.slots) ? "Scalar term:\n " : "Tensor term with the slots ")
    isempty(t.slots) || printlist(io, '(', t.slots, "):\n ")
    show(io, t)
    return
end

# bindings

Base.show(io::IO, k::Key) = printindexed(io, k.name, k.comp, k.locations)

function Base.show(io::IO, ::MIME"text/plain", b::Binding)
    width = maximum(k -> textwidth(string(k)), b.keys; init = 0)
    io = IOContext(io, :compact => true)
    print(io, "Binding:")
    for (key, value) in zip(b.keys, b.data)
        print(io, "\n ", rpad(string(key), width), " => ")
        show(io, value)
    end
    return
end

# stencils

function Base.show(io::IO, nu::Nonuniforms)
    printlist(io, "Nonuniforms(", map(first, nu.samples), ')')
    print(io, " at ")
    return printlist(io, '[', nu.position, ']')
end

function Base.show(io::IO, ::MIME"text/plain", nu::Nonuniforms)
    x = nu.position
    N = length(x)
    # stencils are drawn in up to three dimensions
    N <= 3 || return show(io, nu)
    o = placed(map(address, x), x)
    # the stencil of each field, preceded by the stencil of all fields if there are several
    rows = [(string(var), [(var, p) for p in ps]) for (var, ps) in nu.samples]
    length(rows) == 1 || pushfirst!(rows, ("all", [(var, p) for (var, ps) in nu.samples for p in ps]))
    stencils = [split_placed(samples, x) for (_, samples) in rows]
    # the slices along the third axis with samples of any field or the output position
    zs = sort!(unique!([last(o); [last(p) for (active, _) in stencils for p in active]]))
    data = Matrix{Any}(undef, length(rows), length(zs) + 1)
    for (i, ((label, _), (active, unplaced))) in enumerate(zip(rows, stencils))
        bounds = ntuple(a -> grid_bounds([p[a] for p in [collect(active); o]]), 2)
        cells = [slice_lines(active, o, bounds, map(outward ∘ frame, x), z) for z in zs]
        append!(cells[1], unplaced)
        height = maximum(length, cells)
        top = (height - 1) ÷ 2
        data[i, 1] = join([fill("", top); label; fill("", height - top - 1)], '\n')
        data[i, 2:end] = [join(cell, '\n') for cell in cells]
    end
    labels = N == 3 ? [string(AXIS_LABELS[3], " = ", halfstep_tick(z)) for z in zs] : ["stencil"]
    print(io, "Nonuniforms at ")
    printlist(io, '[', x, ']')
    println(io, ':')
    return pretty_table(
        io, data;
        column_labels = ["variable"; labels],
        alignment = :c,
        line_breaks = true,
        new_line_at_end = false,
        fit_table_in_display_horizontally = false,
        fit_table_in_display_vertically = false,
        table_format = TextTableFormat(; horizontal_lines_at_data_rows = :all),
    )
end

const AXIS_LABELS = ('𝑖', '𝑗', '𝑘')

# the offset in half steps of the sample position `p` in the frame of the output position `x` along an axis, or
# `nothing` if the sample cannot be placed relative to the output position
halfsteps(p::Coord, x::Coord) = p.frame === x.frame ? Int(2 * p.offset) : nothing
# a wall is the origin of its frame
halfsteps(p::Side, x::Coord) = p === x.frame ? 0 : nothing
halfsteps(::Colon, ::Coord) = nothing
halfsteps(p::Element, x::Collapsed) = p === x.element ? 0 : nothing
halfsteps(::Coord, ::Collapsed) = nothing

# the offsets in half steps of the sample positions `p` along three axes, or `nothing` if the sample cannot be placed
function placed(p::NTuple{N, Any}, x::NTuple{N, Position}) where {N}
    h = map(halfsteps, p, x)
    any(isnothing, h) && return nothing
    return ntuple(a -> a <= N ? h[a]::Int : 0, 3)
end

# the placed offsets of the samples, and the lines listing the samples that cannot be placed
function split_placed(samples, x)
    active = Set{NTuple{3, Int}}()
    unplaced = Base.AnnotatedString{String}[]
    for (var, p) in samples
        h = placed(p, x)
        isnothing(h) ? push!(unplaced, Base.AnnotatedString(sprint(show, Scalar(Sample(var.name, var.comp, p))))) : push!(active, h)
    end
    return active, unplaced
end

# the bounds in half steps of the grid lines encompassing the offsets
grid_bounds(h) = (2 * fld(minimum(h), 2), 2 * cld(maximum(h), 2))

# the label of an offset in half steps, e.g. `-1½`
function halfstep_tick(h)
    iseven(h) && return string(h ÷ 2)
    n = abs(h) ÷ 2
    return string(h < 0 ? "-" : "", n == 0 ? "" : string(n), '½')
end

# the location of the offsets in half steps on the grid of a slice: points, segments along each axis, and cells,
# filled if sampled and empty otherwise
function stencil_glyph(hx, hy, sampled)
    iseven(hx) && iseven(hy) && return sampled ? '•' : '◦'
    iseven(hx) && return sampled ? '▸' : '▹'
    iseven(hy) && return sampled ? '▴' : '▵'
    return sampled ? '▪' : '▫'
end

# the faces of a location: the output position, the samples, and the inactive locations
function stencil_faces(isoutput, sampled)
    isoutput && return sampled ? (:magenta, :bold) : (:magenta,)
    return sampled ? (:cyan, :bold) : STENCIL_GRID
end

const STENCIL_GRID = (:shadow,)

# whether the offset `m` in quarter steps lies beyond the wall with the outward direction `s`
isbeyond(s, m) = s * m > 0

# the lines on a wall are bold, and the lines in the ghost region are dashed
grid_line(solid, dashed, ghost, wall) = (ghost ? dashed : solid, wall ? (:bold,) : STENCIL_GRID)

# a slice is drawn on a canvas of characters with their faces, a half step spans four columns and two rows, and the
# second axis points upwards; `walls` are the outward directions of the walls of the frames of the output position
function slice_lines(active, o, ((xlo, xhi), (ylo, yhi)), walls, z)
    N = length(walls)
    sx, sy = walls[1], get(walls, 2, 0)
    xticks = map(halfstep_tick, xlo:xhi)
    yticks = N >= 2 ? map(halfstep_tick, ylo:yhi) : String[]
    # the tick labels of the second axis and a space, or the overhang of the first tick label of the first axis
    prefix = max(maximum(textwidth, yticks; init = -1) + 1, textwidth(first(xticks)) - 1)
    col(hx) = prefix + 1 + 4 * (hx - xlo)
    row(hy) = 2 + 2 * (yhi - hy)
    canvas = Matrix{Tuple{Char, Tuple{Vararg{Symbol}}}}(undef, row(ylo) + 1, col(xhi) + (N >= 2 ? 2 : 0))
    fill!(canvas, (' ', ()))
    canvas[1, (col(xlo) + col(xhi)) ÷ 2] = (AXIS_LABELS[1], ())
    for hy in ylo:yhi, hx in xlo:xhi
        r, c = row(hy), col(hx)
        # the pieces of grid lines are in the ghost region if their middle is beyond a wall
        if iseven(hy) && hx < xhi
            ghost = isbeyond(sx, 2hx + 1) || isbeyond(sy, 2hy)
            canvas[r, (c + 1):(c + 3)] .= Ref(grid_line('─', '╌', ghost, sy != 0 && hy == 0))
        end
        if iseven(hx) && hy < yhi
            ghost = isbeyond(sx, 2hx) || isbeyond(sy, 2hy + 1)
            canvas[r - 1, c] = grid_line('│', '╎', ghost, sx != 0 && hx == 0)
        end
        sampled = (hx, hy, z) in active
        canvas[r, c] = (stencil_glyph(hx, hy, sampled), stencil_faces((hx, hy, z) == o, sampled))
    end
    for (hx, tick) in zip(xlo:xhi, xticks)
        put_text!(canvas, size(canvas, 1), col(hx) - textwidth(tick) + 1, tick)
    end
    for (hy, tick) in zip(ylo:yhi, yticks)
        put_text!(canvas, row(hy), prefix - textwidth(tick), tick)
    end
    if N >= 2
        canvas[row(yhi - (yhi - ylo) ÷ 2), col(xhi) + 2] = (AXIS_LABELS[2], ())
    end
    return map(canvas_line, eachrow(canvas))
end

put_text!(canvas, r, c, text) = canvas[r, c:(c + length(text) - 1)] = [(char, ()) for char in text]

# every character is annotated with its faces
styled(char, faces) = Base.AnnotatedString(string(char), [(region = 1:ncodeunits(char), label = :face, value = f) for f in faces])
canvas_line(cells) = Base.annotatedstring((styled(char, faces) for (char, faces) in cells)...)
