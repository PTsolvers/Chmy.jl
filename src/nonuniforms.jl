# the samples of the nonuniform fields read by a term sampled at the output position
struct Nonuniforms
    samples::Vector{Pair{Key, Vector{Tuple{Vararg{Address}}}}}
    position::Tuple{Vararg{Position}}
end

"""
    nonuniforms(term, positions...)

Gather the samples of every nonuniform field read by the scalar `term` sampled at the `positions`, which are written
as in `term[positions...]`, except that integers are offsets from the grid point of the kernel, e.g.
`nonuniforms(divg(grad(f)), 0, 0)`. Returns a `Nonuniforms` with the fields `samples`, the pairs of the fields, e.g.
`f` or `V[1]`, and the vectors of the positions of their samples in the order of their first appearance, and
`position`, the output position. Coordinates and uniform fields are not gathered. Displayed in `text/plain`, the
stencil of all fields and of each field is drawn on the staggered grid in 1D, 2D and 3D.
"""
function nonuniforms(t::Term, positions::PositionLike...)
    x = map(asposition, positions)
    out = Pair{Key, Vector{Tuple{Vararg{Address}}}}[]
    for h in samples(sample(t, x))
        isempty(h.x) && continue
        key = Key(h.name, h.comp, ())
        k = findfirst(p -> first(p) == key, out)
        isnothing(k) ? push!(out, key => [h.x]) : push!(last(out[k]), h.x)
    end
    return Nonuniforms(out, x)
end
