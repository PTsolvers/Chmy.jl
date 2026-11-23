# the samples of the nonuniform scalar fields read by an expression lowered at the output position
struct Nonuniforms{D}
    samples::D
    position::Tuple{Vararg{Position}}
end

"""
    nonuniforms(term)

Gather the positions of the samples of every nonuniform scalar field, e.g. `f` or `V[1]`, read by the sample `term`,
e.g. `divg(grad(f))[0, 0]`, in the order of their first appearance. Returns a `Nonuniforms` with the fields `samples`,
a dictionary from the fields to the vectors of their sample positions, and `position`, the output position of `term`,
see [`indices`](@ref). Coordinates and uniform terms are not gathered. Displayed in `text/plain`, the stencil of all
fields and of each field is drawn on the staggered grid in 1D, 2D and 3D.
"""
function nonuniforms(term::DTerm)
    samples = LittleDict{DTerm, Vector{Tuple{Vararg{Position}}}}()
    foreach_read(term) do t
        isinds(t) && push!(get!(valtype(samples), samples, argument(t)), indices(t))
    end
    foreach(unique!, values(samples))
    return Nonuniforms(samples, indices(term))
end
