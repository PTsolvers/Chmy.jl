# Chmy in three layers with one-way dependencies
#
#   1. scalars: canonical expressions of samples, compiled to kernels
#   2. stencils: operators along axes of the grid, at positions that know the walls next to them
#   3. terms: tensor expressions with typed slots, overridden next to the walls of their domain
#
# every term answers one query, `value(term, I, x)`: its component `I` at the positions `x`, a scalar of samples; an
# operator is a typing rule `slots(op, args)` and a query rule `rule(op, args, I, x)`, and an operator along axes is
# a `stencil(op, fs, i)` lifted with `op[axes...]`
module Chmy

using KernelAbstractions

using Base.ScopedValues: ScopedValue, with

using PrettyTables: pretty_table, TextTableFormat
import Adapt

import LinearAlgebra: ⋅, ×, tr, det, diag, transpose

using RuntimeGeneratedFunctions
RuntimeGeneratedFunctions.init(@__MODULE__)

# re-export from LinearAlgebra
export ⋅, ×, tr, det, diag, transpose

export ↓, ↑, 𝓅, 𝓈, Coord, Collapsed, Position
export frame, distance, isghost, location
include("positions.jl")

# layer 1
export Scalar
include("scalars.jl")

# layer 2
export Stencil, stencil, Line
include("stencils.jl")

export Interpolate, Extrapolate, InterpolateFrom
export WallPolicy, ReduceOrder, KeepOrder, ReadGhosts
include("interpolate.jl")

export CentralDifference, ForwardDifference, BackwardDifference
export StaggeredCentralDifference, StaggeredForwardDifference, StaggeredBackwardDifference
include("finite_difference.jl")

# layer 3
export IndexSpace, 𝒯, 𝒟, 𝒜, Axes, Components, SpaceMismatch
include("spaces.jl")

export Term, Operator, slots, rule, value, tensorrank, ComponentError
export field, pack, ξ¹, ξ², ξ³
include("terms.jl")

export Fun, ℐ, 𝒪, 𝒫, 𝐧
export ⊡, ⊗, sym, asym, cof, adj, gram, cogram
include("operators.jl")

export Gradient, Divergence, Curl, Project, trace
include("calculus.jl")

export WallPattern, Wall, AlongAxis, AnyWall, LeftWall, RightWall, BottomWall, TopWall, BackWall, FrontWall
export Ghost, Boundary, Interior, 𝐭
export BoundaryRule, boundary_rule, Add, Scale, WallData, WallValue, WallDerivative, override
include("override.jl")

export Grids, locations, interpolate
include("grids.jl")

export @scalars, @vectors, @tensors, @uniform, @sym, @diag, @alt
include("macros.jl")

# kernels
export Binding, findkey, push, pairstuple, bindings
include("binding.jl")

export compile
include("compile.jl")

# display
export nonuniforms
include("nonuniforms.jl")

include("show.jl")

end # module Chmy
