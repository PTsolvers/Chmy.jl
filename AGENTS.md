# Chmy.jl

Chmy v0.2 is a symbolic finite-difference system: tensor-valued expressions are built symbolically, sampled at positions of a staggered grid, which gives scalar expressions of samples (stencils), and compiled to Julia functions via RuntimeGeneratedFunctions. KernelAbstractions is used for CPU/GPU execution. `src/Chmy.jl` lists the include order and every export, which is the quickest map of the public API.

## Code style

The code must be formatted with Runic.

Inline code comments should start with a small letter, and shouldn't end with a dot.

Example of a correct inline code comment:

```julia
# the labels of a space at the positions `x`: the only place where a space becomes axes
labels(::Tangent, x::Positions) = varying(x)
```

## Docstrings

Only exported functions should have docstrings. For Chmy functions, the arguments shouldn't have types defined in the method signature:

```julia
"""
    tensorrank(term)

The rank of the term, the number of its slots.
"""
tensorrank(t::Term) = length(t.slots)
```

For methods from Base, the docstrings should contain the types:

```julia
"""
    tr(t::Term)

The trace of a tensor of rank 2, the sum of its diagonal components over the axes of the space of its slots.
"""
tr(t::Term) = tensorrank(t) == 0 ? t : MatrixTrace()(t)
```

For small getter-like functions or constructors the docstring should be short, i.e. contain no examples or subsections.

## Unit tests

Tests in the `test/` folder must only validate the expected behavior and the type stability using `@inferred` macro. Checking the number allocations and microbenchmarks should be placed to a separate folder and should not be generated unless specifically requested.

The unit test should contain minimal scaffolding. In Chmy.jl, reading unit tests is one way for a user to understand the implementation.

Tests use ParallelTestRunner, which discovers test files relative to the current directory, so run it from `test/` (running `test/runtests.jl` from the repo root also picks up every file in `src/` as a "test"):

```bash
# run the full test suite (one worker process per test file)
cd test && julia --project=. runtests.jl

# run selected test files (names are file names without `.jl`)
cd test && julia --project=. runtests.jl test_override test_compile

# list available tests / show runner options
cd test && julia --project=. runtests.jl --list

# equivalent through Pkg, from the repo root
julia --project -e 'using Pkg; Pkg.test(; test_args=["test_scalars"])'

# format with Runic (required); --check only reports unformatted files
runic --inplace src test
runic --check src test

# build docs (Documenter + DocumenterVitepress)
julia --project=docs docs/make.jl
```

Every file in `test/` other than `runtests.jl` is a separate test run in its own process and must be self-contained (`using Test`, `using Chmy`).
