module Workers

export Worker

"""
    Worker

A worker that performs tasks asynchronously.

# Constructor
    Worker{T}(; [setup], [teardown]) where {T}

Constructs a new `Worker` object.

## Arguments
- `setup`: A function to be executed before the worker starts processing tasks. (optional)
- `teardown`: A function to be executed after the worker finishes processing tasks. (optional)

An exception thrown by a work unit is rethrown by the next `wait` on the worker, which keeps running.
"""
mutable struct Worker{T}
    src::Channel{T}
    out::Base.Event
    task::Task
    # exception thrown by the last work unit, rethrown by `wait`
    err::Base.RefValue{Union{Nothing,CapturedException}}

    function Worker{T}(; setup=nothing, teardown=nothing) where {T}
        src = Channel{T}()
        out = Base.Event(true)
        err = Ref{Union{Nothing,CapturedException}}(nothing)
        task = Threads.@spawn begin
            isnothing(setup) || invokelatest(setup)
            try
                for work in src
                    try
                        invokelatest(work)
                    catch e
                        err[] = CapturedException(e, catch_backtrace())
                    end
                    notify(out)
                end
            finally
                isnothing(teardown) || invokelatest(teardown)
            end
        end
        # if the task ends (e.g. `setup` throws), `put!` throws instead of waiting forever
        bind(src, task)
        errormonitor(task)
        return new{T}(src, out, task, err)
    end
end

Worker(; kwargs...) = Worker{Any}(; kwargs...)

function Base.close(p::Worker)
    close(p.src)
    wait(p.task)
    return
end

Base.isopen(p::Worker) = isopen(p.src)

function Base.put!(work::T, p::Worker{T}) where {T}
    put!(p.src, work)
    return
end

function Base.wait(p::Worker)
    if isopen(p.src)
        wait(p.out)
    else
        error("Worker is not running")
    end
    err = p.err[]
    if !isnothing(err)
        p.err[] = nothing
        throw(err)
    end
    return
end

end
