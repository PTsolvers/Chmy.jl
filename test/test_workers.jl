include("common.jl")

@testset "$(basename(@__FILE__)) (backend: CPU)" begin
    @testset "workers" begin
        @testset "setup" begin
            a = 0
            worker = Worker(; setup=() -> a += 1)
            put!(() -> nothing, worker)
            wait(worker)
            @test a == 1
            close(worker)
        end
        @testset "teardown" begin
            a = 0
            worker = Worker(; teardown=() -> a += 2)
            put!(worker) do
                a -= 1
            end
            wait(worker)
            close(worker)
            @test a == 1
        end
        @testset "do work" begin
            a = 0
            worker = Worker()
            put!(worker) do
                a += 1
            end
            wait(worker)
            close(worker)
            @test a == 1
        end
        @testset "not running" begin
            worker = Worker()
            close(worker)
            @test_throws ErrorException wait(worker)
        end
        @testset "error in work" begin
            a = 0
            worker = Worker()
            put!(() -> error("work failed"), worker)
            @test_throws CapturedException wait(worker)
            # the worker keeps running
            put!(worker) do
                a += 1
            end
            wait(worker)
            close(worker)
            @test a == 1
        end
        @testset "error in setup" begin
            # (the failed task is also reported on stderr: "UNHANDLED TASK ERROR: setup failed")
            worker = Worker(; setup=() -> error("setup failed"))
            @test_throws TaskFailedException put!(() -> nothing, worker)
            @test !isopen(worker)
        end
    end
end
