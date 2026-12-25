using LinearAlgebra

include("../src/chua.jl")
include("../src/reservoir.jl")
include("../src/search.jl")

using .Chua: trajectory
using .Reservoir: dataset
using .Search: fitness, search

BLAS.set_num_threads(1)
results = joinpath(@__DIR__, "..", "results")
mkpath(results)
x = first.(trajectory((0.1, 0.0, 0.0); samples = 20_000, warmup = 2_000))
data = dataset(x)

function compare(train, valid, winners, history)
    println(winners, "run,method,size,degree,rewire,radius,leak,input,ridge,validation")
    println(history, "run,method,generation,evaluations,best,average")
    for run in 1:10
        seeds = 1000 * run .+ (10, 20, 30)
        score(c) = fitness(c, train, valid, seeds)
        for method in (:random, :genetic)
            duration = @elapsed result = search(score, method, run)
            c = result.winner
            loss = last(result.history).best
            row = (run, method, c.size, c.degree, c.rewire, c.radius, c.leak, c.input, c.ridge, loss)
            println(winners, join(row, ","))
            for (i, s) in enumerate(result.history)
                println(history, join((run, method, i, s.evaluations, s.best, s.average), ","))
            end
            println("run $run  $method  validation $loss  seconds $duration")
            flush(winners)
            flush(history)
            flush(stdout)
        end
    end
end

open(joinpath(results, "winners.csv"), "w") do winners
    open(joinpath(results, "history.csv"), "w") do history
        compare(data.train, data.valid, winners, history)
    end
end
