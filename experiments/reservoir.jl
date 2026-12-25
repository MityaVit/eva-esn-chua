include("../src/reservoir.jl")
using .Reservoir: Config, reservoir, states

results = joinpath(@__DIR__, "..", "results")
mkpath(results)

function example(p)
    c = Config(size = 24, degree = 3, rewire = p)
    return reservoir(c, 42)
end

ring = example(0.0)
mixed = example(0.5)
open(joinpath(results, "connections.csv"), "w") do file
    println(file, "source,target,ring,mixed")
    for source in 1:24, target in 1:24
        a, b = ring.W[target, source], mixed.W[target, source]
        if !iszero(a) || !iszero(b)
            println(file, join((source, target, a, b), ","))
        end
    end
end

pulse = zeros(140)
pulse[101] = 1.0
response = states(mixed, pulse) - states(mixed, zero(pulse))
open(joinpath(results, "response.csv"), "w") do file
    println(file, join(("step", ("r$i" for i in 1:24)...), ","))
    for t in 96:140
        println(file, join((t - 101, response[2:end, t]...), ","))
    end
end
