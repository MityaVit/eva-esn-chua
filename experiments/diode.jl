include("../src/chua.jl")
using .Chua: diode

voltages = -2:0.5:2
currents = diode.(voltages)

results = joinpath(@__DIR__, "..", "results")
mkpath(results)

open(joinpath(results, "diode.csv"), "w") do file
    println(file, "x,g")
    for (x, g) in zip(voltages, currents)
        println(file, x, ",", g)
    end
end
