include("../src/chua.jl")
using .Chua: trajectory, count_switches

rms(xs) = sqrt(sum(abs2, xs) / length(xs))
distance(a, b) = sqrt(sum(abs2, a .- b))

initial = (0.1, 0.0, 0.0)
perturbed = (0.100001, 0.0, 0.0)
dt = 0.05
substeps = 10
results = joinpath(@__DIR__, "..", "results")
mkpath(results)

states = trajectory(initial; samples = 20_000, dt, substeps, warmup = 2_000)
fine = trajectory(initial; samples = 20_000, dt, substeps = 2 * substeps, warmup = 2_000)

open(joinpath(results, "attractor.csv"), "w") do file
    println(file, "t,x,y,z")
    for i in 1:2001
        t = round((i - 1) * dt; digits = 2)
        x, y, z = states[i]
        println(file, "$t,$x,$y,$z")
    end
end

a = trajectory(initial; samples = 1401, dt, substeps)
b = trajectory(perturbed; samples = 1401, dt, substeps)
distances = distance.(a, b)

open(joinpath(results, "sensitivity.csv"), "w") do file
    println(file, "t,x,perturbed,distance")
    for i in eachindex(a)
        t = round((i - 1) * dt; digits = 2)
        println(file, t, ",", a[i][1], ",", b[i][1], ",", distances[i])
    end
end

reference = trajectory(initial; samples = 101, dt, substeps = 2 * substeps)
max_error = maximum(abs.(first.(a[1:101]) .- first.(reference)))

open(joinpath(results, "steps.csv"), "w") do file
    println(file, "h,rms,switches")
    for (n, path) in ((substeps, states), (2 * substeps, fine))
        xs = first.(path)
        println(file, dt / n, ",", rms(xs), ",", count_switches(xs))
    end
end

println("Maximum voltage difference over the first 5 time units: ", max_error)
