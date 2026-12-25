using LinearAlgebra
using Statistics

include("../src/chua.jl")
include("../src/reservoir.jl")

using .Chua: trajectory, switch_indices
using .Reservoir: Config, reservoir, states, fit, predict, dataset, observations, nrmse, origins

BLAS.set_num_threads(1)
const RESULTS = joinpath(@__DIR__, "..", "results")
const HORIZONS = (1, 5, 10, 20, 50, 100)
const NOISES = (0.0, 0.01, 0.05, 0.10, 0.20)
const WASHOUT = 100

function read_winners()
    winners = Dict{Tuple{Int, String}, Config}()
    for line in readlines(joinpath(RESULTS, "winners.csv"))[2:end]
        run, method, n, k, p, radius, leak, input, ridge, _ = split(line, ',')
        winners[parse(Int, run), method] = Config(
            parse(Int, n), parse(Int, k), parse(Float64, p), parse(Float64, radius),
            parse(Float64, leak), parse(Float64, input), parse(Float64, ridge))
    end
    return winners
end

function evaluate(data, c, seed)
    net = reservoir(c, seed)
    train = observations(data.train, 0.05, seed + 1)
    X = states(net, train)
    predictions = Dict{Tuple{Float64, Int}, Vector{Float64}}()
    weights = Dict(h => fit(X, data.train, h, c.ridge; washout = WASHOUT) for h in HORIZONS)

    for noise in NOISES
        measured = observations(data.test, noise, seed + 2)
        V = states(net, measured)
        for h in (noise == 0.05 ? HORIZONS : (20,))
            predictions[noise, h] = predict(V, weights[h], h; washout = WASHOUT)
        end
    end
    return predictions
end

function matched_loss(data, c, seed, noise)
    net = reservoir(c, seed)
    X = states(net, observations(data.train, noise, seed + 1))
    w = fit(X, data.train, 20, c.ridge; washout = WASHOUT)
    V = states(net, observations(data.test, noise, seed + 2))
    target = data.test[WASHOUT+21:end]
    return nrmse(target, predict(V, w, 20; washout = WASHOUT))
end

function trial(data, events, random, genetic, seed)
    forecasts = Dict("fixed" => evaluate(data, Config(), seed),
                     "random" => evaluate(data, random, seed),
                     "genetic" => evaluate(data, genetic, seed))
    scores = Dict{Tuple{Float64, Int, String}, Float64}()
    groups = Dict{String, Tuple{Float64, Float64}}()
    for (noise, h) in keys(forecasts["fixed"])
        times = origins(length(data.test), h, WASHOUT)
        target = data.test[times .+ h]
        measured = observations(data.test, noise, seed + 2)
        scores[noise, h, "persistence"] = nrmse(target, measured[times])
        for (method, series) in forecasts
            scores[noise, h, method] = nrmse(target, series[noise, h])
        end
    end

    times = origins(length(data.test), 20, WASHOUT)
    target = data.test[times .+ 20]
    changes = [any(t < event <= t + 20 for event in events) for t in times]
    measured = observations(data.test, 0.05, seed + 2)
    primary = Dict(method => series[0.05, 20] for (method, series) in forecasts)
    primary["persistence"] = measured[times]
    for (method, values) in primary
        errors = (values .- target) .* data.scale
        groups[method] = (sqrt(mean(abs2, errors[changes])), sqrt(mean(abs2, errors[.!changes])))
    end

    topology = Float64[]
    for p in 0:0.25:1
        c = Config(genetic.size, genetic.degree, p, genetic.radius,
                   genetic.leak, genetic.input, genetic.ridge)
        push!(topology, matched_loss(data, c, seed, 0.05))
    end
    resized = matched_loss(data, Config(size = genetic.size), seed, 0.05)
    retrained = matched_loss(data, genetic, seed, 0.20)
    return (; scores, groups, topology, primary, measured, target, changes, resized, retrained)
end

function save_example(data, example)
    original(x) = data.center + data.scale * x
    open(joinpath(RESULTS, "forecast.csv"), "w") do file
        println(file, "t,clean,observed,fixed,random,genetic,transition")
        for i in 1:500
            t = round((i - 1) * 0.05; digits = 2)
            row = (t, original(example.target[i]), original(example.measured[i + WASHOUT + 20]),
                   original(example.primary["fixed"][i]), original(example.primary["random"][i]),
                   original(example.primary["genetic"][i]), Int(example.changes[i]))
            println(file, join(row, ","))
        end
    end
end

function report(data, events, trials)
    methods = ("persistence", "fixed", "random", "genetic")
    open(joinpath(RESULTS, "scores.csv"), "w") do file
        println(file, "run,noise,horizon,persistence,fixed,random,genetic")
        for run in axes(trials, 2), noise in NOISES, h in HORIZONS
            noise == 0.05 || h == 20 || continue
            row = [mean(t.scores[noise, h, m] for t in trials[:, run]) for m in methods]
            println(file, join((run, noise, h, row...), ","))
        end
    end
    open(joinpath(RESULTS, "transitions.csv"), "w") do file
        println(file, "method,with_switch,without_switch")
        for m in methods
            row = [mean(t.groups[m][i] for t in trials) for i in 1:2]
            println(file, join((m, row...), ","))
        end
    end
    open(joinpath(RESULTS, "topology.csv"), "w") do file
        println(file, "rewire,nrmse")
        for (i, p) in enumerate(0:0.25:1)
            println(file, p, ",", mean(t.topology[i] for t in trials))
        end
    end
    open(joinpath(RESULTS, "controls.csv"), "w") do file
        println(file, "run,resized,retrained")
        for run in axes(trials, 2)
            block = trials[:, run]
            println(file, run, ",", mean(t.resized for t in block), ",", mean(t.retrained for t in block))
        end
    end
    save_example(data, first(trials))
    changes = first(trials).changes
    println("Switches in forecast windows: ", count(>(WASHOUT + 1), events))
    println("Windows with a switch: ", count(changes), " of ", length(changes))
end

function main()
    winners = read_winners()
    length(winners) == 20 || error("Run the full search before evaluation")
    x = first.(trajectory((0.1, 0.0, 0.0); samples = 20_000, warmup = 2_000))
    data = dataset(x)
    events = switch_indices(x[end-length(data.test)+1:end])
    trials = Matrix{NamedTuple}(undef, 5, 10)
    Threads.@threads for index in CartesianIndices(trials)
        repeat, run = Tuple(index)
        seed = 100_000 + 1000 * run + 10 * repeat
        trials[index] = trial(data, events, winners[run, "random"], winners[run, "genetic"], seed)
    end
    report(data, events, trials)
end

main()
