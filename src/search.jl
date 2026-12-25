module Search

using Random
using Statistics
using ..Reservoir: Config, reservoir, states, fit, predict, observations, nrmse

function decode(genes)
    n, k, p, radius, leak, input, ridge = genes
    return Config(
        size = round(Int, 50 + 100 * n),
        degree = round(Int, 2 + 18 * k),
        rewire = p,
        radius = 0.1 + 1.4 * radius,
        leak = 0.05 + 0.95 * leak,
        input = 0.01 + 1.99 * input,
        ridge = 10.0^(-8 + 7 * ridge),
    )
end

function fitness(c, train, valid, seeds; noise = 0.05, horizon = 20, washout = 100)
    target = valid[washout+horizon+1:end]
    return mean(seeds) do seed
        net = reservoir(c, seed)
        X = states(net, observations(train, noise, seed + 1))
        w = fit(X, train, horizon, c.ridge; washout)
        V = states(net, observations(valid, noise, seed + 2))
        nrmse(target, predict(V, w, horizon; washout))
    end
end

function tournament(rng, scores)
    indices = rand(rng, eachindex(scores), 3)
    return indices[argmin(scores[indices])]
end

function offspring(rng, population, scores)
    a = population[tournament(rng, scores)]
    b = population[tournament(rng, scores)]
    child = copy(a)
    if rand(rng) < 0.8
        for j in eachindex(child)
            rand(rng, Bool) && (child[j] = b[j])
        end
    end
    for j in eachindex(child)
        if rand(rng) < 0.15
            child[j] = clamp(child[j] + 0.12 * randn(rng), 0.0, 1.0)
        end
    end
    return child
end

function search(score, method, seed; population_size = 16, generations = 15)
    method in (:genetic, :random) || throw(ArgumentError("unknown search method"))
    population_size > 2 && generations > 0 || throw(ArgumentError("invalid search budget"))
    rng = Xoshiro(seed)
    seen = Set{Config}()
    history = NamedTuple[]
    population = Vector{Float64}[]
    scores = Float64[]

    for generation in 1:generations
        elite = generation == 1 ? 0 : 2
        best = sortperm(scores)[1:elite]
        next = population[best]
        values = zeros(population_size)
        values[1:elite] = scores[best]

        while length(next) < population_size
            genes = if generation == 1 || method == :random
                rand(rng, 7)
            else
                offspring(rng, population, scores)
            end
            c = decode(genes)
            c in seen && continue
            push!(seen, c)
            push!(next, genes)
        end

        Threads.@threads for i in (elite + 1):population_size
            values[i] = score(decode(next[i]))
        end
        population, scores = next, values
        push!(history, (evaluations = length(seen), best = minimum(scores), average = mean(scores)))
    end

    winner = decode(population[argmin(scores)])
    return (; winner, history)
end

end
