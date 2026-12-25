module Reservoir

using LinearAlgebra
using Random
using SparseArrays
using Statistics

Base.@kwdef struct Config
    size::Int = 100
    degree::Int = 8
    rewire::Float64 = 1.0
    radius::Float64 = 0.9
    leak::Float64 = 0.3
    input::Float64 = 0.5
    ridge::Float64 = 1e-4
end

function reservoir(c::Config, seed)
    n, k = c.size, c.degree
    0 < k < n - 1 || throw(ArgumentError("degree must be between 1 and size - 2"))
    0 <= c.rewire <= 1 || throw(ArgumentError("invalid rewiring probability"))
    0 < c.leak <= 1 || throw(ArgumentError("invalid leak rate"))
    rng = Xoshiro(seed)
    input = c.input .* (2 .* rand(rng, n) .- 1)
    bias = 0.1 .* (2 .* rand(rng, n) .- 1)
    weights = 2 .* rand(rng, k, n) .- 1
    W = zeros(n, n)

    for source in 1:n
        targets = mod1.(source .+ (1:k), n)
        for j in 1:k
            if rand(rng) < c.rewire
                dest = rand(rng, 1:n)
                while dest == source || dest in targets
                    dest = rand(rng, 1:n)
                end
                targets[j] = dest
            end
            W[targets[j], source] = weights[j, source]
        end
    end

    scale = maximum(abs, eigvals(W))
    scale > 0 || error("zero spectral radius")
    W .*= c.radius / scale
    return (; W = sparse(W), input, bias, leak = c.leak)
end

function states(net, signal)
    n = length(net.input)
    r = zeros(n)
    feedback = similar(r)
    R = Matrix{Float64}(undef, n + 1, length(signal))

    for t in eachindex(signal)
        mul!(feedback, net.W, r)
        @. r = (1 - net.leak) * r + net.leak * tanh(feedback + net.input * signal[t] + net.bias)
        R[1, t] = 1.0
        R[2:end, t] = r
    end
    return R
end

function origins(n, horizon, washout)
    horizon > 0 || throw(ArgumentError("horizon must be positive"))
    0 <= washout < n - horizon || throw(ArgumentError("insufficient observations"))
    return (washout + 1):(n - horizon)
end

function fit(R, clean, horizon, ridge; washout = 100)
    size(R, 2) == length(clean) || throw(DimensionMismatch("states and targets must align"))
    ridge > 0 || throw(ArgumentError("ridge must be positive"))
    times = origins(length(clean), horizon, washout)
    X = view(R, :, times)
    y = view(clean, times .+ horizon)
    gram = Symmetric(X * X' + ridge * I)
    return cholesky(gram) \ (X * y)
end

function predict(R, weights, horizon; washout = 100)
    times = origins(size(R, 2), horizon, washout)
    return view(R, :, times)' * weights
end

function observations(signal, noise, seed)
    noise >= 0 || throw(ArgumentError("noise must be nonnegative"))
    return signal .+ noise .* randn(Xoshiro(seed), length(signal))
end

function dataset(x)
    n = length(x)
    a, b = 3 * n ÷ 5, 4 * n ÷ 5
    center = mean(x[1:a])
    scale = std(x[1:a]; corrected = false)
    scale > 0 || throw(ArgumentError("constant training series"))
    clean = (x .- center) ./ scale
    return (; train = clean[1:a], valid = clean[a+1:b], test = clean[b+1:end],
            center, scale)
end

rmse(y, prediction) = sqrt(mean(abs2, y .- prediction))
nrmse(y, prediction) = rmse(y, prediction) / std(y; corrected = false)

end
