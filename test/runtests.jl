using Test

include("../src/chua.jl")
using .Chua: diode, derivative, rk4, trajectory, count_switches

@testset "Chua diode" begin
    @test diode(0) == 0
    @test diode(0.5) ≈ -4 / 7
    @test diode(1) ≈ -8 / 7
    @test diode(1.5) ≈ -1.5
    @test diode(2) - diode(1) ≈ -5 / 7

    xs = -2:0.1:2
    @test diode.(-xs) ≈ -diode.(xs)
    @test diode.(xs; m0 = -1, m1 = -1) ≈ -xs
end

@testset "Circuit dynamics" begin
    @test derivative((0, 0, 0)) == (0, 0, 0)
    @test derivative((1.5, 1.0, -2.0)) == (15.6, -1.5, -28.0)
    @test count_switches([0, -0.2, 0.4]) == 0
    @test count_switches([1, -0.1, 1, -1, -2, 0.3, 1]) == 2
end

@testset "Runge–Kutta" begin
    function exponential_error(n)
        value = 1.0
        for _ in 1:n
            value = rk4(identity, value, 1 / n)
        end
        return abs(value - exp(1))
    end

    @test exponential_error(20) < 2e-7
    @test 15 < exponential_error(20) / exponential_error(40) < 17
    @test rk4(derivative, (0.0, 0.0, 0.0), 0.005) == (0, 0, 0)
end

@testset "Sampling" begin
    initial = (0.1, 0.0, 0.0)
    every_step = trajectory(initial; samples = 41, dt = 0.005, substeps = 1)
    @test every_step[1] == initial
    @test trajectory(initial; samples = 3, warmup = 2) == every_step[21:10:41]
    @test_throws ArgumentError trajectory(initial; samples = 0)
    @test_throws ArgumentError trajectory(initial; samples = 1, substeps = 0)
    @test_throws ArgumentError trajectory(initial; samples = 1, dt = 0)
    @test_throws ArgumentError trajectory(initial; samples = 1, warmup = -1)

    states = trajectory(initial; samples = 2000, warmup = 2000)
    @test all(state -> all(isfinite, state), states)
    @test count_switches(first.(states)) > 0
end

using LinearAlgebra
using Statistics

include("../src/reservoir.jl")
include("../src/search.jl")
using .Reservoir: Config, reservoir, states, dataset, observations, fit, predict, nrmse
using .Search: search, decode, fitness

@testset "Observations and split" begin
    x = collect(1.0:100.0)
    d = dataset(x)
    @test length.((d.train, d.valid, d.test)) == (60, 20, 20)
    @test abs(mean(d.train)) < 1e-12
    @test std(d.train; corrected = false) ≈ 1
    x[61:end] .+= 1000
    @test dataset(x).train == d.train
    @test dataset(x).scale == d.scale
    @test observations(d.train, 0, 1) == d.train
    @test observations(d.train, 0.05, 1) == observations(d.train, 0.05, 1)
    @test std(observations(zeros(50_000), 0.05, 1)) ≈ 0.05 atol = 0.001
    @test_throws ArgumentError observations(x, -0.1, 1)
    @test Chua.switch_indices([1, 0, -1, 0.1, 1, 0.5]) == [3, 5]
end

@testset "Reservoir graph and memory" begin
    c = Config(size = 24, degree = 4, rewire = 0.7, radius = 0.83)
    net = reservoir(c, 42)
    W = Matrix(net.W)
    @test diag(W) == zeros(c.size)
    @test all(count(!iszero, col) == c.degree for col in eachcol(W))
    @test maximum(abs, eigvals(W)) ≈ c.radius
    @test reservoir(c, 42).W == net.W
    @test reservoir(c, 43).W != net.W
    ring = reservoir(Config(size = 10, degree = 2, rewire = 0.0), 1)
    @test findall(!iszero, ring.W[:, 10]) == [1, 2]
    @test_throws ArgumentError reservoir(Config(size = 4, degree = 3), 1)
    R = states(net, [1.0, 0, 0])
    @test R[1, :] == ones(3)
    @test R[2:end, 1] ≈ c.leak .* tanh.(net.input .+ net.bias)
    @test R[:, 2] != states(net, zeros(3))[:, 2]
    @test R[:, 1:2] == states(net, [1.0, 0.0])
end

@testset "Direct forecast" begin
    x = collect(1.0:30.0)
    R = [ones(30)'; x']
    w = fit(R, x, 4, 1e-9; washout = 3)
    @test w ≈ [4, 1]
    @test predict(R, w, 4; washout = 3) ≈ x[8:end]
    @test nrmse(x, x) == 0
    @test nrmse(x, fill(mean(x), length(x))) ≈ 1
    @test_throws ArgumentError fit(R, x, 20, 0.1; washout = 10)
    @test_throws ArgumentError predict(R, w, 0; washout = 0)
end

@testset "Search budget and reproducibility" begin
    score(c) = c.leak + c.radius + c.degree / 10
    run(method) = search(score, method, 74; population_size = 8, generations = 5)
    ga, random = run(:genetic), run(:random)
    @test ga.history[1] == random.history[1]
    for result in (ga, random)
        @test [s.evaluations for s in result.history] == [8, 14, 20, 26, 32]
        @test issorted([s.best for s in result.history]; rev = true)
        @test score(result.winner) == result.history[end].best
    end
    @test ga == run(:genetic)
    @test decode(zeros(7)).size == 50
    @test decode(ones(7)).degree == 20
    d = dataset(first.(trajectory((0.1, 0.0, 0.0); samples = 1500)))
    c = Config(size = 16, degree = 3)
    loss = fitness(c, d.train, d.valid, (10, 20))
    @test isfinite(loss)
    @test loss == fitness(c, d.train, d.valid, (10, 20))
end
