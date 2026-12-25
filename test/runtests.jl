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
