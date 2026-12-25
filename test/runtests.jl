using Test

include("../src/chua.jl")
using .Chua: diode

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
