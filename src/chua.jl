module Chua

function diode(x; m0 = -8 / 7, m1 = -5 / 7)
    difference = abs(x + 1) - abs(x - 1)
    return m1 * x + (m0 - m1) * difference / 2
end

function derivative(state; A = 15.6, B = 28.0)
    x, y, z = state
    dx = A * (y - x - diode(x))
    dy = x - y + z
    dz = -B * y
    return (dx, dy, dz)
end

function rk4(f, state, h)
    k1 = f(state)
    k2 = f(state .+ (h / 2) .* k1)
    k3 = f(state .+ (h / 2) .* k2)
    k4 = f(state .+ h .* k3)
    return state .+ (h / 6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
end

function trajectory(initial::NTuple{3, Real}; samples::Int, dt = 0.05,
                    substeps::Int = 10, warmup::Int = 0)
    samples > 0 || throw(ArgumentError("samples must be positive"))
    isfinite(dt) && dt > 0 || throw(ArgumentError("dt must be finite and positive"))
    substeps > 0 || throw(ArgumentError("substeps must be positive"))
    warmup >= 0 || throw(ArgumentError("warmup must be nonnegative"))

    h = dt / substeps
    state = Float64.(initial)
    for _ in 1:(warmup * substeps)
        state = rk4(derivative, state, h)
    end

    states = Vector{NTuple{3, Float64}}(undef, samples)
    states[1] = state
    for i in 2:samples
        for _ in 1:substeps
            state = rk4(derivative, state, h)
        end
        states[i] = state
    end
    return states
end

function switch_indices(xs)
    side = 0
    switches = Int[]
    for (i, x) in enumerate(xs)
        abs(x) < 1 && continue
        if side * x < 0
            push!(switches, i)
        end
        side = sign(x)
    end
    return switches
end

count_switches(xs) = length(switch_indices(xs))

end
