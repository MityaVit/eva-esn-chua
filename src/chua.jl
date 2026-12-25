module Chua

function diode(x; m0 = -8 / 7, m1 = -5 / 7)
    difference = abs(x + 1) - abs(x - 1)
    return m1 * x + (m0 - m1) * difference / 2
end

end
