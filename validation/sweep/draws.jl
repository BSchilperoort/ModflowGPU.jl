# The random numbers of the sweep (T9.24). A draw depends only on the family, the seed and the name of the draw, not on what was
# drawn before it: a new option (a new name) leaves all other draws of every seed as they are. No random number generator
# of Julia is used here, so the numbers do not depend on its version.

"The random numbers of model `seed` of `family`."
struct Draws
    family::String
    seed::Int
end

"64-bit FNV-1a hash of `bytes`, going on from `h`."
fnv(bytes, h::UInt64 = 0xcbf29ce484222325) = foldl((h, b) -> (h ⊻ b) * 0x00000100000001b3, bytes; init = h)

"Number `i` of the draw `name`: uniform in [0, 1)."
function unit(d::Draws, name, i::Integer = 0)
    x = fnv(codeunits("$(d.family)/$(d.seed)/$name")) + i * 0x9e3779b97f4a7c15
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9  # splitmix64
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return ((x ⊻ (x >> 31)) >> 11) * 2.0^-53
end

"""
    pick(d, name, values; from = typemin(Int)) -> one of `values`

An option that is added later has `from`, the first seed that can have it: seeds before it get `values[1]`, so their models stay
the same. Never change the `values` of an existing draw: that changes the models of all seeds. Repeat a value to make it more likely.
"""
pick(d::Draws, name, values; from = typemin(Int)) = d.seed < from ? first(values) : values[1 + floor(Int, unit(d, name) * length(values))]

"True for a part `p` of the seeds from `from` on."
chance(d::Draws, name, p; from = typemin(Int)) = d.seed >= from && unit(d, name) < p

"Uniform between `a` and `b`, or with `logbetween` its logarithm; three digits, so that the input files are readable."
between(d::Draws, name, a, b, i = 0) = round(a + (b - a) * unit(d, name, i); sigdigits = 3)
logbetween(d::Draws, name, a, b, i = 0) = round(a * (b / a)^unit(d, name, i); sigdigits = 3)

"Number `i` of the draw `name` with a standard normal distribution (Box-Muller)."
normal(d::Draws, name, i) = sqrt(-2 * log(1 - unit(d, name, 2i))) * cospi(2 * unit(d, name, 2i + 1))
