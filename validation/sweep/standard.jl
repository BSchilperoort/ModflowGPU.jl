# The standard set: what an engine card runs before its review. Its size is chosen by run time (docs/dev/test_suite.md).
"""
Per family the seeds, and those left out: mf6 does not converge with them, or not with tight closures, so that they say nothing about the engine (flow 60: all heads within 1 mm).
To extend a family, make its range longer, run the new seeds, and leave out those with `mf6 fails too`, `only mf6 fails` or `no tight run`. Leave out no seed because the engine
fails, and do not change the seeds that are there: `compare` needs the same models.
"""
const STANDARD_SEEDS = [
    "flow" => (1:160, [21, 22, 60, 85, 127]),
    "transport" => (
        1:200, [
            2, 5, 7, 12, 13, 19, 20, 22, 35, 38, 39, 40, 42, 58, 62, 63, 69, 75, 76, 77, 79, 83, 86, 87, 94, 101, 102, 104, 106, 108, 115, 118, 119, 123, 124, 125, 128, 131, 135,
            137, 142, 144, 157, 164, 165, 166, 174, 176, 177, 179, 180, 183, 188, 190, 195, 197,
        ],
    ),
    "exchanges" => (
        1:135, [
            2, 5, 6, 7, 17, 18, 20, 30, 32, 36, 37, 38, 39, 40, 41, 43, 44, 45, 50, 52, 53, 54, 55, 56, 60, 64, 67, 68, 72, 73, 82, 84, 86, 89, 97, 100, 101, 102, 105, 111, 116,
            117, 123, 124,
        ],
    ),
    "sections" => (1:60, Int[]),
]

function standard_seeds(family)
    seeds, left_out = Dict(STANDARD_SEEDS)[family]
    return setdiff(seeds, left_out)
end
