# The standard set: what an engine card runs before its review. Its size is chosen by run time (docs/dev/test_suite.md).
"""
Per family the seeds, and those left out: mf6 does not converge with them, or not with tight closures, so that they say nothing about the engine (flow 60: all heads within 1 mm).
To extend a family, make its range longer, run the new seeds, and leave out those with `mf6 fails too`, `only mf6 fails` or `no tight run`. Leave out no seed because the engine
fails, and do not change the seeds that are there: `compare` needs the same models. From seed 1001 on most models have BUY6 (T9.14, `BUY_SEEDS`).
"""
const STANDARD_SEEDS = [
    "flow" => ([1:160; 1001:1028], [21, 22, 60, 85, 127, 1005, 1009, 1010, 1011, 1013, 1016, 1017, 1018, 1021, 1025, 1027]),
    "transport" => (
        [1:200; 1001:1028], [
            2, 5, 7, 12, 13, 19, 20, 22, 35, 38, 39, 40, 42, 58, 62, 63, 69, 75, 76, 77, 79, 83, 86, 87, 94, 101, 102, 104, 106, 108, 115, 118, 119, 123, 124, 125, 128, 131, 135,
            137, 142, 144, 157, 164, 165, 166, 174, 176, 177, 179, 180, 183, 188, 190, 195, 197, 1003, 1008, 1010, 1011, 1012, 1013, 1018, 1025,
        ],
    ),
    "exchanges" => (
        [1:135; 1001:1028], [
            2, 5, 6, 7, 17, 18, 20, 30, 32, 36, 37, 38, 39, 40, 41, 43, 44, 45, 50, 52, 53, 54, 55, 56, 60, 64, 67, 68, 72, 73, 82, 84, 86, 89, 97, 100, 101, 102, 105, 111, 116,
            117, 123, 124, 1003, 1004, 1005, 1009, 1012, 1015, 1021, 1027, 1028,
        ],
    ),
    "sections" => (
        1:110, [
            4, 6, 7, 10, 11, 12, 15, 17, 19, 21, 22, 24, 26, 27, 28, 29, 30, 32, 33, 35, 36, 38, 39, 41, 42, 52, 54, 55, 57, 58, 63, 64, 65, 67, 69, 71, 73, 74, 75, 76,
            77, 80, 81, 85, 86, 88, 91, 92, 94, 96, 98, 101, 102, 103, 104, 106, 107, 108, 110,
        ],
    ),
]

function standard_seeds(family)
    seeds, left_out = Dict(STANDARD_SEEDS)[family]
    return setdiff(seeds, left_out)
end
