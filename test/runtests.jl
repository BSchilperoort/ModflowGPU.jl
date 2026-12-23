# Test suite of ModflowGPU.
#
# By default everything runs on the CPU backend (this is what `Pkg.test()` and CI do).
# Set MFGPU_TEST_BACKEND to run on a GPU backend as well; GPU tests run only locally:
#   MFGPU_TEST_BACKEND=rocm julia --project=test test/runtests.jl
# Set MFGPU_TEST_GROUPS to a comma-separated list of test groups (see TEST_GROUPS below) to
# run only those; unset runs everything:
#   MFGPU_TEST_GROUPS=connectivity,npf julia --project=test test/runtests.jl
# Set MFGPU_TEST_TIER=fast for the short suite (TEST_TIERS in test_groups.jl) that every card runs
# before its review; MFGPU_TEST_GROUPS then adds whole groups to it (selection.jl):
#   MFGPU_TEST_TIER=fast MFGPU_TEST_GROUPS=hfb MFGPU_TEST_JOBS=8 julia --project=test test/runtests.jl
# A GPU backend leaves out the tests that never use the device (HOST_GROUPS in test_groups.jl), and
# the large models of the run parity test run without :double; the summary says so (T9.3c).
# MFGPU_TEST_TIER=milestone runs all of it and compiles as a user's run does:
#   MFGPU_TEST_TIER=milestone MFGPU_TEST_JOBS=8 julia --project=test test/runtests.jl
# Set MFGPU_TEST_JOBS=N (N > 1) to run the groups in N parallel worker processes (test/parallel.jl);
# unset or 1 is the serial run below. `Pkg.test()` is serial unless the variable is set. The
# workers compile less than a serial run does; MFGPU_TEST_FAST_COMPILE=0 (or a milestone run)
# turns that off.
#   MFGPU_TEST_JOBS=4 julia --project=test test/runtests.jl
# test/gpu/runtests.jl is the GPU entry: the same suite with MFGPU_TEST_BACKEND (default
# rocm); every parity test then runs on the GPU, and the run and assembly parity tests also
# compare it with the CPU backend (PLAN.md section 4).
using Test

# MFGPU_TEST_GROUPS_FILE is for the test of the driver (unit/driver_test.jl): a file with its own
# `TEST_GROUPS` and `TEST_TIERS` of small files, run without loading the package.
const TEST_GROUPS_FILE = get(ENV, "MFGPU_TEST_GROUPS_FILE", joinpath(@__DIR__, "test_groups.jl"))
include(TEST_GROUPS_FILE)
include("selection.jl")
const TEST_JOBS = something(tryparse(Int, strip(get(ENV, "MFGPU_TEST_JOBS", "1"))), 1)
if TEST_JOBS > 1
    # The driver starts worker processes that run this file with MFGPU_TEST_WORKER=1
    # (test/worker.jl) and loads nothing of the package itself.
    include("parallel.jl")
    run_parallel_tests(TEST_JOBS) || exit(1)
    exit(0)
end

const TEST_BACKEND_NAME = lowercase(get(ENV, "MFGPU_TEST_BACKEND", "cpu"))

# The package, the backend and the helpers of the test files.
haskey(ENV, "MFGPU_TEST_GROUPS_FILE") || include("setup.jl")

"""
Run the test files of `units` (`group => lists of models`, as `selected_units`) in a test set
`name`; throws a `TestSetException` when a test fails.
"""
function run_groups(units, name = "ModflowGPU")
    models = Dict(units)
    return @testset "$name" begin
        for (group, files) in TEST_GROUPS
            haskey(models, group) || continue
            withenv("MFGPU_TEST_MODELS" => join(models[group], ',')) do
                foreach(include, files)
            end
        end
        # The GPU backend tests belong to the "backend" group.
        if haskey(models, "backend") && !(TEST_BACKEND isa CPU)
            include("gpu/backend_gpu_test.jl")
        end
    end
end

"Numbers of passed, failed, erroneous and broken tests of a test set."
function test_counts(ts)
    c = Test.get_test_counts(ts)
    return (c.passes + c.cumulative_passes, c.fails + c.cumulative_fails, c.errors + c.cumulative_errors, c.broken + c.cumulative_broken)
end

if get(ENV, "MFGPU_TEST_WORKER", "0") == "1"
    include("worker.jl")
else
    units = selected_units()
    @info "Running test groups: $(join((m == [""] ? g : "$g ($(join(m, ',')))" for (g, m) in units), ", "))"
    note = selection_note()
    try
        run_groups(units, join(filter(!isempty, ["ModflowGPU", milestone_note(), isempty(note) ? "" : "not the full suite: $note"]), ", "))
    finally
        foreach(n -> @info(n), omission_notes())  # after the results of the test sets
    end
end
