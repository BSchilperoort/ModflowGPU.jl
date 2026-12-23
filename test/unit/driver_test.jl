# The test driver itself (T9.3b): it must not report a pass when a test failed, a worker was lost or
# nothing ran. test/runtests.jl runs in subprocesses on tiny artificial groups
# (MFGPU_TEST_GROUPS_FILE), which neither load the package nor compile anything of the engine. CPU
# only: the driver is the same on every backend.

# name => body of the test file of the artificial group. The two that lose their worker run first.
const _DRV_GROUPS = [
    "exit" => "@test true\nexit(0)\n@test false",
    "kill" => "ccall(:kill, Cint, (Cint, Cint), getpid(), 9)\nsleep(60)",
    "pass" => "@test true",
    "pass2" => "@test true",
    "fail" => "@test 1 == 2",
    "error" => "error(\"artificial\")",
    "late" => "@test true\natexit(() -> ccall(:_exit, Cvoid, (Cint,), 3))",
    "empty" => "nothing",
    "kernel_hygiene" => "@test true",  # a group of GROUP_SPLITS (parallel.jl)
]

# Run test/runtests.jl on the artificial groups with the environment `env`; returns the exit code,
# the output, and `group => models` of the test files that ran (of one unit per group).
function _drv_run(env...)
    return mktempdir() do tmp
        record = joinpath(tmp, "ran")
        files = map(_DRV_GROUPS) do (name, body)
            file = joinpath(tmp, "$name.jl")
            write(file, "write(joinpath($(repr(tmp)), \"ran_$name\"), get(ENV, \"MFGPU_TEST_MODELS\", \"\"))\n$body\n")
            name => [file]
        end
        groups_file = joinpath(tmp, "groups.jl")
        write(
            groups_file,
            """
            const TEST_GROUPS = $(repr(files))
            const TEST_TIERS = Dict("fast" => ["pass", "pass2" => ["a,b", "c"]])
            """,
        )
        # Nothing of the settings of the run that runs this test.
        unset = [k => nothing for k in keys(ENV) if startswith(k, "MFGPU_")]
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $(joinpath(@__DIR__, "..", "runtests.jl"))`
        cmd = addenv(cmd, unset..., "MFGPU_TEST_GROUPS_FILE" => groups_file, "MFGPU_TEST_LOGDIR" => joinpath(tmp, "logs"), "MFGPU_TEST_FAST_COMPILE" => "0", env...)
        out = IOBuffer()
        p = run(pipeline(ignorestatus(cmd); stdin = devnull, stdout = out, stderr = out))
        ran = Dict(n => read(joinpath(tmp, "ran_$n"), String) for n in first.(_DRV_GROUPS) if isfile(joinpath(tmp, "ran_$n")))
        (; code = p.exitcode, out = String(take!(out)), ran, times = isfile(joinpath(tmp, "unit_times.toml")))
    end
end

# A parallel run of `groups` with 2 workers.
_drv_parallel(groups) = ("MFGPU_TEST_JOBS" => "2", "MFGPU_TEST_GROUPS" => groups)

const _DRV_CASES = [
    :pass => _drv_parallel("pass,kernel_hygiene"),
    :fail => _drv_parallel("pass,fail"),
    :error => _drv_parallel("pass,error"),
    :crash => _drv_parallel("exit,kill,pass,pass2"),
    :late => _drv_parallel("pass,late"),
    :empty_only => _drv_parallel("empty"),
    :some_empty => _drv_parallel("pass,empty"),
    :serial_fail => ("MFGPU_TEST_GROUPS" => "pass,fail",),
    :tier => ("MFGPU_TEST_TIER" => "fast", "MFGPU_TEST_JOBS" => "2"),
    :tier_serial => ("MFGPU_TEST_TIER" => "fast",),
    :tier_more => ("MFGPU_TEST_TIER" => "fast", "MFGPU_TEST_GROUPS" => "empty"),
    :tier_whole => ("MFGPU_TEST_TIER" => "fast", "MFGPU_TEST_GROUPS" => "pass2", "MFGPU_TEST_JOBS" => "2"),
    :tier_models => ("MFGPU_TEST_TIER" => "fast", "MFGPU_TEST_MODELS" => "x", "MFGPU_TEST_JOBS" => "2"),
    :tier_unknown => ("MFGPU_TEST_TIER" => "fats", "MFGPU_TEST_JOBS" => "2"),
]

# Every model name of the tiers must be one the tests of its group know: a misspelt name would leave
# a test out of the tier without a word. `run` and `transport` build their lists; the other groups
# write the names in their test files.
@testset "Test driver: the model names of the tiers" begin
    # The examples the run test knows; without reference/ (CI) all names of examples.toml.
    examples = first.(withenv(parity_examples, "MFGPU_TEST_MODELS" => nothing))
    isempty(examples) && append!(examples, keys(TOML.parsefile(joinpath(@__DIR__, "..", "..", "validation", "examples.toml"))["examples"]))
    known = Dict(
        "run" => [examples; collect(RUN_PARITY_TEST_MODELS); "rad_disu_confined"; "capture_saved"],
        "transport" => [first.(transport_cases()); "transport_unit"; "transport_residual"],
    )
    files = Dict(TEST_GROUPS)
    for entries in values(TEST_TIERS), entry in entries
        entry isa Pair || continue
        group, lists = entry
        models = lists isa AbstractString ? lists : join(lists, ',')
        source = join(read(joinpath(@__DIR__, "..", f), String) for f in files[group])
        for name in split(models, ',')
            ok = haskey(known, group) ? name in known[group] : occursin("\"$name\"", source)
            ok || println("Driver test: TEST_TIERS has the unknown model $name of group $group")
            @test ok
        end
    end
end

if TEST_BACKEND isa CPU
    @testset "Test driver: results, exit codes and tiers" begin
        r = Dict(asyncmap(((name, env),) -> name => _drv_run(env...), _DRV_CASES; ntasks = 4))
        # Shows the output of a run when a check of it fails.
        function check(f, name)
            ok = f(r[name])
            ok || println("Driver test, run $name (exit code $(r[name].code)):\n", r[name].out)
            @test ok
        end
        failed(x, units) = occursin(Regex("^Failed units: $units \\(logs in", "m"), x.out)

        check(x -> x.code == 0 && !occursin("Failed", x.out), :pass)
        # A split group loses no part.
        check(x -> occursin("kernel_hygiene[float32acc]", x.out) && occursin("kernel_hygiene[rest]", x.out), :pass)
        check(x -> x.code != 0 && failed(x, "fail"), :fail)
        check(x -> x.code != 0 && failed(x, "error"), :error)
        # A lost worker fails its unit; the units after it run on a new one (here both are lost).
        crashed = "Crashed: exit (worker ended with exit code 0, signal 0), kill (worker ended with exit code 0, signal 9)"
        check(x -> x.code != 0 && failed(x, "exit, kill") && occursin(crashed, x.out), :crash)
        check(x -> issetequal(keys(x.ran), ("exit", "kill", "pass", "pass2")) && !occursin("Not run", x.out), :crash)
        check(x -> x.code != 0 && occursin("after its last unit", x.out), :late)
        check(x -> x.code != 0 && occursin("Failed: no test ran", x.out), :empty_only)
        check(x -> x.code == 0 && occursin("Without any test: empty\n", x.out), :some_empty)
        check(x -> x.code != 0, :serial_fail)
        # Unit times are stored after a full run that passed only; none of these is one.
        check(x -> !x.times, :pass)

        check(x -> x.code == 0 && x.ran["pass"] == "" && x.ran["pass2"] in ("a,b", "c") && occursin("pass2[fast1]", x.out) && occursin("pass2[fast2]", x.out), :tier)
        check(x -> x.code == 0 && x.ran == Dict("pass" => "", "pass2" => "a,b,c"), :tier_serial)
        check(x -> x.code == 0 && x.ran == Dict("pass" => "", "pass2" => "a,b,c", "empty" => ""), :tier_more)
        check(x -> x.code == 0 && x.ran == Dict("pass" => "", "pass2" => ""), :tier_whole)
        check(x -> x.code == 0 && x.ran == Dict("pass" => "x", "pass2" => "x"), :tier_models)
        # The summary says that it is not the full suite.
        foreach(n -> check(x -> occursin("ot the full suite: MFGPU_TEST_TIER=fast", x.out), n), (:tier, :tier_serial))
        check(x -> x.code != 0 && isempty(x.ran) && occursin("Unknown MFGPU_TEST_TIER 'fats'", x.out), :tier_unknown)
    end
else
    @info "Skipping the runs of the test driver: CPU only"
end
