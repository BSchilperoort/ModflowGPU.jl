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
            const HOST_GROUPS = ["pass"]
            const PARTLY_HOST_GROUPS = String[]
            const LARGE_RUN_MODELS = String[]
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
    # T9.3c: a host-only group on a GPU backend, not named and named. Serial: a worker of a GPU
    # backend needs its package, which these groups do not load.
    :host_left_out => ("MFGPU_TEST_BACKEND" => "rocm", "MFGPU_TEST_TIER" => "fast"),
    :host_named => ("MFGPU_TEST_BACKEND" => "rocm", "MFGPU_TEST_GROUPS" => "pass,pass2"),
    :milestone => ("MFGPU_TEST_TIER" => "milestone", "MFGPU_TEST_GROUPS" => "pass", "MFGPU_TEST_JOBS" => "2"),
    :milestone_serial => ("MFGPU_TEST_TIER" => "milestone", "MFGPU_TEST_GROUPS" => "pass", "MFGPU_TEST_BACKEND" => "rocm"),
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
        "transport" => [first.(transport_cases()); "transport_unit"; "transport_reactions"; "transport_immobile"; "transport_high_order"; "transport_xt3d"; "transport_exchange"; "transport_residual"],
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

# T9.3c: what a run leaves out on its own, and that `milestone` leaves out nothing.
function _drv_selection(f, env...)
    names = ["MFGPU_TEST_" * n for n in ("BACKEND", "TIER", "GROUPS", "MODELS", "SYNTHETIC", "HWELL", "LGRV_GR")]
    # One pair per name: `withenv` does not restore a name that it gets twice.
    pairs = Dict{String, Union{String, Nothing}}(n => nothing for n in names)
    foreach(((k, v),) -> pairs[k] = v, env)
    return withenv(f, pairs...)
end

if TEST_BACKEND isa CPU
    @testset "Test driver: what GPU, normal and milestone runs select" begin
        all_groups = first.(TEST_GROUPS)
        @test issubset(HOST_GROUPS, all_groups) && issubset(PARTLY_HOST_GROUPS, all_groups)
        # A host-only group that began to use the device would never run on it.
        files = Dict(TEST_GROUPS)
        # `driver` (this file) names the backend only to run on the CPU backend alone.
        device = r"TEST_BACKEND|select_backend|to_test_device|\bflux_residual|_run_parity|_single_budget_replay|run_transport_case|_kernel!|KernelAbstractions\.(zeros|ones|allocate)|\b(run_simulation|initialize|ModflowGPU\.run)\("
        for group in setdiff(HOST_GROUPS, ["driver"]), file in files[group]
            @test !occursin(device, read(joinpath(@__DIR__, "..", file), String))
        end
        units() = first.(selected_units())
        _drv_selection() do
            @test units() == all_groups
            @test !any(startswith("Left out on"), omission_notes())
            @test any(startswith("Left out the :single and :mixed runs of input_lists"), omission_notes())
            @test isempty(milestone_note()) && isempty(selection_note())
            @test any(startswith("Left out the :double runs of $(join(LARGE_RUN_MODELS, ", "))"), omission_notes())
        end
        _drv_selection("MFGPU_TEST_BACKEND" => "rocm") do
            @test units() == setdiff(all_groups, HOST_GROUPS)
            @test host_tests_selected("npf") == false && length(omission_notes()) == 2
        end
        _drv_selection("MFGPU_TEST_BACKEND" => "rocm", "MFGPU_TEST_GROUPS" => "api,input_lists") do
            @test units() == ["api", "input_lists"] && host_tests_selected("input_lists") && isempty(omission_notes())
        end
        _drv_selection("MFGPU_TEST_BACKEND" => "rocm", "MFGPU_TEST_TIER" => "milestone") do
            @test units() == all_groups && all(host_tests_selected, all_groups)
            @test milestone_run() && isempty(omission_notes()) && isempty(selection_note()) && !isempty(milestone_note())
        end
        _drv_selection("MFGPU_TEST_TIER" => "milestone", "MFGPU_TEST_HWELL" => "0") do
            @test isempty(omission_notes()) && selection_note() == "MFGPU_TEST_HWELL=0"
        end
    end

    @testset "Test driver: results, exit codes and tiers" begin
        # One at a time: each is up to 3 processes (`EXTRA_PROCESSES`).
        r = Dict(name => _drv_run(env...) for (name, env) in _DRV_CASES)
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
        check(x -> x.code == 0 && collect(keys(x.ran)) == ["pass2"] && occursin("Left out on rocm, as they never use the device: pass (", x.out), :host_left_out)
        check(x -> x.code == 0 && issetequal(keys(x.ran), ("pass", "pass2")) && !occursin("Left out", x.out), :host_named)
        foreach(n -> check(x -> x.code == 0 && occursin("Milestone run", x.out) && occursin("ot the full suite: MFGPU_TEST_GROUPS=pass", x.out), n), (:milestone, :milestone_serial))
        check(x -> !occursin("Milestone run", x.out), :pass)
    end
else
    @info "Skipping the runs of the test driver: CPU only"
end
