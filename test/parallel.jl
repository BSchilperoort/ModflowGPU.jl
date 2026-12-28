# Parallel test driver (T6.8, persistent workers since T9.3a):
# `MFGPU_TEST_JOBS=N julia --project=test test/runtests.jl`.
#
# Splits the selected test groups into work units and hands them to N worker processes, the
# longest first. A worker (test/worker.jl) loads the package once and runs unit after unit, so
# the code the engine compiles for a kind of model is compiled once per worker and not once per
# unit. (Giving units that share code to the same worker gained nothing more: every worker soon
# has most of it, docs/dev/test_suite.md.) Every unit has its own test set, log file, counts and
# seconds. A worker that crashes fails its unit and is replaced; one that uses too much memory
# after a unit is replaced too. The run fails unless every unit ran and passed.
#
# The driver talks to a worker over its stdin and stdout, one line per unit. That takes less
# code than Distributed (which is not in test/Project.toml and shares worker output, closures
# and exceptions, none of which are needed here) and a crash is simply the end of the stream.
#
# Needs only Base, TOML, test_groups.jl and selection.jl.
using TOML: TOML

"""
The groups that take longest are split by model or part, `group => [part => names]`: the unit
`group[part]` runs with `MFGPU_TEST_MODELS=names`, and `group[rest]` with everything else
(`!<all listed>`, see `test_model_selected` in input_files.jl). A name that matches nothing
here cannot lose a test: it then runs in `rest`.
"""
const GROUP_SPLITS = Dict(
    "run" => [
        "lgrv-gr" => "ex-gwf-lgrv-gr",
        "nwt-p02" => "ex-gwf-nwt-p02a,ex-gwf-nwt-p02b",
        "hwell-a" => "ex-gwf-hwell-a,ex-gwf-advtidal",
        "coupling_rde" => "coupling_rde",
        # T6.6: the Tier 7 examples (several models, exchanges).
        "exchanges" => "ex-gwf-lgrv-lgr,ex-gwf-spbc,ex-gwf-u1gwfgwf-s1,ex-gwf-u1gwfgwf-s2,ex-gwf-u1gwfgwf-s3,ex-gwf-u1gwfgwf-s4",
        "mixed" => "ex-gwf-bcf2ss-p01a,ex-gwf-bcf2ss-p02a,ex-gwf-bump-p01a,ex-gwf-bump-p01b,ex-gwf-bump-p01c,ex-gwf-curve-90," *
            "ex-gwf-curvilin,ex-gwf-fhb,ex-gwf-hanic,ex-gwf-hanir,ex-gwf-lgrv-gc,ex-gwf-maw-p03a,ex-gwf-maw-p03c",
    ],
    "xt3d_var" => [
        "gnc" => "gnc_disv_conv,gnc_disv_conv_newton,gnc_disv_conv_explicit,gnc_disv_dry,gnc_disv_dry_explicit,gnc_disv_dry_ats," *
            "gnc_disv_dry_ats_explicit,gnc_disv_hfb,gnc_disv_tvk",
        "newton" => "xt3dnr_cont,xt3dnr_conv,xt3dnr_conv_std,xt3d_conv_newton,xt3d_disv_conv_newton,xt3d_hfb_conv_newton",
    ],
    "multimodel" => [
        "unit" => "multimodel_unit,two_solutions,two_solutions_mxiter",
        "disu" => "disu_noverts_no,disu_noverts_left,disu_noverts_right,disu_noverts_all,disu_xt3d_all",
    ],
    "flow_field" => ["unit" => "flow_field_unit"],
    "transport" => [
        "unit" => "transport_unit,transport_residual", "reactions" => "transport_reactions", "immobile" => "transport_immobile", "high_order" => "transport_high_order",
        # T9.10: with the cases of several models.
        "exchange" => "transport_exchange,autotest-adv01_gwtgwt__adv01a_gwtgwt,autotest-adv01_gwtgwt__adv01d_gwtgwt,autotest-adv02_gwtgwt__adv02c_gwtgwt,autotest-adv03_gwtgwt__adv03_gwtgwt," *
            "autotest-ats_gwtgwt__ats01_gwtgwt,autotest-dsp01_gwtgwt__dsp01_gwtgwt,autotest-gwtgwt_oldexg__gwtgwt_oldexg,autotest-dsp06__dsp06",
        # T9.6: and the cases against mf6.
        "xt3d" => "transport_xt3d,autotest-dsp01__dsp01b,autotest-dsp02__dsp02a,autotest-dsp03__dsp03b,autotest-dsp04__dsp04b,autotest-dsp05_noadv__dsp01b_noadv," *
            "ex-gwt-mt3dms-p04a,ex-gwt-mt3dms-p04b,ex-gwt-mt3dms-p05,ex-gwt-mt3dms-p07",
        # The advection and source autotests; `rest`: the other cases.
        "sources" => "autotest-adv01__adv01a,autotest-adv01__adv01b,autotest-adv02__adv02a,autotest-adv02__adv02b,autotest-adv03__adv03a,autotest-adv03__adv03b," *
            "autotest-adv04__adv04a,autotest-adv04__adv04b,autotest-disu01__disu01a,autotest-tsp_adv_ats__gwtadvats01,autotest-tsp_adv_ats_dtadj__advdtadj0gwt," *
            "autotest-tsp_adv_ats_dtadj__advdtadj1gwt,autotest-src01__src01a,autotest-src01__srcmult,autotest-src02_ha__src02_ha,autotest-src02_ha__src02_hawd," *
            "autotest-ssm01fmi__ssm01,autotest-ssm01fmi__ssm01_gp,autotest-ssm02__ssm02,autotest-ssm03__ssm03,autotest-ssm04__ssm04,autotest-ssm05__ssm05," *
            "autotest-spc_ts__spccontinue,autotest-spc_ts__spcempty,autotest-spc_ts__spcswitch,autotest-obs01__gwt_obs01a,autotest-obs02__obs02_default," *
            "autotest-obs02__obs02_digits,autotest-dvscale__dvscale",
        # T9.14: with BUY6 (`DENSITY_CASES`).
        "density" => "autotest-henry__henry01,autotest-henry_nr__henrynr01,autotest-buy_solute_heat__gwtbuy,autotest-henry_gwtgwt__henry01-gwtgwt-ups,autotest-henry_gwtgwt__henry01-gwtgwt-cen," *
            "autotest-henry_gwtgwt__henry01-gwtgwt-tvd,autotest-henry_gwtgwt__henry01-gwtgwt-utvd,ex-gwt-henry-a,ex-gwt-henry-b,ex-gwt-saltlake,ex-gwt-rotate,test201_gwtbuy-henryCHD," *
            "test202_gwtbuy-henryCHDm,test203_gwtbuy-henryGHB,test204_gwtbuy-henryGHBm,test205_gwtbuy-henrytidal,test1200_gwtbuy-goswami,test1201_gwtbuy-elderRa60,test2001_gwtbuy-elderRa400",
    ],
    "buy" => ["variants" => "buy_variants", "unit" => "buy_unit"],
    "kernel_hygiene" => ["float32acc" => "float32acc"],
)

"""
Seconds per unit in a warm worker, for the first run on a machine; later runs use the times
measured in full runs (`UNIT_TIMES_FILE`). Units that are not listed count as `DEFAULT_SECONDS`.
"""
const UNIT_SECONDS = Dict(
    "run[nwt-p02]" => 190.0, "run[lgrv-gr]" => 190.0, "run[hwell-a]" => 160.0, "run[rest]" => 90.0, "run[mixed]" => 40.0,
    "xt3d_var[rest]" => 170.0, "xt3d_var[newton]" => 170.0, "xt3d_var[gnc]" => 55.0, "assembly" => 150.0,
    "kernel_hygiene[rest]" => 180.0, "kernel_hygiene[float32acc]" => 180.0,  # on rocm; nothing to do on the CPU
    "flow_field[rest]" => 120.0, "flow_field[unit]" => 45.0, "input_lists" => 90.0, "transport[rest]" => 200.0, "transport[sources]" => 150.0, "transport[unit]" => 150.0, "transport[reactions]" => 50.0, "transport[immobile]" => 50.0, "transport[high_order]" => 40.0, "transport[xt3d]" => 120.0, "transport[exchange]" => 150.0, "transport[density]" => 200.0, "buy[variants]" => 200.0, "buy[unit]" => 100.0,
    "tv" => 80.0, "krylov" => 60.0, "multimodel[rest]" => 60.0, "disv_disu" => 60.0, "spherical" => 50.0, "xt3d" => 45.0,
    "arraygrid" => 45.0, "bmi" => 40.0, "npf" => 60.0, "transport_input" => 40.0, "picard" => 40.0, "stepping" => 40.0, "exchange" => 35.0,
    "riv_drn_evt" => 30.0, "run[fast1]" => 150.0, "run[fast2]" => 130.0, "transport[fast]" => 110.0,
)
const DEFAULT_SECONDS = 20.0

"""
T9.9: the Julia processes that a unit of a group starts besides its worker: a run of the driver with 2 workers, or a pass in a
process of its own. These units go first, and meanwhile fewer workers are started, so that all together there are no more
than `MFGPU_TEST_JOBS` and the driver itself (from 4 jobs on). Not counted: the libmf6 oracle, which a worker calls for a few seconds.
"""
const EXTRA_PROCESSES = Dict("driver" => 3, "kernel_hygiene" => 1)
extra_processes(u, backend) = u.group == "kernel_hygiene" && backend == "cpu" ? 0 : get(EXTRA_PROCESSES, u.group, 0)

"Measured seconds per backend and unit of the full runs that passed (not committed)."
const UNIT_TIMES_FILE = joinpath(dirname(TEST_GROUPS_FILE), "unit_times.toml")

"""
Resident memory in GB above which a worker is replaced after a unit (`MFGPU_TEST_WORKER_MEMORY`):
at most 5, since a worker of a full run ends with 2 to 3.2 GB on the CPU backend (8 workers) and
3 to 4.4 GB on rocm, and less where the workers would together fill the machine (CI: 16 GB).
"""
worker_memory_limit(jobs) = parse(Float64, get(() -> string(min(5.0, 0.6 * Sys.total_memory() / 2^30 / jobs)), ENV, "MFGPU_TEST_WORKER_MEMORY"))

"""
Whether the workers compile less (`MFGPU_TEST_FAST_COMPILE`, default 1): `-O1`, and one variant
of each kernel on the CPU backend (test/worker.jl). The results are bitwise the same
(docs/dev/test_suite.md); milestone runs turn it off too.
"""
fast_compile() = get(ENV, "MFGPU_TEST_FAST_COMPILE", "1") != "0" && !milestone_run()

struct WorkUnit
    name::String
    group::String
    models::String
    seconds::Float64  # expected
end

"""
The work units for `selected` (`group => lists of models`, as `selected_units`), longest first. A
group with lists of models (of a tier) has a unit per list, `group[tier]` or `group[tier1]`, ...;
a whole group is split as in `GROUP_SPLITS`. When the user sets MFGPU_TEST_MODELS
(`user_models`), every group is one unit.
"""
function work_units(selected, tier::AbstractString, user_models::AbstractString, times::AbstractDict)
    units = WorkUnit[]
    add(name, g, m) = push!(units, WorkUnit(name, g, m, get(times, name, get(UNIT_SECONDS, name, DEFAULT_SECONDS))))
    for (g, lists) in selected
        if !isempty(user_models)
            add(g, g, String(user_models))
        elseif lists != [""]
            foreach((i, m) -> add("$g[$tier$(length(lists) > 1 ? i : "")]", g, m), eachindex(lists), lists)
        elseif haskey(GROUP_SPLITS, g)
            parts = GROUP_SPLITS[g]
            listed = join(last.(parts), ',')
            allunique(split(listed, ',')) || error("GROUP_SPLITS[\"$g\"] lists a name twice")
            foreach(((part, names),) -> add("$g[$part]", g, names), parts)
            add("$g[rest]", g, "!$listed")
        else
            add(g, g, "")
        end
    end
    return sort!(units; by = u -> -u.seconds)
end

read_unit_times() = isfile(UNIT_TIMES_FILE) ? TOML.parsefile(UNIT_TIMES_FILE) : Dict{String, Any}()

function write_unit_times(backend, times)
    all = read_unit_times()
    old = get(all, backend, times)
    # A unit is fast when its worker happened to run a similar one before (xt3d_var[gnc]: 11 or
    # 64 s), and starting a long unit last costs most: a time goes up at once and down slowly.
    all[backend] = Dict(k => max(t, round((t + get(old, k, t)) / 2; digits = 1)) for (k, t) in times)
    try
        open(io -> TOML.print(io, all; sorted = true), UNIT_TIMES_FILE, "w")
    catch err
        @warn "Could not store the unit times in $UNIT_TIMES_FILE" err
    end
    return nothing
end

"Start a worker with its own output in `log`; returns the process and a warning of the worker (or an empty string)."
function start_worker(log)
    threads = "$(Threads.nthreads(:default)),$(Threads.nthreads(:interactive))"  # as Pkg.test
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) --threads=$threads`
    fast_compile() && (cmd = `$cmd -O1`)
    cmd = addenv(`$cmd $(joinpath(@__DIR__, "runtests.jl"))`, "MFGPU_TEST_WORKER" => "1", "MFGPU_TEST_JOBS" => nothing, "MFGPU_TEST_FAST_COMPILE" => fast_compile() ? "1" : "0")
    worker = open(pipeline(cmd; stderr = log), "r+")
    line = split(readline(worker), '\t')
    return worker, line[1] == "ready" ? line[2] : ""
end

"Let `worker` end; returns how it ended when that was not normal, else an empty string."
function stop_worker(worker)
    close(worker.in)
    return success(worker) ? "" : "exit code $(worker.exitcode), signal $(worker.termsignal)"
end

"Run unit `u` on `worker`; `nothing` when the worker died, else its counts, seconds and memory."
function run_unit(worker, u::WorkUnit, log)
    try
        println(worker, join((u.group, u.models, log), '\t'))
        line = split(readline(worker), '\t')
        line[1] == "done" || return nothing
        n = parse.(Float64, line[2:end])
        return (; counts = Int.(n[1:4]), seconds = n[5], memory = n[6] / 2^30)
    catch err
        err isa Base.IOError || rethrow()
        return nothing
    end
end

"""
    run_parallel_tests(jobs) -> Bool

Run the selected test groups (`selected_units`, default all) in `jobs` worker processes
and print a combined summary; `true` when every unit ran and passed. The logs are in
`MFGPU_TEST_LOGDIR` (default a temporary directory, removed when everything passed).
"""
function run_parallel_tests(jobs::Int)
    selected = selected_units()
    models = strip(get(ENV, "MFGPU_TEST_MODELS", ""))
    backend = lowercase(get(ENV, "MFGPU_TEST_BACKEND", "cpu"))
    tier = selected_tier()
    units = work_units(selected, tier, models, get(read_unit_times(), backend, Dict{String, Any}()))
    jobs = min(jobs, length(units))
    limit = worker_memory_limit(jobs)
    logdir = get(ENV, "MFGPU_TEST_LOGDIR", "")
    keep_logs = !isempty(logdir)
    logdir = keep_logs ? abspath(mkpath(logdir)) : mktempdir(; cleanup = false)
    @info "Running $(length(units)) test units in $jobs parallel workers (logs: $logdir)"

    queue = sort(units; by = u -> -extra_processes(u, backend))  # stable: then the longest first
    used, busy, changed = 0, 0, Threads.Condition()
    # Wait until `n` more processes fit, or no unit is running that could make room.
    function reserve(n)
        lock(changed) do
            while used + n > jobs && busy > 0
                wait(changed)
            end
            used += n
            busy += 1
        end
        return nothing
    end
    release(n; unit = true) = lock(() -> (used -= n; busy -= unit; notify(changed)), changed)
    results = Dict{String, NamedTuple}()
    warnings = Set{String}()
    bad_ends = String[]  # workers that failed after their last unit
    t0 = time()
    elapsed() = "$(round(time() - t0; digits = 1)) s elapsed"

    # The tasks run on one thread and switch only while they wait for a worker.
    function serve(k)
        worker, worker_log, nstarts = nothing, "", 0
        function stop(w)
            ended = stop_worker(w)
            return isempty(ended) || push!(bad_ends, "worker $k ended with $ended after its last unit (log: $worker_log)")
        end
        while !isempty(queue)
            u = popfirst!(queue)
            extra = extra_processes(u, backend)
            reserve(extra + isnothing(worker))
            if isnothing(worker)
                nstarts += 1
                worker_log = joinpath(logdir, "worker_$k.$nstarts.log")
                worker, warning = start_worker(worker_log)
                isempty(warning) || push!(warnings, warning)
            end
            log = joinpath(logdir, replace(u.name, '[' => '_', ']' => "") * ".log")
            rm(log; force = true)
            t = time()
            r = run_unit(worker, u, log)
            crash = ""
            if isnothing(r)
                # Normally it is ending already; kill one that runs on without its output.
                timedwait(() -> process_exited(worker), 30) === :ok || kill(worker, Base.SIGKILL)
                wait(worker)
                crash = "worker ended with exit code $(worker.exitcode), signal $(worker.termsignal)"
                worker = nothing
                release(1; unit = false)
                r = (; counts = zeros(Int, 4), seconds = time() - t, memory = NaN)
            end
            release(extra)
            ok = isempty(crash) && r.counts[2] == r.counts[3] == 0
            results[u.name] = (; r..., ok, crash, worker = k, logs = isempty(crash) ? [log] : [worker_log, log])
            mark = sprint((io, m) -> printstyled(io, m; color = ok ? :green : :red, bold = true), ok ? "[ok]   " : "[FAIL] "; context = stderr)
            println(stderr, mark, rpad(u.name, 27), lpad(round(r.seconds; digits = 1), 7), " s  worker $k, $(round(r.memory; digits = 1)) GB  (", elapsed(), ")", isempty(crash) ? "" : "  CRASHED: $crash")
            flush(stderr)  # a file is buffered
            if !isnothing(worker) && r.memory > limit && !isempty(queue)
                println(stderr, "       worker $k is replaced: it uses more than $(round(limit; digits = 1)) GB")
                stop(worker)
                worker = nothing
                release(1; unit = false)
            end
        end
        isnothing(worker) || (stop(worker); release(1; unit = false))
        return nothing
    end
    @sync foreach(k -> @async(serve(k)), 1:jobs)
    wall = time() - t0

    println(stderr)
    println(stderr, "Parallel test summary ($jobs workers, wall time $(round(wall; digits = 1)) s)")
    row(name, x, c) = println(stderr, rpad(name, 27), lpad(round(x; digits = 1), 9), lpad(c[1], 8), lpad(c[2], 6), lpad(c[3], 7), lpad(c[4], 8))
    println(stderr, rpad("unit", 27), lpad("seconds", 9), lpad("pass", 8), lpad("fail", 6), lpad("error", 7), lpad("broken", 8))
    ran = sort!(collect(results); by = first)
    foreach(((name, r),) -> row(name, r.seconds, r.counts), ran)
    row("total", sum(r.seconds for (_, r) in ran), sum(r.counts for (_, r) in ran))
    isempty(milestone_note()) || printstyled(stderr, milestone_note(), '\n'; bold = true)
    isempty(selection_note()) || printstyled(stderr, "Not the full suite: ", selection_note(), '\n'; color = :yellow, bold = true)
    foreach(n -> printstyled(stderr, n, '\n'; color = :yellow), omission_notes())
    foreach(w -> printstyled(stderr, "Warning: ", w, '\n'; color = :yellow, bold = true), warnings)

    failed = [name for (name, r) in ran if !r.ok]
    for name in failed, log in filter(isfile, results[name].logs)
        println(stderr, "\n===== $name failed; end of $log =====")
        lines = readlines(log)
        foreach(l -> println(stderr, l), lines[max(1, end - 80):end])
    end
    crashed = [name for name in failed if !isempty(results[name].crash)]
    isempty(crashed) || println(stderr, "\nCrashed: ", join(("$n ($(results[n].crash))" for n in crashed), ", "))
    missed = [u.name for u in units if !haskey(results, u.name)]
    isempty(missed) || println(stderr, "\nNot run: ", join(missed, ", "))
    foreach(e -> println(stderr, "\nFailed: ", e), bad_ends)
    # E.g. a misspelt name in MFGPU_TEST_MODELS, or a group that only a GPU backend runs.
    empty_units = [name for (name, r) in ran if r.ok && iszero(sum(r.counts))]
    isempty(empty_units) || println(stderr, "\nWithout any test: ", join(empty_units, ", "))
    length(empty_units) == length(units) && println(stderr, "\nFailed: no test ran")
    passed = isempty(failed) && isempty(missed) && isempty(bad_ends) && length(empty_units) < length(units)
    passed || println(stderr, "\nFailed units: ", isempty(failed) ? "none, see above" : join(failed, ", "), " (logs in $logdir)")
    passed && !keep_logs && rm(logdir; recursive = true, force = true)
    # The times of a part of the suite are those of cold workers; a milestone run compiles more.
    if passed && isempty(selection_note()) && !milestone_run()
        write_unit_times(backend, Dict(name => round(r.seconds; digits = 1) for (name, r) in ran))
    end
    return passed
end
