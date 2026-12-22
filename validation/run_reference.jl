#!/usr/bin/env julia
# Reference runs of the in-scope MF6 examples, cases and autotests with mf6 6.8.2
# (T0.3, T9.0).
#
#     REFERENCE_DIR=/path/to/reference julia validation/run_reference.jl [options] [names...]
#
# Three sets of runs (--set):
#   examples    `examples` of validation/examples.toml (GWF), run directory
#               $REFERENCE_DIR/runs/<name>/<mode>/
#   cases       `cases` (GWT, GWE, PRT) and `test_models` of validation/examples.toml,
#               the same; a case
#               of several simulation folders runs them in order, stopping at the first
#               failure
#   autotests   the workspaces of validation/autotests.toml (made by
#               make_autotests.py), run directory
#               $REFERENCE_DIR/runs/autotest-<name>__<case>/<mode>/; no `raw` mode, the
#               run of the autotest itself is that
# For every run (or only `names...`; an autotest name selects all its cases) this
# copies the inputs and runs mf6:
#
#   raw      the example unchanged
#   tight    every IMS file patched to the tight closures of PLAN.md section 4:
#            OUTER_DVCLOSE 1e-9, INNER_DVCLOSE 1e-10, INNER_RCLOSE 1e-10,
#            OUTER_MAXIMUM >= 500, INNER_MAXIMUM >= 1000 (see patch_ims)
#   fallbacks, only run when `tight` fails:
#   tight-relative  as tight, but INNER_RCLOSE 1e-10 RELATIVE_RCLOSE: the inner
#            solve then converges on INNER_DVCLOSE alone. Needed where an absolute
#            residual of 1e-10 is below the rounding floor of the model's flows.
#   relaxed  OUTER_DVCLOSE 1e-8, INNER_DVCLOSE 1e-9, INNER_RCLOSE 1e-8 (keyword
#            kept), same iteration limits
#   for cases and autotests, when those fail too (flow and transport IMS alike):
#   relaxed-7  OUTER_DVCLOSE 1e-7, INNER_DVCLOSE 1e-8, INNER_RCLOSE 1e-7
#   relaxed-6  OUTER_DVCLOSE 1e-6, INNER_DVCLOSE 1e-7, INNER_RCLOSE 1e-6
#   For cases and autotests the fallbacks stop at the first one that works.
#   Patched modes also get PRINT_OPTION SUMMARY (if the file has no PRINT_OPTION)
#   so that mfsim.lst reports the iteration counts. summary.* names, per
#   example, the first successful mode of tight, tight-relative, relaxed as
#   `reference_mode`: the run whose heads the parity tests should use.
#
# validation/closures.toml records, per case and autotest, the tightest closure that
# worked, or why there is no reference run (written when those sets are run).
#
# Each run directory gets run.toml (status, exit code, wall time, listing checks)
# and stdout.txt; $REFERENCE_DIR/runs/summary.toml and summary.md collect them.
# Runs that already have a run.toml are skipped unless --force.
#
# Options:
#   --set a,b        examples, cases, autotests (default: all)
#   --force          rerun even if run.toml exists
#   --summary-only   run nothing: re-derive the listing checks of existing runs
#                    and rewrite run.toml and the summaries
#   --jobs N         parallel mf6 processes (default: number of CPU threads ÷ 2)
#   --modes a,b      modes to run (default: raw,tight for examples, tight for cases
#                    and autotests; the fallbacks follow a failed tight)
#   --no-relaxed     do not run the fallbacks
#   --tiers a,b      only these tiers (0-7 of the examples; GT1, PT3, ... of cases)
#   --timeout S      seconds per run before it is killed (default 3600)
#
# Environment: REFERENCE_DIR (default <repo>/reference), MF6 (default
# $REFERENCE_DIR/mf6.8.2_linux/bin/mf6). Julia stdlib only.

using TOML, Printf, Dates

const REPO = dirname(@__DIR__)
const REFERENCE_DIR = abspath(get(ENV, "REFERENCE_DIR", joinpath(REPO, "reference")))
const EXAMPLES = joinpath(REFERENCE_DIR, "mf6examples")
const RUNS = joinpath(REFERENCE_DIR, "runs")
const MF6 = get(ENV, "MF6", joinpath(REFERENCE_DIR, "mf6.8.2_linux", "bin", "mf6"))

# rclose_kw: nothing = keep the example's INNER_RCLOSE keyword, else replace it.
const CLOSURES = Dict(
    "tight" => (outer_dvclose = 1.0e-9, inner_dvclose = 1.0e-10, inner_rclose = 1.0e-10, rclose_kw = nothing),
    "tight-relative" => (outer_dvclose = 1.0e-9, inner_dvclose = 1.0e-10, inner_rclose = 1.0e-10, rclose_kw = "RELATIVE_RCLOSE"),
    "relaxed" => (outer_dvclose = 1.0e-8, inner_dvclose = 1.0e-9, inner_rclose = 1.0e-8, rclose_kw = nothing),
    "relaxed-7" => (outer_dvclose = 1.0e-7, inner_dvclose = 1.0e-8, inner_rclose = 1.0e-7, rclose_kw = nothing),
    "relaxed-6" => (outer_dvclose = 1.0e-6, inner_dvclose = 1.0e-7, inner_rclose = 1.0e-6, rclose_kw = nothing),
)
const FALLBACKS = ["tight-relative", "relaxed"]
const CASE_FALLBACKS = ["tight-relative", "relaxed", "relaxed-7", "relaxed-6"]
# preference order for the reference results of the parity tests
const REFERENCE_ORDER = ["tight", "tight-relative", "relaxed", "relaxed-7", "relaxed-6"]
const SETS = ["examples", "cases", "autotests"]
# runs without a reference whose cause was looked into
const KNOWN_FAILURES = Dict(
    "ex-gwt-adv-schemes__voronoi_square-wave_central" =>
        "the example itself is unstable: at its own closures (1e-6) mf6 finishes with adaptive " *
        "time step retries and concentrations between -2e10 and 5e9; every tighter closure down " *
        "to 1e-6 with INNER_DVCLOSE 1e-7 stops at the minimum time step",
)
# Under-relaxation added to the IMS files in every patched mode, for runs whose outer loop
# otherwise cycles. It changes the path of the iterations, not the converged solution.
# moc3d-p02: the TVD limiter stalls the outer loop below 1e-6; with Cooley it converges at
# 1e-9 (at most 42 outer iterations per step), 1.2e-8 of the largest concentration from
# the solution at 1e-6.
const UNDER_RELAXATION = Dict(
    "ex-gwt-moc3d-p02" => ["UNDER_RELAXATION" => "COOLEY", "UNDER_RELAXATION_GAMMA" => "0.5"],
)
const OUTPUT_SUFFIXES = (".bud", ".cbb", ".cbc", ".csv", ".hds", ".lst", ".trk", ".ucn")
# folders of an example that are not MF6 inputs
const NOT_INPUT = ("mt3d", "mf2005", "mp7", "gridgen")
# workspaces of the comparison runs of the autotest framework
const COMPARISON_DIRS = ("mf6", "mf6_regression", "libmf6", "mf2005", "mfnwt", "mfusg", "mp7")
const MIN_OUTER = 500
const MIN_INNER = 1000
# MF6 defaults by IMS COMPLEXITY (NumericalSolution.f90, ImsLinearSettings.f90);
# the default complexity is SIMPLE.
const DEFAULT_OUTER = Dict("SIMPLE" => 25, "MODERATE" => 50, "COMPLEX" => 100)
const DEFAULT_INNER = Dict("SIMPLE" => 50, "MODERATE" => 100, "COMPLEX" => 500)
# deprecated IMS names, replaced by the DVCLOSE keys when patching
const DEPRECATED = Dict("OUTER_HCLOSE" => "OUTER_DVCLOSE", "INNER_HCLOSE" => "INNER_DVCLOSE")

# ---------------------------------------------------------------------------
# IMS patching

fmt(x) = @sprintf("%.1e", x)

"""
    patch_ims(path, c; relaxation = []) -> Dict

Rewrite the IMS file at `path` in place with closures `c`. Keeps every other
line. OUTER_DVCLOSE (NONLINEAR block) and INNER_DVCLOSE / INNER_RCLOSE (LINEAR
block) are replaced or added; an INNER_RCLOSE keyword (STRICT, L2NORM_RCLOSE,
RELATIVE_RCLOSE) is kept, so the new value has the same meaning as the old one.
OUTER_MAXIMUM / INNER_MAXIMUM become max(existing or complexity default, 500 / 1000).
A missing OPTIONS, NONLINEAR or LINEAR block is inserted in MF6's reading
order OPTIONS, NONLINEAR, LINEAR (NumericalSolution.f90 `sln_ar` reads OPTIONS
and NONLINEAR, then ImsLinearSettings reads LINEAR; a NONLINEAR block after
LINEAR is silently ignored). `relaxation` (UNDER_RELAXATION above) is added to NONLINEAR.
Returns what was set.
"""
function patch_ims(path, c; relaxation = Pair{String, String}[])
    lines = readlines(path)
    tok(l) = split(strip(replace(l, r"[#!].*$" => "")))
    complexity = "SIMPLE"
    for l in lines
        t = tok(l)
        length(t) >= 2 && uppercase(t[1]) == "COMPLEXITY" && (complexity = uppercase(t[2]))
    end
    outer_max = DEFAULT_OUTER[complexity]
    inner_max = DEFAULT_INNER[complexity]
    rclose_kw = ""
    has_print = false
    for l in lines
        t = tok(l)
        isempty(t) && continue
        k = uppercase(t[1])
        k == "OUTER_MAXIMUM" && (outer_max = parse(Int, t[2]))
        k == "INNER_MAXIMUM" && (inner_max = parse(Int, t[2]))
        k == "INNER_RCLOSE" && length(t) >= 3 && (rclose_kw = uppercase(t[3]))
        k == "PRINT_OPTION" && (has_print = true)
    end
    c.rclose_kw === nothing || (rclose_kw = c.rclose_kw)
    set = Dict(
        "NONLINEAR" => ["OUTER_DVCLOSE" => fmt(c.outer_dvclose), "OUTER_MAXIMUM" => string(max(outer_max, MIN_OUTER)), relaxation...],
        # PRINT_OPTION SUMMARY only adds the per-step iteration counts to mfsim.lst
        "OPTIONS" => has_print ? Pair{String, String}[] : ["PRINT_OPTION" => "SUMMARY"],
        "LINEAR" => [
            "INNER_MAXIMUM" => string(max(inner_max, MIN_INNER)),
            "INNER_DVCLOSE" => fmt(c.inner_dvclose),
            "INNER_RCLOSE" => strip(fmt(c.inner_rclose) * " " * rclose_kw),
        ],
    )
    order = ("OPTIONS", "NONLINEAR", "LINEAR")
    seen_blocks = Set{String}()
    for l in lines
        t = tok(l)
        length(t) >= 2 && uppercase(t[1]) == "BEGIN" && push!(seen_blocks, uppercase(t[2]))
    end
    # blocks to add, emitted just before the first existing block that MF6 reads after them
    missing_blocks = [b for b in order if !(b in seen_blocks) && !isempty(set[b])]
    function emit_missing!(out, upto)
        while !isempty(missing_blocks) && findfirst(==(missing_blocks[1]), order) < upto
            b = popfirst!(missing_blocks)
            push!(out, "BEGIN $b")
            for (key, val) in set[b]
                push!(out, "  $key  $val")
            end
            push!(out, "END $b", "")
        end
        return out
    end
    out = String[]
    block = ""
    done = Set{String}()
    for l in lines
        t = tok(l)
        k = isempty(t) ? "" : uppercase(t[1])
        k = get(DEPRECATED, k, k)
        if k == "BEGIN"
            block = uppercase(t[2])
            i = findfirst(==(block), order)
            i === nothing || emit_missing!(out, i)
        elseif k == "END" && haskey(set, block)
            for (key, val) in set[block]
                key in done || push!(out, "  $key  $val")
            end
            block = ""
        elseif haskey(set, block)
            i = findfirst(p -> p[1] == k, set[block])
            if i !== nothing
                key, val = set[block][i]
                push!(out, "  $key  $val  # patched by run_reference.jl")
                push!(done, key)
                continue
            end
        end
        push!(out, l)
    end
    isempty(missing_blocks) || push!(out, "")
    emit_missing!(out, length(order) + 1)
    write(path, join(out, "\n") * "\n")
    return Dict(k => v for b in values(set) for (k, v) in b)
end

"IMS files named in mfsim.nam (SOLUTIONGROUP blocks)."
function ims_files(dir)
    files = String[]
    inblock = false
    for l in eachline(joinpath(dir, "mfsim.nam"))
        t = split(strip(replace(l, r"[#!].*$" => "")))
        isempty(t) && continue
        k = uppercase(t[1])
        if k == "BEGIN"
            inblock = uppercase(t[2]) == "SOLUTIONGROUP"
        elseif k == "END"
            inblock = false
        elseif inblock && k == "IMS6"
            push!(files, t[2])
        end
    end
    return files
end

# ---------------------------------------------------------------------------
# Listing checks

function check_listings(dir)
    sim = joinpath(dir, "mfsim.lst")
    r = Dict{String, Any}(
        "normal_termination" => false, "converged" => false, "nonconverged_steps" => 0,
        "max_abs_percent_discrepancy" => 0.0,
    )
    outer = inner = 0
    found = false
    isfile(sim) || return r
    txt = read(sim, String)
    r["normal_termination"] = occursin("Normal termination of simulation", txt)
    # With adaptive time stepping a step that did not converge is repeated with a shorter
    # one; only MF6's final count of failures tells whether one was left.
    ats = occursin("ATS IS OVERRIDING TIME STEPPING", txt)
    nfail = ats ? 0 : count(r"Solution Group \d+ did not converge for stress period", txt)
    m = match(r"Simulation convergence failure occurred (\d+) time", txt)
    m === nothing || (nfail = max(nfail, parse(Int, m[1])))
    for f in readdir(dir; join = true)
        endswith(f, ".lst") || continue
        t = f == sim ? txt : read(f, String)
        (f == sim || ats) || (nfail = max(nfail, count("FAILED TO MEET SOLVER CONVERGENCE CRITERIA", t)))
        for m in eachmatch(r"(\d+) CALLS TO NUMERICAL SOLUTION IN TIME STEP \d+ STRESS PERIOD \d+\s*\n\s*(\d+) TOTAL ITERATIONS", t)
            outer += parse(Int, m[1])
            inner += parse(Int, m[2])
            found = true
        end
        # percent discrepancy recomputed from the printed TOTAL IN / TOTAL OUT
        # (cumulative and rate columns), as MF6 does: 100 (in - out) / ((in + out) / 2).
        # The listing prints the totals with 4 decimals, which bounds the resolution;
        # MF6's own PERCENT DISCREPANCY line has only 0.01 % resolution.
        num = "([-+0-9.Ee]+)"
        tin = [parse.(Float64, (m[1], m[2])) for m in eachmatch(Regex("TOTAL IN =\\s*$num\\s+TOTAL IN =\\s*$num"), t)]
        tout = [parse.(Float64, (m[1], m[2])) for m in eachmatch(Regex("TOTAL OUT =\\s*$num\\s+TOTAL OUT =\\s*$num"), t)]
        for (a, b) in zip(tin, tout), j in 1:2
            s = a[j] + b[j]
            s > 0 && (r["max_abs_percent_discrepancy"] = max(r["max_abs_percent_discrepancy"], abs(200 * (a[j] - b[j]) / s)))
        end
    end
    # iteration counts are printed only with an IMS PRINT_OPTION
    if found
        r["outer_iterations"] = outer
        r["inner_iterations"] = inner
    end
    r["nonconverged_steps"] = nfail
    r["converged"] = r["normal_termination"] && nfail == 0
    # MF6 prints "ERROR REPORT:" followed by numbered messages
    i = findfirst("ERROR REPORT:", txt)
    if i !== nothing
        errs = filter(!isempty, strip.(split(txt[(last(i) + 1):end], '\n')))
        r["errors"] = first(errs, 5)
    end
    return r
end

"""
    check_closures(dir, mode) -> Dict

Closures that mf6 actually applied, parsed from the solver echo in mfsim.lst
(one entry per solution: NumericalSolution.f90 `sln_ar` format 9002 and
ImsLinear.f90 `imslinear_ar` format 02010), compared with the closures requested
for `mode`. A patch that mf6 ignores (e.g. a block in the wrong order) shows up
here. `closures_ok` is false if any applied value differs from the request or
if the echo is missing.
"""
function check_closures(dir, mode)
    sim = joinpath(dir, "mfsim.lst")
    r = Dict{String, Any}()
    isfile(sim) || return r
    txt = read(sim, String)
    num = "([-+0-9.Ee]+)"
    grab(re) = [parse(Float64, m[1]) for m in eachmatch(Regex(re), txt)]
    applied = Dict{String, Any}(
        "outer_dvclose" => grab("OUTER ITERATION CONVERGENCE CRITERION\\s+\\(DVCLOSE\\) =\\s*$num"),
        "outer_maximum" => Int.(grab("MAXIMUM NUMBER OF OUTER ITERATIONS\\s+\\(MXITER\\) =\\s*$num")),
        "inner_maximum" => Int.(grab("MAXIMUM OF (\\d+) INTERNAL ITERATIONS PER CALL")),
        "inner_dvclose" => grab("HEAD CHANGE CRITERION FOR CLOSURE\\s+=\\s*$num"),
        "inner_rclose" => grab("RESIDUAL CHANGE CRITERION FOR CLOSURE\\s+=\\s*$num"),
    )
    r["closures_applied"] = applied
    haskey(CLOSURES, mode) || return r
    c = CLOSURES[mode]
    # the echo has 6 (outer) and 5 (inner) significant digits
    close_to(a, b) = abs(a - b) <= 1.0e-4 * abs(b)
    bad = String[]
    for (key, want) in ("outer_dvclose" => c.outer_dvclose, "inner_dvclose" => c.inner_dvclose, "inner_rclose" => c.inner_rclose)
        isempty(applied[key]) && push!(bad, "$key not echoed in mfsim.lst")
        for v in applied[key]
            close_to(v, want) || push!(bad, @sprintf("%s applied %.6e, requested %.6e", key, v, want))
        end
    end
    for (key, want) in ("outer_maximum" => MIN_OUTER, "inner_maximum" => MIN_INNER)
        isempty(applied[key]) && push!(bad, "$key not echoed in mfsim.lst")
        for v in applied[key]
            v >= want || push!(bad, "$key applied $v, requested >= $want")
        end
    end
    r["closures_ok"] = isempty(bad)
    isempty(bad) || (r["closure_errors"] = bad)
    return r
end

# ---------------------------------------------------------------------------
# Run targets

"""
    RunTarget

One reference run: `name` (the directory under runs/), `set`, `tier` (as written to
run.toml), `source` directory, simulation `folders` in run order, `reverse` (make the
reversed flow files before the particle model) and `skip` (reason for no reference
run, or "").
"""
struct RunTarget
    name::String
    set::String
    tier::Any
    path::String
    source::String
    folders::Vector{String}
    ncells::Int
    reverse::Bool
    skip::String
end

function example_targets(inv)
    return [
        RunTarget(
            k, "examples", v["tier"], v["path"], joinpath(EXAMPLES, v["path"]), ["."],
            v["ncells"] * max(1, v["nstp_total"]), false, "",
        ) for (k, v) in inv["examples"]
    ]
end

function case_targets(inv)
    cases = [
        RunTarget(
            k, "cases", v["tiers"], v["path"], joinpath(EXAMPLES, v["path"]), v["folders"],
            v["ncells"] * max(1, v["nstp_total"]), "reversed_flow" in v["requires"], "",
        ) for (k, v) in get(inv, "cases", Dict())
    ]
    # the test models of MODFLOW-ORG, whose paths are relative to REFERENCE_DIR
    models = [
        RunTarget(
            k, "cases", v["tiers"], v["path"], joinpath(REFERENCE_DIR, v["path"]), v["folders"],
            v["ncells"] * max(1, v["nstp_total"]), false, "",
        ) for (k, v) in get(inv, "test_models", Dict())
    ]
    return vcat(cases, models)
end

function autotest_targets()
    f = joinpath(@__DIR__, "autotests.toml")
    isfile(f) || return RunTarget[]
    targets = RunTarget[]
    for (test, t) in TOML.parsefile(f)["autotests"]
        for (case, c) in get(t, "cases", Dict())
            skip = !isempty(get(c, "xfail", String[])) ?
                "expected failure: the autotest requires mf6 to stop with an error" :
                test == "prt_voronoi_perf" ?
                "performance benchmark whose track files are about 1 GB each; inputs only" : ""
            path = join(["autotests", test, case], "/")
            push!(
                targets, RunTarget(
                    "autotest-$(test)__$case", "autotests", t["tier"], path,
                    joinpath(REFERENCE_DIR, path), c["folders"], 0, false, skip,
                )
            )
        end
    end
    return targets
end

"Copy the inputs of `t` to `dest`."
function copy_inputs(t::RunTarget, dest)
    if t.set == "examples"
        cp(t.source, dest)
        return
    end
    mkpath(dest)
    skip = t.set == "cases" ? NOT_INPUT : COMPARISON_DIRS
    roots = [first(splitpath(f)) for f in t.folders if f != "."]
    for entry in readdir(t.source)
        src = joinpath(t.source, entry)
        if t.set == "cases" && !("." in t.folders)
            entry in roots || continue
        else
            isdir(src) && entry in skip && !(entry in roots) && continue
        end
        entry == "mfgpu_runs.json" && continue
        cp(src, joinpath(dest, entry))
    end
    return
end

"""
Write the reversed head and budget files that the FMI6 package in `folder` reads, under
the names it gives, from the files that the OC package of the flow model next to them
writes (validation/reverse_flow_files.jl). `ex-prt-mp7-p04` asks for `*_bkwd.bud` while
its flow model writes `*.cbb`, so the source names come from the OC file.
"""
function reverse_flow_files(folder)
    reversed = Dict{String, String}()
    for f in readdir(folder; join = true)
        endswith(f, ".fmi") || continue
        for m in eachmatch(r"(GWFHEAD|GWFBUDGET)\s+FILEIN\s+(\S+)"i, read(f, String))
            occursin("_bkwd", m[2]) || error("$f: $(m[2]) is not a reversed (_bkwd) file")
            reversed[uppercase(m[1])] = normpath(joinpath(folder, m[2]))
        end
    end
    length(reversed) == 2 || error("$folder: expected a reversed head and budget file")
    flow = dirname(reversed["GWFHEAD"])
    oc = join(read(f, String) for f in readdir(flow; join = true) if endswith(f, ".oc"))
    source(key) = joinpath(flow, match(Regex("$key\\s+FILEOUT\\s+(\\S+)", "i"), oc)[1])
    script = joinpath(@__DIR__, "reverse_flow_files.jl")
    files = [source("HEAD"), reversed["GWFHEAD"], source("BUDGET"), reversed["GWFBUDGET"]]
    run(`$(Base.julia_cmd()) --startup-file=no --project=$REPO $script $files`)
    return
end

# ---------------------------------------------------------------------------
# Running

"Run mf6 in `folder`; returns (exit code, timed out, wall time)."
function run_mf6(folder; timeout)
    t0 = time()
    p = run(pipeline(Cmd(`$MF6`; dir = folder); stdout = joinpath(folder, "stdout.txt"), stderr = joinpath(folder, "stderr.txt")); wait = false)
    timed_out = false
    while process_running(p)
        if time() - t0 > timeout
            kill(p)
            timed_out = true
            break
        end
        sleep(0.05)
    end
    wait(p)
    return p.exitcode, timed_out, time() - t0
end

function run_one(t::RunTarget, mode; timeout)
    name = t.name
    dest = joinpath(RUNS, name, mode)
    ispath(dest) && rm(dest; recursive = true)
    mkpath(dirname(dest))
    copy_inputs(t, dest)
    info = Dict{String, Any}(
        "name" => name, "mode" => mode, "tier" => t.tier, "path" => t.path,
        "mf6" => MF6, "started" => string(now()),
    )
    single = t.folders == ["."]
    single || (info["folder_order"] = t.folders)
    wall = 0.0
    exit_code, timed_out = 0, false
    ran = String[]
    for folder in t.folders
        dir = normpath(joinpath(dest, folder))
        if mode != "raw"
            patched = get!(() -> Dict{String, Any}(), info, "ims_patch")
            relaxation = get(UNDER_RELAXATION, name, Pair{String, String}[])
            for f in ims_files(dir)
                patched[single ? f : folder * "/" * f] = patch_ims(joinpath(dir, f), CLOSURES[mode]; relaxation)
            end
        end
        t.reverse && any(endswith(".fmi"), readdir(dir)) && reverse_flow_files(dir)
        exit_code, timed_out, s = run_mf6(dir; timeout)
        wall += s
        push!(ran, folder)
        (exit_code == 0 && !timed_out) || break
    end
    single || (info["folders_run"] = ran)
    info["wall_s"] = round(wall; digits = 3)
    info["exit_code"] = exit_code
    info["timed_out"] = timed_out
    update_listing_fields!(info, dest)
    @info @sprintf(
        "%-22s %-8s %-12s exit=%s %8.2f s outer=%s", name, mode, info["status"], exit_code,
        info["wall_s"], get(info, "outer_iterations", "-")
    )
    return info
end

"Listing and closure checks of all folders that ran, combined."
function check_run(dir, info)
    folders = get(info, "folders_run", ["."])
    r = Dict{String, Any}()
    applied = Dict{String, Any}()
    bad = String[]
    patched = false
    for folder in folders
        d = normpath(joinpath(dir, folder))
        c = check_listings(d)
        # a particle model has an EMS and no IMS closures to check
        k = isempty(ims_files(d)) ? Dict{String, Any}() : check_closures(d, info["mode"])
        for key in ("normal_termination", "converged")
            r[key] = get(r, key, true) && c[key]
        end
        r["nonconverged_steps"] = get(r, "nonconverged_steps", 0) + c["nonconverged_steps"]
        r["max_abs_percent_discrepancy"] = max(get(r, "max_abs_percent_discrepancy", 0.0), c["max_abs_percent_discrepancy"])
        for key in ("outer_iterations", "inner_iterations")
            haskey(c, key) && (r[key] = get(r, key, 0) + c[key])
        end
        haskey(c, "errors") && !haskey(r, "errors") && (r["errors"] = c["errors"])
        for (key, v) in get(k, "closures_applied", Dict())
            applied[key] = vcat(get(applied, key, similar(v, 0)), v)
        end
        if haskey(k, "closures_ok")
            patched = true
            append!(bad, get(k, "closure_errors", String[]))
        end
    end
    isempty(applied) || (r["closures_applied"] = applied)
    if patched
        r["closures_ok"] = isempty(bad)
        isempty(bad) || (r["closure_errors"] = bad)
    end
    return r
end

const LISTING_KEYS = (
    "normal_termination", "converged", "nonconverged_steps", "outer_iterations",
    "inner_iterations", "max_abs_percent_discrepancy", "errors", "status",
    "closures_applied", "closures_ok", "closure_errors",
)

"(Re)derive the listing checks and the status of a finished run; rewrite run.toml."
function update_listing_fields!(info, dest)
    foreach(k -> delete!(info, k), LISTING_KEYS)
    merge!(info, check_run(dest, info))
    # mf6 stopped on an input error before it echoed any solver setting
    no_echo = all(isempty, values(get(info, "closures_applied", Dict())))
    info["status"] = info["timed_out"] ? "timeout" :
        no_echo && !info["normal_termination"] && haskey(info, "errors") &&
        info["nonconverged_steps"] == 0 ? "error" :
        !get(info, "closures_ok", true) ? "wrong_closures" :
        (info["exit_code"] == 0 && info["converged"]) ? "ok" :
        info["normal_termination"] ? "nonconverged" :
        info["nonconverged_steps"] > 0 ? "nonconverged" : "error"
    open(io -> TOML.print(io, info; sorted = true), joinpath(dest, "run.toml"), "w")
    return info
end

function load_run(name, mode)
    f = joinpath(RUNS, name, mode, "run.toml")
    return isfile(f) ? TOML.parsefile(f) : nothing
end

function parse_args(args)
    o = Dict{String, Any}(
        "force" => false, "jobs" => max(1, Sys.CPU_THREADS ÷ 2), "modes" => nothing,
        "relaxed" => true, "tiers" => nothing, "timeout" => 3600.0, "names" => String[],
        "summary_only" => false, "sets" => SETS,
    )
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--force"
            o["force"] = true
        elseif a == "--summary-only"
            o["summary_only"] = true
        elseif a == "--no-relaxed"
            o["relaxed"] = false
        elseif a == "--set"
            o["sets"] = split(args[i += 1], ',')
            issubset(o["sets"], SETS) || error("--set takes $(join(SETS, ", "))")
        elseif a == "--jobs"
            o["jobs"] = parse(Int, args[i += 1])
        elseif a == "--modes"
            o["modes"] = split(args[i += 1], ',')
        elseif a == "--tiers"
            o["tiers"] = [something(tryparse(Int, x), String(x)) for x in split(args[i += 1], ',')]
        elseif a == "--timeout"
            o["timeout"] = parse(Float64, args[i += 1])
        elseif startswith(a, "--")
            error("unknown option $a")
        else
            push!(o["names"], a)
        end
        i += 1
    end
    return o
end

function write_summary(examples)
    rows = Dict{String, Any}[]
    for ex in examples
        r = Dict{String, Any}("name" => ex["name"], "tier" => ex["tier"])
        for mode in ("raw", REFERENCE_ORDER...)
            info = load_run(ex["name"], mode)
            info === nothing && continue
            r[mode] = Dict(
                k => info[k] for k in (
                        "status", "exit_code", "wall_s", "normal_termination", "converged",
                        "nonconverged_steps", "outer_iterations", "inner_iterations", "max_abs_percent_discrepancy",
                        "closures_ok",
                    )
                    if haskey(info, k)
            )
        end
        i = findfirst(m -> haskey(r, m) && r[m]["status"] == "ok", REFERENCE_ORDER)
        r["reference_mode"] = i === nothing ? "none" : REFERENCE_ORDER[i]
        # run directory with the reference heads, relative to REFERENCE_DIR
        i === nothing || (r["path"] = join(["runs", ex["name"], REFERENCE_ORDER[i]], "/"))
        push!(rows, r)
    end
    open(joinpath(RUNS, "summary.toml"), "w") do io
        println(io, "# Written by validation/run_reference.jl on $(now())")
        TOML.print(io, Dict("mf6" => MF6, "runs" => rows); sorted = true)
    end
    cell(r, m) = haskey(r, m) ?
        @sprintf("%s (%.1f s, %s outer)", r[m]["status"], r[m]["wall_s"], get(r[m], "outer_iterations", "-")) : "-"
    open(joinpath(RUNS, "summary.md"), "w") do io
        println(io, "# mf6 reference runs\n\nmf6: `$MF6`, written $(now())\n")
        println(io, "| Example | Tier | raw | tight | tight-relative | relaxed | reference |")
        println(io, "| --- | --- | --- | --- | --- | --- | --- |")
        for r in rows
            println(
                io, "| ", r["name"], " | ", r["tier"], " | ", cell(r, "raw"), " | ", cell(r, "tight"), " | ",
                cell(r, "tight-relative"), " | ", cell(r, "relaxed"), " | ", r["reference_mode"], " |"
            )
        end
    end
    return rows
end

"Why the run `t` has no reference result, from its last run."
function failure_reason(t::RunTarget)
    isempty(t.skip) || return t.skip
    haskey(KNOWN_FAILURES, t.name) && return KNOWN_FAILURES[t.name]
    for mode in reverse(REFERENCE_ORDER)
        info = load_run(t.name, mode)
        info === nothing && continue
        msg = join(get(info, "errors", String[]), " ")
        folder = last(get(info, "folders_run", ["."]))
        return "no converged run down to $mode: $(info["status"])" *
            (folder == "." ? "" : " in $folder") * (isempty(msg) ? "" : ": " * msg)
    end
    return "not run"
end

reference_mode(name) = findfirst(m -> (i = load_run(name, m)) !== nothing && i["status"] == "ok", REFERENCE_ORDER)

"""
Write validation/closures.toml: the reference mode and closures of every case and
autotest, or the reason why there is no reference run.
"""
function write_closures(targets; file = joinpath(@__DIR__, "closures.toml"))
    out = Dict{String, Any}("cases" => Dict{String, Any}(), "autotests" => Dict{String, Any}())
    for t in targets
        i = reference_mode(t.name)
        r = Dict{String, Any}()
        if i === nothing || !isempty(t.skip)
            r["reference_mode"] = "none"
            r["reason"] = failure_reason(t)
        else
            mode = REFERENCE_ORDER[i]
            c = CLOSURES[mode]
            r["reference_mode"] = mode
            r["path"] = join(["runs", t.name, mode], "/")
            r["outer_dvclose"] = c.outer_dvclose
            r["inner_dvclose"] = c.inner_dvclose
            r["inner_rclose"] = c.inner_rclose
            c.rclose_kw === nothing || (r["rclose_option"] = c.rclose_kw)
        end
        if t.set == "cases"
            out["cases"][t.name] = r
        else
            test, case = split(chopprefix(t.name, "autotest-"), "__"; limit = 2)
            get!(() -> Dict{String, Any}(), out["autotests"], test)[case] = r
        end
    end
    open(file, "w") do io
        println(io, "# Reference runs of the cases and autotests of phases 9-11. GENERATED by")
        println(io, "# validation/run_reference.jl; do not edit by hand. Paths are relative to")
        println(io, "# \$REFERENCE_DIR.")
        TOML.print(io, out; sorted = true)
    end
    return out
end

"Summary of the cases and autotests in runs/summary-cases.md."
function write_case_summary(targets)
    open(joinpath(RUNS, "summary-cases.md"), "w") do io
        println(io, "# mf6 reference runs of cases and autotests\n\nmf6: `$MF6`, written $(now())\n")
        println(io, "| Run | Tier | reference | wall (s) | max. discrepancy (%) |")
        println(io, "| --- | --- | --- | --- | --- |")
        for t in sort(targets; by = t -> (t.set, t.name))
            i = reference_mode(t.name)
            info = i === nothing ? nothing : load_run(t.name, REFERENCE_ORDER[i])
            println(
                io, "| ", t.name, " | ", t.tier isa Vector ? join(t.tier, ", ") : t.tier, " | ",
                info === nothing ? failure_reason(t) : info["mode"], " | ",
                info === nothing ? "-" : @sprintf("%.1f", info["wall_s"]), " | ",
                info === nothing ? "-" : @sprintf("%.2e", info["max_abs_percent_discrepancy"]), " |"
            )
        end
    end
    return
end

"""
Delete the listing files over 50 MB of a successful run of a case or autotest (some
grow to 800 MB). Their checks are already in run.toml, which records the names in
`pruned_listings`; `--summary-only` then keeps those checks.
"""
function prune_listings!(info, dest)
    info["status"] == "ok" || return info
    gone = String[]
    for (root, _, files) in walkdir(dest), f in files
        path = joinpath(root, f)
        endswith(f, ".lst") && filesize(path) > 50_000_000 || continue
        push!(gone, relpath(path, dest))
        rm(path)
    end
    isempty(gone) && return info
    info["pruned_listings"] = sort!(vcat(get(info, "pruned_listings", String[]), gone))
    open(io -> TOML.print(io, info; sorted = true), joinpath(dest, "run.toml"), "w")
    return info
end

"""
Delete the large output files of the attempts of a case that did not work (their
run.toml and small files stay): nothing reads them, and they can be several GB.
"""
function prune_failed(name)
    for mode in REFERENCE_ORDER
        info = load_run(name, mode)
        (info === nothing || info["status"] == "ok") && continue
        for (root, _, files) in walkdir(joinpath(RUNS, name, mode)), f in files
            path = joinpath(root, f)
            any(s -> endswith(f, s), OUTPUT_SUFFIXES) && filesize(path) > 5_000_000 && rm(path)
        end
    end
    return
end

function run_target(t::RunTarget, o, sem)
    isempty(t.skip) || return
    # `raw` runs of cases are only made on request (--modes raw): they double the disk use
    modes = something(o["modes"], t.set == "examples" ? ["raw", "tight"] : ["tight"])
    for mode in modes
        t.set == "autotests" && mode == "raw" && continue
        prev = load_run(t.name, mode)
        info = prev !== nothing && !o["force"] ? prev :
            Base.acquire(() -> run_one(t, mode; timeout = o["timeout"]), sem)
        examples = t.set == "examples"
        examples || prune_listings!(info, joinpath(RUNS, t.name, mode))
        # a case that stops with an input error does so at every closure
        mode == "tight" && info["status"] != "ok" && o["relaxed"] &&
            (examples || info["status"] != "error") || continue
        for fb in (examples ? FALLBACKS : CASE_FALLBACKS)
            prev = load_run(t.name, fb)
            r = prev !== nothing && !o["force"] ? prev :
                Base.acquire(() -> run_one(t, fb; timeout = o["timeout"]), sem)
            examples || prune_listings!(r, joinpath(RUNS, t.name, fb))
            !examples && r["status"] == "ok" && break
        end
        examples || prune_failed(t.name)
    end
    return
end

function main(args)
    o = parse_args(args)
    isfile(MF6) || error("mf6 not found at $MF6; run validation/fetch_reference.sh or set MF6")
    inv = TOML.parsefile(joinpath(@__DIR__, "examples.toml"))
    all_targets = Dict(
        "examples" => example_targets(inv), "cases" => case_targets(inv), "autotests" => autotest_targets(),
    )
    # the empty init makes a new array: `filter!` below must not change `all_targets`
    targets = reduce(vcat, (all_targets[s] for s in o["sets"]); init = RunTarget[])
    if !isempty(o["names"])
        filter!(targets) do t
            t.name in o["names"] || any(n -> startswith(t.name, "autotest-$(n)__"), o["names"])
        end
    end
    o["tiers"] === nothing || filter!(t -> !isempty(intersect(vcat(t.tier), o["tiers"])), targets)
    isempty(targets) && error("no runs selected")
    # largest first so the long runs start early
    sort!(targets; by = t -> (-t.ncells, t.name))
    if o["summary_only"]
        # no mf6 runs: re-derive the listing checks of the existing runs
        for t in targets, mode in ("raw", REFERENCE_ORDER...)
            info = load_run(t.name, mode)
            info === nothing || haskey(info, "pruned_listings") ||
                update_listing_fields!(info, joinpath(RUNS, t.name, mode))
        end
    else
        sem = Base.Semaphore(o["jobs"])
        @sync for t in targets
            @async run_target(t, o, sem)
        end
    end
    rows = nothing
    if "examples" in o["sets"]
        all_ex = [merge(Dict("name" => k), v) for (k, v) in inv["examples"]]
        sort!(all_ex; by = e -> (e["tier"], e["name"]))
        rows = write_summary(all_ex)
        println(read(joinpath(RUNS, "summary.md"), String))
    end
    if any(!=("examples"), o["sets"])
        others = vcat(all_targets["cases"], all_targets["autotests"])
        sort!(others; by = t -> t.name)
        write_closures(others)
        write_case_summary(others)
    end
    return rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
