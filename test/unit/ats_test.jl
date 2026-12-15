# ATS6, adaptive time stepping (T6.16; src/timing.jl `TdisClock`, the retry of a failed step
# in src/stepping.jl `do_time_step`):
#
# 1. Input: the ATS6 file into `TdisSpec.ats`, MF6's input checks (`ats_check_timing`), the
#    IMS option ATS_OUTER_MAXIMUM_FRACTION, write_simulation round trip.
# 2. `TdisClock`: periods without ATS give the steps of `time_steps` bitwise; the ATS rules
#    (DT0, DTMIN/DTMAX, the end of a period, `sln_dt`, `ats_reset_delt`, MF6's
#    `endofsimulation` after a retry) on a hand-computed sequence.
# 3. Run parity against mf6 (run at test time) in `:single` and `:double`, with the same
#    step sequence (head and budget files, number of retries): test/models/ats/ats01 to
#    ats03 (autotests test_gwf_ats01.py to ats03.py) and ats04 (periods with and without
#    ATS, OC FREQUENCY/STEPS/FIRST/LAST). ats03 in `:single` as `ats03_f32`, with closures
#    above the Float32 floor (see below).
# 4. A retried step equals the same step taken directly with the shorter length (heads,
#    old heads and time series restored at the start of the step), bitwise.
# 5. Stepping API and BMI with ATS: `get_time_step`, `prepare_time_step`, `do_time_step`
#    (retry), the fine-grained calls (no retry), `get_end_time`, `BMI.update_until`.
using ModflowGPU: load_simulation, TdisClock, tdis_set_counters!, tdis_set_timestep!, sln_dt!, ats_reset_delt!,
    has_next_step, current_step, peek_step, time_steps, write_simulation, spec_identical, AtsSpec, TdisSpec, MF6InputError
const ATS_BMI = ModflowGPU.BMI  # BasicModelInterface, through the package

const ATS_MF6 = get(ENV, "MF6", joinpath(REFERENCE_DIR, "mf6.8.2_linux", "bin", "mf6"))
const ATS_MODELS = joinpath(@__DIR__, "..", "models", "ats")

# A copy of the simulation `src` (inputs only) in `dst` with `edit(name, text)` applied.
function _ats_variant(src, dst; edit = (f, t) -> t)
    mkpath(dst)
    for f in readdir(src)
        any(e -> endswith(f, e), (".hds", ".cbc", ".lst", ".grb", ".csv", ".out")) && continue
        write(joinpath(dst, f), edit(f, read(joinpath(src, f), String)))
    end
    chmod(dst, 0o755; recursive = true)
    return dst
end

# ats03 in `:single`: the autotest's closure (OUTER_DVCLOSE 1.5e-6, 15 outer iterations)
# decides the retries by less than the Float32 closure floor (eps32·max|h'| ≈ 6e-6 m with
# the heads of the 100-day try: MF6's last change there is 4.8e-6 m). With 3e-5 m and 13
# outer iterations MF6 retries twice (100, 20, then 4 days) by a clear margin.
_ats03_f32(f, t) = endswith(f, ".ims") ?
    replace(t, "OUTER_DVCLOSE  1.5e-6" => "OUTER_DVCLOSE  3.0e-5", "INNER_DVCLOSE  1.5e-6" => "INNER_DVCLOSE  3.0e-5", "OUTER_MAXIMUM  15" => "OUTER_MAXIMUM  13") : t

# ats02 with retries (review of T6.16): OUTER_MAXIMUM 12, DT0 10 in period 1 and a period 2
# of 0.5 days: period 2 fails twice (0.5, then 0.1 days) with cells that rewet in the failed
# tries (IBOUND is not restored; their conversions are in the listing, as MF6 writes them),
# and the first try reached the end of the simulation, so the run ends after the retry.
_ats02_retry(f, t) = endswith(f, ".ims") ? replace(t, "OUTER_MAXIMUM  50" => "OUTER_MAXIMUM  12") :
    endswith(f, ".ats") ? replace(t, r"^  1  1.0  1.0e-5  2.0"m => "  1  10.0  1.0e-5  10.0") :
    endswith(f, ".tdis") ? replace(t, r"10.0  1  1.0\nEND"i => "0.5  1  1.0\nEND") : t

# ats02 without REWET (cells that dry cannot rewet), review of T6.16: cells that go dry in a
# failed try keep the head of the start of the step in MF6 for the rest of the run (the
# retry restores `x`, IBOUND stays 0; `keephead`). With OUTER_MAXIMUM 25, DT0 2, DTMAX 4
# and DTFAILADJ 2 the first period retries once (cells 1 and 2 dried in the failed try keep
# 90 m) and cell 3 dries later in a converged step (HDRY). `:double` only: in `:single` the
# Float32 outer iterations take another step sequence (differences.md).
_ats02_norewet(f, t) = endswith(f, ".npf") ? replace(t, r"  REWET.*\n" => "", r"  wetdry\n    CONSTANT  -0.001\n" => "") : t
_ats02_dry(f, t) = endswith(f, ".ims") ? replace(t, "OUTER_MAXIMUM  50" => "OUTER_MAXIMUM  25") :
    endswith(f, ".ats") ? replace(t, "  1  1.0  1.0e-5  2.0  2.0  5.0" => "  1  2.0  1.0e-5  4.0  2.0  2.0", "  2  1.0  1.0e-5  2.0  2.0  5.0" => "  2  1.0  1.0e-5  2.0  2.0  2.0") :
    _ats02_norewet(f, t)
# The reviewer's case: OUTER_MAXIMUM 11, DT0 10 and DTMAX 10: MF6 retries 8 times, then the
# step fails and the run stops; cells 1 to 3 (dried in the failed tries) have 90 m.
_ats02_fail(f, t) = endswith(f, ".ims") ? replace(t, "OUTER_MAXIMUM  50" => "OUTER_MAXIMUM  11") :
    endswith(f, ".ats") ? replace(t, "  1  1.0  1.0e-5  2.0" => "  1  10.0  1.0e-5  10.0") : _ats02_norewet(f, t)

_ats_error(f) = try
    f()
    nothing
catch e
    e
end

# The steps of a `TdisClock` without solutions (no step submitted).
function _clock_steps(tdis::TdisSpec)
    c = TdisClock(tdis)
    out = ModflowGPU.TimeStep[]
    while has_next_step(c)
        tdis_set_counters!(c)
        push!(out, tdis_set_timestep!(c))
    end
    return out
end

@testset "ATS6: input" begin
    dir = joinpath(ATS_MODELS, "ats01")
    sim = @test_logs (:warn, r"IPERATS greater than NPER.  Found 8 for ATS PERIODDATA record 2") match_mode = :any load_simulation(dir)
    a = sim.tdis.ats
    @test a isa AtsSpec && sim.tdis.ats_file == "gwf_ats01a.ats"
    @test a.iperats == [1, 8] && a.dt0 == [5.0, 5.0] && a.dtmin == [1.001e-5, 1.001e-5] && a.dtmax == [10.0, 10.0]
    @test a.dtadj == [2.0, 2.0] && a.dtfailadj == [5.0, 5.0]
    @test ModflowGPU.ats_periods(a, 1) == [1]
    @test_throws ArgumentError time_steps(sim.tdis)
    ims = only(only(load_simulation(joinpath(ATS_MODELS, "ats04")).solution_groups).solutions)
    @test ims.ats_outer_maximum_fraction == 0.25
    mktempdir() do tmp
        d = _ats_variant(dir, joinpath(tmp, "a"))
        f = joinpath(d, "gwf_ats01a.ats")
        txt = read(f, String)
        msg(t) = (write(f, t); e = input_error_of(() -> load_simulation(d)); e isa MF6InputError ? e.msg : "")
        rec = "1  5.0  1.001e-5  10.0  2.0  5.0"
        # ats.f90 `ats_check_timing`, numbers as G15.7 (messages of mf6 6.8.2).
        e = msg(replace(txt, rec => "1  -5.0  0.0  -1.0  0.5  0.9"))
        @test e == join(
            [
                "DT0 must be >= zero.  Found   -5.000000     for ATS PERIODDATA record 1",
                "DTMIN must be > zero.  Found    0.000000     for ATS PERIODDATA record 1",
                "DTMAX must be > zero.  Found   -1.000000     for ATS PERIODDATA record 1",
                "DTMIN must be < dtmax.  Found    0.000000      -1.000000     for ATS PERIODDATA record 1",
                "DTADJ must be 0 or >= 1.0.  Found   0.5000000     for ATS PERIODDATA record 1",
                "DTFAILADJ must be 0 or >= 1.0.  Found   0.9000000     for ATS PERIODDATA record 1",
            ], "\n",
        )
        @test occursin("DTMIN must be < dtmax.  Found   0.1001000E-03  0.1000000E-04 for", msg(replace(txt, rec => "1  5.0  1.001e-4  1.0e-5  2.0  5.0")))
        @test startswith(msg(replace(txt, "MAXATS  2" => "MAXATS  1")), "LOOKING FOR 'END PERIODDATA'.  FOUND: '8  5.0  1.001e-5  10.0  2.0  5.0'.")
        @test startswith(msg(replace(txt, "MAXATS  2" => "")), "LOOKING FOR 'END PERIODDATA'.  FOUND: '1  5.0  1.001e-5  10.0  2.0  5.0'.")
        @test msg(replace(txt, "MAXATS  2" => "MAXATS  3")) == "Unexpected end of file reached."
        @test msg(replace(txt, r"BEGIN perioddata.*"s => "")) == "Required block \"PERIODDATA\" not found.  Found end of file instead."
        @test startswith(msg(replace(txt, r"BEGIN dimensions.*?END dimensions"s => "")), "Error: Required block \"DIMENSIONS\" not found. Found block \"PERIODDATA\" instead.")
        @test startswith(msg(replace(txt, "BEGIN dimensions" => "BEGIN options\n  PRINT_INPUT\nEND options\n\nBEGIN dimensions")), "Unknown ATS option: PRINT_INPUT")
        @test startswith(msg(replace(txt, "MAXATS  2" => "MAXATS  2\n  FOO 3")), "Unknown ATS dimension: FOO")
        e = msg(replace(txt, "MAXATS  2" => "MAXATS  3", "END perioddata" => "  0  5.0  1.001e-5  10.0  2.0  5.0\nEND perioddata"))
        @test e == "IPERATS must be greater than zero.  Found 0 for ATS PERIODDATA record 3"
        # IMS ATS_OUTER_MAXIMUM_FRACTION between 0 and 0.5 (`sln_read_options`).
        write(f, txt)
        fi = joinpath(d, "gwf_ats01a_gwf.ims")
        write(fi, replace(read(fi, String), "PRINT_OPTION  summary" => "PRINT_OPTION  summary\n  ATS_OUTER_MAXIMUM_FRACTION  0.6"))
        @test startswith(input_error_of(() -> load_simulation(d)).msg, "Value for ATS_OUTER_MAXIMUM_FRAC must be between 0 and 0.5.  Found .6000000000000000")
    end
    # write_simulation round trip (TDIS with its ATS6 file).
    for name in ("ats01", "ats02", "ats03", "ats04")
        s = load_simulation(joinpath(ATS_MODELS, name))
        mktempdir() do tmp
            write_simulation(tmp, s)
            @test isfile(joinpath(tmp, s.tdis.ats_file))
            @test spec_identical(s, load_simulation(tmp); ignore = (:simdir, :given, :file))
        end
    end
end

@testset "ATS6: TdisClock" begin
    # Without ATS the clock gives the steps of `time_steps`, bitwise.
    for tdis in (
            ModflowGPU.build_tdis(; perlen = [1.0, 300.0, 200.0, 500.0], nstp = [1, 5, 4, 7], tsmult = [1.0, 1.0, 1.5, 1.2]),
            ModflowGPU.build_tdis(; perlen = [0.1, 1.0e5], nstp = [3, 13], tsmult = [1.0, 1.1]),
            load_simulation(joinpath(@__DIR__, "..", "models", "ts_tas")).tdis,
        )
        @test _clock_steps(tdis) == time_steps(tdis)
        c = TdisClock(tdis)
        @test c.totalsimtime == sum(tdis.perlen)
    end
    # The ATS rules on a hand-computed sequence: period 1 adaptive (DT0 3, DTMIN 0.5, DTMAX
    # 4, DTADJ 2, DTFAILADJ 4), period 2 three TDIS steps, period 3 adaptive with DT0 0
    # (DTMIN 0.2).
    ats = AtsSpec(; iperats = Int32[1, 3], dt0 = [3.0, 0.0], dtmin = [0.5, 0.2], dtmax = [4.0, 4.0], dtadj = [2.0, 2.0], dtfailadj = [4.0, 4.0])
    tdis = TdisSpec(; perlen = [10.0, 3.0, 2.0], nstp = Int32[1, 3, 1], tsmult = [1.0, 1.0, 1.0], ats_file = "x.ats", ats)
    c = TdisClock(tdis)
    step!(iouttot) = (tdis_set_counters!(c); sln_dt!(c, iouttot, 10, 1 / 3); tdis_set_timestep!(c))
    s = step!(0)                    # DT0
    @test (s.kper, s.kstp, s.delt, s.totim, s.endofperiod) == (1, 1, 3.0, 3.0, false)
    s = step!(1)                    # 1 < int(10/3): 3·2 = 6, limited to DTMAX
    @test (s.kstp, s.delt, s.totim) == (2, 4.0, 7.0)
    s = step!(7)                    # 7 > int(10 − 10/3): 4/2
    @test (s.kstp, s.delt, s.totim, s.endofperiod) == (3, 2.0, 9.0, false)
    @test ats_reset_delt!(c)        # failed: 2/4 = 0.5 ≥ DTMIN
    @test (c.kstp, c.delt, c.totim, c.pertim, c.totimc) == (3, 0.5, 7.5, 7.5, 7.0)
    @test !ats_reset_delt!(c)       # 0.125 < DTMIN: no retry, nothing changed
    @test c.delt == 0.5
    s = step!(5)                    # 5: no change (0.5); then 1.5 are left > DTMIN
    @test (s.kstp, s.delt, s.totim) == (4, 0.5, 8.0)
    s = step!(1)                    # 1.0: 9.0 + DTMIN > 10 is false
    @test (s.kstp, s.delt, s.totim, s.endofperiod) == (5, 1.0, 9.0, false)
    s = step!(1)                    # 2.0 would pass 10 − DTMIN: the rest of the period
    @test (s.kstp, s.delt, s.totim, s.pertim, s.endofperiod) == (6, 1.0, 10.0, 10.0, true)
    for k in 1:3                    # period 2: TDIS steps, nothing submitted
        s = step!(1)
        @test (s.kper, s.kstp, s.delt) == (2, k, 1.0)
    end
    @test peek_step(c).delt == 1.0 && c.kper == 2   # DT0 0: the last step; `peek` changes nothing
    s = step!(1)                    # period 3, DT0 0: the last step, not the submitted 2.0
    @test (s.kper, s.kstp, s.delt, s.totim, s.endofperiod) == (3, 1, 1.0, 14.0, false)
    s = step!(1)                    # 2.0 would pass the end: the remaining 1.0
    @test (s.kstp, s.delt, s.totim, s.endofperiod, c.endofsimulation) == (2, 1.0, 15.0, true, true)
    @test !has_next_step(c)
    # MF6 (`tdis_delt_reset`): a retry of a step that reached the end of the simulation
    # keeps `endofsimulation` (the run ends after it) and does not set PERTIM to PERLEN.
    @test ats_reset_delt!(c)
    @test (c.delt, c.totim, c.pertim, c.endofperiod, c.endofsimulation) == (0.25, 14.25, 1.25, false, true)
    @test has_next_step(c)          # the stepping API may still go on (as libmf6)
end

@testset "ATS6: run parity against mf6" begin
    cases = [
        ("ats01", "ats01", (f, t) -> t, TEST_PRESETS),
        ("ats02", "ats02", (f, t) -> t, TEST_PRESETS),
        ("ats02_retry", "ats02", _ats02_retry, TEST_PRESETS),
        ("ats02_dry", "ats02", _ats02_dry, (:double,)),
        ("ats03", "ats03", (f, t) -> t, (:double,)),
        ("ats03_f32", "ats03", _ats03_f32, TEST_PRESETS),
        ("ats04", "ats04", (f, t) -> t, TEST_PRESETS),
    ]
    for (name, src, edit, presets) in cases
        if !test_model_selected(name)
        elseif !isfile(ATS_MF6)
            @info "Skipping $name: mf6 not found at $ATS_MF6"
        else
            mktempdir() do tmp
                dir = _ats_variant(joinpath(ATS_MODELS, src), joinpath(tmp, name); edit)
                out = read(Cmd(`$ATS_MF6`; dir), String)
                @test occursin("Normal termination", out)
                lst = read(joinpath(dir, "mfsim.lst"), String)
                retries = [parse(Float64, m[1]) for m in eachmatch(r"will be retried using time step of\s+(\S+)", lst)]
                ats = load_simulation(dir).tdis.ats
                ats_div = Dict(Int(k) => ats.dtfailadj[findlast(==(k), ats.iperats)] for k in ats.iperats)
                onrun = (r, p) -> begin
                    # The same retries (the shorter steps; the head and budget files check
                    # the steps taken).
                    @test length(r.retried) == length(retries)
                    @test all(r -> !r.outer.converged, r.retried)
                    @test [x.step.delt / ats_div[x.step.kper] for x in r.retried] ≈ retries rtol = 1.0e-6
                    @info "ATS6 $name, :$(p.preset): $(length(r.steps)) steps, $(length(r.retried)) retries (MF6 $(length(retries)): $retries)"
                    name == "ats02_dry" && @test findall(r.model.keephead) == [1, 2] && r.heads[1:3] == [90.0, 90.0, ModflowGPU.HDRY]
                end
                @testset "$name" begin
                    _run_parity(name, dir; presets, onrun)
                end
            end
        end
    end
end

# A run that fails after its retries (MF6: "Premature termination"), with cells dried in the
# failed tries: the head file and the observations of the steps written agree with MF6's.
@testset "ATS6: cells dried in failed tries, run ending in a failed step" begin
    if !isfile(ATS_MF6)
        @info "Skipping the ATS6 failed-run case: mf6 not found at $ATS_MF6"
    else
        mktempdir() do tmp
            d = _ats_variant(joinpath(ATS_MODELS, "ats02"), joinpath(tmp, "ats02_fail"); edit = _ats02_fail)
            out = read(Cmd(`$ATS_MF6`; dir = d, ignorestatus = true), String)
            @test occursin("Premature termination", out)
            @test count("will be retried", read(joinpath(d, "mfsim.lst"), String)) == 8
            for_each_precision(; presets = (:double,)) do p
                mktempdir() do ours
                    err = _ats_error(() -> run_simulation(d; backend = TEST_BACKEND, precision = p.preset, outdir = ours))
                    @test err isa ModflowGPU.ConvergenceError && (err.kper, err.kstp) == (1, 1)
                    a = ModflowGPU.open_head_file(joinpath(ours, "gwf_ats02a.hds"))
                    b = ModflowGPU.open_head_file(joinpath(d, "gwf_ats02a.hds"))
                    @test length(a.steps) == length(b.steps) == 1
                    @test a.steps[1].totim == b.steps[1].totim
                    ha, hb = vec(ModflowGPU.read_head(a, 1)), vec(ModflowGPU.read_head(b, 1))
                    @test ha[1:3] == hb[1:3] == [90.0, 90.0, 90.0]
                    @test maximum(abs.(ha .- hb)) < 1.0e-6
                    oa = ModflowGPU.read_observations(joinpath(ours, "gwf_ats02a.obs.csv"))
                    ob = ModflowGPU.read_observations(joinpath(d, "gwf_ats02a.obs.csv"))
                    @test oa.times == ob.times && maximum(abs.(oa.values .- ob.values)) < 1.0e-6
                    @info "ATS6 ats02_fail, :$(p.preset): 8 retries, then the failed step; max |Δh| $(maximum(abs.(ha .- hb))) m"
                end
            end
        end
    end
end

# CSV output with retries (T6.17 files): MF6 writes the outer and inner CSV rows of every
# try, the headers again at each try of step 1 of period 1 (`sln_ad`), and the budget CSV
# once per step taken. ats03 (3 retries) in `:double`, ats03_f32 (2 retries) in both.
@testset "ATS6: CSV output with retries" begin
    if !isfile(ATS_MF6)
        @info "Skipping the ATS6 CSV runs: mf6 not found at $ATS_MF6"
    else
        csv_edit(edit) = (f, t) -> begin
            t = edit(f, t)
            endswith(f, ".ims") && (t = replace(t, r"BEGIN\s+options"i => "BEGIN options\n  CSV_OUTER_OUTPUT FILEOUT sln.outer.csv\n  CSV_INNER_OUTPUT FILEOUT sln.inner.csv"; count = 1))
            endswith(f, ".oc") && (t = replace(t, r"BEGIN\s+options"i => "BEGIN options\n  BUDGETCSV FILEOUT m.bud.csv"; count = 1))
            t
        end
        rows(f) = [split(l, ",") for l in readlines(f)]
        num(x) = parse(Float64, startswith(x, ".") || startswith(x, "-.") ? replace(x, "." => "0."; count = 1) : x)
        for (name, edit, presets) in (("ats03", (f, t) -> t, (:double,)), ("ats03_f32", _ats03_f32, TEST_PRESETS))
            mktempdir() do tmp
                d = _ats_variant(joinpath(ATS_MODELS, "ats03"), joinpath(tmp, name); edit = csv_edit(edit))
                @test occursin("Normal termination", read(Cmd(`$ATS_MF6`; dir = d), String))
                for_each_precision(; presets) do p
                    mktempdir() do ours
                        r = run_simulation(d; backend = TEST_BACKEND, precision = p.preset, outdir = ours)
                        a, b = rows(joinpath(ours, "sln.outer.csv")), rows(joinpath(d, "sln.outer.csv"))
                        hdr(x) = count(==(x[1]), x)
                        @test hdr(a) == hdr(b) == length(r.retried) + 1
                        @test length(a) == length(b)
                        # totim, kper, kstp, nouter of every row (headers included), as MF6
                        @test [x[2:5] for x in a] == [x[2:5] for x in b]
                        ia, ib = rows(joinpath(ours, "sln.inner.csv")), rows(joinpath(d, "sln.inner.csv"))
                        @test hdr(ia) == hdr(ib) && ia[1] == ib[1]
                        ba, bb = rows(joinpath(ours, "m.bud.csv")), rows(joinpath(d, "m.bud.csv"))
                        @test length(ba) == length(bb) == 2 && ba[1] == bb[1] && ba[2][1] == bb[2][1]
                        tin = num(bb[2][end - 2])
                        dq = maximum(abs(num(x) - num(y)) for (x, y) in zip(ba[2][2:(end - 1)], bb[2][2:(end - 1)]))
                        @test dq <= (p.T === Float64 ? 1.0e-6 : 1.0e-4) * tin
                        @info "ATS6 CSV: $name, :$(p.preset): $(length(a)) outer rows ($(hdr(a)) headers, MF6 $(length(b))), budget CSV max |Δ| $(round(dq / tin; sigdigits = 3)) × total in"
                    end
                end
            end
        end
    end
end

@testset "ATS6: a retried step is the shorter step taken directly" begin
    # ats01 retries its first step (5 days, then 1 day); ats03_f32 twice (100, 20, then 4
    # days, with the CHD head of a time series). The run that starts with the shorter step
    # (DT0) must give the same output: the retry restores the heads, the old heads and the
    # time series on the device.
    for (src, edit, dt0, first_only) in (("ats01", (f, t) -> t, "1.0", false), ("ats03", _ats03_f32, "4.0", true))
        test_model_selected(src) || continue
        for_each_precision() do p
            mktempdir() do tmp
                a = _ats_variant(joinpath(ATS_MODELS, src), joinpath(tmp, "a"); edit)
                b = _ats_variant(joinpath(ATS_MODELS, src), joinpath(tmp, "b"); edit = (f, t) -> endswith(f, ".ats") ? replace(edit(f, t), r"^(\s*1\s+)\S+"m => SubstitutionString("\\g<1>$dt0")) : edit(f, t))
                ra = ModflowGPU.run(a; backend = TEST_BACKEND, precision = p.preset)
                rb = ModflowGPU.run(b; backend = TEST_BACKEND, precision = p.preset)
                @test !isempty(ra.retried) && isempty(rb.retried)
                @test ra.steps[1].step == rb.steps[1].step
                if first_only
                    # ats03: a retried step that first reached the end ends the run (MF6).
                    @test length(ra.steps) == 1 && length(rb.steps) > 1
                    ha, hb = open_head_file(ra.head_file), open_head_file(rb.head_file)
                    @test read_head(ha, 1) == read_head(hb, 1)
                    @test ra.budgets[1].terms == rb.budgets[1].terms
                else
                    @test [s.step for s in ra.steps] == [s.step for s in rb.steps]
                    @test read(ra.head_file) == read(rb.head_file)
                    @test read(ra.budget_file) == read(rb.budget_file)
                end
            end
        end
    end
end

# gwf.f90 `steady_period_check`: the warning for a steady-state period with ATS, issued
# when the period is reached (`gwf_rp`), as MF6 (one in its mfsim.lst for this case).
@testset "ATS6: steady-state warning per period reached" begin
    mktempdir() do tmp
        steady3(f, t) = endswith(f, ".sto") ? t * "\nBEGIN period  3\n  STEADY-STATE\nEND period  3\n" : t
        dir = _ats_variant(joinpath(ATS_MODELS, "ats04"), joinpath(tmp, "ats04"); edit = steady3)
        msg = "GWF Model (ATS04) is steady state for period 3 and adaptive time stepping is active.  Adaptive time stepping may not work properly for steady-state conditions."
        if isfile(ATS_MF6)
            read(Cmd(`$ATS_MF6`; dir, ignorestatus = true), String)
            @test count(msg, replace(read(joinpath(dir, "mfsim.lst"), String), r"\s*\n\s*" => " ")) == 1
        end
        steady(f) = (r = Test.collect_test_logs(f; min_level = Base.CoreLogging.Warn); (count(l -> l.message == msg, r[1]), r[2]))
        n, sim = steady(() -> initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false))
        @test n == 0
        while !(sim.clock.endofperiod && sim.clock.kper == 2)
            @test steady(() -> ModflowGPU.update(sim))[1] == 0
        end
        @test steady(() -> ModflowGPU.update(sim))[1] == 1   # the first step of period 3
        @test steady(() -> ModflowGPU.update(sim))[1] == 0
        finalize_simulation(sim)
    end
end

@testset "ATS6: stepping API and BMI" begin
    mktempdir() do tmp
        dir = _ats_variant(joinpath(ATS_MODELS, "ats01"), joinpath(tmp, "ats01"))
        sim = initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
        @test occursin("(ATS)", sprint(show, sim))
        @test get_time_step(sim) == 5.0                    # the first step as ATS starts it
        @test only(get_value(sim, "TDIS/DELT")) == 5.0
        @test get_end_time(sim) == 10.0 && get_current_time(sim) == 0.0
        prepare_time_step(sim)
        @test get_time_step(sim) == 5.0
        @test do_time_step(sim)                            # 5 days fail, 1 day converges
        @test get_time_step(sim) == 1.0 && get_current_time(sim) == 1.0
        @test length(sim.retried) == 1 && sim.retried[1].step.delt == 5.0 && !sim.retried[1].outer.converged
        @test length(sim.results) == 1 && sim.results[1].step.delt == 1.0 && sim.results[1].outer.converged
        @test finalize_time_step(sim)
        prepare_time_step(sim)                             # 7 outer iterations > 6: halved
        @test get_time_step(sim) == 0.5 && get_current_time(sim) == 1.5
        do_time_step(sim)
        finalize_time_step(sim)
        ATS_BMI.update_until(sim, 1.6)                         # steps until 1.6 is reached or passed
        @test get_current_time(sim) == 1.75
        while get_current_time(sim) < get_end_time(sim)
            ModflowGPU.update(sim)
        end
        @test get_current_time(sim) == 10.0 && length(sim.steps) == 55 && sim.steps[end].endofperiod
        @test_throws ArgumentError prepare_time_step(sim)
        finalize_simulation(sim)

        # The fine-grained calls do not retry (as libmf6): the 5-day step fails.
        sim = initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
        prepare_time_step(sim)
        prepare_solve(sim)
        for _ in 1:only(get_value(sim, "SLN_1/MXITER"))
            ModflowGPU.solve(sim) && break
        end
        @test !finalize_solve(sim)
        @test get_time_step(sim) == 5.0 && isempty(sim.retried)
        finalize_simulation(sim)
    end
end
