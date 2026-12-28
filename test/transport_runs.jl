# Runs of the transport cases against MF6's own output (T9.3, T9.4, T9.5, T9.7 to T9.10; used by
# test/parity/transport_test.jl and docs/parity/collect.jl). A case is a reference run
# (`reference/runs/<case>/tight`) of one or more GWT models; it runs with the flows
# - `:fmi`: MF6's, read through FMI6 (the adv-schemes runs do that themselves, the others get
#   an FMI6 package and lose their flow model), or
# - `:memory`: of our flow models in the same simulation.

const TRANSPORT_AUTOTESTS = [
    "autotest-$g" for g in (
            "adv01__adv01a", "adv01__adv01b", "adv02__adv02a", "adv02__adv02b", "adv03__adv03a", "adv03__adv03b",
            "adv04__adv04a", "adv04__adv04b", "disu01__disu01a", "tsp_adv_ats__gwtadvats01",
            "tsp_adv_ats_dtadj__advdtadj0gwt", "tsp_adv_ats_dtadj__advdtadj1gwt",
        )
]
# T9.4: SRC6, SPC6, OBS6 and DEPENDENT_VARIABLE_SCALING.
const SOURCE_AUTOTESTS = [
    "autotest-$g" for g in (
            "src01__src01a", "src01__srcmult", "src02_ha__src02_ha", "src02_ha__src02_hawd", "ssm01fmi__ssm01", "ssm01fmi__ssm01_gp",
            "ssm02__ssm02", "ssm03__ssm03", "ssm04__ssm04", "ssm05__ssm05", "spc_ts__spccontinue", "spc_ts__spcempty", "spc_ts__spcswitch",
            "obs01__gwt_obs01a", "obs02__obs02_default", "obs02__obs02_digits", "dvscale__dvscale",
        )
]
# Against mf6 run here: mst05 is shorter.
_is_adapted(case) = occursin(r"autotest-(mst05__|ist03__ist03b)", case)
# T9.5: DSP6 with XT3D_OFF.
const DISPERSION_CASES = [
    "autotest-dsp01__dsp01a", "autotest-dsp02__dsp02b", "autotest-dsp03__dsp03a", "autotest-dsp04__dsp04a", "autotest-dsp05_noadv__dsp05a_noadv",
    "ex-gwt-mt3dms-p01b", "ex-gwt-mt3dms-p03", "ex-gwt-mt3dms-p02c", "ex-gwt-keating",
]
# T9.6: DSP6 with XT3D, MF6's default. ssm01fmi above and moc3d01_zod below have it too.
const XT3D_CASES = [
    "autotest-dsp01__dsp01b", "autotest-dsp02__dsp02a", "autotest-dsp03__dsp03b", "autotest-dsp04__dsp04b", "autotest-dsp05_noadv__dsp01b_noadv",
    "ex-gwt-mt3dms-p04a", "ex-gwt-mt3dms-p04b", "ex-gwt-mt3dms-p04c", "ex-gwt-mt3dms-p05",
    "ex-gwt-mt3dms-p07", "ex-gwt-mt3dms-p08", "ex-gwt-mt3dms-p09", "ex-gwt-mt3dms-p10", "ex-gwt-synthetic-valley", "ex-gwt-moc3d-p02tg",
    "ex-gwt-hecht-mendez-b", "ex-gwt-hecht-mendez-c",
]
# T9.8: MST6 with decay and sorption.
const REACTION_CASES = [
    [
        "autotest-$g" for g in (
                "mst01__mst01", "mst02__mst02a", "mst02__mst02b", "mst03__mst03", "mst04_noadv__mst04_noadv", "mst05__mst05a", "mst05__mst05b",
                "mst06_noadv__mst06_noadv", "mst07_1storder__mst07_1stord", "mst08__mst08a", "mst08__mst08b", "mst08__mst08c",
                "moc3d01_zod__moc3d01zoda", "moc3d01_zod__moc3d01zodb",
            )
    ]
    "ex-gwt-mt3dms-p01c"; "ex-gwt-mt3dms-p01d"; "ex-gwt-mt3dms-p02a"; "ex-gwt-mt3dms-p02b"; "ex-gwt-mt3dsupp631"
]
# T9.9: IST6.
const IMMOBILE_CASES = [
    ["autotest-$g" for g in ("ist01__ist01", "ist02__ist02", "ist03__ist03a", "ist03__ist03b", "ist03__ist03c", "moc3d01_zod__moc3d01zodc", "moc3d01_zod__moc3d01zodd")]
    ["ex-gwt-mt3dms-p02$x" for x in "def"]; ["ex-gwt-mt3dsupp632$x" for x in "abc"]
]
# T9.10: several GWT models in one solution, with GWT6-GWT6 exchanges, and dsp06 without: two flow and two transport models that have nothing to do with each
# other. henry_gwtgwt (BUY6 on both sides of the exchange, and beside it the same model in one piece) runs with the cases of T9.14. Not those with MVT6 or SFT6 (T12.9).
const EXCHANGE_CASES = [
    [
        "autotest-$g" for g in (
                [["adv0$(k)_gwtgwt__adv0$k$(x)_gwtgwt" for k in 1:2 for x in "abcd"]; "adv03_gwtgwt__adv03_gwtgwt"; "ats_gwtgwt__ats01_gwtgwt"; "dsp01_gwtgwt__dsp01_gwtgwt"]...,
                "gwtgwt_oldexg__gwtgwt_oldexg", "dsp06__dsp06",
            )
    ]
    "ex-gwt-gwtgwt-p10"; ["autotest-henry_gwtgwt__henry01-gwtgwt-$s" for s in ("ups", "cen", "tvd", "utvd")]
]
# T9.14: BUY6, always with the flow model in the same simulation, and how much of each runs here, against mf6 run here: the number of time steps of the first period
# and of periods (0: all). The whole runs have 250 to 12,000 steps (mf6: up to 24 minutes); docs/src/compatibility/results.md has what they gave. Salt lake, Elder, rotate and Goswami
# are physically unstable, or have a sharp front: differences of rounding grow in time, between two runs of mf6 too.
const DENSITY_CASES = Dict(
    "autotest-henry__henry01" => (50, 0), "autotest-henry_nr__henrynr01" => (10, 25), "autotest-buy_solute_heat__gwtbuy" => (0, 0),
    ("autotest-henry_gwtgwt__henry01-gwtgwt-$s" => (40, 0) for s in ("ups", "cen", "tvd", "utvd"))...,
    "ex-gwt-henry-a" => (30, 0), "ex-gwt-henry-b" => (30, 0), "ex-gwt-saltlake" => (15, 0), "ex-gwt-rotate" => (4, 0),
    "test201_gwtbuy-henryCHD" => (30, 0), "test202_gwtbuy-henryCHDm" => (30, 0), "test203_gwtbuy-henryGHB" => (30, 0), "test204_gwtbuy-henryGHBm" => (30, 0),
    "test205_gwtbuy-henrytidal" => (10, 25), "test1200_gwtbuy-goswami" => (20, 1), "test1201_gwtbuy-elderRa60" => (8, 1), "test2001_gwtbuy-elderRa400" => (8, 1),
)
# Newton models in which cells dry: the head of a dry cell is a small number over a small number, and the density makes its concentration anything
# (mf6 against itself with another RELAXATION_FACTOR: 0.8 of the largest concentration in dry cells, 2e-4 to 2e-3 in the others). Compared are the cells with water.
_dries(case) = occursin(r"henry_nr__|henrytidal", case)
function _wet_cells(dir, heads)
    f, bot = open_head_file(heads), only(m for m in load_simulation(dir).models if m isa ModflowGPU.GwfSpec).dis.botm
    return i -> (h = read_head(f, i); reshape(vec(h) .> vec(bot), size(h)))
end
# Whether the whole runs are compared with the reference runs (by hand).
const WHOLE_DENSITY_RUNS = Ref(false)
# The first `n` time steps of the first period (all of them have a multiplier of 1) and the first `periods` periods, with everything saved.
function _shorten!(dir, n, periods)
    for f in filter(f -> endswith(f, ".nam") && basename(f) != "mfsim.nam", readdir(dir; join = true))
        _edit(s -> replace(_drop_lines(s, r"^\s*SAVE_FLOWS"i), r"(BEGIN +options *\n)"i => s"\1  SAVE_FLOWS\n"), f)
    end
    n == 0 && return nothing
    _edit(only(filter(endswith(".tdis"), readdir(dir; join = true)))) do s
        s = replace(s, r"(BEGIN +perioddata *\n *)(\S+)( +)(\d+)"i => m -> (g = match(r"(BEGIN +perioddata *\n *)(\S+)( +)(\d+)"i, m); "$(g[1])$(parse(Float64, g[2]) * n / parse(Int, g[4])) $n"))
        periods == 0 && return s
        s = replace(s, r"NPER +\d+"i => "NPER $periods")
        head, rest = split(s, r"BEGIN +perioddata *\n"i)
        return head * "BEGIN perioddata\n" * join(split(rest, '\n')[1:periods], '\n') * "\nEND perioddata\n"
    end
    for f in filter(endswith(".oc"), readdir(dir; join = true))
        _edit(s -> replace(s, r"BEGIN +period(.|\n)*"i => "BEGIN period 1\n  SAVE $(occursin(r"CONCENTRATION +FILEOUT"i, s) ? "CONCENTRATION" : "HEAD") ALL\n  SAVE BUDGET ALL\n  PRINT BUDGET ALL\nEND period\n"), f)
    end
    return nothing
end
# T9.7: the TVD (c) and UTVD (d) schemes; `HIGH_ORDER_SCHEMES` below has those of adv-schemes.
const HIGH_ORDER_CASES = [
    [
        "autotest-$g" for g in (
                "adv01__adv01c", "adv01__adv01d", "adv02__adv02c", "adv02__adv02d", "adv03__adv03c", "adv03__adv03d", "adv04__adv04c", "adv04__adv04d",
                "adv05__adv05a", "adv05__adv05b", "adv05__adv05c", "adv05__adv05d",
            )
    ]
    "ex-gwt-moc3d-p01a"; "ex-gwt-moc3d-p01b"; "ex-gwt-moc3d-p01c"; "ex-gwt-moc3d-p01d"; "ex-gwt-moc3d-p02"; "ex-gwt-mt3dms-p06"; "ex-gwt-stallman"
]
# The flow and the transport model are simulations of their own; dsp05, mst04 and mst06 to mst08 have no flow at all.
_from_files(case) = occursin(r"mt3dms-p02[a-f]$|keating$|supp63|dsp05|mst0[4-8]|ex-gwt-moc3d|valley|hecht", case)
# The flows change in time, and `_use_flow_files!` saves the first.
_in_memory(case) = case in EXCHANGE_CASES || haskey(DENSITY_CASES, case) || occursin(r"mst0[13]__|stallman|p09$", case)
# Period 2 of the long cases is shorter here, against mf6 run here (the texts of the TDIS file).
# - p02c: 500 of the 1500 steps (also p02a, p02b, p02d to p02f and, 50 of 150, mst05: at the end the rates of mf6 are what its closures leave). Clean water flushes the column: the concentrations fall to 1e-5 of the inflow, and
#   the reference run of mf6 (closures 1e-10) is then itself 8e-6 of the largest concentration from a
#   run with tighter closures; at step 1000 nothing of its concentrations is right.
# - keating: 150 of the 3000 steps, stallman: 60 of the 600 periods (its reference run has no listing file); all of them in a milestone run and in the parity table.
const SHORT_CASES = Dict(
    ("ex-gwt-mt3dms-p02$x" => (r"1340\.0+ +1340" => "340.0 340") for x in "abcdef")...,
    ("autotest-mst05__mst05$x" => (r"1340\.0+ +134 " => "340.0 34 ") for x in "ab")...,
    "ex-gwt-keating" => (r"29270\.0+ +2927" => "770.0 77"),
    "ex-gwt-stallman" => (r"NPER +600(\s+END dimensions\s+BEGIN perioddata\n(?:.*\n){60})(?:.*\n)*?END" => s"NPER 60\1END"),
)
# Nonlinear sorption: with the closures of the reference runs (1e-9 and 1e-10) the concentrations of mf6 are 4e-7 to 8e-7 and its
# budgets 6e-7 to 8e-6 from those with 100 times smaller ones, with which ours agree to 3e-8 and 3e-7. mf6 does not converge with 1000 times smaller ones.
# The same for the limiter and the linear sorption of stallman: concentrations 7e-7 and listing budgets 1.5e-5 from those with 100 times smaller ones, with which
# ours agree to 3e-8 and to one unit of the last printed digit (9e-6 of the total in all 600 periods).
_is_tighter(case) = occursin(r"mst05__|ist03b|mt3dms-p02[ab]$|stallman$", case)
function _tighten!(dir)
    smaller(s) = (m = match(r"(\S+)\s+(\S+)", s); "$(m[1]) $(0.01 * parse(Float64, m[2]))")
    return _edit(s -> replace(s, r"(OUTER_DVCLOSE|INNER_DVCLOSE|INNER_RCLOSE)\s+\S+"i => smaller), only(filter(f -> endswith(f, ".ims") && !occursin(r"flow|gwf_", basename(f)), readdir(dir; join = true))))
end
_is_short(case; full = milestone_run()) = haskey(SHORT_CASES, case) && !(full && case in ("ex-gwt-keating", "ex-gwt-stallman"))
# One cell whose recharge (ssm02) or well (mst03, with an empty cell at the end) carries no mass: the terms of the listing budget are rounding (1e-11).
_zero_budget(case) = endswith(case, r"__(ssm02|mst03)")
const ADV_SCHEMES = [
    "ex-gwt-adv-schemes__$(g)_$(w)_$s" for g in ("structured", "triangle", "voronoi") for w in ("sin2-wave", "square-wave", "step-wave")
        for s in ("upstream", "central")
]
const HIGH_ORDER_SCHEMES = [replace(c, r"_(upstream|central)$" => s) for c in ADV_SCHEMES[1:2:end] for s in ("_tvd", "_utvd")]
# In the suite: one per scheme and grid; the others, and the long ones, in a milestone run and in the parity table.
_is_milestone(case) = case in HIGH_ORDER_SCHEMES ? !occursin(r"structured_sin2-wave_tvd|structured_square-wave_utvd|voronoi_square-wave_tvd|triangle_sin2-wave_utvd", case) :
    case in (
        "ex-gwt-moc3d-p01c", "ex-gwt-moc3d-p02", "ex-gwt-mt3dms-p06", "ex-gwt-mt3dms-p04a", "ex-gwt-mt3dms-p04c", "ex-gwt-mt3dms-p08", "ex-gwt-mt3dms-p09", "ex-gwt-mt3dms-p10",
        "ex-gwt-synthetic-valley", "ex-gwt-moc3d-p02tg", "ex-gwt-hecht-mendez-b", "ex-gwt-hecht-mendez-c", "ex-gwt-gwtgwt-p10",
        # With BUY6 the suite has henry01, henry_nr, henry-b and henry_gwtgwt-tvd (rocm against the CPU: unit/buy_test.jl).
        "autotest-henry_gwtgwt__henry01-gwtgwt-ups", "autotest-buy_solute_heat__gwtbuy", "ex-gwt-saltlake", "test2001_gwtbuy-elderRa400", "test203_gwtbuy-henryGHB",
        "autotest-henry_gwtgwt__henry01-gwtgwt-cen", "autotest-henry_gwtgwt__henry01-gwtgwt-utvd", "ex-gwt-henry-a", "ex-gwt-rotate", "test201_gwtbuy-henryCHD", "test202_gwtbuy-henryCHDm",
        "test204_gwtbuy-henryGHBm", "test205_gwtbuy-henrytidal", "test1200_gwtbuy-goswami", "test1201_gwtbuy-elderRa60",
        ("autotest-$(x)_gwtgwt__$(x)$(y)_gwtgwt" for (x, y) in (("adv01", "b"), ("adv01", "c"), ("adv02", "a"), ("adv02", "b"), ("adv02", "d")))...,
    )
# 38,000 to 267,000 cells and hundreds of outer iterations: minutes per run on the CPU, so only on a GPU (T9.6).
_is_large(case) = occursin(r"synthetic-valley|hecht-mendez-[bc]$", case)
# The end time and the number of steps in the TDIS file, instead of 300 s and 60 (ATS makes about 340), for cases in which a
# difference grows in time, in mf6 too; against mf6 run here.
# - CENTRAL on the Voronoi grid is unstable: a factor of about 45 in 20 time steps (concentrations up to 5e9 for the square
#   wave, for which there is no reference run).
# - TVD and UTVD on the triangles, and UTVD of the step wave on the Voronoi grid: the limiters switch behind the front. mf6 with
#   RELATIVE_RCLOSE and mf6 without are 4.6e-5 apart at 300 s (sin2-wave, UTVD), as ours is, and 2e-7 or less in the first 100 s.
stable_time(case) = occursin(r"voronoi.*central", case) ? (40.0, 8) : occursin(r"schemes__(triangle.*tvd|voronoi_step.*utvd)", case) ? (100.0, 20) : nothing

"The cases of T9.3 to T9.10 and T9.14 and the flows each runs with: `(name, (:fmi, :memory))` or one of the two."
transport_cases(; full = milestone_run()) = filter(
    ((c, _),) -> full || !_is_milestone(c), [
        [(c, (:fmi, :memory)) for c in [TRANSPORT_AUTOTESTS; "ex-gwt-mt3dms-p01a"]]
        [(c, (occursin("ssm01fmi", c) ? :fmi : :memory,)) for c in SOURCE_AUTOTESTS]
        [(c, (:fmi,)) for c in [ADV_SCHEMES; HIGH_ORDER_SCHEMES]]
        [(c, _from_files(c) ? (:fmi,) : (:fmi, :memory)) for c in [DISPERSION_CASES; XT3D_CASES; HIGH_ORDER_CASES; REACTION_CASES; IMMOBILE_CASES] if !_in_memory(c)]
        [(c, (:memory,)) for c in [XT3D_CASES; HIGH_ORDER_CASES; REACTION_CASES; EXCHANGE_CASES] if _in_memory(c)]
        [(c, (:memory,)) for c in sort!(collect(keys(DENSITY_CASES))) if !(c in EXCHANGE_CASES)]
    ]
)

# Largest relative differences allowed: concentration and budget. In `:single` with the flow
# model in memory the Float32 flows set the limit for adv02b, not the transport model: heads of about
# 100 m give flows with an imbalance of 2e-5 of the flow through a cell, which stays in the
# concentrations of a purely advective model (docs/dev/precision.md). An exact solve of the flow (T9.18: `:auto` on a row;
# also `:amg` and `:jacobi`) ends at the other rounding of the heads, 1.6e-3 instead of 8.1e-4.
# p08 (T9.6) too: 2.2e-7 with mf6's flows, 1.0e-4 with ours in Float32 and in :mixed 1.8e-7.
# The largest differences of src02_ha are in a cell of which 1e-4 is saturated, in the step in which the water table leaves
# it: its volume of water follows the rounding of the head.
# ist03b, `:single`: the sorbed immobile concentrations, whose slope against the dissolved ones is 10 near zero (concentrations and budgets are within 1e-4).
function transport_limit(case, preset, flow)
    preset === :single && endswith(case, "ist03b") && return 5.0e-4
    # The CENTRAL scheme does not damp what an inner solve leaves: with inner closures 10 times larger or smaller mf6 is 1e-7 off, and here 1e-7 to 1e-5 (relative to 24, T9.22).
    preset === :single || !endswith(case, "triangle_square-wave_central") || return 2.0e-5
    preset === :single || return endswith(case, "ist03b") ? 1.0e-5 : 1.0e-6  # ist03b: mf6 with 10 times larger closures is 9e-6 off
    flow === :memory && endswith(case, "adv02b") && return 2.0e-3
    flow === :memory && endswith(case, "mt3dms-p08") && return 3.0e-4
    return flow === :memory && occursin("src02_ha", case) ? 1.0e-3 : 1.0e-4
end

# T9.14: the limits of a case for the concentrations, the heads of its flow models (relative to their range) and the budget terms of both. Without BUY6 the heads are not compared, and there is one limit for the rest.
# With BUY6 those that mf6 does not meet with itself have larger ones; in brackets the largest differences between mf6 and mf6 with RELAXATION_FACTOR 0 (concentrations, heads, budgets), with the closures of the reference runs.
# - henry_nr, henrytidal: a water table in NEWTON cells, wet cells only (2e-3, 1e-3, 5e-4).
# - saltlake: the largest concentration is 1.1e-4 in the units of the model, and OUTER_DVCLOSE 1e-9; mf6 does not converge with less (6e-5, 2e-4, 9e-5).
# - elder: hardly any flow, and heads within centimetres (6e-10, 2e-5, 4e-3).
# - rotate: a closed box in steady state, whose heads are defined up to a level only (3e-7, 1e-3, 6e-7). In `:single` the net gain of a cell is far less than what flows through it.
# - buy_solute_heat, `:single`: heads that change by 63 m (docs/dev/precision.md).
function density_limits(case, preset, flow = :memory)
    limit = transport_limit(case, preset, flow)
    haskey(DENSITY_CASES, case) || return (; conc = limit, heads = Inf, budget = limit)
    single = preset === :single
    _dries(case) && return (; conc = single ? 5.0e-3 : 2.0e-3, heads = 3.0e-3, budget = single ? 0.1 : 3.0e-3)
    endswith(case, "saltlake") && return (; conc = 2.0e-4, heads = 5.0e-4, budget = single ? 1.0e-3 : 2.0e-4)
    occursin("elder", case) && return (; conc = limit, heads = 5.0e-5, budget = 5.0e-3)
    endswith(case, "rotate") && return (; conc = single ? 2.0e-4 : limit, heads = 1.0e-2, budget = single ? 5.0e-3 : 5.0e-6)
    single && endswith(case, "gwtbuy") && return (; conc = 1.0e-2, heads = 1.0e-2, budget = limit)
    return (; conc = limit, heads = limit, budget = limit)
end

# Concentrations of 1e-120 and 1e130: not in the range of Float32.
transport_presets(case, presets) = occursin("obs02", case) ? filter(!=(:single), presets) : presets

# The digits mf6 prints in the observation file.
observation_rounding(case) = endswith(case, "obs02_digits") ? 1.0e-5 : 0.0

# One unit of the last digit in the listing: mf6 prints rates of 0.1 to 1 with four digits.
listing_rounding(case, preset) = preset === :single && occursin(r"ist0[23]", case) ? 3.0e-4 : 1.0e-5

# With an absolute INNER_RCLOSE of 1e-10 mf6 does not converge in these (closures.toml).
transport_reference(case) = joinpath(REFERENCE_DIR, "runs", case, occursin(r"mt3dms-(p06|p10)$|ssm01fmi|gwtgwt-p10$", case) ? "tight-relative" : "tight")

_edit(f, path) = write(path, f(read(path, String)))
_drop_lines(txt, pattern) = join(filter(l -> !occursin(pattern, l), split(txt, '\n')), '\n')

"Files of the transport model of simulation directory `dir`: its name file and name."
function _transport_model_entry(dir)
    m = match(r"^\s*gwt6\s+(\S+)\s+(\S+)"im, read(joinpath(dir, "mfsim.nam"), String))
    return String(m[1]), String(m[2])
end

"""
    transport_rundir(f, case, flow) -> f(dir, ref)

Call `f` with a temporary copy `dir` of the simulation directory of `case`, prepared for `flow`
(`:fmi` or `:memory`), and the directory `ref` of MF6's output.
"""
function transport_rundir(f, case, flow::Symbol)
    src = transport_reference(case)
    return mktempdir() do tmp
        run = joinpath(tmp, "run")
        cp(src, run)
        for (d, _, files) in walkdir(run)
            chmod(d, 0o755)
            foreach(x -> chmod(joinpath(d, x), 0o644), files)
        end
        sub = ""
        if startswith(case, "ex-gwt-adv-schemes")
            sub = only(filter(startswith("gwt_"), readdir(run)))
            flow === :fmi || error("$case reads its flows from files")
            if !isnothing(stable_time(case))
                dir = joinpath(run, sub)
                _edit(s -> replace(s, r"300\.0+ +60" => join(stable_time(case), " ")), joinpath(dir, "ex-gwt-adv-schemes.tdis"))
                # With an absolute INNER_RCLOSE of 1e-10 mf6 takes 1000 inner iterations each time, over a minute in all.
                occursin("tvd", case) && _edit(s -> replace(s, r"(INNER_RCLOSE +\S+)" => s"\1 RELATIVE_RCLOSE"), only(filter(endswith(".ims"), readdir(dir; join = true))))
                foreach(rm, filter(endswith(r"\.(ucn|cbc|lst)"), readdir(dir; join = true)))
                _run_mf6(dir)
                src = run
            end
        elseif isdir(joinpath(run, "mf6gwt"))
            flow === :fmi || error("$case reads its flows from files")
            sub = "mf6gwt"
            _is_tighter(case) && _tighten!(joinpath(run, sub))
            if _is_short(case)
                # p02c has a record of the flows for every step: mf6 wants as many in this period.
                for (d, file) in (occursin(r"mt3dms-p02[a-f]$", case) ? ["mf6gwf" => "flow.tdis", sub => "trans.tdis"] : [sub => "trans.tdis"])
                    _edit(s -> replace(s, SHORT_CASES[case]), joinpath(run, d, file))
                    _run_mf6(joinpath(run, d))
                end
                src = run
            end
            if case in IMMOBILE_CASES
                _save_immobile!(joinpath(run, sub))
                src = run
            end
        else
            nam, name = _transport_model_entry(run)
            if _is_adapted(case)
                _is_short(case) && _edit(s -> replace(s, SHORT_CASES[case]), only(filter(endswith(".tdis"), readdir(run; join = true))))
                _is_tighter(case) && _tighten!(run)
                _run_mf6(run)
                src = run
            elseif haskey(DENSITY_CASES, case) && !WHOLE_DENSITY_RUNS[]
                _shorten!(run, DENSITY_CASES[case]...)
                _run_mf6(run)
                src = run
            elseif case == "ex-gwt-stallman"
                _is_short(case) && _edit(s -> replace(s, SHORT_CASES[case]), joinpath(run, "flow.tdis"))
                _tighten!(run)
                _run_mf6(run)
                src = run
            end
            flow === :fmi && occursin(r"^\s*gwf6\s"im, read(joinpath(run, "mfsim.nam"), String)) && _use_flow_files!(run, nam, name)
        end
        f(joinpath(run, sub), joinpath(src, sub))
    end
end

# These examples do not save the immobile concentrations, and supp632 saves nothing: mf6 runs here with CIM, SAVE_FLOWS and, for supp632, an OC6 file.
function _save_immobile!(dir)
    file(f) = joinpath(dir, f)
    _edit(s -> replace(s, r"(BEGIN options *\n)"i => s"\1  SAVE_FLOWS\n  CIM FILEOUT trans.ist.ucn\n"; count = 1), file("trans.ist"))
    if !isfile(file("trans.oc"))
        write(
            file("trans.oc"), "BEGIN options\n  BUDGET FILEOUT trans.cbc\n  CONCENTRATION FILEOUT trans.ucn\nEND options\n" *
                "BEGIN period 1\n  SAVE CONCENTRATION ALL\n  SAVE BUDGET ALL\n  PRINT BUDGET ALL\nEND period\n",
        )
        _edit(s -> replace(s, r"(BEGIN packages *\n)"i => s"\1  OC6 trans.oc\n"), file("trans.nam"))
    end
    return _run_mf6(dir)
end

function _run_mf6(dir)
    out = read(Cmd(`$RUN_MF6`; dir), String)
    return occursin("Normal termination", out) || error("mf6 failed in $dir")
end

# The simulation of `make(dir)` after mf6 ran it: its transport model alone, on the flow files.
function _flow_from_files!(dir, flow, fmi)
    _edit(joinpath(dir, "mfsim.nam")) do s
        s = _drop_lines(s, r"^\s*(GWF6|GWF6-GWT6)\s"i)
        _drop_lines(s, Regex("^\\s*IMS6\\s+$flow\\.ims", "i"))
    end
    _edit(s -> s * "BEGIN packagedata\n  GWFHEAD FILEIN $flow.hds\n  GWFBUDGET FILEIN $flow.cbc\nEND packagedata\n", joinpath(dir, fmi))
    return dir
end

# Replace the flow model of the simulation in `dir` by an FMI6 package on MF6's output files. The
# reference runs do not save the saturations and specific discharge FMI6 needs: mf6 runs again
# (a second or less; the flows are the same).
function _use_flow_files!(dir, nam, name)
    sim = joinpath(dir, "mfsim.nam")
    flow = String(match(r"^\s*gwf6\s+(\S+)\.nam"im, read(sim, String))[1])
    file(ext) = joinpath(dir, "$flow.$ext")
    options(txt) = s -> replace(s, r"(BEGIN options\s*\n)"i => SubstitutionString("\\1$txt\n"); count = 1)
    _edit(s -> options("SAVE_FLOWS")(_drop_lines(s, r"^\s*SAVE_FLOWS"i)), file("nam"))
    _edit(s -> options("SAVE_FLOWS\nSAVE_SPECIFIC_DISCHARGE\nSAVE_SATURATION")(_drop_lines(s, r"^\s*SAVE_"i)), file("npf"))
    write(
        file("oc"), "BEGIN OPTIONS\n HEAD FILEOUT flow.hds\n BUDGET FILEOUT flow.bud\nEND OPTIONS\n" *
            "BEGIN PERIOD 1\n SAVE HEAD FIRST\n SAVE BUDGET FIRST\nEND PERIOD\n",
    )
    both = read(sim, String)
    # The flow model alone (T9.6: mf6 takes minutes for some of the transport models), unless transport can set the time steps.
    if !any(f -> endswith(f, ".tdis") && occursin(r"^\s*ATS6\s"im, read(joinpath(dir, f), String)), readdir(dir))
        _edit(s -> _drop_lines(s, Regex("^\\s*(gwt6\\s|GWF6-GWT6\\s|ims6\\s+(?!\\s|$flow\\.ims))", "i")), sim)
    end
    # Keep the listing of an earlier run of both models: the iterations of mf6 are read from it.
    list = joinpath(dir, "mfsim.lst")
    before = isfile(list) ? read(list) : nothing
    _run_mf6(dir)
    isnothing(before) || write(list, before)
    write(sim, _drop_lines(both, Regex("^\\s*(gwf6\\s|GWF6-GWT6\\s|ims6\\s+$flow\\.ims)", "i")))
    _edit(s -> replace(s, r"^(\s*)(MST6)"im => s"\1FMI6 flows.fmi\n\1\2"), joinpath(dir, nam))
    write(
        joinpath(dir, "flows.fmi"),
        "BEGIN OPTIONS\nEND OPTIONS\nBEGIN PACKAGEDATA\n GWFHEAD FILEIN flow.hds\n GWFBUDGET FILEIN flow.bud\nEND PACKAGEDATA\n",
    )
    return nothing
end

"""
    run_transport_case(case, flow, precision; backend, keywords...) -> NamedTuple

Run `case` and compare with MF6: `conc` and `budget` (the largest differences of the
concentration and budget files of the transport models), `immobile` (of the immobile concentrations, 0 without IST6), `sorbate` (of the SORBATE file, 0 without one), `obs` (of the observation files), `listing` (of the listing budgets; digits as printed), and the outer and
inner iterations of the transport solution of ours and of mf6. `outdir`: where to write
(default: a temporary directory).
"""
function run_transport_case(case, flow::Symbol, precision::Symbol; backend = TEST_BACKEND, outdir = nothing, kw...)
    return transport_rundir(case, flow) do dir, ref
        out = isnothing(outdir) ? joinpath(dir, "ours") : outdir
        mkpath(out)
        r = ModflowGPU.run(dir; backend, precision, outdir = out, kw...)
        # The models of mfsim.nam: the flow models and the transport models, the last solution of a step being that of transport.
        sim = read(joinpath(dir, "mfsim.nam"), String)
        gwt = uppercase.(m[1] for m in eachmatch(r"^\s*gwt6\s+\S+\s+(\S+)"im, sim))
        trans, flows = filter(m -> uppercase(m.name) in gwt, r.models), filter(m -> !(uppercase(m.name) in gwt), r.models)
        nsol = length(collect(eachmatch(r"^\s*ims6\s"im, sim)))
        mine = r.steps[nsol:nsol:end]
        its = sum(s -> s.outer.iterations, mine), sum(s -> s.outer.inner, mine)
        # With ATS_PERCEL the step lengths follow the flows, in :single to Float32 rounding.
        time_rtol = precision === :single ? 1.0e-5 : 1.0e-12
        # The files are where those of mf6 are, or without the directory of the model (the listings).
        function file(p)
            f = joinpath(ref, relpath(p, out))
            isfile(f) && return f
            return only(joinpath(d, basename(p)) for (d, _, fs) in walkdir(ref) if basename(p) in fs && !startswith(d, out))
        end
        dif(f, p; k...) = isempty(p) ? 0.0 : f(file(p), p; k...)
        worst(f, models, field; k...) = maximum(m -> dif(f, getfield(m, field); k...), models; init = 0.0)
        cells = _dries(case) ? _wet_cells(dir, file(only(flows).head_file)) : nothing
        return (;
            r.converged, conc = worst(dependent_file_difference, trans, :head_file; time_rtol, cells), budget = worst(budget_file_difference, trans, :budget_file),
            immobile = maximum(f -> dependent_file_difference(joinpath(ref, f), joinpath(out, f); time_rtol), filter(endswith(".ist.ucn"), readdir(ref)); init = 0.0),
            sorbate = maximum(f -> dependent_file_difference(joinpath(ref, f), joinpath(out, f); time_rtol), filter(endswith(".csrb"), readdir(ref)); init = 0.0),
            obs = maximum(f -> observation_file_difference(file(f), f), r.obs_files; init = 0.0), listing = _zero_budget(case) ? 0.0 : worst(listing_budget_difference, trans, :listing_file), iterations = its, steps = length(mine),
            mf6 = mf6_solution_iterations(ref), flows = worst(dependent_file_difference, flows, :head_file; scale = :range, time_rtol, cells),
            flow_budget = haskey(DENSITY_CASES, case) ? worst(budget_file_difference, flows, :budget_file) : 0.0,
        )
    end
end

"""
The largest difference of two observation files, relative to the largest value of the reference file (the
observations of a file have one unit in the cases above). The names and the times must be the same.
"""
function observation_file_difference(ref::AbstractString, ours::AbstractString)
    a, b = ModflowGPU.read_observations(ref), ModflowGPU.read_observations(ours)
    a.names == b.names && size(a.values) == size(b.values) && isapprox(a.times, b.times; rtol = 1.0e-5) || return Inf
    return maximum(abs, a.values .- b.values; init = 0.0) / maximum(abs, a.values; init = 1.0e-30)
end

"Total outer and inner iterations of the last solution of the simulation mf6 ran in `dir`."
function mf6_solution_iterations(dir)
    # `_use_flow_files!` took the flow solution out of mfsim.nam, not out of the listing file.
    nsol = count(r"^\s*ims6\s"im, read(joinpath(dir, "mfsim.nam"), String)) + isfile(joinpath(dir, "flows.fmi"))
    path = joinpath(dir, "mfsim.lst")
    outer = inner = 0
    for (k, m) in enumerate(eachmatch(r"(\d+) CALLS TO NUMERICAL SOLUTION IN TIME STEP +\d+ STRESS PERIOD +\d+\s*\n\s*(\d+) TOTAL ITERATIONS", read(path, String)))
        k % nsol == 0 || continue
        outer += parse(Int, m[1])
        inner += parse(Int, m[2])
    end
    return outer, inner
end
