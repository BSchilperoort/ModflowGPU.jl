# Builder API and MF6 writer (T3.2):
# - test/models/coupling_rde built in memory from Julia arrays (the formulas of its
#   generate.jl, with the 4-digit rounding of the written values) is bitwise identical to
#   the spec `load_simulation` reads from its files (`spec_identical`, every field
#   including `simdir`, file names and record order);
# - spec → `write_simulation` → `load_simulation` round trips (coupling_rde and a model
#   with the other options the writer handles);
# - mf6 6.8.2 runs the written coupling_rde model, and `ModflowGPU.run` of the built spec
#   matches its heads (needs reference/; skips otherwise);
# - validation errors;
# - T6.9: DISV, DISU, OBS6 and GWF6-GWF6 exchanges round trip (reference examples; mf6 runs
#   the written files and gives the reference heads), and `build_exchange`.
using ModflowGPU: build_dis, build_npf, build_ic, build_sto, build_oc, build_boundary, build_array_boundary,
    build_model, build_tdis, build_ims, build_simulation, write_simulation, load_simulation, spec_identical, build_exchange,
    spec_difference, oc_record, open_head_file, read_head, MF6InputError

const BUILDER_RDE_DIR = joinpath(@__DIR__, "..", "models", "coupling_rde")
const BUILDER_MF6 = get(ENV, "MF6", joinpath(REFERENCE_DIR, "mf6.8.2_linux", "bin", "mf6"))

# coupling_rde from Julia arrays (generate.jl; `r` is its 4-digit `fmt`).
function _build_coupling_rde(; simdir = "")
    r(x) = round(x; digits = 4)
    nlay, nrow, ncol = 2, 12, 15
    delr = [100.0 + 10.0 * ((j * 7) % 5) for j in 1:ncol]
    delc = [100.0 + 12.5 * ((i * 3) % 4) for i in 1:nrow]
    top = [22.0 + 0.9 * (j - 1) + 0.15 * (i - 1) + 0.25 * sin(i + 2j) for j in 1:ncol, i in 1:nrow]  # (ncol, nrow)
    idomain = ones(Int, ncol, nrow, nlay)
    for i in 1:nrow, j in 1:ncol
        ((i <= 2 && j >= 13) || (i >= 11 && j <= 2) || (i == 12 && j == 15)) && (idomain[j, i, :] .= 0)
    end
    idomain[9, 6, 1] = 0
    active(k, i, j) = idomain[j, i, k] > 0
    dis = build_dis(; delr, delc, top = r.(top), botm = cat(r.(top .- 10.0), r.(top .- 40.0); dims = 3), idomain, length_units = :meters)
    npf = build_npf(dis; icelltype = 0, k = [12.0, 4.0], k33 = [1.5, 0.5], save_flows = true)
    ic = build_ic(dis; strt = 23.0)
    sto = build_sto(dis; iconvert = 0, ss = 2.0e-5, sy = 0.1, save_flows = true, periods = [1 => :steady_state, 2 => :transient])
    oc = build_oc(; budget_file = "rde.cbc", head_file = "rde.hds", periods = [1 => ["SAVE HEAD ALL", "SAVE BUDGET ALL"]])
    chd_rows = [i for i in 1:nrow if active(1, i, 1)]
    chd = build_boundary(:CHD, dis; name = "chd", periods = [1 => (; cells = [(1, i, 1) for i in chd_rows], values = [r(21.0 + 0.05 * i) for i in chd_rows])])
    wel = build_boundary(
        :WEL, dis; name = "wel", periods = [
            2 => (; cells = [(2, 8, 11), (2, 4, 6)], values = [-900.0, -300.0]),
            3 => (; cells = [(2, 8, 11)], values = [-1500.0]),
        ]
    )
    rcha = build_array_boundary(:RCH, dis; name = "rcha", periods = [1 => (; recharge = 0.0012), 3 => (; recharge = 0.0004)])
    rcells = [(1, i, 6 + (i % 3)) for i in 1:nrow if active(1, i, 6 + (i % 3))]
    stage = [r(top[j, i] - 1.0 - 0.3 * (i % 2)) for (_, i, j) in rcells]
    rvals(st) = hcat(st, [r(150.0 + 10i) for (_, i, _) in rcells], [r(top[j, i] - 2.5) for (_, i, j) in rcells])
    raux = [i % 4 == 0 ? 0.5 : 1.0 for (_, i, _) in rcells]
    riv = build_boundary(
        :RIV, dis; name = "riv", auxnames = ["cmult"], auxmultname = "cmult", boundnames = true, periods = [
            1 => (; cells = rcells, values = rvals(stage), aux = raux, boundnames = fill("river", length(rcells))),
            3 => (; cells = rcells, values = rvals(r.(stage .+ 0.6)), aux = raux, boundnames = fill("river", length(rcells))),
        ]
    )
    dcells = [(1, i, j) for i in 2:2:nrow for j in (3, 4, 5, 10, 11, 12) if active(1, i, j)]
    ddepth = [(i + j) % 3 == 0 ? 0.0 : ((i + j) % 3 == 1 ? 1.5 : -1.0) for (_, i, j) in dcells]
    drn = build_boundary(
        :DRN, dis; name = "drn", auxnames = ["ddrn"], auxdepthname = "ddrn",
        periods = [1 => (; cells = dcells, values = hcat([r(top[j, i] - 0.6) for (_, i, j) in dcells], [r(80.0 + 5j) for (_, _, j) in dcells]), aux = ddepth)]
    )
    ecells = [(1, i, j) for i in 1:2:nrow for j in 1:ncol if active(1, i, j) && !(j in (6, 7, 8))]
    evals(petm0) = [
    hcat([r(top[j, i]) for (_, i, j) in ecells], [r(0.002 + 0.0001 * j) for (_, _, j) in ecells], [i < 7 ? 3.0 : 1.5 for (_, i, _) in ecells])  repeat([0.25 0.6 0.65 0.3 petm0], length(ecells))
    ]
    evt = build_boundary(
        :EVT, dis; name = "evt", nseg = 3, surf_rate_specified = true,
        periods = [1 => (; cells = ecells, values = evals(0.9)), 3 => (; cells = ecells, values = evals(1.0))]
    )
    ievt = ones(Int, ncol, nrow)
    ievt[9, 6] = 2
    evta = build_array_boundary(
        :EVT, dis; name = "evta",
        periods = [1 => (; ievt, surface = r.(top .- 0.3), rate = [iseven(i) ? 0.0015 : 0.0 for j in 1:ncol, i in 1:nrow], depth = 2.0)]
    )
    model = build_model("rde"; dis, npf, ic, sto, oc, boundaries = [chd, wel, rcha, riv, drn, evt, evta], save_flows = true)
    tdis = build_tdis(; perlen = [1.0, 30.0, 20.0], nstp = [1, 5, 4], tsmult = [1.0, 1.2, 1.0], time_units = :days)
    ims = build_ims(;
        print_option = :summary, outer_dvclose = 1.0e-10, outer_maximum = 200, inner_maximum = 1000,
        inner_dvclose = 1.0e-13, inner_rclose = 1.0e-10, linear_acceleration = :bicgstab,
    )
    return build_simulation(model; tdis, ims, simdir)
end

# A model with the other options the writer handles (loaded with strict = false where the
# engine does not support them).
function _build_options_model()
    ncol, nrow, nlay = 6, 5, 3
    top = [10.0 + 0.1j - 0.05i for j in 1:ncol, i in 1:nrow]
    botm = cat(top .- 3.0, fill(2.0, ncol, nrow), fill(-5.0, ncol, nrow); dims = 3)
    mask = trues(ncol, nrow)
    mask[1, 1] = false
    dis = build_dis(; delr = 50.0, delc = [40.0, 41.0, 42.0, 43.0, 44.0], top, botm, idomain = Int.(mask), xorigin = 100.0, angrot = 12.5, nogrb = true)
    npf = build_npf(dis; k = reshape(collect(1.0:90.0), ncol, nrow, nlay), k22 = [1.0, 2.0, 3.0], cell_averaging = :logarithmic, save_specific_discharge = true)
    ic = build_ic(dis; strt = [9.0, 8.0, 7.0])
    sto = build_sto(dis; ss = 1.0e-5, storagecoefficient = true, periods = [2 => :transient])
    oc = build_oc(; head_file = "o.hds", periods = [1 => [oc_record(:save, "HEAD", :frequency, [2]), "PRINT BUDGET STEPS 1 3"], 3 => String[]])
    cells = [CartesianIndex(2, 3), CartesianIndex(4, 5)]
    ghb = build_boundary(:GHB, dis; periods = [1 => (; cells, layer = [1, 3], values = [9.5 100.0; 8.0 1.0e-3])], print_input = true)
    rch = build_boundary(:RCH, dis; periods = [1 => (; cells = [7, 8, 9], values = [1.0e-3, 2.0e-3, 3.0e-3])])
    w1 = build_boundary(:WEL, dis; periods = [2 => (; cells = [CartesianIndex(3, 3, 3)], values = [-10.0])])
    w2 = build_boundary(:WEL, dis; maxbound = 5, auxnames = ["a", "b"], periods = [1 => (; cells = [(2, 2, 2)], values = [-1.0], aux = [1.0 2.0]), 3 => (; cells = Int[], values = zeros(0, 1), aux = zeros(0, 2))])
    chd = build_boundary(:CHD, dis; save_flows = true, periods = [1 => (; cells = [(1, 5, 6)], values = [9.0])])
    rcha = build_array_boundary(:RCH, dis; name = "rcha", auxnames = ["m"], auxmultname = "m", periods = [1 => (; irch = 2, recharge = top ./ 1.0e4, m = 0.5)])
    model = build_model("opts"; dis, npf, ic, sto, oc, boundaries = [chd, w1, ghb, w2, rch, rcha], print_flows = true, list_file = "opts.lst")
    tdis = build_tdis(; perlen = [1.0, 10.0, 5.0], nstp = [1, 4, 2], tsmult = [1.0, 1.5, 1.0], start_date_time = "2020-01-01")
    ims = build_ims(; complexity = :moderate, inner_rclose = 1.0e-6, rclose_option = :strict, scaling_method = :diagonal, csv_outer_output = "outer.csv")
    return build_simulation(model; tdis, ims, continue_on_nonconvergence = true, maxerrors = 7)
end

@testset "builder" begin
    @testset "coupling_rde in memory == from files (bitwise)" begin
        loaded = load_simulation(BUILDER_RDE_DIR)
        built = _build_coupling_rde(; simdir = loaded.simdir)
        d = spec_difference(built, loaded)
        isnothing(d) || @info "coupling_rde: first difference: $d"
        @test isnothing(d)
        m = only(built.models)
        @test [b.name for b in m.boundaries] == ["WEL", "DRN", "RIV", "RCHA", "EVT", "EVTA", "CHD"]
        @test [e.name for e in m.packages] == ["DIS", "NPF", "IC", "STO", "CHD", "WEL", "RCHA", "RIV", "DRN", "EVT", "EVTA", "OC"]
    end

    @testset "spec_difference" begin
        a = _build_coupling_rde()
        @test spec_identical(a, _build_coupling_rde())
        @test !spec_identical(a, _build_coupling_rde(; simdir = "x"))
        @test spec_identical(a, _build_coupling_rde(; simdir = "x"); ignore = (:simdir,))
        b = _build_coupling_rde()
        b.models[1].npf.k[3] = prevfloat(b.models[1].npf.k[3])
        @test occursin("spec.models[1].npf.k[3]", spec_difference(a, b))
        c = _build_coupling_rde()
        c.models[1].ic.strt[1] = -0.0
        c.models[1].ic.strt[2] = 0.0
        a.models[1].ic.strt[1:2] .= 0.0
        @test occursin("strt[1]", spec_difference(a, c))  # -0.0 vs 0.0
        @test isnothing(spec_difference(NaN, NaN)) && !isnothing(spec_difference(Int32[1], [1]))
    end

    @testset "write → load round trip" begin
        mktempdir() do dir
            for (name, spec, strict) in (("coupling_rde", _build_coupling_rde(), true), ("options", _build_options_model(), false))
                sub = joinpath(dir, name)
                write_simulation(sub, spec)
                back = load_simulation(sub; strict)
                d = spec_difference(spec, back; ignore = (:simdir,))
                isnothing(d) || @info "$name round trip: first difference: $d"
                @test isnothing(d)
                # Writing the loaded spec gives the same files.
                sub2 = joinpath(dir, name * "2")
                write_simulation(sub2, back)
                @test all(f -> read(joinpath(sub, f)) == read(joinpath(sub2, f)), readdir(sub))
            end
        end
    end

    @testset "mf6 runs the written model; ModflowGPU.run matches" begin
        if !isfile(BUILDER_MF6)
            @info "Skipping the builder mf6 run: mf6 not found at $BUILDER_MF6 (set REFERENCE_DIR or MF6)"
        else
            mktempdir() do dir
                spec = _build_coupling_rde()
                write_simulation(dir, spec)
                cmd = Cmd(`$BUILDER_MF6`; dir)
                out = read(pipeline(cmd; stderr = devnull), String)
                @test occursin("Normal termination", out)
                hds = open_head_file(joinpath(dir, "rde.hds"))
                h6 = vec(read_head(hds, length(hds)))
                act = h6 .!= 1.0e30  # heads of the active cells in user order = reduced nodes
                for_each_precision() do p
                    r = ModflowGPU.run(spec; backend = TEST_BACKEND, precision = p.preset, write_output = false)
                    dh = maximum(abs.(r.heads .- h6[act]))
                    @test dh < (p.T === Float64 ? 1.0e-9 : 1.0e-4)
                    @info "builder: coupling_rde built in memory vs mf6 6.8.2 on the written files, :$(p.preset): max |Δh| = $(round(dh; sigdigits = 3)) m"
                end
            end
            mktempdir() do dir  # mf6 accepts the other options the writer writes
                write_simulation(dir, _build_options_model())
                out = read(pipeline(Cmd(`$BUILDER_MF6`; dir); stderr = devnull), String)
                @test occursin("Normal termination", out)
            end
        end
    end

    @testset "validation" begin
        botm = fill(0.0, 3, 2, 1)
        @test_throws ArgumentError build_dis(; delr = 1.0, delc = [1.0], top = 1.0, botm)  # delc length
        @test_throws ArgumentError build_dis(; delr = -1.0, delc = 1.0, top = 1.0, botm)
        @test_throws ArgumentError build_dis(; delr = 1.0, delc = 1.0, top = NaN, botm)
        @test_throws MF6InputError build_dis(; delr = 1.0, delc = 1.0, top = -1.0, botm)  # thickness
        dis = build_dis(; delr = 1.0, delc = 1.0, top = 1.0, botm, idomain = [1 1; 1 1; 0 1])
        @test_throws ArgumentError build_npf(dis; k = [1.0, 2.0])  # 2 values, 1 layer, 6 cells
        @test_throws ArgumentError build_npf(dis; k = 0.0)
        @test_throws ArgumentError build_npf(dis; k = 1.0, bogus = true)
        @test_throws ArgumentError build_npf(dis; k = 1.0, icelltype = 0.5)
        @test_throws ArgumentError build_sto(dis; ss = 1.0, periods = [1 => :steady])
        @test_throws ArgumentError build_sto(dis; ss = 1.0, iconvert = 1)  # no sy
        @test_throws ArgumentError build_sto(dis; ss = 1.0, periods = [1 => :transient, 1 => :transient])
        @test_throws ArgumentError oc_record(:save, "FLOW")
        @test_throws ArgumentError build_boundary(:XYZ, dis; periods = [])
        @test_throws ArgumentError build_boundary(:CHD, dis; periods = [1 => (; cells = [(1, 1, 3)], values = [1.0])])  # inactive
        @test_throws ArgumentError build_boundary(:CHD, dis; periods = [1 => (; cells = [(1, 3, 1)], values = [1.0])])  # outside
        @test_throws ArgumentError build_boundary(:RIV, dis; periods = [1 => (; cells = [(1, 1, 1)], values = [1.0 2.0])])  # 3 columns
        @test_throws ArgumentError build_boundary(:WEL, dis; maxbound = 1, periods = [1 => (; cells = [1, 2], values = [1.0, 2.0])])
        @test_throws ArgumentError build_boundary(:WEL, dis; auxnames = ["a"], periods = [1 => (; cells = [1], values = [1.0])])  # no aux
        @test_throws ArgumentError build_boundary(:WEL, dis; auxmultname = "m", periods = [])
        @test_throws ArgumentError build_boundary(:RIV, dis; boundnames = true, periods = [1 => (; cells = [1], values = [1.0 1.0 0.0], boundnames = ["a b"])])
        @test_throws ArgumentError build_array_boundary(:WEL, dis; periods = [])
        @test_throws ArgumentError build_array_boundary(:RCH, dis; periods = [1 => (; irch = 2)])  # layer 2 of 1
        @test_throws ArgumentError build_array_boundary(:RCH, dis; periods = [1 => (; rate = 1.0)])
        @test_throws MF6InputError build_tdis(; perlen = [1.0], nstp = 0)
        @test_throws ArgumentError build_ims(; outer_maximum = 0)
        @test_throws ArgumentError build_ims(; linear_acceleration = :gmres)
        @test_throws ArgumentError build_ims(; models = ["x"], given = String[])
        npf, ic = build_npf(dis; k = 1.0), build_ic(dis; strt = 0.5)
        chd = build_boundary(:CHD, dis; periods = [1 => (; cells = [1], values = [0.5])])
        @test_throws ArgumentError build_model("a b"; dis, npf, ic)
        @test [b.name for b in build_model("m"; dis, npf, ic, boundaries = [chd, chd]).boundaries] == ["CHD-1", "CHD-2"]
        chdc = build_boundary(:CHD, dis; name = "c", periods = [1 => (; cells = [1], values = [0.5])])
        @test_throws ArgumentError build_model("m"; dis, npf, ic, boundaries = [chdc, chdc])
        m = build_model("m"; dis, npf, ic, boundaries = [build_boundary(:CHD, dis; periods = [4 => (; cells = [1], values = [0.5])])])
        @test_throws ArgumentError build_simulation(m; tdis = build_tdis(; perlen = [1.0, 1.0]))  # PERIOD 4 > NPER
        dis2 = build_dis(; delr = 1.0, delc = 1.0, top = 1.0, botm = fill(0.0, 2, 2, 1))
        @test_throws ArgumentError build_model("m"; dis = dis2, npf, ic)  # 6 vs 4 cells
    end

    # T6.9: DISV, DISU, OBS6 and GWF6-GWF6 exchanges in `write_simulation`; exchanges in the
    # builder (`build_exchange`).
    @testset "write → load round trip: DISV, DISU, OBS6, exchanges (reference examples)" begin
        # T6.10: advtidal and fhb have TS6 files.
        for ex in (
                "ex-gwf-u1disv", "ex-gwf-curvilin", "ex-gwf-rad-disu", "ex-gwf-maw-p03c", "ex-gwf-u1gwfgwf-s1", "ex-gwf-u1gwfgwf-s3",
                "ex-gwf-spbc", "ex-gwf-lgrv-lgr", "ex-gwf-advtidal", "ex-gwf-fhb",
            )
            src = reference_rundir(ex)
            if isnothing(src)
                @info "Skipping the $ex round trip: reference/runs/$ex not found"
                continue
            end
            mktempdir() do dir
                spec = load_simulation(src; strict = true)
                sub = joinpath(dir, "a")
                write_simulation(sub, spec)
                back = load_simulation(sub; strict = true)
                # `line` and the observations' `file`: where an observation was read.
                d = spec_difference(spec, back; ignore = (:simdir, :line, :file))
                isnothing(d) || @info "$ex round trip: first difference: $d"
                @test isnothing(d)
                @test [m.file for m in back.models] == [m.file for m in spec.models]
                sub2 = joinpath(dir, "b")
                write_simulation(sub2, back)
                @test all(f -> read(joinpath(sub, f)) == read(joinpath(sub2, f)), readdir(sub))
                # mf6 runs the written files and gives the reference heads.
                if isfile(BUILDER_MF6) && ex in ("ex-gwf-u1disv", "ex-gwf-rad-disu", "ex-gwf-u1gwfgwf-s1", "ex-gwf-spbc", "ex-gwf-advtidal", "ex-gwf-fhb")
                    out = read(pipeline(Cmd(`$BUILDER_MF6`; dir = sub); stderr = devnull), String)
                    @test occursin("Normal termination", out)
                    for m in spec.models
                        a = open_head_file(joinpath(sub, m.oc.head_file))
                        b = open_head_file(joinpath(src, m.oc.head_file))
                        @test length(a) == length(b)
                        @test read_head(a, length(a)) == read_head(b, length(b))
                    end
                end
            end
        end
    end

    # T6.10: TS6 and TAS6 files (test/models/ts_tas: several series per file, SFAC,
    # LINEAREND, a MULTIPLIER linked to a series, TAS on RCHA and EVTA); mf6 runs the
    # original and the written files to the same heads.
    @testset "write → load round trip: time series (ts_tas)" begin
        src = joinpath(@__DIR__, "..", "models", "ts_tas")
        mktempdir() do dir
            spec = load_simulation(src; strict = true)
            @test any(b -> !isempty(b.ts_files), only(spec.models).boundaries)
            @test any(b -> !isempty(b.tas_files), only(spec.models).boundaries)
            sub = joinpath(dir, "a")
            write_simulation(sub, spec)
            back = load_simulation(sub; strict = true)
            d = spec_difference(spec, back; ignore = (:simdir, :line, :file))
            isnothing(d) || @info "ts_tas round trip: first difference: $d"
            @test isnothing(d)
            sub2 = joinpath(dir, "b")
            write_simulation(sub2, back)
            @test all(f -> read(joinpath(sub, f)) == read(joinpath(sub2, f)), readdir(sub))
            if isfile(BUILDER_MF6)
                orig = joinpath(dir, "orig")
                cp(src, orig)
                for d in (orig, sub)
                    @test occursin("Normal termination", read(pipeline(Cmd(`$BUILDER_MF6`; dir = d); stderr = devnull), String))
                end
                hf = only(spec.models).oc.head_file
                a, b = open_head_file(joinpath(sub, hf)), open_head_file(joinpath(orig, hf))
                @test length(a) == length(b) > 1
                @test read_head(a, length(a)) == read_head(b, length(b))
            end
        end
    end

    @testset "build_exchange: two models, written, run by mf6 and ModflowGPU" begin
        function half(name, x0)
            d = build_dis(; delr = 50.0, delc = 50.0, top = 10.0, botm = fill(0.0, 4, 3, 1), xorigin = x0)
            chd = build_boundary(:CHD, d; periods = [1 => (; cells = [(1, i, x0 == 0 ? 1 : 4) for i in 1:3], values = fill(x0 == 0 ? 5.0 : 2.0, 3))])
            oc = build_oc(; head_file = "$name.hds", budget_file = "$name.cbc", periods = [1 => ["SAVE HEAD ALL", "SAVE BUDGET ALL"]])
            return build_model(name; dis = d, npf = build_npf(d; k = 3.0, save_specific_discharge = true), ic = build_ic(d; strt = 4.0), oc, boundaries = [chd], save_flows = true)
        end
        left, right = half("left", 0.0), half("right", 200.0)
        exg = build_exchange(
            left, right; cells1 = [(1, i, 4) for i in 1:3], cells2 = [(1, i, 1) for i in 1:3], ihc = 1, cl1 = 25.0, cl2 = 25.0,
            hwva = 50.0, aux = (; ANGLDEGX = 0.0, CDIST = 50.0), boundnames = ["a", "b", "c"], save_flows = true, print_flows = true,
        )
        @test exg.model1 == "LEFT" && exg.data.nodem1 == Int32[4, 8, 12] && exg.data.auxnames == ["ANGLDEGX", "CDIST"]
        sim = build_simulation(
            [left, right]; tdis = build_tdis(; perlen = 1.0), exchanges = [exg],
            ims = build_ims(; outer_dvclose = 1.0e-9, inner_dvclose = 1.0e-10, inner_rclose = 1.0e-7)
        )
        @test length(sim.exchanges) == 1
        @test_throws ArgumentError build_simulation([left]; tdis = build_tdis(; perlen = 1.0), exchanges = [exg])
        @test_throws ArgumentError build_exchange(left, right; cells1 = [(1, 1, 4)], cells2 = [(1, 1, 1), (1, 2, 1)], ihc = 1, cl1 = 1.0, cl2 = 1.0, hwva = 1.0)
        @test_throws ArgumentError build_exchange(left, right; cells1 = [(1, 1, 4)], cells2 = [(1, 1, 1)], ihc = 3, cl1 = 1.0, cl2 = 1.0, hwva = 1.0)
        mktempdir() do dir
            write_simulation(dir, sim)
            back = load_simulation(dir; strict = true)
            d = spec_difference(sim, back; ignore = (:simdir,))
            isnothing(d) || @info "build_exchange round trip: first difference: $d"
            @test isnothing(d)
            if isfile(BUILDER_MF6)
                out = read(pipeline(Cmd(`$BUILDER_MF6`; dir); stderr = devnull), String)
                @test occursin("Normal termination", out)
                h6 = vcat((vec(read_head(open_head_file(joinpath(dir, "$n.hds")), 1)) for n in ("left", "right"))...)
                for_each_precision() do p
                    r = ModflowGPU.run(sim; backend = TEST_BACKEND, precision = p.preset, write_output = false)
                    dh = maximum(abs.(r.heads .- h6))
                    @test dh < (p.T === Float64 ? 1.0e-9 : 1.0e-4)
                    @info "build_exchange: two models built in memory vs mf6 6.8.2 on the written files, :$(p.preset): max |Δh| = $(round(dh; sigdigits = 3)) m"
                end
            end
        end
    end

    # T9.11. `TRANSPORT_SIM` has every package of GWT; without its time series and observations, which the builder does not have.
    @testset "a transport model in memory == from files, and against mf6" begin
        files = transport_files(
            "trans.nam" => ("  OBS6  trans.obs\n" => ""), "trans.cnc" => ("  OBS6 FILEIN trans.cnc.obs\n" => ""),
            "trans.wel.spc" => ("  TS6 FILEIN trans.wel.spc.ts\n" => ""), "trans.wel.spc" => ("wellconc" => "4.0"),
        )
        idomain = ones(Int, 5, 3)
        idomain[5, 1] = 0
        dis(file) = build_dis(; delr = 10.0, delc = 10.0, top = 10.0, botm = zeros(5, 3, 1), idomain, length_units = :meters, file)
        d = dis("flow.dis")
        save = [1 => ["SAVE HEAD ALL", "SAVE BUDGET ALL"]]
        tight = (; print_option = :summary, outer_dvclose = 1.0e-8, outer_maximum = 100, inner_maximum = 200, inner_dvclose = 1.0e-9, inner_rclose = 1.0e-9, linear_acceleration = :bicgstab)
        flow = build_model(
            "flow"; dis = d, npf = build_npf(d; k = 5.0, save_specific_discharge = true, save_saturation = true), ic = build_ic(d; strt = 10.0), save_flows = true,
            oc = build_oc(; head_file = "flow.hds", budget_file = "flow.cbc", periods = save),
            boundaries = [
                build_boundary(
                    :CHD, d; auxnames = ["concentration", "other"], file = "flow.chd",
                    periods = [1 => (; cells = [(1, 1, 1), (1, 3, 5)], values = [11.0, 10.0], aux = [35.0 1.0; 0.0 2.0])],
                ),
                build_boundary(:WEL, d; file = "flow.wel", periods = [1 => (; cells = [(1, 2, 2), (1, 2, 4)], values = [1.0, -0.5]), 2 => (; cells = [(1, 2, 2)], values = [2.0])]),
                build_array_boundary(:RCH, d; file = "flow.rcha", periods = [1 => (; recharge = 1.0e-3)]),
            ],
        )
        d = dis("trans.dis")
        format = ModflowGPU.PrintFormat(5, 12, 4, "GENERAL")
        common = (; sorption = :freundlich, decay_order = :first_order, save_flows = true)
        spc = build_spc(; maxbound = 3, print_input = true, periods = [1 => [7.0, 8.0], 2 => [1 => 4.0]], file = "trans.wel.spc")
        rch = build_spc(d; print_input = true, periods = [2 => reshape(1.0:15.0, 5, 3)], file = "trans.rch.spc")
        parts = (;
            dis = d, ic = build_ic(d; strt = 0.5), fmi = build_fmi(; save_flows = true, flow_imbalance_correction = true),
            mst = build_mst(
                d; common..., porosity = 0.01 .* (10:24), decay = 0.01, decay_sorbed = 0.02, bulk_density = 1.6, distcoef = 0.1, sp2 = 0.7,
                sorbate_file = "trans.mst.sorbate",
            ),
            adv = build_adv(; scheme = :tvd, ats_percel = 0.5), dsp = build_dsp(d; diffc = 1.0e-4, alh = 1.0, ath1 = 0.1, xt3d = :off),
            ssm = build_ssm(["wel-1" => spc, "rch-1" => rch, "chd-1" => "concentration"]; mixed = ["wel-1"], print_flows = true, save_flows = true),
            ist = build_ist(
                d; common..., porosity = 0.3, volfrac = 0.25, zetaim = 0.05, cim = 0.6, decay = 0.03, decay_sorbed = 0.04, bulk_density = 1.7, distcoef = 0.2, sp2 = 0.8,
                budget_file = "trans.ist.bud", budgetcsv_file = "trans.ist.csv", cim_file = "trans.ist.cim", cim_print_format = format, sorbate_file = "trans.ist.sorbate",
                file = "trans.ist",
            ),
            boundaries = [
                build_boundary(:SRC, d; highest_saturated = true, file = "trans.src", periods = [2 => (; cells = [(1, 1, 2)], values = [0.25])]),
                build_boundary(
                    :CNC, d; auxnames = ["mult"], auxmultname = "mult", boundnames = true, file = "trans.cnc",
                    periods = [1 => (; cells = [(1, 3, 1)], values = [2.0], aux = [1.5;;], boundnames = ["inlet"])],
                ),
            ],
            oc = build_oc(;
                concentration_file = "trans.ucn", budget_file = "trans.cbc", head_print_format = format,
                periods = [1 => ["SAVE CONCENTRATION ALL", "SAVE BUDGET LAST", "PRINT CONCENTRATION LAST"]],
            ),
        )
        trans(; kw...) = build_transport_model("trans"; print_input = true, save_flows = true, parts..., kw...)
        simulation(models...; kw...) = build_simulation(
            models; tdis = build_tdis(; perlen = [1.0, 5.0, 5.0], nstp = [1, 5, 5], time_units = :days, file = "sim.tdis"), ims = build_ims(; tight...),
            transport_ims = build_ims(; tight...), exchanges = [build_exchange(flow, trans())], kw...,
        )
        sim = simulation(flow, trans())
        mktempdir() do tmp
            read_back(dir, spec) = load_simulation(write_simulation(joinpath(tmp, dir), spec))
            loaded = load_simulation(write_files(mkpath(joinpath(tmp, "files")), files))
            # The files name the packages in another order, and `given` has the keywords of IMS in the order of the file.
            @test isnothing(spec_difference(sim, loaded; ignore = (:simdir, :packages, :given, :id)))
            @test isnothing(spec_difference(sim, read_back("built", sim); ignore = (:simdir,)))
            if isfile(BUILDER_MF6)
                _run_mf6(joinpath(tmp, "built"))
                for_each_precision() do p
                    out = joinpath(tmp, String(p.preset))
                    run_simulation(sim; backend = TEST_BACKEND, precision = p.preset, outdir = out)
                    limit = p.T === Float64 ? 1.0e-8 : 1.0e-5
                    for f in ("trans.ucn", "trans.ist.cim", "trans.mst.sorbate", "trans.ist.sorbate")
                        dc = dependent_file_difference(joinpath(tmp, "built", f), joinpath(out, f); time_rtol = 1.0e-5)
                        dc < limit || @info "built transport model, :$(p.preset): $f" dc
                        @test dc < limit
                    end
                end
            end
        end

        # What MF6 rejects, with its message.
        message(f) = try
            f()
            ""
        catch e
            e isa MF6InputError ? e.msg : rethrow()
        end
        @test occursin("DISTCOEF must be specified", message(() -> build_mst(d; porosity = 0.1, sorption = :linear, bulk_density = 1.0)))
        @test occursin("DECAY_SORBED not provided", message(() -> build_ist(d; porosity = 0.1, volfrac = 0.1, zetaim = 0.1, decay_order = :zero_order, decay = 0.1)))
        @test occursin("ALH and ATH1 are required", message(() -> build_dsp(d; alh = 1.0)))
        @test occursin("BNDNO 4 on row 1", message(() -> build_spc(; maxbound = 3, periods = [1 => [4 => 1.0]])))
        @test occursin("DECAY must be activated consistently", message(() -> trans(; mst = build_mst(d; porosity = 0.1))))
        @test occursin("there is no SSM package", message(() -> simulation(flow, trans(; ssm = nothing))))
        @test occursin("Flow package cannot be found: DRN-1", message(() -> simulation(flow, trans(; ssm = build_ssm(["drn-1" => "c"])))))
        @test occursin("Auxiliary name cannot be found: C", message(() -> simulation(flow, trans(; ssm = build_ssm(["chd-1" => "c"])))))
        # `ssm_ar` runs in the order of the models: no auxiliary variables yet.
        @test occursin("Auxiliary name cannot be found: CONCENTRATION", message(() -> simulation(trans(), flow)))
        @test occursin("MAXBOUND set less than", message(() -> simulation(flow, trans(; ssm = build_ssm(["wel-1" => build_spc(; periods = [1 => [7.0]])])))))
        @test occursin("Use list-based SPC6 input instead", message(() -> simulation(flow, trans(; ssm = build_ssm(["wel-1" => rch])))))
        @test occursin("does not detect any boundary flows", message(() -> simulation(flow, trans(; fmi = nothing); exchanges = [])))
        @test occursin("FLOWTYPE", message(() -> simulation(flow, trans(); exchanges = [])))
        ims(m) = build_ims(; models = [m], tight...)
        @test occursin("must be solved by a different IMS", message(() -> simulation(flow, trans(); ims = [ims("trans"), ims("flow")], transport_ims = nothing)))
        @test isempty(message(() -> simulation(flow, trans(); ims = [ims("flow"), ims("trans")], transport_ims = nothing)))
        other = build_transport_model("trans"; parts..., dis = build_dis(; delr = 100.0, delc = 100.0, top = 10.0, botm = zeros(5, 3, 1)))
        @test occursin("do not have the same discretization", message(() -> simulation(flow, other)))
        @test_throws ArgumentError build_model("flow"; dis = d, npf = build_npf(d; k = 1.0), ic = build_ic(d; strt = 0.0), boundaries = parts.boundaries)
        @test_throws ArgumentError build_transport_model("trans"; parts..., oc = build_oc(; periods = [1 => ["SAVE HEAD ALL"]]))
    end

    @testset "build_exchange: two transport models" begin
        function pair(name, x0)
            d = build_dis(; delr = 50.0, delc = 50.0, top = 10.0, botm = fill(0.0, 4, 3, 1), xorigin = x0)
            chd = build_boundary(:CHD, d; auxnames = ["c"], periods = [1 => (; cells = [(1, i, x0 == 0 ? 1 : 4) for i in 1:3], values = fill(x0 == 0 ? 5.0 : 2.0, 3), aux = fill(10.0, 3))])
            flow = build_model("$name-f"; dis = d, npf = build_npf(d; k = 3.0), ic = build_ic(d; strt = 4.0), boundaries = [chd])
            oc = build_oc(; concentration_file = "$name.ucn", periods = [1 => ["SAVE CONCENTRATION ALL"]])
            return flow, build_transport_model(
                    "$name-t"; dis = d, mst = build_mst(d; porosity = 0.2), ic = build_ic(d; strt = x0 == 0 ? 0.0 : 1.0), adv = build_adv(), dsp = build_dsp(d; alh = 5.0, ath1 = 0.5),
                    ssm = build_ssm(["chd-1" => "c"]), oc,
                )
        end
        (f1, t1), (f2, t2) = pair("left", 0.0), pair("right", 200.0)
        flow = build_exchange(
            f1, f2; cells1 = [(1, i, 4) for i in 1:3], cells2 = [(1, i, 1) for i in 1:3], ihc = 1, cl1 = 25.0, cl2 = 25.0, hwva = 50.0, aux = (; ANGLDEGX = 0.0, CDIST = 50.0),
        )
        exchanges = [build_exchange(f1, t1), flow, build_exchange(f2, t2), build_exchange(t1, t2, flow; adv_scheme = :tvd)]
        tight = (; outer_dvclose = 1.0e-9, inner_dvclose = 1.0e-10, inner_rclose = 1.0e-9, linear_acceleration = :bicgstab)
        simulation(exchanges) = build_simulation([f1, t1, f2, t2]; tdis = build_tdis(; perlen = 200.0, nstp = 4), ims = build_ims(; tight...), transport_ims = build_ims(; tight...), exchanges)
        sim = simulation(exchanges)
        @test only(sim.transport_exchanges).id == 4 && [x.id for x in sim.flow_transport] == [1, 3]
        @test_throws "Cannot find GWF-GWF exchange" simulation(exchanges[[1, 3, 4]])
        mktempdir() do dir
            write_simulation(dir, sim)
            @test isnothing(spec_difference(sim, load_simulation(dir); ignore = (:simdir,)))
            isfile(BUILDER_MF6) || return
            _run_mf6(dir)
            for_each_precision() do p
                mktempdir() do out
                    run_simulation(sim; backend = TEST_BACKEND, precision = p.preset, outdir = out)
                    dc = maximum(n -> dependent_file_difference(joinpath(dir, "$n.ucn"), joinpath(out, "$n.ucn"); time_rtol = 1.0e-5), ("left", "right"))
                    @test dc < (p.T === Float64 ? 1.0e-8 : 1.0e-5)
                end
            end
        end
    end

    @testset "build_buy" begin
        # Salt water on the right, fresh water from the left.
        d = build_dis(; delr = 5.0, delc = 1.0, top = 10.0, botm = [10.0 - 2k for _ in 1:10, _ in 1:1, k in 1:5])
        ghb = build_boundary(:GHB, d; auxnames = ["salt"], periods = [1 => (; cells = [(k, 1, 10) for k in 1:5], values = repeat([10.0 5.0], 5), aux = fill(35.0, 5))])
        wel = build_boundary(:WEL, d; auxnames = ["salt"], periods = [1 => (; cells = [(k, 1, 1) for k in 1:5], values = fill(0.02, 5), aux = fill(0.0, 5))])
        buy = build_buy(["trans" => (; drhodc = 25 / 35, auxname = "salt")]; density_file = "flow.density")
        flow = build_model("flow"; dis = d, npf = build_npf(d; k = 2.0), ic = build_ic(d; strt = 10.0), boundaries = [wel, ghb], buy)
        trans = build_transport_model(
            "trans"; dis = d, mst = build_mst(d; porosity = 0.2), ic = build_ic(d; strt = 35.0), adv = build_adv(), dsp = build_dsp(d; diffc = 0.1), ssm = build_ssm(["wel-1" => "salt", "ghb-1" => "salt"]),
            oc = build_oc(; concentration_file = "trans.ucn", periods = [1 => ["SAVE CONCENTRATION ALL"]]),
        )
        tight = (; outer_dvclose = 1.0e-9, inner_dvclose = 1.0e-10, inner_rclose = 1.0e-9, linear_acceleration = :bicgstab)
        simulation(f, t = trans) = build_simulation([f, t]; tdis = build_tdis(; perlen = 200.0, nstp = 10), ims = build_ims(; tight...), transport_ims = build_ims(; tight...), exchanges = [build_exchange(f, t)])
        sim = simulation(flow)
        @test_throws "species" build_buy(["trans" => (; crhoref = 0.0)])
        @test_throws "NRHOSPECIES" build_buy([])
        other = build_model("flow"; dis = d, npf = build_npf(d; k = 2.0), ic = build_ic(d; strt = 10.0), boundaries = [wel, ghb], buy = build_buy(["salt" => 0.7]))
        @test_throws ArgumentError simulation(other)
        mktempdir() do dir
            write_simulation(dir, sim)
            @test isnothing(spec_difference(sim, load_simulation(dir); ignore = (:simdir,)))
            isfile(BUILDER_MF6) || return
            _run_mf6(dir)
            for_each_precision() do p
                mktempdir() do out
                    run_simulation(sim; backend = TEST_BACKEND, precision = p.preset, outdir = out)
                    @test dependent_file_difference(joinpath(dir, "trans.ucn"), joinpath(out, "trans.ucn"); time_rtol = 1.0e-5) < (p.T === Float64 ? 1.0e-7 : 1.0e-4)
                end
            end
        end
    end

    @testset "write → load round trip: transport models" begin
        for files in (TRANSPORT_SIM, gwtgwt_files(), transport_files("trans.dis" => ("BEGIN options" => "BEGIN options\n  EXPORT_ARRAY_ASCII"); files = core_transport_files()), _by_files(; nper = 1, buy = "HHFORMULATION_RHS"))
            mktempdir() do tmp
                orig = write_files(mkpath(joinpath(tmp, "orig")), files)
                spec, sub = load_simulation(orig), joinpath(tmp, "written")
                write_simulation(sub, spec)
                @test isnothing(spec_difference(spec, load_simulation(sub); ignore = (:simdir, :line, :file)))
                isfile(BUILDER_MF6) || return
                # mf6 gives the same results, observations and exported arrays.
                foreach(_run_mf6, (orig, sub))
                for f in filter(endswith(r"\.(ucn|hds|cim|sorbate|csv|txt)"), readdir(orig))
                    @test read(joinpath(orig, f)) == read(joinpath(sub, f))
                end
                @test count(endswith(".txt"), readdir(sub)) == length(filter(endswith(".txt"), readdir(orig)))
            end
        end
    end
end
