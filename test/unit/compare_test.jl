# Comparison helpers of phases 9-11 (test/compare.jl), the reversed flow files of
# validation/reverse_flow_files.jl and the reference runs of T9.0.

module ReverseFlowFiles
    include(joinpath(@__DIR__, "..", "..", "validation", "reverse_flow_files.jl"))
end

@testset "compare: concentration and temperature" begin
    ref = [0.0, 1.0, 4.0, ModflowGPU.HNOFLO]
    @test dependent_difference(ref, ref) == 0
    ours = [0.0, 1.0, 4.004, ModflowGPU.HNOFLO]
    @test dependent_difference(ref, ours) ≈ 0.001
    @test dependent_difference(ref .+ [2, 2, 2, 0], ours .+ [2, 2, 2, 0]; scale = :range) ≈ 0.001
    @test dependent_difference(ref, [0.0, 1.0, 4.0, 0.0]) == Inf
    @test dependent_difference(ref, [NaN, 1.0, 4.0, ModflowGPU.HNOFLO]) == Inf
    @test dependent_difference(zeros(2), [0.0, 0.5]) == 0.5
    @test dependent_difference(ref, ref[1:3]) == Inf
    mktempdir() do dir
        layout = ModflowGPU.OutputLayout(:dis, 4, 1, 1)
        write(name, values, text) = open(joinpath(dir, name), "w") do io
            ModflowGPU.write_head_record(io, layout, values; kstp = 1, kper = 1, pertim = 1.0, totim = 1.0, text)
        end
        write("a.ucn", ref, "CONCENTRATION")
        write("b.ucn", ours, "CONCENTRATION")
        write("c.ucn", ref, "TEMPERATURE")
        f(n) = joinpath(dir, n)
        @test dependent_file_difference(f("a.ucn"), f("a.ucn")) == 0
        @test dependent_file_difference(f("a.ucn"), f("b.ucn")) ≈ 0.001
        @test dependent_file_difference(f("a.ucn"), f("c.ucn")) == Inf
        # the scale is that of the whole file: 20 to 30 degrees, after a uniform first array
        function write2(name, first)
            return open(joinpath(dir, name), "w") do io
                for (k, v) in enumerate((first, [20.0, 25.0, 30.0, 20.0]))
                    ModflowGPU.write_head_record(
                        io, layout, v; kstp = k, kper = 1, pertim = Float64(k), totim = Float64(k), text = "TEMPERATURE",
                    )
                end
            end
        end
        write2("d.ucn", fill(20.0, 4))
        write2("e.ucn", [20.001, 20.0, 20.0, 20.0])
        @test dependent_file_difference(f("d.ucn"), f("e.ucn"); scale = :range) ≈ 1.0e-4
    end
end

"A budget file of one time step with transport terms."
function _write_transport_budget(path, storage, source)
    kw = (; kstp = 1, kper = 1, delt = 1.0, pertim = 1.0, totim = 1.0)
    open(path, "w") do io
        ModflowGPU.write_budget_array(io, "FLOW-JA-FACE", [5.0, -5.0]; kw..., dims = (2, 1, 1))
        ModflowGPU.write_budget_array(io, "STORAGE-AQUEOUS", storage; kw..., dims = (2, 1, 1))
        list = ModflowGPU.BudgetList([1, 2], [1, 2], source)
        ModflowGPU.write_budget_list(
            io, "SOURCE-SINK MIX", list; kw..., dims = (2, 1, 1),
            modelnam1 = "GWT", paknam1 = "GWT", modelnam2 = "GWT", paknam2 = "SSM",
        )
    end
    return path
end

@testset "compare: budgets with transport terms" begin
    mktempdir() do dir
        a = _write_transport_budget(joinpath(dir, "a.cbc"), [-1.0, -3.0], [4.0, 0.0])
        b = _write_transport_budget(joinpath(dir, "b.cbc"), [-1.0, -3.0], [4.004, 0.0])
        t = budget_totals(a)
        @test t == Dict((1, 1, "STORAGE-AQUEOUS", "") => (0.0, 4.0), (1, 1, "SOURCE-SINK MIX", "SSM") => (4.0, 0.0))
        @test budget_file_difference(a, a) == 0
        @test budget_file_difference(a, b) ≈ 0.001
        c = _write_transport_budget(joinpath(dir, "c.cbc"), [0.0, 0.0], [4.0, 0.0])
        @test budget_file_difference(a, c) ≈ 1.0
    end
end

@testset "compare: particle tracks" begin
    header = "kper,kstp,imdl,iprp,irpt,ilay,icell,izone,istatus,ireason,trelease,t,x,y,z,name"
    row(irpt, cell, t, x) = "1,1,1,1,$irpt,1,$cell,0,1,1,0.0,$t,$x,1.0,0.5,"
    mktempdir() do dir
        file(name, rows) = write_input(dir, name, join([header; rows], "\n") * "\n")
        a = read_tracks(file("a.csv", [row(1, 1, 0.0, 0.0), row(2, 1, 0.0, 0.0), row(1, 2, 10.0, 5.0)]))
        @test [(r.irpt, r.t) for r in a] == [(1, 0.0), (1, 10.0), (2, 0.0)]
        # another order of the rows in the file
        b = read_tracks(file("b.csv", [row(2, 1, 0.0, 0.0), row(1, 1, 0.0, 0.0), row(1, 2, 10.0001, 5.001)]))
        d = track_difference(a, b; cellsize = 10.0)
        @test d.same_events && d.first_mismatch == 0
        @test d.position ≈ 1.0e-4
        @test d.time ≈ 1.0e-5
        c = read_tracks(file("c.csv", [row(1, 1, 0.0, 0.0), row(1, 3, 10.0, 5.0), row(2, 1, 0.0, 0.0)]))
        @test track_difference(a, c; cellsize = 10.0).first_mismatch == 2
        @test track_difference(a, a[1:2]; cellsize = 10.0).first_mismatch == 3
    end
end

@testset "compare: reversed flow files" begin
    mktempdir() do dir
        hds, cbc = joinpath(dir, "f.hds"), joinpath(dir, "f.cbb")
        layout = ModflowGPU.OutputLayout(:dis, 2, 1, 2)
        # two periods: one step of 10, then steps of 2 and 3
        times = [(1, 1, 10.0, 10.0, 10.0), (1, 2, 2.0, 2.0, 12.0), (2, 2, 3.0, 5.0, 15.0)]
        open(hds, "w") do h
            open(cbc, "w") do c
                for (i, (kstp, kper, delt, pertim, totim)) in enumerate(times)
                    ModflowGPU.write_head_record(h, layout, i .* [1.0, 2, 3, 4]; kstp, kper, pertim, totim)
                    kw = (; kstp, kper, delt, pertim, totim)
                    ModflowGPU.write_budget_array(c, "FLOW-JA-FACE", i .* [1.0, -1.0]; kw..., dims = (2, 1, 1))
                    list = ModflowGPU.BudgetList([1], [1], [Float64(i)], fill(0.5, 1, 1))
                    ModflowGPU.write_budget_list(
                        c, "WEL", list; kw..., dims = (2, 1, 2), modelnam1 = "GWF",
                        paknam1 = "GWF", modelnam2 = "GWF", paknam2 = "WEL", auxtxt = ["IFACE"],
                    )
                end
            end
        end
        rhds = ReverseFlowFiles.reverse_head_file(hds, joinpath(dir, "b.hds"))
        rcbc = ReverseFlowFiles.reverse_budget_file(cbc, joinpath(dir, "b.cbb"))
        h = ModflowGPU.open_head_file(rhds)
        @test [(s.kstp, s.kper, s.pertim, s.totim) for s in h.steps] ==
            [(1, 1, 3.0, 3.0), (2, 1, 5.0, 5.0), (1, 2, 10.0, 15.0)]
        @test vec(ModflowGPU.read_head(h, 1)) == 3 .* [1.0, 2, 3, 4]
        b = ModflowGPU.open_budget_file(rcbc)
        @test ModflowGPU.budget_kstpkper(b) == [(1, 1), (2, 1), (1, 2)]
        @test [r.delt for r in b.records] == [3.0, 3.0, 2.0, 2.0, 10.0, 10.0]
        @test ModflowGPU.read_budget(b, 1) == [-3.0, 3.0]
        wel = ModflowGPU.read_budget(b, 2)
        @test wel.q == [-3.0] && wel.aux == fill(0.5, 1, 1)
        # reversing twice gives the original files
        @test read(ReverseFlowFiles.reverse_head_file(rhds, joinpath(dir, "c.hds"))) == read(hds)
        @test read(ReverseFlowFiles.reverse_budget_file(rcbc, joinpath(dir, "c.cbb"))) == read(cbc)
    end
end

@testset "compare: reference runs of the cases and autotests" begin
    validation = joinpath(@__DIR__, "..", "..", "validation")
    closures = TOML.parsefile(joinpath(validation, "closures.toml"))
    inventory = TOML.parsefile(joinpath(validation, "examples.toml"))
    autotests = TOML.parsefile(joinpath(validation, "autotests.toml"))["autotests"]
    # every case and autotest case has a reference run or a reason
    cases = union(keys(inventory["cases"]), keys(inventory["test_models"]))
    @test Set(keys(closures["cases"])) == cases
    wanted = Set((t, c) for (t, v) in autotests for c in keys(get(v, "cases", Dict())))
    have = Set((t, c) for (t, v) in closures["autotests"] for c in keys(v))
    @test have == wanted
    runs = [collect(values(closures["cases"])); [r for v in values(closures["autotests"]) for r in values(v)]]
    @test all(r -> r["reference_mode"] == "none" ? !isempty(r["reason"]) : haskey(r, "path"), runs)
    present = [r for r in runs if haskey(r, "path") && isdir(joinpath(REFERENCE_DIR, r["path"]))]
    if isempty(present)
        @info "Skipping the checks on the reference runs of T9.0: none under $REFERENCE_DIR (validation/run_reference.jl)"
    else
        counts = Dict(:dependent => 0, :budget => 0, :tracks => 0)
        for r in present
            for (root, _, files) in walkdir(joinpath(REFERENCE_DIR, r["path"])), f in files
                path = joinpath(root, f)
                if endswith(f, ".ucn") && filesize(path) > 0
                    @test dependent_file_difference(path, path) == 0
                    counts[:dependent] += 1
                end
            end
        end
        @info "Reference runs of T9.0: $(length(present)) of $(length(runs)) present, $(counts[:dependent]) concentration and temperature files read"
        # a transport budget and a track file of an example
        case(name) = joinpath(REFERENCE_DIR, closures["cases"][name]["path"])
        d = case("ex-gwt-mt3dms-p01a")
        if isdir(d)
            cbc = joinpath(d, "gwt-p01-mf6.cbc")
            @test ("STORAGE-AQUEOUS" in (k[3] for k in keys(budget_totals(cbc))))
            @test budget_file_difference(cbc, cbc) == 0
            lst = joinpath(d, "gwt-p01-mf6.lst")
            @test listing_budget_difference(lst, lst) == 0
        end
        d = case("ex-prt-mp7-p01")
        if isdir(d)
            tracks = read_tracks(joinpath(d, "prt", "mp7-p01-prt.trk.csv"))
            @test length(tracks) == 77724
            @test track_difference(tracks, tracks; cellsize = 1.0).same_events
        end
    end
end
