# Variable density: BUY6 (T9.14), against mf6 on small vertical sections with two species, and against libmf6. The runs of MF6's own test
# models are in parity/transport_test.jl (`DENSITY_CASES`).
using Serialization: deserialize
using ModflowGPU: MF6InputError

"The largest differences between the files in `ours` and `ref`: heads (m), concentrations and densities (relative), budget terms and the flows between cells (relative)."
function _by_differences(ref, ours; time_rtol = 1.0e-12)
    d = Dict(:heads => 0.0, :conc => 0.0, :density => 0.0, :budget => 0.0, :flowja => 0.0, :spdis => 0.0)
    for f in readdir(ref)
        a, b = joinpath(ref, f), joinpath(ours, f)
        if endswith(f, ".hds")
            x, y = open_head_file(a), open_head_file(b)
            @test length(x) == length(y)
            d[:heads] = max(d[:heads], maximum(i -> maximum(abs, read_head(x, i) .- read_head(y, i)), 1:length(x)))
        elseif endswith(f, r"\.(ucn|density)")
            k = endswith(f, ".ucn") ? :conc : :density
            d[k] = max(d[k], dependent_file_difference(a, b; time_rtol))
        elseif endswith(f, ".cbc") && startswith(f, "flow")
            d[:budget] = max(d[:budget], budget_file_difference(a, b))
            x, y = ModflowGPU.open_budget_file(a), ModflowGPU.open_budget_file(b)
            @test [(r.kstp, r.kper, r.text) for r in x.records] == [(r.kstp, r.kper, r.text) for r in y.records]
            for (i, r) in enumerate(x.records)
                u, v = read_budget(x, i), read_budget(y, i)
                worst(p, q) = maximum(abs, p .- q) / maximum(abs, p)
                strip(r.text) == "FLOW-JA-FACE" && (d[:flowja] = max(d[:flowja], worst(u, v)))
                strip(r.text) == "DATA-SPDIS" && (d[:spdis] = max(d[:spdis], worst(u.aux, v.aux)))
            end
        end
    end
    return d
end

"Run the files with mf6 and in the presets, and compare; `loose`: a factor for the limits of the flows, `level`: how far the heads may be off (m)."
function _by_against_mf6(f, files, name; presets = TEST_PRESETS, loose = 1.0, level = 0.0)
    isfile(RUN_MF6) || return @info "Skipping $name against mf6: mf6 not found at $RUN_MF6"
    mktempdir() do tmp
        dir = write_files(mkpath(joinpath(tmp, "m")), files)
        _run_mf6(dir)
        for_each_precision(; presets) do p
            out = joinpath(tmp, String(p.preset))
            r = run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = out)
            d = _by_differences(dir, out; time_rtol = p.T === Float32 ? 1.0e-5 : 1.0e-12)
            @info "BUY6, $name, :$(p.preset): " * join(("$k $(round(d[k]; sigdigits = 2))" for k in (:heads, :conc, :density, :budget, :flowja, :spdis)), ", ")
            head, relative = p.T === Float32 ? (1.0e-3, 1.0e-4) : (1.0e-7, 1.0e-6)
            @test r.converged
            @test d[:heads] < max(head, level)
            @test all(k -> d[k] < (k in (:flowja, :spdis, :budget) ? loose : 1) * relative, (:conc, :density, :budget, :flowja, :spdis))
            f(dir, out, p)
        end
    end
    return nothing
end
_by_against_mf6(files::Dict, name; kw...) = _by_against_mf6((_...) -> nothing, files, name; kw...)

test_model_selected("buy_variants") && @testset "BUY6 against mf6" begin
    variants = [
        # The elevations are 4000 m: in the density terms they appear only as differences (docs/dev/precision.md).
        ("confined, 4000 m", (; z0 = 4000.0), 1.0),
        ("HHFORMULATION_RHS, no auxiliary variables, MXITER", (; buy = "HHFORMULATION_RHS", aux = "", mxiter = 3), 1.0),
        ("convertible, ATS", (; cells = :convertible, ats = true), 1.0),
        ("convertible, VARIABLECV, HHFORMULATION_RHS", (; cells = :convertible, npf = "VARIABLECV DEWATERED", buy = "HHFORMULATION_RHS"), 1.0),
        ("NEWTON", (; cells = :newton, npf = "HIGHEST_CELL_SATURATION"), 1.0),
        ("HFB6", (; barrier = true, z0 = 4000.0), 1.0),
        # The two rows of a barrier have different flows, on this grid also different conductances (src/gwf/buy.jl).
        ("HFB6, convertible", (; barrier = true, cells = :convertible), 1.0),
        ("HFB6, convertible, HHFORMULATION_RHS", (; barrier = true, cells = :convertible, buy = "HHFORMULATION_RHS"), 1.0),
        # No boundary and no storage: the heads are defined up to a level, and only the density moves the water.
        ("closed box", (; closed = true), 1.0),
        ("three models, 4000 m", (; cuts = [5, 9], cells = :convertible, z0 = 4000.0), 5.0),
        ("two models, NEWTON", (; cuts = [6], cells = :newton, exchange = "NEWTON"), 5.0),
    ]
    # In both presets, except where that only compiles the same terms again: of NEWTON and the exchanges one model in each.
    once = Dict("NEWTON" => (:double,), "three models, 4000 m" => (:double,), "two models, NEWTON" => (:single,))
    for (name, options, loose) in variants
        @testset "$name" begin
            closed = get(options, :closed, false)
            _by_against_mf6(_by_files(; options...), name; loose, level = closed ? 0.1 : 0.0, presets = get(once, name, TEST_PRESETS)) do _, out, p
                # The level stays that of STRT, 10.2 m, on average (weighted with 1/ρ: `remove_level!`).
                closed || return
                h = read_head(open_head_file(joinpath(out, "flow.hds")), 1)
                @test sum(h) / length(h) ≈ 10.2 atol = 1.0e-4
            end
        end
    end
    @testset "two formulations in one solution" begin
        # The two halves of the section, apart.
        files = _by_files(; cuts = [6], cells = :convertible)
        files["mfsim.nam"] = replace(files["mfsim.nam"], r"  GWF6-GWF6.*\n|  GWT6-GWT6.*\n" => "")
        files["flow2.buy"] = replace(files["flow2.buy"], "DENSEREF" => "HHFORMULATION_RHS\n  DENSEREF")
        _by_against_mf6(files, "two formulations"; presets = (:double,))
    end
end

test_model_selected("buy_unit") && @testset "BUY6: the coupling, the solver and the backends" begin
    mktempdir() do tmp
        files = _by_files(; nper = 2)
        dir = write_files(mkpath(joinpath(tmp, "m")), files)
        for_each_precision() do p
            run(d, sub; kw...) = (out = joinpath(tmp, "$sub-$(p.preset)"); (run_simulation(d; backend = TEST_BACKEND, precision = p.preset, outdir = out, kw...), out))
            a, out = run(dir, "ours")
            @test a.converged
            # CG in the IMS file, which MF6 accepts: the matrix is not symmetric, so the engine takes BiCGSTAB.
            cg = write_files(mkpath(joinpath(tmp, "cg-$(p.preset)")), merge(files, Dict("flow.ims" => replace(files["flow.ims"], "BICGSTAB" => "CG"))))
            b, outcg = run(cg, "cg-out")
            @test b.converged && read(joinpath(out, "flow.hds")) == read(joinpath(outcg, "flow.hds"))
            # The stepping API: the density is that of the concentrations at the start of the step.
            s = initialize(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false)
            f, ρ = open_head_file(joinpath(out, "flow.hds")), ModflowGPU.open_head_file(joinpath(out, "flow.density"))
            for k in 1:length(f)
                c1, c2 = Float64.(get_value(s, "SALT/X")), Float64.(get_value(s, "OTHER/X"))
                prepare_time_step(s)
                @test vec(read_head(ρ, k)) ≈ 998.0 .+ 0.8 .* c1 .- 0.4 .* (c2 .- 5.0) rtol = 4 * eps(p.T)
                do_time_step(s)
                finalize_time_step(s)
                @test maximum(abs, vec(read_head(f, k)) .- get_value(s, "FLOW/X")) <= (p.T === Float64 ? 1.0e-12 : 1.0e-5)
            end
            finalize_simulation(s)
            if !(TEST_BACKEND isa CPU)
                cpu = joinpath(tmp, "cpu-$(p.preset)")
                run_simulation(dir; backend = CPU(), precision = p.preset, outdir = cpu)
                d = _by_differences(cpu, out; time_rtol = 1.0e-12)
                @info "BUY6, GPU against CPU, :$(p.preset): $d"
                @test d[:heads] < (p.T === Float64 ? 1.0e-9 : 1.0e-4) && d[:conc] < (p.T === Float64 ? 1.0e-9 : 1.0e-5)
            end
        end
    end
end

test_model_selected("buy_unit") && @testset "BUY6: auxiliary variables by address (AUXVAR_IDM) against libmf6" begin
    libmf6_available() || return @info "Skipping AUXVAR_IDM against libmf6: no reference/ or libmf6"
    mktempdir() do tmp
        dir = write_files(mkpath(joinpath(tmp, "m")), _by_files(; nper = 2))
        # GHB and RIV: the density follows; CHD: the concentrations of its inflow; DRN: also the multiplier and the drain depth.
        sets = ["FLOW/$p/AUXVAR_IDM" for p in ("GHB-1", "RIV-1", "CHD-1", "DRN-1")]
        gets = ["FLOW/X", "SALT/X", "FLOW/GHB-1/SIMVALS", "FLOW/RIV-1/SIMVALS", "FLOW/DRN-1/SIMVALS"]
        lib = cp(dir, joinpath(tmp, "lib"))
        write(joinpath(lib, "addresses.txt"), join([["set $a" for a in sets]; ["get $a" for a in gets]], "\n"))
        run_libmf6_script("libmf6_write_transport.jl", lib, joinpath(tmp, "out"))
        ref = deserialize(joinpath(tmp, "out", "values.jls"))
        for_each_precision() do p
            s = initialize(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false)
            @test issubset([sets; gets], var_addresses(s)) && issubset(sets, input_addresses(s))
            rtol = p.T === Float64 ? 1.0e-7 : 2.0e-4
            for d in ref
                prepare_time_step(s)
                for a in sets
                    @test isapprox(get_value(s, a), d["before $a"]; rtol = 1.0e-12)
                    set_value(s, a, 0.75 .* get_value(s, a) .+ 0.5)
                end
                do_time_step(s)
                for a in [sets; gets]
                    @test size(get_value(s, a)) == size(d[a])
                    @test isapprox(get_value(s, a), d[a]; rtol)
                end
                finalize_time_step(s)
            end
            @test length(ref) == length(s.steps)
            finalize_simulation(s)
        end
    end
end

test_model_selected("buy_unit") && @testset "BUY6: input errors" begin
    base, cut = _by_files(; nper = 1), _by_files(; nper = 1, cuts = [6])
    edit(files, pairs...) = merge(files, Dict(f => replace(files[f], p) for (f, p) in pairs))
    mf6 = [
        ("XT3D", edit(base, "flow.npf" => ("SAVE_SATURATION" => "SAVE_SATURATION\n  XT3D"))),
        ("no species", edit(base, "flow.buy" => (r"NRHOSPECIES 2(.|\n)*" => "NRHOSPECIES 0\nEND dimensions\nBEGIN packagedata\nEND packagedata\n"))),
        ("species number", edit(base, "flow.buy" => ("  2 -0.4" => "  3 -0.4"))),
        ("species twice", edit(base, "flow.buy" => ("  2 -0.4" => "  1 -0.4"))),
        ("too many species", edit(base, "flow.buy" => ("NRHOSPECIES 2" => "NRHOSPECIES 1"))),
        ("no transport model of this name", edit(base, "flow.buy" => (" salt salt" => " sald salt"))),
        ("DEV_EFH_FORMULATION", edit(base, "flow.buy" => ("DENSEREF" => "DEV_EFH_FORMULATION\n  DENSEREF"))),
        ("BUY6 in model 1 only", edit(cut, "flow2.nam" => ("  BUY6 flow2.buy\n" => ""))),
        ("unlike BUY6", edit(cut, "flow2.buy" => ("998.0" => "999.0"))),
        ("XT3D on the exchange", edit(cut, "flow1.gwfgwf" => ("AUXILIARY" => "XT3D\n  AUXILIARY"))),
    ]
    normal(x) = lowercase(filter(!isspace, replace(x, "Errors occurred while processing exchange(s)" => "")))
    for (name, files) in mf6
        mktempdir() do dir
            write_files(dir, files)
            e = try
                finalize_simulation(initialize(dir; precision = :double, write_output = false))
                nothing
            catch err
                err
            end
            @test e isa MF6InputError
            isfile(RUN_MF6) && e isa MF6InputError || return
            out = read(ignorestatus(Cmd(`$RUN_MF6`; dir)), String)
            @testset "$name" begin
                @test occursin(normal(_mv_mf6_error(out)), normal(sprint(showerror, e))) || (println(name, "\n  mf6:  ", _mv_mf6_error(out), "\n  ours: ", sprint(showerror, e)); false)
            end
        end
    end
    mktempdir() do dir
        # MF6: "interface model does not support periodic boundary condition", in a report that ends otherwise.
        periodic = replace(cut["mfsim.nam"], "flow1.gwfgwf flow1 flow2" => "flow1.gwfgwf flow1 flow1", r"  GWT6-GWT6.*\n" => "")
        write_files(dir, merge(cut, Dict("mfsim.nam" => periodic)))
        @test_throws "does not support periodic boundary condition" initialize(dir; precision = :double, write_output = false)
        # A well that nothing balances in a closed box: no solution, in mf6 either.
        box = _by_files(; nper = 1, closed = :well)
        write_files(mkpath(joinpath(dir, "box")), merge(box, Dict("flow.ims" => replace(box["flow.ims"], "MAXIMUM 500" => "MAXIMUM 50"))))
        @test_throws ModflowGPU.ConvergenceError run_simulation(joinpath(dir, "box"); backend = TEST_BACKEND, precision = :double, outdir = joinpath(dir, "out"))
    end
    # What the engine does not do.
    unlike = (; cuts = [6], cells = :convertible, nper = 1)
    for (files, text) in [
            (edit(_by_files(; unlike...), "flow2.npf" => ("SAVE_SATURATION" => "SAVE_SATURATION\n  VARIABLECV")), "different NEWTON or NPF options"),
            (edit(_by_files(; unlike...), "flow2.buy" => ("DENSEREF" => "HHFORMULATION_RHS\n  DENSEREF"), "flow1.nam" => ("  BUY6 flow1.buy\n" => "")), ""),
            (edit(base, "flow.nam" => ("  BUY6 flow.buy\n" => "  BUY6 flow.buy\n  SFR6 flow.sfr\n")), "SFR6"),
        ]
        mktempdir() do dir
            write_files(dir, files)
            if isempty(text)  # BUY6 in model 2 only: MF6's classic exchange, without density terms.
                @test run_simulation(dir; backend = TEST_BACKEND, precision = :double, outdir = joinpath(dir, "out")).converged
            else
                @test_throws text initialize(dir; precision = :double, write_output = false)
            end
        end
    end
end
