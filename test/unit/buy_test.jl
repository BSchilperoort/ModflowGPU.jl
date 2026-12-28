# Variable density: BUY6 (T9.14), against mf6 on small vertical sections with two species, and against libmf6. The runs of MF6's own test
# models are in parity/transport_test.jl (`DENSITY_CASES`).
using Serialization: deserialize

const _BY_NC, _BY_NL = 12, 6

"""
The files of a vertical section of 12 columns and 6 layers of 2 m with the bottom at `z0`, a flow model `flow` and the transport models `salt` and `other`:
fresh water from the left (CHD6), salt water in GHB6 on the right, a gaining and a losing river, drains, and a well. `cells`: `:confined`, `:convertible` or
`:newton`; `buy`, `npf`: more OPTIONS; `barrier`: HFB6; `aux`: the auxiliary variables of GHB6 and RIV6 after the two concentrations; `mxiter`; `ats`; `nper`: the number of periods; `uneven`: how unequal the columns are, so that
`cl1` and `cl2` differ; `cuts`: the columns after which
the model is cut into models with exchanges (`flow1`, `salt1`, ...).
"""
function _by_files(;
        z0 = 0.0, cells = :confined, buy = "", npf = "", barrier = false, aux = " DENSITY ELEVATION", mxiter = 1, ats = false, cuts = Int[], exchange = "", ims = "", fresh = 10.5, nper = 3, uneven = 1.0,
    )
    width(j) = 10.0 + uneven * (-2.0, 4.0, 0.0)[mod1(j, 3)]
    nl, parts = _BY_NL, [a:b for (a, b) in zip([1; cuts .+ 1], [cuts; _BY_NC])]
    names(x) = length(parts) == 1 ? [x] : ["$x$i" for i in eachindex(parts)]
    flow, salt, other = names("flow"), names("salt"), names("other")
    none, period = "BEGIN options\nEND options\n", (p, rows) -> _rt_block("period $p", rows)
    options(lines...) = _rt_block("options", ["  $l" for l in lines if !isempty(l)])
    solver = "BEGIN nonlinear\n  OUTER_DVCLOSE 1.0e-10\n  OUTER_MAXIMUM 500\n$(cells === :newton ? "" : ims)END nonlinear\nBEGIN linear\n  INNER_MAXIMUM 500\n  INNER_DVCLOSE 1.0e-11\n  INNER_RCLOSE 1.0e-10\n  LINEAR_ACCELERATION BICGSTAB\nEND linear\n"
    convertible = cells === :confined ? 0 : 1
    files = Dict{String, String}(
        "sim.tdis" => (ats ? options("ATS6 FILEIN sim.ats") : none) * _rt_block("dimensions", ["  NPER $nper"]) * _rt_block("perioddata", ["  1.0 1 1.0", "  400.0 4 1.3", "  600.0 4 1.0"][1:nper]),
        "sim.ats" => _rt_block("dimensions", ["  MAXATS 1"]) * _rt_block("perioddata", ["  2 150.0 1.0 200.0 2.0 5.0"]),
        "none.exg" => none, "flow.ims" => solver, "salt.ims" => solver, "other.ims" => solver,  # mf6 cannot read one IMS file for two solutions
    )
    # Two rows for the cut models: MF6 divides rounding by rounding for the specific discharge across a single row at an interface model (`qy` of 1e13).
    nrow = isempty(cuts) ? 1 : 2
    exchanges = String[]
    for (i, cols) in enumerate(parts)
        cell(j, k) = "$k 1 $(j - first(cols) + 1)"
        rows(f, columns, layers) = [f(j, k) for k in layers for j in columns if j in cols]
        # The records of a stress package in the three periods (none for the other models).
        extra(density, j, k) = (occursin("DENSITY", aux) ? " $density" : "") * (occursin("ELEVATION", aux) ? " $(z0 + 2 * (nl - k) + 0.4)" : "")
        packages = [
            ("chd", "salt other", [rows((j, k) -> "  $(cell(j, k)) $(z0 + fresh) 0.5 2.0", 1, 2:nl)]),
            ("ghb", "salt other$aux", [rows((j, k) -> "  $(cell(j, k)) $(z0 + 10.0) 8.0 $c 10.0$(extra(d, j, k))", _BY_NC, 2:nl) for (c, d) in ((35.0, 1026.0), (20.0, 1012.0))]),
            (
                "riv", "salt other$aux", [
                    rows((j, k) -> "  $(cell(j, k)) $(z0 + s) 0.6 $(z0 + b) 5.0 20.0$(extra(1004.0, j, k))", j:j, 2:2) for (j, s, b) in ((4, 10.3, 9.0), (5, 11.4, 10.9))
                ],
            ),
            ("drn", "salt depth mult", [rows((j, k) -> "  $(cell(j, k)) $(z0 + 9.9) 0.5 0.0 $(0.2 * (j - 6)) 1.5", 7:8, 2:2)]),
            ("wel", "salt other", [rows((j, k) -> "  $(cell(j, k)) $q $c 5.0", 10, 4:4) for (q, c) in ((-0.3, 0.0), (0.4, 50.0))]),
        ]
        list, sources = String[], String[]
        for (ext, names_, records) in packages
            records = ext == "riv" ? [reduce(vcat, records)] : records
            all(isempty, records) && continue
            push!(list, "  $(uppercase(ext))6 $(flow[i]).$ext $ext-1")
            push!(sources, ext)
            extras = ext == "drn" ? ("AUXMULTNAME mult", "AUXDEPTHNAME depth") : ("", "")
            files["$(flow[i]).$ext"] = options("AUXILIARY $names_", extras...) * _rt_block("dimensions", ["  MAXBOUND $(maximum(length, records))"]) * join(period(2p - 1, r) for (p, r) in enumerate(records) if 2p - 1 <= nper)
        end
        array(name, f) = "  $name LAYERED\n" * join("    INTERNAL\n" * "      $(join((f(j, k) for j in cols), " "))\n"^nrow for k in 1:nl)
        files["$(flow[i]).dis"] = none * _rt_block("dimensions", ["  NLAY $nl", "  NROW $nrow", "  NCOL $(length(cols))"]) *
            "BEGIN griddata\n  delr\n    INTERNAL\n      $(join((width(j) for j in cols), " "))\n  delc\n    CONSTANT 1.0\n  top\n    CONSTANT $(z0 + 2nl)\n  botm LAYERED\n" * join("    CONSTANT $(z0 + 2 * (nl - k))\n" for k in 1:nl) * "END griddata\n"
        barrier && push!(list, "  HFB6 flow.hfb")
        files["flow.hfb"] = none * _rt_block("dimensions", ["  MAXHFB 5"]) * period(1, ["  $k 1 8 $k 1 9 0.01" for k in 1:3]) * period(2, [["  $k 1 9 $k 1 8 0.02" for k in 2:5]; "  4 1 3 4 1 4 0.05"])
        files["$(flow[i]).nam"] = options("SAVE_FLOWS", cells === :newton ? "NEWTON" : "") * _rt_block(
            "packages", ["  $(uppercase(e))6 $(flow[i]).$e" for e in ("dis", "npf", "ic", "sto", "oc", "buy")] ∪ list,
        )
        files["$(flow[i]).npf"] = options("SAVE_SPECIFIC_DISCHARGE", "SAVE_SATURATION", npf) * "BEGIN griddata\n  icelltype\n    CONSTANT $convertible\n" *
            array("k", (j, k) -> 5 + (3j + 5k) % 7) * array("k33", (j, k) -> 0.5 + 0.1 * ((j + k) % 4)) * (nrow == 1 ? "" : array("k22", (j, k) -> 0.01)) * "END griddata\n"
        files["$(flow[i]).ic"] = "BEGIN griddata\n  strt\n    CONSTANT $(z0 + 10.2)\nEND griddata\n"
        files["$(flow[i]).sto"] = none * "BEGIN griddata\n  iconvert\n    CONSTANT $convertible\n  ss\n    CONSTANT 1.0e-4\n  sy\n    CONSTANT 0.15\nEND griddata\n" * period(1, ["  STEADY-STATE"]) * period(2, ["  TRANSIENT"])
        files["$(flow[i]).oc"] = options("HEAD FILEOUT $(flow[i]).hds", "BUDGET FILEOUT $(flow[i]).cbc") * period(1, ["  SAVE HEAD ALL", "  SAVE BUDGET ALL", "  PRINT BUDGET ALL"])
        files["$(flow[i]).buy"] = options("DENSEREF 998.0", "DENSITY FILEOUT $(flow[i]).density", split(buy, '\n')...) * _rt_block("dimensions", ["  NRHOSPECIES 2"]) *
            _rt_block("packagedata", ["  2 -0.4 5.0 $(other[i]) other", "  1 0.8 0.0 $(salt[i]) salt"])
        for (t, name, c0) in ((salt[i], "salt", (j, k) -> j > 8 ? 30.0 : 1.0 + k), (other[i], "other", (j, k) -> 5.0 + j))
            files["$t.nam"] = options("SAVE_FLOWS") * _rt_block("packages", ["  DIS6 $(flow[i]).dis"; ["  $(uppercase(e))6 $t.$e" for e in ("ic", "mst", "adv", "dsp", "ssm", "oc")]])
            files["$t.ic"] = "BEGIN griddata\n" * array("strt", c0) * "END griddata\n"
            files["$t.mst"] = none * "BEGIN griddata\n  porosity\n    CONSTANT 0.2\nEND griddata\n"
            files["$t.adv"] = options("SCHEME UPSTREAM")
            files["$t.dsp"] = options("XT3D_OFF") * "BEGIN griddata\n  diffc\n    CONSTANT 1.0e-3\n  alh\n    CONSTANT 2.0\n  ath1\n    CONSTANT 0.2\nEND griddata\n"
            files["$t.ssm"] = none * _rt_block("sources", ["  $s-1 AUX $name" for s in sources if s != "drn"])
            files["$t.oc"] = options("CONCENTRATION FILEOUT $t.ucn") * period(1, ["  SAVE CONCENTRATION ALL"])
            pushfirst!(exchanges, "  GWF6-GWT6 none.exg $(flow[i]) $t")  # before the GWT6-GWT6 exchanges, or mf6 does not converge
        end
        i == length(parts) && continue
        data = options("AUXILIARY ANGLDEGX CDIST", exchange) * _rt_block("dimensions", ["  NEXG $(nl * nrow)"]) * _rt_block("exchangedata", ["  $k $q $(length(cols)) $k $q 1 1 $(width(last(cols)) / 2) $(width(last(cols) + 1) / 2) 1.0 0.0 $((width(last(cols)) + width(last(cols) + 1)) / 2)" for k in 1:nl for q in 1:nrow])
        files["flow$i.gwfgwf"] = data
        push!(exchanges, "  GWF6-GWF6 flow$i.gwfgwf flow$i flow$(i + 1)")
        for t in (salt, other)
            files["$(t[i]).gwtgwt"] = replace(data, "AUXILIARY" => "DSP_XT3D_OFF\n  GWFMODELNAME1 flow$i\n  GWFMODELNAME2 flow$(i + 1)\n  AUXILIARY", exchange => "")
            push!(exchanges, "  GWT6-GWT6 $(t[i]).gwtgwt $(t[i]) $(t[i + 1])")
        end
    end
    files["mfsim.nam"] = none * "BEGIN timing\n  TDIS6 sim.tdis\nEND timing\n" *
        _rt_block("models", [["  GWF6 $f.nam $f" for f in flow]; ["  GWT6 $t.nam $t" for t in [salt; other]]]) * _rt_block("exchanges", exchanges) *
        _rt_block("solutiongroup 1", ["  MXITER $mxiter", "  IMS6 flow.ims $(join(flow, " "))", "  IMS6 salt.ims $(join(salt, " "))", "  IMS6 other.ims $(join(other, " "))"])
    return files
end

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

"Run the files with mf6 and in the presets, and compare; `limits`: per preset the heads (m) and the relative differences."
function _by_against_mf6(f, files, name; presets = TEST_PRESETS, loose = 1.0)
    isfile(RUN_MF6) || return @info "Skipping $name against mf6: mf6 not found at $RUN_MF6"
    mktempdir() do tmp
        dir = write_files(mkpath(joinpath(tmp, "m")), files)
        _run_mf6(dir)
        for_each_precision(; presets) do p
            out = joinpath(tmp, String(p.preset))
            r = run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = out)
            d = _by_differences(dir, out; time_rtol = p.T === Float32 ? 1.0e-5 : 1.0e-12)
            @info "BUY6, $name, :$(p.preset): " * join(("$k $(@sprintf("%.1e", d[k]))" for k in (:heads, :conc, :density, :budget, :flowja, :spdis)), ", ")
            head, relative = p.T === Float32 ? (1.0e-3, 1.0e-4) : (1.0e-7, 1.0e-7)
            @test r.converged
            @test d[:heads] < head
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
        ("convertible, VARIABLECV, HHFORMULATION_RHS", (; cells = :convertible, npf = "VARIABLECV DEWATERED", buy = "HHFORMULATION_RHS"), 2.0),
        ("NEWTON", (; cells = :newton), 1.0),
        ("HFB6", (; barrier = true, z0 = 4000.0), 1.0),
        # The water balance of the cells at a barrier is not closed, in proportion to the head, so an uneven grid makes the models unstable (src/gwf/buy.jl).
        ("HFB6, convertible", (; barrier = true, cells = :convertible, uneven = 0.02), 1.0),
        ("HFB6, convertible, HHFORMULATION_RHS", (; barrier = true, cells = :convertible, uneven = 0.02, buy = "HHFORMULATION_RHS"), 1.0),
        ("three models, 4000 m", (; cuts = [5, 9], cells = :convertible, z0 = 4000.0), 5.0),
        ("two models, NEWTON", (; cuts = [6], cells = :newton, exchange = "NEWTON"), 5.0),
    ]
    for (name, options, loose) in variants
        @testset "$name" begin
            _by_against_mf6(_by_files(; options...), name; loose)
        end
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
        ("no species", edit(base, "flow.buy" => ("NRHOSPECIES 2" => "NRHOSPECIES 0"))),
        ("species number", edit(base, "flow.buy" => ("  2 -0.4" => "  3 -0.4"))),
        ("species twice", edit(base, "flow.buy" => ("  2 -0.4" => "  1 -0.4"))),
        ("too many species", edit(base, "flow.buy" => ("NRHOSPECIES 2" => "NRHOSPECIES 1"))),
        ("no transport model of this name", edit(base, "flow.buy" => (" salt salt" => " sald salt"))),
        ("DEV_EFH_FORMULATION", edit(base, "flow.buy" => ("DENSEREF" => "DEV_EFH_FORMULATION\n  DENSEREF"))),
        ("BUY6 in model 1 only", edit(cut, "flow2.nam" => ("  BUY6 flow2.buy\n" => ""))),
        ("unlike BUY6", edit(cut, "flow2.buy" => ("998.0" => "999.0"))),
        ("XT3D on the exchange", edit(cut, "flow1.gwfgwf" => ("AUXILIARY" => "XT3D\n  AUXILIARY"))),
    ]
    normal(x) = lowercase(filter(!isspace, x))
    for (name, files) in mf6
        mktempdir() do dir
            write_files(dir, files)
            e = try
                finalize_simulation(initialize(dir; write_output = false))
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
                @test run_simulation(dir; backend = TEST_BACKEND, outdir = joinpath(dir, "out")).converged
            else
                @test_throws text initialize(dir; write_output = false)
            end
        end
    end
end
