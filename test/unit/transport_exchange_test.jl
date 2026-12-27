# Several transport models in one solution and GWT6-GWT6 exchanges (T9.10; src/transport/interface.jl, solution.jl): the interface models on small
# grids, the matrix, random models against mf6 (test/transport_exchange_models.jl), a model cut in two against the whole one, the flows of the exchange in
# memory, and input at which mf6 stops. The helpers `_tm_*` are in transport_test.jl; the cases of the card are in test/parity/transport_test.jl.
using ModflowGPU: build_connectivity, DisSpec, exchange_flow, highest_active, TransportSolution

# A flow and a transport model of 8 columns, 3 rows and 2 layers (`parts = 1`), or the same cut in `parts` models with exchanges between them.
function _tx_cut(dir, parts; scheme, xt3d, exg_scheme = scheme)
    nc, nr, nl = 8, 3, 2
    r = MersenneTwister(7)
    k, por, strt, thick = 2 .* exp.(randn(r, nc, nr, nl)), 0.1 .+ 0.2 .* rand(r, nc, nr, nl), 10 .* rand(r, nc, nr, nl), 4 .+ rand(r, nc, nr, nl)
    top = fill(20.0, nc, nr)
    z = cat(top, top .- thick[:, :, 1], top .- thick[:, :, 1] .- thick[:, :, 2]; dims = 3)
    w = nc ÷ parts
    options(lines...) = _rt_block("options", ["  $l" for l in lines])
    ims = options() * "BEGIN nonlinear\n  OUTER_DVCLOSE 1e-10\n  OUTER_MAXIMUM 300\nEND nonlinear\nBEGIN linear\n  INNER_MAXIMUM 300\n  INNER_DVCLOSE 1e-11\n  INNER_RCLOSE 1e-11\n  LINEAR_ACCELERATION BICGSTAB\nEND linear\n"
    names(m) = join(("$m$n" for n in 1:parts), " ")
    exchanges = ["  GWF6-GWT6 none.gwfgwt flow$n trans$n" for n in 1:parts]
    files = Dict("sim.tdis" => options() * _rt_block("dimensions", ["  NPER 1"]) * _rt_block("perioddata", ["  200.0 5 1.0"]), "sim.ims" => ims, "none.gwfgwt" => options())
    for n in 1:parts
        cols = ((n - 1) * w + 1):(n * w)
        here(cells) = ["  $c $i $(j - cols[1] + 1) $v" for (c, i, j, v) in cells if j in cols]
        list(cells, options...) = _rt_block("options", ["  $o" for o in options]) * _rt_block("dimensions", ["  MAXBOUND $(max(1, length(here(cells))))"]) * _rt_block("period 1", here(cells))
        files["grid$n.dis"] = options("XORIGIN $(10.0 * (cols[1] - 1))") * _rt_block("dimensions", ["  NLAY $nl", "  NROW $nr", "  NCOL $w"]) *
            "BEGIN griddata\n  delr\n    CONSTANT 10.0\n  delc\n    CONSTANT 8.0\n" * _rt_array("top", z[cols, :, 1:1]) * _rt_array("botm", z[cols, :, 2:3]) * "END griddata\n"
        files["flow$n.nam"] = options() * _rt_block("packages", ["  DIS6 grid$n.dis", "  NPF6 flow$n.npf", "  IC6 flow.ic", "  CHD6 flow$n.chd", "  WEL6 flow$n.wel wel-1"])
        files["flow$n.npf"] = options("SAVE_SPECIFIC_DISCHARGE") * "BEGIN griddata\n  icelltype\n    CONSTANT 0\n" * _rt_array("k", k[cols, :, :]) * "END griddata\n"
        files["flow.ic"] = options() * "BEGIN griddata\n  strt\n    CONSTANT 20.0\nEND griddata\n"
        files["flow$n.chd"] = list([[(c, i, 1, "24.0 5.0") for c in 1:nl for i in 1:nr]; [(1, i, nc, "20.0 0.0") for i in 1:nr]], "AUXILIARY c")
        files["flow$n.wel"] = list([(2, 2, 4, "8.0 60.0"), (1, 3, 5, "-5.0 0.0")], "AUXILIARY c")
        files["trans$n.nam"] = options() * _rt_block("packages", ["  DIS6 grid$n.dis", "  IC6 trans$n.ic", "  MST6 trans$n.mst", "  ADV6 trans.adv", "  DSP6 trans.dsp", "  SSM6 trans.ssm", "  OC6 trans$n.oc"])
        files["trans$n.ic"] = options() * "BEGIN griddata\n" * _rt_array("strt", strt[cols, :, :]) * "END griddata\n"
        files["trans$n.mst"] = options() * "BEGIN griddata\n" * _rt_array("porosity", por[cols, :, :]) * "END griddata\n"
        files["trans$n.oc"] = options("CONCENTRATION FILEOUT trans$n.ucn") * _rt_block("period 1", ["  SAVE CONCENTRATION ALL"])
        n == parts && continue
        data = _rt_block("dimensions", ["  NEXG $(nl * nr)"]) * _rt_block("exchangedata", ["  $c $i $w  $c $i 1  1 5.0 5.0 8.0 0.0 10.0" for c in 1:nl for i in 1:nr])
        files["x$n.gwfgwf"] = options("AUXILIARY ANGLDEGX CDIST") * data
        files["x$n.gwtgwt"] = options("GWFMODELNAME1 flow$n", "GWFMODELNAME2 flow$(n + 1)", "AUXILIARY ANGLDEGX CDIST", "ADV_SCHEME $exg_scheme") * data
        push!(exchanges, "  GWF6-GWF6 x$n.gwfgwf flow$n flow$(n + 1)", "  GWT6-GWT6 x$n.gwtgwt trans$n trans$(n + 1)")
    end
    files["trans.adv"] = options("SCHEME $scheme")
    files["trans.dsp"] = options((xt3d ? () : ("XT3D_OFF",))...) * "BEGIN griddata\n" * join("  $a\n    CONSTANT $v\n" for (a, v) in ("diffc" => 0.01, "alh" => 6.0, "alv" => 1.0, "ath1" => 0.6, "atv" => 0.1)) * "END griddata\n"
    files["trans.ssm"] = options() * _rt_block("sources", ["  wel-1 AUX c"])
    files["mfsim.nam"] = options() * _rt_block("timing", ["  TDIS6 sim.tdis"]) *
        _rt_block("models", [["  GWF6 flow$n.nam flow$n" for n in 1:parts]; ["  GWT6 trans$n.nam trans$n" for n in 1:parts]]) * _rt_block("exchanges", exchanges) *
        "BEGIN solutiongroup 1\n  IMS6 sim.ims $(names("flow"))\n  IMS6 sim.ims $(names("trans"))\nEND solutiongroup 1\n"
    return write_files(mkpath(dir), files)
end

test_model_selected("transport_exchange") && @testset "The interface models of a row of models" begin
    mktempdir() do dir
        _tx_cut(dir, 4; scheme = "TVD", xt3d = true)
        s = initialize(dir; backend = TEST_BACKEND, write_output = false)
        m = s.sols[2].model
        @test m isa TransportSolution && length(m.parts) == 4
        grids, sides = m.setup.grids, m.setup.models
        # Two per exchange, that of model 1 first.
        @test [(g.exchange, g.side, g.owner) for g in grids] == [(1, 1, 1), (1, 2, 2), (2, 1, 2), (2, 2, 3), (3, 1, 3), (3, 2, 4)]
        columns(g) = sort!(unique!([(k = findlast(x -> x.offset < c, sides); 2 * (k - 1) + mod1(c - sides[k].offset, 2)) for c in g.cells]))
        # The columns on both sides of the exchange between columns 4 and 5. The models are two columns wide, and MF6 does not look further over their other exchanges.
        @test columns(grids[3]) == columns(grids[4]) == 3:6
        # Every connection of a cell is computed once: by its model or by one interface model.
        times = Dict{Tuple{Int32, Int32}, Int}()
        count!(a, b) = (times[(a, b)] = get(times, (a, b), 0) + 1)
        for (k, x) in enumerate(sides), n in 1:Int(x.conn.nodes), ii in (x.conn.ia[n] + 1):(x.conn.ia[n + 1] - 1)
            mask = m.setup.masks[k]
            times[(n + x.offset, x.conn.ja[ii] + x.offset)] = isnothing(mask) || mask[ii]
        end
        owns(g, c) = sides[g.owner].offset < c <= sides[g.owner].offset + sides[g.owner].conn.nodes
        for g in grids, i in eachindex(g.cells), ii in (g.conn.ia[i] + 1):(g.conn.ia[i + 1] - 1)
            g.mask[ii] && owns(g, g.cells[i]) && count!(g.cells[i], g.cells[g.conn.ja[ii]])
        end
        @test all(==(1), values(times))
        @test length(times) == 2 * (2 * (7 * 3 + 8 * 2) + 8 * 3)
        finalize_simulation(s)
    end
end

test_model_selected("transport_exchange") && @testset "A model cut in two or four, $scheme$(xt3d ? ", XT3D" : "")" for (scheme, xt3d, parts) in
    (("CENTRAL", false, 4), ("TVD", false, 2), ("UTVD", true, 2), ("UPSTREAM", true, 2))
    # Not UTVD, TVD or XT3D in four: see above.
    for_each_precision(; presets = scheme == "UTVD" ? TEST_PRESETS : [:double]) do p
        mktempdir() do tmp
            conc = map((1, parts)) do n
                dir = _tx_cut(joinpath(tmp, "m$n"), n; scheme, xt3d)
                out = joinpath(tmp, "o$n")
                @test run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = out).converged
                files = [open_head_file(joinpath(out, "trans$k.ucn")) for k in 1:n]
                [cat((read_head(f, i) for f in files)...; dims = 1) for i in 1:5]
            end
            @test maximum(maximum(abs, a .- b) for (a, b) in zip(conc...)) < (p.preset === :single ? 2.0e-5 : 1.0e-9) * maximum(maximum, conc[1])
        end
    end
end

test_model_selected("transport_exchange") && @testset "Matrix and flows of models with exchanges, $dsp" for dsp in (:xt3d, :xt3d_off)
    mktempdir() do dir
        # Without dry cells for XT3D: MF6 counts them in the weights at the exchanges.
        random_transport_exchange(dir; seed = 5, low = dsp === :xt3d ? 29.0 : 21.0, layout = :corner, grids = (:dis, :disv, :disu), exg_scheme = "CENTRAL", model = (n, _) -> (; scheme = ("UPSTREAM", "CENTRAL", "UPSTREAM")[n], dsp = n == 2 ? dsp : :xt3d_off))
        s = initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
        foreach(_ -> ModflowGPU.update(s), 1:5)
        flow, trans = s.sols[1], s.sols[2]
        m = trans.model
        foreach(symmetric -> _tm_check_matrix(m; symmetric, m.ibound), dsp === :xt3d ? (false,) : (false, true))
        # `exchange_flow`: the entries of FLOW-JA-FACE of the merged flow model in the rows of model 1.
        ja = Array(flow.model.flowja)
        for (ie, ex) in enumerate(flow.model.solution.exchanges)
            q = Array(exchange_flow(flow.exflows, ie))
            @test q == ja[ex.pos] && any(!iszero, q)
            @test m.setup.exchanges[ie].g1 == ex.g1 && Array(m.flows[ie]) == q
        end
        # The API addresses each model.
        for (n, part) in enumerate(m.parts)
            @test get_value(s, "TRANS$n/X") == Array(part.c) && length(part.c) == part.conn.nodes
        end
        set_value(s, "TRANS2/X", fill(3.0, length(m.parts[2].c)))
        @test all(==(3.0), Array(m.c)[(m.setup.models[2].offset + 1):m.setup.models[3].offset])
        # The interface models have the flows of their models and exchanges.
        for g in m.groups, (_, to, from, _) in g.exchangemaps
            @test all(!iszero, Array(to)) && any(!iszero, Array(g.field.flowja)[Array(to)])
        end
        finalize_simulation(s)
    end
end

# Run `make(dir)` with mf6 and in the presets, and compare the `n` transport models and the exchanges.
function _tx_against_mf6(f, make; limits)
    isfile(RUN_MF6) || return @info "Skipping transport models with exchanges against mf6: mf6 not found at $RUN_MF6"
    mktempdir() do tmp
        dir = make(joinpath(tmp, "m"))
        @test occursin("Normal termination", _run_mf6_output(dir))
        for_each_precision(; presets = first.(limits)) do p
            out = joinpath(tmp, String(p.preset))
            r = run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = out)
            time_rtol = p.preset === :single ? 1.0e-5 : 1.0e-12
            both(x) = (joinpath(dir, x), joinpath(out, x))
            files(rx) = sort!(filter(x -> occursin(rx, x), readdir(dir)))
            worst(d, rx) = maximum(x -> d(both(x)...), files(rx); init = 0.0)
            dc = worst((a, b) -> dependent_file_difference(a, b; time_rtol), r"^trans\d(\.ist\d)?\.ucn$")
            db = worst(budget_file_difference, r"^trans\d\.cbc$")
            dl = worst(listing_budget_difference, r"^trans\d\.lst$")
            dx = worst(observation_file_difference, r"^exg\d\.csv$")
            limit = Dict(limits)[p.preset]
            @info "transport models with exchanges, :$(p.preset)" concentration = dc budget = db listing = dl exchange = dx
            @test r.converged
            @test max(dc, db, dx) < limit
            @test dl < max(limit, 1.0e-5)
            f(p, r, dir, out)
        end
    end
    return nothing
end

test_model_selected("transport_exchange") && @testset "Random models against mf6: $layout, $(join(unique(grids), "+")), $flow, $scheme" for (layout, grids, flow, scheme, seed, kw) in (
        # The dry cells count in the gradients of UTVD, with their concentration of -1e30.
        (:front, (:disv, :disv), :convertible, "UTVD", 69, (; model = (n, _) -> (; scheme = ("CENTRAL", "TVD")[n]))),
        (
            :corner, (:dis, :disv, :disu), :newton, "TVD", 12, (;
                model = (n, ncells) -> (;
                    scheme = ("TVD", "UPSTREAM", "CENTRAL")[n], dsp = :xt3d_off, mst = reaction_mst(; seed = n, sorption = "LINEAR", decay = "FIRST_ORDER_DECAY", n = ncells),
                    ist = n == 2 ? [] : [immobile_ist(i; seed = n, sorption = "LINEAR", decay = "FIRST_ORDER_DECAY", volfrac = 0.3, n = ncells, empty = false) for i in 1:n],
                ),
            ),
        ),
        (:right, (:disu, :dis), :confined, "CENTRAL", 3, (; flow_xt3d = true, exg_options = ["  DSP_XT3D_RHS"], angrot = 0.4, model = (n, _) -> (; scheme = "UPSTREAM", dsp = (:xt3d, :xt3d_off)[n]))),
        (:stack, (:dis, :dis, :dis), :convertible, "UPSTREAM", 6, (; ats = true, low = 25.0, exg_options = ["  DSP_XT3D_OFF"], model = (n, _) -> (; scheme = "UPSTREAM", dsp = :xt3d))),
    )
    make(dir) = random_transport_exchange(dir; seed, layout, grids, flow, exg_scheme = scheme, kw...)
    limits = scheme == "TVD" ? [:double => 1.0e-8, :mixed => 1.0e-8, :single => 1.0e-4] : [:double => 1.0e-8, :single => 1.0e-4]
    _tx_against_mf6(make; limits) do p, r, dir, out
        # The records of the budget files, those of the exchanges included.
        record(x) = (x.text, x.imeth, x.modelnam1, x.paknam1, x.modelnam2, x.paknam2, x.kstp, x.kper, x.ndim1, x.ndim2, x.ndim3)
        for n in 1:(layout in (:front, :right) ? 2 : 3)
            a, b = (ModflowGPU.open_budget_file(joinpath(d, "trans$n.cbc")) for d in (dir, out))
            @test map(record, a.records) == map(record, b.records)
        end
        layout === :front && @test any(x -> any(==(-1.0e30), read_head(open_head_file(joinpath(out, "trans$x.ucn")), 4)), 1:2)
    end
end

test_model_selected("transport_exchange") && @testset "XT3D with a dry cell at an exchange stops, as in mf6" begin
    # The interface model of MF6 counts the -1e30 of the dry cell with its weight in XT3D, and does not converge.
    mktempdir() do dir
        random_transport_exchange(dir; seed = 2, layout = :below, grids = (:disv, :disv), flow = :convertible, model = (n, _) -> (; scheme = "UPSTREAM", dsp = :xt3d))
        isfile(RUN_MF6) && @test occursin("convergence failure", _run_mf6_output(dir))
        for_each_precision() do p
            e = try
                run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false)
            catch e
                e
            end
            @test e isa ConvergenceError && occursin("dry cell next to a GWT6-GWT6 exchange", sprint(showerror, e))
        end
    end
end

test_model_selected("transport_exchange") && @testset "Several models without an exchange, against mf6" begin
    # The flow models in one solution or in two; the transport models in one.
    for flows in ("  IMS6 flow.ims flow1 flow2\n", "  IMS6 flow.ims flow1\n  IMS6 flow2.ims flow2\n")
        function make(dir)
            random_transport_exchange(dir; seed = 8, layout = :right, grids = (:dis, :disv), flow = :confined, model = (n, _) -> (; scheme = "CENTRAL", dsp = (:xt3d, :none)[n]))
            f = joinpath(dir, "mfsim.nam")
            write(f, replace(read(f, String), r"  GW[FT]6-GW\w6 (flow|trans)1\.gw\wgw\w [^\n]*\n" => "", "  IMS6 flow.ims flow1 flow2\n" => flows))
            cp(joinpath(dir, "flow.ims"), joinpath(dir, "flow2.ims"))
            foreach(x -> rm(joinpath(dir, x)), ("flow1.gwfgwf", "trans1.gwtgwt", "trans1.gwtgwt.obs"))
            return dir
        end
        _tx_against_mf6((_...) -> nothing, make; limits = [:double => 1.0e-8])
    end
end

test_model_selected("transport_exchange") && @testset "Input of exchanges that stops" begin
    fail(edits...; kw...) = mktempdir() do dir
        random_transport_exchange(dir; seed = 8, layout = :right, grids = (:dis, :dis), flow = :confined, model = (n, _) -> (; scheme = "UPSTREAM", dsp = :xt3d), kw...)
        for (file, (from, to)) in edits
            text = read(joinpath(dir, file), String)
            @test occursin(from, text)
            write(joinpath(dir, file), replace(text, from => to))
        end
        e = try
            finalize_simulation(initialize(dir; backend = TEST_BACKEND, write_output = false))
        catch e
            e
        end
        (e, isfile(RUN_MF6) && e isa MF6InputError ? replace(_run_mf6_output(dir), r"\s+" => "") : nothing)
    end
    for (message, edits, kw, same) in (
            ("because one model is configured with ADV and the other one is not", [], (; model = (n, _) -> (; scheme = ("TVD", nothing)[n])), true),
            # MF6 stops before this check, with an error of its memory manager (no DIFFC).
            ("because one model is configured with DSP and the other one is not", [], (; model = (n, _) -> (; scheme = "TVD", dsp = (:none, :xt3d)[n])), false),
            ("but they are in different solutions", ["mfsim.nam" => ("  IMS6 trans.ims trans1 trans2" => "  IMS6 trans.ims trans1\n  IMS6 trans.ims trans2")], (;), true),
        )
        e, theirs = fail(edits...; kw...)
        @test e isa MF6InputError && occursin(message, e.msg)
        isnothing(theirs) || !same || @test occursin(replace(message, r"\s+" => ""), theirs)
    end
    # MF6 reads outside its arrays there.
    e, _ = fail(; model = (n, _) -> (; scheme = "TVD", dsp = (:diffusion, :xt3d)[n]))
    @test e isa MF6UnsupportedError && occursin("without dispersivities", e.msg)
    e, _ = fail("trans1.gwtgwt" => ("  SAVE_FLOWS" => "  MVT6 FILEIN x.mvt"))
    @test e isa MF6UnsupportedError && occursin("MVT6", e.msg)
end

test_model_selected("transport_exchange") && @testset "The highest active cell stays in the model" begin
    # A model of one cell above another: recharge does not go to the model below, as in MF6 (`highest_active` has only the connections of the model).
    column = build_connectivity(DisSpec(; nlay = 3, nrow = 1, ncol = 1, delr = [1.0], delc = [1.0], top = [3.0;;], botm = reshape([2.0, 1.0, 0.0], 1, 1, 3)))
    @test highest_active(column, 1, [0, 0, 1]) == 3
    @test highest_active(column, 1, [0, 0, 1], 2) == 2
    @test highest_active(column, 1, [0, 1, 1], 2) == 2
end

test_model_selected("transport_exchange") && @testset "Recharge on a model whose columns dry above another" begin
    # Without the bound of `highest_active` the recharge of a dry column goes on into the model below.
    function make(dir)
        random_transport_exchange(dir; seed = 22, layout = :below, grids = (:dis, :dis), flow = :convertible, low = 10.0, model = (_, _) -> (; scheme = "UPSTREAM"))
        _edit(t -> replace(t, r"  CHD6 [^\n]*\n" => ""), joinpath(dir, "flow1.nam"))
        _edit(t -> replace(t, "  chd-1 AUX c\n" => ""), joinpath(dir, "trans1.ssm"))
        return dir
    end
    _tx_against_mf6(make; limits = [:double => 1.0e-8]) do p, r, dir, out
        @test any(all(==(-1.0e30), read_head(open_head_file(joinpath(out, "flow1.hds")), 6); dims = 3))
    end
end

test_model_selected("transport_exchange") && @testset "Weights of a dry cell of rounding size" begin
    # One cell with an active neighbour and a dry one, whose weight in the flow to the active one is `x`.
    for_each_precision() do p
        dev(a) = copyto!(KernelAbstractions.allocate(TEST_BACKEND, eltype(a), size(a)), a)
        T = p.T
        for (x, fails) in ((eps(T), false), (100 * eps(T), true))
            cross, diag, failed = dev(T[0, x, 0.1, 0]), dev(T[1]), dev(Int32[0])
            ModflowGPU.dry_weights_kernel!(TEST_BACKEND)(
                cross, diag, failed, dev(T[1, 1]), dev(Int32[1]), dev(Int32[1, 4]), dev(Int32[1, 2, 3]), dev(Int32[0, 1, 2]), dev(Int32[1, 2, 3]), dev(Int32[1, 1, 0]),
                dev(T[1, 1, -1.0e30]), false, nothing; ndrange = 1,
            )
            KernelAbstractions.synchronize(TEST_BACKEND)
            @test Array(failed) == [fails]
            @test Array(cross)[2] == (fails ? x : 0)
        end
    end
end
