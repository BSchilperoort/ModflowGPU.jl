# Dispersion with XT3D (T9.6; src/transport/xt3d.jl) on small models: the arithmetic of the geometry in Float32, the matrix, and mf6 (run at test
# time) with its own flows and with our flow model in the same simulation. The cases of the card are in test/parity/transport_test.jl.
# `_tm_against_mf6`, `_tm_check_matrix` and `_tm_files` are in transport_test.jl, which is in the same group and comes first.

test_model_selected("transport_xt3d") && @testset "DoubleSingle" begin
    D = ModflowGPU.DoubleSingle
    r = MersenneTwister(1)
    for _ in 1:2000
        a, b = (randn(r) * 10.0^rand(r, -6:6) for _ in 1:2)
        b = rand(r) < 0.3 ? a * (1 + 1.0e-9 * randn(r)) : b
        x, y = D(a), D(b)
        close(z, v; scale = abs(v)) = abs(Float64(z) - v) <= 2.0^-43 * scale
        @test close(x + y, a + b; scale = abs(a) + abs(b)) && close(x - y, a - b; scale = abs(a) + abs(b))
        @test close(x * y, a * b) && close(x / y, a / b) && close(sqrt(abs(x)), sqrt(abs(a)))
        @test abs(Float64(x) - Float64(y)) < 1.0e-12 * abs(a) || (x < y) == (a < b)
    end
    @test iszero(Float64(sqrt(zero(D)))) && Float32(one(D)) === 1.0f0
end

_shift_centre(l) = (w = split(l); "  $(w[1]) $(parse(Float64, w[2]) + 7.0)")

# Uneven layers, staggered connections, dry and excluded cells, layers and strips of one cell wide, anisotropic tensors that differ in
# every cell, and flows that change in every step.
test_model_selected("transport_xt3d") && @testset "XT3D dispersion on a $grid grid" for grid in (:dis, :disv, :disu)
    isfile(RUN_MF6) || return @info "Skipping dispersion against mf6: mf6 not found at $RUN_MF6"
    limits = Dict(:double => 1.0e-10, :single => 1.0e-4)
    mktempdir() do tmp
        for (name, kw) in (("convertible", (; seed = 2, scheme = "CENTRAL")), ("newton", (; seed = 3, flow = :newton)), ("strips", (; seed = 3, strips = true)))
            dir = random_transport(joinpath(tmp, name); grid, xt3d = "", kw...)
            # DISU: the direction of a vertical connection follows the cell centres, here with layer 2 shifted.
            grid === :disu && name == "convertible" &&
                _edit(s -> replace(s, r"^( +(?:3[1-9]|[45]\d|60) )(\S+)(?= \S+ 4 )"m => l -> _shift_centre(l)), joinpath(dir, "grid.disu"))
            _run_mf6(dir)
            _flow_from_files!(dir, "flow", "trans.fmi")
            for_each_precision(; presets = (:double, :single)) do p
                out = joinpath(tmp, "$(name)_$(p.preset)")
                r = run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = out)
                files(ext) = (joinpath(dir, "trans.$ext"), joinpath(out, "trans.$ext"))
                c = dependent_file_difference(files("ucn")...; time_rtol = 1.0e-5)
                b = budget_file_difference(files("cbc")...)  # FLOW-JA-FACE too
                @info "XT3D dispersion, $grid, $name, :$(p.preset): concentration $c, budget $b"
                @test r.converged
                @test max(c, b) < limits[p.preset]
                @test observation_file_difference(files("obs.csv")...) < limits[p.preset]
                @test listing_budget_difference(files("lst")...) < max(1.0e-5, limits[p.preset])
            end
        end
        s = initialize(joinpath(tmp, "convertible"); backend = TEST_BACKEND, precision = :double, write_output = false)
        foreach(_ -> ModflowGPU.update(s), 1:5)
        m = only(s.sols).model
        @test any(iszero, Array(m.status.ibound)) && any(!iszero, Array(m.dsp.cross))
        @test Int(m.scsr.nja) > Int(m.csr.nja)
        _tm_check_matrix(m; symmetric = false)
        finalize_simulation(s)
    end
end

# The specific discharge of a cell with one or two faces is the ratio of two rounding errors (seed 1: concentrations 1e-2 off with other
# rounding; seed 8 has one with more than three connections, where the order of the sums counts); in the row that is so in every cell. The one that is
# saved with the flows is the same.
function _xt3d_same_spdis(p, r, dir, out)
    ours, mf6 = (open_budget_file(joinpath(d, "flow.cbc")) for d in (out, dir))
    records = ModflowGPU.find_budget_records(mf6; text = "DATA-SPDIS")
    @test !isempty(records)
    for i in (first(records), last(records))
        a, b = read_budget(ours, i).aux, read_budget(mf6, i).aux
        @test maximum(abs, a .- b) < (p.preset === :single ? 1.0e-4 : 1.0e-9) * maximum(abs, b)
    end
    return
end
test_model_selected("transport_xt3d") && @testset "dispersion with the flow model in memory, DSP6 option '$xt3d'" for xt3d in ("", "XT3D_OFF")
    limits = (:double => (1.0e-8, 1.0e-8), :mixed => (1.0e-8, 1.0e-8), :single => (1.0e-3, 1.0e-3))
    _tm_against_mf6(_xt3d_same_spdis, dir -> random_transport(dir; seed = 1, grid = :disv, flow = :confined, xt3d), "trans"; limits = xt3d == "" ? limits : limits[[1, 3]])
    _tm_against_mf6(_xt3d_same_spdis, dir -> random_transport(dir; seed = 8, grid = :disu, flow = :confined, xt3d), "trans"; limits = limits[[1, 3]])
    _tm_against_mf6(dir -> reversed_row_transport(dir; xt3d), "trans"; limits = limits[[1, 3]]) do p, r, dir, out
        # No cell has neighbours in two directions: the matrix of the row, solved directly.
        @test occursin("BICGSTAB (tridiagonal)", read(joinpath(out, "trans.lst"), String))
    end
end

# mf6 6.8.2 crashes with XT3D_RHS: the solution is that of XT3D_LHS.
test_model_selected("transport_xt3d") && @testset "XT3D_RHS" begin
    mktempdir() do tmp
        for (grid, seed) in ((:dis, 1), (:disu, 2)), preset in (:double, :single)
            c = map(("", "XT3D_RHS")) do xt3d
                s = initialize(random_transport(joinpath(tmp, "$grid$xt3d$preset"); seed, grid, xt3d); backend = TEST_BACKEND, precision = preset, write_output = false)
                foreach(_ -> ModflowGPU.update(s), 1:4)
                m = last(s.sols).model
                @test m.dsp.lagged == (xt3d == "XT3D_RHS") == (m.scsr === m.csr)
                values = ModflowGPU.dependent_values(m)
                finalize_simulation(s)
                values
            end
            wet = c[1] .!= 1.0e30
            @test maximum(abs, (c[2] .- c[1])[wet]) < (preset === :double ? 1.0e-9 : 1.0e-5) * maximum(abs, c[1][wet])
        end
    end
end

test_model_selected("transport_xt3d") && @testset "XT3D input MF6 rejects: $what" for what in ("no ANGLDEGX", "no VERTICES", "CG")
    mktempdir() do dir
        random_transport(dir; seed = 1, grid = :disu, xt3d = "", scheme = nothing)
        grid = read(joinpath(dir, "grid.disu"), String)
        what == "no ANGLDEGX" && (grid = replace(grid, r"  angldegx\n    INTERNAL\n(?:[ \d.e-]+\n)+" => ""))
        what == "no VERTICES" && (grid = replace(grid, r"\n  NVERT \d+" => "", r"BEGIN vertices(.|\n)*" => ""))
        write(joinpath(dir, "own.disu"), grid)
        _edit(s -> replace(s, "grid.disu" => "own.disu"), joinpath(dir, "trans.nam"))
        what == "CG" && _edit(s -> replace(s, "BICGSTAB" => "CG"), joinpath(dir, "trans.ims"))
        e = try
            run_simulation(dir; backend = TEST_BACKEND, write_output = false)
        catch e
            e
        end
        @test e isa MF6InputError && occursin(what == "CG" ? "ASYMMETRIC" : "but XT3D is active: TRANS/XT3D.", e.msg)
        plain(s) = replace(s, r"\s+" => "")
        isfile(RUN_MF6) && @test occursin(plain(e.msg), plain(_run_mf6_output(dir)))
    end
end

# T9.23: `:auto` starts with Jacobi, `:mc_ilu0` takes over in the period with long steps, and the period after that starts with it.
test_model_selected("transport_xt3d") && @testset "Inner solves that start with Jacobi" begin
    mktempdir() do tmp
        dir = long_row_transport(joinpath(tmp, "m"); n = 48, layers = 8, flow_limits = (10, 200))
        _edit(s -> replace(s, "  XT3D_OFF\n" => ""), joinpath(dir, "trans.dsp"))
        _edit(s -> replace(s, "NPER 1" => "NPER 4", "4.0e5 2 1.0" => "1.0e-3 2 1.0\n  4.0e5 2 1.0\n  1.0e-3 2 1.0\n  1.0e-3 2 1.0"), joinpath(dir, "sim.tdis"))
        # The solves with Jacobi and the concentrations after each step.
        function steps(preset, pc)
            s = initialize(dir; backend = TEST_BACKEND, precision = preset, outdir = joinpath(tmp, "$preset$pc"), preconditioner = pc)
            sol = last(s.sols)
            r = map(1:8) do _
                @test ModflowGPU.update(s)
                (isnothing(sol.jacobi) ? nothing : sol.jacobi.use, ModflowGPU.dependent_values(sol.model))
            end
            finalize_simulation(s)
            return first.(r), last.(r)
        end
        for_each_precision() do p
            used, c = steps(p.preset, :auto)
            p.preset === :single && return @test all(isnothing, used)
            @test used == [true, true, false, false, false, false, true, true]
            @test occursin("INNER SOLVES START WITH Jacobi", read(joinpath(tmp, "$(p.preset)auto", "trans.lst"), String))
            exact = steps(p.preset, :ilu0)
            @test all(isnothing, exact[1])
            @test maximum(maximum(abs, a .- b) for (a, b) in zip(c, exact[2])) < 1.0e-6
        end
    end
end

# T9.23: a step that does not converge is repeated without Jacobi first, so all that follows is as without it.
test_model_selected("transport_xt3d") && @testset "A step that fails after solves with Jacobi" begin
    mktempdir() do tmp
        dir = random_transport(joinpath(tmp, "m"); seed = 166, grid = :dis, scheme = "TVD", xt3d = "", mst = reaction_mst(; seed = 166, decay = "FIRST_ORDER_DECAY"))
        _edit(s -> replace(s, "BEGIN options\n" => "BEGIN options\n  CONTINUE\n"; count = 1), joinpath(dir, "mfsim.nam"))
        _edit(s -> replace(s, "OUTER_MAXIMUM 500" => "OUTER_MAXIMUM 40", r"(OUTER_DVCLOSE) \S+" => s"\1 1.0e-4"), joinpath(dir, "trans.ims"))
        for_each_precision(; presets = (:double, :mixed)) do p
            r = run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = joinpath(tmp, String(p.preset)))
            steps = [x.outer for x in r.steps[2:2:end]]
            first_try(x) = isnothing(x.failed) ? x : first_try(x.failed)
            repeated = filter(x -> !isnothing(x.failed), steps)
            @test !isempty(repeated) && first_try(first(repeated)).preconditioner === :jacobi
            @test occursin("REPEATED WITH PRECONDITIONER mc_ilu0: NO CONVERGENCE WITH jacobi", read(joinpath(tmp, String(p.preset), "trans.lst"), String))
        end
    end
end

# T9.23 review: with loose closures the solves with Jacobi stop at `JACOBI_GOAL`. With goals of 0.05 and 0.1 (those of `:mc_ilu0`) the concentrations are 3.3e-8 off,
# with 0.001 and 1e-4 2.3e-12, with 0.001 and 1e-6 1.1e-13, as with `:mc_ilu0` alone.
test_model_selected("transport_xt3d") && @testset "Loose closures and solves with Jacobi" begin
    mktempdir() do tmp
        dir = random_transport(joinpath(tmp, "m"); seed = 1, grid = :dis, flow = :confined, xt3d = "")
        run(p, pc) = run_simulation(dir; backend = TEST_BACKEND, precision = p, outdir = joinpath(tmp, "out"), preconditioner = pc)
        exact = run(:double, :ilu0).heads
        _edit(s -> replace(s, r"DVCLOSE \S+" => "DVCLOSE 0.1", r"RCLOSE \S+" => "RCLOSE 0.1"), joinpath(dir, "trans.ims"))
        for_each_precision(; presets = (:double, :mixed)) do p
            r = run(p.preset, :auto)
            @test maximum(abs, r.heads .- exact) < 1.0e-12 * maximum(abs, exact)
        end
    end
end
