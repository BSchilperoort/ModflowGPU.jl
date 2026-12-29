# The transport model (T9.3; src/transport/model.jl, advection.jl, output.jl, src/boundaries/cnc.jl)
# on small models: the matrix against the residual, the budgets, dry cells, ATS retries and the
# solution-group Picard loop against mf6 (run at test time), the messages for input MF6 rejects,
# EXPORT_ARRAY_ASCII and the API addresses. The cases of the card are in
# test/parity/transport_test.jl.
using ModflowGPU: TransportModel, load_simulation, initialize, run_simulation, MF6InputError, MF6UnsupportedError,
    get_value, set_value, get_value_ptr, finalize_simulation, get_time_step, simulation_solutions,
    open_head_file, read_head
using LinearAlgebra: norm
using Serialization: deserialize

const BMI = ModflowGPU.BMI  # as in the other files: a worker includes them in any order

_tm_files(edits...) = transport_files(edits...; files = core_transport_files())
_tm_error(files; run = initialize) = mktempdir() do dir
    write_files(dir, files)
    try
        run(load_simulation(dir))
        nothing
    catch e
        e
    end
end

# Lines of the listing about dried and rewetted cells.
_wetting_lines(path) = filter(l -> occursin(r"DRY CELL", l), readlines(path))

# Run `make(dir)` with mf6 and in the presets, and compare the transport model `t`. `limits`: preset => (concentration, budget).
function _tm_against_mf6(f, make, t; limits)
    isfile(RUN_MF6) || return @info "Skipping a transport model against mf6: mf6 not found at $RUN_MF6"
    mktempdir() do tmp
        dir = joinpath(tmp, "m")
        make(dir)
        chmod(dir, 0o755; recursive = true)
        @test occursin("Normal termination", _run_mf6_output(dir))
        for_each_precision(; presets = first.(limits)) do p
            out = joinpath(tmp, String(p.preset))
            r = run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = out)
            c, b = Dict(limits)[p.preset]
            time_rtol = p.preset === :single ? 1.0e-5 : 1.0e-12
            ours(ext) = (joinpath(dir, "$t.$ext"), joinpath(out, "$t.$ext"))
            dc = dependent_file_difference(ours("ucn")...; time_rtol)
            db = budget_file_difference(ours("cbc")...)
            dl = listing_budget_difference(ours("lst")...)
            @info "transport model $t, :$(p.preset)" concentration = dc budget = db listing = dl
            @test r.converged
            @test dc < c
            @test db < b
            @test dl < max(b, 1.0e-5)  # the digits of the listing
            f(p, r, dir, out)
        end
    end
    return nothing
end

function _tm_check_matrix(m; symmetric, ibound = m.status.ibound)
    n = Int(m.conn.nodes)
    active = Array(ibound) .> 0
    c0 = [2.0 + sin(3.0 * i) for i in 1:n]
    dc = [active[i] ? cos(5.0 * i) : (symmetric ? 0.0 : 0.3) for i in 1:n]
    m.offdiag = false
    residual(c) = (copyto!(m.c, c); ModflowGPU.formulate!(m; symmetric); Array(m.res))
    # Linear while no concentration passes that of a mixed sink.
    r0, r1 = residual(c0), residual(c0 .+ dc)
    a = Array(m.sys.amat)
    ax = zeros(n)
    ia, ja = Array(m.scsr.ia), Array(m.scsr.ja)
    for i in 1:n, k in ia[i]:(ia[i + 1] - 1)
        ax[i] += a[k] * dc[ja[k]]
    end
    @test norm((r1 .- r0 .+ ax)[active]) < 1.0e-12 * norm(ax[active])
    @test all(iszero, r1[.!active])
    return nothing
end

test_model_selected("transport_unit") && @testset "The matrix is minus the derivative of the residual" begin
    for scheme in ("CENTRAL", "UPSTREAM"), symmetric in (false, true)
        mktempdir() do dir
            write_files(dir, _tm_files("trans.adv" => ("CENTRAL" => scheme), "flow.wel" => ("40.0" => "0.0"), "flow.wel" => ("1000.0" => "900.0")))
            s = initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
            foreach(_ -> ModflowGPU.update(s), 1:3)
            m = s.sols[2].model
            @test m isa TransportModel && !isempty(m.correction)
            _tm_check_matrix(m; symmetric)
            finalize_simulation(s)
        end
    end
end

test_model_selected("transport_unit") && @testset "Core model against mf6" begin
    limits = (:double => (1.0e-6, 1.0e-6), :mixed => (1.0e-6, 1.0e-6), :single => (1.0e-4, 1.0e-4))
    _tm_against_mf6(dir -> write_files(mkpath(dir), core_transport_files()), "trans"; limits) do p, r, dir, out
        a, b = (ModflowGPU.open_budget_file(joinpath(d, "trans.cbc")) for d in (dir, out))
        record(x) = (x.text, x.imeth, x.modelnam1, x.paknam1, x.modelnam2, x.paknam2, x.kstp, x.kper, x.ndim1, x.ndim2, x.ndim3)
        @test map(record, a.records) == map(record, b.records)
        @test filesize(joinpath(dir, "trans.cbc")) == filesize(joinpath(out, "trans.cbc"))
        csv = [readlines(joinpath(d, "trans.bud.csv")) for d in (dir, out)]
        @test csv[1][1] == csv[2][1] && length(csv[1]) == length(csv[2])
        @test occursin("FLOWS PROVIDED BY A GWF MODEL IN THIS SIMULATION", read(joinpath(out, "trans.lst"), String))
        @test length(r.models) == 2 && r.models[2].name == "TRANS" && isempty(r.models[2].grb_file) && !isfile(joinpath(dir, "trans.dis.grb"))
    end
    # The solution group's Picard loop: every pass takes the concentrations of the last as the old ones.
    make(edits...) = dir -> write_files(mkpath(dir), _tm_files(edits...))
    group = "mfsim.nam" => ("BEGIN solutiongroup  1\n" => "BEGIN solutiongroup  1\n  MXITER 4\n")
    _tm_against_mf6((_...) -> nothing, make(group), "trans"; limits = limits[[1, 3]])
    # No ADV6: storage and sources only. No GWF6-GWT6 exchange and no FMI6 files: zero flows.
    _tm_against_mf6((_...) -> nothing, make("trans.nam" => ("  ADV6  trans.adv\n" => "")), "trans"; limits = limits[[1, 3]])
    noflow = make("mfsim.nam" => ("  GWF6-GWT6  sim.gwfgwt  flow  trans\n" => ""), "trans.nam" => ("  SSM6  trans.ssm\n" => ""), "trans.nam" => ("  FMI6  trans.fmi\n" => ""))
    _tm_against_mf6(noflow, "trans"; limits = limits[[1, 3]]) do p, r, dir, out
        @test occursin("FLOWS ARE ASSUMED TO BE ZERO", read(joinpath(out, "trans.lst"), String))
    end
end

# T9.5: dispersion (XT3D_OFF) on random models with uneven layers, staggered connections, dry and excluded cells, and flows that
# change in every step (test/dispersion_models.jl): the matrix, and mf6. With mf6's flows, because the specific
# discharge in a cell with one or two faces that are not along the axes is rounding noise in mf6 itself (docs/src/compatibility/differences.md).
test_model_selected("transport_unit") && @testset "Dispersion on a $grid grid" for grid in (:dis, :disv, :disu)
    isfile(RUN_MF6) || return @info "Skipping dispersion against mf6: mf6 not found at $RUN_MF6"
    limits = (:double => (1.0e-10, 1.0e-10), :single => (1.0e-5, 1.0e-5))
    mktempdir() do tmp
        # Steps with dry cells, in which advection and dispersion both have a part in the matrix.
        for (seed, flow, scheme) in ((1, :convertible, "CENTRAL"), (3, :newton, "UPSTREAM"))
            dir = random_transport(joinpath(tmp, "$flow"); seed, grid, flow, scheme)
            _run_mf6(dir)
            _flow_from_files!(dir, "flow", "trans.fmi")
            for_each_precision(; presets = first.(limits)) do p
                out = joinpath(tmp, "$(flow)_$(p.preset)")
                r = run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = out)
                c, b = Dict(limits)[p.preset]
                @test r.converged
                @test dependent_file_difference(joinpath(dir, "trans.ucn"), joinpath(out, "trans.ucn"); time_rtol = 1.0e-5) < c
                @test budget_file_difference(joinpath(dir, "trans.cbc"), joinpath(out, "trans.cbc")) < b  # FLOW-JA-FACE too
                @test observation_file_difference(joinpath(dir, "trans.obs.csv"), joinpath(out, "trans.obs.csv")) < c
                @test listing_budget_difference(joinpath(dir, "trans.lst"), joinpath(out, "trans.lst")) < 1.0e-5
            end
        end
        dir = joinpath(tmp, "convertible")
        s = initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
        foreach(_ -> ModflowGPU.update(s), 1:5)
        m = only(s.sols).model
        @test any(iszero, Array(m.status.ibound)) && any(>(0), Array(m.dsp.coef))
        for symmetric in (false, true)
            _tm_check_matrix(m; symmetric)
        end
        finalize_simulation(s)
    end
end

test_model_selected("transport_unit") && @testset "Dispersion with the flow model in memory" begin
    limits = (:double => (1.0e-6, 1.0e-6), :mixed => (1.0e-6, 1.0e-6), :single => (1.0e-3, 1.0e-3))
    _tm_against_mf6((_...) -> nothing, dir -> random_transport(dir; seed = 4, grid = :dis), "trans"; limits)
    # ATH1 and DIFFC only; without advection the solver may be CG.
    coefficients = "BEGIN options\n  XT3D_OFF\nEND options\nBEGIN griddata\n  diffc\n    CONSTANT 0.01\n  alh\n    CONSTANT 9.0\n  ath1\n    CONSTANT 0.9\nEND griddata\n"
    # The CG of mf6 does not reach an INNER_RCLOSE of 1e-10 here.
    cg(dir) = (_edit(s -> replace(s, "BICGSTAB" => "CG", "INNER_RCLOSE 1.0e-10" => "INNER_RCLOSE 1.0e-8"), joinpath(random_transport(dir; seed = 4, grid = :dis, scheme = nothing, dsp = coefficients), "trans.ims")); dir)
    _tm_against_mf6((_...) -> nothing, cg, "trans"; limits = limits[[1, 3]])
end

test_model_selected("transport_unit") && @testset "Dispersion coefficients while the flows do not change" begin
    mktempdir() do dir
        # Without a flow model: diffusion only, computed once.
        random_transport(dir; seed = 1, grid = :dis)
        _edit(s -> _drop_lines(s, r"GWF6|IMS6 flow"), joinpath(dir, "mfsim.nam"))
        _edit(s -> _drop_lines(s, r"SSM6|FMI6"), joinpath(dir, "trans.nam"))
        s = initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
        ModflowGPU.update(s)
        coef = only(s.sols).model.dsp.coef
        @test any(>(0), Array(coef))
        fill!(coef, 0.125)
        ModflowGPU.update(s)
        @test all(==(0.125), Array(coef))
        finalize_simulation(s)
    end
end

# T9.18: MF6's ILU0 solves a row of cells exactly. With a red-black ILU0 these steps did not converge in any preset.
test_model_selected("transport_unit") && @testset "A long row of cells against mf6" begin
    limits = (:double => (1.0e-6, 1.0e-6), :mixed => (1.0e-6, 1.0e-6), :single => (1.0e-3, 1.0e-3))
    _tm_against_mf6(long_row_transport, "trans"; limits) do p, r, dir, out
        @test all(s -> s.outer.inner <= 5 * s.outer.iterations, r.steps[2:2:end])
        @test occursin("BICGSTAB (tridiagonal)", read(joinpath(out, "trans.lst"), String))
    end
end

# T9.20, T9.21: with a red-black ILU0 neither model converges on this cross section within its limits, in any preset. Another
# preconditioner takes over in the first solve, and the second step starts with it.
test_model_selected("transport_unit") && @testset "A vertical cross section against mf6" begin
    limits = (:double => (1.0e-6, 1.0e-6), :mixed => (1.0e-6, 1.0e-6), :single => (1.0e-3, 1.0e-3))
    make(dir) = long_row_transport(dir; n = 48, layers = 8, flow_limits = (10, 50))
    _tm_against_mf6(make, "trans"; limits) do p, r, dir, out
        for (k, name, kind) in ((1, "flow", :amg), (2, "trans", :amg))
            a, b = (x.outer for x in r.steps[k:2:end])
            @test (a.first_preconditioner, a.preconditioner, a.switched, a.failed) == (:mc_ilu0, kind, 1, nothing)
            @test (b.first_preconditioner, b.preconditioner, b.switched, b.failed) == (kind, kind, 0, nothing)
            @test max(a.iterations, b.iterations) <= 10
            lst = read(joinpath(out, "$name.lst"), String)
            @test count("PRECONDITIONER CHANGED FROM mc_ilu0 TO $kind IN CALL 1:", lst) == 1
            @test count("INNER SOLVES GO ON TO 0.05 TIMES THE INNER CLOSURES", lst) == 1
        end
        # The same with a loop over `solve` of your own, as in ModflowCoupling.
        function final_values(step!; closures = nothing)
            s = initialize(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false, closures)
            while !ModflowGPU._simulation_ended(s)
                step!(s)
            end
            @test all(x -> x.outer.converged, s.results)
            values = [Float64.(vec(Array(ModflowGPU.dependent_values(sol.model)))) for sol in s.sols]
            finalize_simulation(s)
            return values
        end
        x = final_values(ModflowGPU.update)
        own = final_values() do s
            ModflowGPU.prepare_time_step(s)
            for k in 1:2
                ModflowGPU.prepare_solve(s, k)
                while !ModflowGPU.solve(s, k) && s.sols[k].outer.kiter < 10
                end
                ModflowGPU.finalize_solve(s, k)
            end
            ModflowGPU.finalize_time_step(s)
        end
        @test isequal(x, own)
        # T9.21: loose closures. MF6's own errors with them are 2e-4 m and 6e-3; ours were 1 to 11 m and 0.06 to 0.55.
        closures = (; outer_dvclose = 1.0e-2, inner_dvclose = 1.0e-3, inner_rclose = 1.0e-2, outer_maximum = 100, inner_maximum = 500)
        dh, dc = (maximum(abs, a .- b) for (a, b) in zip(final_values(ModflowGPU.update; closures), x))
        @info "loose closures, :$(p.preset)" heads = dh concentrations = dc
        @test dh < 1.0e-3 && dc < 1.0e-2
        p.preset === :double || return
        # Only the default is replaced.
        e = try
            run_simulation(dir; backend = TEST_BACKEND, precision = :double, outdir = out, preconditioner = :mc_ilu0)
        catch e
            e
        end
        @test e isa ModflowGPU.ConvergenceError
    end
end

# T9.25: the closures of COMPLEXITY COMPLEX are met by a first iteration that changes the heads by 1e-5 m, 3 km from the solution. Neither `:mc_ilu0` nor `:amg` solves this
# system in `:mixed`; `:ilu0` does.
test_model_selected("transport_unit") && @testset "Closures that are met without solving anything" begin
    mktempdir() do dir
        long_row_transport(dir; n = 54, layers = 30, delr = 110.0)
        write(joinpath(dir, "flow.ims"), "BEGIN options\n  COMPLEXITY COMPLEX\nEND options\nBEGIN nonlinear\n  OUTER_MAXIMUM 20\nEND nonlinear\nBEGIN linear\n  LINEAR_ACCELERATION BICGSTAB\nEND linear\n")
        function heads(preset; kw...)
            s = initialize(dir; backend = TEST_BACKEND, precision = preset, write_output = false, kw...)
            ModflowGPU.prepare_time_step(s)
            converged = ModflowGPU._sln_ca!(s, 1)
            h = ModflowGPU.absolute_heads(s.sols[1].model)
            finalize_simulation(s)
            return converged, h
        end
        exact, h0 = heads(:double; preconditioner = :ilu0, closures = (; outer_dvclose = 1.0e-6, inner_dvclose = 1.0e-7, inner_rclose = 1.0e-7))
        @test exact && maximum(h0) - minimum(h0) > 1000
        for_each_precision(; presets = SOLVER_TEST_PRESETS) do p
            converged, h = heads(p.preset)
            # Float32 may stop, but not give other heads without a message.
            @test p.T == Float32 && !converged || maximum(abs, h .- h0) < 1
            @test p.T == Float32 || converged
            # A preconditioner that the user chose does not get help: it may stop, but not give other heads either.
            for preconditioner in (:mc_ilu0, :amg)
                converged, h = heads(p.preset; preconditioner)
                @test !converged || maximum(abs, h .- h0) < 1
            end
        end
    end
end

# T9.25: the last try of a time step stops at the closures of IMS; its result counts only when it is near the solution of its equations, or gets there with the solves of the check.
test_model_selected("transport_unit") && @testset "The result of the last try of a time step" begin
    mktempdir() do dir
        long_row_transport(dir; n = 48, layers = 8, flow_limits = (10, 50))
        for_each_precision() do p
            s = initialize(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false)
            ModflowGPU.prepare_time_step(s)
            for k in 1:2
                @test ModflowGPU._sln_ca!(s, k)
                sol = s.sols[k]
                x = ModflowGPU._dependent(sol.model)
                solved = Array(x)
                @test ModflowGPU._confirmed!(sol, 1) && Array(x) == solved
                near = max(sol.outer.dvclose, ModflowGPU.CONFIRMED.size)
                # 2 cm or 2 % of the largest concentration off in the middle: a smooth error, of which the residual is small. The check corrects it.
                error = [0.02 * sinpi((j - 0.5) / 48) for j in 1:48, _ in 1:8]
                copyto!(x, eltype(x).(solved .+ vec(error)))
                @test ModflowGPU._confirmed!(sol, 1) && sol.outer.converged && maximum(abs, Array(x) .- solved) <= 2near
                # Within the limits: it stays as it is.
                copyto!(x, eltype(x).(solved .+ vec(error) ./ 100))
                off = Array(x)
                @test ModflowGPU._confirmed!(sol, 1) && Array(x) == off
                copyto!(x, solved)
                sol.outer.converged = true
            end
            finalize_simulation(s)
        end
        # Heads that could dry or rewet a cell are not corrected: the step has not converged, and the heads and saturations are those of the try.
        _edit(t -> replace(t, "icelltype\n    CONSTANT 0" => "icelltype\n    CONSTANT 1"), joinpath(dir, "flow.npf"))
        npf = read(joinpath(dir, "flow.npf"), String)
        for rewet in (false, true), closure in (1.0e-8, 1.0e-3), p in ((; preset = :double), (; preset = :mixed))
            wetdry = "  wetdry\n    CONSTANT 0.1\nEND griddata"
            rewet && write(joinpath(dir, "flow.npf"), replace(npf, "BEGIN options" => "BEGIN options\n  REWET WETFCT 1.0 IWETIT 1 IHDWET 0", "END griddata" => wetdry))
            s = initialize(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false, closures = (; outer_dvclose = closure))
            ModflowGPU.prepare_time_step(s)
            @test ModflowGPU._sln_ca!(s, 1)
            sol = s.sols[1]
            x, sat = sol.model.h, sol.model.npf.cv.sat
            copyto!(x, eltype(x).(Array(x) .+ [0.02 * sinpi((j - 0.5) / 48) for _ in 1:8 for j in 1:48]))
            off = Array(x)
            fill!(sat, eltype(sat)(0.5))
            # Without REWET a correction that dries no cell is made. With it the limit is 100 times OUTER_DVCLOSE.
            @test ModflowGPU._confirmed!(sol, 1) == sol.outer.converged == (!rewet || closure == 1.0e-3)
            @test rewet ? Array(x) == off && all(==(0.5), Array(sat)) : Array(x) != off
            finalize_simulation(s)
        end
    end
end

# T9.22: the last try of a time step uses the closures of IMS alone. Loose ones are met 3.5 m from the solution: only `_confirmed!` gets there.
test_model_selected("transport_unit") && @testset "The last try of a time step is confirmed" begin
    mktempdir() do dir
        long_row_transport(dir; n = 48, layers = 8, delr = 3.0)
        loose = (; outer_dvclose = 0.1, inner_dvclose = 0.1, inner_rclose = 0.1)
        for_each_precision() do p
            highest = map((:_sln_ca!, :_repeat_step!)) do f
                s = initialize(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false, closures = f === :_sln_ca! ? nothing : loose)
                ModflowGPU.prepare_time_step(s)
                f === :_sln_ca! || ModflowGPU.prepare_solve(s, 1)
                @test f === :_sln_ca! ? ModflowGPU._sln_ca!(s, 1) : ModflowGPU._repeat_step!(s, s.sols[1])
                h = maximum(ModflowGPU.absolute_heads(s.sols[1].model))
                finalize_simulation(s)
                return h
            end
            @test highest[1] > 13.5 && abs(highest[2] - highest[1]) < 0.3
        end
    end
end

# T9.23: every stress period of this cross section needs `:amg`. A period starts with it when the one before needed it in its first solve; every now and
# then `:mc_ilu0` is tried again.
test_model_selected("transport_unit") && @testset "The preconditioner at the start of a stress period" begin
    mktempdir() do dir
        long_row_transport(dir; n = 48, layers = 8, flow_limits = (10, 200))
        _edit(s -> _drop_lines(s, r"GWT6|IMS6 trans"), joinpath(dir, "mfsim.nam"))
        period(k, text) = "BEGIN period $k\n$(text)END period\n"
        function periods(lines...; storage)
            _edit(s -> replace(s, r"NPER \d+" => "NPER $(length(lines))", r"BEGIN perioddata.*END perioddata"s => "BEGIN perioddata\n  $(join(lines, "\n  "))\nEND perioddata"), joinpath(dir, "sim.tdis"))
            _edit(s -> first(split(s, "BEGIN period")) * join(period(k, "  $v\n") for (k, v) in storage), joinpath(dir, "flow.sto"))
            # Another recharge in every period, or the heads would be right already.
            _edit(s -> first(split(s, "BEGIN period")) * join(period(k, join("  1 1 $j $((1 + k % 3) * 0.1 / 48) 1.0\n" for j in 1:48)) for k in eachindex(lines)), joinpath(dir, "flow.rch"))
        end
        run(p; kw...) = [(x.step.kper, x.outer) for x in run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = joinpath(dir, "out"), kw...).steps]
        for_each_precision(; presets = (:double, :single)) do p
            periods(fill("1.0 2 1.0", 7)...; storage = (1 => "STEADY-STATE",))
            r = run(p)
            @test all(x -> last(x).converged && last(x).preconditioner === :amg, r)
            tried = (1, 3, 6)  # and at 11, 20, 29, ...
            @test [k for (k, x) in r if x.first_preconditioner === :mc_ilu0] == collect(tried)
            @test all(x.switched == (k in tried && i % 2 == 1 ? 1 : 0) for (i, (k, x)) in enumerate(r))
            # Short transient steps do not need it, and the next steady state still starts with it.
            periods("1.0 1 1.0", "1.0e-6 2 1.0", "1.0 1 1.0"; storage = (1 => "STEADY-STATE", 2 => "TRANSIENT", 3 => "STEADY-STATE"))
            r = run(p)
            @test [x.first_preconditioner for (_, x) in r] == [:mc_ilu0, :mc_ilu0, :mc_ilu0, :amg]
            @test [x.preconditioner for (_, x) in r] == [:amg, :mc_ilu0, :mc_ilu0, :amg]
        end
    end
end

# T9.20: a time step that is repeated gives the bits of one that is not, also when cells dried and rewetted in the first try.
test_model_selected("transport_unit") && @testset "Repeating a time step" begin
    mktempdir() do tmp
        dir = wetdry_transport(joinpath(tmp, "m"); sorption = false)
        # DBD keeps values per cell, which a cell that rewets later finds again.
        ims = joinpath(dir, "wd.ims")
        dbd = "  UNDER_RELAXATION  DBD\n  UNDER_RELAXATION_THETA  0.9\n  UNDER_RELAXATION_KAPPA  0.1\n  UNDER_RELAXATION_GAMMA  0.2\nEND nonlinear"
        write(ims, replace(read(ims, String), "END nonlinear" => dbd))
        for_each_precision() do p
            sims = [initialize(dir; backend = TEST_BACKEND, precision = p.preset, outdir = joinpath(tmp, "$(p.preset)$i")) for i in 1:2]
            moved = false
            while !ModflowGPU._simulation_ended(first(sims))
                foreach(ModflowGPU.prepare_time_step, sims)
                for k in 1:2
                    for (i, s) in enumerate(sims)
                        ModflowGPU.prepare_solve(s, k)
                        sol = s.sols[k]
                        if i == 2
                            start = ModflowGPU.timestep_start(sol.model, sol.solver)
                            foreach(_ -> ModflowGPU.solve(s, k), 1:4)
                            k == 1 && (moved |= !isempty(sol.model.conversions))
                            ModflowGPU.restart_timestep!(sol.model, sol.solver, start)
                            ModflowGPU._start_outer!(s, sol)
                        end
                        @test ModflowGPU._outer_iterations!(s, k)
                        ModflowGPU.finalize_solve(s, k)
                    end
                    a, b = (s.sols[k] for s in sims)
                    @test isequal(Array(ModflowGPU._dependent(a.model)), Array(ModflowGPU._dependent(b.model)))
                    @test Array(ModflowGPU._ibound(a.model)) == Array(ModflowGPU._ibound(b.model))
                    @test (a.outer.kiter, a.outer.inner) == (b.outer.kiter, b.outer.inner)
                end
                foreach(ModflowGPU.finalize_time_step, sims)
            end
            @test moved
            foreach(finalize_simulation, sims)
            for f in ("wd.lst", "wd.cbc", "t.ucn")
                a, b = (read(joinpath(tmp, "$(p.preset)$i", f)) for i in 1:2)
                f == "wd.lst" ? (@test _wetting_lines(joinpath(tmp, "$(p.preset)1", f)) == _wetting_lines(joinpath(tmp, "$(p.preset)2", f))) : @test a == b
            end
        end
    end
end

# MF6 takes the lengths and volumes of the transport model from its own DIS file.
test_model_selected("transport_unit") && @testset "Another grid than that of the flow model against mf6" begin
    dis = replace(core_transport_files()["trans.dis"], r"(delr\n +CONSTANT) \S+" => s"\1 7.0", "CONSTANT 2.0" => "CONSTANT 3.0")
    @test dis != core_transport_files()["trans.dis"]
    other = "trans.dis" => dis
    limits = (:double => (1.0e-6, 1.0e-6),)
    _tm_against_mf6((_...) -> nothing, dir -> write_files(mkpath(dir), core_transport_files(other)), "trans"; limits)
    # 5 rows of 3 cells for 3 rows of 5: as many connections, so MF6 runs with the flows by position.
    full = replace(core_transport_files()["trans.dis"], "1 1 1 1 0" => "1 1 1 1 1")
    turned = replace(full, "NROW 3" => "NROW 5", "NCOL 5" => "NCOL 3", r"    INTERNAL\n( +1 1 1 1 1\n)+" => "    CONSTANT 1\n")
    cnc = replace(core_transport_files()["trans.cnc"], "3 1 4" => "3 4 1")
    files = core_transport_files("flow.dis" => full, "trans.dis" => turned, "trans.cnc" => cnc)
    _tm_against_mf6((_...) -> nothing, dir -> write_files(mkpath(dir), files), "trans"; limits)
end

# Two flow models in one solution (GWF6-GWF6 exchange), each with its transport model: the flows of a
# `ModelView`. The second transport model is compared (its cells are not the first of the flow solution).
function _tm_two_flows(dir)
    files = core_transport_files()
    for (file, text) in core_transport_files()
        base, rest = split(file, '.'; limit = 2)
        base in ("flow", "trans") && (files["$(base)2.$rest"] = replace(text, "flow." => "flow2.", "trans." => "trans2."))
    end
    files["mfsim.nam"] = replace(
        gwtgwt_files()["mfsim.nam"], r"  GWT6-GWT6 [^\n]*\n" => "", "  IMS6  trans.ims  trans  trans2\n" => "  IMS6  trans.ims  trans\n  IMS6  trans2.ims  trans2\n",
    )
    files["sim.gwfgwf"] = gwtgwt_files()["sim.gwfgwf"]
    return write_files(mkpath(dir), files)
end

test_model_selected("transport_unit") && @testset "Flows of a model with others in its solution against mf6" begin
    _tm_against_mf6((_...) -> nothing, _tm_two_flows, "trans2"; limits = (:double => (1.0e-6, 1.0e-6),))
end

# The wetting model with a constant concentration from the time step on in which its cell rewets:
# MF6 solves that cell for the rest of the period and holds it from the next period on (`cnc_rp`).
function _tm_wetdry(dir, scheme)
    wetdry_transport(dir; sorption = false, scheme)
    scheme == "CENTRAL" || return dir
    chmod(dir, 0o755; recursive = true)
    _edit(joinpath(dir, "wd.tdis")) do s
        s = replace(s, r"NPER +3" => "NPER 5")
        s[1:(first(findfirst("BEGIN perioddata", s)) - 1)] *
            "BEGIN perioddata\n  1.0 1 1.0\n  100.0 5 1.2\n  29.5635 2 1.2\n  70.4365 3 1.2\n  50.0 2 1.0\nEND perioddata\n"
    end
    _edit(s -> replace(s, "  OC6" => "  CNC6 t.cnc\n  OC6"), joinpath(dir, "t.nam"))
    write(joinpath(dir, "t.cnc"), "BEGIN dimensions\n  MAXBOUND 2\nEND dimensions\nBEGIN period 4\n  1 1 2 5.0\n  1 1 5 9.0\nEND period\n")
    return dir
end

test_model_selected("transport_unit") && @testset "Cells that dry and rewet against mf6" begin
    # The flows of the wetting model in Float32 are off by 1e-4 of the total (docs/dev/precision.md).
    limits = (:double => (1.0e-6, 1.0e-6), :single => (1.0e-3, 1.0e-3))
    for scheme in ("UPSTREAM", "CENTRAL")
        _tm_against_mf6(dir -> _tm_wetdry(dir, scheme), "t"; limits) do p, r, dir, out
            theirs, ours = (_wetting_lines(joinpath(d, "t.lst")) for d in (dir, out))
            @test length(theirs) == length(ours) > 0
            p.preset === :double && @test theirs == ours
        end
    end
end

# T9.19: test/models/newton without DRN and WEL, with constant heads that fall to 8.5 and rise to `high`: three to six
# cells of the upper layer dry and rewet.
function _tm_dry_newton(dir, high)
    cp(joinpath(@__DIR__, "..", "models", "newton"), dir)
    chmod(dir, 0o755; recursive = true)
    strt = [("\n" * join(range(a, b, 12), " ") for _ in 1:3) for (a, b) in ((1.0, 12.0), (24.0, 13.0))]
    add_transport!(dir, "nwt", "nwt.tdis"; strt, sorption = false)
    f(ext) = joinpath(dir, "nwt.$ext")
    _edit(s -> _drop_lines(s, r"^ *(DRN6|WEL6)"), f("nam"))
    _edit(f("chd")) do s
        first(split(s, "BEGIN period")) * join("BEGIN period $p\n" * join("  2 $i 12 $h\n" for i in 1:3) * "END period\n" for (p, h) in enumerate((15.0, 8.5, high)))
    end
    _edit(s -> replace(s, "NPER  2" => "NPER  3", "50.0  5  1.5" => "200.0  5  1.4\n  300.0  5  1.3"), f("tdis"))
    dbd = "  UNDER_RELAXATION  DBD\n  UNDER_RELAXATION_THETA  0.9\n  UNDER_RELAXATION_KAPPA  0.0001\n  UNDER_RELAXATION_GAMMA  0.0\n"
    _edit(s -> replace(s, "END nonlinear" => dbd * "END nonlinear"), f("ims"))
    return dir
end

test_model_selected("transport_unit") && @testset "Dry cells of a NEWTON model against mf6" begin
    # In mf6 the heads of the dry cells and of the cells below are equal here. Ours differ by rounding: with those flows
    # the concentrations are off by 0.14 in :double and :mixed.
    limits = (:double => (1.0e-6, 1.0e-6), :mixed => (1.0e-6, 1.0e-6), :single => (1.0e-5, 1.0e-4))
    for high in (15.7, 17.1)
        _tm_against_mf6((_...) -> nothing, dir -> _tm_dry_newton(dir, high), "t"; limits)
    end
end

# The same model after another flow model in one solution (a `ModelView`). An exchange connects a cell that dries to a wet cell of the other.
function _tm_dry_newton_pair(dir)
    _tm_dry_newton(dir, 15.7)
    f(name) = joinpath(dir, name)
    cp(f("nwt.dis"), f("other.dis"))
    write(f("other.nam"), replace(_drop_lines(read(f("nwt.nam"), String), "OC6"), "nwt.dis" => "other.dis"))
    write(f("pair.gwfgwf"), "BEGIN options\n  AUXILIARY ANGLDEGX CDIST\n  NEWTON\nEND options\n" * _rt_block("dimensions", ["  NEXG 1"]) * _rt_block("exchangedata", ["  2 2 8  1 2 12  1  50.0 50.0 1.0e-3 0.0 100.0"]))
    _edit(f("mfsim.nam")) do s
        s = replace(s, "BEGIN models\n" => "BEGIN models\n  GWF6  other.nam  other\n", "nwt.ims  nwt" => "nwt.ims  other  nwt")
        replace(s, "BEGIN exchanges\n" => "BEGIN exchanges\n  GWF6-GWF6  pair.gwfgwf  other  nwt\n")
    end
    return dir
end

# Columns of 3 dry cells on a layer with the water table, in `nodes` cells (DISU). Below cell 1 are two cells, below cells 4 and 5 one, and below
# cells 6 and 7 one. A recharge of 1e-11 m³/d falls on cells 3 and 4, and none on the others.
function _tm_dry_disu(dir)
    layer1 = [(0, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 80)]
    others = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 60), (60, 80)]
    cells = [(k, a, b) for k in 1:4 for (a, b) in (k == 1 ? layer1 : others)]
    n = length(cells)
    con = map(enumerate(cells)) do (i, (k, a, b))
        [
            (i, 1, 0.0, 0.0); [
                abs(l - k) == 1 ? (m, 0, 0.5, 10.0 * (min(b, d) - max(a, c))) : (m, 1, 0.5 * (b - a), 10.0) for (m, (l, c, d)) in enumerate(cells)
                    if (abs(l - k) == 1 && min(b, d) > max(a, c)) || (l == k == 4 && (a == d || b == c))
            ]
        ]
    end
    entries = reduce(vcat, con)
    long_row_transport(dir; n = 4)
    f(name) = joinpath(dir, name)
    edges = sort!(unique!([v for (_, a, b) in cells for v in (a, b)]))
    write(
        f("grid.disu"), "BEGIN options\nEND options\n" * _rt_block("dimensions", ["  NODES $n", "  NJA $(length(entries))"]) *
            _rt_block("griddata", [_rt_array("top", [5.0 - k for (k, _, _) in cells]) * _rt_array("bot", [4.0 - k for (k, _, _) in cells]) * _rt_array("area", [10.0 * (b - a) for (_, a, b) in cells])]) *
            _rt_block("connectiondata", [_rt_array("iac", length.(con)) * join(_rt_array(name, getindex.(entries, d)) for (d, name) in enumerate(("ja", "ihc", "cl12", "hwva")))]),
    )
    package(name, records) = write(f("flow.$name"), "BEGIN options\n  AUXILIARY c\nEND options\n" * _rt_block("dimensions", ["  MAXBOUND $(length(records))"]) * _rt_block("period 1", records))
    package("chd", ["  $(n - 5) 0.7 1.0", "  $n 0.4 0.0"])
    package("rch", ["  3 1.0e-13 1.0", "  4 1.0e-13 1.0"])
    _edit(s -> replace(_drop_lines(s, r"WEL6|STO6"), "SAVE_FLOWS\n" => "SAVE_FLOWS\n  NEWTON\n", "DIS6 grid.dis" => "DISU6 grid.disu"), f("flow.nam"))
    _edit(s -> replace(s, "  SAVE_SPECIFIC_DISCHARGE\n" => "", "CONSTANT 0\n" => "CONSTANT 1\n"), f("flow.npf"))
    _edit(s -> replace(s, "10.0" => "0.6"), f("flow.ic"))
    _edit(s -> replace(_drop_lines(s, r"DSP6|CNC6"), "DIS6 grid.dis" => "DISU6 grid.disu"), f("trans.nam"))
    _edit(s -> _drop_lines(s, r"wel-1"), f("trans.ssm"))
    return dir
end

# The flows transport gets from the flow model after a step: 0 below the dry cells that no water enters, nor the dry cells above them.
# Returns how many flows other than 0 are taken out, and how many below dry cells stay.
function _tm_check_dry_flows(s)
    t = last(s.sols).model
    ff, conn, view = t.field, t.conn, t.flow.m
    m, off = ModflowGPU._vmodel(view), Int(ModflowGPU._voffset(view))
    q, out = Array(m.flowja), Array(ff.flowja)
    gia, exchange = Array(m.csr.ia), isnothing(m.exgentry) ? falses(length(q)) : Array(m.exgentry)
    leaks(n) = any(ii -> exchange[ii] && q[ii] != 0, (gia[n + off] + 1):(gia[n + off + 1] - 1))
    water = [leaks(n) for n in 1:conn.nodes]
    view isa ModflowGPU.ModelView && (q = q[view.part.jamap])
    dry = (Array(ff.sat) .== 0) .& (isempty(ff.strgss) ? true : Array(ff.strgss) .+ Array(ff.strgsy) .== 0)
    water .|= .!dry .| (Array(m.ibound)[off .+ (1:conn.nodes)] .< 0)
    for ip in ModflowGPU._vpackages(view)
        pkg = m.packages[ip]
        nodes, rates = Array(pkg.nodelist)[1:pkg.nbound], Array(pkg.simvals)[1:pkg.nbound]
        water[nodes[rates .!= 0] .- off] .= true
    end
    row(n) = (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
    vertical(ii) = conn.ihc[conn.jas[ii]] == 0
    below = [[ii for ii in row(n) if vertical(ii) && conn.ja[ii] > n] for n in 1:conn.nodes]
    # From the top down: the cells above have lower numbers.
    for n in 1:conn.nodes, ii in row(n)
        k = conn.ja[ii]
        water[n] |= !vertical(ii) ? q[ii] != 0 : k > n ? false : dry[k] && length(below[k]) == 1 ? water[k] : q[ii] != 0
    end
    expected, taken, kept = copy(q), 0, 0
    for n in findall(dry), ii in below[n]
        if !water[n] && length(below[n]) == 1
            back = only(k for k in row(conn.ja[ii]) if conn.ja[k] == n)
            taken += q[ii] != 0
            expected[ii] = expected[back] = 0
        else
            kept += q[ii] != 0
        end
    end
    connections = [ii for n in 1:conn.nodes for ii in row(n)]
    @test out[connections] == expected[connections]
    # The flow imbalance of each cell stays (storage and packages are in the diagonal).
    rest(x, n) = x[conn.ia[n]] - sum(x[row(n)])
    @test all(n -> isapprox(rest(out, n), rest(q, n); atol = 20 * eps(eltype(q)) * maximum(abs, q[row(n)])), 1:conn.nodes)
    return [taken, kept]
end

test_model_selected("transport_unit") && @testset "Flows below dry NEWTON cells" begin
    mktempdir() do tmp
        makes = ("one" => dir -> _tm_dry_newton(dir, 15.7), "pair" => _tm_dry_newton_pair, "disu" => _tm_dry_disu)
        for (name, make) in makes
            dir = make(joinpath(tmp, name))
            for_each_precision() do p
                # With the closures of the model the heads are so close to the exact ones that no rounding flows are left (T9.21, T9.25).
                closures = (; outer_dvclose = 1.0e-6, inner_dvclose = 1.0e-7, inner_rclose = 1.0e-7)
                s = initialize(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false, preconditioner = :mc_ilu0, closures)
                taken, kept = sum(_ -> (ModflowGPU.update(s); _tm_check_dry_flows(s)), 1:(name == "disu" ? 2 : 8))
                @info "flows below dry cells, $name, :$(p.preset)" taken kept
                p.T === Float64 && @test taken > 0  # in :single the heads can be equal
                name == "disu" && @test kept > 0
                finalize_simulation(s)
            end
        end
        # Without NEWTON the field holds the array of the flow model.
        s = initialize(wetdry_transport(joinpath(tmp, "wd"); sorption = false); backend = TEST_BACKEND, precision = :double, write_output = false)
        @test last(s.sols).model.field.flowja === first(s.sols).model.flowja
        finalize_simulation(s)
    end
end

# T9.20: a transport step on these flows that is repeated with the second preconditioner gives the bits of one that starts with it.
test_model_selected("transport_unit") && @testset "Repeating a transport step with dry NEWTON cells" begin
    mktempdir() do tmp
        dir = _tm_dry_newton(joinpath(tmp, "m"), 15.7)
        for_each_precision() do p
            sims = [initialize(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false) for _ in 1:2]
            for step in 1:8
                foreach(ModflowGPU.prepare_time_step, sims)
                for (i, s) in enumerate(sims)
                    ModflowGPU._sln_ca!(s, 1)
                    sol = s.sols[2]
                    period = s.steps[s.istep].kper
                    ModflowGPU._start_with!(sol, i == 1 ? :ilu0 : :mc_ilu0, period)
                    ModflowGPU.prepare_solve(s, 2)
                    if i == 2
                        start = ModflowGPU.timestep_start(sol.model, sol.solver)
                        ModflowGPU.solve(s, 2)
                        ModflowGPU._start_with!(sol, :ilu0, period)
                        ModflowGPU.restart_timestep!(sol.model, sol.solver, start)
                        ModflowGPU._start_outer!(s, sol)
                    end
                    @test ModflowGPU._outer_iterations!(s, 2)
                    ModflowGPU.finalize_solve(s, 2)
                end
                @test isequal((Array(s.sols[2].model.c) for s in sims)...)
                foreach(ModflowGPU.finalize_time_step, sims)
            end
            foreach(finalize_simulation, sims)
        end
    end
end

# Four columns of sand in m and s, 3 cm wide, on a water table in the lowest of 4 layers: recharge of 2e-11 to 5e-10 m³/s
# with concentration 1 passes through completely dry cells. `large`: a flow in m³/s between two separate cells of the model.
function _tm_small_flows(dir; large = 0.0)
    long_row_transport(dir; n = large > 0 ? 7 : 4)
    f(name) = joinpath(dir, name)
    package(name, records) = write(f("flow.$name"), "BEGIN options\n  AUXILIARY c\nEND options\n" * _rt_block("dimensions", ["  MAXBOUND $(length(records))"]) * _rt_block("period 1", records))
    _edit(s -> replace(s, "NLAY 1" => "NLAY 4", "10.0" => "0.03", "CONSTANT 1.0\n  botm LAYERED\n    CONSTANT 0.0" => "CONSTANT 0.12\n  botm LAYERED\n    CONSTANT 0.09\n    CONSTANT 0.06\n    CONSTANT 0.03\n    CONSTANT 0.0", "CONSTANT 1.0" => "CONSTANT 0.03"), f("grid.dis"))
    _edit(s -> replace(_drop_lines(s, r"WEL6|STO6"), "SAVE_FLOWS\n" => "SAVE_FLOWS\n  NEWTON\n"), f("flow.nam"))
    _edit(s -> replace(s, "CONSTANT 0\n" => "CONSTANT 1\n", "CONSTANT 10.0" => "CONSTANT 1.0e-4"), f("flow.npf"))
    _edit(s -> replace(s, "10.0" => "0.015"), f("flow.ic"))
    heads = ["  4 1 1 0.015 0.0", "  4 1 4 0.015 0.0"]
    if large > 0
        k = "    INTERNAL\n      1.0e-4 1.0e-4 1.0e-4 1.0e-4 1.0e-4 $(large / 0.03 / 0.005) $(large / 0.03 / 0.005)\n"
        _edit(s -> replace(s, "END griddata" => "  idomain LAYERED\n" * "    INTERNAL\n      1 1 1 1 0 0 0\n"^3 * "    INTERNAL\n      1 1 1 1 0 1 1\nEND griddata"), f("grid.dis"))
        _edit(s -> replace(s, "k\n    CONSTANT 1.0e-4\n" => "k LAYERED\n" * k^4), f("flow.npf"))
        append!(heads, ["  4 1 6 0.025 0.0", "  4 1 7 0.020 0.0"])
    end
    package("chd", heads)
    package("rch", ["  1 1 $j $(q / 0.03^2) 1.0" for (j, q) in enumerate((2.0e-11, 1.0e-10, 5.0e-10, 2.0e-10))])
    _edit(s -> replace(s, "4.0e5 2 1.0" => "2.0e6 5 1.0"), f("sim.tdis"))
    _edit(s -> _drop_lines(s, r"DSP6|CNC6"), f("trans.nam"))
    _edit(s -> _drop_lines(s, r"wel-1"), f("trans.ssm"))
    _edit(s -> replace(s, "CENTRAL" => "UPSTREAM"), f("trans.adv"))
    for name in ("flow", "trans")
        # mf6 does not converge on such small coefficients without scaling, nor with its pseudo-transient steps.
        _edit(f("$name.ims")) do s
            s = replace(s, r"_MAXIMUM \d+" => "_MAXIMUM 500", r"INNER_RCLOSE \S+" => "INNER_RCLOSE 1.0e-13", "END linear" => "  SCALING_METHOD DIAGONAL\nEND linear")
            (name == "flow" ? "BEGIN options\n  NO_PTC ALL\nEND options\n" : "") * s
        end
    end
    return dir
end

test_model_selected("transport_unit") && @testset "Small flows through dry NEWTON cells against mf6" begin
    # A limit in the units of the flows, or relative to the largest flow, takes the recharge out: the concentration below is 0 instead of 1.
    # In :double the difference, 4e-6, is that of mf6's flows, which are out of balance by 1.9e-15 in a cell (ours by 6e-19).
    limits = (:double => (1.0e-5, 1.0e-5), :single => (1.0e-4, 1.0e-4))
    for large in (0.0, 1.0)
        _tm_against_mf6(dir -> _tm_small_flows(dir; large), "trans"; limits) do p, r, dir, out
            @test minimum(read_head(open_head_file(joinpath(out, "trans.ucn")), 5)[1:4, :, 2:3]) > 0.99
        end
    end
end

# T9.15: the wetting model with recharge `rate` on the cell above the constant head (cell 1). It
# drains until its head is a few spacings of MF6's Float64 heads (1.8e-15 m) above its bottom, and its
# outflow is that of the rounded heads: MF6's own budget of the cell is out of balance.
function _tm_draining(dir, rate; shift = 0.0)
    wetdry_transport(dir; sorption = false)
    chmod(dir, 0o755; recursive = true)
    _wd_draining(dir; rate, shift)
    return dir
end

# test/models/wetdry in `dir` with recharge `rate` on cell 1, all elevations and heads moved by `shift`.
function _wd_draining(dir; rate, shift = 0.0, k33 = 0.5, strt = 14.0, wetfct = 0.5)
    f(ext) = joinpath(dir, "wd.$ext")
    _edit(s -> replace(s, "  1 1 1  1.0e-4" => "  1 1 1  $rate"), f("rch"))
    _edit(s -> replace(s, "CONSTANT  0.5" => "CONSTANT  $k33", "WETFCT  0.5" => "WETFCT  $wetfct"), f("npf"))
    _edit(s -> replace(s, "14.0" => "$(strt + shift)"), f("ic"))
    shift == 0 && return dir
    _edit(s -> replace(s, r"(?<=2 1 1  )\S+" => x -> "$(parse(Float64, x) + shift)"), f("chd"))
    for d in filter(endswith(".dis"), readdir(dir; join = true))
        _edit(d) do s
            k = first(findfirst(r"^ *top"m, s))
            s[1:(k - 1)] * replace(s[k:end], r"-?\d+\.\d+" => x -> "$(parse(Float64, x) + shift)")
        end
    end
    return dir
end

test_model_selected("transport_unit") && @testset "A cell that drains to its bottom against mf6" begin
    # Before T9.15: 0.01 dried in another step than in mf6, 0.0122 did not converge, 0.0127 had the
    # heads of mf6 and a CHD flow off by 25 of 135. With a bottom at elevation 0 (`shift` −10) MF6's heads
    # resolve any height: the cell never dries and passes its recharge on.
    limit = (1.0e-6, 1.0e-6)
    for (rate, shift, presets) in ((0.01, 0.0, (:double,)), (0.0122, 0.0, (:double, :mixed)), (0.0127, 0.0, (:double,)), (0.01, -10.0, (:double,)))
        _tm_against_mf6(dir -> _tm_draining(dir, rate; shift), "t"; limits = Tuple(p => limit for p in presets)) do p, r, dir, out
            theirs, ours = joinpath(dir, "wd.cbc"), joinpath(out, "wd.cbc")
            @test dependent_file_difference(joinpath(dir, "wd.hds"), joinpath(out, "wd.hds")) < 1.0e-10
            @test budget_file_difference(theirs, ours) < 1.0e-8
            chd = [reduce(vcat, x.q for x in ModflowGPU.read_budget(ModflowGPU.open_budget_file(f); text = "CHD")) for f in (theirs, ours)]
            @test isapprox(chd[1], chd[2]; rtol = 1.0e-9)
            if shift != 0
                wet = [read_head(open_head_file(joinpath(d, "wd.hds")), 1)[1] for d in (dir, out)]
                @test all(h -> 0 <= h < 1.0e-9, wet)
                @test chd[2][1] < -rate * 1.0e4  # the recharge of cell 1 leaves through the constant head
            end
        end
    end
    # Float32 heads near the bottom are 2.4e-7 m apart (offsets from STRT, 4 m above it): the cell dries
    # in the first step, in mf6 in the third. From there on the heads agree.
    isfile(RUN_MF6) && for_each_precision(; presets = (:single,)) do p
        mktempdir() do tmp
            dir = _tm_draining(joinpath(tmp, "m"), 0.0168)
            _run_mf6(dir)
            r = run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = joinpath(tmp, "o"))
            @test r.converged
            a, b = (open_head_file(joinpath(d, "wd.hds")) for d in (dir, joinpath(tmp, "o")))
            @test length(a) == length(b)
            @test maximum(maximum(abs, read_head(a, k) .- read_head(b, k)) for k in 3:length(a)) < 1.0e-4
        end
    end
end

# The flows of draining cells over a range of recharge rates: each depends on the last digits of
# MF6's heads (before T9.15 these agreed for about 1 rate in 6). The last two drain cells above active
# cells, whose heads MF6's rounding disturbs too (without the rounding of those rows: no convergence).
test_model_selected("transport_unit") && isfile(RUN_MF6) && @testset "Draining cells, flows against mf6" begin
    rates = [(; rate) for rate in 0.006:0.0022:0.0218]
    above = [(; rate = 0.03359, k33 = 1.3, strt = 12.0, wetfct = 0.9), (; rate = 0.02882, k33 = 1.3, wetfct = 0.9)]
    for kw in [rates; above], preset in (:double,)
        mktempdir() do tmp
            dir = cp(joinpath(@__DIR__, "..", "models", "wetdry"), joinpath(tmp, "m"))
            chmod(dir, 0o755; recursive = true)
            _wd_draining(dir; kw...)
            _run_mf6(dir)
            out = joinpath(tmp, "o")
            @test run_simulation(dir; backend = TEST_BACKEND, precision = preset, outdir = out).converged
            @test dependent_file_difference(joinpath(dir, "wd.hds"), joinpath(out, "wd.hds")) < 1.0e-8
            @test budget_file_difference(joinpath(dir, "wd.cbc"), joinpath(out, "wd.cbc")) < 1.0e-7
        end
    end
end

# ats02 of T6.16 with the retries of its review (test/unit/ats_test.jl `_ats02_retry`): period
# 2 fails twice with cells that rewet in the failed tries.
function _tm_retry(dir; kw...)
    cp(joinpath(@__DIR__, "..", "models", "ats", "ats02"), dir)
    chmod(dir, 0o755; recursive = true)
    f(ext) = joinpath(dir, "gwf_ats02a.$ext")
    _edit(s -> replace(s, "OUTER_MAXIMUM  50" => "OUTER_MAXIMUM  12"), f("ims"))
    _edit(s -> replace(s, r"^  1  1.0  1.0e-5  2.0"m => "  1  10.0  1.0e-5  10.0"), f("ats"))
    _edit(s -> replace(s, r"10.0  1  1.0\nEND"i => "0.5  1  1.0\nEND"), f("tdis"))
    return add_transport!(dir, "gwf_ats02a", "gwf_ats02a.tdis"; strt = [[1.0], [2.0], [4.0], [8.0], [16.0]], sorption = false, kw...)
end

test_model_selected("transport_unit") && @testset "Retry of a failed time step against mf6" begin
    _tm_against_mf6(_tm_retry, "t"; limits = (:double => (1.0e-6, 1.0e-6), :single => (1.0e-3, 1.0e-3))) do p, r, dir, out
        n = count("will be retried", read(joinpath(dir, "mfsim.lst"), String))
        @test n > 0 && length(unique(x -> (x.step.kper, x.step.kstp, x.step.delt), r.retried)) == n
        p.preset === :double && @test _wetting_lines(joinpath(dir, "t.lst")) == _wetting_lines(joinpath(out, "t.lst"))
    end
end

# The transport model of the simulation in `dir` alone, on the files of its flow model, which mf6 wrote.
function _tm_from_files!(dir)
    _run_mf6(dir)
    return _flow_from_files!(dir, "flow", "trans.fmi")
end

# T9.4: SRC, SPC6, the observations and DEPENDENT_VARIABLE_SCALING in one model.
test_model_selected("transport_unit") && @testset "Sources, SPC6 and observations against mf6" begin
    make(dir) = write_files(mkpath(dir), source_transport_files())
    limits = [:double => (1.0e-8, 1.0e-8), :mixed => (1.0e-8, 1.0e-8), :single => (1.0e-5, 1.0e-4)]
    for (flow, build, presets) in (("in memory", make, 1:3), ("from files", _tm_from_files! ∘ make, 1:1))
        @testset "flow $flow" begin
            _tm_against_mf6(build, "trans"; limits = limits[presets]) do p, r, dir, out
                @test sort(basename.(r.obs_files)) == ["trans.cnc.obs.csv", "trans.obs.csv", "trans.src.obs.csv"]
                for f in r.obs_files
                    @test observation_file_difference(joinpath(dir, basename(f)), f) < (p.preset === :single ? 1.0e-4 : 1.0e-8)
                end
            end
        end
    end
end

# HIGHEST_SATURATED of SRC6: every cell of the upper layers has the one below it, and sources move down and back.
test_model_selected("transport_unit") && @testset "HIGHEST_SATURATED" begin
    mktempdir() do dir
        write_files(
            dir, source_transport_files(
                "trans.src" => "BEGIN options\n  HIGHEST_SATURATED\nEND options\nBEGIN dimensions\n  MAXBOUND 3\nEND dimensions\n" *
                    "BEGIN period 1\n  1 2 3 1.0\n  1 1 1 1.0\n  2 3 2 1.0\nEND period\n"
            )
        )
        s = initialize(dir; backend = TEST_BACKEND, precision = :single, write_output = false)
        ModflowGPU.update(s)
        m = s.sols[2].model
        k = findfirst(!isnothing, m.srctop)
        user = Int.(m.conn.nodeuser)  # 3 layers of 15 cells
        moved(dry) = begin
            ModflowGPU.move_to_highest_saturated!(m.srctop[k], m.packages[k], copyto!(similar(m.field.sat), Float32[!(u in dry) for u in user]))
            user[Array(m.packages[k].nodelist)]
        end
        @test moved(()) == [8, 1, 27]
        @test moved((8, 1, 27)) == [23, 16, 42]
        @test moved((8, 23)) == [38, 1, 27]
        @test moved((8, 23, 38)) == [38, 1, 27]  # none has water: the bottom cell
        finalize_simulation(s)
    end
end

test_model_selected("transport_unit") && isfile(RUN_MF6) && @testset "DEPENDENT_VARIABLE_SCALING against mf6" begin
    # The changes in the CSV file and the closures are those of the scaled concentrations: with
    # UNDER_RELAXATION SIMPLE the outer iterations are those of mf6.
    ims(relax) = "BEGIN options\n  CSV_OUTER_OUTPUT FILEOUT outer.csv\nEND options\nBEGIN nonlinear\n  OUTER_DVCLOSE 1.0e-8\n  OUTER_MAXIMUM 100\n$relax\nEND nonlinear\n" *
        "BEGIN linear\n  INNER_MAXIMUM 200\n  INNER_DVCLOSE 1.0e-9\n  INNER_RCLOSE 1.0e-9\n  LINEAR_ACCELERATION BICGSTAB\nEND linear\n"
    simple = ims("  UNDER_RELAXATION SIMPLE\n  UNDER_RELAXATION_GAMMA 0.7")
    dbd = ims("  UNDER_RELAXATION DBD\n  UNDER_RELAXATION_THETA 0.7\n  UNDER_RELAXATION_KAPPA 0.1\n  UNDER_RELAXATION_GAMMA 0.2\n  UNDER_RELAXATION_MOMENTUM 0.1\n  BACKTRACKING_NUMBER 5\n  BACKTRACKING_TOLERANCE 1.1\n  BACKTRACKING_REDUCTION_FACTOR 0.5\n  BACKTRACKING_RESIDUAL_LIMIT 1.0e-3")
    for (name, file) in (("simple", simple), ("dbd", dbd))
        make(dir) = write_files(mkpath(dir), source_transport_files("trans.ims" => file))
        _tm_against_mf6(make, "trans"; limits = [:double => (1.0e-7, 1.0e-7)]) do p, r, dir, out
            changes(d) = [parse(Float64, split(l, ',')[7]) for l in readlines(joinpath(d, "outer.csv"))[2:end]]
            theirs, ours = changes(dir), changes(out)
            @test length(theirs) == length(ours)
            name == "simple" && @test length(theirs) > 100 && maximum(abs, theirs .- ours) < 1.0e-7
        end
    end
    # A dry cell holds DHDRY, which becomes the scale: mf6 then changes no concentration at all.
    function dry(dir)
        wetdry_transport(dir; sorption = false)
        chmod(dir, 0o755; recursive = true)
        return _edit(s -> replace(s, "  SAVE_FLOWS\n" => "  SAVE_FLOWS\n  DEPENDENT_VARIABLE_SCALING\n"; count = 1), joinpath(dir, "t.nam"))
    end
    mktempdir() do tmp
        dir = joinpath(tmp, "m")
        dry(dir)
        _run_mf6(dir)
        for_each_precision() do p
            r = run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = joinpath(tmp, "out"))
            @test dependent_file_difference(joinpath(dir, "t.ucn"), joinpath(tmp, "out", "t.ucn")) < (p.preset === :single ? 1.0e-5 : 1.0e-9)
            @test r.steps[end].outer.iterations == r.steps[end].outer.inner == 1
        end
    end
end

# The records of a budget file that lie beyond MAXBOUND of an SPC6 file (T9.4): MF6 checks NBOUND of the
# step before, so not in the first step.
test_model_selected("transport_unit") && isfile(RUN_MF6) && @testset "MAXBOUND of SPC6 with FMI6 files" begin
    ssm = "trans.ssm" => "BEGIN options\nEND options\nBEGIN sources\nEND sources\nBEGIN fileinput\n  wel-1 SPC6 FILEIN w.spc\nEND fileinput\n"
    period(k) = "BEGIN period $k\n  1 CONCENTRATION 7.0\nEND period\n"
    spc(periods) = "w.spc" => "BEGIN dimensions\n  MAXBOUND 2\nEND dimensions\n" * periods
    mktempdir() do tmp
        base = _tm_from_files!(write_files(mkpath(joinpath(tmp, "base")), core_transport_files()))
        function run_both(name, files...)
            dir = cp(base, joinpath(tmp, name))
            write_files(dir, files)
            out = _run_mf6_output(dir)
            e = try
                run_simulation(dir; backend = TEST_BACKEND, precision = :double, outdir = joinpath(tmp, "$name-out"))
                nothing
            catch e
                e
            end
            return out, e
        end
        # Record 3 is a sink, whose concentration MF6 does not use.
        out, e = run_both("first", ssm, spc(period(1)))
        @test occursin("Normal termination", out) && isnothing(e)
        @test dependent_file_difference(joinpath(tmp, "first", "trans.ucn"), joinpath(tmp, "first-out", "trans.ucn")) < 1.0e-8
        out, e = run_both("second", ssm, spc(period(1) * period(2)))
        @test e isa MF6InputError && occursin("MAXBOUND set less than the number of boundaries", e.msg)
        @test occursin(replace(e.msg, r"\s+" => ""), replace(out, r"\s+" => ""))
        # With MIXED the value of record 3 matters: undefined in MF6.
        _, e = run_both("mixed", "trans.ssm" => replace(last(ssm), "w.spc" => "w.spc MIXED"), spc(period(1)))
        @test e isa MF6InputError && occursin("MAXBOUND", e.msg)
    end
end

test_model_selected("transport_unit") && @testset "Input MF6 rejects" begin
    src(records) = ["trans.src" => (r"MAXBOUND 3(.|\n)*" => "MAXBOUND 1\nEND dimensions\nBEGIN period 1\n$records\nEND period\n")]
    obs(line) = ["trans.obs" => ("  c1 " => "  $line\n  c1 ")]
    spc(old, new) = ["trans.wel.spc" => (old => new)]
    sources = [
        ("SRC outside the active cells", src("  3 1 5 1.0 x")),
        ("SRC beyond MAXBOUND", src("  1 1 2 1.0 x\n  1 1 3 1.0 x")),
        ("SRC periods 2, 1", ["trans.src" => ("BEGIN period 3" => "BEGIN period 1")]),
        ("SPC6 MAXBOUND", ["trans.wel.spc" => ("MAXBOUND 4" => "MAXBOUND 2"), "trans.wel.spc" => (r"  3 CONCENTRATION.*\n  3 TEMP.*\n" => "")]),
        ("SPC6 BNDNO", spc("  2 CONCENTRATION 1000.0", "  5 CONCENTRATION 1000.0")),
        ("SPC6 keyword", spc("CONCENTRATION 7.0", "CONC 7.0")),
        ("SPC6 series without TS6", ["trans.wel.spc" => ("  TS6 FILEIN trans.wel.spc.ts\n" => "")]),
        ("SPC6 list for a list package", ["trans.ssm" => (r"trans.wel.spc +MIXED" => "trans.rch.spc")]),
        ("SPC6 list for RCHA", ["trans.ssm" => ("trans.rch.spc" => "trans.wel.spc")]),
        ("observed cells not connected", obs("bad FLOW-JA-FACE 1 2 2 1 2 4")),
        ("observation in an inactive cell", obs("bad CONCENTRATION 3 1 5")),
        ("observation type of a flow model", obs("bad HEAD 1 2 2")),
        ("CNC twice with NOCHECK", ["mfsim.nam" => ("BEGIN options" => "BEGIN options\n  NOCHECK"), "trans.cnc" => ("  3 1 4 0.0 1.0 outlet" => "  1 3 1 0.0 1.0 inlet")]),
    ]
    cases = [
        ("CNC cell twice", ["trans.cnc" => ("  3 1 4 0.0 1.0" => "  1 3 1 0.0 1.0")]),
        ("CNC negative", ["trans.cnc" => ("  1 3 1 2.0 1.5" => "  1 3 1 -2.0 1.5")]),
        ("CG with ADV", ["trans.ims" => ("BICGSTAB" => "CG")]),
    ]
    for (name, edits) in [cases; sources]
        @testset "$name" begin
            files = transport_files(edits...; files = (name, edits) in sources ? source_transport_files() : core_transport_files())
            e = _tm_error(files; run = s -> run_simulation(s; backend = TEST_BACKEND, write_output = false))
            @test e isa MF6InputError
            (e isa MF6InputError && isfile(RUN_MF6)) || continue
            plain(s) = replace(replace(s, r" \(line: \"[^\"]*\"\)$" => ""), r"\s+" => "")
            theirs = mktempdir(d -> _run_mf6_output(write_files(d, files)))
            ok = occursin(plain(e.msg), plain(theirs))
            ok || @info "mf6 differs" name e.msg theirs
            @test ok
        end
    end
    # NOCHECK leaves out the check of `cnc_ck`, not that of the cells (T9.4).
    if isfile(RUN_MF6)
        nocheck = _tm_files("mfsim.nam" => ("BEGIN options" => "BEGIN options\n  NOCHECK"), "trans.cnc" => ("  1 3 1 2.0 1.5" => "  1 3 1 -2.0 1.5"))
        _tm_against_mf6((_...) -> nothing, dir -> write_files(mkpath(dir), nocheck), "trans"; limits = [:double => (1.0e-8, 1.0e-8)])
    end
    # Without ADV the matrix is symmetric: CG is accepted.
    files = _tm_files("trans.ims" => ("BICGSTAB" => "CG"), "trans.nam" => ("  ADV6  trans.adv\n" => ""))
    @test isnothing(_tm_error(files; run = s -> run_simulation(s; backend = TEST_BACKEND, write_output = false)))
end

# T9.11: read and write by address as a coupled model does, against libmf6 (validation/libmf6_write_transport.jl). In every step the `set` values are read, get
# 0.75 times their value plus 0.5, and all values are compared at the end of the step. `how`: `set_value`, the host mirror, or the device array where a value has one of its own.
function _tm_write(s, a, how)
    if how === :device && occursin("SPC", a)
        p = get_value_ptr(s, a; device = true)
        p .= eltype(p)(0.75) .* p .+ eltype(p)(0.5)
    elseif how === :mirror
        p = get_value_ptr(s, a)
        p .= 0.75 .* p .+ 0.5
    else
        set_value(s, a, 0.75 .* get_value(s, a) .+ 0.5)
    end
    return nothing
end

test_model_selected("transport_unit") && @testset "Addresses of a transport model against libmf6" begin
    p03 = joinpath(REFERENCE_DIR, "mf6examples", "ex-gwt-mt3dms-p03")
    function example(dir)
        mkpath(dir)
        for f in filter(isfile, readdir(p03; join = true))
            write(joinpath(dir, basename(f)), read(f))
        end
        _edit(t -> replace(t, r"365.0+ +730" => "2.5  5"), joinpath(dir, "ex-gwt-mt3dms-p03.tdis"))
        for ims in ("gwf-p03-mf6.ims", "gwt_p03-mf6.ims")
            _edit(t -> replace(t, r"(DVCLOSE|RCLOSE) +\S+"i => s"\1 1.0e-10"), joinpath(dir, ims))
        end
        return dir
    end
    # The array SPC6 file is the first record of FILEINPUT, but belongs to the second flow package.
    fileinput = "  wel-1  SPC6  FILEIN  trans.wel.spc  MIXED\n", "  rch-1  SPC6  FILEIN  trans.rch.spc\n"
    small(dir) = write_files(
        mkpath(dir), transport_files(
            "trans.ssm" => (join(fileinput) => join(reverse(fileinput))), "trans.wel.spc" => ("  TS6 FILEIN trans.wel.spc.ts\n" => ""),
            "trans.wel.spc" => ("wellconc" => "4.0"),
        ),
    )
    # Values from time series: written after `prepare_time_step` they count, but not those of the array SPC6 file, which `spc_ad` takes from the input again.
    series(name, a, b) = "BEGIN attributes\n  NAME $name\n  METHOD linear\nEND attributes\nBEGIN timeseries\n  0.0 $a\n  20.0 $b\nEND timeseries\n"
    linked(dir) = write_files(
        mkpath(dir), merge(
            transport_files(
                "trans.cnc" => ("  BOUNDNAMES\n" => "  BOUNDNAMES\n  TS6 FILEIN trans.cnc.ts\n"), "trans.cnc" => ("1 3 1 2.0" => "1 3 1 inflow"),
                "trans.src" => ("  HIGHEST_SATURATED\n" => "  HIGHEST_SATURATED\n  TS6 FILEIN trans.src.ts\n"), "trans.src" => ("0.25" => "load"),
                "trans.rch.spc" => ("  PRINT_INPUT\n" => "  TAS6 FILEIN trans.rch.tas\n"), "trans.rch.spc" => ("BEGIN period 2" => "BEGIN period 1\n  concentration TIMEARRAYSERIES rain\nEND period\nBEGIN period 3"),
            ), Dict(
                "trans.cnc.ts" => series("inflow", 1.0, 21.0), "trans.src.ts" => series("load", 0.1, 2.1),
                "trans.rch.tas" => "BEGIN attributes\n  NAME rain\n  METHOD linear\nEND attributes\nBEGIN time 0.0\n  CONSTANT 100.0\nEND time\nBEGIN time 20.0\n  CONSTANT 900.0\nEND time\n",
            ),
        ),
    )
    spc = ["__INPUT__/TRANS/SSM-SPC2/CONCENTRATION", "TRANS/SPC-2/DBLVEC"]
    models = (
        ("mt3dms-p03", example, isdir(p03), "GWT_P03-MF6", ["CNC-1/TSPVAR"], String[]),
        ("all packages", small, true, "TRANS", ["CNC-1/TSPVAR", "SRC-1/SMASSRATE"], spc),
        ("time series", linked, true, "TRANS", ["CNC-1/TSPVAR", "SRC-1/SMASSRATE"], ["__INPUT__/TRANS/SSM-SPC1/CONCENTRATION", "TRANS/SPC-2/DBLVEC"]),
    )
    for (name, make, there, model, own, others) in models
        there && libmf6_available() || (@info "Skipping the addresses of $name: no reference/ or libmf6"; continue)
        mktempdir() do tmp
            dir = make(joinpath(tmp, "m"))
            sets = [["$model/X"]; ["$model/$a" for a in own]; others]
            gets = ["$model/$a" for a in ["XOLD"; "IBOUND"; ["$(first(split(a, '/')))/$v" for a in own for v in ("NODELIST", "SIMVALS", "NBOUND", "MAXBOUND")]]]
            lib = cp(dir, joinpath(tmp, "lib"))
            write(joinpath(lib, "addresses.txt"), join([["set $a" for a in sets]; ["get $a" for a in gets]], "\n"))
            run_libmf6_script("libmf6_write_transport.jl", lib, joinpath(tmp, "out"))
            ref = deserialize(joinpath(tmp, "out", "values.jls"))
            for how in (:set_value, :mirror, :device), preset in TEST_PRESETS
                p = (; preset, T = preset === :single ? Float32 : Float64)
                s = initialize(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false)
                @test issubset([sets; gets], var_addresses(s)) && issubset(sets, input_addresses(s))
                rtol = p.T === Float64 ? 1.0e-8 : 1.0e-4
                worst = 0.0
                for d in ref
                    prepare_time_step(s)
                    for a in sets
                        # A value written on the device is not seen on the host.
                        # (libmf6 has the arrays of a TAS6 file in DBLVEC from `prepare_solve` on.)
                        how === :device && a in others || name == "time series" && endswith(a, "DBLVEC") || @test isapprox(get_value(s, a), d["before $a"]; rtol, atol = 1.0e-6)
                        _tm_write(s, a, how)
                    end
                    do_time_step(s)
                    for a in [sets; gets]
                        how === :device && a in others && continue
                        x, y = get_value(s, a), d[a]
                        @test length(x) == length(y)
                        # (libmf6 leaves the SIMVALS of records that are not in force undefined, sometimes NaN.)
                        n = endswith(a, "SIMVALS") ? Int(only(d[replace(a, "SIMVALS" => "NBOUND")])) : length(y)
                        x, y = vec(x)[1:n], vec(y)[1:n]
                        worst = max(worst, maximum(abs.(x .- y); init = 0.0) / max(maximum(abs, y; init = 0.0), 1.0))
                    end
                    finalize_time_step(s)
                end
                @info "addresses of $name against libmf6, :$(p.preset), $how: largest relative difference $worst"
                @test worst < rtol && length(ref) == length(s.steps)
                # BMI: the grid of a variable has its size.
                for a in [sets; gets]
                    @test BMI.get_grid_size(s, BMI.get_var_grid(s, a)) == length(get_value(s, a))
                end
                finalize_simulation(s)
            end
        end
    end
end

test_model_selected("transport_unit") && @testset "Addresses of SPC6 and CNC6: errors, and values set within a step" begin
    mktempdir() do dir
        write_files(dir, TRANSPORT_SIM)
        list, array = "__INPUT__/TRANS/SSM-SPC1/CONCENTRATION", "TRANS/SPC-2/DBLVEC"
        for_each_precision() do p
            s = initialize(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false)
            @test BMI.get_var_units(s, list) == "M/L3" && BMI.get_var_units(s, "TRANS/SRC-1/SMASSRATE") == "M/T"
            @test_throws DimensionMismatch set_value(s, list, [1.0])
            @test_throws ArgumentError get_value(s, "TRANS/SPC-1/DBLVEC")
            prepare_time_step(s)
            prepare_solve(s, 1)
            while !ModflowGPU.solve(s, 1) end
            finalize_solve(s, 1)
            prepare_solve(s, 2)
            ModflowGPU.solve(s, 2)
            set_value(s, list, [50.0, 0.0, 0.0])   # used from the next outer iteration on
            while !ModflowGPU.solve(s, 2) end
            finalize_solve(s, 2)
            a = get_value(s, "TRANS/X")
            finalize_simulation(s)
            s = initialize(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false)
            prepare_time_step(s)
            set_value(s, list, [50.0, 0.0, 0.0])
            do_time_step(s)
            @test isapprox(get_value(s, "TRANS/X"), a; rtol = p.T === Float64 ? 1.0e-8 : 1.0e-5)
            finalize_time_step(s)
            # A negative constant concentration on the device (`cnc_ck`).
            prepare_time_step(s)
            fill!(ModflowGPU.device_bound!(s, "TRANS/CNC-1/BOUND"), p.T(-1))
            @test_throws "LESS THAN ZERO" do_time_step(s)
            finalize_simulation(s)
        end
        # Two transport models in one solution: each has its own part of X.
        for_each_precision() do p
            s = initialize(write_files(mktempdir(dir), gwtgwt_files()); backend = TEST_BACKEND, precision = p.preset, write_output = false)
            prepare_time_step(s)
            a, b = get_value(s, "TRANS/X"), get_value(s, "TRANS2/X")
            set_value(s, "TRANS2/X", b .+ 1)
            @test get_value(s, "TRANS/X") == a && get_value(s, "TRANS2/X") ≈ b .+ 1
            get_value_ptr(s, "TRANS2/X") .+= 1
            do_time_step(s)
            # (A constant concentration is that of the package.)
            free1, free2 = (get_value(s, "$m/IBOUND") .> 0 for m in ("TRANS", "TRANS2"))
            @test get_value(s, "TRANS/XOLD")[free1] ≈ a[free1] && get_value(s, "TRANS2/XOLD")[free2] ≈ b[free2] .+ 2
            finalize_simulation(s)
        end
        m = ModflowGPU.MF6Model(dir; write_output = false)
        BMI.initialize(m)
        @test BMI.get_var_type(m, list) == "DOUBLE (3)" && BMI.get_var_type(m, array) == "DOUBLE (15)"
        @test BMI.get_var_grid(m, list) == BMI.get_var_grid(m, array) == BMI.get_var_grid(m, "TRANS/X")
        BMI.finalize(m)
    end
end

# T9.11: a flow model with loose closures leaves an imbalance of the flows in most cells; FMI6 reads the flows of mf6, so that they are the same.
test_model_selected("transport_unit") && isfile(RUN_MF6) && @testset "The budget term FLOW-CORRECTION against mf6" begin
    mktempdir() do tmp
        dir = joinpath(tmp, "m")
        files = _tm_files()
        files["flow.ims"] = replace(files["flow.ims"], r"DVCLOSE \S+" => "DVCLOSE 0.1", r"RCLOSE \S+" => "RCLOSE 0.1")
        write_files(mkpath(dir), files)
        _run_mf6(dir)
        _flow_from_files!(dir, "flow", "trans.fmi")
        _run_mf6(dir)
        records(d) = [vec(x) for x in ModflowGPU.read_budget(ModflowGPU.open_budget_file(joinpath(d, "trans.cbc")); text = "FLOW-CORRECTION")]
        ref = records(dir)
        @test length(ref) == 11 && count(!iszero, ref[end]) > 5 && maximum(maximum.(ref)) > 1.0e-3 && minimum(minimum.(ref)) < -1.0e-3
        for_each_precision() do p
            out = joinpath(tmp, String(p.preset))
            run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = out)
            ours = records(out)
            limit = p.T === Float64 ? 1.0e-7 : 1.0e-4
            d = maximum(maximum(abs, a .- b) for (a, b) in zip(ours, ref)) / maximum(maximum(abs, b) for b in ref)
            db = budget_file_difference(joinpath(dir, "trans.cbc"), joinpath(out, "trans.cbc"))
            dl = listing_budget_difference(joinpath(dir, "trans.lst"), joinpath(out, "trans.lst"))
            @info "FLOW-CORRECTION, :$(p.preset)" rate = d budget = db listing = dl
            @test length(ours) == length(ref) && d < limit && db < limit && dl < limit
        end
    end
end

test_model_selected("transport_unit") && @testset "EXPORT_ARRAY_ASCII as mf6 writes it" begin
    models = joinpath(@__DIR__, "..", "models")
    # Values with every form of G0.10.
    values(n) = join((x -> string(x)).([(-1.0)^i * 1.2345678912 * 10.0^(mod(7 * i, 23) - 9) for i in 1:n]), " ")
    function dis(dir)
        files = _tm_files("trans.ic" => ("    CONSTANT 0.5" => "    INTERNAL\n    $(values(45))"))
        for f in ("flow.dis", "flow.npf", "flow.ic", "flow.sto", "trans.mst", "trans.dis", "trans.ic")
            t = files[f]
            occursin(r"BEGIN options"i, t) || (t = "BEGIN options\nEND options\n" * t)
            files[f] = replace(t, r"BEGIN options"i => "BEGIN options\n  EXPORT_ARRAY_ASCII")
        end
        return write_files(mkpath(dir), files)
    end
    function copied(name)
        return function (dir)
            cp(joinpath(models, name), dir)
            chmod(dir, 0o755; recursive = true)
            for f in filter(endswith(r"\.(disv|disu|npf|ic)"), readdir(dir; join = true))
                t = read(f, String)
                occursin(r"BEGIN options"i, t) || (t = "BEGIN options\nEND options\n" * t)
                write(f, replace(t, r"BEGIN options"i => "BEGIN options\n  EXPORT_ARRAY_ASCII"; count = 1))
            end
            return dir
        end
    end
    if isfile(RUN_MF6)
        for (name, make) in (("DIS", dis), ("DISV", copied(joinpath("gnc", "gnc_disv"))), ("DISU", copied("disu_staggered")))
            mktempdir() do tmp
                dir, out = make(joinpath(tmp, "m")), mkpath(joinpath(tmp, "o"))
                before = readdir(dir)
                _run_mf6_output(dir)  # writes the files before the first step
                theirs = filter(f -> endswith(f, ".txt"), setdiff(readdir(dir), before))
                ModflowGPU.write_array_exports(load_simulation(dir), out)
                @test !isempty(theirs) && theirs == readdir(out)
                differs = filter(f -> read(joinpath(dir, f)) != read(joinpath(out, f)), theirs)
                isempty(differs) || @info "EXPORT_ARRAY_ASCII differs" name differs
                @test isempty(differs)
            end
        end
    else
        @info "Skipping EXPORT_ARRAY_ASCII against mf6: mf6 not found at $RUN_MF6"
    end
end

test_model_selected("transport_unit") && @testset "API of a transport model" begin
    mktempdir() do dir
        write_files(dir, core_transport_files())
        s = initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
        ModflowGPU.update(s)
        c = get_value(s, "TRANS/X")
        @test length(c) == 44 && c[Int(s.sols[2].model.conn.nodereduced[11])] == 3.0  # the constant concentration 2.0·1.5
        @test get_value(s, "TRANS/IBOUND")[11] == -1 || count(==(-1), get_value(s, "TRANS/IBOUND")) == 1
        @test_throws ArgumentError get_value(s, "TRANS/HREF")
        @test BMI.get_var_units(s, "TRANS/X") == "M/L3" && BMI.get_var_units(s, "TRANS/CNC-1/BOUND") == "M/L3"
        @test BMI.get_grid_size(s, BMI.get_var_grid(s, "TRANS/X")) == length(c)
        # New concentrations are the old ones of the next step; a new constant concentration holds.
        set_value(s, "TRANS/X", fill(2.0, length(c)))
        prepare_time_step(s)
        foreach(k -> (prepare_solve(s, k); k == 1 && (while !ModflowGPU.solve(s, 1) end; finalize_solve(s, 1))), 1:2)
        old = get_value(s, "TRANS/XOLD")
        ib = get_value(s, "TRANS/IBOUND")
        @test all(==(2.0), old[ib .> 0])
        while !ModflowGPU.solve(s, 2) end
        finalize_solve(s, 2)
        @test finalize_time_step(s)
        @test get_value(s, "TRANS/X") != old
        @test !all(iszero, get_value(s, "TRANS/CNC-1/SIMVALS"))
        finalize_simulation(s)
    end
end

# T9.22: the storage of short steps in the budget, with what the rounding of the old and new concentrations left.
test_model_selected("transport_unit") && @testset "The storage of small changes of large concentrations" begin
    mktempdir() do dir
        long_row_transport(dir; n = 48, layers = 8, delr = 3.0)
        write(joinpath(dir, "trans.ic"), "BEGIN griddata\n  strt\n    CONSTANT 1000.0\nEND griddata\n")
        write(joinpath(dir, "sim.tdis"), "BEGIN options\nEND options\nBEGIN dimensions\n  NPER 1\nEND dimensions\nBEGIN perioddata\n  1.0e-3 4 1.0\nEND perioddata\n")
        for_each_precision() do p
            r = ModflowGPU.run(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false)
            pd = maximum(b -> abs(ModflowGPU.percent_discrepancy(b)), r.budgets)
            @test r.converged && pd < 1.0e-4
        end
    end
end
