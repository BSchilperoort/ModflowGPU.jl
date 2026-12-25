# Multi-model solutions with convertible cells, REWET and NEWTON, and several IMS solutions
# (T6.15; src/gwf/exchange.jl, src/gwf/convertible.jl, src/stepping.jl):
#
# 1. Checks: the models of a solution must agree on NEWTON; what stays unsupported (XT3D or
#    GNC6 with convertible cells, NEWTON on an exchange between non-Newton models, an
#    exchange between two solutions); several solutions load with and without `strict`.
# 2. The merged model of a convertible pair: THICKSTRT saturations in the exchange condsat,
#    the standard-conductance flag of an exchange without NEWTON between Newton models.
# 3. The stepping API with two solutions: addresses (`SLN_2/MXITER`, the models of both
#    solutions), the per-solution call order, MF6Model's `get_subcomponent_count`, BMI grids.
# 4. Run parity against mf6 (run at test time) in `:single` and `:double` on
#    test/models/multimodel (generate.jl): MF6 autotests test_gwf_ifmod_newton.py,
#    test_par_gwf_newton.py (serial: the exchange with NEWTON), test_gwf_ifmod_rewet.py
#    (and a variant with positive WETDRY), test_gwf_ifmod_mult_exg.py,
#    test_par_gwf_disu_noverts.py (serial, four cases, and with XT3D on the exchange),
#    rewetting across an exchange, and
#    two IMS solutions in one solution group (MXITER 1 and 2).
# 5. T6.20: the PTC zero-residual fallback per NEWTON model in the solution's model order
#    (`sln_calc_ptc`), first outer iteration against libmf6 and run parity.
# 6. T6.21: exchange_keephead, a NEWTON model and a model without NEWTON with an exchange
#    with NEWTON and ATS6: a cell next to the exchange dries in a failed try and keeps the head
#    of the start of the step (`keephead`), which `gwf_gwf_fn` uses (run parity).
using ModflowGPU: load_simulation, solution_setup, simulation_solutions, GwfModel, MF6UnsupportedError, MF6InputError, MF6Model

const MM_MODELS = joinpath(@__DIR__, "..", "models", "multimodel")
const MM_CASES = [
    "ifmod_newton", "par_newton", "ifmod_rewet", "ifmod_rewet_h", "rewet_exchange", "ifmod_mult_exg", "disu_noverts_no",
    "disu_noverts_left", "disu_noverts_right", "disu_noverts_all", "disu_xt3d_all", "two_solutions", "two_solutions_mxiter",
    # T6.19: models with different options in one solution.
    "ifmod_newton_mixed", "par_newton_mixed", "ifmod_newton_mixed_sto", "rewet_exchange_mixed", "vertical_exchange", "vertical_exchange_cv",
    # T6.20: the PTC zero-residual fallback per NEWTON model.
    "ptc_zero_first", "ptc_zero_last",
    # T6.21: the exchange Newton term next to a cell kept at its head by a failed ATS try.
    "exchange_keephead",
]

# A copy of test case `case` in `dst` with `edit(file, text)` applied.
function _mm_copy(case, dst; edit = (f, t) -> t)
    mkpath(dst)
    for f in readdir(joinpath(MM_MODELS, case))
        write(joinpath(dst, f), edit(f, read(joinpath(MM_MODELS, case, f), String)))
    end
    return dst
end

_mm_error(f) = try
    f()
    nothing
catch e
    e
end

test_model_selected("multimodel_unit") && @testset "Multi-model, convertible and NEWTON: checks" begin
    mktempdir() do tmp
        # T6.19: what T6.15 rejected is supported with per-model options (`mixed`): NEWTON in
        # one model only, NEWTON on an exchange between models without NEWTON, an exchange
        # CELL_AVERAGING other than the models', NPF options that differ between the models.
        # The cases that agree keep one set of options (`mixed === nothing`).
        for (case, file, a, b) in (
                ("par_newton", "rightmodel.nam", "  NEWTON\n", ""),
                ("ifmod_rewet", ".gwfgwf", "  SAVE_FLOWS\n", "  SAVE_FLOWS\n  NEWTON\n"),
                ("ifmod_rewet", ".gwfgwf", "  SAVE_FLOWS\n", "  SAVE_FLOWS\n  CELL_AVERAGING LOGARITHMIC\n"),
                ("ifmod_rewet", "rightmodel.npf", "IHDWET  1", "IHDWET  0"),
            )
            d = _mm_copy(case, joinpath(tmp, "mixed_$(case)_$(hash(b))"); edit = (f, t) -> endswith(f, file) ? replace(t, a => b) : t)
            @test !isnothing(solution_setup(load_simulation(d)).mixed)
        end
        for case in ("ifmod_newton", "par_newton", "ifmod_rewet", "rewet_exchange", "ifmod_mult_exg")
            @test isnothing(solution_setup(load_simulation(joinpath(MM_MODELS, case))).mixed)
        end
        # T6.19 review: an exchange with NEWTON whose model-2 cells come first in the merged
        # model (uniform options) has them upstream on equal heads (`_CV_TIELO`), as MF6.
        for (order, tie) in (("leftmodel  rightmodel", false), ("rightmodel  leftmodel", true))
            d = _mm_copy("par_newton", joinpath(tmp, "tie_$tie"); edit = (f, t) -> f == "mfsim.nam" ? replace(t, "refmodel  leftmodel  rightmodel" => "refmodel  $order") : t)
            sol = solution_setup(load_simulation(d))
            @test isnothing(sol.mixed)
            s = initialize(load_simulation(d); write_output = false)
            ihcx = Array(only(s.sols).model.npf.cv.ihcx)
            ex = only(sol.exchanges)
            @test all(p -> ((ihcx[sol.conn.jas[p]] & ModflowGPU._CV_TIELO) != 0) == tie, ex.pos)
            @test count(x -> (x & ModflowGPU._CV_TIELO) != 0, ihcx) == (tie ? length(ex.pos) : 0)
            finalize_simulation(s)
        end
        # NEWTON models with STO6 next to NEWTON models without it (the pseudo-transient
        # continuation per model): still unsupported.
        d = _mm_copy("par_newton", joinpath(tmp, "nwsto"); edit = (f, t) -> f == "leftmodel.nam" ? replace(t, "  OC6" => "  STO6  leftmodel.sto  sto\n  OC6") : t)
        write(joinpath(d, "leftmodel.sto"), "BEGIN griddata\n  iconvert\n    CONSTANT  1\n  ss\n    CONSTANT  1.0e-5\n  sy\n    CONSTANT  0.1\nEND griddata\n\nBEGIN period  1\n  STEADY-STATE\nEND period  1\n")
        e = _mm_error(() -> solution_setup(load_simulation(d)))
        @test e isa MF6UnsupportedError && occursin("NEWTON models with STO6 and NEWTON models without it", e.msg)
        # XT3D with convertible cells in a multi-model solution.
        d = _mm_copy("ifmod_rewet", joinpath(tmp, "x3"); edit = (f, t) -> f == "leftmodel.npf" ? replace(t, "  SAVE_FLOWS\n" => "  SAVE_FLOWS\n  XT3D\n") : t)
        e = _mm_error(() -> solution_setup(load_simulation(d)))
        @test e isa MF6UnsupportedError && occursin("XT3D with convertible cells or NEWTON", e.msg)
        # XT3D on an exchange next to a DISU model without vertices: MF6's error (the
        # interface model has no cell coordinates); with vertices in both models it runs
        # (disu_xt3d_all below).
        for case in ("disu_noverts_left", "disu_noverts_right", "disu_noverts_no")
            d = _mm_copy(case, joinpath(tmp, "x3_$case"); edit = (f, t) -> endswith(f, ".gwfgwf") ? replace(t, "  PRINT_INPUT\n" => "  PRINT_INPUT\n  XT3D\n") : t)
            e = _mm_error(() -> solution_setup(load_simulation(d)))
            @test e isa MF6InputError && occursin("Vertices not specified for discretization package, but XT3D is active: GWFIM1_1/XT3D", e.msg)
        end
        # An exchange between models of two solutions: MF6's input error (T6.19).
        d = _mm_copy("two_solutions", joinpath(tmp, "xs"); edit = (f, t) -> f == "mfsim.nam" ? replace(t, "  ims6  pair.ims  left  right" => "  ims6  pair.ims  left\n  ims6  pair.ims  right") : t)
        sim = load_simulation(d)   # strict: several solutions are supported (T6.15)
        @test length(only(sim.solution_groups).solutions) == 3
        e = _mm_error(() -> initialize(sim; write_output = false))
        @test e isa MF6InputError && occursin("Two models are connected in a GWF exchange but they are in different solutions. GWF models must be in same solution: LEFT RIGHT", e.msg)
        # Several solutions without `strict` (T6.9 raised an ArgumentError).
        s = initialize(load_simulation(joinpath(MM_MODELS, "two_solutions"); strict = false); write_output = false)
        @test length(s.sols) == 2 && s.models == ["LEFT", "RIGHT", "CONV"]
        finalize_simulation(s)
    end
end

test_model_selected("multimodel_unit") && @testset "Multi-model, convertible and NEWTON: merged model" begin
    sim = load_simulation(joinpath(MM_MODELS, "ifmod_newton"))
    sol = solution_setup(sim)
    @test [p.spec.name for p in sol.models] == ["REFMODEL", "LEFTMODEL", "RIGHTMODEL"]
    for_each_precision() do p
        m = GwfModel(TEST_BACKEND, p.T, sol, 2)
        @test m.newton && !isnothing(m.npf.cv) && isnothing(m.wd)
        ihcx = Array(m.npf.cv.ihcx)
        ex = only(sol.exchanges)
        # The exchange has no NEWTON: standard conductance on its connections (bit 32), and
        # nowhere else.
        @test all(j -> (ihcx[j] & 32) != 0, sol.conn.jas[ex.pos])
        @test count(c -> (c & 32) != 0, ihcx) == length(ex.pos)
    end
    sol2 = solution_setup(load_simulation(joinpath(MM_MODELS, "par_newton")))
    m2 = GwfModel(TEST_BACKEND, Float64, sol2, 2)
    @test count(c -> (c & 32) != 0, Array(m2.npf.cv.ihcx)) == 0
    # REWET: the exchange connections for the exchange rewetting, kept out of the models' own.
    sol3 = solution_setup(load_simulation(joinpath(MM_MODELS, "rewet_exchange")))
    m3 = GwfModel(TEST_BACKEND, Float64, sol3, 1)
    @test Array(m3.wd.xn1) == only(sol3.exchanges).g1 && Array(m3.wd.xn2) == only(sol3.exchanges).g2
    @test count(Array(m3.wd.skip)) == 2
    # THICKSTRT (`calc_cond_sat` with `npf%sat`): the left model's cells (ICELLTYPE −1,
    # STRT 5 in 10 m) are confined with saturation 0.5.
    mktempdir() do tmp
        d = _mm_copy(
            "rewet_exchange", joinpath(tmp, "ts"); edit = (f, t) -> f == "left.npf" ?
                replace(replace(t, "  SAVE_FLOWS\n" => "  SAVE_FLOWS\n  THICKSTRT\n"), "icelltype\n    CONSTANT  1" => "icelltype\n    CONSTANT  -1") : t,
        )
        ex = only(solution_setup(load_simulation(d)).exchanges)
        @test only(ex.condsat) ≈ ModflowGPU.condmean(5.0, 5.0, 5.0, 10.0, 50.0, 50.0, 100.0, ModflowGPU.CCOND_HMEAN) rtol = 1.0e-14
        # A confined first model with another cell averaging: the convertible conductances
        # take the averaging of the convertible model.
        d = _mm_copy(
            "rewet_exchange", joinpath(tmp, "avg"); edit = (f, t) -> f == "left.npf" ?
                replace(replace(t, "  SAVE_FLOWS\n" => "  SAVE_FLOWS\n  ALTERNATIVE_CELL_AVERAGING  LOGARITHMIC\n"), "icelltype\n    CONSTANT  1" => "icelltype\n    CONSTANT  0") : t,
        )
        m4 = GwfModel(TEST_BACKEND, Float64, solution_setup(load_simulation(d)), 1)
        @test m4.npf.cv.icellavg == ModflowGPU.CCOND_HMEAN
    end
    # The right model starts dry (STRT below the bottoms), the left one wet.
    @test all(==(0), m3.ibound_host[11:15]) && all(==(1), m3.ibound_host[1:10])
    @test only(m3.conversions)[1] == 0 && only(m3.conversions)[3] == Int32.(11:15)
end

# T6.20: `sln_calc_ptc` calls `gwf_ptc` per model in the solution's order with one running
# maximum; a NEWTON model whose maximum is still zero sets it to 1/(10·delt). The first
# outer iteration's pseudo-time step against libmf6's SLN_1/PTCDEL: 10 (the fallback) with
# the zero-residual model first, 1/5e-6 (the other model's |res|/V) with it last.
test_model_selected("multimodel_unit") && @testset "Multi-model: PTC zero-residual fallback per model (libmf6)" begin
    if !libmf6_available()
        @info "Skipping the PTC oracle vs libmf6: libmf6 environment not found at $LIBMF6_ENV"
    else
        for (name, ptcdel) in (("ptc_zero_first", 10.0), ("ptc_zero_last", 2.0e5))
            dir = joinpath(MM_MODELS, name)
            o = _libmf6_first_solve(dir)
            @test o.ptcdel ≈ ptcdel rtol = 1.0e-12
            sol = solution_setup(load_simulation(dir))
            for_each_precision() do p
                m = GwfModel(TEST_BACKEND, p.T, sol, 1)
                ModflowGPU.apply_period!(m, 1)
                ModflowGPU.start_timestep!(m, o.delt)
                ModflowGPU.formulate!(m)
                red = ModflowGPU.Reducer(TEST_BACKEND, Int(m.conn.nodes), ModflowGPU.accumulation_type(TEST_BACKEND, p.T))
                ptc = ModflowGPU.PtcState()
                v = ModflowGPU.apply_ptc!(ptc, red, m, 1, 1)
                @test ptc.ptcdel ≈ o.ptcdel rtol = (p.T === Float64 ? 1.0e-12 : 1.0e-6)
                @test v ≈ 1 / o.ptcdel rtol = (p.T === Float64 ? 1.0e-12 : 1.0e-6)
                @info "PTC vs libmf6: $name, :$(p.preset): ptcdel $(ptc.ptcdel) (MF6 $(o.ptcdel))"
            end
        end
    end
end

test_model_selected("multimodel_unit") && @testset "Several solutions: stepping API" begin
    dir = joinpath(MM_MODELS, "two_solutions")
    s = initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
    @test length(s.sols) == 2
    a = var_addresses(s)
    @test "SLN_1/MXITER" in a && "SLN_2/MXITER" in a && "CONV/X" in a && "LEFT/X" in a && "CONV/WEL_0/BOUND" in a
    @test only(get_value(s, "SLN_1/MXITER")) == 50 && only(get_value(s, "SLN_2/MXITER")) == 200
    @test_throws ArgumentError get_value(s, "SLN_3/MXITER")
    @test length(get_value(s, "CONV/X")) == 108 && length(get_value(s, "RIGHT/X")) == 40
    # One time step call by call: each solution from prepare_solve to finalize_solve.
    prepare_time_step(s)
    @test_throws ArgumentError prepare_solve(s, 3)
    prepare_solve(s, 2)
    @test_throws ArgumentError ModflowGPU.solve(s, 1)
    for _ in 1:200
        ModflowGPU.solve(s, 2) && break
    end
    @test finalize_solve(s, 2)
    prepare_solve(s, 1)
    for _ in 1:50
        ModflowGPU.solve(s, 1) && break
    end
    @test finalize_solve(s, 1)
    @test finalize_time_step(s)
    @test [b.model for b in s.budgets] == ["CONV", "LEFT", "RIGHT"]
    @test [r.step.kstp for r in s.results] == [1, 1]
    # The same step with `update` (the solutions in order): the solutions are independent.
    s2 = initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
    ModflowGPU.update(s2)
    for x in ("CONV/X", "LEFT/X", "RIGHT/X")
        @test get_value(s2, x) ≈ get_value(s, x) rtol = 1.0e-12
    end
    finalize_simulation(s2)
    r = ModflowGPU.run(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
    @test r.models[3].nodes == 81:188 && length(r.heads) == 188
    @test [b.model for b in r.budgets[1:3]] == ["LEFT", "RIGHT", "CONV"]
    @test length(r.steps) == 2 * length(ModflowGPU.time_steps(load_simulation(dir).tdis))
    # BMI: the models' grids one after the other (CONV after LEFT and RIGHT).
    @test ModflowGPU.BMI.get_var_grid(s, "SLN_2/MXITER") == 0
    @test ModflowGPU.BMI.get_grid_size(s, ModflowGPU.BMI.get_var_grid(s, "CONV/X")) == 108
    finalize_simulation(s)
    mm = MF6Model(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
    ModflowGPU.BMI.initialize(mm)
    @test ModflowGPU.get_subcomponent_count(mm) == 2
    @test ModflowGPU.BMI.get_var_grid(mm, "CONV/X") == 3
    ModflowGPU.BMI.finalize(mm)
end

@testset "Multi-model, convertible and NEWTON; several solutions: run parity against mf6" begin
    for name in MM_CASES
        if !test_model_selected(name)
        elseif !isfile(RUN_MF6)
            @info "Skipping $name: mf6 not found at $RUN_MF6"
        else
            mktempdir() do tmp
                dir = _mm_copy(name, joinpath(tmp, name))
                out = read(Cmd(`$RUN_MF6`; dir), String)
                @test occursin("Normal termination", out)
                @testset "$name" begin
                    # ifmod_newton, par_newton (and their T6.19 variants): the `:single` budgets
                    # differ by up to 1.1e-4 × total in (1.4e-4 in par_newton_mixed; heads
                    # 1e-4 m apart, conductances of 1e4 m²/d), as for the reference model alone
                    # in its own simulation (docs/dev/precision.md). T9.21: ifmod_rewet 1.07e-4 (9.2e-5 before,
                    # with the same head difference of 7.7e-6 m; in `:double` it went from 5.9e-9 to 2.2e-10 m).
                    sbt = name in ("ifmod_newton", "par_newton", "ifmod_newton_mixed", "par_newton_mixed", "ifmod_newton_mixed_sto", "ifmod_rewet") ? 2.0e-4 : 1.0e-4
                    # T6.21: the 2000-day try of period 2 fails (as MF6, in both presets) and
                    # the right model's first cell (merged node 11), dried in it, keeps its
                    # head; `gwf_gwf_fn` uses that head next to the exchange (with HDRY, the
                    # code before T6.21, the left model's heads are 2.3 m off).
                    onrun = name != "exchange_keephead" ? nothing : (r, p) -> begin
                            @test length(r.retried) == 1 && count("will be retried", read(joinpath(dir, "mfsim.lst"), String)) == 1
                            @test only(r.retried).step.delt == 2000.0
                            @test findall(r.model.keephead) == [11]
                        end
                    _run_parity(name, dir; single_budget_tol = sbt, onrun)
                end
            end
        end
    end
end
