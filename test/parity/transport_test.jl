# Transport against MF6 (T9.3, PLAN.md section 4.2):
#
# 1. The cases of the card (test/transport_runs.jl): concentrations, budget file and listing
#    budgets of the whole run, first with MF6's flows through FMI6, so that only the transport
#    model differs, then with the flow model in the same simulation. On a GPU backend also
#    against the CPU backend.
# 2. Universal residual test: MF6's concentrations at the start and the end of every time step
#    and MF6's flows (FMI6) satisfy our equations.
using ModflowGPU: initialize, open_head_file, read_head, finalize_simulation, prepare_time_step, prepare_solve,
    finalize_solve, finalize_time_step

# `:mixed` differs from `:double` in the preconditioner only.
const _TRANSPORT_MIXED = r"adv02[bd]|adv04c|p01a|triangle_sin2-wave_central|tsp_adv_ats__|src02_hawd|ssm04|dvscale|dsp04|p01b|p01d|mst08b|p04b|p09|ist03b|supp632b|dsp06|henry-b"
# Compared with the CPU backend on a GPU.
const _TRANSPORT_CPU = r"adv02[bcd]|triangle_sin2-wave_utvd|voronoi_square-wave_tvd|disu01|p01a|triangle_sin2-wave_central|dtadj0|src02_hawd|ssm04|dsp03|p01b|p01d|mst05|zodb|dsp06|p04b|p07|p09|ist03b|zodd|supp632b|adv01d_gwtgwt|dsp01_gwtgwt"

@testset "Transport cases against mf6" begin
    for (case, flows) in transport_cases()
        test_model_selected(case) || continue
        if !isdir(transport_reference(case)) || !isfile(RUN_MF6)
            @info "Skipping $case: no reference run or mf6 (set REFERENCE_DIR; docs/dev/reference_tooling.md)"
            continue
        end
        TEST_BACKEND isa CPU && _is_large(case) && continue
        @testset "$case, flow $flow" for flow in flows
            presets = transport_presets(case, occursin(_TRANSPORT_MIXED, case) ? SOLVER_TEST_PRESETS : TEST_PRESETS)
            for_each_precision(; presets) do p
                mktempdir() do tmp
                    r = run_transport_case(case, flow, p.preset; outdir = joinpath(tmp, "ours"))
                    @info "$case, flow $flow, :$(p.preset): concentration $(r.conc), immobile $(r.immobile), budget $(r.budget), sorbate $(r.sorbate), observations $(r.obs), listing $(r.listing), heads $(r.flows), flow budget $(r.flow_budget); " *
                        "outer, inner iterations $(r.iterations), mf6 $(r.mf6)"
                    @test r.converged
                    limit = transport_limit(case, p.preset, flow)
                    limits = density_limits(case, p.preset, flow)
                    @test r.conc < limits.conc
                    @test r.immobile < limit
                    @test max(r.budget, r.flow_budget) < limits.budget
                    @test r.flows < limits.heads
                    @test r.sorbate < limit
                    @test r.obs < max(limit, observation_rounding(case))
                    @test r.listing < max(limits.budget, listing_rounding(case, p.preset))
                    if !(TEST_BACKEND isa CPU) && p.preset !== :mixed && occursin(_TRANSPORT_CPU, case)
                        c = run_transport_case(case, flow, p.preset; backend = CPU(), outdir = joinpath(tmp, "cpu"))
                        @test c.steps == r.steps
                        for f in [relpath(joinpath(d, x), joinpath(tmp, "cpu")) for (d, _, xs) in walkdir(joinpath(tmp, "cpu")) for x in xs if endswith(x, ".ucn")]
                            d = dependent_file_difference(joinpath(tmp, "cpu", f), joinpath(tmp, "ours", f); time_rtol = 1.0e-5)
                            @test d < (p.preset === :double ? 1.0e-10 : 1.0e-5)
                        end
                    end
                end
            end
        end
    end
end

# The largest |residual| of our equations over all steps, relative to the largest sum of the magnitudes
# of the terms of a cell, for MF6's concentrations (`ucn`, every step saved) and the flows of FMI6 in `dir`.
function _transport_residual(dir, ucn, preset)
    s = initialize(dir; backend = TEST_BACKEND, precision = preset, write_output = false)
    m = only(s.sols).model
    T = eltype(m)
    f = open_head_file(ucn)
    ours(k) = Float64.(vec(read_head(f, k))[m.conn.nodeuser])
    # Float32: with what rounding MF6's concentrations leaves (`Remainder`).
    function set!(c)
        copyto!(m.c, T.(c))
        isnothing(m.remainder) || copyto!(m.remainder.low, T.(ifelse.(abs.(c) .< 1.0e29, c .- T.(c), 0.0)))
        return m
    end
    scale = similar(m.c)
    worst = 0.0
    for k in 1:length(f)
        k > 1 && set!(ours(k - 1))
        prepare_time_step(s)
        prepare_solve(s, 1)
        fixed = Array(m.status.ibound) .< 0
        c = ours(k)
        # A constant concentration is what the period data say.
        @test isapprox(c[fixed], Array(m.c)[fixed]; rtol = 10 * eps(T))
        set!(c)
        ModflowGPU.formulate!(m; scale)
        worst = max(worst, maximum(abs, Float64.(Array(m.res))) / maximum(Float64.(Array(scale))))
        while !ModflowGPU.solve(s, 1) end
        finalize_solve(s, 1)
        finalize_time_step(s)
    end
    finalize_simulation(s)
    return worst
end

# The unstable case with every step saved (its flows are files already).
function _voronoi_central(dir)
    case = "ex-gwt-adv-schemes__voronoi_sin2-wave_central"
    src = transport_reference(case)
    isdir(src) || return nothing
    cp(src, dir)
    foreach(((d, _, fs),) -> (chmod(d, 0o755); foreach(f -> chmod(joinpath(d, f), 0o644), fs)), walkdir(dir))
    sub = joinpath(dir, only(filter(startswith("gwt_"), readdir(dir))))
    _edit(s -> replace(s, r"SAVE +CONCENTRATION +LAST" => "SAVE CONCENTRATION ALL"), joinpath(sub, "gwt_v_sin2_cen.oc"))
    return sub
end

test_model_selected("transport_residual") && @testset "Universal residual test: transport" begin
    # `:single`: the rounding of the flows and coefficients, a few eps of the terms.
    limit(preset) = preset === :single ? 16 * eps(Float32) : 1.0e-8
    models = [
        ("core", dir -> write_files(mkpath(dir), core_transport_files()), "flow", "trans"),
        ("dispersion", dir -> random_transport(dir; seed = 1, grid = :disu), "flow", "trans"),
        ("xt3d", dir -> random_transport(dir; seed = 2, grid = :disu, xt3d = ""), "flow", "trans"),
        ("wetdry upstream", dir -> wetdry_transport(dir; sorption = false), "wd", "t"),
        # CENTRAL on the Voronoi grid over all 300 s: the equations hold where the runs diverge.
        ("voronoi central", _voronoi_central, "", "gwt_v_sin2_cen"),
        ("wetdry central", dir -> wetdry_transport(dir; sorption = false, scheme = "CENTRAL"), "wd", "t"),
        ("wetdry tvd", dir -> wetdry_transport(dir; sorption = false, scheme = "TVD"), "wd", "t"),
        ("wetdry utvd", dir -> wetdry_transport(dir; sorption = false, scheme = "UTVD"), "wd", "t"),
        ("disu utvd", dir -> random_transport(dir; seed = 1, grid = :disu, scheme = "UTVD"), "flow", "trans"),
    ]
    if isfile(RUN_MF6)
        for (name, make, flow, t) in models
            mktempdir() do tmp
                dir = make(joinpath(tmp, "m"))
                isnothing(dir) && return
                chmod(dir, 0o755; recursive = true)
                _run_mf6(dir)
                isempty(flow) || _flow_from_files!(dir, flow, "$t.fmi")
                # The ATS_PERCEL steps of the Voronoi case differ in :single (3e-6 relative).
                for_each_precision(; presets = isempty(flow) ? (:double,) : TEST_PRESETS) do p
                    r = _transport_residual(dir, joinpath(dir, "$t.ucn"), p.preset)
                    @info "transport residual of mf6's concentrations, $name, :$(p.preset): $r"
                    @test r < limit(p.preset)
                end
            end
        end
    else
        @info "Skipping the transport residual test: mf6 not found at $RUN_MF6"
    end
end
