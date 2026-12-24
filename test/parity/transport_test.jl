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
const _TRANSPORT_MIXED = r"adv02b|p01a|triangle_sin2-wave_central|tsp_adv_ats__"
# Compared with the CPU backend on a GPU.
const _TRANSPORT_CPU = r"adv02b|disu01|p01a|triangle_sin2-wave_central|dtadj0"

# The digits mf6 prints in this file.
_observation_rounding(case) = endswith(case, "obs02_digits") ? 1.0e-5 : 0.0

@testset "Transport cases against mf6" begin
    for (case, flows) in transport_cases()
        test_model_selected(case) || continue
        if !isdir(transport_reference(case)) || !isfile(RUN_MF6)
            @info "Skipping $case: no reference run or mf6 (set REFERENCE_DIR; docs/dev/reference_tooling.md)"
            continue
        end
        @testset "$case, flow $flow" for flow in flows
            presets = occursin(_TRANSPORT_MIXED, case) ? SOLVER_TEST_PRESETS : TEST_PRESETS
            for_each_precision(; presets) do p
                mktempdir() do tmp
                    r = run_transport_case(case, flow, p.preset; outdir = joinpath(tmp, "ours"))
                    @info "$case, flow $flow, :$(p.preset): concentration $(r.conc), budget $(r.budget), observations $(r.obs), listing $(r.listing); " *
                        "outer, inner iterations $(r.iterations), mf6 $(r.mf6)"
                    @test r.converged
                    limit = transport_limit(case, p.preset, flow)
                    @test r.conc < limit
                    @test r.budget < limit
                    @test r.obs < max(limit, _observation_rounding(case))
                    @test r.listing < max(limit, 1.0e-5)
                    if !(TEST_BACKEND isa CPU) && p.preset !== :mixed && occursin(_TRANSPORT_CPU, case)
                        c = run_transport_case(case, flow, p.preset; backend = CPU(), outdir = joinpath(tmp, "cpu"))
                        @test c.steps == r.steps
                        f = only(filter(endswith(".ucn"), readdir(joinpath(tmp, "cpu"))))
                        d = dependent_file_difference(joinpath(tmp, "cpu", f), joinpath(tmp, "ours", f); time_rtol = 1.0e-5)
                        @test d < (p.preset === :double ? 1.0e-10 : 1.0e-5)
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
    ours(k) = T.(vec(read_head(f, k))[m.conn.nodeuser])
    scale = similar(m.c)
    worst = 0.0
    for k in 1:length(f)
        k > 1 && copyto!(m.c, ours(k - 1))
        prepare_time_step(s)
        prepare_solve(s, 1)
        fixed = Array(m.status.ibound) .< 0
        c = ours(k)
        # A constant concentration is what the period data say.
        @test isapprox(c[fixed], Array(m.c)[fixed]; rtol = 10 * eps(T))
        copyto!(m.c, c)
        ModflowGPU.formulate!(m; scale)
        worst = max(worst, maximum(abs, Float64.(Array(m.res))) / maximum(Float64.(Array(scale))))
        while !ModflowGPU.solve(s, 1) end
        finalize_solve(s, 1)
        finalize_time_step(s)
    end
    finalize_simulation(s)
    return worst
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
    # `:single`: the rounding of the concentrations and flows, a few eps of the terms.
    limit(preset) = preset === :single ? 8 * eps(Float32) : 1.0e-8
    models = [
        ("core", dir -> write_files(mkpath(dir), core_transport_files()), "flow", "trans"),
        ("wetdry upstream", dir -> wetdry_transport(dir; sorption = false), "wd", "t"),
        # CENTRAL on the Voronoi grid over all 300 s: the equations hold where the runs diverge.
        ("voronoi central", _voronoi_central, "", "gwt_v_sin2_cen"),
        ("wetdry central", dir -> wetdry_transport(dir; sorption = false, scheme = "CENTRAL"), "wd", "t"),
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
