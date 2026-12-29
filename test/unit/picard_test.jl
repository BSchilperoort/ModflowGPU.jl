# Unit tests of T2.8: time steps (tdis.f90), output-control selection (TimeStepSelect.f90),
# under-relaxation (sln_underrelax) against a host port, the listing budget writer, and
# the flows and budget reductions of a model (gwf_cq, gwf_bd) against host sums.
using ModflowGPU: TdisSpec, time_steps, OcSpec, OcRecord, StressPeriods, oc_selected, TimeStep, ImsSpec,
    UnderRelaxation, underrelax!, write_listing_budget, read_listing_budgets, load_simulation, GwfModel,
    PicardSettings, PicardSolver, solve_timestep!, start_timestep!, calc_flows!, BudgetAccumulator, model_budget!,
    boundary_kind

@testset "Time steps (tdis_set_delt)" begin
    tdis = TdisSpec(; perlen = [1.0, 30.0, 20.0, 10.0], nstp = Int32[1, 5, 4, 3], tsmult = [1.0, 1.2, 1.0, 0.7])
    steps = time_steps(tdis)
    @test length(steps) == 13
    @test [s.kper for s in steps] == [1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4]
    @test [s.kstp for s in steps] == [1, 1, 2, 3, 4, 5, 1, 2, 3, 4, 1, 2, 3]
    @test steps[1].delt == 1.0 && steps[1].endofperiod && steps[1].totim == 1.0
    d1 = 30.0 * (1 - 1.2) / (1 - 1.2^5)
    @test steps[2].delt == d1
    @test steps[3].delt == 1.2 * d1 && steps[4].delt == 1.2 * 1.2 * d1
    # The last step closes the period exactly: topertim + perlen − totim.
    @test steps[6].delt == (1.0 + 30.0) - steps[5].totim
    @test steps[6].totim == 31.0 && steps[6].pertim == 30.0 && steps[6].endofperiod
    @test all(s -> s.delt == 5.0, steps[7:10]) && steps[10].totim == 51.0
    @test sum(s -> s.delt, steps[11:13]) ≈ 10.0 rtol = 1.0e-15
    @test !steps[5].endofperiod && steps[5].pertim ≈ sum(s -> s.delt, steps[2:5])
end

@testset "Output control selection (TimeStepSelect)" begin
    rec(a, t, s, st = Int[]) = OcRecord(a, t, s, st)
    periods = StressPeriods(
        [2, 4, 6],
        [
            [rec(:save, "HEAD", :all), rec(:print, "BUDGET", :last)],
            [rec(:save, "HEAD", :frequency, [2]), rec(:save, "HEAD", :first), rec(:save, "BUDGET", :steps, [1, 3])],
            OcRecord[],
        ],
    )
    oc = OcSpec(; periods)
    st(kper, kstp, eop = false) = TimeStep(kper, kstp, 1.0, 1.0, 1.0, eop)
    @test !oc_selected(oc, :save, "HEAD", st(1, 1))           # before the first block
    @test oc_selected(oc, :save, "HEAD", st(2, 3))
    @test oc_selected(oc, :save, "HEAD", st(3, 7))            # the block stays in force
    @test !oc_selected(oc, :print, "BUDGET", st(3, 2)) && oc_selected(oc, :print, "BUDGET", st(3, 2, true))
    @test !oc_selected(oc, :save, "BUDGET", st(3, 1))
    @test [oc_selected(oc, :save, "HEAD", st(4, k)) for k in 1:5] == [true, true, false, true, false]
    @test [oc_selected(oc, :save, "BUDGET", st(5, k)) for k in 1:4] == [true, false, true, false]
    @test !oc_selected(oc, :save, "HEAD", st(6, 1)) && !oc_selected(oc, :save, "HEAD", st(9, 2, true))
    @test !oc_selected(nothing, :save, "HEAD", st(1, 1))
end

# Host port of sln_underrelax (Float64) for the reference.
function _host_underrelax!(state, method, ims, x, δ, kiter, bigch)
    n = length(x)
    if method === :simple
        x .+= ims.under_relaxation_gamma .* δ
    elseif method === :cooley
        if kiter == 1
            relax = 1.0
            state[:relaxold] = 1.0
            state[:bigchold] = bigch
        else
            es = bigch / (state[:bigchold] * state[:relaxold])
            relax = es < -1 ? 0.5 / abs(es) : (3 + es) / (3 + abs(es))
        end
        state[:relaxold] = relax
        state[:bigchold] = (1 - ims.under_relaxation_gamma) * bigch + ims.under_relaxation_gamma * state[:bigchold]
        x .+= (relax < 1 ? relax : 1.0) .* δ
    else
        if kiter == 1
            state[:wsave] = ones(n)
            state[:hchold] = fill(1.0e-20, n)
            state[:deold] = zeros(n)
        end
        ws, hc, de = state[:wsave], state[:hchold], state[:deold]
        for i in 1:n
            delx = δ[i]
            ww = de[i] * delx < 0 ? ims.under_relaxation_theta * ws[i] : ws[i] + ims.under_relaxation_kappa
            ww = min(ww, 1.0)
            ws[i] = ww
            hc[i] = kiter == 1 ? delx : (1 - ims.under_relaxation_gamma) * delx + ims.under_relaxation_gamma * hc[i]
            de[i] = delx
            amom = kiter > 4 ? ims.under_relaxation_momentum : 0.0
            x[i] += delx * ww + amom * hc[i]
        end
    end
    return x
end

@testset "Under-relaxation (sln_underrelax): $method" for method in (:simple, :cooley, :dbd)
    ims = ImsSpec(;
        under_relaxation = method, under_relaxation_gamma = 0.3, under_relaxation_theta = 0.7,
        under_relaxation_kappa = 0.05, under_relaxation_momentum = 0.2,
    )
    n = 300
    rng(k) = [sin(0.37 * i * k + 0.1 * k) * 10.0^(-k / 3) for i in 1:n]
    for_each_precision() do p
        T = p.T
        ur = UnderRelaxation(TEST_BACKEND, T, ims, n)
        h = to_test_device(zeros(T, n))
        ib = ones(Int32, n)
        ib[7] = -1
        ibd = to_test_device(ib)
        x = zeros(n)
        state = Dict{Symbol, Any}()
        for kiter in 1:8
            δh = T.(rng(kiter))
            δh[7] = 0
            bigch = Float64(δh[argmax(abs.(δh))])
            underrelax!(ur, h, to_test_device(δh), ibd, kiter, bigch)
            _host_underrelax!(state, method, ims, x, Float64.(δh), kiter, bigch)
        end
        @test maximum(abs.(Float64.(Array(h)) .- x)) <= 50 * eps(T) * maximum(abs, x)
        # A converged iteration takes the full correction.
        h0 = Array(h)
        underrelax!(ur, h, to_test_device(ones(T, n)), ibd, 9, 1.0; converged = true)
        @test Array(h) == h0 .+ T.(ib .> 0)
    end
end

# With strong under-relaxation the relaxed changes round to nothing in Float32 while the correction
# is still above OUTER_DVCLOSE (before T9.16: 1000 outer iterations without convergence in steps 1 and 2); `Remainder` keeps them.
@testset "Float32: under-relaxation below the resolution of the heads" begin
    sim = load_simulation(joinpath(@__DIR__, "..", "models", "coupling_rde"))
    ims0 = only(only(sim.solution_groups).solutions)
    ims = ImsSpec(; (f => getfield(ims0, f) for f in fieldnames(ImsSpec))..., under_relaxation = :simple, under_relaxation_gamma = 0.1)
    m = GwfModel(TEST_BACKEND, Float32, only(sim.models), 1)
    ps = PicardSolver(m, PicardSettings(ims, Float32))
    ModflowGPU.apply_period!(m, 1)
    for kstp in 1:2
        start_timestep!(m, 1.0)
        r = solve_timestep!(ps, m, kstp)
        @test r.converged && r.iterations < 200 && abs(r.hncg) <= 1.0e-6
    end
end

@testset "Listing budget table round trip" begin
    terms = [
        ("STO-SS", "STORAGE", 1477.7609, 0.0, 0.3274, 0.0),
        ("CHD", "CHD_0", 0.0, 69267.8609, 1.3606e-9, 2225.8012),
        ("RCHA", "RCHA", 2.5e12, 0.0, 0.0, 0.0),
    ]
    io = IOBuffer()
    write_listing_budget(io, 5, 2, terms)
    s = String(take!(io))
    @test occursin("VOLUME BUDGET FOR ENTIRE MODEL AT END OF TIME STEP    5, STRESS PERIOD   2", s)
    @test occursin("STO-SS =        1477.7609", s)
    @test occursin("CHD =       1.3606E-09", s)
    path = tempname()
    write(path, s)
    b = only(read_listing_budgets(path))
    @test (b.kstp, b.kper) == (5, 2)
    @test [(t.name, t.package) for t in b.terms] == [(t[1], t[2]) for t in terms]
    @test [t.rate_out for t in b.terms] == [0.0, 2225.8012, 0.0]
    @test b.terms[3].cum_in == 2.5e12 && b.terms[2].rate_in == 1.3606e-9
    @test b.total_rate_in ≈ 0.3274 rtol = 1.0e-4
    rm(path)
end

# T9.18: a run that diverged. The fields are what Fortran writes with (F17.4) and (F15.2).
@testset "Listing budget table with NaN and Inf" begin
    write_table(cum_in) = (io = IOBuffer(); write_listing_budget(io, 1, 1, [("WEL", "WEL_0", cum_in, 1.0, 2.0, 1.0)]); String(take!(io)))
    s = write_table(NaN)
    @test occursin("WEL =              NaN      ", s)
    @test occursin("PERCENT DISCREPANCY =            NaN     PERCENT DISCREPANCY =          66.67\n", s)
    @test occursin("WEL =         Infinity      ", write_table(Inf))
    @test occursin("IN - OUT =        -Infinity      ", write_table(-Inf))
    path = tempname()
    write(path, s)
    b = only(read_listing_budgets(path))
    @test isnan(b.terms[1].cum_in) && isnan(b.total_cum_in) && b.total_rate_in == 2.0
    rm(path)
end

@testset "Flows and budget reductions (gwf_cq, gwf_bd) on coupling_rde" begin
    sim = load_simulation(joinpath(@__DIR__, "..", "models", "coupling_rde"))
    spec = only(sim.models)
    ims = only(only(sim.solution_groups).solutions)
    steps = time_steps(sim.tdis)
    for_each_precision() do p
        T = p.T
        m = GwfModel(TEST_BACKEND, T, spec, length(sim.tdis.perlen))
        ps = PicardSolver(m, PicardSettings(ims, T))
        acc = BudgetAccumulator(m)
        cum = zeros(length(acc.names))
        for st in steps[1:2]
            st.kstp == 1 && ModflowGPU.apply_period!(m, st.kper)
            start_timestep!(m, st.delt)
            r = solve_timestep!(ps, m, st.kstp)
            @test r.converged
            # hncg and its node lrch (sln_get_dxmax) from the last correction.
            δa = Float64.(Array(m.δ)) .* (Array(m.ibound) .> 0)
            @test r.lrch == argmax(abs.(δa)) && r.hncg == δa[r.lrch]
            calc_flows!(m)
            b = model_budget!(acc, m, st)
            # Host sums (Float64) of the device rates.
            host = Tuple{Float64, Float64}[]
            q = Float64.(Array(m.sto.strgss))
            push!(host, (sum(x for x in q if x > 0; init = 0.0), -sum(x for x in q if x < 0; init = 0.0)))
            for pkg in m.packages
                if boundary_kind(pkg) === :CHD
                    push!(host, (sum(Float64, Array(pkg.ratein)[1:pkg.nbound]), sum(Float64, Array(pkg.rateout)[1:pkg.nbound])))
                else
                    q = Float64.(Array(pkg.simvals)[1:pkg.nbound])
                    push!(host, (sum(x for x in q if x > 0; init = 0.0), -sum(x for x in q if x < 0; init = 0.0)))
                end
            end
            @test length(b.terms) == length(host)
            for (t, hq, i) in zip(b.terms, host, eachindex(host))
                @test t.rate_in ≈ hq[1] rtol = 1.0e-12 atol = 1.0e-300
                @test t.rate_out ≈ hq[2] rtol = 1.0e-12 atol = 1.0e-300
                cum[i] += hq[1] * st.delt
                @test t.cum_in ≈ cum[i] rtol = 1.0e-12 atol = 1.0e-300
            end
            # flowja: antisymmetric; the diagonal is each cell's imbalance (≈ 0).
            fj = Float64.(Array(m.flowja))
            c = m.conn
            @test all(fj[ii] == -fj[c.isym[ii]] for n in 1:c.nodes for ii in (c.ia[n] + 1):(c.ia[n + 1] - 1))
            tin = ModflowGPU.total_rate_in(b)
            @test maximum(abs, fj[c.ia[1:c.nodes]]) < (T === Float64 ? 1.0e-8 : 1.0e-4) * tin
            @test abs(ModflowGPU.percent_discrepancy(b)) < (T === Float64 ? 1.0e-8 : 1.0e-3)
        end
    end
end

@testset "Non-convergence (ConvergenceError, CONTINUE)" begin
    sim = load_simulation(joinpath(@__DIR__, "..", "models", "coupling_rde"))
    for_each_precision() do p
        mktempdir() do out
            err = try
                ModflowGPU.run(sim; backend = TEST_BACKEND, precision = p.preset, outdir = out, closures = (; outer_maximum = 1))
                nothing
            catch e
                e
            end
            @test err isa ModflowGPU.ConvergenceError
            @test (err.kper, err.kstp, err.iterations) == (1, 1, 1)
            # T9.16: the message names settings to try.
            msg = sprint(showerror, err)
            @test occursin("precision = :mixed", msg) == (p.T === Float32) && occursin("larger INNER_MAXIMUM", msg)
            # T9.20, T9.25: the step was repeated with MF6's ILU0. No linear solve needed AMG.
            @test occursin("preconditioner = :amg", msg) && occursin("Tried with the preconditioners mc_ilu0 and ilu0.", msg)
            @test_throws "preconditioner = :amg" ModflowGPU.run(
                sim; backend = TEST_BACKEND, precision = p.preset, write_output = false, preconditioner = :mc_ilu0, closures = (; outer_maximum = 1),
            )
            # The failed step's output is written first, with its budget table.
            lst = read(joinpath(out, "rde.lst"), String)
            @test occursin("FAILED TO MEET SOLVER CONVERGENCE CRITERIA IN TIME STEP 1 OF STRESS PERIOD 1", lst)
            @test length(read_listing_budgets(joinpath(out, "rde.lst"))) == 1
            @test [m[1] for m in eachmatch(r"TIME STEP REPEATED WITH PRECONDITIONER (\w+):", lst)] == ["ilu0"]
            @test isfile(joinpath(out, "rde.hds"))
        end
        simc = ModflowGPU.SimulationSpec(; (f => getfield(sim, f) for f in fieldnames(typeof(sim)))..., continue_on_nonconvergence = true)
        r = @test_logs (:warn,) match_mode = :any ModflowGPU.run(simc; backend = TEST_BACKEND, precision = p.preset, write_output = false, closures = (; outer_maximum = 1))
        @test !r.converged && length(r.steps) == 10 && all(s -> s.outer.iterations == 1, r.steps)
        @test r.head_file == "" && r.listing_file == ""
    end
end

@testset "Diverged linear solve (non-finite heads) stops the outer iterations" begin
    sim = load_simulation(joinpath(@__DIR__, "..", "models", "coupling_rde"))
    spec = only(sim.models)
    ims = only(only(sim.solution_groups).solutions)
    for_each_precision() do p
        m = GwfModel(TEST_BACKEND, p.T, spec, 3)
        ps = PicardSolver(m, PicardSettings(ims, p.T))
        ModflowGPU.apply_period!(m, 1)
        start_timestep!(m, 1.0)
        fill!(m.h, p.T(NaN))
        r = @test_logs (:warn, r"not finite") match_mode = :any solve_timestep!(ps, m, 1)
        @test !r.converged && r.iterations == 1 && isnan(r.hncg)
    end
end

# T6.0: STRICT (inner convergence only in the first inner iteration) on ex-gwf-lgrv-gc, offsets up to 49 m:
# with rounded heads (before T9.22) Float32 needs a larger INNER_DVCLOSE for it.
@testset "Float32: STRICT converges at the head resolution (ex-gwf-lgrv-gc)" begin
    rundir = joinpath(REFERENCE_DIR, "runs", "ex-gwf-lgrv-gc", "tight")
    if !isdir(rundir)
        @info "Skipping the STRICT INNER_DVCLOSE test: $rundir not found"
    else
        sim = load_simulation(rundir)
        spec = only(sim.models)
        ims = only(only(sim.solution_groups).solutions)
        for_each_precision() do p
            m = GwfModel(TEST_BACKEND, p.T, spec, 1)
            ps = PicardSolver(m, PicardSettings(ims, p.T))
            @test ps.settings.krylov.icnvgopt == 1
            ModflowGPU.apply_period!(m, 1)
            start_timestep!(m, 1.0)
            s = ModflowGPU.OuterState(ps)
            for _ in 1:20
                ModflowGPU.outer_iteration!(s, ps, m, 1) && break
            end
            @test s.converged && s.kiter <= 5
            @test s.krylov.settings.dvclose == ps.krylov.settings.dvclose
        end
    end
end

# T9.22, `LAST_SOLVE`: with loose closures a time step whose last correction is not small only ends when the residual is below a fiftieth of the first one of the step.
@testset "Loose closures: the last solve of a time step" begin
    # A strip with conductances over 4 decades, started 1 m too high; confined, so the residual after a step is that of its last solve.
    n = 60
    dir = mktempdir()
    values(f) = join((f(j) for j in 1:n), ' ')
    files = Dict(
        "mfsim.nam" => "BEGIN options\nEND options\nBEGIN timing\n  TDIS6 sim.tdis\nEND timing\nBEGIN models\n  GWF6 flow.nam flow\nEND models\nBEGIN exchanges\nEND exchanges\nBEGIN solutiongroup 1\n  IMS6 flow.ims flow\nEND solutiongroup 1\n",
        "sim.tdis" => "BEGIN options\nEND options\nBEGIN dimensions\n  NPER 1\nEND dimensions\nBEGIN perioddata\n  50.0 10 1.3\nEND perioddata\n",
        "flow.nam" => "BEGIN options\nEND options\nBEGIN packages\n  DIS6 flow.dis\n  NPF6 flow.npf\n  IC6 flow.ic\n  STO6 flow.sto\n  CHD6 flow.chd\nEND packages\n",
        "flow.dis" => "BEGIN options\nEND options\nBEGIN dimensions\n  NLAY 1\n  NROW 12\n  NCOL $n\nEND dimensions\nBEGIN griddata\n  delr\n    CONSTANT 10\n  delc\n    CONSTANT 10\n  top\n    CONSTANT 10\n  botm\n    CONSTANT 0\nEND griddata\n",
        "flow.npf" => "BEGIN options\nEND options\nBEGIN griddata\n  icelltype\n    CONSTANT 0\n  k\n    INTERNAL FACTOR 1.0\n" * join((values(j -> round(10.0^(2 * sin(3.0 * i * j)); sigdigits = 4)) for i in 1:12), "\n") * "\nEND griddata\n",
        "flow.ic" => "BEGIN griddata\n  strt\n    CONSTANT 21\nEND griddata\n",
        "flow.sto" => "BEGIN options\nEND options\nBEGIN griddata\n  iconvert\n    CONSTANT 0\n  ss\n    CONSTANT 1e-4\n  sy\n    CONSTANT 0.1\nEND griddata\nBEGIN period 1\n  TRANSIENT\nEND period\n",
        "flow.chd" => "BEGIN options\nEND options\nBEGIN dimensions\n  MAXBOUND 12\nEND dimensions\nBEGIN period 1\n" * join("  1 $i 1 20.0\n" for i in 1:12) * "END period\n",
        "flow.ims" => "BEGIN options\n  COMPLEXITY COMPLEX\nEND options\n",
    )
    foreach(((name, text),) -> write(joinpath(dir, name), text), files)
    sim = load_simulation(dir)
    ims = only(only(sim.solution_groups).solutions)
    for_each_precision() do p
        m = GwfModel(TEST_BACKEND, p.T, only(sim.models), 1)
        ps = PicardSolver(m, PicardSettings(ims, p.T))
        ModflowGPU.apply_period!(m, 1; window = (0.0, 1.0))
        went_on = checked = 0
        for step in time_steps(sim.tdis)
            start_timestep!(m, step.delt)
            s = ModflowGPU.OuterState(ps)
            while s.kiter < 20 && !ModflowGPU.outer_iteration!(s, ps, m, step.kstp)
            end
            @test s.converged
            went_on += s.strict
            ModflowGPU.formulate!(m; symmetric = ps.settings.symmetric)
            left = ModflowGPU.residual_norms(ps, m)[2]
            if !s.strict && abs(s.hncg) > 0.1 * s.dvclose
                checked += 1
                @test left <= 0.021 * s.step0
            end
        end
        @test went_on > 0 && went_on + checked > 1
    end
end

# T9.22: NEWTON UNDER_RELAXATION ends a step in which it adjusted a cell and the largest correction is small. In Float32 with `:amg` a solve that found nothing (a correction of zero)
# did that too, 0.09 m from MF6.
@testset "NEWTON UNDER_RELAXATION: a solve that found nothing does not end the step (ex-gwf-bump-p01a)" begin
    rundir = joinpath(REFERENCE_DIR, "runs", "ex-gwf-bump-p01a", "raw")
    if !isdir(rundir)
        @info "Skipping the test of NEWTON UNDER_RELAXATION: $rundir not found"
    else
        for_each_precision() do p
            mktempdir() do out
                r = ModflowGPU.run(rundir; backend = TEST_BACKEND, precision = p.preset, preconditioner = :amg, outdir = out)
                @test r.converged
                @test dependent_file_difference(joinpath(rundir, "ex-gwf-bump.hds"), r.head_file; scale = :range) < 1.0e-5
            end
        end
    end
end

# T9.16: ex-gwf-fhb with its own solver settings (INNER_RCLOSE 1e-6 STRICT, OUTER_MAXIMUM 50). In Float32
# rounding the heads leaves a residual above the floor of INNER_RCLOSE: before, period 2, step 4 repeated
# two states for ever.
@testset "Float32: ex-gwf-fhb with its own solver settings" begin
    rundir = joinpath(REFERENCE_DIR, "runs", "ex-gwf-fhb", "raw")
    if !isdir(rundir)
        @info "Skipping the test of ex-gwf-fhb with its own solver settings: $rundir not found"
    else
        for_each_precision() do p
            mktempdir() do out
                r = ModflowGPU.run(rundir; backend = TEST_BACKEND, precision = p.preset, outdir = out)
                @test r.converged && length(r.steps) == 20
                @test sum(s -> s.outer.iterations, r.steps) <= (p.T === Float32 ? 80 : 41)
                @test dependent_file_difference(joinpath(rundir, "ex-gwf-fhb.hds"), r.head_file; scale = :range) < (p.T === Float32 ? 1.0e-6 : 1.0e-9)
            end
        end
        # T9.22: in Float32 a step has not converged while rounding the correction leaves more than INNER_RCLOSE.
        sim = load_simulation(rundir)
        ims = only(only(sim.solution_groups).solutions)
        m = GwfModel(TEST_BACKEND, Float32, only(sim.models), 1)
        ps = PicardSolver(m, PicardSettings(ims, Float32; closures = (; inner_rclose = 1.0e-9)))
        delt = first(time_steps(sim.tdis)).delt
        ModflowGPU.apply_period!(m, 1; window = (0.0, delt))
        start_timestep!(m, delt)
        s = ModflowGPU.OuterState(ps)
        while s.kiter < 20 && !ModflowGPU.outer_iteration!(s, ps, m, 1)
        end
        left = eps(Float32) / 2 .* abs.(Array(m.sys.diag) .* Array(m.δ))
        @test s.converged && s.rclose == 1.0e-9 && all((left .<= 1.0f-9) .| (left .<= Array(ps.scale)) .| (Array(m.ibound) .<= 0))
        rmax, l2norm = ModflowGPU.residual_norms(ps, m)  # of the last formulation
        res = Float64.(Array(m.res)) .* (Array(m.ibound) .> 0)
        @test rmax ≈ maximum(abs, res) rtol = 1.0e-6
        @test l2norm ≈ sqrt(sum(abs2, res)) rtol = 1.0e-5
    end
end

# T3.1: Adapt rules on the engine structs. A model, its outer-loop solver and budget
# accumulator built on the CPU and moved with `adapt` to the test backend (and back) give
# the same heads and budgets as ones built there.
@testset "Adapt: moving a model and its solvers between backends" begin
    adapt = ModflowGPU.adapt
    sim = load_simulation(joinpath(@__DIR__, "..", "models", "coupling_rde"))
    spec = only(sim.models)
    steps = time_steps(sim.tdis)[1:3]
    run_steps!(m, ps, acc) = map(steps) do st
        st.kstp == 1 && ModflowGPU.apply_period!(m, st.kper)
        start_timestep!(m, st.delt)
        r = solve_timestep!(ps, m, st.kstp)
        calc_flows!(m)
        b = model_budget!(acc, m, st)
        (r.iterations, r.inner, ModflowGPU.absolute_heads(m), ModflowGPU.total_rate_in(b))
    end
    for_each_precision() do p
        T = p.T
        ims = ImsSpec(; linear_acceleration = :bicgstab, under_relaxation = :dbd, outer_dvclose = 1.0e-6, outer_maximum = 100, inner_maximum = 300, inner_dvclose = 1.0e-7, inner_rclose = 1.0e-6, under_relaxation_theta = 0.7, under_relaxation_kappa = 0.1, under_relaxation_gamma = 0.2)
        m = GwfModel(TEST_BACKEND, T, spec, length(sim.tdis.perlen))
        ps = PicardSolver(m, PicardSettings(ims, T))
        native = run_steps!(m, ps, BudgetAccumulator(m))
        # Built on the CPU (where the reductions accumulate in Float64), then moved.
        mc = GwfModel(CPU(), T, spec, length(sim.tdis.perlen))
        psc = PicardSolver(mc, PicardSettings(ims, T); Ts = T)
        md = adapt(TEST_BACKEND, mc)
        @test md.backend isa typeof(TEST_BACKEND)
        @test typeof(md.h) == typeof(m.h) && typeof(md.packages[1].bound) == typeof(m.packages[1].bound)
        @test typeof(adapt(TEST_BACKEND, psc)) == typeof(ps)
        moved = run_steps!(md, adapt(TEST_BACKEND, psc), adapt(TEST_BACKEND, BudgetAccumulator(mc)))
        @test moved == native
        # The CPU original is untouched (its host period state was copied).
        @test mc.kper == 0 && all(pkg -> pkg.iblock == 0, mc.packages)
        # And back to the CPU: same state.
        mb = adapt(CPU(), md)
        @test mb.h isa Array && Array(md.h) == mb.h && Array(md.sys.amat) == mb.sys.amat
    end
end

# T9.17: one large conductance does not loosen the residual test of the other cells. Before, `:single` took its
# rounding as INNER_RCLOSE for all cells: heads were 2.8e-5 m off, and with L2NORM_RCLOSE no step converged.
@testset "Float32: a large conductance in one cell, all RCLOSE options" begin
    function sim(; kw...)
        s = load_simulation(joinpath(@__DIR__, "..", "models", "coupling_rde"))
        m = only(s.models)
        riv = only(filter(b -> boundary_kind(b) === :RIV, m.boundaries))
        foreach(p -> (p.bound[2, 1] = 6.5e7), riv.periods.data)
        ims = ModflowGPU._with(ModflowGPU.build_ims(; kw...); models = [m.name])
        return ModflowGPU._with(s; continue_on_nonconvergence = true, solution_groups = [ModflowGPU.SolutionGroupSpec(; solutions = [ims])])
    end
    heads(s, preset) = ModflowGPU.run(s; backend = TEST_BACKEND, precision = preset, write_output = false)
    ref = heads(sim(; outer_dvclose = 1.0e-10, inner_dvclose = 1.0e-11, inner_rclose = 1.0e-8, inner_maximum = 500, outer_maximum = 100, linear_acceleration = :bicgstab), :double)
    @test ref.converged
    for rclose_option in (:infinity_norm, :strict, :l2norm, :relative, :l2norm_relative)
        r = heads(sim(; outer_dvclose = 1.0e-4, inner_dvclose = 1.0e-5, inner_rclose = 1.0e-4, rclose_option, inner_maximum = 300, outer_maximum = 60, linear_acceleration = :cg), :single)
        @test r.converged
        @test maximum(abs, r.heads - ref.heads) < 1.0e-5
    end
end

# T9.17: BiCGSTAB broke down in Float32 and its correction of 28,000 m was applied: 177 of the 240 cells were dry in a
# step reported as converged (RELATIVE_RCLOSE, K x 40: heads of 1e19 m).
@testset "Float32: a BiCGSTAB solve that breaks down dries no cells" begin
    function heads(preset, amp, rclose_option, scaling_method)
        n = 240
        dis = ModflowGPU.build_dis(; delr = 25.0, delc = [25.0], top = 5.0, botm = fill(-45.0, n, 1, 1))
        k = [round(10 * 10^(amp * sin(Float64(j)^2)); sigdigits = 5) for j in 1:n, _ in 1:1, _ in 1:1]
        ghb = ModflowGPU.build_boundary(:GHB, dis; periods = [1 => (; cells = [(1, 1, 120)], values = [0.0 1.0e7])])
        rch = ModflowGPU.build_array_boundary(:RCH, dis; periods = [1 => (; recharge = 5.0e-5)])
        m = ModflowGPU.build_model("m"; dis, npf = ModflowGPU.build_npf(dis; k, k33 = k ./ 10, icelltype = 1), ic = ModflowGPU.build_ic(dis; strt = 1.0), boundaries = [ghb, rch])
        ims = ModflowGPU.build_ims(; outer_dvclose = 1.0e-4, outer_maximum = 100, inner_dvclose = 1.0e-5, inner_rclose = rclose_option === :relative ? 1.0e-4 : 1.0e-6, rclose_option, inner_maximum = 600, linear_acceleration = :bicgstab, scaling_method)
        r = ModflowGPU.run(ModflowGPU.build_simulation(m; tdis = ModflowGPU.build_tdis(; perlen = 1.0), ims, continue_on_nonconvergence = true); backend = TEST_BACKEND, precision = preset, write_output = false)
        return r.converged, r.heads
    end
    # With a scaling method the best iterate is that with the smallest unscaled residual.
    for (amp, rclose_option, scaling) in ((1.2, :infinity_norm, :none), (1.6, :relative, :none), (1.6, :infinity_norm, :diagonal))
        ok, ref = heads(:double, amp, rclose_option, scaling)
        @test ok && maximum(abs, ref) < 10
        ok, h = heads(:single, amp, rclose_option, scaling)
        @test ok
        @test maximum(abs, h - ref) < 0.01
    end
end

# T9.22: the state in two parts (`Remainder`) and the sums of the rows of the matrix (`FluxMatrix`). `conductance` 1e7: the outflow of the boundary, 49 m from the starting heads, is far below the conductance times
# the resolution of a Float32 head (4e-6 m). 1e-5: a sink that the diagonal of its row does not resolve in Float32 carries all recharge. The exact flow and head are known. Before, the first gave 40 and the second did not converge.
@testset "Float32: boundaries with a very large and a very small conductance, $nc columns" for nc in (30, 1)
    dis = ModflowGPU.build_dis(; delr = fill(25.0, nc), delc = fill(25.0, 8), top = 5.0, botm = fill(-45.0, nc, 8, 1))
    recharge = 5.0e-8
    inflow = recharge * 625 * 8 * nc
    for conductance in (1.0e7, 1.0e-5)
        # The head of the boundary cell is 49 m above the start.
        ghb = ModflowGPU.build_boundary(:GHB, dis; periods = [1 => (; cells = [(1, 4, 1)], values = [50.0 - inflow / conductance conductance])])
        rch = ModflowGPU.build_array_boundary(:RCH, dis; periods = [1 => (; recharge)])
        m = ModflowGPU.build_model("m"; dis, npf = ModflowGPU.build_npf(dis; k = 10.0, k33 = 1.0, icelltype = 0), ic = ModflowGPU.build_ic(dis; strt = 1.0), boundaries = [ghb, rch])
        ims = ModflowGPU.build_ims(; outer_dvclose = 1.0e-6, outer_maximum = 50, inner_dvclose = 1.0e-6, inner_rclose = 1.0e-9, inner_maximum = 300, linear_acceleration = :cg)
        sim = ModflowGPU.build_simulation(m; tdis = ModflowGPU.build_tdis(; perlen = 1.0), ims)
        for_each_precision() do p
            s = initialize(sim; backend = TEST_BACKEND, precision = p.preset, write_output = false)
            ModflowGPU.update(s)
            model = only(s.sols).model
            @test ModflowGPU.absolute_heads(model)[3nc + 1] ≈ 50 atol = 1.0e-3
            outflow = sum(Array(only(filter(b -> b isa ModflowGPU.BoundaryPackage{:GHB}, model.packages)).simvals))
            @test -outflow ≈ inflow rtol = 1.0e-3
            finalize_simulation(s)
        end
    end
end

# T9.22: what the rounding of the heads at the start of a step left is in the storage of the equations, not only in that of the budget (its sign was wrong: a percent discrepancy of 1e-3 to 1 in large models).
@testset "Float32: the storage of small changes of large heads, XT3D $xt3d" for xt3d in (false, true)
    dis = ModflowGPU.build_dis(; delr = fill(25.0, 12), delc = fill(25.0, 8), top = 5.0, botm = fill(-45.0, 12, 8, 1))
    chd = ModflowGPU.build_boundary(:CHD, dis; periods = [1 => (; cells = [(1, 4, 1), (1, 5, 12)], values = [80.0; 20.0;;])])
    rch = ModflowGPU.build_array_boundary(:RCH, dis; periods = [2 => (; recharge = 1.0e-6)])
    sto = ModflowGPU.build_sto(dis; ss = 1.0e-2, iconvert = 0, periods = [1 => :steady_state, 2 => :transient])
    m = ModflowGPU.build_model("m"; dis, npf = ModflowGPU.build_npf(dis; k = 10.0, k33 = 1.0, icelltype = 0, xt3d), ic = ModflowGPU.build_ic(dis; strt = 1.0), sto, boundaries = [chd, rch])
    ims = ModflowGPU.build_ims(; outer_dvclose = 1.0e-7, outer_maximum = 50, inner_dvclose = 1.0e-8, inner_rclose = 1.0e-6, inner_maximum = 300, linear_acceleration = xt3d ? :bicgstab : :cg)
    sim = ModflowGPU.build_simulation(m; tdis = ModflowGPU.build_tdis(; perlen = [1.0, 0.1], nstp = [1, 4]), ims)
    for_each_precision() do p
        r = ModflowGPU.run(sim; backend = TEST_BACKEND, precision = p.preset, write_output = false)
        @test r.converged
        @test maximum(b -> abs(ModflowGPU.percent_discrepancy(b)), r.budgets) < 1.0e-5
        # Heads that are set and read keep more digits than a Float32 has, and are the old heads of the next step.
        s = initialize(sim; backend = TEST_BACKEND, precision = p.preset, write_output = false)
        ModflowGPU.update(s)
        x = ModflowGPU.get_value(s, "M/X") .+ [1.0e-7 * i for i in 1:96]
        ModflowGPU.set_value(s, "M/X", x)
        @test maximum(abs, ModflowGPU.get_value(s, "M/X") .- x) < 1.0e-11
        ModflowGPU.update(s)
        @test maximum(abs, (ModflowGPU.get_value(s, "M/XOLD") .- x)[Array(s.model.ibound) .> 0]) < 1.0e-11
        finalize_simulation(s)
    end
end
