# Decay and sorption of the transport model (T9.8; src/transport/mst.jl): the isotherms and the limit of the zero-order decay, the matrix,
# and small models against mf6: random ones (test/dispersion_models.jl) with dry cells and changing flows, backtracking, rewetting,
# groundwater age. The helpers `_tm_*` are in transport_test.jl; the cases of the card are in test/parity/transport_test.jl.
using ModflowGPU: LinearIsotherm, LangmuirIsotherm, FreundlichIsotherm, sorbed, sorbed_derivative, sorbed_change, zero_order_decay,
    freundlich_offset

test_model_selected("transport_reactions") && @testset "Isotherms" begin
    # MF6's expressions in high precision.
    offset(k, a) = (10 / (big(a) * big(k)))^(1 / (big(a) - 1))
    freundlich(k, a, c) = c > 0 ? (e = offset(k, a); big(k) * (big(c) + e)^big(a) - big(k) * e^big(a)) : big(0.0)
    dfreundlich(k, a, c) = c > 0 ? big(a) * k * (big(c) + offset(k, a))^(big(a) - 1) : big(0.0)
    langmuir(k, s, c) = c > 0 ? big(s) * k * c / (1 + big(k) * c) : big(0.0)
    dlangmuir(k, s, c) = c > 0 ? big(s) * k / (1 + big(k) * c)^2 : big(0.0)
    kd, sp2 = [0.3, 0.05, 2.0, 0.1, 0.4, 0.2], [0.7, 0.4, 0.95, 0.97, 1.8, 2.5]
    cs = [-1.0, 0.0, 1.0e-6, 3.0e-3, 0.7, 0.70001, 25.0, 4.0e3]
    for T in (Float32, Float64)
        cpu = KernelAbstractions.CPU()
        a, b = T.(kd), T.(sp2)
        isotherms = (
            (LinearIsotherm(a), (n, c) -> big(a[n]) * c, (n, c) -> big(a[n])),
            (LangmuirIsotherm(a, b), (n, c) -> langmuir(a[n], b[n], c), (n, c) -> dlangmuir(a[n], b[n], c)),
            (FreundlichIsotherm(cpu, T, kd, sp2), (n, c) -> freundlich(kd[n], sp2[n], c), (n, c) -> dfreundlich(kd[n], sp2[n], c)),
        )
        for (iso, value, slope) in isotherms, n in eachindex(kd), c in T.(cs)
            # Float64 has the rounding of MF6's own difference of two powers.
            noise = iso isa FreundlichIsotherm ? 4 * eps(T) * (T === Float64 ? kd[n] * (freundlich_offset(kd[n], sp2[n]) + 1)^sp2[n] : 0.0) : 0.0
            near(x, y; atol = 0.0) = isapprox(x, y; rtol = 40 * eps(T), atol)
            @test near(sorbed(iso, n, c), value(n, c); atol = noise)
            @test near(sorbed_derivative(iso, n, c), slope(n, c))
            @test sorbed(iso, n, c) isa T && sorbed_derivative(iso, n, c) isa T
            for old in T.(cs)
                d = sorbed_change(iso, n, c, old)
                @test d isa T
                # The change is as accurate as c − old allows.
                @test isapprox(d, value(n, c) - value(n, old); rtol = 60 * eps(T), atol = 2 * noise + (T === Float64 ? 40 * eps(T) * max(abs(value(n, c)), abs(value(n, old))) : 0.0))
            end
        end
        # SP2 a little above 1: c + ε is ε in the Float64 of MF6, so nothing is sorbed, but the derivative is 10.
        iso = FreundlichIsotherm(cpu, T, [0.1], [1.02])
        @test freundlich_offset(0.1, 1.02) > 1.0e90
        @test sorbed(iso, 1, T(5)) == 0 == sorbed_change(iso, 1, T(5), T(3))
        @test sorbed_derivative(iso, 1, T(5)) ≈ 10 rtol = 1.0e-4
    end
    # A sorbed concentration that the mf6 executable (Intel Fortran) wrote: Kf times one unit in the last digit of ε^a. As written in
    # FreundlichIsotherm.f90, the difference of two products, it is 128.
    iso = FreundlichIsotherm(KernelAbstractions.CPU(), Float64, [0.019234577451180027], [1.1564100421368653])
    @test sorbed(iso, 1, 14.326042230432494) ≈ 157.56965848006678 rtol = 1.0e-14
end

test_model_selected("transport_reactions") && @testset "The limit of the zero-order decay" begin
    for T in (Float32, Float64)
        f(x...) = zero_order_decay(T.(x[1:2])..., x[3], T.(x[4:end])...)
        @test f(-2, 5, true, 1, -3, 10) == -2       # production
        @test f(2, 5, true, 10, 0, 10) == 1         # the first iteration: cold/Δt
        @test f(2, 5, true, 100, 0, 10) == 2
        @test f(2, 5, true, -10, 0, 10) == 0
        @test f(2, 1, false, 10, -5, 10) == T(0.5)  # less, below zero
        @test f(2, 1, false, 10, -50, 10) == 0
        @test f(2, 1, false, 10, 5, 10) == 1        # as the last iteration
        @test f(9, 1, false, 10, 20, 10) == 3       # more, above the old concentration
        @test f(2, 1, false, 10, 20, 10) == 2
        @test f(2, 1, false, 10, 5, 10) isa T
    end
end

test_model_selected("transport_reactions") && @testset "The matrix with decay and sorption" begin
    # Linear terms: with the linear isotherm the matrix is minus the derivative of the residual.
    mktempdir() do dir
        random_transport(dir; seed = 1, grid = :dis, mst = reaction_mst(; seed = 1, sorption = "LINEAR", decay = "FIRST_ORDER_DECAY"))
        s = initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
        foreach(_ -> ModflowGPU.update(s), 1:5)
        m = s.sols[2].model
        @test any(iszero, Array(m.status.ibound))
        foreach(symmetric -> _tm_check_matrix(m; symmetric), (false, true))
        finalize_simulation(s)
    end
end

const _RX_BACKTRACKING = "  BACKTRACKING_NUMBER 5\n  BACKTRACKING_TOLERANCE 1.05\n  BACKTRACKING_REDUCTION_FACTOR 0.3\n  BACKTRACKING_RESIDUAL_LIMIT 1.0e-6\nEND nonlinear"

# Without dispersivities the flow model can be in memory (see "Dispersion on a grid" in transport_test.jl).
const _RX_DIFFUSION = "BEGIN options\n  XT3D_OFF\nEND options\nBEGIN griddata\n  diffc\n    CONSTANT 0.01\nEND griddata\n"

test_model_selected("transport_reactions") && @testset "Random models against mf6: $sorption $decay" for (sorption, decay, seed, grid, flow, factor, backtracking) in (
        ("", "ZERO_ORDER_DECAY", 2, :disu, :convertible, 1.0, false),
        ("LINEAR", "ZERO_ORDER_DECAY", 5, :dis, :confined, 1.0, true),        # each iteration of mf6 limits the rates twice
        ("FREUNDLICH", "ZERO_ORDER_DECAY", 1, :disv, :convertible, 0.1, true),
        ("LANGMUIR", "FIRST_ORDER_DECAY", 1, :dis, :newton, 1.0, false),
    )
    function make(dir)
        random_transport(dir; seed, grid, flow, dsp = _RX_DIFFUSION, mst = reaction_mst(; seed, sorption, decay, factor))
        backtracking && _edit(s -> replace(s, "END nonlinear" => _RX_BACKTRACKING), joinpath(dir, "trans.ims"))
        return dir
    end
    limits = (:double => (1.0e-9, 1.0e-9), (sorption == "FREUNDLICH" ? [:mixed => (1.0e-9, 1.0e-9)] : [])..., :single => (1.0e-4, 1.0e-4))
    _tm_against_mf6(make, "trans"; limits) do p, r, dir, out
        a, b = (ModflowGPU.open_budget_file(joinpath(d, "trans.cbc")) for d in (dir, out))
        record(x) = (x.text, x.imeth, x.paknam1, x.paknam2, x.kstp, x.kper, x.ndim1, x.ndim2, x.ndim3)
        @test map(record, a.records) == map(record, b.records)
        isempty(sorption) && return
        files = (joinpath(dir, "trans.csrb"), joinpath(out, "trans.csrb"))
        @test dependent_file_difference(files...; time_rtol = p.preset === :single ? 1.0e-5 : 1.0e-12) < Dict(limits)[p.preset][1]
        # The header of the first record, with the text to the right.
        header(f) = read(f, 52)
        @test header(files[1]) == header(files[2]) && filesize(files[1]) == filesize(files[2])
    end
end

test_model_selected("transport_reactions") && @testset "Cells that rewet, with decay and sorption, against mf6" begin
    # In a cell that was dry the old concentration is 0, and so is its sorbed mass.
    mst(sorption, decay) = reaction_mst(; seed = 3, sorption, decay, n = 24)
    for (sorption, decay) in (("LINEAR", "ZERO_ORDER_DECAY"), ("FREUNDLICH", "FIRST_ORDER_DECAY"))
        # The flows of the wetting model in Float32 are off by 1e-4 of the total.
        limits = (:double => (1.0e-6, 1.0e-6), :single => (1.0e-3, 1.0e-3))
        _tm_against_mf6(dir -> wetdry_transport(dir; mst = mst(sorption, decay)), "t"; limits) do p, r, dir, out
            @test any(l -> occursin("REACTIVATED", l), _wetting_lines(joinpath(out, "t.lst")))
            @test dependent_file_difference(joinpath(dir, "trans.csrb"), joinpath(out, "trans.csrb"); time_rtol = 1.0e-5) < Dict(limits)[p.preset][1]
        end
    end
end

test_model_selected("transport_reactions") && @testset "Budget CSV and repeated steps" begin
    files = _tm_files("trans.oc" => ("  SAVE BUDGET ALL" => "  SAVE BUDGET LAST"))
    files["trans.mst"] = replace(reaction_mst(; seed = 6, sorption = "LANGMUIR", decay = "ZERO_ORDER_DECAY", factor = 0.02, n = 45), "  SORBATE FILEOUT trans.csrb\n" => "")
    names = ("STORAGE-AQUEOUS(MST)", "DECAY-AQUEOUS(MST)", "STORAGE-SORBED(MST)", "DECAY-SORBED(MST)")
    _tm_against_mf6(dir -> write_files(mkpath(dir), files), "trans"; limits = [:double => (1.0e-6, 1.0e-6)]) do p, r, dir, out
        theirs, ours = (readlines(joinpath(d, "trans.bud.csv")) for d in (dir, out))
        @test theirs[1] == ours[1] && length(theirs) == length(ours)
        @test all(n -> occursin(replace(n, "(MST)" => ""), ours[1]), names)
        rows(x) = [parse.(Float64, split(l, ',')) for l in x[2:end]]
        for (a, b) in zip(rows(theirs), rows(ours))
            @test isapprox(a[1:(end - 1)], b[1:(end - 1)]; rtol = 1.0e-6)  # not PERCENT_DIFFERENCE
        end
    end
    # A repeated step (`restart_timestep!`) starts with the first limit of the zero-order rate again.
    mktempdir() do dir
        write_files(dir, files)
        s = initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
        ModflowGPU.update(s)
        ModflowGPU.prepare_time_step(s)
        ModflowGPU.prepare_solve(s, 1)
        ModflowGPU._outer_iterations!(s, 1)
        ModflowGPU.finalize_solve(s, 1)
        ModflowGPU.prepare_solve(s, 2)
        sol = s.sols[2]
        m = sol.model
        @test ModflowGPU._outer_iterations!(s, 2)
        first_try = (Array(m.c), Array(m.reactions.last), Array(m.reactions.last_sorbed), sol.outer.kiter)
        @test any(Array(m.reactions.last) .!= Array(m.reactions.decay))  # limited somewhere
        ModflowGPU.restart_timestep!(m, sol.solver, nothing)
        ModflowGPU._start_outer!(s, sol)
        @test ModflowGPU._outer_iterations!(s, 2)
        @test first_try == (Array(m.c), Array(m.reactions.last), Array(m.reactions.last_sorbed), sol.outer.kiter)
        finalize_simulation(s)
    end
end

test_model_selected("transport_reactions") && @testset "Groundwater age against mf6" begin
    # Production at 1 day per day in every cell and water that enters with age 0: in a steady state the age of the water that leaves
    # is the volume of water over the flow.
    n, delr, porosity, q = 40, 10.0, 0.2, 0.2
    # The flow between thin layers is a head difference of 1e-5 m: too small for Float32 with 1e-4.
    limits = (:double => (1.0e-8, 1.0e-8), :single => (1.0e-4, 1.0e-4))
    for (layers, presets) in ((1, limits), (2, limits[1:1]))
        _tm_against_mf6(dir -> age_transport(dir; n, layers, delr, porosity), "trans"; limits = presets) do p, r, dir, out
            term(f) = only(filter(f, last(r.budgets).terms))
            @test term(t -> t.package == "SSM_CHD-1").rate_out / q ≈ n * delr * porosity / q rtol = 1.0e-3
            @test term(t -> t.name == "DECAY-AQUEOUS").rate_in ≈ n * delr * porosity rtol = 1.0e-5
        end
    end
end

test_model_selected("transport_reactions") && @testset "Freundlich parameters mf6 stops at" begin
    mst(kf, a) = "BEGIN options\n  SORPTION FREUNDLICH\nEND options\nBEGIN griddata\n  porosity\n    CONSTANT 0.2\n  bulk_density\n    CONSTANT 1.6\n" *
        "  distcoef\n    CONSTANT $kf\n  sp2\n    CONSTANT $a\nEND griddata\n"
    for (kf, a) in ((0.0, 0.7), (0.1, 1.0), (20.0, 1.0), (0.1, 0.0), (-0.1, 0.7), (0.1, 1.001), (0.001, 1.013), (3000.0, 0.99196))
        files = merge(_tm_files(), Dict("trans.mst" => mst(kf, a)))
        e = _tm_error(files; run = s -> run_simulation(s; backend = TEST_BACKEND, write_output = false))
        @test e isa MF6InputError && occursin("DISTCOEF $kf and SP2 $a in cell (1,1,1)", e.msg)
        isfile(RUN_MF6) && mktempdir() do dir
            write_files(dir, files)
            @test !occursin("Normal termination", _run_mf6_output(dir))
        end
    end
end
