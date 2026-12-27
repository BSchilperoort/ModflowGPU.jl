# Immobile domains (T9.9, IST6; src/transport/ist.jl): the distribution coefficient of MF6, the matrix, and small models against mf6: random ones with one
# to three packages (test/dispersion_models.jl), rewetted cells, repeated steps, the output files, and input at which mf6 stops. The helpers `_tm_*` are in
# transport_test.jl; the cases of the card are in test/parity/transport_test.jl.
using ModflowGPU: effective_kd

test_model_selected("transport_immobile") && @testset "Kd of the immobile domain" begin
    # `get_freundlich_kd` and `get_langmuir_kd` in high precision.
    offset(k, a) = (10 / (big(a) * big(k)))^(1 / (big(a) - 1))
    freundlich(k, a, c) = c > 0 ? (e = offset(k, a); big(k) * (big(c) + e)^(big(a) - 1) - big(k) * e^(big(a) - 1)) : big(0.0)
    langmuir(k, s, c) = c > 0 ? big(s) * k / (1 + big(k) * c) : big(0.0)
    kd, sp2 = [0.3, 0.05, 2.0, 0.1, 0.4, 0.2], [0.7, 0.4, 0.95, 0.97, 1.8, 2.5]
    for T in (Float32, Float64)
        cpu = KernelAbstractions.CPU()
        a, b = T.(kd), T.(sp2)
        for (iso, value) in (
                (LinearIsotherm(a), (n, c) -> big(a[n])), (LangmuirIsotherm(a, b), (n, c) -> langmuir(a[n], b[n], c)),
                (FreundlichIsotherm(cpu, T, kd, sp2), (n, c) -> freundlich(kd[n], sp2[n], c)),
            )
            for n in eachindex(kd), c in T.([-1.0, 0.0, 1.0e-6, 3.0e-3, 0.7, 25.0, 4.0e3])
                # Float64 has the rounding of MF6's own difference of two powers, of which the second is 10/a.
                noise = iso isa FreundlichIsotherm && T === Float64 ? 100 * eps(T) / sp2[n] : 0.0
                @test isapprox(effective_kd(iso, n, c), value(n, c); rtol = 60 * eps(T), atol = noise)
                @test effective_kd(iso, n, c) isa T
            end
        end
        # Not S(c)/c: negative for an exponent below 1.
        @test effective_kd(FreundlichIsotherm(cpu, T, [0.3], [0.7]), 1, T(5)) < -10
    end
end

test_model_selected("transport_immobile") && @testset "The matrix with immobile domains" begin
    # Linear in the concentration whatever the immobile domain does.
    mktempdir() do dir
        ist = [immobile_ist(i; seed = 1, sorption = "LINEAR", decay = "FIRST_ORDER_DECAY") for i in 1:2]
        random_transport(dir; seed = 1, grid = :dis, mst = reaction_mst(; seed = 1, sorption = "LINEAR", decay = "FIRST_ORDER_DECAY"), ist)
        s = initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false)
        foreach(_ -> ModflowGPU.update(s), 1:5)
        m = s.sols[2].model
        @test length(m.immobile) == 2 && !ModflowGPU._lags(m)
        # The diagonal of FLOW-JA-FACE has the mass balance of a cell, with the rates of both domains.
        balance = Array(m.flowja)[Array(m.csr.ia)[1:length(m.c)]][Array(m.status.ibound) .> 0]
        @test maximum(abs, balance) < 1.0e-6 * minimum(d -> maximum(abs, Array(d.rate)), m.immobile)
        foreach(symmetric -> _tm_check_matrix(m; symmetric), (false, true))
        finalize_simulation(s)
    end
end

# Concentrations, sorbed concentrations, budget CSV and the layout of the files of the IST6 packages `ists` (names without extension).
function _im_compare(p, dir, out, ists, limit)
    time_rtol = p.preset === :single ? 1.0e-5 : 1.0e-12
    for i in ists
        for ext in ("ucn", "csrb")
            isfile(joinpath(dir, "$i.$ext")) || continue  # no SORBATE without sorption
            a, b = joinpath(dir, "$i.$ext"), joinpath(out, "$i.$ext")
            @test dependent_file_difference(a, b; time_rtol) < limit
            @test read(a, 52) == read(b, 52) || p.preset === :single  # the header of the first record
            @test filesize(a) == filesize(b)
        end
        @test filesize(joinpath(dir, "$i.bud")) == filesize(joinpath(out, "$i.bud")) == 0
        theirs, ours = (readlines(joinpath(d, "$i.csv")) for d in (dir, out))
        @test theirs[1] == ours[1] && length(theirs) == length(ours)
        # Not PERCENT_DIFFERENCE; relative to TOTAL_IN.
        rows(x) = [parse.(Float64, split(l, ','))[1:(end - 1)] for l in x[2:end]]
        @test all(((a, b),) -> maximum(abs, a[2:end] .- b[2:end]) < limit * a[end - 1], zip(rows(theirs), rows(ours)))
    end
    return nothing
end

test_model_selected("transport_immobile") && @testset "Random models against mf6: $n immobile domains, $sorption $decay" for (n, sorption, decay, seed, grid, flow) in (
        (3, "", "ZERO_ORDER_DECAY", 2, :disu, :convertible),
        (1, "LINEAR", "FIRST_ORDER_DECAY", 1, :dis, :newton),
        (1, "FREUNDLICH", "ZERO_ORDER_DECAY", 1, :dis, :confined),
        (2, "LANGMUIR", "FIRST_ORDER_DECAY", 2, :disv, :convertible),
    )
    make(dir) = random_transport(
        dir; seed, grid, flow, dsp = _RX_DIFFUSION, mst = reaction_mst(; seed, sorption, decay, factor = 0.1),
        ist = [immobile_ist(i; seed, sorption, decay, factor = 0.1, volfrac = 0.8 / n, empty = flow !== :newton) for i in 1:n],
    )
    limits = (:double => (1.0e-9, 1.0e-9), (sorption == "FREUNDLICH" ? [:mixed => (1.0e-9, 1.0e-9)] : [])..., :single => (1.0e-4, 1.0e-4))
    _tm_against_mf6(make, "trans"; limits) do p, r, dir, out
        a, b = (ModflowGPU.open_budget_file(joinpath(d, "trans.cbc")) for d in (dir, out))
        record(x) = (x.text, x.imeth, x.paknam1, x.paknam2, x.kstp, x.kper, x.ndim1, x.ndim2, x.ndim3)
        @test map(record, a.records) == map(record, b.records)
        @test count(x -> strip(x.text) == "IMMOBILE DOMAIN", b.records) == n * 12
        _im_compare(p, dir, out, ["trans.ist$i" for i in 1:n], Dict(limits)[p.preset][1])
    end
end

test_model_selected("transport_immobile") && @testset "Outer iterations of :single with a negative Freundlich coefficient" begin
    # The balances of three domains and the storage nearly cancel; without `LIMITER_CYCLE` a time step does not converge.
    sorbs = (; seed = 10, sorption = "FREUNDLICH", decay = "FIRST_ORDER_DECAY", factor = 0.1)
    make(dir) = random_transport(
        dir; seed = 10, grid = :disu, flow = :confined, scheme = "CENTRAL", dsp = _RX_DIFFUSION, mst = reaction_mst(; sorbs...),
        ist = [immobile_ist(i; sorbs..., volfrac = 0.8 / 3) for i in 1:3],
    )
    _tm_against_mf6((p, r, dir, out) -> _im_compare(p, dir, out, ["trans.ist$i" for i in 1:3], 1.0e-4), make, "trans"; limits = [:single => (1.0e-4, 1.0e-4)])
end

test_model_selected("transport_immobile") && @testset "A domain in equilibrium with the mobile one against mf6" begin
    # With a ZETAIM of 1e3 to 3e6 the exchange is rounding in Float64, that of mf6's `get_hcofrhs` (the more exact form is 1e-8 off), and so are the terms of the BUDGETCSV.
    make(dir) = random_transport(
        dir; seed = 1, grid = :dis, flow = :confined, dsp = _RX_DIFFUSION, mst = reaction_mst(; seed = 1, sorption = "LINEAR"),
        ist = [immobile_ist(; seed = 1, sorption = "LINEAR", zeta = 1.0e7)],
    )
    _tm_against_mf6((p, r, dir, out) -> _im_compare(p, dir, out, ["trans.ist1"], 1.0e-5), make, "trans"; limits = [:double => (1.0e-9, 1.0e-9)])
end

test_model_selected("transport_immobile") && @testset "Immobile domains of cells that rewet, against mf6" begin
    # The immobile concentration of a cell that was dry is 0.
    ist = immobile_ist(; seed = 3, sorption = "LINEAR", decay = "ZERO_ORDER_DECAY", n = 24)
    mst = reaction_mst(; seed = 3, sorption = "LINEAR", decay = "ZERO_ORDER_DECAY", n = 24)
    # The flows of the wetting model in Float32 are off by 1e-4 of the total.
    limits = (:double => (1.0e-6, 1.0e-6), :single => (1.0e-3, 1.0e-3))
    _tm_against_mf6(dir -> wetdry_transport(dir; mst, ist), "t"; limits) do p, r, dir, out
        @test any(l -> occursin("REACTIVATED", l), _wetting_lines(joinpath(out, "t.lst")))
        _im_compare(p, dir, out, ["trans.ist1"], Dict(limits)[p.preset][1])
    end
end

test_model_selected("transport_immobile") && @testset "Repeated solves with an immobile domain against mf6" begin
    ist(n) = immobile_ist(; seed = 4, n)
    # A failed time step starts again from the old immobile concentrations.
    limits = (:double => (1.0e-6, 1.0e-6), :single => (1.0e-3, 1.0e-3))
    retry = dir -> _tm_retry(dir; ist = ist(5))
    _tm_against_mf6(retry, "t"; limits) do p, r, dir, out
        @test !isempty(r.retried)
        _im_compare(p, dir, out, ["trans.ist1"], Dict(limits)[p.preset][1])
    end
    # Every pass of MXITER takes the immobile concentrations of the last as the old ones.
    files = _tm_files("mfsim.nam" => ("BEGIN solutiongroup  1\n" => "BEGIN solutiongroup  1\n  MXITER 4\n"), "trans.nam" => ("  OC6" => "  IST6 trans.ist\n  OC6"))
    files["trans.ist"] = ist(45)
    _tm_against_mf6(dir -> write_files(mkpath(dir), files), "trans"; limits = [:double => (1.0e-6, 1.0e-6)]) do p, r, dir, out
        _im_compare(p, dir, out, ["trans.ist1"], 1.0e-6)
    end
end

test_model_selected("transport_immobile") && @testset "Listing with an immobile domain against mf6" begin
    # The budget table of the domain comes before that of the model, without package names, and CIM before CONCENTRATION and also, without it, at the end of a period.
    files = _tm_files("trans.nam" => ("  OC6" => "  IST6 trans.ist\n  OC6"), "trans.oc" => ("  SAVE BUDGET ALL" => "  SAVE BUDGET ALL\n  PRINT BUDGET ALL\n  PRINT CONCENTRATION STEPS 1"))
    files["trans.nam"] = replace(files["trans.nam"], r"BEGIN options.*?END options"s => "BEGIN options\nEND options")
    files["trans.ist"] = replace(immobile_ist(; seed = 5, n = 45), "  SAVE_FLOWS" => "  SAVE_FLOWS\n  EXPORT_ARRAY_ASCII")
    _tm_against_mf6(dir -> write_files(mkpath(dir), files), "trans"; limits = [:double => (1.0e-6, 1.0e-6)]) do p, r, dir, out
        theirs, ours = (readlines(joinpath(d, "trans.lst")) for d in (dir, out))
        titles(x) = filter(l -> occursin(r"BUDGET FOR|(CIM|CONCENTRATION) IN LAYER", l), x)
        @test strip.(titles(theirs)) == strip.(titles(ours))
        @test count(contains("CIM IN LAYER"), ours) > count(contains("CONCENTRATION IN LAYER"), ours) > 0
        table(x) = (i = findlast(contains("BUDGET FOR IST"), x); x[i:(i + 12)])
        @test any(contains("STORAGE-AQUEOUS"), table(ours)) && any(contains("MOBILE-DOMAIN"), table(ours))
        @test table(theirs) == table(ours)
        # SAVE_FLOWS in the IST6 file, not in the name file.
        texts(d) = [strip(x.text) for x in ModflowGPU.open_budget_file(joinpath(d, "trans.cbc")).records]
        @test texts(dir) == texts(out) && "IMMOBILE DOMAIN" in texts(out)
        exports(d) = filter(endswith(".txt"), readdir(d))
        @test length(exports(out)) == 12 && exports(dir) == exports(out) && all(f -> read(joinpath(dir, f)) == read(joinpath(out, f)), exports(out))
        b = last(r.budgets)
        @test only(b.immobile).model == "IST-1"
        @test only(filter(t -> t.name == "IMMOBILE DOMAIN", b.terms)).rate_in ≈ only(filter(t -> t.name == "MOBILE-DOMAIN", only(b.immobile).terms)).rate_out
    end
end

test_model_selected("transport_immobile") && @testset "Immobile domains mf6 stops at" begin
    ist(; porosity = 0.3, zetaim = 0.05, more = "", options = "") = "BEGIN options\n$(options)END options\nBEGIN griddata\n  porosity\n    CONSTANT $porosity\n" *
        "  volfrac\n    CONSTANT 0.25\n  zetaim\n    CONSTANT $zetaim\n$(more)END griddata\n"
    freundlich(kf, a) = "  bulk_density\n    CONSTANT 1.6\n  distcoef\n    CONSTANT $kf\n  sp2\n    CONSTANT $a\n"
    mst = "BEGIN options\n  SORPTION FREUNDLICH\nEND options\nBEGIN griddata\n  porosity\n    CONSTANT 0.2\n$(freundlich(0.1, 0.7))END griddata\n"
    sorbs = "  SORPTION FREUNDLICH\n"
    cases = [
        ("no voids and no exchange", ist(; porosity = 0.0, zetaim = 0.0), nothing, "the immobile domain of cell (1,1,1)"),
        ("Freundlich exponent 1", ist(; options = sorbs, more = freundlich(0.1, 1.0)), mst, "DISTCOEF 0.1 and SP2 1.0 in cell (1,1,1)"),
        ("Freundlich DISTCOEF 0", ist(; options = sorbs, more = freundlich(0.0, 0.7)), mst, "DISTCOEF 0.0 and SP2 0.7 in cell (1,1,1)"),
    ]
    for (name, text, m, msg) in cases
        files = merge(_tm_files("trans.nam" => ("  OC6" => "  IST6 trans.ist\n  OC6")), Dict("trans.ist" => text))
        isnothing(m) || (files["trans.mst"] = m)
        e = _tm_error(files; run = s -> run_simulation(s; backend = TEST_BACKEND, write_output = false))
        ok = e isa MF6InputError && occursin(msg, e.msg)
        ok || @info "not rejected as expected" name e
        @test ok
        isfile(RUN_MF6) && mktempdir() do dir
            write_files(dir, files)
            @test !occursin("Normal termination", _run_mf6_output(dir))
        end
    end
end
