# TVD and UTVD advection (T9.7; src/transport/advection.jl, gradient.jl): the least-squares weights, the second upstream cell, the
# limiter, and small models against mf6: random ones (test/dispersion_models.jl) with dry cells and flows that turn round, rewetting,
# NEWTON. The helpers `_tm_*` are in transport_test.jl; the cases of the card are in test/parity/transport_test.jl.
using ModflowGPU: gradient_weights, connection_vectors, dry_gradients!, second_upstream!, high_order_flux, TvdScheme, build_connectivity
using LinearAlgebra: pinv, svdvals

test_model_selected("transport_high_order") && @testset "Pseudo-inverse with the rounding of mf6" begin
    # Unit vectors (one per row) and the result of the function `pinv` in libmf6.so of mf6 6.8.2. The rounding decides the sign of what the 1e30 of a dry
    # cell leaves in the gradient: with the pseudo-inverse of LAPACK models with dry cells are off by 2e-3 to 3e-2.
    function weights(rows)
        m = length(rows)
        w = ModflowGPU._SvdWork(m)
        for (i, v) in enumerate(rows)
            w.S[i, 1:3] .= v ./ sqrt(sum(abs2, v))
        end
        a = w.S[1:m, :]
        return vec(ModflowGPU._pinv!(zeros(3, m), 0, w, m)), vec(pinv(a))
    end
    r, lapack = weights([[-1.0, 0, 0], [1.0, 0, 0], [0, -1.0, 0], [0, 1.0, 0], [0, 0, -1.0]])
    @test r == [
        -0.5, -1.1102230246251565e-16, -2.2204460492503136e-16, 0.5000000000000001, -1.1102230246251563e-16, -2.220446049250313e-16, -3.0814879110195774e-32,
        -0.5, 2.220446049250313e-16, 6.162975822039155e-33, 0.5, 2.220446049250313e-16, -3.4863055968420984e-32, 0.0, -1.0,
    ]
    @test r ≈ lapack rtol = 1.0e-14
    r, lapack = weights([[-1.0, 0, 0], [0, -100.0, 0.75], [0, 0, -3.0]])
    @test r == [-1.0, 0.0, 0.0, 0.0, -1.0000281246045033, 0.0, 0.0, -0.007499999999999951, -0.9999999999999999]
    @test r ≈ lapack rtol = 1.0e-14
    # Fewer than three directions: the solution of the smallest norm.
    for rows in ([[3.0, 4.0, 0]], [[1.0, 0, 0], [-2.0, 0, 0]], [[1.0, 2.0, 0], [2.0, -1.0, 0], [1.0, 1.0, 0]], [[0, 0, 1.0], [0, 0, -1.0], [1.0, 0, 0.1]])
        r, lapack = weights(rows)
        @test r ≈ lapack rtol = 1.0e-13
    end
end

test_model_selected("transport_high_order") && @testset "Gradients on a $grid grid" for grid in (:dis, :disv, :disu)
    mktempdir() do dir
        random_transport(dir; seed = 3, grid, scheme = "UTVD")
        for_each_precision() do p
            T = p.T
            s = initialize(dir; backend = TEST_BACKEND, precision = p.preset, write_output = false)
            m = s.sols[2].model
            conn = m.conn
            d = connection_vectors(conn)
            R = gradient_weights(conn, d)
            c = [10 + 3 * sin(2.0 * n) for n in 1:conn.nodes]
            copyto!(m.c, T.(c))
            m.delt = 1.0
            ModflowGPU.calc_flows!(m)  # it must not take the gradients of the last formulation
            (T === Float64 || grid === :disu) && @test size(m.scheme.d, 1) == (T === Float64 ? 3 : 6)
            vectors = Float64.(Array(m.scheme.d))
            grad, lo, hi = (Float64.(Array(x)) for x in (m.scheme.grad, m.scheme.lo, m.scheme.hi))
            full = 0
            for n in 1:conn.nodes
                cells = conn.ia[n]:(conn.ia[n + 1] - 1)
                ii = cells[2:end]
                @test lo[n] == T(minimum(c[conn.ja[cells]])) && hi[n] == T(maximum(c[conn.ja[cells]]))
                isempty(ii) && continue
                to(k) = (conn.ja[k] > n ? 1 : -1) .* d[:, conn.jas[k]]
                dirs = reduce(hcat, to.(ii))
                g = R[:, ii] * (c[conn.ja[ii]] .- c[n])
                # The gradient along the connections; mf6's own rounding where the neighbours nearly lie in a plane (weights of 1e13 on the DISU grid).
                noise = 100 * eps(Float64) * maximum(abs, R[:, ii]) * maximum(abs, dirs)
                for (k, i) in enumerate(ii)
                    o = size(vectors, 1) == 6 && conn.ja[i] < n ? 3 : 0
                    along = sum(a -> grad[a, n] * vectors[o + a, conn.jas[i]], 1:3) * (conn.ja[i] > n ? 1 : -1)
                    @test along ≈ sum(g .* dirs[:, k]) atol = 1.0e3 * eps(T) * 10 + 10 * noise
                end
                # With neighbours in three directions the gradient of a linear field would be exact, but the singular value decomposition of mf6
                # stops early: up to 2.5 % off here, as in libmf6.so.
                singular = svdvals(dirs ./ sqrt.(sum(abs2, dirs; dims = 1)))
                length(ii) >= 3 && last(singular) > 1.0e-3 || continue
                full += 1
                v = [0.2, -0.1, 1.5]
                @test R[:, ii] * (dirs' * v) ≈ v rtol = 0.05
            end
            @test full > 20
            finalize_simulation(s)
        end
    end
end

test_model_selected("transport_high_order") && @testset "Second upstream cell and van Leer" begin
    # Cell 1 between 2, 3, 4 and 5 (a star), flows into cell 1.
    ia, ja = Int32[1, 6, 8, 10, 12, 14], Int32[1, 2, 3, 4, 5, 2, 1, 3, 1, 4, 1, 5, 1]
    jas = Int32[0, 1, 2, 3, 4, 0, 1, 0, 2, 0, 3, 0, 4]
    csr = (; ia = to_test_device(ia), ja = to_test_device(ja), jas = to_test_device(jas))
    dev(x) = to_test_device(x)
    for_each_precision() do p
        T = p.T
        function second(q, ibound = ones(Int32, 5))
            flowja = zeros(T, 13)
            flowja[2:5] .= q
            s = TvdScheme(dev(T[10, 20, 30, 40]), dev(zeros(Int32, 5)), dev(zeros(T, 5)))
            second_upstream!(s, csr, dev(flowja), dev(ibound))
            return Array(s.up)[1], Array(s.uplen)[1]
        end
        @test second([1, 3, 2, -6]) == (3, 20)
        @test second([1, 3, 3, -7]) == (3, 20)                  # the first of two equal inflows
        @test second([-1, -3, 0, -7]) == (0, 0)                 # no inflow from a neighbour
        @test second([1, 3, 2, -6], Int32[1, 1, 0, 1, 1]) == (4, 30)   # not from a dry cell
        @test second([1, 3, 2, -6], Int32[1, 1, -1, 1, 1]) == (3, 20)  # but from a constant concentration
        # θ(r)·b/2 with θ = (r + |r|)/(1 + |r|), as in TVDScheme.f90 and UTVDScheme.f90.
        vl(a, b) = Float64(ModflowGPU._van_leer(T(a), T(b)))
        for a in (-2.0, 0.0, 0.3, 5.0), b in (-1.0, 0.7, 4.0)
            q = a / b
            @test vl(a, b) ≈ (q + abs(q)) / (1 + abs(q)) * b / 2 atol = 10 * eps(T)
        end
        @test vl(1.0e30, 2.0) ≈ 2 && vl(-1.0e30, 2.0) == 0      # finite in Float32
    end
end

# Whether the flow over some connection of the flow model changes its direction during the run.
function _ho_reverses(dir)
    f = ModflowGPU.open_budget_file(joinpath(dir, "flow.cbc"))
    q = [vec(ModflowGPU.read_budget(f, k)) for k in eachindex(f.records) if strip(f.records[k].text) == "FLOW-JA-FACE"]
    return any(i -> minimum(x -> x[i], q) < -1.0e-3 && maximum(x -> x[i], q) > 1.0e-3, eachindex(first(q)))
end

# `true`: with the flows of mf6 from files. DISU with TVD and Freundlich sorption, UTVD in cells whose neighbours lie in one plane but for rounding (`scaled_gradient_weights`), UTVD next to dry cells in Float32 (the 1e30 of a dry cell cancels in the gradient of a neighbour).
const _HO_MODELS = (
    ("TVD", :disu, :convertible, 7, "FREUNDLICH", "", false),
    ("TVD", :dis, :convertible, 8, "LINEAR", "FIRST_ORDER_DECAY", true),
    ("UTVD", :dis, :convertible, 6, "", "", false),
    ("UTVD", :disv, :convertible, 3, "LANGMUIR", "FIRST_ORDER_DECAY", true),
    ("UTVD", :disu, :confined, 8, "", "FIRST_ORDER_DECAY", false),
)

test_model_selected("transport_high_order") && @testset "Random models against mf6: $scheme $grid $flow $sorption $decay" for (scheme, grid, flow, seed, sorption, decay, files) in _HO_MODELS
    function make(dir)
        mst = isempty(sorption * decay) ? nothing : reaction_mst(; seed, sorption, decay)
        random_transport(dir; seed, grid, flow, scheme, dsp = _RX_DIFFUSION, mst)
        files || return dir
        chmod(dir, 0o755; recursive = true)
        _run_mf6(dir)
        return _flow_from_files!(dir, "flow", "trans.fmi")
    end
    _tm_against_mf6(make, "trans"; limits = (:double => (1.0e-7, 1.0e-7), :single => (1.0e-4, 1.0e-4))) do p, r, dir, out
        p.preset === :double && @test _ho_reverses(dir)
        flow === :confined || @test any(==(ModflowGPU.HDRY), read_head(open_head_file(joinpath(out, "trans.ucn")), 12))
    end
end

test_model_selected("transport_high_order") && isfile(RUN_MF6) && @testset "Cells that dry and rewet against mf6: $scheme" for scheme in ("TVD", "UTVD")
    # From files: with the flow model in memory a flow of 1e-12 (0 in mf6) can become that of the second upstream cell of TVD.
    function make(dir)
        chmod(wetdry_transport(dir; scheme), 0o755; recursive = true)
        _run_mf6(dir)
        return _flow_from_files!(dir, "wd", "t.fmi")
    end
    _tm_against_mf6(make, "t"; limits = (:double => (1.0e-7, 1.0e-7), :single => (1.0e-4, 1.0e-3))) do p, r, dir, out
        @test any(l -> occursin("REACTIVATED", l), _wetting_lines(joinpath(out, "t.lst")))
    end
end

test_model_selected("transport_high_order") && @testset "Dry cells of a NEWTON model against mf6, UTVD" begin
    # With TVD mf6 does not converge. In `:single` the outer iterations end in a cycle of 5e-6 of the concentration (T9.23, `LIMITER_CYCLE`).
    function make(dir)
        _tm_dry_newton(dir, 14.8)
        _edit(s -> replace(s, "UPSTREAM" => "UTVD"), joinpath(dir, "t.adv"))
        return dir
    end
    _tm_against_mf6(make, "t"; limits = (:double => (1.0e-7, 1.0e-7), :single => (1.0e-5, 1.0e-4))) do p, r, dir, out
        # The higher floor holds only for a step in a cycle: here 1.4e-5 for one of 18 iterations, 2.5e-6 to 2.9e-6 for the others.
        steps = [x.outer for x in r.steps[2:2:end]]
        p.preset === :single && @test all(x -> x.dvclose < 4.0e-6, filter(x -> x.iterations <= 10, steps))
        return nothing
    end
end

# T9.23: the limiter stalls the outer iterations in some steps, in mf6 too, while every linear solve converges.
test_model_selected("transport_high_order") && isfile(RUN_MF6) && @testset "Time steps that do not converge, CONTINUE" begin
    mktempdir() do tmp
        dir = joinpath(tmp, "m")
        random_transport(dir; seed = 166, grid = :dis, scheme = "TVD", mst = reaction_mst(; seed = 166, decay = "FIRST_ORDER_DECAY"))
        _edit(s -> replace(s, "BEGIN options\n" => "BEGIN options\n  CONTINUE\n"; count = 1), joinpath(dir, "mfsim.nam"))
        _edit(s -> replace(s, "OUTER_MAXIMUM 500" => "OUTER_MAXIMUM 100", r"(OUTER_DVCLOSE) \S+" => s"\1 1.0e-4"), joinpath(dir, "trans.ims"))
        chmod(dir, 0o755; recursive = true)
        _run_mf6(dir)
        stalled = count("Solution 2 did not converge", read(joinpath(dir, "mfsim.lst"), String))
        for_each_precision(; presets = (:double, :single)) do p
            out = joinpath(tmp, String(p.preset))
            r = run_simulation(dir; backend = TEST_BACKEND, precision = p.preset, outdir = out)
            steps = [x.outer for x in r.steps[2:2:end]]
            failed = filter(x -> !x.converged, steps)
            dc = dependent_file_difference(joinpath(dir, "trans.ucn"), joinpath(out, "trans.ucn"); time_rtol = 1.0e-5)
            @info "steps that do not converge, :$(p.preset)" mf6 = stalled ours = length(failed) concentration = dc
            @test 1 < length(failed) == stalled
            @test all(x -> x.unsolved == 0, failed)
            # The first is repeated with everything, the others only with MF6's ILU0, and all steps start with the default.
            tries(x) = isnothing(x.failed) ? [x] : [tries(x.failed); x]
            @test [length(tries(x)) for x in failed] == [i == 1 ? 4 : 2 for i in eachindex(failed)]
            @test all(x -> x.preconditioner === :ilu0, failed)
            @test all(x -> first(tries(x)).first_preconditioner === :mc_ilu0, steps)
            @test dc < (p.preset === :double ? 1.0e-6 : 1.0e-4)
        end
        # Without CONTINUE the run stops there, and the message does not advise another linear solver.
        _edit(s -> replace(s, "  CONTINUE\n" => ""), joinpath(dir, "mfsim.nam"))
        message() = try
            run_simulation(dir; backend = TEST_BACKEND, precision = :double, outdir = joinpath(tmp, "stop"))
            ""
        catch e
            e isa ModflowGPU.ConvergenceError || rethrow()
            sprint(showerror, e)
        end
        stop = message()
        @test occursin("All linear solves converged", stop) && !occursin("amg", stop)
        # With too few iterations the linear solves do not converge.
        _edit(s -> replace(s, "OUTER_MAXIMUM 100" => "OUTER_MAXIMUM 2", r"INNER_MAXIMUM \S+" => "INNER_MAXIMUM 1"), joinpath(dir, "trans.ims"))
        stop = message()
        @test occursin("did not converge", stop) && !occursin("All linear solves converged", stop)
    end
end

test_model_selected("transport_high_order") && @testset "UTVD needs the vertices of a DISU grid" begin
    mktempdir() do dir
        _tm_dry_disu(dir)
        chmod(dir, 0o755; recursive = true)
        adv = only(filter(endswith(".adv"), readdir(dir; join = true)))
        for (scheme, message) in (("TVD", nothing), ("UTVD", "Cannot calculate unit vector components for DISU grid if VERTEX data are not specified"))
            write(adv, "BEGIN options\n  SCHEME $scheme\nEND options\n")
            e = try
                finalize_simulation(initialize(dir; backend = TEST_BACKEND, precision = :double, write_output = false))
                nothing
            catch e
                e
            end
            @test isnothing(message) ? isnothing(e) : e isa MF6InputError && occursin(message, e.msg)
        end
    end
end
