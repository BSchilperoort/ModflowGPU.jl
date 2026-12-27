# Linear solvers (T2.7): PCG and BiCGSTAB with Jacobi, IMS scaling and inner convergence
# tests, on TEST_BACKEND in every precision. Solutions are compared with `\` (Float64,
# dense) on random SPD and nonsymmetric M-matrices (random graphs and the Connectivity of
# a real grid), and the iteration counts and stopping decisions with a host Float64 port
# of MF6's ims_base_cg / ims_base_bcgs (on `A` itself, Jacobi in place of ILU).
using LinearAlgebra: LinearAlgebra, Diagonal, norm, dot
using Random: Random, MersenneTwister
using ModflowGPU: CsrStructure, KrylovSettings, KrylovSolver, KrylovResult, solve!, spmv!, ims_testcnvg, ims_epfact,
    ims_preconditioner, ims_defaults, ImsSpec, PicardSettings, device_dot, device_maxabs, device_argmaxabs, build_connectivity, accumulation_type

# --- matrices in MF6's CSR layout (diagonal first, then the sorted neighbours)

# CSR (ia, ja, isym) of an undirected graph given by its neighbour sets.
function _csr_from_neighbours(nbrs::Vector{Vector{Int}})
    n = length(nbrs)
    ia = Int32[1]
    ja = Int32[]
    for i in 1:n
        push!(ja, i)
        append!(ja, sort(nbrs[i]))
        push!(ia, length(ja) + 1)
    end
    pos = Dict((i, Int(ja[ii])) => ii for i in 1:n for ii in ia[i]:(ia[i + 1] - 1))
    isym = Int32[pos[(Int(ja[ii]), i)] for i in 1:n for ii in ia[i]:(ia[i + 1] - 1)]
    return ia, ja, isym
end

function _device_csr(ia, ja, isym; backend = TEST_BACKEND)
    n = length(ia) - 1
    d(x) = copyto!(KernelAbstractions.allocate(backend, Int32, length(x)), Int32.(x))
    return CsrStructure(Int32(n), Int32(length(ja)), d(ia), d(ja), d(zeros(Int32, length(ja))), d(isym), d(ia[1:n]), d(1:n))
end

function _random_graph(rng, n, degree)
    nbrs = [Int[] for _ in 1:n]
    for i in 2:n  # a path keeps it connected
        push!(nbrs[i], i - 1)
        push!(nbrs[i - 1], i)
    end
    for _ in 1:(n * degree ÷ 2)
        i, j = rand(rng, 1:n), rand(rng, 1:n)
        (i == j || j in nbrs[i]) && continue
        push!(nbrs[i], j)
        push!(nbrs[j], i)
    end
    return nbrs
end

# M-matrix values (positive diagonal, negative off-diagonal, diagonally dominant) on the
# CSR pattern: symmetric or not, rows scaled by `rowscale`, the whole matrix negated for
# MF6's sign convention (`negate`), and identity rows (constant heads, with the matching
# columns of the other rows zeroed as sln_ls does for CG) at `chd`.
function _mmatrix(rng, ia, ja, isym; symmetric = true, negate = false, chd = Int[], rowscale = nothing, shift = 0.05)
    n = length(ia) - 1
    a = zeros(length(ja))
    for i in 1:n, ii in (ia[i] + 1):(ia[i + 1] - 1)
        j = ja[ii]
        if !symmetric || j > i
            a[ii] = -(0.1 + rand(rng))
            symmetric && (a[isym[ii]] = a[ii])
        end
    end
    for i in 1:n
        rs = -sum(a[(ia[i] + 1):(ia[i + 1] - 1)])
        cs = -sum(a[isym[ii]] for ii in (ia[i] + 1):(ia[i + 1] - 1); init = 0.0)
        a[ia[i]] = max(rs, cs) + shift + rand(rng) * shift
    end
    if !isnothing(rowscale)
        # symmetric scaling keeps symmetry: a_ij·s_i·s_j
        for i in 1:n, ii in ia[i]:(ia[i + 1] - 1)
            a[ii] *= rowscale[i] * rowscale[ja[ii]]
        end
    end
    negate && (a .= -a)
    for i in chd
        for ii in ia[i]:(ia[i + 1] - 1)
            a[ii] = ii == ia[i] ? 1.0 : 0.0
            a[isym[ii]] = isym[ii] == ia[ja[ii]] ? a[isym[ii]] : 0.0
        end
    end
    return a
end

function _dense(ia, ja, a)
    n = length(ia) - 1
    A = zeros(n, n)
    for i in 1:n, ii in ia[i]:(ia[i + 1] - 1)
        A[i, ja[ii]] = a[ii]
    end
    return A
end

# Host Float64 port of ims_base_cg / ims_base_bcgs with ims_base_testcnvg, zero initial
# guess, Jacobi preconditioner on `A` itself (MF6's sign), no scaling. Returns (x, iters, icnvg).
function _mf6_reference(A, b, st::KrylovSettings; kstp = 1)
    n = length(b)
    dinv = [A[i, i] != 0 ? 1 / A[i, i] : 1.0 for i in 1:n]
    x = zeros(n)
    d = copy(b)
    l2norm0 = norm(d)
    itmax = l2norm0 == 0 ? 0 : st.maxiter
    icnvg = l2norm0 == 0 ? 1 : 0
    epfact = ims_epfact(st.icnvgopt, kstp)
    # MF6 adds SIGN(DPREC, d); ours is relative to the numerator (`_safe_div`, docs/dev/mf6_notes.md).
    sdiv(num, d) = num / (d + copysign(max(eps(Float64) * abs(num), floatmin(Float64)), d))
    close(a, b) = a == b || abs(a - b) <= 100 * eps() * max(abs(a), abs(b))
    iters = 0
    if st.method === :cg
        p = zeros(n)
        rho0 = 0.0
        for it in 1:itmax
            iters += 1
            z = dinv .* d
            rho = dot(d, z)
            p = it == 1 ? z : z .+ (rho / rho0) .* p
            q = A * p
            alpha = sdiv(rho, dot(p, q))
            tv = alpha .* p
            x .+= tv
            d .-= alpha .* q
            dvmax = maximum(abs, tv)
            rc = st.icnvgopt >= 2 ? norm(d) : maximum(abs, d)
            icnvg = ims_testcnvg(st.icnvgopt, iters, dvmax, rc, l2norm0, epfact, st.dvclose, st.rclose)
            rc == 0 && (icnvg = 1)
            icnvg != 0 && break
            close(rho, rho0) && break
            if st.north > 0 && mod(it + 1, st.north) == 0
                d = b .- A * x
            end
            rho == 0 && break
            rho0 = rho
        end
    else
        dhat = copy(d)
        p = zeros(n)
        v = zeros(n)
        rho0 = alpha0 = omega0 = 0.0
        for it in 1:itmax
            iters += 1
            rho = dot(dhat, d)
            p = it == 1 ? copy(d) : d .+ ((rho / rho0) * (alpha0 / omega0)) .* (p .- omega0 .* v)
            phat = dinv .* p
            v = A * phat
            alpha = sdiv(rho, dot(dhat, v))
            q = d .- alpha .* v
            qhat = dinv .* q
            t = A * qhat
            omega = sdiv(dot(t, q), dot(t, t))
            tv = alpha .* phat .+ omega .* qhat
            x .+= tv
            d = q .- omega .* t
            dvmax = maximum(abs, tv)
            rc = st.icnvgopt >= 2 ? norm(d) : maximum(abs, d)
            icnvg = ims_testcnvg(st.icnvgopt, iters, dvmax, rc, l2norm0, epfact, st.dvclose, st.rclose)
            rc == 0 && (icnvg = 1)
            icnvg != 0 && break
            (close(rho, rho0) || close(alpha, alpha0) || close(omega, omega0)) && break
            if st.north > 0 && mod(it + 1, st.north) == 0
                d = b .- A * x
            end
            rho * omega == 0 && break
            rho0, alpha0, omega0 = rho, alpha, omega
        end
    end
    return x, iters, icnvg < 0 ? 0 : icnvg
end

# Solve on TEST_BACKEND in precision p; returns (x on the host in Float64, result).
function _device_solve(p, csr, a, b, st)
    amat = to_test_device(p.T.(a))
    res = to_test_device(p.T.(b))
    δ = to_test_device(zeros(p.T, length(b)))
    solver = KrylovSolver(TEST_BACKEND, csr, st; Ts = p.Ts, Tp = p.Tp)
    result = solve!(δ, solver, amat, res)
    return Float64.(Array(δ)), result
end

# max |x − y| / max |y|, in the variables `w .* x` (for badly scaled matrices w = √|a_nn|,
# the variables the scaled solver iterates on; `\` itself is only accurate to about
# cond(A)·eps in the unscaled ones).
_relerr(x, y; w = 1) = maximum(abs, w .* (x .- y)) / maximum(abs, w .* y)

# Tight settings: converge on a residual far below the solution accuracy of `T`.
_tight(T, method; kw...) = KrylovSettings(;
    method, maxiter = 2000, dvclose = T == Float64 ? 1.0e-14 : 1.0e-7, rclose = T == Float64 ? 1.0e-13 : 1.0e-6, kw...,
)

@testset "krylov" begin
    @testset "IMS inner convergence test (ims_base_testcnvg)" begin
        # option 0: both criteria
        @test ims_testcnvg(0, 3, 1.0e-4, 0.05, 1.0, 1.0, 1.0e-3, 0.1) == 1
        @test ims_testcnvg(0, 3, -1.0e-4, -0.05, 1.0, 1.0, 1.0e-3, 0.1) == 1
        @test ims_testcnvg(0, 3, 1.0e-2, 0.05, 1.0, 1.0, 1.0e-3, 0.1) == 0
        @test ims_testcnvg(0, 3, 1.0e-4, 0.5, 1.0, 1.0, 1.0e-3, 0.1) == 0
        # option 1 (STRICT): converged only in the first iteration
        @test ims_testcnvg(1, 1, 1.0e-4, 0.05, 1.0, 1.0, 1.0e-3, 0.1) == 1
        @test ims_testcnvg(1, 2, 1.0e-4, 0.05, 1.0, 1.0, 1.0e-3, 0.1) == -1
        @test ims_testcnvg(1, 2, 1.0e-2, 0.05, 1.0, 1.0, 1.0e-3, 0.1) == 0
        # option 2 (L2NORM_RCLOSE): either criterion, or the epfact reduction
        @test ims_testcnvg(2, 5, 1.0e-2, 0.05, 1.0, 0.01, 1.0e-3, 0.1) == 1
        @test ims_testcnvg(2, 5, 1.0e-4, 5.0, 1000.0, 0.01, 1.0e-3, 0.1) == 1
        @test ims_testcnvg(2, 5, 1.0e-2, 5.0, 1000.0, 0.01, 1.0e-3, 0.1) == -1
        @test ims_testcnvg(2, 5, 1.0e-2, 50.0, 1000.0, 0.01, 1.0e-3, 0.1) == 0
        # option 3 (RELATIVE_RCLOSE): dvclose converges, rclose relative stops
        @test ims_testcnvg(3, 5, 1.0e-4, 50.0, 1000.0, 1.0, 1.0e-3, 1.0e-3) == 1
        @test ims_testcnvg(3, 5, 1.0e-2, 0.5, 1000.0, 1.0, 1.0e-3, 1.0e-3) == -1
        @test ims_testcnvg(3, 5, 1.0e-2, 5.0, 1000.0, 1.0, 1.0e-3, 1.0e-3) == 0
        # option 4 (L2NORM_RELATIVE_RCLOSE)
        @test ims_testcnvg(4, 5, 1.0e-4, 0.05, 1000.0, 1.0e-4, 1.0e-3, 0.1) == 1
        @test ims_testcnvg(4, 5, 1.0e-2, 0.05, 1000.0, 1.0e-4, 1.0e-3, 0.1) == -1
        @test ims_testcnvg(4, 5, 1.0e-2, 0.5, 1000.0, 1.0e-4, 1.0e-3, 0.1) == 0
        @test ims_epfact(2, 1) == Float64(0.01f0) && ims_epfact(2, 3) == Float64(0.1f0) && ims_epfact(4, 1) == 1.0e-4 && ims_epfact(0, 1) == 1.0
    end

    @testset "IMS option mapping" begin
        @test ims_preconditioner(0, 0.0) === :ilu0
        @test ims_preconditioner(0, 0.97) === :milu0
        @test ims_preconditioner(5, 0.0) === :ilut
        @test ims_preconditioner(5, 0.5) === :milut
        for (cx, method, pc, north) in ((:simple, :cg, "ILU0", 0), (:moderate, :bicgstab, "MILU0", 0), (:complex, :bicgstab, "ILUT", 2))
            ims = ims_defaults(cx)
            # mc_ilu0 is ILU0 in red–black order; MILU0 / ILUT from COMPLEXITY only: a message
            st = @test_logs (:info, Regex("preconditioner $pc is replaced by mc_ilu0")) KrylovSettings(ims)
            @test st.preconditioner === ModflowGPU.DEFAULT_PRECONDITIONER === :mc_ilu0
            @test (@test_logs (:info, Regex("$pc replaced by the ModflowGPU preconditioner jacobi")) KrylovSettings(ims; preconditioner = :jacobi)).preconditioner === :jacobi
            @test st.method === method && st.north == north && st.maxiter == ims.inner_maximum
            @test st.dvclose == ims.inner_dvclose && st.rclose == ims.inner_rclose && st.icnvgopt == 0
        end
        # Fill levels or relaxation given explicitly: they are lost, a warning.
        for (given, pc) in (("PRECONDITIONER_LEVELS", "ILUT"), ("RELAXATION_FACTOR", "MILU0"))
            ims = ImsSpec(; preconditioner_levels = pc == "ILUT" ? 5 : 0, relaxation_factor = pc == "ILUT" ? 0.0 : 0.97, given = [given])
            @test_logs (:warn, Regex("preconditioner $pc is replaced by mc_ilu0")) KrylovSettings(ims)
        end
        # ILUT of COMPLEXITY COMPLEX with RELAXATION_FACTOR 0 given (ModflowCoupling): a message.
        ims = ImsSpec(; complexity = :complex, preconditioner_levels = 5, relaxation_factor = 0.0, given = ["COMPLEXITY", "RELAXATION_FACTOR"])
        @test_logs (:info, r"ILUT is replaced by mc_ilu0") KrylovSettings(ims)
        # Logged once per session (maxlog = 1), but per message (T5.4): another
        # preconditioner, or the replacement of another model's preconditioner by an
        # explicit one, is still logged once.
        logger = Test.TestLogger(; respect_maxlog = true)
        Base.CoreLogging.with_logger(logger) do
            for _ in 1:3
                KrylovSettings(ImsSpec(; preconditioner_levels = 5, given = ["PRECONDITIONER_LEVELS"]))
                PicardSettings(ImsSpec(; backtracking_number = 5), Float64)
            end
            for _ in 1:2
                KrylovSettings(ImsSpec(; relaxation_factor = 0.97, given = ["RELAXATION_FACTOR"]))
                KrylovSettings(ImsSpec(; preconditioner_levels = 5, given = ["PRECONDITIONER_LEVELS"]); preconditioner = :amg)
                KrylovSettings(ImsSpec(; preconditioner_levels = 5, given = ["PRECONDITIONER_LEVELS"]); preconditioner = :jacobi)
            end
        end
        @test count(r -> occursin("ILUT is replaced", r.message), logger.logs) == 1
        @test count(r -> occursin("MILU0 is replaced", r.message), logger.logs) == 1
        @test count(r -> occursin("ModflowGPU preconditioner amg", r.message), logger.logs) == 1
        @test count(r -> occursin("ModflowGPU preconditioner jacobi", r.message), logger.logs) == 1
        # Backtracking is implemented since T6.2a: no warning.
        @test !any(r -> occursin("backtracking", r.message), logger.logs)
        ims = ImsSpec(; rclose_option = :l2norm_relative, scaling_method = :diagonal, reordering_method = :rcm)
        st = @test_logs (:info,) (:info, r"REORDERING_METHOD RCM") KrylovSettings(ims)
        @test st.icnvgopt == 4 && st.scaling === :diagonal
        @test_throws ArgumentError KrylovSettings(; method = :gmres)
        @test_throws ArgumentError KrylovSettings(; rclose = 0.0)
        @test KrylovSettings(; rclose = 0.0, rclose_option = :relative).rclose == 0.0
    end

    @testset "device reductions" begin
        rng = MersenneTwister(1)
        for_each_precision(; presets = SOLVER_TEST_PRESETS) do p
            for n in (1, 255, 256, 257, 70_001)
                x = rand(rng, p.Ts, n) .- p.Ts(0.5)
                y = rand(rng, p.Ts, n)
                dx, dy = to_test_device(x), to_test_device(y)
                ref = sum(Float64.(x) .* Float64.(y))
                tol = accumulation_type(TEST_BACKEND, p.Ts) == Float64 ? 1.0e-13 : 1.0e-5
                @test abs(device_dot(dx, dy) - ref) <= tol * sum(abs.(Float64.(x) .* y))
                @test device_maxabs(dx) == Float64(maximum(abs, x))
                # argmax (sln_get_dxmax): first index of largest magnitude, signed value.
                v, loc = device_argmaxabs(dx)
                @test loc == argmax(abs.(x)) && v == Float64(x[loc])
            end
            # Ties: the first index wins, also across work groups and with opposite signs;
            # all zero gives index 0 (MF6's nb = 0).
            n = 70_001
            for (i1, i2) in ((70_000, 3), (300, 299), (5, 69_000), (513, 257))
                x = zeros(p.Ts, n)
                x[i1] = p.Ts(-2)
                x[i2] = p.Ts(2)
                x[i2 + 1] = p.Ts(1)
                v, loc = device_argmaxabs(to_test_device(x))
                @test loc == min(i1, i2) && v == Float64(x[min(i1, i2)])
            end
            @test device_argmaxabs(to_test_device(zeros(p.Ts, n))) == (0.0, 0)
            x = zeros(p.Ts, n)
            x[400] = p.Ts(NaN)
            @test isnan(device_argmaxabs(to_test_device(x))[1])
        end
    end

    @testset "spmv!" begin
        rng = MersenneTwister(2)
        ia, ja, isym = _csr_from_neighbours(_random_graph(rng, 300, 4))
        csr = _device_csr(ia, ja, isym)
        a = _mmatrix(rng, ia, ja, isym; symmetric = false)
        x = rand(rng, 300)
        for_each_precision(; presets = SOLVER_TEST_PRESETS) do p
            y = to_test_device(zeros(p.T, 300))
            spmv!(y, to_test_device(p.T.(a)), csr, to_test_device(p.T.(x)))
            @test _relerr(Float64.(Array(y)), _dense(ia, ja, a) * x) < (p.T == Float64 ? 1.0e-14 : 1.0e-6)
        end
    end

    @testset "random M-matrices vs \\" begin
        rng = MersenneTwister(3)
        n = 500
        ia, ja, isym = _csr_from_neighbours(_random_graph(rng, n, 6))
        csr = _device_csr(ia, ja, isym)
        rowscale = exp.(randn(rng, n))  # rows over ~±1.5 orders of magnitude
        cases = [
            ("SPD, CG", :cg, (; symmetric = true), :none),
            ("SPD, MF6 sign (CG on -A)", :cg, (; symmetric = true, negate = true), :none),
            ("SPD badly scaled, CG, DIAGONAL", :cg, (; symmetric = true, negate = true, rowscale), :diagonal),
            ("nonsymmetric, BiCGSTAB", :bicgstab, (; symmetric = false), :none),
            ("nonsymmetric, MF6 sign, BiCGSTAB", :bicgstab, (; symmetric = false, negate = true), :none),
            ("nonsymmetric badly scaled, BiCGSTAB, DIAGONAL", :bicgstab, (; symmetric = false, negate = true, rowscale), :diagonal),
            ("nonsymmetric badly scaled, BiCGSTAB, L2NORM", :bicgstab, (; symmetric = false, negate = true, rowscale), :l2norm),
            ("SPD, BiCGSTAB", :bicgstab, (; symmetric = true, negate = true), :none),
        ]
        for (name, method, mkw, scaling) in cases
            @testset "$name" begin
                a = _mmatrix(MersenneTwister(hash(name)), ia, ja, isym; mkw...)
                A = _dense(ia, ja, a)
                xref = randn(rng, n)
                b = A * xref
                xs = A \ b
                w = haskey(mkw, :rowscale) ? sqrt.(abs.([A[i, i] for i in 1:n])) : 1
                for_each_precision(; presets = SOLVER_TEST_PRESETS) do p
                    # RELATIVE_RCLOSE: stop when ‖r‖₂ <= rclose·‖r₀‖₂ (scaled units).
                    st = KrylovSettings(;
                        method, maxiter = 2000, dvclose = 0.0, rclose_option = :relative, scaling,
                        rclose = p.Ts == Float64 ? 1.0e-11 : 1.0e-6,
                    )
                    x, r = _device_solve(p, csr, a, b, st)
                    @test r.iterations > 1
                    @test _relerr(x, xs; w) < (p.Ts == Float64 ? 1.0e-10 : 1.0e-4)
                    # With L2NORM scaling MF6's BiCGSTAB compares the unscaled L2 norm with
                    # the scaled L2NORM0, so the relative criterion is not reached here.
                    p.Ts == Float64 && scaling !== :l2norm && @test r.status === :criterion
                end
            end
        end
    end

    @testset "grid Connectivity with constant heads" begin
        conn = build_connectivity(_synthetic_coupling_dis())
        csr = CsrStructure(TEST_BACKEND, conn)
        ia, ja, isym = Int.(conn.ia), Int.(conn.ja), Int.(conn.isym)
        n = Int(conn.nodes)
        rng = MersenneTwister(4)
        chd = [1, 7, n ÷ 2, n]
        for (method, symmetric) in ((:cg, true), (:bicgstab, true), (:bicgstab, false))
            a = _mmatrix(rng, ia, ja, isym; symmetric, negate = true, chd, shift = 1.0e-3)
            A = _dense(ia, ja, a)
            b = A * randn(rng, n)
            b[chd] .= 0  # the correction residual of a constant-head row
            xs = A \ b
            for_each_precision(; presets = SOLVER_TEST_PRESETS) do p
                st = _tight(p.Ts, method; rclose = (p.Ts == Float64 ? 1.0e-13 : 1.0e-6) * maximum(abs, b))
                x, r = _device_solve(p, csr, a, b, st)
                @test _relerr(x, xs) < (p.Ts == Float64 ? 1.0e-10 : 1.0e-4)
                @test all(==(0), x[chd])
            end
        end
    end

    @testset "MF6 semantics: iteration counts and stopping" begin
        rng = MersenneTwister(5)
        n = 400
        ia, ja, isym = _csr_from_neighbours(_random_graph(rng, n, 4))
        csr = _device_csr(ia, ja, isym)
        asym = _mmatrix(rng, ia, ja, isym; symmetric = true, negate = true, shift = 0.01)
        anon = _mmatrix(rng, ia, ja, isym; symmetric = false, negate = true, shift = 0.01)
        b = randn(rng, n)
        configs = [
            (; rclose_option = :infinity_norm, dvclose = 1.0e-6, rclose = 1.0e-5),
            (; rclose_option = :infinity_norm, dvclose = 1.0e-6, rclose = 1.0e-5, maxiter = 7),
            (; rclose_option = :strict, dvclose = 1.0e-6, rclose = 1.0e-5),
            (; rclose_option = :l2norm, dvclose = 1.0e-9, rclose = 1.0e-6),
            (; rclose_option = :relative, dvclose = 1.0e-9, rclose = 1.0e-4),
            (; rclose_option = :l2norm_relative, dvclose = 1.0e-7, rclose = 1.0e-6),
            (; rclose_option = :infinity_norm, dvclose = 1.0e-8, rclose = 1.0e-7, north = 3),
        ]
        for method in (:cg, :bicgstab), cfg in configs
            a = method === :cg ? asym : anon
            A = _dense(ia, ja, a)
            st = KrylovSettings(; method, maxiter = get(cfg, :maxiter, 500), cfg...)
            xr, itr, icr = _mf6_reference(A, b, st)
            for_each_precision(; presets = SOLVER_TEST_PRESETS) do p
                x, r = _device_solve(p, csr, a, b, st)
                if p.Ts == Float64
                    @test r.iterations == itr
                    @test r.converged == (icr == 1)
                    # the host port has a Float64 minv; :mixed rounds it to Float32
                    @test _relerr(x, xr) < (p.Tp == Float64 ? 1.0e-10 : 1.0e-6)
                end
                # The status agrees with ims_base_testcnvg on the reported norms.
                rc = st.icnvgopt >= 2 ? r.l2norm : r.rmax
                icnvg = ims_testcnvg(st.icnvgopt, r.iterations, r.dvmax, rc, r.l2norm0, 1.0 * ims_epfact(st.icnvgopt, 1), st.dvclose, st.rclose)
                r.status === :converged && @test icnvg == 1
                r.status === :criterion && @test icnvg == -1
                r.status === :maxiter && @test icnvg == 0 && r.iterations == st.maxiter
                cfg.rclose_option === :strict && @test !r.converged && r.status === :criterion
                cfg.rclose_option === :relative && @test r.status === :criterion && r.l2norm <= 1.0e-4 * r.l2norm0
                get(cfg, :maxiter, 0) == 7 && @test r.iterations == 7 && r.status === :maxiter
            end
        end
        # T9.21, `InnerGoal`: a solve goes on after the closures, to those of the goal, and has converged without it.
        for method in (:cg, :bicgstab), preconditioner in (:jacobi, :mc_ilu0)
            a = method === :cg ? asym : anon
            for_each_precision(; presets = SOLVER_TEST_PRESETS) do p
                loose = (; method, preconditioner, maxiter = 500, dvclose = 1.0e-2, rclose = 1.0e-1)
                _, r = _device_solve(p, csr, a, b, KrylovSettings(; loose...))
                _, g = _device_solve(p, csr, a, b, KrylovSettings(; loose..., goal = ModflowGPU.InnerGoal(0.05)))
                _, t = _device_solve(p, csr, a, b, KrylovSettings(; loose..., dvclose = 5.0e-4, rclose = 5.0e-3))
                @test g == t && g.status === :converged && g.iterations > r.iterations
                # A floor of the change, and a reduction of the residual only.
                _, f = _device_solve(p, csr, a, b, KrylovSettings(; loose..., goal = ModflowGPU.InnerGoal(0.05, Inf, 1.0)))
                @test f.dvmax <= 1.0e-2 && f.rmax <= 5.0e-3 && f.iterations <= g.iterations
                _, q = _device_solve(p, csr, a, b, KrylovSettings(; loose..., goal = ModflowGPU.InnerGoal(0.99, 1.0e-5)))
                @test q.status === :converged && q.l2norm <= 1.0e-5 * q.l2norm0 && q.iterations > r.iterations
                # Out of iterations between the closures and the goal.
                _, m = _device_solve(p, csr, a, b, KrylovSettings(; loose..., maxiter = r.iterations, goal = ModflowGPU.InnerGoal(0.05)))
                @test m.converged && m.status === :accepted && m.iterations == r.iterations
                _, m = _device_solve(p, csr, a, b, KrylovSettings(; loose..., maxiter = r.iterations - 1, goal = ModflowGPU.InnerGoal(0.05)))
                @test !m.converged && m.status === :maxiter
            end
        end
        # T9.25: a solve that gets worse after it met the closures, on the way to a goal out of reach, returns the iterate that met them.
        ia1, ja1, isym1 = _csr_from_neighbours([filter(j -> 1 <= j <= 200, [i - 1, i + 1]) for i in 1:200])
        csr1 = _device_csr(ia1, ja1, isym1)
        a1 = [ii == ia1[i] ? 1.0 : ja1[ii] < i ? -0.99 : -0.005 for i in 1:200 for ii in ia1[i]:(ia1[i + 1] - 1)]
        b1 = [sin(3.0 * i) for i in 1:200]
        A1 = _dense(ia1, ja1, a1)
        for_each_precision(; presets = SOLVER_TEST_PRESETS) do p
            worse = 0
            for maxiter in 1:30
                closures = (; method = :bicgstab, preconditioner = :jacobi, maxiter, dvclose = 1.0e3)
                x0, _ = _device_solve(p, csr1, a1, b1, KrylovSettings(; closures..., rclose = 1.0e-30))
                x, r = _device_solve(p, csr1, a1, b1, KrylovSettings(; closures..., rclose = 0.01, goal = ModflowGPU.InnerGoal(1.0e-12)))
                r.status === :accepted || continue
                # Float32 vectors: the best iterate, or one up to 100 times worse (T9.17).
                @test r.converged && norm(b1 - A1 * x, Inf) <= (p.Ts == Float64 ? 0.01001 : 1.0)
                worse += norm(b1 - A1 * x0, Inf) > 10
            end
            @test worse > 0
        end
        # T9.25: also with a preconditioner that the user chose, but not with a direct solve.
        ims = only(only(ModflowGPU.load_simulation(joinpath(@__DIR__, "..", "models", "coupling_rde")).solution_groups).solutions)
        @test KrylovSettings(ims).goal == ModflowGPU.REPLACED_ILU0_GOAL
        @test KrylovSettings(ims; preconditioner = :mc_ilu0).goal == KrylovSettings(ims; preconditioner = :ilu0).goal == ModflowGPU.REPLACED_ILU0_GOAL
        @test KrylovSettings(ims; preconditioner = :tridiagonal).goal == ModflowGPU.InnerGoal()

        # GPU backend vs the CPU backend (PLAN.md section 4): same iterations, δ within
        # 1e-10 relative (:double) or 1e-4 (:single).
        if !(TEST_BACKEND isa CPU)
            for method in (:cg, :bicgstab)
                a = method === :cg ? asym : anon
                st = KrylovSettings(; method, maxiter = 200, dvclose = 1.0e-9, rclose = 1.0e-8)
                for_each_precision(; presets = SOLVER_TEST_PRESETS) do p
                    x, r = _device_solve(p, csr, a, b, st)
                    cpu = KrylovSolver(CPU(), _device_csr(ia, ja, isym; backend = CPU()), st; Ts = p.Ts, Tp = p.Tp)
                    δ = zeros(p.T, n)
                    rc = solve!(δ, cpu, p.T.(a), p.T.(b))
                    @test _relerr(x, Float64.(δ)) < (p.Ts == Float64 ? 1.0e-10 : 1.0e-4)
                    p.Ts == Float64 && @test r.iterations == rc.iterations
                end
            end
        end
        # T9.17: residual tolerances per row. Zero tolerances change nothing; with a tolerance for a few rows the
        # others still meet INNER_RCLOSE; with all rows within theirs an L2 norm counts as met.
        for method in (:cg, :bicgstab), scaling in (:none, :diagonal), option in (:infinity_norm, :l2norm)
            a = method === :cg ? asym : anon
            A = _dense(ia, ja, a)
            st = KrylovSettings(; method, scaling, maxiter = 500, dvclose = option === :l2norm ? 0.0 : 1.0e3, rclose = 1.0e-3, rclose_option = option)
            for_each_precision(; presets = SOLVER_TEST_PRESETS) do p
                s = KrylovSolver(TEST_BACKEND, csr, st; Ts = p.Ts, Tp = p.Tp)
                d(v) = to_test_device(p.T.(v))
                function run_tol(tol)
                    δ = d(zeros(n))
                    r = solve!(δ, s, d(a), d(b); tol = isnothing(tol) ? nothing : d(tol))
                    return Float64.(Array(δ)), r, r.status in (:converged, :criterion)
                end
                x0, r0, met0 = run_tol(nothing)
                x1, r1, _ = run_tol(zeros(n))
                @test x1 == x0 && r1 == r0 && met0
                loose = [i % 7 == 0 ? 0.05 : 0.0 for i in 1:n]
                x2, r2, met2 = run_tol(loose)
                @test met2 && r2.iterations <= r0.iterations
                w = method === :cg && scaling === :diagonal ? 1 ./ sqrt.(abs.(LinearAlgebra.diag(A))) : ones(n)  # CG tests the scaled residual
                option === :infinity_norm && @test all(w .* abs.(b .- A * x2) .<= max.(w .* loose, 1.0e-3) .* 1.01)
                x3, r3, met3 = run_tol(fill(0.05, n))
                @test met3 && r3.iterations <= r0.iterations && r3.rmax == 0
                option === :infinity_norm && @test r3.iterations < r0.iterations
                @test maximum(abs, b .- A * x3) <= 0.05 * 1.01 && r3.l2norm > 1.0e-3
            end
        end
        # T9.18: a residual in Float32 may stay above INNER_RCLOSE by the rounding of the first one. With diagonals far
        # below 1 the first residual of the scaled rows, 1e4 times as large here, loosened that limit.
        small = 1.0e-8 .* anon
        for scaling in (:none, :diagonal, :l2norm)
            st = KrylovSettings(; method = :bicgstab, scaling, maxiter = 500, dvclose = 1.0e30, rclose = 1.0e-30)
            s = KrylovSolver(TEST_BACKEND, csr, st; Ts = Float32)
            r = solve!(to_test_device(zeros(Float32, n)), s, to_test_device(Float32.(small)), to_test_device(Float32.(1.0e-8 .* b)); tol = to_test_device(zeros(Float32, n)))
            @test r.converged && r.rmax <= 1.01 * eps(Float32) * 1.0e-8 * norm(b)
        end
        # zero right-hand side: no iterations, converged
        for_each_precision(; presets = SOLVER_TEST_PRESETS) do p
            x, r = _device_solve(p, csr, asym, zeros(n), KrylovSettings())
            @test r.iterations == 0 && r.converged && all(==(0), x)
        end
    end
end
