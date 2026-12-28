# Preconditioner interface of the Krylov solvers (src/solver/krylov.jl; PLAN.md section
# 3.5, T4.2/T4.3).
#
# A preconditioner works on the operator the Krylov solver iterates on, the scaled (and for
# CG sign-adjusted) matrix `Â = R·A·C` with `R = diag(rowfac)` and `C = diag(colfac)` (see
# the header of src/solver/krylov.jl). Two generic functions:
#
# - `precond_setup!(P, solver, amat)`: once per `solve!` (once per outer iteration), after
#   the row and column factors are set up, from the assembled matrix `amat` (MF6 layout,
#   engine precision `T`);
# - `precond_apply!(z, P, r)`: `z = M⁻¹·r` for whole device vectors in `Ts`, the
#   preconditioner's own data in `Tp`. For CG, `M⁻¹` must be symmetric positive definite.
#
# `JacobiPreconditioner` is the default: CG and BiCGSTAB fuse its application into their
# update kernels (`_precond` in krylov.jl) and only call `precond_setup!` for it; any other
# preconditioner is applied with `precond_apply!` (non-fused kernels). Selection:
# `KrylovSettings(; preconditioner, precond_options)`, from `run_simulation` / `initialize`
# (`preconditioner = :jacobi`, `:chebyshev`, `:mc_sgs`, `:mc_ilu0`, `:ilu0`, `:amg`), built by
# `build_preconditioner` with `precond_options` as the keywords of its constructor.
#
# Optional hooks (defaults below): `_precond_apply_dot!` (fuse `r·z` into the last kernel
# of the application), `_precond_record!` and `_precond_retry!` (after each solve; AMG's
# hierarchy reuse and rebuild).

"""
    AbstractPreconditioner

Supertype of the preconditioners of `KrylovSolver` (src/solver/precond/precond.jl). Methods:
`precond_setup!(P, solver, amat)` and `precond_apply!(z, P, r)`.
"""
abstract type AbstractPreconditioner end

"""
    PRECONDITIONERS

The preconditioners `KrylovSettings(; preconditioner)` accepts: `:jacobi` (default, fused
into the Krylov kernels), `:chebyshev` (Jacobi-preconditioned Chebyshev polynomial,
src/solver/precond/chebyshev.jl), `:mc_sgs` and `:mc_ilu0` (multicolour symmetric
Gauss–Seidel and ILU0, src/solver/precond/multicolor.jl), `:ilu0` (T9.20: MF6's ILU0, in natural
order, in `Ts`; far fewer iterations on long or thin grids, but many short kernels), `:amg` (smoothed-aggregation
algebraic multigrid, src/solver/precond/amg.jl).
"""
const PRECONDITIONERS = (:jacobi, :chebyshev, :mc_sgs, :mc_ilu0, :ilu0, :amg)

"""
    DEFAULT_PRECONDITIONER

What `preconditioner = :auto` (the default of `run_simulation`, `initialize` and
`KrylovSettings(ims)`) selects: `:mc_ilu0`, the fastest preconditioner in the T4.4
benchmark on every model, precision and backend (steady state and transient steps;
docs/dev/precision.md). T9.21: another preconditioner takes over when its inner solves need too many iterations (`takeover`, `AUTO_ITERATIONS`; the whole
path: docs/dev/precision.md, "The decision path of `:auto`").
"""
const DEFAULT_PRECONDITIONER = :mc_ilu0

"""
    resolve_preconditioner(kind::Symbol) -> Symbol

`kind`, or [`DEFAULT_PRECONDITIONER`](@ref) for `:auto`.
"""
resolve_preconditioner(kind::Symbol) = kind === :auto ? DEFAULT_PRECONDITIONER : kind

"""
    InnerGoal(factor = 1.0, reduction = Inf, dvmin = 0.0)

How far an inner solve goes on after it has met INNER_DVCLOSE and INNER_RCLOSE (T9.21): until it meets `factor` times both closures and
the relative criteria of the RCLOSE options, and the L2 norm of the residual is at most `reduction` times the first one. INNER_DVCLOSE is not lowered below
`dvmin`, what the precision can resolve. The tests of IMS measure the change in one iteration. With a preconditioner that converges more
slowly than MF6's ILU0 the same change leaves a larger error, so the same closures give less accurate results
(docs/dev/precision.md). Whether a solve has *converged* is still decided by the closures of IMS: a solve that meets
those but not its goal within INNER_MAXIMUM has converged. The defaults are MF6's test.
"""
struct InnerGoal{T <: AbstractFloat}
    factor::T
    reduction::T
    dvmin::T
end
InnerGoal(factor = 1.0, reduction = Inf, dvmin = 0.0) = InnerGoal{Float64}(factor, reduction, dvmin)
_convert_goal(::Type{T}, g::InnerGoal) where {T} = InnerGoal{T}(g.factor, g.reduction, g.dvmin)

"""
    REPLACED_ILU0_GOAL

The `InnerGoal` with which our preconditioners replace those of MF6 (T9.21): 0.05 times the closures and a fiftieth of the first residual. The closures
alone let a solve stop after one iteration that changes little; MF6's ILU0 often nearly solves the system in it. T9.22: a tenth of the first residual (before) was not enough
with loose closures: heads and concentrations were up to 70 times MF6's own error off (docs/dev/precision.md).
"""
const REPLACED_ILU0_GOAL = InnerGoal(0.05, 0.02)

"""
    USEFUL_REDUCTION

A solve that ended before its `InnerGoal` with the closures of IMS met has done something when its residual is at most this times the first one, or meets the goal's `reduction` if that is larger.
"""
const USEFUL_REDUCTION = 0.1

"""
    inner_goal(kind::Symbol) -> InnerGoal

The `InnerGoal` of the inner solves with preconditioner `kind`: `REPLACED_ILU0_GOAL`, and MF6's test for the direct solve (`:tridiagonal`). T9.25: also for one that the user
chose and for MF6's own ILU0 (`:ilu0`); with the closures of IMS alone heads were up to 6 km off without a message.
"""
inner_goal(kind::Symbol) = kind === :tridiagonal ? InnerGoal() : REPLACED_ILU0_GOAL

"""
    AUTO_ITERATIONS

With `preconditioner = :auto` a flow solve that has not reached its goal after this many inner iterations (or INNER_MAXIMUM, if smaller) is
done with `:amg` instead, and back when that takes as many (T9.21; `takeover`, `_switch_iterations`). Seven iterations of AMG, about one solve, take as long as 40 to 80 of `:mc_ilu0` on 1 million cells.
"""
const AUTO_ITERATIONS = 100

"""
    auto_preconditioner(m::NumericalModel) -> Symbol

What `:auto` stands for in the solution of `m`: `:tridiagonal` (T9.18; src/solver/precond/tridiagonal.jl) on a grid of
chains: MF6's ILU0 is an exact solve there and a multicolour one is slow. Else `:auto`.
"""
auto_preconditioner(m) = :auto

"""
    precond_setup!(P::AbstractPreconditioner, solver::KrylovSolver, amat) -> P

Set up `P` from the assembled matrix `amat` and the row and column factors of `solver`
(called by `solve!` once per call, i.e. once per outer iteration).
"""
function precond_setup! end

"""
    precond_apply!(z, P::AbstractPreconditioner, r) -> z

`z = M⁻¹·r` on the device (vectors in the Krylov precision `Ts`).
"""
function precond_apply! end

# `precond_setup!` with what `solve!` knows of the matrix (T4.7): `diag` (contiguous diagonal
# of `amat` or `nothing`) and `offdiag_id` (> 0: the off-diagonal entries are those of the
# last call with the same id; see `solve!`). Preconditioners that can use them add methods.
_precond_setup!(P::AbstractPreconditioner, solver, amat, diag, offdiag_id) = precond_setup!(P, solver, amat)

# `z = M⁻¹·r`, and `r·z` (Float64 where the backend has it) when the preconditioner fuses
# it into its last kernel (with `reducer`), else `nothing` (the solver then reduces).
# z = M⁻¹·r, and when the preconditioner fuses it, r·z into `reducer` (stage 1 and the
# finalisation with `post`, `sa`, `ss`; not synchronised): returns whether it did.
_precond_apply_dot!(z, P::AbstractPreconditioner, r, reducer, post, sa, ss) = (precond_apply!(z, P, r); false)

# Called after each linear solve with its `KrylovResult` (e.g. AMG's rebuild decision).
_precond_record!(P::AbstractPreconditioner, result) = nothing

# Whether a failed solve should be repeated after `precond_setup!` again (AMG with a
# hierarchy from an earlier matrix); the method prepares the rebuild.
_precond_retry!(P::AbstractPreconditioner) = false

"""
    JacobiPreconditioner(minv)

Jacobi (`ims_base_pcjac`): `minv` is the inverse diagonal of the scaled operator, in `Tp`.
Its vector is the `minv` of the `KrylovSolver`, which the fused CG and BiCGSTAB kernels
read directly.
"""
struct JacobiPreconditioner{VP <: AbstractVector} <: AbstractPreconditioner
    minv::VP
end

Adapt.@adapt_structure JacobiPreconditioner

function precond_setup!(P::JacobiPreconditioner, solver, amat)
    csr = solver.csr
    _map!(get_backend(P.minv), _setup_jacobi, Int(csr.nodes), P.minv, solver.rowfac, solver.colfac, amat, csr.ia)
    return P
end

@inline function _jacobi_apply(n, z, minv, r)
    @inbounds z[n] = _precond(minv, r[n], n)
    return nothing
end

function precond_apply!(z, P::JacobiPreconditioner, r)
    _map!(get_backend(z), _jacobi_apply, length(z), z, P.minv, r)
    return z
end

# Scaled operator values in Tp: vals[ii] = rowfac_n · a_nm · colfac_m for the entries of
# row n (shared by Chebyshev and the multicolour preconditioners; `dst` = position of the
# row's first entry in `vals`).
@inline function _scaled_row!(vals, dst, n, amat, ia, ja, rowfac, colfac)
    Tp = eltype(vals)
    Ts = eltype(rowfac)
    @inbounds begin
        rf = rowfac[n]
        i0 = ia[n]
        for ii in i0:(ia[n + 1] - Int32(1))
            vals[dst + (ii - i0)] = Tp(rf * Ts(amat[ii]) * colfac[ja[ii]])
        end
    end
    return nothing
end

"""
    build_preconditioner(kind, backend, csr, minv; Ts, Tp, colors = nothing, options...)
        -> AbstractPreconditioner

The preconditioner `kind` (one of `PRECONDITIONERS`) for the CSR structure `csr` on
`backend`; `minv` is the solver's Jacobi vector, `colors` an optional host colouring (one
colour per node, `1:ncolors`) for the multicolour preconditioners (otherwise greedy).
`options` (`precond_options` of `KrylovSettings`) are the keywords of its constructor:
none for `:jacobi`; `degree`, `ratio`, `lanczos`, `safety` for `:chebyshev`
(`ChebyshevPreconditioner`); `relax` for `:mc_sgs`/`:mc_ilu0`/`:ilu0`
(`MulticolorPreconditioner`); those of `AMGOptions` for `:amg`.
"""
function build_preconditioner(kind::Symbol, backend::Backend, csr, minv; Ts::Type, Tp::Type, colors = nothing, options...)
    if kind === :jacobi
        isempty(options) || throw(ArgumentError("the Jacobi preconditioner has no options (got $(keys(options)))"))
        return JacobiPreconditioner(minv)
    end
    kind === :chebyshev && return ChebyshevPreconditioner(backend, csr; Ts, Tp, options...)
    kind === :mc_sgs && return MulticolorPreconditioner(backend, csr, :sgs; Ts, Tp, colors, options...)
    kind === :mc_ilu0 && return MulticolorPreconditioner(backend, csr, :ilu0; Ts, Tp, colors, options...)
    kind === :ilu0 && return MulticolorPreconditioner(backend, csr, :ilu0; Ts, Tp = Ts, colors = natural_levels(Array(csr.ia), Array(csr.ja)), levels = true, options...)
    kind === :amg && return AMGPreconditioner(backend, Int(csr.nodes), Ts, Tp; options...)
    kind === :tridiagonal && return TridiagonalPreconditioner(backend, csr, Ts)
    throw(ArgumentError("unknown preconditioner $kind (expected one of $(PRECONDITIONERS))"))
end
