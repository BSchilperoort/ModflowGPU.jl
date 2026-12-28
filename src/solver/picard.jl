# The outer (Picard) iteration of a time step (NumericalSolution.f90 `sln_ca`, `solve`,
# `sln_get_dxmax`, `sln_has_converged`, `sln_underrelax`; PLAN.md section 3.7, rule 3).
#
# Per outer iteration `kiter` (device work, one host decision):
# 1. formulate and assemble from the current offset heads and compute the flux-form
#    residual (`formulate!`);
# 2. solve the correction system `A·δ = res` with a zero initial guess (`solve!`; MF6
#    solves `A·x = b` from `x`, and `δ` is its `x − xtemp`);
# 3. `hncg`, the signed largest `δ` over the active cells, and its node `lrch`
#    (`sln_get_dxmax`), one device reduction;
# 4. converged when the inner solve converged and `|hncg| <= OUTER_DVCLOSE`
#    (`sln_has_converged`); then `h' += δ`, otherwise the under-relaxed update
#    (`sln_underrelax`, src/solver/underrelax.jl).
# With BACKTRACKING_NUMBER > 0, step 1 is followed by `sln_backtracking`
# (src/solver/backtracking.jl, T6.2a), which may reduce the previous head change and
# reformulate before the solve.
# The loop stops at convergence or after OUTER_MAXIMUM iterations.
#
# Newton–Raphson (T6.2, the model's NEWTON option): step 1 formulates with the Newton terms
# (`sln_buildsystem(kiter, inewton = 1)`); with backtracking it is preceded by the
# formulation without them (`inewton = 0`), on which `sln_backtracking` works. In a
# steady-state period the pseudo-transient continuation term is then added to the
# diagonal (`apply_ptc!`), and with NEWTON UNDER_RELAXATION step 4 ends with `npf_nur`
# (`newton_ur!`; src/solver/newton.jl). The linear solver must be BiCGSTAB (the matrix is
# not symmetric; CG is MF6's input error, checked by `initialize`).
#
# Not implemented: package convergence checks (none of the supported packages has one).

"""
    FLOAT32_CLOSURES

The tightest closures `:single` (Float32) runs use (PLAN.md section 3.7, "Closures in
Float32"; measured in docs/dev/precision.md): IMS closures below these are raised to them in
Float32 by `PicardSettings`:

- `outer_dvclose`, `inner_dvclose`: fixed floors (m);
- `dvclose_head_factor`: OUTER_DVCLOSE is also at least this factor times
  `eps(Float32)·max_n |h'_n|`, the resolution of the offset heads (checked every outer
  iteration; e.g. 1.2e-4 m on ex-gwf-toth, whose offsets reach 1010 m). Once a
  correction of the step meets OUTER_DVCLOSE but its inner solve did not converge, the
  next inner solves of the step use INNER_DVCLOSE >= that head resolution of the previous
  outer iteration (never more): the first inner correction of a converged Float32 state is
  rounding noise of about `eps32·max|h'|`, which a fixed 1e-6 m INNER_DVCLOSE rejects
  for ever (T5.3, T6.0; see `outer_iteration!`);
- `dvclose_head_cap` (T6.2): that head resolution is used up to this value (m; offsets up
  to 84 km). Heads of a diverging iteration (ex-gwf-nwt-p03b `:single`: 1.6e27 m after an
  unconverged inner solve) would otherwise raise OUTER_DVCLOSE with them and end the step as
  converged;
- `inner_rclose_factor` (T9.17): INNER_RCLOSE itself is not raised, but an inner solve need not bring the
  residual of a row below this factor times `eps(Float32)·Σ_m |terms|`, the rounding of the
  flux-form residual (rule 2) of that row. Before T9.17 the largest rounding of all rows was the
  floor for every row, so one large conductance let wrong heads pass. Rounding the heads leaves a larger
  residual still, so with every option but INNER_RCLOSE alone (option 0) a step
  converges by a confirming solve (T9.16, see `outer_iteration!`).

A transport model (T9.3; docs/dev/precision.md) has no fixed floors, as concentrations have no
natural size (kg/m³ or mg/L): OUTER_DVCLOSE is at least `eps(Float32)·max|c|` over the cells
that are not dry, without a cap, and INNER_DVCLOSE at least `eps(Float32)` times the larger of
`max|c|` and `max|res/a_nn|`, the size of the correction to come, from the first outer iteration
on. The same floors with `eps(Float64)` hold in Float64: they matter only where concentrations
grow without bound (the CENTRAL scheme on a Voronoi grid: 3e7, closures 1e-9). Its residual test in
Float32 is that of the heads; in Float64 an absolute INNER_RCLOSE is at least `eps(Float64)·max_n Σ|terms|`
of the first outer iteration, with the row sums of `formulate!(::TransportModel)`. The tolerance of a row (Float32) is
at least the residual of a change of its cell by the floor of INNER_DVCLOSE.
"""
const FLOAT32_CLOSURES = (;
    outer_dvclose = 1.0e-6, inner_dvclose = 1.0e-6, dvclose_head_factor = 1.0, dvclose_head_cap = 1.0e-2, inner_rclose_factor = 1.0,
)

"""
    LIMITER_CYCLE

T9.23, a transport model with TVD or UTVD in Float32: when the largest correction of the outer iterations has not become smaller for `iterations`
iterations (at OUTER_MAXIMUM: in the last one, so iterations that still converge fail as without this), OUTER_DVCLOSE is at least `factor` times its floor `eps(Float32)·max|c|` (`FLOAT32_CLOSURES`). The limiter takes the
concentrations of the last iteration, so rounding them can keep the iterations going in a cycle of a few units in the last digit
(docs/dev/precision.md). A time step that gets below the floor of 1 before that converges as without this. T9.9: also with the immobile domains of `SENSITIVE_CLOSURE`, whose
negative volumes can leave a diagonal far smaller than the terms it is the sum of.
"""
const LIMITER_CYCLE = (; factor = 5.0, iterations = 10)

"""
    SENSITIVE_CLOSURE

T9.9, a transport model in Float32 with an immobile domain in which MF6's Freundlich distribution coefficient is negative (SP2 below 1): the floors of OUTER_DVCLOSE and
INNER_DVCLOSE and of the tolerance of a row are `scale` times those of `FLOAT32_CLOSURES`, until the largest correction has not become smaller for `iterations` outer iterations.
At concentrations around 1e-9 the balance of such a domain is divided by nearly zero, so an error of `eps(Float32)·max|c|` where the solute arrives stays for the rest of the run
(ist03b: 0.1 of 0.16). Float32 itself holds small concentrations as accurately as large ones.
"""
const SENSITIVE_CLOSURE = (; scale = 0.01, iterations = 3)

# What the floors of the closures are multiplied with (SENSITIVE_CLOSURE).
_closure_scale(::NumericalModel) = 1.0

"""
    PicardSettings

Outer-iteration settings of one solution (host, Float64): `dvclose` (OUTER_DVCLOSE),
`maxiter` (OUTER_MAXIMUM), `krylov::KrylovSettings` (inner solver), `ims::ImsSpec` (for the
under-relaxation), `symmetric` (CG: the constant-head columns go to the right-hand side,
`sln_ls`), and the Float32 floors `dvclose_head_factor` and `rclose_floor_factor` (see
`FLOAT32_CLOSURES`; 0 for Float64), and `relative` (T9.3, a transport model: no fixed floors, but
those relative to the solution, in `T` = Float64 too; see `FLOAT32_CLOSURES`), and `scaled` (T9.4,
DEPENDENT_VARIABLE_SCALING; see `dependent_scale`).

    PicardSettings(ims::ImsSpec, T; relative = false, scaled = false, closures = nothing, preconditioner = :auto, precond_options = (;))

Takes OUTER_DVCLOSE, OUTER_MAXIMUM and the inner settings from `ims` (`preconditioner`
and `precond_options` as in `KrylovSettings(::ImsSpec)`). `closures` (a
NamedTuple with any of `outer_dvclose`, `outer_maximum`, `inner_dvclose`, `inner_rclose`,
`inner_maximum`) overrides them. For `T = Float32`, closures below `FLOAT32_CLOSURES` are
raised to them (logged), since Float32 cannot reach MF6's tight closures (PLAN.md 3.7).
Backtracking (BACKTRACKING_* of `ims`, T6.2a) is applied when BACKTRACKING_NUMBER > 0.
"""
struct PicardSettings
    dvclose::Float64
    maxiter::Int
    krylov::KrylovSettings
    ims::ImsSpec
    symmetric::Bool
    dvclose_head_factor::Float64
    rclose_floor_factor::Float64
    relative::Bool
    scaled::Bool
end

function PicardSettings(
        ims::ImsSpec, ::Type{T}; relative::Bool = false, scaled::Bool = false, closures = nothing, preconditioner::Symbol = :auto,
        precond_options::NamedTuple = (;),
    ) where {T <: AbstractFloat}
    get_c(k, default) = (isnothing(closures) || !haskey(closures, k)) ? default : getfield(closures, k)
    ims.under_relaxation in (:none, :simple, :cooley, :dbd) || throw(ArgumentError("unknown IMS UNDER_RELAXATION $(ims.under_relaxation)"))
    dvclose = Float64(get_c(:outer_dvclose, ims.outer_dvclose))
    maxiter = Int(get_c(:outer_maximum, ims.outer_maximum))
    k = KrylovSettings(ims; preconditioner, precond_options)
    kdv = Float64(get_c(:inner_dvclose, k.dvclose))
    krc = Float64(get_c(:inner_rclose, k.rclose))
    kmax = Int(get_c(:inner_maximum, k.maxiter))
    floor_factor = 0.0
    head_factor = 0.0
    if T === Float32
        f = FLOAT32_CLOSURES
        if !relative && (dvclose < f.outer_dvclose || kdv < f.inner_dvclose)
            @info "Float32 run: OUTER_DVCLOSE $dvclose and INNER_DVCLOSE $kdv raised to at least $(f.outer_dvclose) and $(f.inner_dvclose) (FLOAT32_CLOSURES)"
        end
        if !relative
            dvclose = max(dvclose, f.outer_dvclose)
            kdv = max(kdv, f.inner_dvclose)
        end
    end
    if T === Float32 || relative
        f = FLOAT32_CLOSURES
        head_factor = f.dvclose_head_factor
        # Float32: the tolerance of each row. Float64: one floor for the absolute residual criteria (options
        # 0, 1, 2 and the absolute part of 4).
        floor_factor = T === Float32 ? f.inner_rclose_factor : k.icnvgopt != 3 ? 1.0 : 0.0
    end
    krylov = _with(k; maxiter = kmax, dvclose = kdv, rclose = krc)
    return PicardSettings(dvclose, maxiter, krylov, ims, ims.linear_acceleration === :cg, head_factor, floor_factor, relative, scaled)
end

"""
    OuterResult

Outcome of the outer iterations of one time step: `converged`, `iterations` (outer),
`inner` (total inner iterations), `hncg` (signed maximum head change of the last outer
iteration) and `lrch` (its reduced node, 0 when no head changed; `sln_get_dxmax`), `dvclose` and `inner_rclose` (the OUTER_DVCLOSE and INNER_RCLOSE used, after
the Float32 floors; with DEPENDENT_VARIABLE_SCALING `hncg` and the closures are in units of the scaled
concentrations, as in MF6), `rounding_residual` (T9.16, Float32: the residual that rounding the heads left, when the step
converged at one above INNER_RCLOSE by a confirming solve; 0 otherwise), `backtracking` (one `BacktrackRecord` per outer iteration with
BACKTRACKING_NUMBER > 0, empty otherwise; T6.2a), `preconditioner` (T9.20: the one used) and `failed` (T9.20: the result of the first try of
this time step, with another preconditioner, when that did not converge and the step was repeated; else `nothing`), and `switched`
(T9.21: the last outer iteration in which another preconditioner took over, because an inner solve did not get there; from `first_preconditioner` to `preconditioner`, or back when they are the same; else 0), and
`unsolved` (T9.23: how many outer iterations had an inner solve that did not meet the closures of IMS or the reduction of the relative RCLOSE options).
"""
struct OuterResult
    converged::Bool
    iterations::Int
    inner::Int
    hncg::Float64
    lrch::Int
    dvclose::Float64
    inner_rclose::Float64
    rounding_residual::Float64
    backtracking::Vector{BacktrackRecord}
    preconditioner::Symbol
    failed::Union{Nothing, OuterResult}
    switched::Int
    first_preconditioner::Symbol
    unsolved::Int
end

"""
    backtrack_count(r::OuterResult) -> Int

The number of outer iterations of the step in which backtracking reduced the head change
(MF6's outer table rows "Backtracking" with BACKTRACK ITERATIONS > 0).
"""
backtrack_count(r::OuterResult) = count(b -> b.count > 0, r.backtracking)

# Signed max |δ| over the active cells (sln_get_dxmax) and max |h'| over all cells.
@inline _dxmax_term(::Type{Ta}, i, δ, ibound, h) where {Ta} =
    @inbounds (ibound[i] > 0 ? Ta(δ[i]) : zero(Ta), Ta(h[i]), zero(Ta), zero(Ta))

@inline _maxscale_term(::Type{Ta}, i, s) where {Ta} = @inbounds (Ta(s[i]), zero(Ta), zero(Ta), zero(Ta))

# T9.3: a transport model holds DHDRY in its dry cells, which is not a size of the solution.
@inline _dxmax_wet_term(::Type{Ta}, i, δ, ibound, x) where {Ta} =
    @inbounds (ibound[i] > 0 ? Ta(δ[i]) : zero(Ta), ibound[i] != 0 ? Ta(x[i]) : zero(Ta), zero(Ta), zero(Ta))

# Whether the solution is defined up to a level only, which is taken out of the corrections (T9.14, `remove_level!`).
_free_level(::NumericalModel) = false
_free_level(m::GwfModel) = !isnothing(m.buy) && m.buy.free[]

# max|x| over the cells that are not dry, and max|res/a_nn| over the active ones.
@inline _correction_size_term(::Type{Ta}, i, x, res, diag, ibound) where {Ta} =
    @inbounds (ibound[i] != 0 ? Ta(x[i]) : zero(Ta), ibound[i] > 0 ? Ta(res[i] / diag[i]) : zero(Ta), zero(Ta), zero(Ta))
const _CORRECTION_SIZE_OPS = (_MaxAbsOp(), _MaxAbsOp(), _SumOp(), _SumOp())

const _DXMAX_OPS = (_ArgMaxAbsOp(), _MaxAbsOp(), _SumOp(), _SumOp())
const _MAXSCALE_OPS = (_MaxAbsOp(), _SumOp(), _SumOp(), _SumOp())

"""
    PicardSolver

Workspace of the outer iterations of one model: `settings::PicardSettings`, the inner
`KrylovSolver`, the `UnderRelaxation` state, a `Reducer` (Float64 accumulation where
available), for the residual tolerance of each row (Float32) a per-node vector, and for backtracking
(BACKTRACKING_NUMBER > 0, or NEWTON UNDER_RELAXATION; else empty) `hprev`, the offset heads
at the start of the last outer iteration's update (MF6's `xtemp`), and `ptc`, the
pseudo-transient continuation state of the Newton formulation (`PtcState`, T6.2).

    PicardSolver(m::NumericalModel, settings; Ts = eltype(m), Tp = Ts)
"""
struct PicardSolver{K <: KrylovSolver, U <: UnderRelaxation, R <: Reducer, V}
    settings::PicardSettings
    krylov::K
    ur::U
    reducer::R
    scale::V
    hprev::V
    ptc::PtcState
end

function PicardSolver(m::NumericalModel, settings::PicardSettings; Ts::Type = eltype(m), Tp::Type = Ts)
    backend = m.backend
    T = eltype(m)
    n = Int(m.conn.nodes)
    colors = settings.krylov.preconditioner in (:mc_sgs, :mc_ilu0) ? _matrix_colors(m) : nothing
    krylov = KrylovSolver(backend, _matrix_csr(m), settings.krylov; Ts, Tp, colors)
    ur = UnderRelaxation(backend, T, settings.ims, n)
    red = Reducer(backend, n, accumulation_type(backend, T))
    scale = KernelAbstractions.zeros(backend, T, settings.rclose_floor_factor > 0 ? n : 0)
    hprev = KernelAbstractions.zeros(backend, T, (settings.ims.backtracking_number > 0 || _newton_ur(m)) ? n : 0)
    return PicardSolver(settings, krylov, ur, red, scale, hprev, PtcState())
end

Adapt.@adapt_structure PicardSolver

"""
    AUTO_AMG_OPTIONS

The AMG options where `:auto` uses it (T9.21): the coarse levels are kept until the row sums of the matrix have changed by half. On
3-D grids updating them takes longer than the solves (1 million cells: 160 ms, a solve 50 ms); the finest level always has the current matrix, and a
solve that takes too many iterations updates them too.
"""
const AUTO_AMG_OPTIONS = (; update_tol = 0.5)

"""
    with_preconditioner(ps::PicardSolver, kind) -> PicardSolver

`ps` with the preconditioner `kind` (its default options; AMG with `AUTO_AMG_OPTIONS`); all vectors are shared, so only one of the two can be in use (T9.20).
"""
function with_preconditioner(ps::PicardSolver, kind::Symbol)
    k, st = ps.krylov, ps.settings
    pst = PicardSettings((f === :krylov ? _with(st.krylov; preconditioner = kind, precond_options = (;), goal = inner_goal(kind)) : getfield(st, f) for f in fieldnames(PicardSettings))...)
    precond = build_preconditioner(kind, get_backend(k), k.csr, k.minv; Ts = eltype(k.x), Tp = eltype(k.minv), (kind === :amg ? AUTO_AMG_OPTIONS : (;))...)
    krylov = KrylovSolver((f === :settings ? pst.krylov : f === :precond ? precond : getfield(k, f) for f in fieldnames(KrylovSolver))...)
    return PicardSolver(pst, krylov, ps.ur, ps.reducer, ps.scale, ps.hprev, ps.ptc)
end

"""
    takeover(m::NumericalModel, first::Symbol, kind::Symbol) -> Tuple

With `preconditioner = :auto`: the preconditioners that may take over in a time step that starts with `kind`, in this order (T9.25). `first` is the one of `:auto` for
this model. On a row the direct solve fails only where cells cut off by dry cells make the matrix singular.
"""
takeover(::GwfModel, first::Symbol, kind::Symbol) = first === :tridiagonal ? (kind === first ? (:mc_ilu0,) : (first,)) : kind === :mc_ilu0 ? (:amg, :mc_ilu0, :ilu0) : kind === :ilu0 ? (:amg, :mc_ilu0) : (:mc_ilu0, :ilu0)
# Transport: `:amg` alone does not solve some matrices of SCHEME CENTRAL, where MF6's ILU0 does; `:ilu0` first is slower and leaves larger errors (docs/dev/precision.md).
_transport_takeover(first::Symbol, kind::Symbol) = first === :tridiagonal ? () : kind === :amg ? (:ilu0,) : kind === :ilu0 ? (:amg,) : (:amg, :ilu0)

# What a try of a time step changes and `restart_timestep!` puts back, taken after `start_timestep!`.
timestep_start(m::GwfModel, ps::PicardSolver) = (;
    ibound = _wets(m) ? copy(m.ibound_host) : nothing, ptc = (ps.ptc.ptcdel, ps.ptc.l2norm0),
    dbd = _wets(m) && m.wd.rewet ? copy.(_dbd_state(ps.ur)) : nothing,
)

# A cell that rewets after the first outer iteration goes on from what its last iteration left, in an earlier time step.
_dbd_state(ur::UnderRelaxation) = (ur.wsave, ur.hchold, ur.deold)

# The heads are `hold` again, as in the retry of a step with ATS6 (the head of a dry cell is not used); unlike there, the
# cells that dried or rewetted are what they were too: MF6 has one try only.
function restart_timestep!(m::GwfModel, ps::PicardSolver, start)
    copyto!(m.h, m.hold)
    ps.ptc.ptcdel, ps.ptc.l2norm0 = start.ptc
    isnothing(start.dbd) || copyto!.(_dbd_state(ps.ur), start.dbd)
    empty!(m.conversions)
    empty!(m.exgrewet)
    if !isnothing(start.ibound) && start.ibound != m.ibound_host
        copyto!(m.ibound_host, start.ibound)
        copyto!(m.ibound, start.ibound)
        _ibound_changed!(m)
    end
    start_remainder!(m.remainder, m.ibound; retry = true)
    return m
end

"""
    JACOBI_ITERATIONS

T9.23: with `preconditioner = :auto` the inner solves of a transport model whose matrix has the XT3D neighbours start with Jacobi (`JacobiStart`), and `:mc_ilu0`
takes over when the iterations of a time step become more than `first`, plus `next` for every outer iteration after the first. The factors of a dozen colours, which the
solves of a step share, take as long as 15 to 40 iterations with Jacobi (rocm, docs/dev/precision.md). Not in `:single`: there the outer iterations
of XT3D can stall on rounding, and which steps do depends on the last digits.
"""
const JACOBI_ITERATIONS = (; first = 20, next = 10)

"""
    JACOBI_GOAL

The `InnerGoal` of those solves, tighter than `REPLACED_ILU0_GOAL`: with that one concentrations of models with loose closures were up to 500 times further from
the exact ones than with `:mc_ilu0`; with this one they are as close (docs/dev/precision.md).
"""
const JACOBI_GOAL = InnerGoal(0.001, 1.0e-6)

"""
    JacobiStart

The first attempt of inner solves with Jacobi (`JACOBI_ITERATIONS`) of one solution, in a simulation with `preconditioner = :auto`: `solver`, the outer solver with it;
`use`: until a solve needs `:mc_ilu0`, which then does the rest of the period alone; `failed`, how many periods in a row
that happened, and `left`, how many periods start without Jacobi because of it (1, 2, 4 and then 8). A time step that does not converge is repeated without
Jacobi (`_repeat_step!`). Not used in adaptive periods and with MXITER above 1.
"""
mutable struct JacobiStart
    const solver::PicardSolver
    use::Bool
    failed::Int
    left::Int
end

_starts_with_jacobi(k::KrylovSettings, m::NumericalModel) = k.preconditioner === :mc_ilu0 && k.goal.factor < 1 && _wide_matrix(m)
JacobiStart(ps::PicardSolver, m::NumericalModel) = _starts_with_jacobi(ps.settings.krylov, m) ? JacobiStart(with_preconditioner(ps, :jacobi), false, 0, 0) : nothing

_start_period!(::Nothing) = nothing
function _start_period!(j::JacobiStart)
    j.use && (j.failed = 0)
    j.use = j.left == 0
    j.use || (j.left -= 1)
    return j
end

# The solve with Jacobi, or `nothing` when it is not tried; not good enough when it did not get to its goal.
function _jacobi_solve!(state, k::KrylovSettings, solve_with)
    j = state.jacobi
    (isnothing(j) || !j.use || k.preconditioner !== :mc_ilu0 || k.goal.factor >= 1) && return nothing
    # (All inner iterations of the step so far were with Jacobi.)
    limit = max(JACOBI_ITERATIONS.first + JACOBI_ITERATIONS.next * (state.kiter - 1) - state.inner, 1)
    limited = _with(k; preconditioner = :jacobi, precond_options = (;), maxiter = min(k.maxiter, limit), goal = InnerGoal(JACOBI_GOAL.factor, JACOBI_GOAL.reduction, k.goal.dvmin))
    res = solve_with(_with_settings(j.solver.krylov, limited))
    res.status in (:converged, :criterion) ? (state.quick = true) : _stop!(j)
    return res
end

function _stop!(j::JacobiStart)
    j.use || return j
    j.use = false
    j.failed += 1
    j.left = min(2^(j.failed - 1), 8)
    return j
end

# What the outer iterations ask of a model (T9.3; a transport model: src/transport/model.jl).
_matrix_csr(m::GwfModel) = m.scsr
function _matrix_colors(m::GwfModel)
    # T6.5: the extended XT3D stencil (neighbours of neighbours) is not two-colourable.
    m.scsr === m.csr || return greedy_colors(Array(m.scsr.ia), Array(m.scsr.ja))
    return isnothing(m.solution) ? grid_colors(m.conn, m.spec.dis) : solution_colors(m.solution)
end
auto_preconditioner(m::GwfModel) = m.scsr === m.csr && !isnothing(chain_order(m.conn.ia, m.conn.ja)) ? :tridiagonal : :auto
_dependent(m::GwfModel) = m.h
_remainder(::NumericalModel) = nothing
_remainder(m::GwfModel) = m.remainder
_ibound(m::GwfModel) = m.ibound
_newton(m::GwfModel) = m.newton
# Whether the model has the rows of `drained_rows!` (`colscale` of `solve!`).
_drains(m::GwfModel) = !isnothing(m.wd) && !isempty(m.wd.r)
_newton_ur(m::GwfModel) = !isempty(m.nurbot)
_wets(m::GwfModel) = !isnothing(m.wd)
# Whether the row sums for the floor of INNER_RCLOSE of a transport model in Float64 change within a time step.
_scale_changes(m::GwfModel) = !isnothing(m.npf.cv) || !isnothing(m.xt3d)
_dxmax_function(::GwfModel) = _dxmax_term

# T9.23: whether the residual has a limited flux of the last iteration (TVD, UTVD), and whether it has that or another nonlinear term of a
# transport model (sorption isotherms, zero-order decay, XT3D_RHS).
_limits_flux(::NumericalModel) = false
# T9.10: whether MF6 cannot converge in this time step (concentrations of 1e20 and more, `TransportSolution`).
_cannot_converge(::NumericalModel) = false
_lags(::NumericalModel) = false
# T9.25: the vectors that a formulation changes and `calc_flows!` or the transport model reads (the saturations; the rates of zero-order decay), for `_confirmed!`.
_formulation_state(m::GwfModel) = isnothing(m.npf.cv) ? () : (m.npf.cv.sat,)
_wide_matrix(::NumericalModel) = false  # T9.23: a transport model with the neighbours of XT3D in its matrix

# The largest |x|, and x[1] (`dependent_scale`).
@inline _dscale_term(::Type{Ta}, i, x) where {Ta} = @inbounds (Ta(x[i]), i == 1 ? Ta(x[i]) : zero(Ta), zero(Ta), zero(Ta))

"""
    dependent_scale(red::Reducer, x) -> Float64

The factor of DEPENDENT_VARIABLE_SCALING (T9.4; NumericalSolution.f90 `solve`, `sln_maxval`,
ImsLinearMisc.f90 `ims_misc_dvscale`): the largest magnitude of all concentrations, dry
(DHDRY) and constant cells included. MF6 divides the unknowns and the right-hand side by it between the
formulation and the under-relaxation. The correction solve here does not depend on the scale of its unknowns, so
nothing is divided: the closures are multiplied by the factor instead, and what MF6 keeps in scaled
units (`hncg`, the changes in the CSV files, `xtemp`, the momentum of DBD) is converted.
"""
function dependent_scale(red::Reducer, x)
    vmax, x1, _, _ = _mapreduce!(red, get_backend(x), _dscale_term, _CORRECTION_SIZE_OPS, length(x), x)
    # `sln_maxval` starts from x(1) and compares with DPREC when that is zero.
    x1 == 0 && abs(vmax) <= eps(Float64) && return 1.0
    return abs(vmax) < 1.0e-30 ? 1.0 : abs(vmax)
end

# A dry cell holds DHDRY (−1e30), which is then the scale. The dot products of MF6's scaled system are of the order of
# 1e-60 and its absolute guard of the denominators (DPREC; `ims_base_bcgs`, `ims_base_cg`) makes the step lengths
# vanish (1e-37 and less): MF6 does one inner iteration, changes nothing and has converged. So does this.
const _DRY_SCALE = 0.99e30  # just below |HDRY| (defined later), also in Float32

@inline _trace_vector(::Type{Ta}, i, off, x) where {Ta} = @inbounds (Ta(x[i + off]), zero(Ta), zero(Ta), zero(Ta))

function _dry_scaled_solve!(δ, ps::PicardSolver, m::NumericalModel, trace)
    @warn "DEPENDENT_VARIABLE_SCALING with a dry cell: the scale is the value of the dry cell ($(HDRY)) and, as in MF6, the solution does not change in such a time step" maxlog = 1
    fill!(δ, zero(eltype(δ)))
    rmax, l2norm = rounding_residual(ps, m)
    l2norm == 0 && return KrylovResult(true, 0, :converged, 0.0, 0.0, 0.0, 0.0)
    isnothing(trace) || _trace_inner!(trace, m.backend, _trace_vector, (δ,), _trace_vector, (m.res,), 0.0, 0.0)
    return KrylovResult(true, 1, :converged, 0.0, rmax, l2norm, l2norm)
end

# T9.17: from Σ|terms| of a row to its residual tolerance. For concentrations at least the residual of a change of
# `dvmin` in the cell: a row of clean water has terms far below what the solve of the whole plume can resolve.
@inline function _row_tolerance(n, tol, factor, ::Nothing, dvmin)
    @inbounds tol[n] *= factor
    return nothing
end
@inline function _row_tolerance(n, tol, factor, diag, dvmin)
    @inbounds tol[n] = max(tol[n] * factor, abs(diag[n]) * dvmin)
    return nothing
end

@inline _rounding_residual_term(::Type{Ta}, i, res, ibound) where {Ta} =
    @inbounds ibound[i] > 0 ? (Ta(res[i]), zero(Ta), Ta(res[i]) * Ta(res[i]), zero(Ta)) : _zeros4(Ta)

"""
    rounding_residual(ps::PicardSolver, m::NumericalModel) -> (rmax, l2norm)

The largest residual `max|res|` and its L2 norm after `formulate!`, before a confirming solve (T9.16). For converged
Float32 heads this is what rounding them leaves, about `eps(T)·a_nn·|h'_n|` in a cell.
"""
function rounding_residual(ps::PicardSolver, m::NumericalModel)
    rmax, _, l2sq, _ = _mapreduce!(
        ps.reducer, m.backend, _rounding_residual_term, _CORRECTION_SIZE_OPS, Int(m.conn.nodes), m.res, _ibound(m),
    )
    return abs(rmax), sqrt(l2sq)
end

# KrylovSettings with a different INNER_RCLOSE (the floor of a transport model in Float64, DEPENDENT_VARIABLE_SCALING).
_with_rclose(k::KrylovSettings, rclose) = _with(k; rclose = Float64(rclose))

_with_settings(s::KrylovSolver, st::KrylovSettings) = KrylovSolver(
    st, s.csr, s.x, s.r, s.p, s.q, s.z, s.b0, s.dhat, s.phat, s.qhat, s.t, s.v, s.minv, s.rowfac, s.colfac, s.reducer, s.precond,
    s.reducer2, s.reducer3, s.sa, s.ss, s.saved,
)

"""
    OuterState

The state of the outer iterations of the current time step, for one iteration at a time
(`outer_iteration!`, the stepping API's `solve`): the Krylov solver in use (with raised inner
closures), the iteration count `kiter`, total inner iterations, the last `hncg`/`lrch`,
`dvclose`, `rclose`, `converged`, `diverged` (the correction or the heads were not
finite; no further iteration is done), `dvfloor` (Float32: `eps(T)·max|h'|` of the last
outer iteration; 0 before the first), `noise_floor` (Float32: INNER_DVCLOSE is at least
`dvfloor` for the rest of the step, see `outer_iteration!`), `confirm` and `rounding_residual` (Float32, T9.16:
whether the next outer iteration does a confirming solve, and see `OuterResult`), and for backtracking
`res_prev` (the outgoing residual norm of the last outer iteration) and `backtracking`
(the `BacktrackRecord`s of the step). T6.17: `trace`, the `InnerTrace` the inner solves
record into (IMS CSV_INNER_OUTPUT), or `nothing`. `rcfloor`: the floor of INNER_RCLOSE of a transport model
in Float64. `dscale` (T9.4): the factor of DEPENDENT_VARIABLE_SCALING in the last outer iteration, else 1; `hncg`,
`dvclose`, `rclose` and `rounding_residual` are divided by it. `failed` (T9.20): see `OuterResult`. T9.21, T9.25: `others`, the preconditioners that may still take over in this step when an inner solve does not reach its goal,
`solvers`, the outer solvers by preconditioner (`SolutionRun`; built when first needed), `first`, the
preconditioner at the start, and `switched` (see `OuterResult`). T9.23: `unsolved` (see `OuterResult`), and
`smallest`, the smallest `|hncg|` of the step so far, `since`, the number of outer iterations after it (`LIMITER_CYCLE`), `jacobi`, a `JacobiStart` or `nothing` (set by `prepare_solve`), and `quick`, whether a solve of the step ended with Jacobi. T9.25: `residual0`, the residual norm before the first solve of the step, or of an earlier step of the stress period if that was larger.

    OuterState(ps::PicardSolver; trace = nothing, failed = nothing, others = Symbol[], solvers = Dict{Symbol, PicardSolver}())
"""
mutable struct OuterState{TR}
    krylov::KrylovSolver
    kiter::Int
    inner::Int
    hncg::Float64
    lrch::Int
    dvclose::Float64
    rclose::Float64
    converged::Bool
    diverged::Bool
    dvfloor::Float64
    noise_floor::Bool
    confirm::Bool
    rounding_residual::Float64
    res_prev::Float64
    backtracking::Vector{BacktrackRecord}
    rcfloor::Float64
    dscale::Float64
    const trace::TR
    const failed::Union{Nothing, OuterResult}
    const others::Vector{Symbol}
    const solvers::Dict{Symbol, PicardSolver}
    const first::Symbol
    switched::Int
    unsolved::Int
    smallest::Float64
    since::Int
    jacobi::Union{Nothing, JacobiStart}
    quick::Bool
    residual0::Float64
end

OuterState(ps::PicardSolver; trace = nothing, failed = nothing, others = Symbol[], solvers = Dict{Symbol, PicardSolver}()) = OuterState(
    ps.krylov, 0, 0, 0.0, 0, ps.settings.dvclose, ps.settings.krylov.rclose, false, false, 0.0, false, false, 0.0, 0.0,
    BacktrackRecord[], 0.0, 1.0, trace, failed, others, solvers, ps.settings.krylov.preconditioner, 0, 0, Inf, 0, nothing, false, 0.0,
)

OuterResult(s::OuterState; preconditioner = s.krylov.settings.preconditioner) = OuterResult(s.converged, s.kiter, s.inner, s.hncg, s.lrch, s.dvclose, s.rclose, s.rounding_residual, copy(s.backtracking), preconditioner, s.failed, s.switched, s.first, s.unsolved)

"""
    outer_iteration!(state::OuterState, ps::PicardSolver, m::NumericalModel, kstp) -> Bool

One outer iteration of the current time step (one pass of the `sln_ca` loop: formulate and
assemble, `sln_backtracking` when BACKTRACKING_NUMBER > 0, the correction solve,
`sln_get_dxmax`, the convergence check and `sln_underrelax`), after `start_timestep!` and a fresh `OuterState`. Returns whether the
step has converged. After a non-finite correction (`state.diverged`) it returns `false`
without iterating.
"""
function outer_iteration!(state::OuterState, ps::PicardSolver, m::NumericalModel, kstp::Integer)
    state.diverged && return false
    st = ps.settings
    backend = m.backend
    T = eltype(m)
    x, ibound = _dependent(m), _ibound(m)
    n = Int(m.conn.nodes)
    it = state.kiter += 1
    # Float32 (T9.17): each row gets a residual tolerance from the magnitudes of its own terms, in every outer
    # iteration. A transport model in Float64 has one floor of INNER_RCLOSE for all rows, from the first
    # formulation or the maximum over the step's iterations.
    rowtol = T === Float32 && st.rclose_floor_factor > 0
    floor_step = !rowtol && (it == 1 || _scale_changes(m)) && st.rclose_floor_factor > 0
    # Wetting and drying of convertible cells (T6.1; `npf_cf` → `sgwf_npf_wetdry`), then
    # the formulation (the saturations, `npf_cf!`, are computed in `formulate!`).
    scale = floor_step || rowtol ? ps.scale : nothing
    _wets(m) && @timed_section :assembly wetdry!(m, it)
    bt = st.ims.backtracking_number > 0
    # Newton (T6.2): backtracking works on the formulation without the Newton terms
    # (`sln_buildsystem(kiter, inewton = 0)`), then the system of the solve is formulated
    # with them; otherwise the first formulation is the one of the solve.
    @timed_section :assembly formulate!(m; symmetric = st.symmetric, terms = false, scale, jac = _newton(m) && !bt)
    bt && _backtracking!(state, ps, m, it, scale)
    _newton(m) && bt && @timed_section :assembly formulate!(m; symmetric = st.symmetric, terms = false, scale)
    # Pseudo-transient continuation of a steady-state Newton period (T6.2).
    if ptc_period(m) && ptc_allowed(st.ims.no_ptc, m.kper)
        @timed_section :assembly apply_ptc!(ps.ptc, ps.reducer, m, it, kstp)
    end
    if floor_step
        # The attainable residual, eps(T)·max Σ|terms| (rule 2 rounding).
        smax = @timed_section :outer_reduction _mapreduce!(ps.reducer, backend, _maxscale_term, _MAXSCALE_OPS, n, ps.scale)[1]
        floor = st.rclose_floor_factor * eps(T) * abs(smax)
        rc = st.krylov.icnvgopt == 2 || st.krylov.icnvgopt == 4 ? floor * sqrt(n) : floor
        state.rcfloor = max(rc, it == 1 ? 0.0 : state.rcfloor)
    end
    ds0, ds = state.dscale, 1.0
    if st.scaled
        ds = state.dscale = @timed_section :outer_reduction dependent_scale(ps.reducer, x)
    end
    if floor_step || st.scaled
        # INNER_RCLOSE of option 3 is relative to the first residual.
        rclose = st.krylov.icnvgopt == 3 ? st.krylov.rclose : max(st.krylov.rclose * ds, state.rcfloor)
        state.rclose = st.krylov.icnvgopt == 3 ? rclose : rclose / ds
        k = state.krylov
        state.krylov = rclose == k.settings.rclose ? k : _with_settings(k, _with_rclose(k.settings, rclose))
    end
    if !st.relative && st.dvclose_head_factor > 0 && it > 1 && abs(state.hncg) <= state.dvclose
        # Float32: the last correction met OUTER_DVCLOSE, so only the inner test kept the
        # step from converging. Such a correction is rounding noise of about eps32·max|h'|
        # (the residual of a converged Float32 state), and an inner solve from it cannot get
        # its per-iteration change below a fixed INNER_DVCLOSE under that size: it stalls at
        # INNER_MAXIMUM (T5.3, Indus: 1.45e-6 m with offsets up to 62 m), or with STRICT
        # (ImsLinearBase.f90 `ims_base_testcnvg`: converged only in the first inner
        # iteration) never converges (T6.0, ex-gwf-lgrv-gc: 2–3e-6 m, offsets up to 49 m).
        # From here to the end of the step INNER_DVCLOSE is at least that noise level,
        # `dvfloor` = eps32·max|h'| of the last outer iteration, and never above it: a loose
        # OUTER_DVCLOSE does not loosen the inner test. Not applied before the trigger: a
        # head-resolution INNER_DVCLOSE from the first outer iteration on costs accuracy
        # (ex-gwf-toth, offsets 1010 m: 1.4e-3 m instead of 6.6e-5 m, T5.3 and T6.0).
        state.noise_floor = true
    end
    dvfloor = state.dvfloor
    fine = T === Float32 && state.since < SENSITIVE_CLOSURE.iterations ? _closure_scale(m) : 1.0
    if st.relative
        size = @timed_section :outer_reduction _mapreduce!(ps.reducer, backend, _correction_size_term, _CORRECTION_SIZE_OPS, n, x, m.res, m.sys.diag, ibound)
        dvfloor = fine * st.dvclose_head_factor * eps(T) * (T === Float32 ? abs(size[2]) : max(abs(size[1]), abs(size[2])))
    end
    if state.noise_floor || st.relative
        kdv = max(st.krylov.dvclose * ds, dvfloor)
        k = state.krylov
        kdv == k.settings.dvclose || (state.krylov = _with_settings(k, _with(k.settings; dvclose = kdv)))
    end
    # Float32, the confirming solve (T9.16, T9.17). Rounding the heads leaves a residual of about
    # eps32·a_nn·|h'_n| in each row. That noise hides a smooth error: it can be far above INNER_RCLOSE, so that
    # STRICT and L2NORM_RELATIVE_RCLOSE never pass in the first inner iteration (ex-gwf-fhb), and the
    # relative criteria and those that a small change alone meets (L2NORM_RCLOSE, RELATIVE_RCLOSE) stop
    # while the error is still there. Accepting any residual of that size as converged would be wrong
    # (ex-gwf-lgrv-gr: 6e-3 m, T6.0). So when a correction meets OUTER_DVCLOSE under one of these options, the next
    # residual is solved until every row is within its tolerance, or as far as Float32 can, without a test on
    # the change of the heads. The result is the whole distance to the solution of the current
    # equations: within OUTER_DVCLOSE the step has converged, whatever the residual; if not, the
    # correction is applied and the iterations go on.
    confirm = state.confirm
    rmax, l2norm = confirm ? (@timed_section :outer_reduction rounding_residual(ps, m)) : (0.0, 0.0)
    krylov = state.krylov
    if confirm
        krylov = _with_settings(krylov, _with(krylov.settings; icnvgopt = 3, dvclose = 0.0, rclose = Float64(eps(T)), goal = InnerGoal()))
    elseif krylov.settings.goal.factor < 1
        dvmin = max(dvfloor, T === Float32 && !st.relative ? FLOAT32_CLOSURES.inner_dvclose : 0.0)
        krylov = _with_settings(krylov, _with(krylov.settings; goal = InnerGoal(krylov.settings.goal.factor, krylov.settings.goal.reduction, dvmin)))
    end
    tol = nothing
    if rowtol && (confirm || st.krylov.icnvgopt != 3)
        tol = ps.scale
        @timed_section :outer_reduction _map!(
            backend, _row_tolerance, n, tol, T(st.rclose_floor_factor * eps(T)), st.relative ? m.sys.diag : nothing, T(dvfloor),
        )
    end
    kw = (; kstp, diag = m.sys.diag, offdiag_id = m.offdiag_id, newton = _newton(m), colscale = _drains(m), trace = state.trace, tol)
    it == 1 && _free_level(m) && check_balance!(ps.reducer, m)
    level = _free_level(m)
    level && remove_imbalance!(ps.reducer, m)
    if ds >= _DRY_SCALE
        res = _dry_scaled_solve!(m.δ, ps, m, state.trace)
    else
        res = @timed_section :linear_solve _inner_solve!(state, ps, m, krylov, confirm, kw)
    end
    level && remove_level!(ps.reducer, m)
    state.inner += res.iterations
    state.unsolved += !(res.converged || res.status in (:criterion, :accepted))
    hncg0, lrch0 = state.hncg * ds0, state.lrch
    (hncg, hmax, _, _), lrch = @timed_section :outer_reduction _mapreduce_loc!(ps.reducer, backend, _dxmax_function(m), _DXMAX_OPS, n, m.δ, ibound, x)
    state.hncg, state.lrch = hncg / ds, lrch
    state.dvfloor = min(fine * st.dvclose_head_factor * eps(T) * abs(hmax), st.relative ? Inf : FLOAT32_CLOSURES.dvclose_head_cap)
    state.dvclose = max(st.dvclose, state.dvfloor / ds)
    state.smallest, state.since = abs(state.hncg) < state.smallest ? (abs(state.hncg), 0) : (state.smallest, state.since + 1)
    if T === Float32 && (_limits_flux(m) || _closure_scale(m) < 1) && (state.since >= LIMITER_CYCLE.iterations || it >= st.maxiter && state.since > 0)
        state.dvclose = max(st.dvclose, LIMITER_CYCLE.factor * state.dvfloor / ds)
    end
    if !isfinite(hncg) || !isfinite(hmax)
        # The linear solve diverged (NaN or Inf): the step cannot converge.
        @warn "Outer iteration $it: the correction or the heads are not finite (the linear solver diverged); stopping the outer iterations of this time step"
        state.converged = false
        state.diverged = true
        return false
    end
    if _cannot_converge(m)
        state.converged = false
        state.diverged = true
        return false
    end
    small = abs(state.hncg) <= state.dvclose
    state.converged = res.converged && small
    if T === Float32
        state.confirm = false
        if confirm
            state.converged = small && (res.converged || res.status === :criterion)
            left = (st.krylov.icnvgopt >= 2 ? l2norm : rmax) / ds
            if state.converged && st.krylov.icnvgopt != 3 && left > state.rclose
                state.rounding_residual = left
                @info "Float32 run: rounding the heads leaves a residual ($(round(left; sigdigits = 2))) above INNER_RCLOSE ($(st.krylov.rclose)); time steps converge at that residual when solving it changes no head by more than OUTER_DVCLOSE (the listing file names them)" maxlog = 1
            end
        elseif small && res.status === :criterion
            state.confirm = true
        elseif state.converged && st.krylov.icnvgopt in (2, 3) && res.l2norm0 > 0
            state.converged = false
            state.confirm = true
        end
    end
    # Float32 with under-relaxation (T9.16): the largest correction stays the same in the same cell, so
    # its relaxed change may round to nothing.
    full = T === Float32 && ps.ur.method !== :none && lrch == lrch0 && abs(hncg - hncg0) <= 1.0e-3 * abs(hncg)
    # MF6's `xtemp` (the heads before this iteration's update) for the next backtracking
    # and for NEWTON UNDER_RELAXATION.
    nur = _newton_ur(m)
    (bt || nur) && !state.converged && save_hprev!(ps.hprev, x, ibound, ds)
    @timed_section :underrelax underrelax!(ps.ur, x, m.δ, ibound, it, state.hncg; converged = state.converged, full, rescale = ds / ds0, remainder = _remainder(m))
    if nur && !state.converged
        # npf_nur, sln_nur_has_converged (T6.2).
        adjusted, dxold, hncg_nur, lrch_nur = @timed_section :underrelax newton_ur!(ps.reducer, m, ps.hprev)
        if adjusted && dxold <= state.dvclose && abs(hncg) <= state.dvclose
            state.converged = true
            state.hncg, state.lrch = hncg_nur, lrch_nur
        end
    end
    return state.converged
end

# The inner solve of outer iteration `state.kiter`. T9.21: when it does not get to its goal, the next of `state.others` solves the same system and
# stays in use for the rest of the time step (longer: `finalize_solve`). Small corrections of a solve that ran out of iterations hide a large error, and can
# dry cells. Each takes over once per step.
function _inner_solve!(state::OuterState, ps::PicardSolver, m::NumericalModel, krylov::KrylovSolver, confirm::Bool, kw)
    solve_with(k) = _true_result(solve!(m.δ, k, m.sys.amat, m.res; kw...), ps, m, k, kw.tol)
    confirm && return solve_with(krylov)
    chosen = m isa GwfModel && isempty(state.others) && state.switched == 0  # flow, not `:auto`
    res = _jacobi_or_switching_solve!(state, ps, m, krylov, solve_with)
    state.kiter <= 1 && (state.residual0 = max(state.residual0, res.l2norm0))
    # Closures that were met while the residual stayed as large as it was (`_close`) are not enough in Float32: heads of nearly steady sections were up to 700 m off with them (T9.25). Nor for flow with a
    # preconditioner that the user chose (6 km), as long as the residual is not a tenth of the largest one at the start of a step of this period.
    unsolved = res.status === :accepted && !_close(res, krylov.settings.goal) &&
        (eltype(m) === Float32 || chosen && res.l2norm > krylov.settings.goal.reduction * state.residual0)
    return unsolved ? KrylovResult(false, res.iterations, :maxiter, res.dvmax, res.rmax, res.l2norm0, res.l2norm) : res
end

"""
    TRUE_RESIDUAL

T9.22: in Float32 the residual that a Krylov method updates can become small while that of its result stays as large as it was: heads kilometres off, with a solve that says it has
converged. So the residual of the result is computed after each solve (`_true_result`), and one that is not below `reduction` times the residual at its start has not converged, unless
that of every row is within `rows` times its rounding.
"""
const TRUE_RESIDUAL = (; reduction = 0.1, rows = 10.0)

@inline function _true_residual_term(::Type{Ta}, i, res, amat, ia, ja, δ, ibound, tol, rows) where {Ta}
    @inbounds begin
        ibound[i] > 0 || return _zeros4(Ta)
        s, c = res[i], zero(res[i])
        for ii in ia[i]:(ia[i + 1] - Int32(1))
            s, c = _sum_add(s, c, -amat[ii] * δ[ja[ii]])
        end
        r = Ta(s + c)
        return r * r, tol !== nothing && abs(r) <= rows * tol[i] ? zero(Ta) : one(Ta), Ta(res[i]) * Ta(res[i]), zero(Ta)
    end
end

_true_result(res::KrylovResult, ps::PicardSolver, m::NumericalModel, k::KrylovSolver, tol) = _true_result(eltype(m), res, ps, m, k, tol)
_true_result(::Type, res, ps, m, k, tol) = res
function _true_result(::Type{Float32}, res, ps, m, k, tol)
    (res.iterations == 0 || !isfinite(res.l2norm)) && return res
    r2, above, r02, _ = @timed_section :true_residual _mapreduce!(
        ps.reducer, m.backend, _true_residual_term, _SUM4, Int(m.conn.nodes), m.res, m.sys.amat, m.scsr.ia, m.scsr.ja, m.δ, _ibound(m), tol, Float32(TRUE_RESIDUAL.rows),
    )
    r, r0 = sqrt(r2), sqrt(r02)
    solved = above == 0 || r <= TRUE_RESIDUAL.reduction * r0
    # Nothing gained: the heads stay as they are.
    solved || r < r0 || fill!(m.δ, 0.0f0)
    return KrylovResult(res.converged && solved, res.iterations, solved ? res.status : :maxiter, res.dvmax, res.rmax, r0, solved ? min(r, r0) : r)
end

function _jacobi_or_switching_solve!(state::OuterState, ps::PicardSolver, m::NumericalModel, krylov::KrylovSolver, solve_with)
    quick = _jacobi_solve!(state, krylov.settings, solve_with)
    isnothing(quick) && return _switching_solve!(state, ps, m, krylov, solve_with)
    quick.status in (:converged, :criterion) && return quick
    res = _switching_solve!(state, ps, m, krylov, solve_with)
    return KrylovResult(res.converged, quick.iterations + res.iterations, res.status, res.dvmax, res.rmax, res.l2norm0, res.l2norm)
end

# Whether a solve got as far as it was asked to (or MF6's test stopped it: the outer iterations go on).
_reached(res::KrylovResult) = res.status in (:converged, :criterion)

# Whether a solve that ended before its goal has done something. The closures of IMS can be met by a first iteration that solves nothing.
_close(res::KrylovResult, goal::InnerGoal) = res.status === :accepted && res.l2norm <= goal.reduction * res.l2norm0

# The outer solver with preconditioner `kind`, made when first needed.
_solver!(solvers::Dict{Symbol, PicardSolver}, ps::PicardSolver, kind::Symbol) = get!(() -> with_preconditioner(ps, kind), solvers, kind)

function _switching_solve!(state::OuterState, ps::PicardSolver, m::NumericalModel, krylov::KrylovSolver, solve_with)
    isempty(state.others) && return solve_with(krylov)
    k = krylov.settings
    tried = [k.preconditioner]
    # The next one of this solve. MF6's ILU0 is slow on a GPU: for flow only where nothing else gets near the solution, and the others need not be quick then.
    next() = findfirst(!in(tried), state.others)
    slow(i) = m isa GwfModel && state.others[i] === :ilu0
    # Fewer iterations while another one can take over in this solve.
    limited(s::KrylovSolver) = (i = next(); isnothing(i) || slow(i)) ? s : _with_settings(s, _with(s.settings; maxiter = min(s.settings.maxiter, _switch_iterations(m, s.settings.preconditioner))))
    close(r) = _close(r, k.goal)
    res = solve_with(limited(krylov))
    (_reached(res) || !isfinite(res.l2norm0)) && return res
    # The closures of IMS are met: good enough, except where AMG can do better.
    close(res) && first(state.others) !== :amg && return res
    best, bestres, iterations = krylov, res, res.iterations
    while (i = next(); !isnothing(i) && !(slow(i) && close(bestres)))
        kind = popat!(state.others, i)
        new = _solver!(state.solvers, ps, kind)
        push!(tried, kind)
        k2 = new.settings.krylov
        with_new(s::KrylovSettings) = _with(s; k2.preconditioner, k2.precond_options, goal = InnerGoal(k2.goal.factor, k2.goal.reduction, s.goal.dvmin))
        res = solve_with(limited(_with_settings(new.krylov, with_new(k))))
        iterations += res.iterations
        # (The norm may be NaN: the one before broke down.)
        if _reached(res) || res.converged && !bestres.converged || (isfinite(res.l2norm) && !(res.l2norm >= bestres.l2norm))
            best, bestres = _with_settings(new.krylov, with_new(k)), res
            state.krylov = _with_settings(new.krylov, with_new(state.krylov.settings))
            state.switched = state.kiter
        end
        _reached(res) && break
    end
    if last(tried) !== best.settings.preconditioner
        # The last one did not come closest: the correction of the best.
        res = solve_with(best)
        iterations += res.iterations
    end
    return KrylovResult(res.converged, iterations, res.status, res.dvmax, res.rmax, res.l2norm0, res.l2norm)
end

# After how many inner iterations another preconditioner may take over.
# Transport: AMG gets there soon or, on some advective matrices, not at all.
_switch_iterations(::NumericalModel, kind::Symbol) = kind === :amg ? AUTO_ITERATIONS : typemax(Int)
# Float32 with cells that dry or rewet: not before INNER_MAXIMUM. Which cells convert depends on every iterate, and a head at the threshold on its
# rounding (ex-gwf-nwt-p02b: with AMG one cell does not rewet, docs/dev/precision.md), so the preconditioner stays while it converges.
_switch_iterations(m::GwfModel{T}, ::Symbol) where {T} = T === Float32 && !isnothing(m.wd) ? typemax(Int) : AUTO_ITERATIONS

# sln_backtracking at the start of outer iteration `it`, after the formulation at the
# current heads. Every MF6 `sln_buildsystem` runs `npf_cf` and so the wetting and drying
# (T6.1): once for each backtracking formulation, and again for the formulation of the
# solve, which here is the last backtracking one unless that second `wetdry!` changed
# IBOUND (only models with convertible cells have `m.wd`).
function _backtracking!(state::OuterState, ps::PicardSolver, m::NumericalModel, it::Integer, scale)
    st = ps.settings
    ims = st.ims
    reformulate() = begin
        _wets(m) && @timed_section :assembly wetdry!(m, it)
        @timed_section :assembly formulate!(m; symmetric = st.symmetric, terms = false, scale, jac = false)
    end
    rec, state.res_prev = backtrack!(
        reformulate, ps.reducer, _dependent(m), ps.hprev, m.res, _ibound(m), it, state.res_prev;
        numtrack = ims.backtracking_number, btol = ims.backtracking_tolerance, breduc = ims.backtracking_reduction_factor,
        res_lim = ims.backtracking_residual_limit, dvclose = state.dvclose,
    )
    push!(state.backtracking, rec)
    if _wets(m) && @timed_section(:assembly, wetdry!(m, it))
        @timed_section :assembly formulate!(m; symmetric = st.symmetric, terms = false, scale)
    end
    return nothing
end

"""
    solve_timestep!(ps::PicardSolver, m::NumericalModel, kstp) -> OuterResult

Run the outer iterations of the current time step (`sln_ca`; see the header of
src/solver/picard.jl) on the offset heads `m.h` (a transport model: the concentrations), after `start_timestep!`: up to
OUTER_MAXIMUM calls of `outer_iteration!`. `kstp` is the time step number of the period
(for `ims_epfact`).
"""
function solve_timestep!(ps::PicardSolver, m::NumericalModel, kstp::Integer)
    state = OuterState(ps)
    for _ in 1:ps.settings.maxiter
        (outer_iteration!(state, ps, m, kstp) || state.diverged) && break
    end
    return OuterResult(state)
end
