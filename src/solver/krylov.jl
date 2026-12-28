# Linear solvers for the correction solve `A·δ = res` (PLAN.md section 3.7, rule 3): PCG
# and BiCGSTAB with a Jacobi preconditioner, IMS scaling and the IMS inner convergence
# tests. Ports, from ImsLinearBase.f90 and ImsLinear.f90:
#
# - `ims_base_cg`: preconditioned CG. MF6 runs it on `A` itself, whose active block is
#   negative definite. We run it on `S·A` with `S = diag(sign(a_nn))`, i.e. on `−A` for
#   the active rows (SPD for a symmetric problem) and on the identity rows of constant
#   heads as they are. In exact arithmetic the iterates are those of MF6 for the
#   correction solve (the constant-head residual is zero); unlike MF6's form it is also
#   PCG proper when some rows have a positive diagonal.
# - `ims_base_bcgs`: BiCGSTAB, right-preconditioned, as in MF6 (no sign change).
# - `ims_base_scale`: SCALING_METHOD DIAGONAL (`a_nm/√|a_nn·a_mm|`) and L2NORM (row
#   then column 2-norms), applied on the fly as row and column factors (the matrix is not
#   modified). As in MF6, CG tests the scaled `δ` and residual and BiCGSTAB the unscaled
#   ones (`tv·DSCALE`, `r/DSCALE`, with DSCALE the row factor also for L2NORM);
#   `L2NORM0` is the scaled initial residual norm in both.
# - `ims_base_testcnvg` and `ims_base_epfact`: inner convergence (INNER_DVCLOSE,
#   INNER_RCLOSE with the options of `rclose_option`), and the stagnation exits of the two
#   solvers (`is_close` on rho, alpha, omega; `rho == 0`, `rho·omega == 0`).
# - `ims_base_residual` for NUMBER_ORTHOGONALIZATIONS (recompute the residual every
#   `north` iterations).
#
# Jacobi (the default of `KrylovSettings(; ...)`) is fused into the update kernels
# (`_precond`). Other preconditioners (`KrylovSettings(; preconditioner)`,
# src/solver/precond/) are set up by `precond_setup!` and applied by `precond_apply!`
# between non-fused kernels. IMS's ILU0, MILU0 and ILUT (`resolve_ipc`) map to
# `DEFAULT_PRECONDITIONER` (`:mc_ilu0`, T4.4) unless a preconditioner is chosen
# (`KrylovSettings(::ImsSpec)`). REORDERING_METHOD only changes the ILU factors
# in MF6 and is ignored.
#
# Precision: vectors in `Ts`, the preconditioner in `Tp`, and every dot product and norm
# accumulated in `Ta` (Float64 when the backend has it, otherwise `Ts` with pairwise tree
# summation; rule 4) by a two-stage device reduction. The scalars (alpha, beta, omega) and
# the convergence tests are Float64 on the host; one small device-to-host copy per
# reduction (2 per CG iteration, 3 per BiCGSTAB iteration).

# ---------------------------------------------------------------------------------------
# Device reductions

# Work-group size and number of values reduced at once (every reduction carries 4 values;
# unused ones are zero). The local arrays are sized for _RED_WG = 256, and the
# kernels write `@localmem eltype(partials) (256, 4)` literally (`@localmem` with the element type
# in a kernel-local variable fails at run time on KA 0.10's POCL backend ("undefined
# variable")).
const _RED_WG = 256
const _RED_K = 4

struct _SumOp end
struct _MaxAbsOp end
# Like _MaxAbsOp, and the reduction also returns the index of the value (only as the first
# of the 4 ops): the first index of largest magnitude, 0 when every value is zero
# (sln_get_dxmax `lrch`, ims_base_testcnvg `locdv`; for the IMS convergence tables).
struct _ArgMaxAbsOp end

@inline _combine(::_SumOp, a, b) = a + b
# Signed value of largest magnitude (the first one on ties); NaN propagates, so a
# diverged vector is never reported as converged.
@inline _combine(::Union{_MaxAbsOp, _ArgMaxAbsOp}, a, b) = (abs(b) > abs(a) || isnan(b)) ? b : a

# Whether (b, ib) replaces (a, ia) in an argmax: larger magnitude, or equal magnitude at a
# lower index (the tree does not visit the indices in order), or the first NaN. Nonzero
# values always carry their index, zeros carry 0.
@inline _argmax_takes(a, ia, b, ib) = (isnan(b) && !isnan(a)) || abs(b) > abs(a) || (abs(b) == abs(a) && 0 < ib < ia)

const _SUM4 = (_SumOp(), _SumOp(), _SumOp(), _SumOp())

@inline function _tree_step!(shared, sloc, ops, li, s)
    if li <= s
        @inbounds begin
            if ops[1] isa _ArgMaxAbsOp
                if _argmax_takes(shared[li, 1], sloc[li], shared[li + s, 1], sloc[li + s])
                    shared[li, 1] = shared[li + s, 1]
                    sloc[li] = sloc[li + s]
                end
            else
                shared[li, 1] = _combine(ops[1], shared[li, 1], shared[li + s, 1])
            end
            shared[li, 2] = _combine(ops[2], shared[li, 2], shared[li + s, 2])
            shared[li, 3] = _combine(ops[3], shared[li, 3], shared[li + s, 3])
            shared[li, 4] = _combine(ops[4], shared[li, 4], shared[li + s, 4])
        end
    end
    return nothing
end

@inline function _store4!(shared, li, v)
    @inbounds begin
        shared[li, 1] = v[1]
        shared[li, 2] = v[2]
        shared[li, 3] = v[3]
        shared[li, 4] = v[4]
    end
    return nothing
end

@inline _zeros4(::Type{Ta}) where {Ta} = (zero(Ta), zero(Ta), zero(Ta), zero(Ta))

# Pairwise tree over the `_RED_WG` slots of a work group, with a barrier after each level
# (every work item runs the same number of levels); on return slot 1 holds the result.
# `@synchronize` is a plain barrier call in KA 0.10, so it may sit in a loop of a helper.
@inline function _tree_reduce!(shared, sloc, ops, li)
    s = _RED_WG >> 1
    while s >= 1
        _tree_step!(shared, sloc, ops, li, s)
        @synchronize
        s >>= 1
    end
    return nothing
end

# Stage 1: work item `i` evaluates `f(Ta, i, args...)` (which may also write vectors) and
# returns 4 values in `Ta`; each work group reduces them in local memory (a pairwise tree)
# into one column of `partials` (4 × groups), and for an `_ArgMaxAbsOp` the index of the
# first value into `ploc`.
@kernel function mapreduce_kernel!(partials, ploc, f, ops, len, goff, args)
    Ta = eltype(partials)
    shared = @localmem eltype(partials) (256, 4)
    sloc = @localmem Int32 (256,)
    i = @index(Global, Linear)
    li = @index(Local, Linear)
    vals = i <= len ? f(Ta, i, args...) : _zeros4(Ta)
    _store4!(shared, li, vals)
    if ops[1] isa _ArgMaxAbsOp
        @inbounds sloc[li] = vals[1] != zero(Ta) ? i % Int32 : Int32(0)
    end
    @synchronize
    _tree_reduce!(shared, sloc, ops, li)
    if li == 1
        g = @index(Group, Linear) + goff
        @inbounds for k in 1:_RED_K
            partials[k, g] = shared[1, k]
        end
        if ops[1] isa _ArgMaxAbsOp
            @inbounds ploc[g] = sloc[1]
        end
    end
end

@inline function _fold_partials(partials, ploc, ops, li, ngroups)
    Ta = eltype(partials)
    a1, a2, a3, a4 = _zeros4(Ta)
    l1 = Int32(0)
    g = li
    @inbounds while g <= ngroups
        if ops[1] isa _ArgMaxAbsOp
            if _argmax_takes(a1, l1, partials[1, g], ploc[g])
                a1 = partials[1, g]
                l1 = ploc[g]
            end
        else
            a1 = _combine(ops[1], a1, partials[1, g])
        end
        a2 = _combine(ops[2], a2, partials[2, g])
        a3 = _combine(ops[3], a3, partials[3, g])
        a4 = _combine(ops[4], a4, partials[4, g])
        g += _RED_WG
    end
    return (a1, a2, a3, a4), l1
end

# Stage 2: one work group reduces the columns of `partials` into `out` (4 values), and
# `ploc` into `outloc[1]` for an `_ArgMaxAbsOp`. `post` (T4.5) then maps the 4 values on the
# device (`_post`), e.g. to the step length of a Krylov iteration, and may store scalars in
# the device vectors `sa` (in `Ta`) and `ss` (in the Krylov type) for later kernels.
@kernel function finalize_reduction_kernel!(out, outloc, @Const(partials), @Const(ploc), ops, ngroups, post, sa, ss)
    shared = @localmem eltype(partials) (256, 4)
    sloc = @localmem Int32 (256,)
    li = @index(Local, Linear)
    vals, loc = _fold_partials(partials, ploc, ops, li, ngroups)
    _store4!(shared, li, vals)
    if ops[1] isa _ArgMaxAbsOp
        @inbounds sloc[li] = loc
    end
    @synchronize
    _tree_reduce!(shared, sloc, ops, li)
    if li == 1
        r = @inbounds _post(post, (shared[1, 1], shared[1, 2], shared[1, 3], shared[1, 4]), sa, ss)
        @inbounds for k in 1:_RED_K
            out[k] = r[k]
        end
        if ops[1] isa _ArgMaxAbsOp
            @inbounds outloc[1] = sloc[1]
        end
    end
end

# Single pass (T4.7): stage 1 as `mapreduce_kernel!`, then lane 1 of each work group counts
# the finished groups in `count[1]` (an atomic add, which also orders its write of
# `partials`), and the last of the `ng` groups of this launch finalises as
# `finalize_reduction_kernel!` over all `gtotal` columns (with `goff` columns from earlier
# stage-1 launches) and resets the counter. One kernel instead of two; bitwise the same
# result (same tree, same fold).
@kernel function mapreduce_last_kernel!(
        partials, ploc, count, out, outloc, f, ops, len, goff, ng, gtotal, post, sa, ss, args,
    )
    Ta = eltype(partials)
    shared = @localmem eltype(partials) (256, 4)
    sloc = @localmem Int32 (256,)
    islast = @localmem Int32 (1,)
    i = @index(Global, Linear)
    li = @index(Local, Linear)
    vals = i <= len ? f(Ta, i, args...) : _zeros4(Ta)
    _store4!(shared, li, vals)
    if ops[1] isa _ArgMaxAbsOp
        @inbounds sloc[li] = vals[1] != zero(Ta) ? i % Int32 : Int32(0)
    end
    @synchronize
    _tree_reduce!(shared, sloc, ops, li)
    if li == 1
        g = @index(Group, Linear) + goff
        @inbounds for k in 1:_RED_K
            partials[k, g] = shared[1, k]
        end
        if ops[1] isa _ArgMaxAbsOp
            @inbounds ploc[g] = sloc[1]
        end
        done = Atomix.@atomic count[1] += Int32(1)
        @inbounds islast[1] = done == ng ? Int32(1) : Int32(0)
    end
    @synchronize
    if @inbounds(islast[1]) == Int32(1)
        fv, loc = _fold_partials(partials, ploc, ops, li, gtotal)
        _store4!(shared, li, fv)
        if ops[1] isa _ArgMaxAbsOp
            @inbounds sloc[li] = loc
        end
        @synchronize
        _tree_reduce!(shared, sloc, ops, li)
        if li == 1
            r = @inbounds _post(post, (shared[1, 1], shared[1, 2], shared[1, 3], shared[1, 4]), sa, ss)
            @inbounds for k in 1:_RED_K
                out[k] = r[k]
            end
            if ops[1] isa _ArgMaxAbsOp
                @inbounds outloc[1] = sloc[1]
            end
            @inbounds count[1] = Int32(0)
        end
    end
end

# Post-reduction maps (lane 1 of the finalisation; `sa` in `Ta`, `ss` in `Ts`).
struct _NoPost end
@inline _post(::_NoPost, v, sa, ss) = v

# rho = v[K] (the next CG / BiCGSTAB rho), kept in `sa[1]`.
struct _SetRho{K} end
@inline function _post(::_SetRho{K}, v, sa, ss) where {K}
    @inbounds sa[1] = v[K]
    return v
end

# CG step length alpha = rho / (p·q) (ims_base_cg), and BiCGSTAB's rho / (dhat·v): `sa[2]`,
# `ss[2]`; returns (p·q, alpha, 0, 0).
struct _AlphaPost end
@inline function _post(::_AlphaPost, v, sa, ss)
    @inbounds begin
        a = _safe_div(sa[1], v[1])
        sa[2] = a
        ss[2] = convert(eltype(ss), a)
        return (v[1], a, zero(a), zero(a))
    end
end

# The residual measure of the inner test (`ims_testcnvg`): the largest residual or the L2 norm. With row
# tolerances (T9.17, `tol` of `solve!`) `rmax` leaves out the rows within theirs, and an L2 norm
# counts as zero when all rows are.
@inline _tested_residual(icnvgopt, rmax, l2norm, rowtol::Bool) = icnvgopt < 2 || (rowtol && rmax == zero(rmax)) ? rmax : l2norm

# CG with a preconditioner other than Jacobi (T4.7): the inner convergence test of the
# update's reduction (deltax, rmax, |r|², 0), as the host runs it (`ims_testcnvg`, and a zero
# residual), in `Ta`; `sa[4]` = 1 when the iterations stop here, so that the preconditioner
# application that follows can skip its work (`_precond_apply_dot!`; its result is not used).
# Returns (deltax, rmax, |r|², stop).
struct _CgStopPost{Ta}
    icnvgopt::Int32
    dvclose::Ta
    rclose::Ta
    l2norm0::Ta
    epfact::Ta
    rowtol::Bool
    goal::InnerGoal{Ta}
end
@inline function _post(p::_CgStopPost, v, sa, ss)
    @inbounds begin
        l2 = sqrt(v[3])
        rc = _tested_residual(p.icnvgopt, v[2], l2, p.rowtol)
        ic = ims_testcnvg(p.icnvgopt, 1, v[1], rc, p.l2norm0, p.epfact, p.dvclose, p.rclose)
        ic = _goal_testcnvg(p.goal, ic, p.icnvgopt, 1, v[1], rc, p.l2norm0, p.epfact, p.dvclose, p.rclose, l2, p.l2norm0)
        stop = ic != 0 || (p.rowtol ? l2 : rc) == zero(rc) ? one(eltype(sa)) : zero(eltype(sa))
        sa[4] = stop
        return (v[1], v[2], v[3], stop)
    end
end

# Clears the stop flag `sa[4]` (initial reduction of CG).
struct _ClearStop end
@inline function _post(::_ClearStop, v, sa, ss)
    @inbounds sa[4] = zero(eltype(sa))
    return v
end

@inline function _clear_stop(i, sa)
    @inbounds sa[4] = zero(eltype(sa))
    return nothing
end

# BiCGSTAB omega = (t·q) / (t·t): `sa[3]`, `ss[3]`; returns (t·q, t·t, omega, q·q).
struct _OmegaPost end
@inline function _post(::_OmegaPost, v, sa, ss)
    @inbounds begin
        w = _safe_div(v[1], v[2])
        sa[3] = w
        ss[3] = convert(eltype(ss), w)
        return (v[1], v[2], w, v[3])
    end
end

"""
    Reducer{Ta}

Device buffers for fused map-reductions of up to 4 values over vectors of up to `len`
entries, accumulated in `Ta` (PLAN.md section 3.7, rule 4): a pairwise tree in each work
group, then one work group over the group results. With an argmax as the first operation
it also returns the index of the first value. `Reducer(backend, len, Ta)`.
"""
struct Reducer{Ta, MA <: AbstractMatrix{Ta}, VA <: AbstractVector{Ta}, VI <: AbstractVector{Int32}, VJ <: AbstractVector{Int32}}
    partials::MA
    out::VA
    ploc::VI
    outloc::VJ
    host::Vector{Ta}
    hostloc::Vector{Int32}
    mapped::Bool
    count::VI
end

# `out` and `outloc` alias `host` and `hostloc` where the backend maps host memory
# (`host_mapped_zeros`), so reading a result needs no device-to-host copy.
function Reducer(backend::Backend, len::Integer, ::Type{Ta}) where {Ta}
    ng = cld(len, _RED_WG) + 1  # + 1: room for reductions split over kernels (`_reduce_stage1!`)
    partials = KernelAbstractions.zeros(backend, Ta, _RED_K, ng)
    ploc = KernelAbstractions.zeros(backend, Int32, ng)
    count = KernelAbstractions.zeros(backend, Int32, 1)
    mo = host_mapped_zeros(backend, Ta, _RED_K)
    ml = host_mapped_zeros(backend, Int32, 1)
    if isnothing(mo) || isnothing(ml)
        out = KernelAbstractions.zeros(backend, Ta, _RED_K)
        outloc = KernelAbstractions.zeros(backend, Int32, 1)
        return Reducer(partials, out, ploc, outloc, zeros(Ta, _RED_K), zeros(Int32, 1), false, count)
    end
    return Reducer(partials, mo[1], ploc, ml[1], mo[2], ml[2], true, count)
end

# Adapt: a Reducer is scratch space, so a new one is made on the target backend.
Adapt.adapt_structure(to, r::Reducer{Ta}) where {Ta} =
    Reducer(get_backend(adapt(to, r.partials)), (size(r.partials, 2) - 1) * _RED_WG, Ta)

"""
    accumulation_type(backend, Ts) -> Type

The type of dot products and norms (PLAN.md section 3.7, rule 4): `Float64` when the
backend supports it, otherwise `Ts` (with pairwise summation).
"""
accumulation_type(backend::Backend, ::Type{Ts}) where {Ts} = supports_float64(backend) ? Float64 : Ts

# Launch `f(Ta, i, args...)` for i in 1:len and reduce its 4 results with `ops`; return
# them on the host as a 4-tuple of Float64 (one synchronisation and one 4-value copy).
function _mapreduce!(red::Reducer{Ta}, backend, f, ops, len, args...) where {Ta}
    _launch_reduction!(red, backend, f, ops, len, args...) || return (0.0, 0.0, 0.0, 0.0)
    red.mapped || copyto!(red.host, red.out)
    h = red.host
    return (Float64(h[1]), Float64(h[2]), Float64(h[3]), Float64(h[4]))
end

# The same with `ops[1] isa _ArgMaxAbsOp`: returns `(values, index)`, the index of the
# first value (0 when it is zero).
function _mapreduce_loc!(red::Reducer, backend, f, ops::Tuple{_ArgMaxAbsOp, Vararg}, len, args...)
    vals = _mapreduce!(red, backend, f, ops, len, args...)
    len > 0 || return vals, 0
    red.mapped || copyto!(red.hostloc, red.outloc)
    return vals, Int(red.hostloc[1])
end

function _launch_reduction!(red::Reducer, backend, f, ops, len, args...)
    _reduce_async!(red, backend, f, ops, len, args...) || return false
    KernelAbstractions.synchronize(backend)
    return true
end

# Launch the two stages without waiting (T4.5): the result is read later with
# `_reduced(red)` after a synchronisation. `post`, `sa`, `ss`: see `finalize_reduction_kernel!`.
# Returns false (nothing launched) when `len == 0`.
function _reduce_async!(red::Reducer, backend, f, ops, len, args...; post = _NoPost(), sa = red.out, ss = red.out)
    ng = cld(len, _RED_WG)
    ng <= size(red.partials, 2) || throw(ArgumentError("reduction over $len entries exceeds the Reducer"))
    ng == 0 && return false
    _reduce_last!(red, backend, 0, f, ops, len, post, sa, ss, args...)
    return true
end

# Stage 1 into the columns after `goff` and the finalisation over all `goff + ng` columns
# in one kernel (`mapreduce_last_kernel!`), or only the finalisation when `len == 0`.
function _reduce_last!(red::Reducer, backend, goff::Integer, f, ops, len, post, sa, ss, args...)
    ng = cld(len, _RED_WG)
    goff + ng <= size(red.partials, 2) || throw(ArgumentError("reduction over $len entries exceeds the Reducer"))
    ng == 0 && return _finalize_async!(red, backend, ops, goff, post, sa, ss)
    mapreduce_last_kernel!(backend, _RED_WG)(
        red.partials, red.ploc, red.count, red.out, red.outloc, f, ops, len, Int32(goff), Int32(ng), Int32(goff + ng), post, sa,
        ss, args; ndrange = ng * _RED_WG,
    )
    return nothing
end

_finalize_async!(red::Reducer, backend, ops, ng, post, sa, ss) =
    finalize_reduction_kernel!(backend, _RED_WG)(red.out, red.outloc, red.partials, red.ploc, ops, ng, post, sa, ss; ndrange = _RED_WG)

# Stage 1 into the partial columns `goff + 1 : goff + cld(len, _RED_WG)` (several kernels
# feeding one reduction, e.g. one per colour); returns the number of columns written.
function _reduce_stage1!(red::Reducer, backend, goff::Integer, f, ops, len, args...)
    ng = cld(len, _RED_WG)
    goff + ng <= size(red.partials, 2) || throw(ArgumentError("reduction over $len entries exceeds the Reducer"))
    ng == 0 && return 0
    mapreduce_kernel!(backend, _RED_WG)(red.partials, red.ploc, f, ops, len, Int32(goff), args; ndrange = ng * _RED_WG)
    return ng
end

# The 4 values of the last reduction of `red`, on the host (after a synchronisation).
function _reduced(red::Reducer)
    red.mapped || copyto!(red.host, red.out)
    h = red.host
    return (Float64(h[1]), Float64(h[2]), Float64(h[3]), Float64(h[4]))
end

@kernel function map_kernel!(f, len, args)
    i = @index(Global, Linear)
    if i <= len
        f(i, args...)
    end
end

_map!(backend, f, len, args...) = (len > 0 && map_kernel!(backend, _WG)(f, len, args; ndrange = len); nothing)

@inline _dot_term(::Type{Ta}, i, x, y) where {Ta} = @inbounds (Ta(x[i]) * Ta(y[i]), zero(Ta), zero(Ta), zero(Ta))
@inline _maxabs_term(::Type{Ta}, i, x) where {Ta} = @inbounds (Ta(x[i]), zero(Ta), zero(Ta), zero(Ta))

"""
    device_dot(x, y; Ta = accumulation_type(backend, eltype(x))) -> Float64
    device_maxabs(x; Ta) -> Float64

`x·y` and `max |x|` of device vectors as device reductions accumulated in `Ta`
(convenience functions that allocate a `Reducer`).
"""
function device_dot(x, y; Ta = accumulation_type(get_backend(x), eltype(x)))
    backend = get_backend(x)
    red = Reducer(backend, length(x), Ta)
    return _mapreduce!(red, backend, _dot_term, _SUM4, length(x), x, y)[1]
end

function device_maxabs(x; Ta = accumulation_type(get_backend(x), eltype(x)))
    backend = get_backend(x)
    red = Reducer(backend, length(x), Ta)
    ops = (_MaxAbsOp(), _SumOp(), _SumOp(), _SumOp())
    return abs(_mapreduce!(red, backend, _maxabs_term, ops, length(x), x)[1])
end

"""
    device_argmaxabs(x; Ta) -> (value, index)

The signed value of largest magnitude of a device vector and its first index (0 when `x`
is all zero), as `sln_get_dxmax` finds `hncg` and `lrch`; a device reduction.
"""
function device_argmaxabs(x; Ta = accumulation_type(get_backend(x), eltype(x)))
    backend = get_backend(x)
    red = Reducer(backend, length(x), Ta)
    ops = (_ArgMaxAbsOp(), _SumOp(), _SumOp(), _SumOp())
    vals, loc = _mapreduce_loc!(red, backend, _maxabs_term, ops, length(x), x)
    return vals[1], loc
end

# ---------------------------------------------------------------------------------------
# Settings

"""
    KrylovSettings(; method = :cg, maxiter = 50, dvclose = 1e-3, rclose = 0.1,
                   rclose_option = :infinity_norm, north = 0, scaling = :none,
                   preconditioner = :jacobi, precond_options = (;), goal = InnerGoal())
    KrylovSettings(ims::ImsSpec; preconditioner = :auto, precond_options = (;))

Inner solver settings (host): `method` (`:cg` or `:bicgstab`, IMS LINEAR_ACCELERATION),
`maxiter` (INNER_MAXIMUM), `dvclose` (INNER_DVCLOSE), `rclose` (INNER_RCLOSE),
`rclose_option` (`:infinity_norm`, `:strict`, `:l2norm`, `:relative`,
`:l2norm_relative`: `ims_base_testcnvg` options 0–4), `north`
(NUMBER_ORTHOGONALIZATIONS), `scaling` (`:none`, `:diagonal`, `:l2norm`;
SCALING_METHOD), `preconditioner` (one of `PRECONDITIONERS`: `:jacobi`, `:chebyshev`,
`:mc_sgs`, `:mc_ilu0`, `:ilu0`, `:amg`; a ModflowGPU option, not in IMS) and `precond_options` (a
NamedTuple of keywords for its constructor, see `build_preconditioner`), and `goal` (T9.21, `InnerGoal`: how far
a solve goes on after it has met the closures; from an `ImsSpec` `inner_goal`, else MF6's test).

From an `ImsSpec` (with its COMPLEXITY defaults already applied by the loader), IMS's
preconditioner (`resolve_ipc`: ILU0, MILU0 when RELAXATION_FACTOR > 0, ILUT/MILUT when
PRECONDITIONER_LEVELS > 0) is replaced by `preconditioner`; `:auto` (the default) is
`DEFAULT_PRECONDITIONER` (`:mc_ilu0`), logged once per session: as a message for ILU0
and for preconditioners that come from the COMPLEXITY defaults only, as a warning when
PRECONDITIONER_LEVELS or RELAXATION_FACTOR were given (their fill levels and relaxation
are not used). REORDERING_METHOD is ignored
with a logged message. See
docs/dev/mf6_notes.md (IMS linear solver mapping).
"""
struct KrylovSettings
    method::Symbol
    maxiter::Int
    dvclose::Float64
    rclose::Float64
    icnvgopt::Int
    north::Int
    scaling::Symbol
    preconditioner::Symbol
    precond_options::NamedTuple
    goal::InnerGoal{Float64}
end

const _RCLOSE_OPTIONS = (:infinity_norm, :strict, :l2norm, :relative, :l2norm_relative)

function KrylovSettings(;
        method::Symbol = :cg, maxiter::Integer = 50, dvclose::Real = 1.0e-3, rclose::Real = 0.1,
        rclose_option::Symbol = :infinity_norm, north::Integer = 0, scaling::Symbol = :none,
        preconditioner::Symbol = :jacobi, precond_options::NamedTuple = (;),
        goal::InnerGoal = InnerGoal(),
    )
    preconditioner in (PRECONDITIONERS..., :tridiagonal) ||
        throw(ArgumentError("unknown preconditioner $preconditioner (expected one of $(PRECONDITIONERS))"))
    method in (:cg, :bicgstab) || throw(ArgumentError("unknown linear acceleration $method (expected :cg or :bicgstab)"))
    scaling in (:none, :diagonal, :l2norm) || throw(ArgumentError("unknown scaling method $scaling"))
    icnvgopt = findfirst(==(rclose_option), _RCLOSE_OPTIONS)
    isnothing(icnvgopt) && throw(ArgumentError("unknown rclose option $rclose_option (expected one of $(_RCLOSE_OPTIONS))"))
    maxiter >= 1 || throw(ArgumentError("inner maximum must be >= 1"))
    north >= 0 || throw(ArgumentError("number of orthogonalizations must be >= 0"))
    # ImsLinear.f90 imslinear_ar: RCLOSE must be > 0 except for RELATIVE_RCLOSE.
    (rclose > 0 || (rclose == 0 && rclose_option === :relative)) ||
        throw(ArgumentError("INNER_RCLOSE must be > 0"))
    preconditioner === :jacobi && !isempty(precond_options) &&
        throw(ArgumentError("the Jacobi preconditioner has no options (got $(keys(precond_options)))"))
    return KrylovSettings(
        method, Int(maxiter), Float64(dvclose), Float64(rclose), icnvgopt - 1, Int(north), scaling, preconditioner, precond_options, goal,
    )
end

# A copy of `k` with some fields replaced (keywords as the field names).
_with(k::KrylovSettings; kw...) = KrylovSettings((get(kw, f, getfield(k, f)) for f in fieldnames(KrylovSettings))...)

"""
    ims_preconditioner(levels, relax) -> Symbol

MF6's preconditioner for PRECONDITIONER_LEVELS and RELAXATION_FACTOR
(ImsLinearSettings.f90 `resolve_ipc`): `:ilu0`, `:milu0`, `:ilut` or `:milut`.
"""
ims_preconditioner(levels, relax) = levels > 0 ? (relax > 0 ? :milut : :ilut) : (relax > 0 ? :milu0 : :ilu0)

# Whether the options that make IMS's preconditioner more than ILU0 (PRECONDITIONER_LEVELS
# > 0 for ILUT, RELAXATION_FACTOR > 0 for MILU) all come from the COMPLEXITY defaults,
# i.e. none of them is given as a keyword (`ImsSpec.given`).
function _precond_from_complexity(ims::ImsSpec)
    ims.preconditioner_levels > 0 && "PRECONDITIONER_LEVELS" in ims.given && return false
    ims.relaxation_factor > 0 && "RELAXATION_FACTOR" in ims.given && return false
    return true
end

# Log id of a once-per-session message (`maxlog = 1`): the message itself. With the
# default id (the call site) `maxlog` counted per call site, so a message for another
# preconditioner of a later model in the same process was suppressed (T5.4).
_log_id(msg::AbstractString) = Symbol(msg)

function KrylovSettings(ims::ImsSpec; preconditioner::Symbol = :auto, precond_options::NamedTuple = (;))
    pc = ims_preconditioner(ims.preconditioner_levels, ims.relaxation_factor)
    goal = inner_goal(preconditioner)
    if preconditioner === :auto
        preconditioner = resolve_preconditioner(preconditioner)
        msg = "IMS preconditioner $(uppercase(String(pc))) is replaced by $preconditioner (multicolour ILU0: red–black on DIS grids, greedy colouring on DISV and DISU and with XT3D; the default, see the `preconditioner` option)"
        # ILU0 maps to ILU0 in another ordering; MILU0 / ILUT / MILUT lose their options:
        # a warning when those were given explicitly, a message when they come from the
        # COMPLEXITY defaults only (e.g. ILUT of COMPLEXITY COMPLEX). Logged once per session
        # and message (`_log_id`).
        if pc === :ilu0 || _precond_from_complexity(ims)
            @info msg ims.file maxlog = 1 _id = _log_id("info: " * msg)
        else
            @warn msg ims.file maxlog = 1 _id = _log_id("warn: " * msg)
        end
    else
        msg = "IMS preconditioner $(uppercase(String(pc))) replaced by the ModflowGPU preconditioner $preconditioner"
        @info msg ims.file maxlog = 1 _id = _log_id(msg)
    end
    ims.reordering_method === :none ||
        @info "IMS REORDERING_METHOD $(uppercase(String(ims.reordering_method))) has no effect with the $preconditioner preconditioner" ims.file
    # As in MF6 this is allowed, but L2NORM scaling makes the scaled matrix nonsymmetric.
    ims.linear_acceleration === :cg && ims.scaling_method === :l2norm &&
        @warn "IMS SCALING_METHOD L2NORM with LINEAR_ACCELERATION CG: the scaled matrix is not symmetric, CG may not converge" ims.file
    return KrylovSettings(;
        method = ims.linear_acceleration, maxiter = ims.inner_maximum, dvclose = ims.inner_dvclose,
        rclose = ims.inner_rclose, rclose_option = ims.rclose_option, north = ims.number_orthogonalizations,
        scaling = ims.scaling_method, preconditioner, precond_options, goal,
    )
end

"""
    ims_epfact(icnvgopt, kstp) -> Float64

Factor applied to the initial L2 norm in the inner convergence test
(ImsLinearBase.f90 `ims_base_epfact`): 0.01 (first time step) or 0.1 for L2NORM_RCLOSE,
1e-4 for L2NORM_RELATIVE_RCLOSE, 1 otherwise. MF6 writes 0.01 and 0.10 as default-real
(single-precision) literals, so the values are `Float64(0.01f0)` and `Float64(0.10f0)`.
"""
function ims_epfact(icnvgopt::Integer, kstp::Integer)
    icnvgopt == 2 && return kstp == 1 ? Float64(0.01f0) : Float64(0.1f0)
    icnvgopt == 4 && return 1.0e-4
    return 1.0
end

"""
    ims_testcnvg(icnvgopt, iiter, dvmax, rmax, rmax0, epfact, dvclose, rclose) -> Int

The IMS inner convergence test (ImsLinearBase.f90 `ims_base_testcnvg`): 1 converged, −1
stop without convergence (STRICT after the first iteration; the relative criteria), 0
continue. `rmax` is the infinity norm of the residual for options 0 and 1 and its L2
norm for options 2–4; `rmax0` is the initial L2 norm.
"""
function ims_testcnvg(icnvgopt, iiter, dvmax, rmax, rmax0, epfact, dvclose, rclose)
    if icnvgopt == 0
        abs(dvmax) <= dvclose && abs(rmax) <= rclose && return 1
    elseif icnvgopt == 1
        abs(dvmax) <= dvclose && abs(rmax) <= rclose && return iiter == 1 ? 1 : -1
    elseif icnvgopt == 2
        (abs(dvmax) <= dvclose || rmax <= rclose) && return 1
        rmax <= rmax0 * epfact && return -1
    elseif icnvgopt == 3
        abs(dvmax) <= dvclose && return 1
        rmax <= rmax0 * rclose && return -1
    elseif icnvgopt == 4
        abs(dvmax) <= dvclose && rmax <= rclose && return 1
        rmax <= rmax0 * epfact && return -1
    end
    return 0
end

# T9.21: the test of `goal` after an iteration in which MF6's test gave `icnvg` (`ims_testcnvg`): 0 to go on. `l2norm`, `first`: the L2 norm of
# the residual now and at the start.
@inline function _goal_testcnvg(goal, icnvg, icnvgopt, iiter, dvmax, rmax, rmax0, epfact, dvclose, rclose, l2norm, first)
    goal.factor < 1 || return icnvg
    f = goal.factor
    icnvg = ims_testcnvg(icnvgopt, iiter, dvmax, rmax, rmax0, f * epfact, min(dvclose, max(f * dvclose, goal.dvmin)), f * rclose)
    # `rmax == 0`: with row tolerances (`tol` of `solve!`) every row is within its rounding.
    return rmax != 0 && l2norm > goal.reduction * first ? zero(icnvg) : icnvg
end

# MathUtil.f90 is_close with the defaults (rtol = DSAME = 100·eps, atol = 0, symmetric).
_is_close(a, b) = a == b || abs(a - b) <= 100 * eps(Float64) * max(abs(a), abs(b))

# ---------------------------------------------------------------------------------------
# Solver

"""
    KrylovResult

Outcome of one `solve!`: `converged` (`ims_base_testcnvg` returned 1), `iterations`
(inner iterations of this call), `status` (`:converged`, `:criterion` (stopped by the
STRICT or relative test without convergence), `:maxiter`, `:stagnation` (`is_close`
or zero rho/omega exits), `:accepted` (T9.21: it met the closures of IMS, or MF6 would have stopped it by a criterion (then not `converged`), but ended by one of the last two before the
`InnerGoal`; T9.25: when that made it worse, the result is the iterate that met them)), `dvmax` and `rmax` (`max |δ update|` and the residual
measure of the last iteration, as tested), `l2norm0` (initial residual L2 norm),
`l2norm` (last residual L2 norm). Norms are in the units the IMS test uses (scaled for
CG, see the header of src/solver/krylov.jl).
"""
struct KrylovResult
    converged::Bool
    iterations::Int
    status::Symbol
    dvmax::Float64
    rmax::Float64
    l2norm0::Float64
    l2norm::Float64
end

"""
    InnerTrace(backend, ranges, Ta)

The convergence record of every inner iteration, for IMS `CSV_INNER_OUTPUT` (T6.17;
ImsLinearBase.f90 `ims_base_cg` / `ims_base_bcgs`: `summary%dvmax`, `locdv`, `rmax`,
`locr` per model and `CACCEL`), filled by `solve!(...; trace)`. Per inner iteration and
per model (`ranges`: the rows of each model in the solution) the signed largest change
of the iteration and the signed largest residual (as the convergence test uses them:
scaled for CG, unscaled for BiCGSTAB) with their rows (0 when zero), and the step lengths
`alpha` and `omega` (NaN for CG). Two argmax reductions per model and a host read each per
inner iteration: only built when the inner CSV file is requested. After an iteration with
NUMBER_ORTHOGONALIZATIONS' true residual the residual is the recomputed one.
"""
struct InnerTrace{R <: Reducer}
    reducer::R
    ranges::Vector{UnitRange{Int}}
    dv::Vector{Float64}
    ldv::Vector{Int}
    r::Vector{Float64}
    lr::Vector{Int}
    alpha::Vector{Float64}
    omega::Vector{Float64}
end

InnerTrace(backend::Backend, ranges::Vector{UnitRange{Int}}, ::Type{Ta}) where {Ta} = InnerTrace(
    Reducer(backend, maximum(length, ranges; init = 1), Ta), ranges, Float64[], Int[], Float64[], Int[], Float64[], Float64[],
)

Base.empty!(t::InnerTrace) = (foreach(empty!, (t.dv, t.ldv, t.r, t.lr, t.alpha, t.omega)); t)

const _TRACE_OPS = (_ArgMaxAbsOp(), _SumOp(), _SumOp(), _SumOp())

# The change of the iteration and the residual of row `i + off`, as the update kernels
# compute them (`_cg_update` / `_cg_update_nf`, `_bcgs_update`).
@inline _trace_cg_dv(::Type{Ta}, i, off, p, ss, fac = nothing) where {Ta} = (@inbounds(Ta(_cg_dv(ss[2] * p[i + off], fac, i + off))), zero(Ta), zero(Ta), zero(Ta))
@inline _trace_cg_r(::Type{Ta}, i, off, r, fac = nothing) where {Ta} = (@inbounds(Ta(_cg_res(r[i + off], fac, i + off))), zero(Ta), zero(Ta), zero(Ta))
@inline function _trace_bcgs_dv(::Type{Ta}, i, off, phat, qhat, rowfac, ss) where {Ta}
    @inbounds begin
        n = i + off
        tv = ss[2] * phat[n] + ss[3] * qhat[n]
        return (Ta(tv * rowfac[n]), zero(Ta), zero(Ta), zero(Ta))
    end
end
@inline _trace_bcgs_r(::Type{Ta}, i, off, r, rowfac) where {Ta} = (@inbounds(Ta(r[i + off] / rowfac[i + off])), zero(Ta), zero(Ta), zero(Ta))

function _trace_inner!(t::InnerTrace, backend, fdv, dvargs, fr, rargs, alpha, omega)
    for rg in t.ranges
        off = first(rg) - 1
        (dv, _, _, _), ldv = _mapreduce_loc!(t.reducer, backend, fdv, _TRACE_OPS, length(rg), off, dvargs...)
        (r, _, _, _), lr = _mapreduce_loc!(t.reducer, backend, fr, _TRACE_OPS, length(rg), off, rargs...)
        push!(t.dv, dv)
        push!(t.ldv, ldv == 0 ? 0 : ldv + off)
        push!(t.r, r)
        push!(t.lr, lr == 0 ? 0 : lr + off)
    end
    push!(t.alpha, alpha)
    push!(t.omega, omega)
    return nothing
end

"""
    KrylovSolver{Ts, Tp, Ta}

Workspace of the inner solver for one CSR structure: `settings::KrylovSettings`, the
structure, Krylov vectors in `Ts`, the Jacobi preconditioner (inverse diagonal) in `Tp`,
the row and column factors of the scaled (and for CG sign-adjusted) operator, three
`Reducer`s accumulating in `Ta` (so one iteration's reductions can all be read after one
synchronisation, T4.5), device scalars `sa` (rho, alpha, omega in `Ta`) and `ss` (alpha,
omega in `Ts`, read by the update kernels), and the preconditioner `precond` (an
`AbstractPreconditioner` built from `settings.preconditioner`; for Jacobi it wraps `minv`).

    KrylovSolver(backend, csr::CsrStructure, settings; Ts = Float64, Tp = Ts,
                 Ta = accumulation_type(backend, Ts), colors = nothing)

`colors`: a host colouring for the multicolour preconditioners (`grid_colors`; greedy when
`nothing`).
"""
struct KrylovSolver{Ts, Tp, Ta, VS <: AbstractVector{Ts}, VP <: AbstractVector{Tp}, C <: CsrStructure, R <: Reducer{Ta}, P <: AbstractPreconditioner, VA <: AbstractVector{Ta}}
    settings::KrylovSettings
    csr::C
    x::VS
    r::VS
    p::VS
    q::VS
    z::VS
    b0::VS
    dhat::VS
    phat::VS
    qhat::VS
    t::VS
    v::VS
    minv::VP
    rowfac::VS
    colfac::VS
    reducer::R
    precond::P
    reducer2::R
    reducer3::R
    sa::VA
    ss::VS
    saved::VS  # the iterate at which the closures of IMS were first met (T9.25); BiCGSTAB in Float32: the best iterate (T9.17)
end

function KrylovSolver(
        backend::Backend, csr::CsrStructure, settings::KrylovSettings;
        Ts::Type = Float64, Tp::Type = Ts, Ta::Type = accumulation_type(backend, Ts), colors = nothing,
    )
    n = Int(csr.nodes)
    z(len) = KernelAbstractions.zeros(backend, Ts, len)
    bc = settings.method === :bicgstab ? n : 0
    cg = settings.method === :cg ? n : 0
    minv = KernelAbstractions.zeros(backend, Tp, n)
    precond = build_preconditioner(settings.preconditioner, backend, csr, minv; Ts, Tp, colors, settings.precond_options...)
    red() = Reducer(backend, n, Ta)
    return KrylovSolver(
        settings, csr, z(n), z(n), z(n), z(n), z(cg), z(settings.north > 0 ? n : 0),
        z(bc), z(n), z(bc), z(bc), z(bc), minv, z(n), z(n), red(), precond, red(), red(),
        KernelAbstractions.zeros(backend, Ta, 4), z(4), z(n),
    )
end

# Adapt: field by field, keeping a JacobiPreconditioner on the solver's (adapted) `minv`.
function Adapt.adapt_structure(to, s::KrylovSolver)
    a(x) = adapt(to, x)
    minv = a(s.minv)
    precond = s.precond isa JacobiPreconditioner ? JacobiPreconditioner(minv) : a(s.precond)
    return KrylovSolver(
        s.settings, a(s.csr), a(s.x), a(s.r), a(s.p), a(s.q), a(s.z), a(s.b0), a(s.dhat), a(s.phat), a(s.qhat), a(s.t),
        a(s.v), minv, a(s.rowfac), a(s.colfac), a(s.reducer), precond, a(s.reducer2), a(s.reducer3), a(s.sa), a(s.ss), a(s.saved),
    )
end

KernelAbstractions.get_backend(s::KrylovSolver) = get_backend(s.x)

# --- setup: row and column factors and the Jacobi preconditioner (ims_base_scale, pcjac)

# Row factor: the sign of the diagonal for CG (S·A), times the DIAGONAL scaling
# 1/√|a_nn| or the L2NORM row scaling 1/‖a_n·‖₂; column factor for DIAGONAL scaling.
# Scaling 3 and 4 (T9.15, `colscale` of `solve!`): NONE and DIAGONAL, but a column whose
# diagonal would overflow or underflow in a Float32 preconditioner gets the factor 1/|a_nn|
# and its row the factor 1. T9.16: for CG both factors are 1/√|a_nn|, which keeps the operator symmetric.
@inline function _setup_row(n, rowfac, colfac, amat, ia, signed::Bool, scaling::Int32)
    Ts = eltype(rowfac)
    @inbounds begin
        d = Ts(amat[ia[n]])
        ss = zero(Ts)
        if scaling == Int32(2)
            for ii in ia[n]:(ia[n + 1] - Int32(1))
                a = Ts(amat[ii])
                ss += a * a
            end
        end
        _setup_row_d(n, rowfac, colfac, d, ss, signed, scaling)
    end
    return nothing
end

# The same from the contiguous diagonal (`LinearSystem.diag`, T4.7), for scaling 0 and 1.
@inline _setup_row_diag(n, rowfac, colfac, diag, signed::Bool, scaling::Int32) =
    @inbounds _setup_row_d(n, rowfac, colfac, eltype(rowfac)(diag[n]), zero(eltype(rowfac)), signed, scaling)

@inline function _setup_row_d(n, rowfac, colfac, d, ss, signed::Bool, scaling::Int32)
    Ts = eltype(rowfac)
    @inbounds begin
        s = (signed && d < zero(Ts)) ? -one(Ts) : one(Ts)
        c = one(Ts)
        if scaling >= Int32(3) && abs(d) > Ts(1.0f30)
            signed && (c = one(Ts) / sqrt(abs(d)))
            colfac[n] = signed ? c : one(Ts) / abs(d)
        elseif scaling == Int32(1) || scaling == Int32(4)
            d != zero(Ts) && (c = one(Ts) / sqrt(abs(d)))
            colfac[n] = c
        elseif scaling == Int32(2)
            ss != zero(Ts) && (c = one(Ts) / sqrt(ss))
        else
            colfac[n] = one(Ts)
        end
        rowfac[n] = s * c
    end
    return nothing
end

# L2NORM column scaling: 1/‖column m of the row-scaled matrix‖₂, the column read through
# `isym` (entry (ja[ii], m) of row ja[ii]).
@inline function _setup_l2col(m, colfac, rowfac, amat, ia, ja, isym)
    Ts = eltype(colfac)
    @inbounds begin
        ss = zero(Ts)
        for ii in ia[m]:(ia[m + 1] - Int32(1))
            a = rowfac[ja[ii]] * Ts(amat[isym[ii]])
            ss += a * a
        end
        colfac[m] = ss != zero(Ts) ? one(Ts) / sqrt(ss) : one(Ts)
    end
    return nothing
end

# Jacobi: inverse diagonal of the scaled (sign-adjusted) operator (ims_base_pcjac).
@inline function _setup_jacobi(n, minv, rowfac, colfac, amat, ia)
    Tp = eltype(minv)
    Ts = eltype(rowfac)
    @inbounds begin
        d = rowfac[n] * Ts(amat[ia[n]]) * colfac[n]
        minv[n] = d != zero(Ts) ? Tp(one(Ts) / d) : one(Tp)
    end
    return nothing
end

# Jacobi: z_n = minv_n · r_n, multiplied in the Krylov type (minv may be Float32 in :mixed).
@inline _precond(minv, x, n) = @inbounds x * convert(typeof(x), minv[n])

# Row n of the operator: rowfac_n · Σ_m a_nm · colfac_m · p_m (amux on the scaled matrix).
@inline function _op_row(n, amat, ia, ja, rowfac, colfac, p)
    Ts = eltype(p)
    s = zero(Ts)
    @inbounds begin
        for ii in ia[n]:(ia[n + 1] - Int32(1))
            m = ja[ii]
            s += _colmul(Ts(amat[ii]), colfac, m) * p[m]
        end
        return _rowmul(rowfac, n, s, amat, ia)
    end
end

@inline function _op_row(n, amat::FluxMatrix, ia, ja, rowfac, colfac, p)
    Ts = eltype(p)
    @inbounds begin
        pn = _colmul(p[n], colfac, n)
        s = amat.rowsum[n] * pn
        for ii in (ia[n] + Int32(1)):(ia[n + 1] - Int32(1))
            m = ja[ii]
            s += Ts(amat[ii]) * (_colmul(p[m], colfac, m) - pn)
        end
        return _rowmul(rowfac, n, s, amat, ia)
    end
end

# SCALING_METHOD NONE (T4.7): the factors are known without reading `rowfac` and `colfac`:
# column factors 1, row factor the sign of the diagonal (`Signed`, CG) or 1 (BiCGSTAB), as
# `_setup_row` sets them; the products are bitwise those with the vectors.
struct _NoScale{Signed} end
@inline _colmul(a, colfac::AbstractVector, m) = @inbounds a * colfac[m]
@inline _colmul(a, ::_NoScale, m) = a
@inline _rowmul(rowfac::AbstractVector, n, s, amat, ia) = @inbounds rowfac[n] * s
@inline _rowmul(::_NoScale{false}, n, s, amat, ia) = s
@inline _rowmul(::_NoScale{true}, n, s, amat, ia) = @inbounds typeof(s)(amat[ia[n]]) < zero(s) ? -s : s

# The row and column factors as the operator kernels take them.
_op_factors(s::KrylovSolver) =
    s.settings.scaling === :none ? (_NoScale{s.settings.method === :cg}(), _NoScale{s.settings.method === :cg}()) : (s.rowfac, s.colfac)

# --- PCG (ims_base_cg)

# The change and the residual that the convergence test of CG sees: those of the scaled system as in MF6, or
# with `colscale` (T9.16: a scaling MF6 does not have; `fac = (rowfac, colfac)`) the unscaled ones.
@inline _cg_dv(tv, ::Nothing, n) = tv
@inline _cg_dv(tv, fac::Tuple, n) = @inbounds tv * fac[2][n]
@inline _cg_res(rn, ::Nothing, n) = rn
@inline _cg_res(rn, fac::Tuple, n) = @inbounds rn / fac[1][n]

# T9.17: the residual of row `n` as the convergence test sees it: zero within the row's tolerance.
@inline _beyond(rn, ::Nothing, n) = rn
@inline _beyond(rn, tol, n) = @inbounds abs(rn) <= tol[n] ? zero(rn) : rn

# T9.17: with row tolerances INNER_RCLOSE is at least the rounding of the first residual: an inner solve cannot
# reduce it by more than a factor of 1/eps, and one that tries runs to INNER_MAXIMUM or diverges
# (ex-gwf-whirl from flat heads). The next outer iteration starts from what is left.
_attainable_rclose(st::KrylovSettings, l2norm0, ::Type{Ts}, tol) where {Ts} =
    isnothing(tol) || st.icnvgopt == 3 ? st.rclose : max(st.rclose, eps(Ts) * l2norm0)

# The tolerances in the units of the residual that CG tests (scaled rows, unless `colscale`).
@inline function _scale_tolerance(n, tol, rowfac)
    @inbounds tol[n] *= abs(convert(eltype(tol), rowfac[n]))
    return nothing
end

@inline function _unscale_tolerance(n, tol, rowfac)
    @inbounds tol[n] /= abs(convert(eltype(tol), rowfac[n]))
    return nothing
end

@inline function _cg_init(::Type{Ta}, n, x, r, p, z, b0, res, rowfac, minv, fac = nothing) where {Ta}
    Ts = eltype(r)
    @inbounds begin
        rn = rowfac[n] * Ts(res[n])
        r[n] = rn
        x[n] = zero(Ts)
        p[n] = zero(Ts)
        length(b0) > 0 && (b0[n] = rn)
        zn = _precond(minv, rn, n)
        z[n] = zn
    end
    ru = _cg_res(rn, fac, n)
    return (Ta(ru) * Ta(ru), Ta(rn) * Ta(zn), zero(Ta), zero(Ta))
end

# p = z + beta·p (used by the Lanczos steps of chebyshev.jl).
@inline function _cg_direction(n, p, z, beta)
    @inbounds p[n] = z[n] + beta * p[n]
    return nothing
end

# CG direction fused into the SpMV (T4.7): `pnew = z + beta·pold` , `q =
# Â·pnew` with the neighbours' `pnew` recomputed from `z` and `pold` (bitwise the same
# values), and `pnew·q`. `pnew` and `pold` are two vectors (the solver swaps them).
@inline function _op_row_dir(n, amat, ia, ja, rowfac, colfac, z, pold, beta)
    Ts = eltype(z)
    s = zero(Ts)
    @inbounds begin
        for ii in ia[n]:(ia[n + 1] - Int32(1))
            m = ja[ii]
            s += _colmul(Ts(amat[ii]), colfac, m) * (z[m] + beta * pold[m])
        end
        return _rowmul(rowfac, n, s, amat, ia)
    end
end

@inline function _op_row_dir(n, amat::FluxMatrix, ia, ja, rowfac, colfac, z, pold, beta)
    Ts = eltype(z)
    @inbounds begin
        pn = _colmul(z[n] + beta * pold[n], colfac, n)
        s = amat.rowsum[n] * pn
        for ii in (ia[n] + Int32(1)):(ia[n + 1] - Int32(1))
            m = ja[ii]
            s += Ts(amat[ii]) * (_colmul(z[m] + beta * pold[m], colfac, m) - pn)
        end
        return _rowmul(rowfac, n, s, amat, ia)
    end
end

@inline function _dir_apply_dot(::Type{Ta}, n, q, pnew, z, pold, beta, amat, ia, ja, rowfac, colfac) where {Ta}
    qn = _op_row_dir(n, amat, ia, ja, rowfac, colfac, z, pold, beta)
    @inbounds begin
        pn = z[n] + beta * pold[n]
        pnew[n] = pn
        q[n] = qn
        return (Ta(pn) * Ta(qn), zero(Ta), zero(Ta), zero(Ta))
    end
end

@inline function _apply_dot(::Type{Ta}, n, q, p, w, amat, ia, ja, rowfac, colfac) where {Ta}
    qn = _op_row(n, amat, ia, ja, rowfac, colfac, p)
    @inbounds q[n] = qn
    return (@inbounds(Ta(w[n]) * Ta(qn)), zero(Ta), zero(Ta), zero(Ta))
end

@inline function _cg_update(::Type{Ta}, n, x, r, z, p, q, minv, ss, tol, fac = nothing) where {Ta}
    @inbounds begin
        alpha = ss[2]
        tv = alpha * p[n]
        x[n] += tv
        rn = r[n] - alpha * q[n]
        r[n] = rn
        zn = _precond(minv, rn, n)
        z[n] = zn
    end
    ru = _cg_res(rn, fac, n)
    return (Ta(_cg_dv(tv, fac, n)), Ta(_beyond(ru, tol, n)), Ta(ru) * Ta(ru), Ta(rn) * Ta(zn))
end

@inline function _cg_true_residual(::Type{Ta}, n, r, z, x, b0, amat, ia, ja, rowfac, colfac, minv) where {Ta}
    @inbounds begin
        rn = b0[n] - _op_row(n, amat, ia, ja, rowfac, colfac, x)
        r[n] = rn
        zn = _precond(minv, rn, n)
        z[n] = zn
    end
    return (Ta(rn) * Ta(zn), zero(Ta), zero(Ta), zero(Ta))
end

# Non-fused variants for preconditioners other than Jacobi (`precond_apply!` between them).
@inline function _cg_init_nf(::Type{Ta}, n, x, r, p, b0, res, rowfac, fac = nothing) where {Ta}
    Ts = eltype(r)
    @inbounds begin
        rn = rowfac[n] * Ts(res[n])
        r[n] = rn
        x[n] = zero(Ts)
        p[n] = zero(Ts)
        length(b0) > 0 && (b0[n] = rn)
    end
    ru = _cg_res(rn, fac, n)
    return (Ta(ru) * Ta(ru), zero(Ta), zero(Ta), zero(Ta))
end

@inline function _cg_update_nf(::Type{Ta}, n, x, r, p, q, ss, tol, fac = nothing) where {Ta}
    @inbounds begin
        alpha = ss[2]
        tv = alpha * p[n]
        x[n] += tv
        rn = r[n] - alpha * q[n]
        r[n] = rn
    end
    ru = _cg_res(rn, fac, n)
    return (Ta(_cg_dv(tv, fac, n)), Ta(_beyond(ru, tol, n)), Ta(ru) * Ta(ru), zero(Ta))
end

@inline function _true_residual_nf(n, r, x, b0, amat, ia, ja, rowfac, colfac)
    @inbounds r[n] = b0[n] - _op_row(n, amat, ia, ja, rowfac, colfac, x)
    return nothing
end

# z = M⁻¹·r, then r·z into `red` (finalised with `post`), without synchronising: one
# reduction, unless the preconditioner fuses it into its own kernels (`_precond_apply_dot!`).
function _apply_dot_async!(s::KrylovSolver, backend, n, red, post)
    fused = @timed_section :precond_apply _precond_apply_dot!(s.z, s.precond, s.r, red, post, s.sa, s.ss)
    fused || @timed_section :update_reduce _reduce_async!(red, backend, _dot_term, _SUM4, n, s.r, s.z; post, s.sa, s.ss)
    return nothing
end

_sync(backend) = KernelAbstractions.synchronize(backend)

# --- BiCGSTAB (ims_base_bcgs)

@inline function _bcgs_init(::Type{Ta}, n, x, r, dhat, p, v, b0, res, rowfac) where {Ta}
    Ts = eltype(r)
    @inbounds begin
        rn = rowfac[n] * Ts(res[n])
        r[n] = rn
        dhat[n] = rn
        x[n] = zero(Ts)
        p[n] = zero(Ts)
        v[n] = zero(Ts)
        length(b0) > 0 && (b0[n] = rn)
        ru = rn / rowfac[n]
    end
    return (Ta(rn) * Ta(rn), Ta(rn) * Ta(rn), Ta(ru) * Ta(ru), zero(Ta))
end

@inline function _bcgs_direction(n, p, phat, r, v, minv, beta, omega0)
    @inbounds begin
        pn = r[n] + beta * (p[n] - omega0 * v[n])
        p[n] = pn
        phat[n] = _precond(minv, pn, n)
    end
    return nothing
end

@inline function _bcgs_half(n, q, qhat, r, v, minv, ss)
    @inbounds begin
        qn = r[n] - ss[2] * v[n]
        q[n] = qn
        qhat[n] = _precond(minv, qn, n)
    end
    return nothing
end

@inline function _bcgs_direction_nf(n, p, r, v, beta, omega0)
    @inbounds p[n] = r[n] + beta * (p[n] - omega0 * v[n])
    return nothing
end

@inline function _bcgs_half_nf(n, q, r, v, ss)
    @inbounds q[n] = r[n] - ss[2] * v[n]
    return nothing
end

@inline function _bcgs_apply_t(::Type{Ta}, n, t, qhat, q, amat, ia, ja, rowfac, colfac) where {Ta}
    tn = _op_row(n, amat, ia, ja, rowfac, colfac, qhat)
    @inbounds t[n] = tn
    qn = @inbounds Ta(q[n])
    return (Ta(tn) * qn, Ta(tn) * Ta(tn), qn * qn, zero(Ta))
end

@inline function _bcgs_update(::Type{Ta}, n, x, r, dhat, phat, qhat, q, t, rowfac, dvfac, ss, tol) where {Ta}
    @inbounds begin
        alpha = ss[2]
        omega = ss[3]
        tv = alpha * phat[n] + omega * qhat[n]
        x[n] += tv
        rn = q[n] - omega * t[n]
        r[n] = rn
        # Unscaled values for the convergence test (ims_base_bcgs: tv·DSCALE, r/DSCALE).
        # `dvfac` is `rowfac`, or `colfac` with `colscale` (equal for DIAGONAL).
        dv = tv * dvfac[n]
        ru = rn / rowfac[n]
        return (Ta(dv), Ta(_beyond(ru, tol, n)), Ta(ru) * Ta(ru), Ta(dhat[n]) * Ta(rn))
    end
end

# Restart after a breakdown (T6.2): the shadow residual becomes the current residual,
# `dhat = r`; returns (r·r, 0, 0, 0), the new rho.
@inline function _bcgs_restart(::Type{Ta}, n, dhat, r) where {Ta}
    @inbounds begin
        rn = r[n]
        dhat[n] = rn
        return (Ta(rn) * Ta(rn), zero(Ta), zero(Ta), zero(Ta))
    end
end

# BiCGSTAB in Float32 (T9.17): start again from the iterate `x`: r = b - A·x, `dhat = r`, no
# direction; returns (r·r, the l2 norm² of the unscaled residual, 0, 0).
@inline function _bcgs_restart_true(::Type{Ta}, n, x, r, dhat, p, v, res, amat, ia, ja, rf, cf, rowfac) where {Ta}
    Ts = eltype(r)
    @inbounds begin
        rn = rowfac[n] * Ts(res[n]) - _op_row(n, amat, ia, ja, rf, cf, x)
        r[n] = rn
        dhat[n] = rn
        p[n] = zero(Ts)
        v[n] = zero(Ts)
        ru = rn / rowfac[n]
        return (Ta(rn) * Ta(rn), Ta(ru) * Ta(ru), zero(Ta), zero(Ta))
    end
end

@inline function _copy_to(n, y, x)
    @inbounds y[n] = x[n]
    return nothing
end

@inline function _bcgs_true_residual(::Type{Ta}, n, r, dhat, x, b0, amat, ia, ja, rowfac, colfac) where {Ta}
    @inbounds begin
        rn = b0[n] - _op_row(n, amat, ia, ja, rowfac, colfac, x)
        r[n] = rn
        return (Ta(dhat[n]) * Ta(rn), zero(Ta), zero(Ta), zero(Ta))
    end
end

@inline function _unscale(n, δ, x, colfac)
    @inbounds δ[n] = convert(eltype(δ), colfac[n] * x[n])
    return nothing
end

const _CG_UPDATE_OPS = (_MaxAbsOp(), _MaxAbsOp(), _SumOp(), _SumOp())

# `num / d` with a guarded denominator. MF6 adds the absolute SIGN(DPREC, d) (ims_base_cg,
# ims_base_bcgs), which is not scale invariant: in the correction solves the dot products
# fall to |r|^2 ~ 1e-16 well before INNER_RCLOSE, and the guard then stalls BiCGSTAB and CG
# (ex-gwf-hanir :double: 16 outer / 14402 inner iterations instead of 4 / 222). The guard
# here is relative to the numerator, so |num/d| <= 1/eps as in MF6 for O(1) values.
# Generic in the type, as the device computes it in `Ta` (`_AlphaPost`, `_OmegaPost`).
@inline _safe_div(num::T, d::T) where {T <: AbstractFloat} = num / (d + copysign(max(eps(T) * abs(num), floatmin(T)), d))

"""
    solve!(δ, solver::KrylovSolver, amat, res; kstp = 1, diag = nothing, offdiag_id = 0, newton = false, colscale = false, trace = nothing, tol = nothing) -> KrylovResult

Solve the correction system `A·δ = res` (PLAN.md section 3.7, rule 3) with a zero
initial guess: `amat` is MF6's matrix in the CSR layout of `solver.csr` (a
`LinearSystem`'s `amat`, any float type), `res` the flux-form residual (`flux_residual!`),
`δ` the output. Scaling and the preconditioner (`precond_setup!`) are set up from `amat`
on every call (as `imslinear_ap` does). `kstp` (time step number) only matters for
`rclose_option = :l2norm` (`ims_base_epfact`). Returns a `KrylovResult` with the iteration count of this call.

T4.7: `diag` (`LinearSystem.diag`, the diagonal of `amat` as a contiguous vector) makes the
setup read it instead of the strided diagonal of `amat`. `offdiag_id` (`GwfModel.offdiag_id`,
> 0) promises that the off-diagonal entries of `amat` are those of the last call with the
same id, so the preconditioner may update only what depends on changed diagonal entries
(the red–black MC-ILU0 does; the results are bitwise those of a full setup). The default
0 means "unknown": a full setup.

T6.2: `newton` (a Newton–Raphson system): BiCGSTAB restarts when `rho` vanishes at the
rounding level of the vectors (`_solve_bcgs!`); without it there is no restart, as in MF6.

T9.15: `colscale`: the diagonal can exceed the range of Float32 (a draining cell of a
DEWATERED and PERCHED model, `drained_rows!`). With a Float32 preconditioner BiCGSTAB then
solves for `a_nn·δ_n` in those columns, and CG (T9.16) scales those rows and columns by `1/√|a_nn|`; the
convergence test still uses `δ` and the residual.

T6.17: `trace` (an `InnerTrace`, for IMS CSV_INNER_OUTPUT) gets the record of every inner
iteration; `nothing` (the default) changes nothing.

T9.17: `tol`, a device vector with a residual per row: the residual test counts a row within its
tolerance as zero, so each row is held to the larger of INNER_RCLOSE and its own tolerance (for an L2
norm: to INNER_RCLOSE, or every row to its tolerance). `nothing` (the default) is MF6's test.
"""
function solve!(
        δ, solver::KrylovSolver{Ts}, amat, res; kstp::Integer = 1, diag = nothing, offdiag_id::Integer = 0, newton::Bool = false,
        colscale::Bool = false, trace = nothing, tol = nothing,
    ) where {Ts}
    st = solver.settings
    csr = solver.csr
    backend = get_backend(solver)
    n = Int(csr.nodes)
    cg = st.method === :cg
    scaling = Int32(st.scaling === :diagonal ? 1 : st.scaling === :l2norm ? 2 : 0)
    # CG with SCALING_METHOD DIAGONAL has the factors 1/√|a_nn| already.
    colscale = colscale && scaling != 2 && !(cg && scaling == 1) && eltype(solver.minv) !== Ts
    colscale && (scaling += Int32(3); offdiag_id = 0)
    usediag = !isnothing(diag) && scaling != 2
    @timed_section :precond_setup begin
        if usediag
            _map!(backend, _setup_row_diag, n, solver.rowfac, solver.colfac, diag, cg, scaling)
        else
            _map!(backend, _setup_row, n, solver.rowfac, solver.colfac, _entries(amat), csr.ia, cg, scaling)
        end
        scaling == 2 && _map!(backend, _setup_l2col, n, solver.colfac, solver.rowfac, _entries(amat), csr.ia, csr.ja, csr.isym)
        _precond_setup!(solver.precond, solver, _entries(amat), usediag ? diag : nothing, Int(offdiag_id))
        # CG tests the scaled residual (without `colscale`).
        scaletol = !isnothing(tol) && cg && scaling != 0 && !colscale
        scaletol && _map!(backend, _scale_tolerance, n, tol, solver.rowfac)
    end
    result = cg ? _solve_cg!(solver, amat, kstp, res; colscale, trace, tol) : _solve_bcgs!(solver, amat, kstp, res; newton, colscale, trace, tol)
    # T9.17: no better iterate than zero. The next outer iteration would be the same, so solve once more without
    # restarts, which slow solves do not survive (coupling_rde with Chebyshev, 650 iterations per solve).
    if !cg && Ts === Float32 && !result.converged && result.status !== :criterion && result.l2norm == result.l2norm0
        first = result
        result = _solve_bcgs!(solver, amat, kstp, res; newton, colscale, trace, tol, restarts = false)
        result = KrylovResult(result.converged, first.iterations + result.iterations, result.status, result.dvmax, result.rmax, result.l2norm0, result.l2norm)
    end
    _precond_record!(solver.precond, result)
    # A solve that a criterion of MF6 stopped (STRICT, the relative ones, a confirming solve (T9.16)) got where it should (T9.25: before, AMG solved those again).
    if !result.converged && !(result.status in (:criterion, :accepted)) && _precond_retry!(solver.precond)
        # A preconditioner set up from an earlier matrix (AMG hierarchy reuse): rebuild it
        # and solve again from zero; the iterations of both attempts count.
        @timed_section :precond_setup precond_setup!(solver.precond, solver, _entries(amat))
        first = result
        result = cg ? _solve_cg!(solver, amat, kstp, res; colscale, trace, tol) : _solve_bcgs!(solver, amat, kstp, res; newton, colscale, trace, tol)
        _precond_record!(solver.precond, result)
        result = KrylovResult(
            result.converged, first.iterations + result.iterations, result.status, result.dvmax, result.rmax,
            result.l2norm0, result.l2norm,
        )
    end
    scaletol && _map!(backend, _unscale_tolerance, n, tol, solver.rowfac)
    @timed_section :vector_update _map!(backend, _unscale, n, δ, solver.x, solver.colfac)
    return result
end

# `held`: what MF6's test gave when it was first not 0 (with a goal the solve then went on; T9.25: when it ends without its goal and the test does not hold any more and the
# residual has grown, the solve returns that iterate). T9.22: that first answer decides whether the solve has converged. Where a criterion stops MF6 (-1), the outer iterations of
# MF6 go on, whatever the closures say of an iterate that was solved further.
function _status(icnvg, iters, maxiter, held)
    first = held == 0 ? icnvg : held
    icnvg != 0 && return first == 1 ? :converged : :criterion
    held != 0 && return :accepted
    return iters >= maxiter ? :maxiter : :stagnation
end

# One host synchronisation per iteration (T4.5): the step lengths are computed on the
# device when the reductions finish (`_AlphaPost`, `_OmegaPost`, rho by `_SetRho`) and read
# by the next kernels from `s.ss`; the host reads every reduction of the iteration after
# one synchronisation and runs the same tests in the same order as before. The
# preconditioner is applied before the convergence test; T4.7: the update's reduction runs
# the test on the device too (`_CgStopPost`), and a preconditioner that reads the flag
# (red–black MC-ILU0) skips its work in the last iteration; if the host's test then
# continues after all (it cannot with Float64 reductions, which the host tests unchanged),
# the application is repeated. The direction update is fused into the SpMV
# (`_dir_apply_dot`, two direction vectors `p` and `phat`).
_solve_cg!(s::KrylovSolver, amat, kstp, res; colscale::Bool = false, trace = nothing, tol = nothing) =
    _solve_cg!(s, amat, kstp, res, (colscale ? (s.rowfac, s.colfac) : _op_factors(s))...; fac = colscale ? ((s.rowfac, s.colfac),) : (), trace, tol)

function _solve_cg!(s::KrylovSolver{Ts}, amat, kstp, res, rf, cf; fac::Tuple = (), trace = nothing, tol = nothing) where {Ts}
    st = s.settings
    csr = s.csr
    backend = get_backend(s)
    red, red2, red3 = s.reducer, s.reducer2, s.reducer3
    sa, ss = s.sa, s.ss
    n = Int(csr.nodes)
    epfact = ims_epfact(st.icnvgopt, kstp)
    jac = s.precond isa JacobiPreconditioner
    if jac
        @timed_section :update_reduce _reduce_async!(
            red, backend, _cg_init, _SUM4, n, s.x, s.r, s.p, s.z, s.b0, res, s.rowfac, s.minv, fac...; post = _SetRho{2}(), sa, ss,
        )
        _sync(backend)
        rr, rho, _, _ = _reduced(red)
    else
        @timed_section :update_reduce _reduce_async!(
            red, backend, _cg_init_nf, _SUM4, n, s.x, s.r, s.p, s.b0, res, s.rowfac, fac...; post = _ClearStop(), sa, ss,
        )
        _apply_dot_async!(s, backend, n, red3, _SetRho{1}())
        _sync(backend)
        rr = _reduced(red)[1]
        rho = rr == 0 ? 0.0 : _reduced(red3)[1]
    end
    l2norm0 = sqrt(rr)
    icnvg = 0
    itmax = st.maxiter
    if l2norm0 == 0
        itmax = 0
        icnvg = 1
    end
    rho0 = 0.0
    innerit = 0
    deltax = rmax = 0.0
    l2norm = l2norm0
    Ta = eltype(sa)
    rclose = _attainable_rclose(st, l2norm0, Ts, tol)
    stoppost = _CgStopPost{Ta}(Int32(st.icnvgopt), Ta(st.dvclose), Ta(rclose), Ta(l2norm0), Ta(epfact), !isnothing(tol), _convert_goal(Ta, st.goal))
    ims = held = 0  # MF6's test in this iteration, and when it was first not 0 (that iterate is kept in `s.saved`)
    saved = l2norm0
    pold, p = s.p, s.phat
    for iiter in 1:itmax
        innerit += 1
        beta = iiter == 1 ? 0.0 : rho / rho0
        pold, p = p, pold
        @timed_section :spmv_dot _reduce_async!(
            red2, backend, _dir_apply_dot, _SUM4, n, s.q, p, s.z, pold, Ts(beta), amat, csr.ia, csr.ja, rf, cf;
            post = _AlphaPost(), sa, ss,
        )
        north = st.north > 0 && mod(iiter + 1, st.north) == 0
        if jac
            @timed_section :update_reduce _reduce_async!(
                red, backend, _cg_update, _CG_UPDATE_OPS, n, s.x, s.r, s.z, p, s.q, s.minv, ss, tol, fac...;
                post = north ? _NoPost() : _SetRho{4}(), sa, ss,
            )
            north && @timed_section :true_residual _reduce_async!(
                red3, backend, _cg_true_residual, _SUM4, n, s.r, s.z, s.x, s.b0, amat, csr.ia, csr.ja, rf, cf, s.minv;
                post = _SetRho{1}(), sa, ss,
            )
        else
            @timed_section :update_reduce _reduce_async!(
                red, backend, _cg_update_nf, _CG_UPDATE_OPS, n, s.x, s.r, p, s.q, ss, tol, fac...; post = stoppost, sa, ss,
            )
            north && @timed_section :true_residual _map!(backend, _true_residual_nf, n, s.r, s.x, s.b0, amat, csr.ia, csr.ja, rf, cf)
            _apply_dot_async!(s, backend, n, red3, _SetRho{1}())
        end
        _sync(backend)
        deltax, rmax, l2sq, rz = _reduced(red)
        # T6.17: CSV_INNER_OUTPUT (alpha from the step-length reduction).
        isnothing(trace) || _trace_inner!(trace, backend, _trace_cg_dv, (p, ss, fac...), _trace_cg_r, (s.r, fac...), _reduced(red2)[2], NaN)
        stopped = !jac && rz != 0
        l2norm = sqrt(l2sq)
        rcnvg = _tested_residual(st.icnvgopt, rmax, l2norm, !isnothing(tol))
        ims = ims_testcnvg(st.icnvgopt, innerit, deltax, rcnvg, l2norm0, epfact, st.dvclose, rclose)
        icnvg = _goal_testcnvg(st.goal, ims, st.icnvgopt, innerit, deltax, rcnvg, l2norm0, epfact, st.dvclose, rclose, l2norm, l2norm0)
        (isnothing(tol) ? rcnvg : l2norm) == 0 && (icnvg = 1)
        icnvg != 0 && break
        if ims != 0 && held == 0
            held = ims
            @timed_section :vector_update _map!(backend, _copy_to, n, s.saved, s.x)
            saved = l2norm
        end
        _is_close(rho, rho0) && break
        rho == 0 && break
        if stopped
            # The device stopped (its test in `Ta` differs from the host's): apply again.
            _map!(backend, _clear_stop, 1, sa)
            _apply_dot_async!(s, backend, n, red3, _SetRho{1}())
            _sync(backend)
        end
        rho_next = (jac && !north) ? rz : _reduced(red3)[1]
        rho0 = rho
        rho = rho_next
    end
    if icnvg == 0 && held != 0 && ims == 0 && !(l2norm <= saved)
        _map!(backend, _copy_to, n, s.x, s.saved)
        l2norm = saved
    end
    held == 0 && (held = ims)
    return KrylovResult((held == 0 ? icnvg : held) == 1, innerit, _status(icnvg, innerit, st.maxiter, held), abs(deltax), abs(rmax), l2norm0, l2norm)
end

# BiCGSTAB in Float32 (T9.17). A long solve breaks down: `dhat·r` falls to the rounding of its terms, the step
# lengths are noise, and the iterate stands still for hundreds of iterations or runs away (the recursive residual
# is then still that of the iterate). MF6 stops at INNER_MAXIMUM and uses what it has; in Float32 such a correction
# was up to 1e28 m and dried most of a model. So with Float32 vectors:
# - BiCGSTAB restarts with the true residual when `dhat·r` is within `breakdown` times the rounding of its terms (T9.18:
#   1e3 instead of 1, 69 instead of 86 failures in 560 random models), when the residual is not finite, or after
#   `stall` iterations without a smaller one: from its iterate, or from the best iterate (`saved`) if the residual has
#   grown by more than `growth`. It does not go back to the same iterate twice in a row: that would repeat the same
#   iterations.
# - A solve that ends unconverged returns the best iterate if the residual has grown by more than `growth`, or above
#   the first residual. Returning the best iterate always is no better: the rows with large conductances dominate the
#   residual, and the error may fall while it rises.
# - A solve without any better iterate than zero is done again without restarts (`solve!`).
# This costs no synchronisation, except in a restart. Sweeps of the alternatives: docs/dev/precision.md.
const BCGS_GUARD = (; stall = 50, growth = 100.0, breakdown = 1.0e3)

_solve_bcgs!(s::KrylovSolver, amat, kstp, res; newton::Bool = false, colscale::Bool = false, trace = nothing, tol = nothing, restarts::Bool = true) =
    _solve_bcgs!(s, amat, kstp, res, (colscale ? (s.rowfac, s.colfac) : _op_factors(s))...; newton, dvfac = colscale ? s.colfac : s.rowfac, trace, tol, restarts)

function _solve_bcgs!(s::KrylovSolver{Ts}, amat, kstp, res, rf, cf; newton::Bool = false, dvfac = s.rowfac, trace = nothing, tol = nothing, restarts::Bool = true) where {Ts}
    st = s.settings
    csr = s.csr
    backend = get_backend(s)
    red, red2, red3 = s.reducer, s.reducer2, s.reducer3
    sa, ss = s.sa, s.ss
    n = Int(csr.nodes)
    epfact = ims_epfact(st.icnvgopt, kstp)
    jac = s.precond isa JacobiPreconditioner
    @timed_section :update_reduce _reduce_async!(
        red, backend, _bcgs_init, _SUM4, n, s.x, s.r, s.dhat, s.p, s.v, s.b0, res, s.rowfac; post = _SetRho{2}(), sa, ss,
    )
    _sync(backend)
    rr, rho, ru2, _ = _reduced(red)
    l2norm0 = sqrt(rr)
    icnvg = 0
    itmax = st.maxiter
    if l2norm0 == 0
        itmax = 0
        icnvg = 1
    end
    rho0 = alpha0 = omega0 = 0.0
    innerit = 0
    deltax = rmax = 0.0
    l2norm = l2norm0
    dnorm = l2norm0  # |dhat|
    ims = held = 0  # MF6's test in this iteration, and when it was first not 0 (Float64: that iterate is kept in `s.saved`)
    # `l2norm0` is that of the scaled rows, as in MF6; the residuals that are tested are unscaled.
    unscaled0 = sqrt(ru2)
    rclose = _attainable_rclose(st, unscaled0, Ts, tol)
    restart = true
    guard = Ts === Float32 && isfinite(l2norm0)
    scaled = guard && !(rf isa _NoScale)
    saved = unscaled0  # the residual of the best iterate, `s.saved`
    guard && _map!(backend, _copy_to, n, s.saved, s.x)
    stalled = 0
    start = unscaled0  # the residual where the iterations (re)started
    for iiter in 1:itmax
        innerit += 1
        beta = restart ? 0.0 : (rho / rho0) * (alpha0 / omega0)
        restart = false
        if jac
            @timed_section :vector_update _map!(backend, _bcgs_direction, n, s.p, s.phat, s.r, s.v, s.minv, Ts(beta), Ts(omega0))
        else
            @timed_section :vector_update _map!(backend, _bcgs_direction_nf, n, s.p, s.r, s.v, Ts(beta), Ts(omega0))
            @timed_section :precond_apply precond_apply!(s.phat, s.precond, s.p)
        end
        @timed_section :spmv_dot _reduce_async!(
            red2, backend, _apply_dot, _SUM4, n, s.v, s.phat, s.dhat, amat, csr.ia, csr.ja, rf, cf; post = _AlphaPost(), sa, ss,
        )
        if jac
            @timed_section :vector_update _map!(backend, _bcgs_half, n, s.q, s.qhat, s.r, s.v, s.minv, ss)
        else
            @timed_section :vector_update _map!(backend, _bcgs_half_nf, n, s.q, s.r, s.v, ss)
            @timed_section :precond_apply precond_apply!(s.qhat, s.precond, s.q)
        end
        @timed_section :spmv_dot _reduce_async!(
            red3, backend, _bcgs_apply_t, _SUM4, n, s.t, s.qhat, s.q, amat, csr.ia, csr.ja, rf, cf; post = _OmegaPost(), sa, ss,
        )
        north = st.north > 0 && mod(iiter + 1, st.north) == 0
        @timed_section :update_reduce _reduce_async!(
            red, backend, _bcgs_update, _CG_UPDATE_OPS, n, s.x, s.r, s.dhat, s.phat, s.qhat, s.q, s.t, s.rowfac, dvfac, ss, tol;
            post = north ? _NoPost() : _SetRho{4}(), sa, ss,
        )
        _sync(backend)
        alpha = _reduced(red2)[2]
        omega = _reduced(red3)[3]
        deltax, rmax, l2sq, rho_next = _reduced(red)
        if north
            # ims_base_residual; reduced into `red2`, whose alpha has been read.
            @timed_section :true_residual _reduce_async!(
                red2, backend, _bcgs_true_residual, _SUM4, n, s.r, s.dhat, s.x, s.b0, amat, csr.ia, csr.ja, rf, cf;
                post = _SetRho{1}(), sa, ss,
            )
            _sync(backend)
        end
        isnothing(trace) || _trace_inner!(trace, backend, _trace_bcgs_dv, (s.phat, s.qhat, dvfac, ss), _trace_bcgs_r, (s.r, s.rowfac), alpha, omega)
        l2norm = sqrt(l2sq)
        # |r| in the scaled rows, as `dhat` and `rho` are (T9.18): r = q - omega·t. Not for Float64 vectors: the
        # Newton test below keeps the unscaled one, so that the results of flow models stay the same.
        rnorm = l2norm
        if scaled
            tq, tt, _, qq = _reduced(red3)
            rnorm = sqrt(max(qq - omega * (2 * tq - omega * tt), 0.0))
        end
        rcnvg = _tested_residual(st.icnvgopt, rmax, l2norm, !isnothing(tol))
        ims = ims_testcnvg(st.icnvgopt, innerit, deltax, rcnvg, l2norm0, epfact, st.dvclose, rclose)
        icnvg = _goal_testcnvg(st.goal, ims, st.icnvgopt, innerit, deltax, rcnvg, l2norm0, epfact, st.dvclose, rclose, l2norm, unscaled0)
        (isnothing(tol) ? rcnvg : l2norm) == 0 && (icnvg = 1)
        icnvg != 0 && break
        if ims != 0 && held == 0
            held = ims
            if !guard
                @timed_section :vector_update _map!(backend, _copy_to, n, s.saved, s.x)
                saved = l2norm
            end
        end
        if guard
            stalled += 1
            if l2norm < saved
                @timed_section :vector_update _map!(backend, _copy_to, n, s.saved, s.x)
                saved = l2norm
                stalled = 0
            end
            rho_new = north ? _reduced(red2)[1] : rho_next
            breakdown = abs(rho_new) <= BCGS_GUARD.breakdown * eps(Ts) * dnorm * rnorm
            back = !(l2norm <= BCGS_GUARD.growth * saved)
            # The iterate of the last start again would repeat the same iterations.
            again = back && saved == start
            again && !isfinite(l2norm) && break
            if restarts && iiter < itmax && !again && (breakdown || !isfinite(l2norm) || stalled >= BCGS_GUARD.stall)
                back && _map!(backend, _copy_to, n, s.x, s.saved)
                start = back ? saved : l2norm
                @timed_section :true_residual _reduce_async!(
                    red, backend, _bcgs_restart_true, _SUM4, n, s.x, s.r, s.dhat, s.p, s.v, res, amat, csr.ia, csr.ja, rf, cf, s.rowfac;
                    post = _SetRho{1}(), sa, ss,
                )
                _sync(backend)
                rho, l2sq, _, _ = _reduced(red)
                l2norm = sqrt(l2sq)
                rho == 0 && (icnvg = 1; break)
                dnorm = sqrt(rho)
                restart = true
                stalled = 0
                continue
            end
        end
        (_is_close(rho, rho0) || _is_close(alpha, alpha0) || _is_close(omega, omega0)) && break
        north && (rho_next = _reduced(red2)[1])
        rho * omega == 0 && break
        rho0 = rho
        alpha0 = alpha
        omega0 = omega
        rho = rho_next
        if newton && !guard && abs(rho) <= eps(Ts) * dnorm * rnorm
            # Breakdown of a Newton–Raphson solve (T6.2): `dhat·r` vanished at the rounding
            # level of the vectors, e.g. after a first iteration from a residual that is
            # nonzero in a few cells only (the first outer iteration of a Newton steady state
            # with the red–black ILU0; ex-gwf-zaidel: 3.7e-31·|dhat|·|r|), and the next step
            # length would be noise. Restart from the current iterate with the shadow residual
            # `dhat = r` (MF6's ims_base_bcgs has no restart; its natural-order ILU0 does not
            # break down there). Other systems with Float64 vectors do not restart, as in MF6; with Float32
            # vectors every system does, see `BCGS_GUARD`.
            @timed_section :update_reduce _reduce_async!(red, backend, _bcgs_restart, _SUM4, n, s.dhat, s.r; post = _SetRho{1}(), sa, ss)
            _sync(backend)
            rho = _reduced(red)[1]
            dnorm = sqrt(rho)
            restart = true
        end
    end
    if !guard && icnvg == 0 && held != 0 && ims == 0 && !(l2norm <= saved)
        _map!(backend, _copy_to, n, s.x, s.saved)
        l2norm = saved
    elseif guard && icnvg == 0 && !(l2norm <= min(unscaled0, BCGS_GUARD.growth * saved))
        _map!(backend, _copy_to, n, s.x, s.saved)
        l2norm = saved == unscaled0 ? l2norm0 : saved  # `l2norm0`: nothing gained (`solve!`)
    end
    held == 0 && (held = ims)
    return KrylovResult((held == 0 ? icnvg : held) == 1, innerit, _status(icnvg, innerit, st.maxiter, held), abs(deltax), abs(rmax), l2norm0, l2norm)
end
