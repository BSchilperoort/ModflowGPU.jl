# Exact elimination for grids in which no cell has more than two neighbours (T9.18): a row, a column or a DISU
# chain of cells. MF6's ILU0 in natural order drops nothing on a row or column, so it is the exact LU
# decomposition and its inner solver needs one or two iterations however long the row is. A multicolour ILU0 passes
# information on by a few cells per iteration, so on a long, nearly steady row BiCGSTAB does not get to the end within
# INNER_MAXIMUM. This is the same exact factorisation in a form that runs in parallel: parallel cyclic reduction.
#
# The cells are put in chain order (`order`; the cells of one chain are contiguous). In pass `k` every row eliminates
# its neighbours at a distance `s = 2^(k−1)`, which couples it to those at `2s`; after `ceil(log2(length))` passes
# only the diagonal is left. The multipliers `lower` and `upper` of each pass are kept, so an application repeats only
# the operations on the right-hand side. As in MF6's ILU0 there is no pivoting.
#
# Cells cut off by dry cells, without storage or a boundary, make a singular block (T9.20). In MF6 the last pivot is then
# rounding, so the heads of the whole block move far in one step, down when it loses water: it falls dry and the
# iterations converge. Here every row ends with a pivot of its own, all rounding, with random signs, which moved the
# cells of the block in different directions, for ever. So `e`, the size of the terms whose rounding is left in a pivot
# (carried through the passes), tells what is rounding: such a pivot becomes one of that size with the sign of the
# diagonal. Not simply the largest diagonal eliminated: next to a constant head or a boundary with a large conductance
# that would replace good pivots.
#
# Float32 (T9.22): with the row sums of a `FluxMatrix` the passes carry those (`t`) too, and the diagonal is `t` minus the two neighbours. All terms then have the same sign (flow), nothing cancels, and the
# pivots have their full precision; the diagonal of a long row with little storage or boundary flow in Float32 is as wrong as those are large. Only a pivot of zero or with the wrong sign is replaced then.

"""
    chain_order(ia, ja) -> Union{Nothing, NamedTuple}

The cells of a CSR structure in chain order when every cell has at most two neighbours and no
chain is closed, else `nothing`: `order` (node per position), and for each position the first and
the last position of its chain, `first` and `last`.
"""
function chain_order(ia::AbstractVector{<:Integer}, ja::AbstractVector{<:Integer})
    n = length(ia) - 1
    all(i -> ia[i + 1] - ia[i] <= 3, 1:n) || return nothing
    neighbours(i) = (ja[ii] for ii in ia[i]:(ia[i + 1] - 1) if ja[ii] != i)
    order, lo, hi = Int32[], Int32[], Int32[]
    seen = falses(n)
    for start in 1:n
        (seen[start] || count(Returns(true), neighbours(start)) == 2) && continue
        p0 = length(order) + 1
        i = start
        while i != 0
            seen[i] = true
            push!(order, i)
            i = something(_first_node(j -> !seen[j], neighbours(i)), 0)
        end
        p1 = length(order)
        append!(lo, fill(Int32(p0), p1 - p0 + 1))
        append!(hi, fill(Int32(p1), p1 - p0 + 1))
    end
    # What is left are closed chains.
    return length(order) == n ? (; order, first = lo, last = hi) : nothing
end

function _first_node(f, nodes)
    for j in nodes
        f(j) && return j
    end
    return nothing
end

"""
    TridiagonalPreconditioner(backend, csr, T)

The exact solve of a matrix whose cells form chains (`chain_order`), by parallel cyclic reduction in `T`, the Krylov
precision also in `:mixed`: in Float32 a nearly steady row with SCHEME CENTRAL and no dispersion ended up to 2 off
(concentrations of 0 to 1). `:auto` selects it (`auto_preconditioner`).
"""
struct TridiagonalPreconditioner{VI <: AbstractVector{Int32}, VP <: AbstractVector, MP <: AbstractMatrix} <: AbstractPreconditioner
    order::VI
    first::VI
    last::VI
    lower::MP
    upper::MP
    dinv::VP
    # The matrix (setup) and the right-hand side (application) before and after a pass.
    a::NTuple{2, VP}
    b::NTuple{2, VP}
    c::NTuple{2, VP}
    d::NTuple{2, VP}
    e::NTuple{2, VP}  # `eps(T)·e[p]` is the size of the rounding error of `b[p]`
    t::NTuple{2, VP}  # the sum of the row (Float32), else empty
end

Adapt.@adapt_structure TridiagonalPreconditioner

function TridiagonalPreconditioner(backend::Backend, csr, ::Type{T}) where {T}
    chains = chain_order(Array(csr.ia), Array(csr.ja))
    isnothing(chains) && throw(ArgumentError("the tridiagonal preconditioner needs a grid in which no cell has more than two neighbours"))
    n = Int(csr.nodes)
    longest = maximum(chains.last .- chains.first .+ 1; init = 1)
    passes = ceil(Int, log2(longest))
    device(v) = copyto!(KernelAbstractions.allocate(backend, Int32, n), v)
    z(dims...) = KernelAbstractions.zeros(backend, T, dims...)
    nt = T === Float32 ? n : 0
    return TridiagonalPreconditioner(
        device(chains.order), device(chains.first), device(chains.last), z(n, passes), z(n, passes), z(n),
        (z(n), z(n)), (z(n), z(n)), (z(n), z(n)), (z(n), z(n)), (z(n), z(n)), (z(nt), z(nt)),
    )
end

# The scaled row of position `p`: `a·x[p−1] + b·x[p] + c·x[p+1]`. With row sums (`t`) without the scales of the columns, which `_tri_invert` then has.
@inline function _tri_row(p, a, b, c, e, t, order, amat, rowsum, ia, ja, rowfac, colfac)
    T = eltype(b)
    @inbounds begin
        n = order[p]
        before = p > 1 ? order[p - 1] : zero(n)
        after = p < length(order) ? order[p + 1] : zero(n)
        ap = cp = zero(T)
        for ii in (ia[n] + Int32(1)):(ia[n + 1] - Int32(1))
            m = ja[ii]
            v = rowfac[n] * T(amat[ii])
            t === nothing && (v *= colfac[m])
            m == before && (ap = v)
            m == after && (cp = v)
        end
        a[p] = ap
        if t === nothing
            b[p] = rowfac[n] * T(amat[ia[n]]) * colfac[n]
        else
            t[p] = rowfac[n] * rowsum[n]
            b[p] = t[p] - ap - cp
        end
        c[p] = cp
        e[p] = abs(b[p])
    end
    return nothing
end

@inline function _tri_eliminate(p, k, s, a2, b2, c2, e2, t2, lower, upper, a, b, c, e, t, first, last)
    T = eltype(b)
    @inbounds begin
        bp = b[p]
        ep = e[p]
        l = u = an = cn = zero(T)
        if p - s >= first[p]
            m = p - s
            l = b[m] != zero(T) ? -a[p] / b[m] : zero(T)
            an = l * a[m]
            x = l * c[m]
            bp += x
            b[m] != zero(T) && (ep = max(ep, abs(x / b[m]) * e[m]))
        end
        if p + s <= last[p]
            m = p + s
            u = b[m] != zero(T) ? -c[p] / b[m] : zero(T)
            cn = u * c[m]
            x = u * a[m]
            bp += x
            b[m] != zero(T) && (ep = max(ep, abs(x / b[m]) * e[m]))
        end
        if t2 !== nothing
            tp = t[p]
            p - s >= first[p] && (tp += l * t[p - s])
            p + s <= last[p] && (tp += u * t[p + s])
            t2[p] = tp
            bp = tp - an - cn
        end
        lower[p, k], upper[p, k] = l, u
        a2[p], b2[p], c2[p], e2[p] = an, bp, cn, ep
    end
    return nothing
end

@inline function _tri_invert(p, dinv, b, e, sums::Bool, order, amat, ia, rowfac, colfac)
    T = eltype(b)
    @inbounds begin
        n = order[p]
        v = b[p]
        diag = rowfac[n] * T(amat[ia[n]])
        sums || (diag *= colfac[n])
        tiny = eps(T) * e[p]
        if (sums ? v == zero(T) : abs(v) <= tiny) || (signbit(v) != signbit(diag) && abs(v) <= T(100) * tiny)
            v = copysign(tiny, diag)
        end
        sums && (v *= colfac[n])
        dinv[p] = v != zero(T) ? inv(v) : one(T)
    end
    return nothing
end

@inline function _tri_gather(p, d, r, order)
    @inbounds d[p] = convert(eltype(d), r[order[p]])
    return nothing
end

@inline function _tri_reduce(p, k, s, d2, d, lower, upper, first, last)
    @inbounds begin
        v = d[p]
        p - s >= first[p] && (v += lower[p, k] * d[p - s])
        p + s <= last[p] && (v += upper[p, k] * d[p + s])
        d2[p] = v
    end
    return nothing
end

@inline function _tri_scatter(p, z, d, dinv, order)
    @inbounds z[order[p]] = convert(eltype(z), dinv[p] * d[p])
    return nothing
end

function precond_setup!(P::TridiagonalPreconditioner, solver, amat)
    backend = get_backend(P.dinv)
    csr = solver.csr
    n = length(P.dinv)
    rowsum = _row_sums(amat)
    sums = !isnothing(rowsum)
    t = sums ? P.t : (nothing, nothing)
    _map!(backend, _tri_row, n, P.a[1], P.b[1], P.c[1], P.e[1], t[1], P.order, _entries(amat), rowsum, csr.ia, csr.ja, solver.rowfac, solver.colfac)
    i, o = 1, 2
    for k in axes(P.lower, 2)
        _map!(backend, _tri_eliminate, n, k, 1 << (k - 1), P.a[o], P.b[o], P.c[o], P.e[o], t[o], P.lower, P.upper, P.a[i], P.b[i], P.c[i], P.e[i], t[i], P.first, P.last)
        i, o = o, i
    end
    _map!(backend, _tri_invert, n, P.dinv, P.b[i], P.e[i], sums, P.order, _entries(amat), csr.ia, solver.rowfac, solver.colfac)
    return P
end

function precond_apply!(z, P::TridiagonalPreconditioner, r)
    backend = get_backend(z)
    n = length(z)
    _map!(backend, _tri_gather, n, P.d[1], r, P.order)
    i, o = 1, 2
    for k in axes(P.lower, 2)
        _map!(backend, _tri_reduce, n, k, 1 << (k - 1), P.d[o], P.d[i], P.lower, P.upper, P.first, P.last)
        i, o = o, i
    end
    _map!(backend, _tri_scatter, n, z, P.d[i], P.dinv, P.order)
    return z
end
