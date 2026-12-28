# Advection (tsp-adv.f90, InterpolationScheme/*.f90): the face concentration of a connection
# from the cells on both sides, `c_face = (1 - w)·c_n + w·c_m`, for TVD and UTVD (T9.7) plus a limited
# part that MF6 has on the right-hand side, and the ATS_PERCEL time step.

"The face scheme UPSTREAM (UpstreamScheme.f90): the concentration of the cell the water leaves."
struct UpstreamScheme end

"""
    CentralScheme(wlow)

The face scheme CENTRAL (CentralDifferenceScheme.f90). `wlow` holds, per symmetric connection
(`jas`), the weight of its lower-numbered cell.
"""
struct CentralScheme{V}
    wlow::V
end
Adapt.@adapt_structure CentralScheme

"""
    TvdScheme

The face scheme TVD (TVDScheme.f90): UPSTREAM plus a van Leer correction from the cell with the largest
inflow into the upstream cell. `len` `(njas)`: the length `cl1 + cl2` of each symmetric connection. Per cell
(`second_upstream!`, when the flows or IBOUND change) `up`, the active neighbour with the largest inflow (the first
in the order of `ja` for equal flows, 0 without inflow), and `uplen`, the length of that connection.
"""
struct TvdScheme{V, VI}
    len::V
    up::VI
    uplen::V
end
Adapt.@adapt_structure TvdScheme

"""
    UtvdScheme

The face scheme UTVD (UTVDScheme.f90): UPSTREAM plus a van Leer correction from the least-squares gradient of the
upstream cell. The grid, made on the host in Float64: per entry of `ja` the weights `R` `(3, nja)` of the gradient
(`gradient_weights`), per symmetric connection the vector `d` `(3, njas)` from the lower- to the higher-numbered
cell and `wlow`, `cl1 / (cl1 + cl2)`. Of the concentrations (`set_field!`, MF6's `set_field` in every `adv_fc` and `adv_cq`): the
gradients `grad` `(3, nodes)` (CachedGradient.f90) and `lo` and `hi`, the smallest and largest concentration of a
cell and its neighbours (LocalCellExtrema.f90). As in MF6 these take the 1e30 of dry neighbours too.
In Float32, on a grid where weights are large, `R` and `d` are those of `scaled_gradient_weights`.
`gdry` `(2, njas)`, not in Float64 (0 × 0): the part of the dry neighbours of the lower- (row 1) and the higher-numbered cell in
the difference `∇c·d`, from the host (`dry_gradients!`); `grad` is then that of the other neighbours.
"""
struct UtvdScheme{V, M}
    R::M
    d::M
    gdry::M
    wlow::V
    grad::M
    lo::V
    hi::V
end
Adapt.@adapt_structure UtvdScheme

const HighOrderScheme = Union{TvdScheme, UtvdScheme}

"""
    face_weight(scheme, jas, n, m, ii, q) -> w

The weight of cell `m` in the face concentration of entry `ii` (row `n`, column `m`) with flow
`q` into `n`; that of cell `n` is `1 - w`. TVD and UTVD: that of UPSTREAM (`high_order_flux` adds the rest).
"""
@inline face_weight(::Union{UpstreamScheme, HighOrderScheme}, jas, n, m, ii, q) = q < zero(q) ? zero(q) : one(q)
@inline function face_weight(s::CentralScheme, jas, n, m, ii, q)
    w = @inbounds s.wlow[jas[ii]]
    return m < n ? w : one(w) - w
end
# No ADV6 package: no advective flux (the flow into the row is taken as zero).
@inline face_weight(::Nothing, jas, n, m, ii, q) = zero(q)

"""
    high_order_flux(scheme, jas, n, m, ii, q, c) -> f

The limited part of the advective flux into cell `n` over entry `ii` (row `n`, column `m`) with flow `q`, from the
concentrations `c`: MF6's `-qnm·phi_face%rhs`. Zero for UPSTREAM and CENTRAL.
"""
@inline high_order_flux(scheme, jas, n, m, ii, q, c) = zero(q)

# The concentrations with what rounding them left (`Remainder`, Float32): the limiter takes ratios of differences between neighbours, and with
# rounded concentrations it keeps the outer iterations going in a cycle.
struct SummedVector{C, L}
    c::C
    low::L
end
Adapt.@adapt_structure SummedVector
@inline _summed(c, ::Nothing) = c
@inline _summed(c, x) = SummedVector(c, x.low)
@inline _minus(c, m, n) = @inbounds c[m] - c[n]
@inline _minus(x::SummedVector, m, n) = @inbounds (x.c[m] - x.c[n]) + (x.low[m] - x.low[n])
@inline _value(c, n) = @inbounds c[n]
@inline _value(x::SummedVector, n) = @inbounds x.c[n]

# Half the van Leer limiter times `b`, for the ratio `a/b` of the gradients: θ(r)·b/2 = |r|/(1 + |r|)·b for r > 0. In this
# form nothing overflows in Float32 where `a` holds the 1e30 of a dry cell.
@inline _van_leer(a, b) = (a > zero(a)) == (b > zero(b)) && a != zero(a) ? b / (one(b) + b / a) : zero(b)

@inline function high_order_flux(s::TvdScheme, jas, n, m, ii, q, c)
    z = zero(q)
    @inbounds begin
        iup, idn = q > z ? (m, n) : (n, m)
        i2 = s.up[iup]
        i2 == Int32(0) && return z
        b = _minus(c, idn, iup)
        abs(b) > oftype(b, eps(Float64)) || return z  # DPREC
        return q * _van_leer(_minus(c, iup, i2) / s.uplen[iup] * s.len[jas[ii]], b)
    end
end

@inline function high_order_flux(s::UtvdScheme, jas, n, m, ii, q, c)
    z = zero(q)
    @inbounds begin
        iup, idn = q > z ? (m, n) : (n, m)
        b = _minus(c, idn, iup)
        abs(b) < oftype(b, 100 * eps(Float64)) && return z  # DSAME
        j = jas[ii]
        o = size(s.d, 1) == 6 && iup > idn ? 3 : 0
        g = s.grad[1, iup] * s.d[o + 1, j] + s.grad[2, iup] * s.d[o + 2, j] + s.grad[3, iup] * s.d[o + 3, j]
        if size(s.gdry, 2) > 0
            gd = s.gdry[iup < idn ? 1 : 2, j]
            g = isnan(gd) ? z : g + gd
        end
        iup > idn && (g = -g)
        # The virtual concentration (Darwish) within the extrema, minus that of `iup`.
        v = b - (g + g)
        v = min(v, s.hi[iup])
        v = max(v, max(s.lo[iup], -_value(c, iup)))
        w = iup < idn ? s.wlow[j] : one(q) - s.wlow[j]
        a = -v
        h = _van_leer(a, b)
        return q * w * (h + h)
    end
end

# The flux with the limited part (nothing to add without: the sums then stay bitwise as they are).
@inline _add_high_order(scheme, s, r, sc, jas, n, m, ii, q, c) = (s, r, sc)
@inline function _add_high_order(scheme::HighOrderScheme, s, r, sc, jas, n, m, ii, q, c)
    f = high_order_flux(scheme, jas, n, m, ii, q, c)
    s, r = _sum_add(s, r, -f)
    return s, r, sc + abs(f)
end
@inline _plus_high_order(f, scheme, jas, n, m, ii, q, c) = f
@inline _plus_high_order(f, scheme::HighOrderScheme, jas, n, m, ii, q, c) = f + high_order_flux(scheme, jas, n, m, ii, q, c)

@kernel function second_upstream_kernel!(up, uplen, @Const(ia), @Const(ja), @Const(jas), @Const(flowja), @Const(ibound), @Const(len))
    n = @index(Global)
    T = eltype(uplen)
    @inbounds begin
        k, qmax, l = Int32(0), zero(T), zero(T)
        for ii in (ia[n] + Int32(1)):(ia[n + 1] - Int32(1))
            ibound[ja[ii]] == Int32(0) && continue
            q = flowja[ii]
            if q > qmax
                qmax, k, l = q, ja[ii], len[jas[ii]]
            end
        end
        up[n], uplen[n] = k, l
    end
end

"""
    second_upstream!(scheme, csr, flowja, ibound) -> scheme

What a scheme takes from the flows and IBOUND: the second upstream cells of TVD.
"""
second_upstream!(scheme, csr, flowja, ibound) = scheme
function second_upstream!(s::TvdScheme, csr, flowja, ibound)
    second_upstream_kernel!(get_backend(s.up), _WG)(s.up, s.uplen, csr.ia, csr.ja, csr.jas, flowja, ibound, s.len; ndrange = length(s.up))
    return s
end

@kernel function gradient_kernel!(grad, lo, hi, dry, @Const(R), @Const(ia), @Const(ja), c)
    n = @index(Global)
    T = eltype(lo)
    @inbounds begin
        gx, gy, gz, a, b = ntuple(_ -> zero(T), Val(5))
        for ii in (ia[n] + Int32(1)):(ia[n + 1] - Int32(1))
            d = _minus(c, ja[ii], n)
            dc = _value(c, ja[ii]) == dry ? zero(T) : d
            gx += R[1, ii] * dc
            gy += R[2, ii] * dc
            gz += R[3, ii] * dc
            a, b = min(a, d), max(b, d)
        end
        grad[1, n], grad[2, n], grad[3, n] = gx, gy, gz
        lo[n], hi[n] = a, b
    end
end

"""
    set_field!(scheme, csr, c, remainder) -> scheme

What a scheme computes once per outer iteration from the concentrations `c` (with their `Remainder` or `nothing`): the gradients and, minus the concentration of the cell,
the local extrema of UTVD.
"""
set_field!(scheme, csr, c, remainder) = scheme
function set_field!(s::UtvdScheme, csr, c, remainder)
    gradient_kernel!(get_backend(c), _WG)(s.grad, s.lo, s.hi, _separate_dry(s, eltype(c)), s.R, csr.ia, csr.ja, _summed(c, remainder); ndrange = length(c))
    return s
end
# The concentration whose cells `gradient_kernel!` leaves out: none in Float64 (NaN equals nothing).
_separate_dry(::UtvdScheme, ::Type{Float64}) = NaN
_separate_dry(::UtvdScheme, ::Type{T}) where {T} = DHDRY(T)

"""
    central_weights(conn::Connectivity) -> Vector{Float64}

`CentralScheme.wlow` per symmetric connection: `l_m / (l_n + l_m)` for the lower-numbered cell
`n`, with the distances to the shared face `cl1`, `cl2`; a vertical connection takes half the cell
thicknesses, as if saturated. Host, Float64.
"""
function central_weights(conn::Connectivity)
    w = zeros(Float64, conn.njas)
    for n in 1:conn.nodes, ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
        m = conn.ja[ii]
        m > n || continue
        j = conn.jas[ii]
        ln, lm = conn.ihc[j] == 0 ? (0.5 * (conn.top[n] - conn.bot[n]), 0.5 * (conn.top[m] - conn.bot[m])) : (conn.cl1[j], conn.cl2[j])
        w[j] = lm / (ln + lm)
    end
    return w
end

_offdiagonals(conn) = (ii for n in 1:conn.nodes for ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1))

# The scheme of the ADV6 package of `spec`, on the device.
function advection_scheme(backend::Backend, ::Type{T}, adv::Union{Nothing, AdvSpec}, conn::Connectivity) where {T}
    isnothing(adv) && return nothing
    dev(a) = _device_copy(backend, T.(a))
    z(dims...) = KernelAbstractions.zeros(backend, T, dims...)
    n = Int(conn.nodes)
    adv.scheme === :central && return CentralScheme(dev(central_weights(conn)))
    adv.scheme === :tvd && return TvdScheme(dev(conn.cl1 .+ conn.cl2), KernelAbstractions.zeros(backend, Int32, n), z(n))
    if adv.scheme === :utvd
        # `connection_vector` of a DISU grid.
        conn.njas > 0 && isempty(conn.xc) && throw(MF6InputError(adv.file, 0, "Cannot calculate unit vector components for DISU grid if VERTEX data are not specified"))
        d = connection_vectors(conn)
        gdry = T === Float64 ? z(0, 0) : z(2, Int(conn.njas))
        R = gradient_weights(conn, d)
        # Weights that are large for the distances: Float32 cannot resolve them.
        T !== Float64 && any(ii -> maximum(abs, view(R, :, ii)) * LinearAlgebra.norm(view(d, :, conn.jas[ii])) > 100, _offdiagonals(conn)) && ((R, d) = scaled_gradient_weights(conn, d))
        return UtvdScheme(dev(R), dev(d), gdry, dev(conn.cl1 ./ (conn.cl1 .+ conn.cl2)), z(3, n), z(n), z(n))
    end
    return UpstreamScheme()
end

# The largest of the flows through cell `i` (in or out) over its saturated pore volume: the
# inverse of `adv_dt`'s step for ATS_PERCEL 1. `mask`: `_computes`.
@inline function _courant_term(::Type{Ta}, i, ia, ja, flowja, sat, pore, ibound, mask) where {Ta}
    z = zero(Ta)
    @inbounds begin
        ibound[i] == Int32(0) && return (z, z, z, z)
        qin, qout = z, z
        for ii in (ia[i] + Int32(1)):(ia[i + 1] - Int32(1))
            (ibound[ja[ii]] == Int32(0) || !_computes(mask, ii)) && continue
            q = Ta(flowja[ii])
            q < z ? (qout -= q) : (qin += q)
        end
        q = max(qin, qout)
        q < Ta(eps(Float64)) && return (z, z, z, z)  # DPREC
        return (q / (Ta(pore[i]) * Ta(sat[i])), z, z, z)
    end
end
