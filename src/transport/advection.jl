# Advection (tsp-adv.f90, InterpolationScheme/*.f90): the face concentration of a connection
# from the cells on both sides, `c_face = (1 - w)·c_n + w·c_m`, and the ATS_PERCEL time step.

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
    face_weight(scheme, jas, n, m, ii, q) -> w

The weight of cell `m` in the face concentration of entry `ii` (row `n`, column `m`) with flow
`q` into `n`; that of cell `n` is `1 - w`. A higher-order scheme (T9.7) adds its correction to
the flux instead.
"""
@inline face_weight(::UpstreamScheme, jas, n, m, ii, q) = q < zero(q) ? zero(q) : one(q)
@inline function face_weight(s::CentralScheme, jas, n, m, ii, q)
    w = @inbounds s.wlow[jas[ii]]
    return m < n ? w : one(w) - w
end
# No ADV6 package: no advective flux (the flow into the row is taken as zero).
@inline face_weight(::Nothing, jas, n, m, ii, q) = zero(q)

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

# The scheme of the ADV6 package of `spec`, on the device.
function advection_scheme(backend::Backend, ::Type{T}, adv::Union{Nothing, AdvSpec}, conn::Connectivity) where {T}
    isnothing(adv) && return nothing
    return adv.scheme === :central ? CentralScheme(_device_copy(backend, T.(central_weights(conn)))) : UpstreamScheme()
end

# The largest of the flows through cell `i` (in or out) over its saturated pore volume: the
# inverse of `adv_dt`'s step for ATS_PERCEL 1.
@inline function _courant_term(::Type{Ta}, i, ia, ja, flowja, sat, pore, ibound) where {Ta}
    z = zero(Ta)
    @inbounds begin
        ibound[i] == Int32(0) && return (z, z, z, z)
        qin, qout = z, z
        for ii in (ia[i] + Int32(1)):(ia[i + 1] - Int32(1))
            ibound[ja[ii]] == Int32(0) && continue
            q = Ta(flowja[ii])
            q < z ? (qout -= q) : (qin += q)
        end
        q = max(qin, qout)
        q < Ta(eps(Float64)) && return (z, z, z, z)  # DPREC
        return (q / (Ta(pore[i]) * Ta(sat[i])), z, z, z)
    end
end
