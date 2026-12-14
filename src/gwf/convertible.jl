# Convertible cells and wetting/drying, standard formulation (T6.1), and the
# Newton–Raphson formulation of the conductances (T6.2).
#
# Ports MF6 6.8.2:
# - gwf-npf.f90 `cf_default_flow` / `sgwf_npf_thksat` (saturation per cell), `fc_default_flow`
#   (VARIABLECV, PERCHED), `sgwf_npf_qcalc` (flows), `sgwf_npf_wetdry` / `rewet_check`
#   (REWET: WETFCT, IWETIT, IHDWET; drying of convertible cells), `npf_ad` (old head of a
#   dry wettable cell = its bottom);
# - GwfConductanceUtils.f90 `hcond` / `convertible_standard`, `vcond`.
#
# Precision (PLAN.md 3.7 rule 1): heads are offsets from the cell references `r` (clamped
# into the cell for convertible cells), so the saturation is computed from `h' − bot'` with
# `top' = top − r`, `bot' = bot − r` and `thk = top − bot`, all computed on the host in
# Float64 and rounded once to `T`. Elevations of the neighbour are moved into the cell's
# frame with the reference difference `Δr` (staggered DISU connections only).
#
# Confined models (every ICELLTYPE 0 after THICKSTRT) do not use any of this: their
# `NpfModel.cv` is `nothing` and the kernels take the constant-`condsat` path.
#
# Newton–Raphson (T6.2; model NEWTON option; gwf-npf.f90 `sgwf_npf_thksat`, `fc_default_flow`,
# `fn_default_flow`, `highest_cell_saturation`, `npf_nur`; GwfConductanceUtils.f90
# `convertible_upstream`; SmoothingFunctions.f90 `sQuadraticSaturation`,
# `sQuadraticSaturationDerivative`): the saturation is the quadratic smoothing with
# SATOMEGA 1e-6 (`newton_saturation`), a horizontal conductance with a convertible cell is
# `condsat` times the saturation of the upstream cell (the higher head; the higher-numbered
# cell on a tie), vertical conductances are `condsat` (VARIABLECV, PERCHED and REWET are
# errors with NEWTON), and no cell dries: MF6 skips `sgwf_npf_wetdry`. The Jacobian adds,
# for a convertible upstream cell `u`, `condsat·S'(h_u)·(h_m − h_n)` to the entry of column
# `u` in row `n` (diagonal or off-diagonal) and the matching `·h_u` to the right-hand side,
# so the residual is that of the conductance formulation: `connection_terms` with `jac`.

"""
    ConvertibleNpf{T}

Device data of the saturation-dependent NPF conductances of a model with convertible cells
(T6.1), in the engine precision `T`:

- per node: `icelltype` (`Int32`, 0 confined), `topoff`, `botoff` (`top − r`, `bot − r`),
  `thk` (`top − bot`), and `sat`, the saturation of the last `npf_cf!` (`cf_default_flow`;
  1, or the THICKSTRT saturation, for confined cells);
- per symmetric connection (`njas`): `condsat`, `Δr`, `hyl`/`hyh` (effective K of the
  lower/higher-numbered cell towards the other), `cl1`, `cl2`, `hwva`, and `ihcx` (`ihc`
  plus 4 when the bottom of the lower-numbered cell is above that of the other);
- options: `ivarcv` (VARIABLECV), `idewatcv` (DEWATERED), `iperched` (PERCHED), `icellavg`;
  T6.2: `newton` (the model's NEWTON option: quadratic saturations, upstream conductances
  and the Jacobian terms) and `ihighcellsat` (HIGHEST_CELL_SATURATION; `ihcx` bit 8: the
  bottoms of the two cells differ by at least 0.01).
- T6.11 (HFB6, standard formulation): `hfb` `(njas)`, the hydraulic characteristic of the
  barrier on a connection with a cell of ICELLTYPE 1 (`ihcx` bit 16 set: the barrier is put
  in series with the conductance in every formulation, `hfb_fc`); empty without HFB6.
- T6.15 (multi-model solutions): `ihcx` bit 32, a GWF-GWF exchange connection without the
  exchange's NEWTON in a Newton model: the standard conductance (exg-gwfgwf.f90 `condcalc`,
  `hcond` with `iupstream = 0`, from the Newton saturations) and no Jacobian terms.

Moved to a device with Adapt.
"""
struct ConvertibleNpf{T <: AbstractFloat, V <: AbstractVector{T}, VI <: AbstractVector{Int32}}
    icelltype::VI
    topoff::V
    botoff::V
    thk::V
    sat::V
    condsat::V
    Δr::V
    hyl::V
    hyh::V
    cl1::V
    cl2::V
    hwva::V
    ihcx::VI
    ivarcv::Bool
    idewatcv::Bool
    iperched::Bool
    icellavg::Int32
    newton::Bool
    ihighcellsat::Bool
    hfb::V
end

# Without HFB6 (T6.11): an empty `hfb`.
ConvertibleNpf(icelltype, topoff, botoff, thk, sat, condsat, Δr, hyl, hyh, cl1, cl2, hwva, ihcx, ivarcv, idewatcv, iperched, icellavg, newton, ihighcellsat) =
    ConvertibleNpf(icelltype, topoff, botoff, thk, sat, condsat, Δr, hyl, hyh, cl1, cl2, hwva, ihcx, ivarcv, idewatcv, iperched, icellavg, newton, ihighcellsat, similar(thk, 0))

Adapt.@adapt_structure ConvertibleNpf

Base.eltype(::ConvertibleNpf{T}) where {T} = T

# The ConvertibleNpf of a setup, or `nothing` for a confined model (or without options).
function _convertible_npf(backend, ::Type{T}, s::NpfSetup, options, conn; newton::Bool = false, hfb::Bool = false, standard = nothing) where {T}
    (isnothing(options) || isnothing(conn)) && return nothing
    p = s.properties
    all(==(0), p.icelltype) && return nothing
    dev(x) = backend === Array ? x : _device_copy(backend, x)
    top, bot, r = conn.top, conn.bot, s.r
    ihcx = Vector{Int32}(undef, conn.njas)
    for n in 1:conn.nodes, ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
        m = conn.ja[ii]
        m > n || continue
        j = conn.jas[ii]
        # highest_cell_saturation: `abs(botm − botn) >= DEM2` (bit 8).
        ihcx[j] = conn.ihc[j] + (bot[n] > bot[m] ? 4 : 0) + (abs(bot[m] - bot[n]) >= 1.0e-2 ? 8 : 0)
        # T6.15: an exchange connection with the standard formulation in a Newton model.
        (newton && !isnothing(standard) && standard[j]) && (ihcx[j] += 32)
    end
    return ConvertibleNpf(
        dev(p.icelltype), dev(T.(top .- r)), dev(T.(bot .- r)), dev(T.(top .- bot)), dev(T.(p.sat0)),
        dev(T.(s.condsat)), dev(T.(s.Δr)), dev(T.(s.hyl)), dev(T.(s.hyh)), dev(T.(conn.cl1)), dev(T.(conn.cl2)),
        dev(T.(conn.hwva)), dev(ihcx), options.variablecv, options.dewatered, options.perched, Int32(p.icellavg), newton,
        newton && options.highest_cell_saturation, dev(zeros(T, hfb && !newton ? conn.njas : 0)),
    )
end

"""
    thksat(h, topoff, botoff, thk) -> sat

Saturated fraction of a convertible cell, standard formulation (gwf-npf.f90
`sgwf_npf_thksat`): 1 when the head is at or above the top, else `(h − bot)/(top − bot)`
(not clamped below; a cell with `h <= bot` dries in `wetdry!`). Offsets: `h`, `topoff`,
`botoff` from the same reference, `thk = top − bot`. Device-safe.
"""
@inline thksat(h::T, topoff::T, botoff::T, thk::T) where {T} = h >= topoff ? one(T) : (h - botoff) / thk

"""
    newton_saturation(top, bot, x) -> y

`sQuadraticSaturation(top, bot, x, eps = 1e-6)` (SmoothingFunctions.f90; SATOMEGA of the
Newton formulation, gwf-npf.f90 `check_options`): 0 below `bot`, 1 above `top`, quadratic
within `eps` of either end and linear (slope `1/(1 − eps)`) between; a step at `bot` when
`top <= bot`. Offsets from one reference. Device-safe in the precision of the arguments.
"""
@inline function newton_saturation(top::T, bot::T, x::T) where {T}
    teps = T(1.0e-6)
    b = top - bot
    if b > zero(T)
        br = x < bot ? zero(T) : (x > top ? one(T) : (x - bot) / b)
        av = one(T) / (one(T) - teps)
        bri = one(T) - br
        br < teps && return av * T(0.5) * (br * br) / teps
        br < one(T) - teps && return av * br + T(0.5) * (one(T) - av)
        br < one(T) && return one(T) - ((av * T(0.5) * (bri * bri)) / teps)
        return one(T)
    else
        return x < bot ? zero(T) : one(T)
    end
end

"""
    newton_saturation_derivative(top, bot, x) -> dy/dx

`sQuadraticSaturationDerivative(top, bot, x, eps = 1e-6)` (SmoothingFunctions.f90), the
derivative of `newton_saturation` with respect to the head. Device-safe.
"""
@inline function newton_saturation_derivative(top::T, bot::T, x::T) where {T}
    teps = T(1.0e-6)
    b = top - bot
    br = x < bot ? zero(T) : (x > top ? one(T) : (x - bot) / b)
    av = one(T) / (one(T) - teps)
    bri = one(T) - br
    y = br < teps ? av * br / teps : (br < one(T) - teps ? av : (br < one(T) ? av * bri / teps : zero(T)))
    return y / b
end

# Conductance of the symmetric connection `j` between `lo < hi` (`hcond`/`vcond` of
# GwfConductanceUtils.f90 with the saturations of the last `npf_cf!`), and whether the
# flow is the PERCHED flow from `lo` (`fc_default_flow`, `sgwf_npf_qcalc`). T6.11: with a
# barrier of the standard formulation on the connection (`ihcx` bit 16), the conductance
# with the barrier (`hfb_fc`, `_hfb_conductance`).
@inline function _cv_conductance(cv::ConvertibleNpf{T}, ibound, h, lo, hi, j) where {T}
    c, perched = _cv_npf_conductance(cv, ibound, h, lo, hi, j)
    length(cv.hfb) == 0 && return c, perched
    return @inbounds begin
        code = cv.ihcx[j]
        if (code & Int32(16)) != Int32(0) && ibound[lo] != 0 && ibound[hi] != 0
            c = _hfb_conductance(cv, h, lo, hi, j, code, c)
        end
        c, perched
    end
end

# gwf-hfb.f90 `hfb_fc` (standard formulation, a connection with a cell of ICELLTYPE 1): the
# barrier in series with the NPF conductance `c` of the connection, `c·ch/(c + ch)` with
# `ch = hydchr·faarea`, or `−hydchr·c` for `hydchr <= 0`. The face area is `hwva` for a
# vertical connection, else `hwva` times the face height from the cell tops (the head when
# it is below the top, for ICELLTYPE 1 cells) and bottoms: their overlap for a staggered
# DISU connection (`ihc` 2), else the mean thickness. Offsets: `hi` in the frame of `lo`.
@inline function _hfb_conductance(cv::ConvertibleNpf{T}, h, lo, hi, j, code, c) where {T}
    return @inbounds begin
        chr = cv.hfb[j]
        ihc = code & Int32(3)
        if ihc == Int32(0)
            faarea = cv.hwva[j]
        else
            topn, botn = cv.topoff[lo], cv.botoff[lo]
            (cv.icelltype[lo] == Int32(1) && h[lo] < topn) && (topn = h[lo])
            topm, botm = cv.topoff[hi], cv.botoff[hi]
            (cv.icelltype[hi] == Int32(1) && h[hi] < topm) && (topm = h[hi])
            if ihc == Int32(2)
                dr = cv.Δr[j]
                faheight = min(topn, topm + dr) - max(botn, botm + dr)
            else
                faheight = T(0.5) * ((topn - botn) + (topm - botm))
            end
            faarea = cv.hwva[j] * faheight
        end
        if chr > zero(T)
            ch = chr * faarea
            den = c + ch
            den != zero(T) ? c * ch / den : zero(T)
        else
            -(c * chr)
        end
    end
end

@inline function _cv_npf_conductance(cv::ConvertibleNpf{T}, ibound, h, lo, hi, j) where {T}
    return @inbounds begin
        (ibound[lo] == 0 || ibound[hi] == 0) && return zero(T), false
        ictl = cv.icelltype[lo]
        icth = cv.icelltype[hi]
        csat = cv.condsat[j]
        code = cv.ihcx[j]
        ihc = code & Int32(3)
        if ihc == Int32(0)
            c = csat
            if cv.ivarcv && (ictl != Int32(0) || icth != Int32(0)) && !(h[lo] >= cv.topoff[lo] && h[hi] >= cv.topoff[hi])
                satn = cv.sat[lo]
                satm = cv.sat[hi]
                lobot_higher = (code & Int32(4)) != Int32(0)
                if !cv.idewatcv
                    lobot_higher ? (satm = one(T)) : (satn = one(T))
                else
                    # T6.2 (from T6.1): a saturation below eps(T) is a cell at its bottom.
                    # MF6's absolute heads give exactly 0 there (and a zero conductance);
                    # the offsets resolve it (e.g. 1e-305), and `hwva/denom` would overflow.
                    if lobot_higher
                        satm < one(T) && (satm = zero(T))
                        satn < eps(T) && (satn = zero(T))
                    else
                        satn < one(T) && (satn = zero(T))
                        satm < eps(T) && (satm = zero(T))
                    end
                end
                bovk1 = satn * cv.thk[lo] * T(0.5) / cv.hyl[j]
                bovk2 = satm * cv.thk[hi] * T(0.5) / cv.hyh[j]
                denom = bovk1 + bovk2
                c = denom != zero(T) ? cv.hwva[j] / denom : zero(T)
            end
            perched = cv.iperched && icth != Int32(0) && h[hi] < cv.topoff[hi]
            return c, perched
        else
            (ictl == Int32(0) && icth == Int32(0)) && return csat, false
            satn = cv.sat[lo]
            satm = cv.sat[hi]
            if ihc == Int32(2)
                # Elevations of `hi` in the frame of `lo`.
                dr = cv.Δr[j]
                topn, botn = cv.topoff[lo], cv.botoff[lo]
                topm, botm = cv.topoff[hi] + dr, cv.botoff[hi] + dr
                thn = staggered_thkfrac(topn, botn, satn, topm, botm)
                thm = staggered_thkfrac(topm, botm, satm, topn, botn)
            else
                thn = satn * cv.thk[lo]
                thm = satm * cv.thk[hi]
            end
            return condmean(cv.hyl[j], cv.hyh[j], thn, thm, cv.cl1[j], cv.cl2[j], cv.hwva[j], cv.icellavg), false
        end
    end
end

# Newton (T6.2): the conductance of connection `j` between `lo < hi` and whether `lo` is the
# upstream cell (`dlh = h_hi − h_lo < 0`; `convertible_upstream`, `fn_default_flow`: the
# higher-numbered cell on a tie). Vertical: `condsat` (`vcond` without VARIABLECV);
# horizontal with a convertible cell: the upstream saturation times `condsat`, with
# HIGHEST_CELL_SATURATION both saturations from the geometry of the cell with the higher
# bottom when the bottoms differ by at least 0.01 (`highest_cell_saturation`).
@inline function _newton_conductance(cv::ConvertibleNpf{T}, ibound, h, lo, hi, j, dlh, uplo::Bool) where {T}
    return @inbounds begin
        (ibound[lo] == 0 || ibound[hi] == 0) && return zero(T)
        csat = cv.condsat[j]
        code = cv.ihcx[j]
        (code & Int32(3)) == Int32(0) && return csat
        (cv.icelltype[lo] == Int32(0) && cv.icelltype[hi] == Int32(0)) && return csat
        if cv.ihighcellsat && (code & Int32(8)) != Int32(0)
            # In the frame of `lo`: `hi`'s head is h_lo + dlh.
            if (code & Int32(4)) != Int32(0)
                tp, bt = cv.topoff[lo], cv.botoff[lo]
            else
                dr = cv.Δr[j]
                tp, bt = cv.topoff[hi] + dr, cv.botoff[hi] + dr
            end
            hl = h[lo]
            sat = uplo ? newton_saturation(tp, bt, hl) : newton_saturation(tp, bt, hl + dlh)
        else
            sat = uplo ? cv.sat[lo] : cv.sat[hi]
        end
        sat * csat
    end
end

# Newton (T6.2): `fn_default_flow`'s Jacobian term of row `n` for the connection to `m`,
# `condsat·S'(h_u)·(h_m − h_n)` for the upstream cell `u` (0 when `u` is confined or the
# connection vertical), with `d = h_m − h_n`. Staggered DISU connections take the
# derivative over the overlap of the two cells (`topup`, `botup`).
@inline function _newton_jacobian(cv::ConvertibleNpf{T}, h, n, m, j, up, d) where {T}
    return @inbounds begin
        code = cv.ihcx[j]
        ihc = code & Int32(3)
        (ihc == Int32(0) || cv.icelltype[up] == Int32(0)) && return zero(T)
        tp, bt = cv.topoff[up], cv.botoff[up]
        if ihc == Int32(2)
            # The other cell's elevations in the frame of `up`.
            other = up == n ? m : n
            dr = other > up ? cv.Δr[j] : -cv.Δr[j]
            tp = min(tp, cv.topoff[other] + dr)
            bt = max(bt, cv.botoff[other] + dr)
        end
        cv.condsat[j] * newton_saturation_derivative(tp, bt, h[up]) * d
    end
end

"""
    connection_terms(cond, Δr, jas, ibound, h, n, m, ii[, jac]) -> (a, dd, sb, q, c, dr)

The terms of off-diagonal entry `ii` (row `n`, column `m`) for the row kernels: the matrix
entry `a`, the amount `dd` subtracted from the diagonal, the amount `sb` added to the offset
right-hand side, the flow `q` into `n` at the offset heads `h`, the conductance `c` and the
reference difference `dr = r_m − r_n`. `cond` is `condsat` (a confined model: `a = dd = c`,
`sb = −c·dr`, `q = c·(h'_m − h'_n + dr)`) or a `ConvertibleNpf`; with PERCHED flow from the
upper cell `lo` to `hi` (`fc_default_flow`) the row of `lo` gets `dd = c`, `sb = −c·bot'_lo`,
`a = 0` and the row of `hi` `a = c`, `dd = 0`, `sb = c·bot'_lo`. With the Newton formulation
(T6.2, `cv.newton`) and `jac = true` the Jacobian term `t` of the upstream cell `u`
(`fn_default_flow`) is added to the entry of column `u` (`a += t` or `dd −= t`) and `t·h'_u`
to `sb`; `q` and the residual do not change. Device-safe.
"""
@inline function connection_terms(condsat::AbstractVector, Δr, jas, ibound, h, n, m, ii, jac::Bool = true)
    c, dr = _connection(condsat, Δr, jas, ibound, n, m, ii)
    return c, c, -(c * dr), c * (h[m] - h[n] + dr), c, dr
end

@inline function connection_terms(cv::ConvertibleNpf{T}, Δr, jas, ibound, h, n, m, ii, jac::Bool = true) where {T}
    return @inbounds begin
        j = jas[ii]
        dr = m > n ? Δr[j] : -Δr[j]
        lo, hi = n < m ? (n, m) : (m, n)
        if cv.newton && (cv.ihcx[j] & Int32(32)) != Int32(0)
            # T6.15: an exchange without NEWTON (`condcalc`): the standard conductance.
            c, _ = _cv_npf_conductance(cv, ibound, h, lo, hi, j)
            return c, c, -(c * dr), c * (h[m] - h[n] + dr), c, dr
        elseif cv.newton
            d = h[m] - h[n] + dr
            dlh = n == lo ? d : -d
            # Upstream: `lo` when its head is higher. MF6 compares absolute heads, which tie
            # exactly for equal starting heads; the offsets carry their rounding, so a
            # difference at that level is a tie (the same test in both rows).
            uplo = dlh < -(T(4) * eps(T) * (abs(h[n]) + abs(h[m]) + abs(dr)))
            c = _newton_conductance(cv, ibound, h, lo, hi, j, dlh, uplo)
            a, dd, sb = c, c, -(c * dr)
            if jac && ibound[lo] != 0 && ibound[hi] != 0
                up = uplo ? lo : hi
                t = _newton_jacobian(cv, h, n, m, j, up, d)
                if up == n
                    dd -= t
                    sb += t * h[n]
                else
                    a += t
                    sb += t * h[m]
                end
            end
            return a, dd, sb, c * d, c, dr
        end
        c, perched = _cv_conductance(cv, ibound, h, lo, hi, j)
        if !perched
            return c, c, -(c * dr), c * (h[m] - h[n] + dr), c, dr
        end
        b = cv.botoff[lo]
        if n == lo
            return zero(T), c, -(c * b), c * (b - h[n]), c, dr
        else
            return c, zero(T), c * b, c * (h[m] - b), c, dr
        end
    end
end

# The conductance argument of the row kernels: `condsat` (confined) or the ConvertibleNpf.
_cond_arg(npf) = isnothing(npf.cv) ? npf.condsat : npf.cv

@kernel function npf_sat_kernel!(sat, @Const(icelltype), @Const(topoff), @Const(botoff), @Const(thk), @Const(h), @Const(ibound), newton::Bool)
    n = @index(Global)
    @inbounds if icelltype[n] != Int32(0)
        sat[n] = if ibound[n] == Int32(0)
            zero(eltype(sat))
        elseif newton
            newton_saturation(topoff[n], botoff[n], h[n])
        else
            thksat(h[n], topoff[n], botoff[n], thk[n])
        end
    end
end

"""
    npf_cf!(cv::ConvertibleNpf, h, ibound) -> cv

The saturation `cv.sat` of every convertible cell from the offset heads `h`
(`cf_default_flow`): 0 for a dry cell (`ibound == 0`), `thksat` otherwise
(`newton_saturation` with the Newton formulation, T6.2). Confined cells keep their
saturation. One work item per node.
"""
function npf_cf!(cv::ConvertibleNpf, h, ibound)
    npf_sat_kernel!(get_backend(h), _WG)(cv.sat, cv.icelltype, cv.topoff, cv.botoff, cv.thk, h, ibound, cv.newton; ndrange = length(h))
    return cv
end

# ---------------------------------------------------------------------------------------
# Wetting and drying (gwf-npf.f90 `sgwf_npf_wetdry`, `rewet_check`, `npf_ad`)
# ---------------------------------------------------------------------------------------

"""
    WetDry

Wetting and drying state of a model with convertible cells (T6.1; device arrays in `T`):
`wetdry` (WETDRY by node, 0 for cells that cannot rewet; empty without REWET), the rewet
work arrays `flag`/`flag2` (`Int32`) and `hwet`/`hwet2` (Jacobi passes, see `wetdry!`),
`count` (`Int32[3]`: a pass changed something, IBOUND changed, a constant-head cell went
dry), and the host options `rewet`, `wetfct`, `iwetit`, `ihdwet`.

T6.15, the merged model of a multi-model solution with REWET: the GWF-GWF exchange
connections in the order of the exchanges, `xn1`, `xn2` (the merged nodes of the model-1 and
model-2 cell), `xihc`, `xdr` (`r_2 − r_1`), and `xflag` (per connection the cells it rewetted:
`2i − 1` the model-1 cell, `2i` the model-2 cell), and `skip` (device Bool per CSR entry: the
exchange entries, left out of the models' own rewetting); empty and `nothing` otherwise.
"""
struct WetDry{V, VI, S}
    wetdry::V
    flag::VI
    flag2::VI
    hwet::V
    hwet2::V
    count::VI
    rewet::Bool
    wetfct::Float64
    iwetit::Int
    ihdwet::Int
    xn1::VI
    xn2::VI
    xihc::VI
    xdr::V
    xflag::VI
    skip::S
end

Adapt.@adapt_structure WetDry

# `exchange` (T6.15): `(n1, n2, ihc, dr, skip)` of the exchange connections of a merged model
# (host vectors), or `nothing`.
function WetDry(backend::Backend, ::Type{T}, p::NpfProperties, npf::NpfSpec, nodes::Integer; exchange = nothing) where {T}
    rewet = npf.rewet && !isnothing(p.wetdry)
    nw = rewet ? Int(nodes) : 0
    zi(k) = KernelAbstractions.zeros(backend, Int32, k)
    zt(k) = KernelAbstractions.zeros(backend, T, k)
    wd = rewet ? _device_copy(backend, T.(p.wetdry)) : zt(0)
    if rewet && !isnothing(exchange) && !isempty(exchange[1])
        n1, n2, ihc, dr, skip = exchange
        dev(x) = _device_copy(backend, x)
        x = (dev(Int32.(n1)), dev(Int32.(n2)), dev(Int32.(ihc)), dev(T.(dr)), zi(2 * length(n1)), dev(Vector{Bool}(skip)))
    else
        x = (zi(0), zi(0), zi(0), zt(0), zi(0), nothing)
    end
    return WetDry(wd, zi(nw), zi(nw), zt(nw), zt(nw), zi(3), rewet, Float64(npf.wetfct), Int(npf.iwetit), Int(npf.ihdwet), x...)
end

# One Jacobi pass of `rewet_check` over all dry wettable cells. MF6 loops over the nodes in
# order, and a cell rewetted earlier in the loop (IBOUND 30000) counts as active for the
# later ones: a neighbour `m` counts when it was active (IBOUND > 0) before the call, with
# its head, or when `m < n` was rewetted in this call, with its new head (read from the
# previous pass). Passes repeat until nothing changes; the result is that of the sequential
# loop, since a cell depends only on lower-numbered ones. The first qualifying neighbour in
# CSR order sets the new head (`ihdwet = 0`: bot + WETFCT·(h_m − bot); else bot +
# WETFCT·|WETDRY|).
#
# T6.15: `skip` (a device Bool per CSR entry, or `nothing`) leaves out the exchange entries
# of a merged model: MF6 rewets across an exchange in `gwf_gwf_cf` (`rewet`, before the
# models' `sgwf_npf_wetdry`), `npf_exchange_rewet_kernel!`.
@kernel function npf_rewet_kernel!(
        flagout, hwetout, count, @Const(flagin), @Const(hwetin), @Const(ia), @Const(ja), @Const(jas), @Const(ihcx),
        @Const(Δr), @Const(h), @Const(ibound), @Const(wetdry), @Const(botoff), wetfct, ihdwet::Bool, skip,
    )
    n = @index(Global)
    T = eltype(hwetout)
    @inbounds begin
        f = Int32(0)
        hw = zero(T)
        if ibound[n] == Int32(0) && wetdry[n] != zero(T)
            wd = wetdry[n]
            awd = abs(wd)
            bb = botoff[n]
            turnon = bb + awd
            for ii in (ia[n] + Int32(1)):(ia[n + Int32(1)] - Int32(1))
                _skip_entry(skip, ii) && continue
                m = ja[ii]
                ok = false
                hm = zero(T)
                if ibound[m] > Int32(0)
                    ok = true
                    hm = h[m]
                elseif m < n && flagin[m] != Int32(0)
                    ok = true
                    hm = hwetin[m]
                end
                if ok
                    j = jas[ii]
                    hmn = hm + (m > n ? Δr[j] : -Δr[j])
                    vert = (ihcx[j] & Int32(3)) == Int32(0)
                    if (vert || wd > zero(T)) && hmn >= turnon
                        f = Int32(1)
                        hw = ihdwet ? bb + wetfct * awd : bb + wetfct * (hmn - bb)
                        break
                    end
                end
            end
        end
        flagout[n] = f
        hwetout[n] = hw
        if f != flagin[n] || hw != hwetin[n]
            count[1] = Int32(1)
        end
    end
end

@inline _skip_entry(::Nothing, ii) = false
@inline _skip_entry(skip, ii) = @inbounds skip[ii]

# T6.15: exg-gwfgwf.f90 `rewet` (from `gwf_gwf_cf`, before the models' wetting and drying):
# per exchange connection, in order, `rewet_check` of the model-1 cell with the head and
# IBOUND of the model-2 cell, then of the model-2 cell with those of the model-1 cell as they
# were before (MF6 reads both first). A rewetted cell gets IBOUND 30000 (active for the
# models' rewetting, 1 after it). One work item: the connections are few and the order
# matters (a cell rewetted by an earlier connection is active for the later ones).
@kernel function npf_exchange_rewet_kernel!(
        h, ibound, xflag, count, @Const(xn1), @Const(xn2), @Const(xihc), @Const(xdr), @Const(wetdry), @Const(botoff), wetfct,
        ihdwet::Bool,
    )
    @inbounds for i in eachindex(xn1)
        n = xn1[i]
        m = xn2[i]
        hn = h[n]
        hm = h[m]
        ibdn = ibound[n]
        ibdm = ibound[m]
        dr = xdr[i]
        vert = xihc[i] == Int32(0)
        f1 = _exchange_rewet!(h, ibound, n, hm + dr, ibdm, vert, wetdry, botoff, wetfct, ihdwet)
        f2 = _exchange_rewet!(h, ibound, m, hn - dr, ibdn, vert, wetdry, botoff, wetfct, ihdwet)
        xflag[2 * i - 1] = f1
        xflag[2 * i] = f2
        (f1 != Int32(0) || f2 != Int32(0)) && (count[2] = Int32(1))
    end
end

# `rewet_check` of cell `n` with the neighbour head `hm` (in `n`'s frame) and IBOUND `ibdm`.
@inline function _exchange_rewet!(h, ibound, n, hm, ibdm, vert::Bool, wetdry, botoff, wetfct, ihdwet::Bool)
    T = eltype(h)
    return @inbounds begin
        wd = wetdry[n]
        f = Int32(0)
        if ibound[n] == Int32(0) && wd != zero(T)
            awd = abs(wd)
            bb = botoff[n]
            if (vert || wd > zero(T)) && ibdm > Int32(0) && hm >= bb + awd
                h[n] = ihdwet ? bb + wetfct * awd : bb + wetfct * (hm - bb)
                ibound[n] = Int32(30000)
                f = Int32(1)
            end
        end
        f
    end
end

# Also turns the IBOUND 30000 of the cells an exchange rewetted (T6.15) into 1.
@kernel function npf_rewet_apply_kernel!(h, ibound, count, @Const(flag), @Const(hwet))
    n = @index(Global)
    @inbounds if flag[n] != Int32(0)
        h[n] = hwet[n]
        ibound[n] = Int32(1)
        count[2] = Int32(1)
    elseif ibound[n] == Int32(30000)
        ibound[n] = Int32(1)
    end
end

# `sgwf_npf_wetdry`, drying: a convertible cell whose head is at or below its bottom
# becomes inactive; its head is kept at the bottom (MF6 sets HDRY; the head of a dry cell is
# never read, and the output writes HDRY for IBOUND 0). A constant-head cell going dry
# flags an error.
@kernel function npf_dry_kernel!(h, ibound, count, @Const(icelltype), @Const(topoff), @Const(botoff))
    n = @index(Global)
    @inbounds if ibound[n] != Int32(0) && icelltype[n] != Int32(0)
        hn = h[n]
        ttop = min(topoff[n], hn)
        if ttop - botoff[n] <= zero(hn)
            if ibound[n] < Int32(0)
                count[3] = Int32(1)
            else
                ibound[n] = Int32(0)
                h[n] = botoff[n]
                count[2] = Int32(1)
            end
        end
    end
end

# `npf_ad`: the old head of a dry wettable cell is its bottom.
@kernel function npf_ad_kernel!(hold, @Const(ibound), @Const(wetdry), @Const(botoff))
    n = @index(Global)
    @inbounds if wetdry[n] != zero(eltype(wetdry)) && ibound[n] == Int32(0)
        hold[n] = botoff[n]
    end
end

"""
    npf_ad!(wd::WetDry, cv::ConvertibleNpf, hold, ibound)

The old heads of dry cells that can rewet are set to their bottom (`npf_ad` with REWET),
at the start of a time step.
"""
function npf_ad!(wd::WetDry, cv::ConvertibleNpf, hold, ibound)
    wd.rewet || return nothing
    npf_ad_kernel!(get_backend(hold), _WG)(hold, ibound, wd.wetdry, cv.botoff; ndrange = length(hold))
    return nothing
end

"""
    wetdry_device!(wd::WetDry, cv::ConvertibleNpf, csr, Δr, h, ibound, kiter) -> (changed, chd_dry, rewetted, xrewetted)

`sgwf_npf_wetdry` for outer iteration `kiter` (0 at the start of the run): with REWET and
`kiter % IWETIT == 0` the dry wettable cells next to a wet enough cell are rewetted
(`rewet_check`, Jacobi passes until nothing changes, then applied), then convertible cells
with heads at or below their bottom are dried. Returns whether IBOUND changed, whether a
constant-head cell went dry (one synchronisation per pass) and the device flags of the
rewetted cells (nonzero for a cell rewetted in this call; `nothing` when no rewetting was
tried). T6.15: in a merged model with exchange connections (`wd.xn1`), at an outer
iteration (`kiter > 0`) the exchange rewetting comes first (`npf_exchange_rewet_kernel!`);
`xrewetted` is then its `wd.xflag` (else `nothing`).
"""
function wetdry_device!(wd::WetDry, cv::ConvertibleNpf, csr::CsrStructure, Δr, h, ibound, kiter::Integer)
    backend = get_backend(h)
    nodes = length(h)
    T = eltype(h)
    fill!(wd.count, Int32(0))
    rewetted = nothing
    xrewetted = nothing
    xchanged = false
    if wd.rewet && kiter % wd.iwetit == 0
        if kiter > 0 && !isempty(wd.xn1)
            npf_exchange_rewet_kernel!(backend, 1)(
                h, ibound, wd.xflag, wd.count, wd.xn1, wd.xn2, wd.xihc, wd.xdr, wd.wetdry, cv.botoff, T(wd.wetfct), wd.ihdwet != 0;
                ndrange = 1,
            )
            xrewetted = wd.xflag
            xchanged = Array(wd.count)[2] != 0
        end
        fill!(wd.flag, Int32(0))
        fill!(wd.hwet, zero(T))
        fin, hin, fout, hout = wd.flag, wd.hwet, wd.flag2, wd.hwet2
        for _ in 1:(nodes + 1)
            fill!(wd.count, Int32(0))
            npf_rewet_kernel!(backend, _WG)(
                fout, hout, wd.count, fin, hin, csr.ia, csr.ja, csr.jas, cv.ihcx, Δr, h, ibound, wd.wetdry, cv.botoff,
                T(wd.wetfct), wd.ihdwet != 0, wd.skip; ndrange = nodes,
            )
            fin, hin, fout, hout = fout, hout, fin, hin
            Array(wd.count)[1] == 0 && break
        end
        fill!(wd.count, Int32(0))
        npf_rewet_apply_kernel!(backend, _WG)(h, ibound, wd.count, fin, hin; ndrange = nodes)
        rewetted = fin
    end
    npf_dry_kernel!(backend, _WG)(h, ibound, wd.count, cv.icelltype, cv.topoff, cv.botoff; ndrange = nodes)
    c = Array(wd.count)
    return c[2] != 0 || xchanged, c[3] != 0, rewetted, xrewetted
end
