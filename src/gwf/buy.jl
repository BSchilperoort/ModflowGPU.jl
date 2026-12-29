# Variable density: the Buoyancy Package BUY6 (T9.14).
#
# Ports MF6 6.8.2 gwf-buy.f90: `buy_ad`/`buy_calcdens` (density from the concentrations of the transport models), `buy_calcelev`,
# `buy_fc` with `calchhterms` (hydraulic head formulation, HHFORMULATION_RHS), `buy_cq`,
# `buy_cf_bnd` with `buy_cf_ghb`, `buy_cf_riv`, `buy_cf_drn` and `get_bnd_density`, `buy_ar` and `buy_rp` (checks); of exg-gwfgwt.f90
# `set_concentration_pointer`; of GwfGwfConnection.f90 `validateGwfExchange` (the interface model of two models with BUY6).
#
# Order (gwf.f90): `gwf_ad` computes the density from the concentrations that the transport models have at that moment, so a flow solution uses
# those of the previous time step, of the previous pass of the Picard loop (MXITER > 1), or of the failed try of an ATS step
# (`start_timestep!`). The density is constant during the outer iterations; the elevation follows the saturation (`buy_cf`, after `npf_cf`).
#
# Form (PLAN.md section 3.7). MF6 adds to the flow from `m` to `n` with conductance `c`, densities over DENSEREF `ρ`, `w = cl_n/(cl_n + cl_m)`,
# `ρ̄ = w·ρ_n + (1 − w)·ρ_m`, `Δρ = ρ_m − ρ_n` and elevations `z`
#
#     amatnm·h_m − amatnn·h_n − c·Δρ·((1 − w)·z_n + w·z_m),   amatnm = c·(ρ̄ − 1 + w·Δρ),   amatnn = c·(ρ̄ − 1 − (1 − w)·Δρ),
#
# three terms that cancel to a small flow. It is the same as
#
#     c·(ρ̄ − 1)·(h_m − h_n) + c·Δρ·((1 − w)·(h_n − z_n) + w·(h_m − z_m)),
#
# in which every difference is one of offsets from the reference of one cell. The engine stores the density as `drel = ρ − 1`, computed from the
# concentrations without adding 1, and the elevation as the offset `z' = z − r`. HHFORMULATION_RHS has the same flow, so also the same residual;
# only the matrix differs.
#
# MF6 computes the conductance `c` of these terms in BUY itself, from the saturations as they are: PERCHED and HIGHEST_CELL_SATURATION do not change it.
# `calchhterms` gives `hcond` the lengths `cl1` and `cl2` of the connection in the order of its two cells, also in the row of the second one, where `n` and `m` are
# the other way round. So in the standard formulation, where the conductance follows the thickness of the water, a connection with `cl1 ≠ cl2` has another
# density term in the row of its second cell than in that of the first, and the water balance is not exactly closed. FLOW-JA-FACE has the flow of the first row (`buy_cq`).
# At a GWF-GWF exchange the first cell is that of the interface model (`_interface_second`). The engine does the same (`_CV_BUYHI`, `_second_row`).
#
# HFB6 with cells that can be partly saturated (`hfb_fc`, after `buy_fc`) takes the off-diagonal entry, with the density term, as the
# conductance in series with the barrier, and then replaces the entries of both cells. The density terms on the right-hand side stay. In
# the default formulation the flow is then not the same in the two rows, and depends on the datum of the elevations; FLOW-JA-FACE has the flow through
# the barrier without a density term (`hfb_cq`). The engine does the same (`_barrier_terms`).

"""
    BuyNpf{T}

The conductance argument of the row kernels for a model with BUY6 (T9.14): `cond`, that of the model without it (`condsat` or a `ConvertibleNpf`),
per cell the density over DENSEREF minus one `drel` and the elevation `z` as an offset from the reference head, per symmetric connection the
weight `wlo` of the lower-numbered cell in the average density (`cl1/(cl1 + cl2)`; with a minus sign: HHFORMULATION_RHS where `iform` is 2 because other models of the
solution do not have it; -2: no density term), `rabs`, the reference heads (empty when no barrier needs them), and `iform`
(MF6's: 2 the hydraulic head formulation, 1 with HHFORMULATION_RHS; the release of MF6 does not read DEV_EFH_FORMULATION, 0). See the header of src/gwf/buy.jl.
"""
struct BuyNpf{T <: AbstractFloat, V <: AbstractVector{T}, C}
    cond::C
    drel::V
    z::V
    wlo::V
    rabs::V
    iform::Int32
end

Adapt.@adapt_structure BuyNpf
Base.eltype(::BuyNpf{T}) where {T} = T

# `NpfModel` for the kernel launchers, with the density.
struct BuyNpfModel{N <: NpfModel, C <: BuyNpf, V}
    npf::N
    cond::C
    Δr::V
end
_cond_arg(x::BuyNpfModel) = x.cond

# BUY6's own conductance of the connection between `lo < hi` (`hcond`, `vcond` in `calchhterms`), and whether a barrier of the standard formulation is on it.
# `c`: that of the flow without density, `d`: the head difference `h_hi − h_lo`; `second`: for the row of the second cell (`_second_row`).
@inline _buy_conductance(::AbstractVector, ibound, h, lo, hi, j, c, d, tol, second) = (c, false)
@inline function _buy_conductance(cv::ConvertibleNpf{T}, ibound, h, lo, hi, j, c, d, tol, second) where {T}
    return @inbounds begin
        code = cv.ihcx[j]
        if _cv_newton(cv, code) && (code & Int32(32)) == Int32(0)
            if _cv_hcs(cv, code) && (code & Int32(3)) != Int32(0) && (cv.icelltype[lo] != Int32(0) || cv.icelltype[hi] != Int32(0))
                uplo = (code & _CV_TIELO) != Int32(0) ? d <= tol : d < -tol
                return cv.condsat[j] * (uplo ? cv.sat[lo] : cv.sat[hi]), false
            end
            return c, false
        end
        barrier = length(cv.hfb) > 0 && (code & Int32(16)) != Int32(0)
        (barrier || second) || return c, false
        _cv_npf_conductance(cv, ibound, h, lo, hi, j, second)[1], barrier
    end
end

# Whether cell `n` is the second one of connection `j` between `lo < hi`: the higher-numbered, or the other one with `_CV_BUYHI`.
@inline _second_row(::AbstractVector, j, n, hi) = false
@inline _second_row(cv::ConvertibleNpf, j, n, hi) = @inbounds (n == hi) != ((cv.ihcx[j] & _CV_BUYHI) != Int32(0))

# The barrier in series with the off-diagonal entry `aterm`, and whether the first cell of the barrier in the HFB6 file is the higher-numbered one.
@inline function _barrier(cv::ConvertibleNpf, h, lo, hi, j, aterm)
    code = @inbounds cv.ihcx[j]
    return _hfb_conductance(cv, h, lo, hi, j, code, aterm)
end
@inline _barrier_from_hi(cv::ConvertibleNpf, j) = @inbounds (cv.ihcx[j] & _CV_HFBHI) != Int32(0)

# `connection_terms` with the density terms added (`buy_fc`).
@inline function connection_terms(b::BuyNpf{T}, Δr, jas, ibound, h, n, m, ii, jac::Bool = true) where {T}
    second = _second_row(b.cond, @inbounds(jas[ii]), n, max(n, m))
    return _density_connection(b, Δr, jas, ibound, h, n, m, ii, second, jac)
end

# With the conductance of the row of the second cell (`second`), or that of the first one.
@inline function _density_connection(b::BuyNpf{T}, Δr, jas, ibound, h, n, m, ii, second::Bool, jac::Bool) where {T}
    a, dd, sb, q, c, dr = connection_terms(b.cond, Δr, jas, ibound, h, n, m, ii, jac)
    return @inbounds begin
        j = jas[ii]
        w = b.wlo[j]
        (ibound[n] == 0 || ibound[m] == 0 || w < -one(T)) && return a, dd, sb, q, c, dr
        onrhs = b.iform == Int32(1) || signbit(w)
        w = abs(w)
        # Per connection (`lo < hi`; flows into `lo`), so that the flows of the two rows are exactly opposite where the conductances are the same.
        lo, hi = n < m ? (n, m) : (m, n)
        drlo = Δr[j]
        d = _head_difference(h[hi], h[lo], drlo)
        v = one(T) - w
        ρ = w * b.drel[lo] + v * b.drel[hi]
        Δρ = b.drel[hi] - b.drel[lo]
        cb, barrier = _buy_conductance(b.cond, ibound, h, lo, hi, j, c, d, T(4) * eps(T) * (abs(h[lo]) + abs(h[hi]) + abs(drlo)), second)
        barrier && return _barrier_terms(b, ibound, h, n, lo, hi, j, cb, w, v, ρ, Δρ, d, dr, onrhs)
        hz = v * (h[lo] - b.z[lo]) + w * (h[hi] - b.z[hi])
        qb = cb * (ρ * d + Δρ * hz)
        if onrhs
            a1 = a2 = cb * ρ
            s = -cb * (ρ * drlo + Δρ * hz)
        else
            a1 = cb * (ρ + w * Δρ)  # column `hi`
            a2 = cb * (ρ - v * Δρ)  # column `lo`
            s = -cb * (ρ * drlo - Δρ * (v * b.z[lo] + w * b.z[hi]))
        end
        n == lo ? (a + a1, dd + a2, sb + s, q + qb, c, dr) : (a + a2, dd + a1, sb - s, q - qb, c, dr)
    end
end

@inline _barrier_terms(::BuyNpf{T, V, <:AbstractVector}, ibound, h, n, lo, hi, j, cb, w, v, ρ, Δρ, d, dr, onrhs) where {T, V} = (cb, cb, cb, cb, cb, dr)  # no barriers
# A connection with a barrier: `cb` is BUY6's conductance in the row of `n`. `hfb_fc` takes the entry `c0 + c1·e` of the row of the first cell of the barrier.
@inline function _barrier_terms(b::BuyNpf{T}, ibound, h, n, lo, hi, j, cb, w, v, ρ, Δρ, d, dr, onrhs) where {T}
    return @inbounds begin
        fromhi = _barrier_from_hi(b.cond, j)
        first = fromhi ? hi : lo
        c0 = _cv_npf_conductance(b.cond, ibound, h, lo, hi, j)[1]
        c1 = n == first ? cb : _cv_npf_conductance(b.cond, ibound, h, lo, hi, j, _second_row(b.cond, j, first, hi))[1]
        e = onrhs ? ρ : fromhi ? ρ - v * Δρ : ρ + w * Δρ
        c = _barrier(b.cond, h, lo, hi, j, c0 + c1 * e)
        # What is left on the diagonal of the other row where its conductance is another one.
        k = (c1 - cb) * e
        s = n == lo ? one(T) : -one(T)
        drlo = s * dr
        q = s * (c * d)
        if onrhs
            # The density flow is on the right-hand side.
            qb = s * (cb * Δρ * (v * (h[lo] - b.z[lo]) + w * (h[hi] - b.z[hi])))
            return c, c - k, -(c * dr) - qb - k * b.rabs[n], q + qb + k * (b.rabs[n] + h[n]), c, dr
        end
        # `c·Δρ` as seen from the first cell of the barrier.
        t = first == lo ? cb * Δρ : -(cb * Δρ)
        if n == first
            # The average elevation as an offset in this cell.
            zn = n == lo ? v * b.z[lo] + w * (b.z[hi] + drlo) : v * (b.z[lo] - drlo) + w * b.z[hi]
            return c, c - t, -(c * dr) + t * zn, q + t * (h[n] - zn), c, dr
        end
        zabs = v * (b.rabs[lo] + b.z[lo]) + w * (b.rabs[hi] + b.z[hi])
        c, c - k, -(c * dr) - t * zabs - k * b.rabs[n], q + t * zabs + k * (b.rabs[n] + h[n]), c, dr
    end
end

# FLOW-JA-FACE of an entry (`npf_cq`, `buy_cq`, `hfb_cq`): `q` of `connection_terms`, except with BUY6: at a barrier, and with the conductance of the first cell in both rows.
@inline connection_flow(cond, Δr, jas, ibound, h, n, m, ii) = connection_terms(cond, Δr, jas, ibound, h, n, m, ii)[4]
@inline function connection_flow(b::BuyNpf{T}, Δr, jas, ibound, h, n, m, ii) where {T}
    return @inbounds begin
        j = jas[ii]
        barrier = _dynamic_barrier(b.cond, j) && b.wlo[j] >= -one(T) && ibound[n] != 0 && ibound[m] != 0
        # The conductance of a barrier follows from the row of its own first cell (`_barrier_terms`), whatever the row.
        t = _density_connection(b, Δr, jas, ibound, h, n, m, ii, barrier && _second_row(b.cond, j, n, max(n, m)), true)
        barrier ? t[5] * _head_difference(h[m], h[n], t[6]) : t[4]
    end
end
@inline _dynamic_barrier(::AbstractVector, j) = false
@inline _dynamic_barrier(cv::ConvertibleNpf, j) = @inbounds length(cv.hfb) > 0 && (cv.ihcx[j] & Int32(16)) != Int32(0)

# --- Stress packages (`buy_cf_bnd`)

"""
    BuyRecord

The record kind of a GHB or RIV package in a model with BUY6 (T9.14; `buy_cf_ghb`, `buy_cf_riv`): `kind` without it, `drel` and `z` of the cells (`BuyNpf`), and per
record the density of the boundary over DENSEREF minus one (`db`, `get_bnd_density`) and its elevation (`zb`, an offset from the reference of its cell; empty
without an ELEVATION auxiliary variable: that of the cell).
"""
struct BuyRecord{K, V}
    kind::K
    drel::V
    z::V
    db::V
    zb::V
end
Adapt.@adapt_structure BuyRecord

# DRN (`buy_cf_drn`): the flow times the density of the cell over DENSEREF. The Newton term is not scaled (`drn_fn`).
struct BuyDrain{K, V}
    kind::K
    drel::V
end
Adapt.@adapt_structure BuyDrain

# `calc_ghb_hcof_rhs_terms`, which does not depend on the datum of `hb`, `zb` and the elevation of the cell.
@inline function _density_terms(b::BuyRecord, i, n, c::T, hb::T) where {T}
    return @inbounds begin
        t1 = T(0.5) * (b.db[i] + b.drel[n])
        t2 = b.db[i] - b.drel[n]
        z = b.z[n]
        zavg = length(b.zb) == 0 ? z : T(0.5) * (b.zb[i] + z)
        -c * (t1 - T(0.5) * t2), -c * (t1 * hb + t2 * (T(0.5) * hb - zavg))
    end
end

@inline function formulate_record(b::BuyRecord, i, n, bound, h, area)
    hcof, rhs = formulate_record(b.kind, i, n, bound, h, area)
    a, r = _density_terms(b, i, n, bound[2, i], bound[1, i])
    return hcof + a, rhs + r
end

@inline function formulate_record(b::BuyRecord{BoundaryKind{:RIV}}, i, n, bound, h, area)
    hcof, rhs = formulate_record(b.kind, i, n, bound, h, area)
    c, stage, rbot = bound[2, i], bound[1, i], bound[3, i]
    if h[n] > rbot
        a, r = _density_terms(b, i, n, c, stage)
        return hcof + a, rhs + r
    end
    return hcof, rhs - c * b.db[i] * (stage - rbot)
end

@inline function formulate_record(b::BuyDrain, i, n, bound, h, area)
    hcof, rhs = formulate_record(b.kind, i, n, bound, h, area)
    s = one(eltype(bound)) + b.drel[n]
    return s * hcof, s * rhs
end
@inline newton_record(b::BuyDrain, i, n, bound, h, area) = newton_record(b.kind, i, n, bound, h, area)

# --- State

# One flow model with BUY6 of the (merged) model: its cells, package, name and per species the concentrations and IBOUND of its transport model.
struct BuyPart
    range::UnitRange{Int}
    spec::BuySpec
    model::String
    sources::Vector{Any}
end

"""
    BuyState

BUY6 of a `GwfModel` (T9.14): `npf`, what the row kernels take in place of the `NpfModel`; `zbot` and `half`, the bottom (offset) and half the thickness of the cells of a model
with convertible cells (`buy_elevations!`; empty otherwise, where the elevation is constant); `parts`, the flow models with BUY6; per stress package of
the model `kinds`, what makes its record kind (`_buy_kind`), or `nothing`; `uniform`: every connection has density terms and constant conductances; `free`: in this
time step the heads are defined up to a level only (`free_level`).
"""
struct BuyState{N, V}
    npf::N
    zbot::V
    half::V
    parts::Vector{BuyPart}
    kinds::Vector{Any}
    uniform::Bool
    free::Base.RefValue{Bool}
end

const _BUY_FORMS = Dict(:hh_rhs => Int32(1), :hh => Int32(2))

"""
    buy_state(backend, T, conn, setup, npf::NpfModel, parts, packages, noterm; rabs = false, second = nothing) -> BuyState

`parts`: `(range, spec::GwfSpec, packages)` of every flow model (cells and packages in the model); `noterm`: per symmetric connection whether it has no density term;
`second`: whether its lower-numbered cell is the second one (`_interface_second`; `nothing`: nowhere).
"""
function buy_state(backend::Backend, ::Type{T}, conn::Connectivity, setup::NpfSetup, npf::NpfModel, parts, packages, noterm; rabs::Bool = false, second = nothing) where {T}
    dev(x) = _device_copy(backend, T.(x))
    with = [p for p in parts if !isnothing(p[2].buy)]
    forms = unique(p[2].buy.formulation for p in with)
    for (_, spec, _) in with
        # buy_ar
        spec.npf.xt3d && throw(MF6InputError(spec.buy.file, 0, "Error in model $(spec.name).  The XT3D option cannot be used with the BUY Package."))
        isnothing(spec.gnc) || unsupported(spec.buy.file, "BUY6 and GNC6 in model $(spec.name)")
    end
    sat = setup.properties.sat0
    thick = conn.top .- conn.bot
    wlo = conn.cl1 ./ (conn.cl1 .+ conn.cl2)
    if length(forms) > 1
        for (cells, spec, _) in with, n in cells, ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
            spec.buy.formulation === :hh_rhs && conn.ja[ii] > n && (wlo[conn.jas[ii]] *= -1)
        end
    end
    wlo[noterm] .= -2.0
    z = dev(conn.bot .+ 0.5 .* sat .* thick .- setup.r)
    cond = BuyNpf(_cond_arg(npf), KernelAbstractions.zeros(backend, T, Int(conn.nodes)), z, dev(wlo), dev(rabs ? setup.r : Float64[]), maximum(f -> _BUY_FORMS[f], forms))
    moves = !isnothing(npf.cv)
    moves && !isnothing(second) && any(second) && copyto!(npf.cv.ihcx, Array(npf.cv.ihcx) .| ifelse.(second, _CV_BUYHI, Int32(0)))
    kinds = Any[nothing for _ in packages]
    for (_, spec, ips) in with, ip in ips
        kinds[ip] = _buy_kind(backend, T, spec.buy, packages[ip])
    end
    return BuyState(
        BuyNpfModel(npf, cond, npf.Δr), dev(moves ? conn.bot .- setup.r : Float64[]), dev(moves ? 0.5 .* thick : Float64[]),
        [BuyPart(rg, spec.buy, spec.name, Any[nothing for _ in spec.buy.drhodc]) for (rg, spec, _) in with], kinds,
        !moves && !any(noterm) && length(with) == length(parts) && length(forms) == 1, Ref(false),
    )
end

function _adapt_buy(to, b::BuyState, npf::NpfModel)
    c = b.npf.cond
    cond = BuyNpf(_cond_arg(npf), adapt(to, c.drel), adapt(to, c.z), adapt(to, c.wlo), adapt(to, c.rabs), c.iform)
    parts = [BuyPart(p.range, p.spec, p.model, Any[isnothing(s) ? s : adapt(to, s) for s in p.sources]) for p in b.parts]
    return BuyState(BuyNpfModel(npf, cond, npf.Δr), adapt(to, b.zbot), adapt(to, b.half), parts, Any[adapt(to, k) for k in b.kinds], b.uniform, Ref(b.free[]))
end
_adapt_buy(to, ::Nothing, npf) = nothing

# Whether the matrix can be not symmetric because of the density terms: with convertible cells also with HHFORMULATION_RHS (see the header).
_density_asymmetric(::Nothing) = false
_density_asymmetric(b::BuyState) = b.npf.cond.iform == Int32(2) || !isempty(b.zbot)

# --- A closed box in steady state
#
# Without storage, and with no boundary but wells and recharge, the equations fix the heads up to a level: with the density terms (iform 2) the flow of a
# connection is c·(ρm·hm − ρn·hn) and terms without heads, so that heads α/ρ give no flow (α with HHFORMULATION_RHS). What level a Krylov
# solver ends at is a matter of rounding, in mf6 too, and in ex-gwt-rotate it ran 200 to 2000 m away here, of which Float32 loses the millimetres that
# drive the flow (concentrations 3e-2 off). So the level stays where the offsets are 0 on average, and the sum of the residuals, rounding, is taken out: no heads
# can remove it. Where the wells and recharge do not add up to 0 there is no solution: MF6's heads run away and it stops. Nothing is taken out then (`check_balance!`),
# so that the step does not converge here either.

free_level(m) = m.buy.uniform && isnothing(m.xvar) && isnothing(m.xt3d) && !(!isnothing(m.sto) && m.sto.transient) &&
    all(p -> p.nbound == 0 || boundary_kind(p) in (:WEL, :RCH), m.packages)

@inline function _rate_term(::Type{Ta}, i, rhs, nodelist, ibound, offset) where {Ta}
    return @inbounds begin
        k = i + offset
        n = nodelist[k]
        n > 0 && ibound[n] > 0 ? (zero(Ta), zero(Ta), Ta(rhs[k]), abs(Ta(rhs[k]))) : (zero(Ta), zero(Ta), zero(Ta), zero(Ta))
    end
end

"Turn `free_level` off for this step when the wells and recharge of `m` (formulated) are out of balance by more than 1e-6 of their size."
function check_balance!(red, m)
    total = size = 0.0
    n = Int(m.conn.nodes)
    for p in m.packages, offset in 0:n:(p.nbound - 1)  # the reducer takes as many records as there are cells
        _, _, s, a = _mapreduce!(red, m.backend, _rate_term, _CORRECTION_SIZE_OPS, min(n, p.nbound - offset), p.rhs, p.nodelist, m.ibound, offset)
        total, size = total + s, size + a
    end
    abs(total) > 1.0e-6 * size && (m.buy.free[] = false)
    return m
end

@inline _level_term(::Type{Ta}, i, h, δ, drel, ibound) where {Ta} =
    @inbounds ibound[i] > 0 ? (zero(Ta), zero(Ta), Ta(h[i]) + Ta(δ[i]), one(Ta) / (one(Ta) + Ta(drel[i]))) : (zero(Ta), zero(Ta), zero(Ta), zero(Ta))
@inline _imbalance_term(::Type{Ta}, i, res, ibound) where {Ta} =
    @inbounds ibound[i] > 0 ? (zero(Ta), zero(Ta), Ta(res[i]), one(Ta)) : (zero(Ta), zero(Ta), zero(Ta), zero(Ta))

@kernel function level_kernel!(δ, @Const(drel), @Const(ibound), α)
    n = @index(Global)
    T = eltype(δ)
    @inbounds ibound[n] > 0 && (δ[n] -= α / (one(T) + drel[n]))
end

@kernel function imbalance_kernel!(res, @Const(ibound), mean)
    n = @index(Global)
    @inbounds ibound[n] > 0 && (res[n] -= mean)
end

"Take the level out of the correction `m.δ` (`free_level`)."
function remove_level!(red, m)
    c = m.buy.npf.cond
    drel = c.iform == Int32(2) ? c.drel : fill!(similar(c.drel), 0)
    n = Int(m.conn.nodes)
    _, _, s, w = _mapreduce!(red, m.backend, _level_term, _CORRECTION_SIZE_OPS, n, m.h, m.δ, drel, m.ibound)
    w > 0 && level_kernel!(m.backend, _WG)(m.δ, drel, m.ibound, eltype(m.δ)(s / w); ndrange = n)
    return m
end

"Take the mean out of the residual `m.res` (`free_level`)."
function remove_imbalance!(red, m)
    n = Int(m.conn.nodes)
    _, _, s, w = _mapreduce!(red, m.backend, _imbalance_term, _CORRECTION_SIZE_OPS, n, m.res, m.ibound)
    w > 0 && imbalance_kernel!(m.backend, _WG)(m.res, m.ibound, eltype(m.res)(s / w); ndrange = n)
    return m
end

# --- Density

@kernel function buy_density_kernel!(drel, @Const(c), @Const(ibound), slope, cref, offset::Int32, first::Bool)
    n = @index(Global)
    T = eltype(drel)
    @inbounds begin
        x = ibound[n] == Int32(0) ? zero(T) : T(c[n])
        d = slope * (x - cref)
        drel[offset + n] = first ? d : drel[offset + n] + d
    end
end

"""
    buy_density!(b::BuyState) -> Bool

The density of every cell from the current concentrations (`buy_calcdens`; 0 in a cell that is inactive in the transport model). Returns whether the matrix depends on it.
"""
function buy_density!(b::BuyState)
    drel = b.npf.cond.drel
    T = eltype(drel)
    for p in b.parts, (i, src) in enumerate(p.sources)
        isnothing(src) && continue
        c, ibound = src
        buy_density_kernel!(get_backend(drel), _WG)(
            drel, c, ibound, T(p.spec.drhodc[i] / p.spec.denseref), T(p.spec.crhoref[i]), Int32(first(p.range) - 1), i == 1; ndrange = length(p.range),
        )
    end
    return true
end

"""
    link_density!(b::BuyState, links)

The concentrations for BUY6: `links` has `(flow model, transport model, concentrations, IBOUND)` for every GWF6-GWT6 exchange, in their order
(`set_concentration_pointer`: the first species that names the transport model). A species without is MF6's error of `buy_rp`.
"""
function link_density!(b::BuyState, links)
    for p in b.parts
        for (flow, transport, c, ibound) in links
            flow == p.model || continue
            i = findfirst(==(transport), p.spec.modelname)
            isnothing(i) || (p.sources[i] = (c, ibound))
        end
        bad = findall(isnothing, p.sources)
        isempty(bad) || throw(
            MF6InputError(
                p.spec.file, 0, join(
                    (
                        "Buoyancy Package does not have a concentration set for species $i. One or more model names may be specified incorrectly in the " *
                            "PACKAGEDATA block or a gwf-gwt exchange may need to be activated." for i in bad
                    ), "\n",
                ),
            ),
        )
    end
    return b
end

@kernel function buy_elevation_kernel!(z, @Const(zbot), @Const(half), @Const(sat))
    n = @index(Global)
    @inbounds z[n] = zbot[n] + half[n] * sat[n]
end

# `buy_calcelev`, after `npf_cf!`; nothing to do in a confined model.
function buy_elevations!(b::BuyState)
    isempty(b.zbot) && return nothing
    z = b.npf.cond.z
    buy_elevation_kernel!(get_backend(z), _WG)(z, b.zbot, b.half, b.npf.npf.cv.sat; ndrange = length(z))
    return nothing
end

# The densities of the cells `rg` (host, Float64; DENSITY FILEOUT).
function buy_densities(b::BuyState, rg)
    p = b.parts[findfirst(p -> p.range == rg, b.parts)]
    return p.spec.denseref .* (1.0 .+ Float64.(Array(b.npf.cond.drel)[rg]))
end

# --- The densities and elevations of the records

# `densebnd` of a package: the columns of DENSITY, ELEVATION and the species in its auxiliary variables (`buy_cf_bnd`: the last column of the first two, the first
# of a species; no species when one is missing), and the device values per record.
struct BuyRecords{V}
    spec::BuySpec
    idense::Int
    ielev::Int
    iconc::Vector{Int}
    db::V
    zb::V
end
Adapt.adapt_structure(to, r::BuyRecords) = BuyRecords(r.spec, r.idense, r.ielev, r.iconc, adapt(to, r.db), adapt(to, r.zb))

_buy_kind(backend, T, spec, pkg::BoundaryPackage) = nothing
_buy_kind(backend, T, spec, pkg::BoundaryPackage{:DRN}) = :drain
function _buy_kind(backend, ::Type{T}, spec::BuySpec, pkg::Union{BoundaryPackage{:GHB}, BoundaryPackage{:RIV}}) where {T}
    aux = pkg.spec.auxnames
    iconc = Int[something(findfirst(==(a), aux), 0) for a in spec.auxspeciesname]
    any(==(0), iconc) && fill!(iconc, 0)
    ielev = something(findlast(==("ELEVATION"), aux), 0)
    n = length(pkg.nodelist_host)
    z(k) = KernelAbstractions.zeros(backend, T, k)
    return BuyRecords(spec, something(findlast(==("DENSITY"), aux), 0), ielev, iconc, z(n), z(ielev > 0 ? n : 0))
end

"""
    buy_records!(b::BuyState, ip, pkg::BoundaryPackage, r)

The densities and elevations of the records of package `ip` from its auxiliary variables (`get_bnd_density`; host, Float64), sent to the device: after new period data, a time
series or a write into the auxiliary variables. `r`: the reference heads.
"""
buy_records!(b::BuyState, ip::Integer, pkg::BoundaryPackage, r) = _buy_records!(b.kinds[ip], pkg, r)
_buy_records!(::Any, pkg, r) = nothing
function _buy_records!(k::BuyRecords, pkg::BoundaryPackage, r::Vector{Float64})
    n = pkg.nbound
    (n == 0 || isempty(pkg.spec.auxnames)) && return nothing  # `db` stays 0: DENSEREF
    aux = _record_aux(pkg)
    T = eltype(k.db)
    if k.idense > 0
        db = [(aux[k.idense, i] - k.spec.denseref) / k.spec.denseref for i in 1:n]
    elseif first(k.iconc) > 0
        db = [sum(k.spec.drhodc[s] / k.spec.denseref * (aux[k.iconc[s], i] - k.spec.crhoref[s]) for s in eachindex(k.iconc)) for i in 1:n]
    else
        db = zeros(n)
    end
    copyto!(k.db, 1, T.(db), 1, n)
    if k.ielev > 0
        zb = [(nd = pkg.nodelist_host[i]; nd > 0 ? aux[k.ielev, i] - r[nd] : 0.0) for i in 1:n]
        copyto!(k.zb, 1, T.(zb), 1, n)
    end
    return nothing
end

# The record kind of package `ip` with the density terms (`kind`: that without).
_density_kind(::Nothing, ip, kind) = kind
_density_kind(b::BuyState, ip, kind) = _density_kind(b.kinds[ip], b.npf.cond, kind)
_density_kind(::Nothing, ::BuyNpf, kind) = kind
_density_kind(::Symbol, c::BuyNpf, kind) = BuyDrain(kind, c.drel)
_density_kind(k::BuyRecords, c::BuyNpf, kind) = BuyRecord(kind, c.drel, c.z, k.db, k.zb)

# --- GWF-GWF exchanges

"""
    interface_buy(ex::ExchangeSpec, m1::GwfSpec) -> Bool

Whether MF6 computes the flows of the exchange with an interface model because of BUY6 (exg-gwfgwf.f90 `use_interface_model`: BUY6 in the first model). Without that
the exchange has no density terms.
"""
interface_buy(ex::ExchangeSpec, m1::GwfSpec) = !isnothing(m1.buy)

# The checks of such an exchange (SpatialModelConnection.f90 `validateConnection`, GwfGwfConnection.f90 `validateGwfExchange`), and what the engine does not support.
function _check_exchange_buy(ex::ExchangeSpec, name, m1::GwfSpec, m2::GwfSpec, s1::NpfSetup, s2::NpfSetup)
    file = isempty(ex.file) ? "GWF6-GWF6" : ex.file
    fail(msg) = throw(MF6InputError(file, 0, msg))
    m1.name == m2.name && fail("interface model does not support periodic boundary condition (exchange $name of model $(m1.name) with BUY6)")  # ConnectionBuilder.f90
    isnothing(m2.buy) && fail("Buoyancy package should be enabled/disabled simultaneously in models connected with the interface model for exchange $name")
    ex.xt3d && fail("Connecting models with BUY package not allowed with XT3D enabled on exchange $name")
    b1, b2 = m1.buy, m2.buy
    same(f) = getfield(b1, f) == getfield(b2, f)
    all(same, (:formulation, :denseref, :drhodc, :crhoref, :auxspeciesname)) ||
        fail("Buoyancy packages in model $(m1.name) and $(m2.name) should be equivalent to construct an  interface model for exchange $name")
    isnothing(ex.gnc) || unsupported(file, "GNC6 on exchange $name between models with BUY6")
    # The interface model takes the NPF options of the model that owns it, so the two sides would have different conductances.
    opts(m) = (
        m.newton, m.npf.variablecv, m.npf.dewatered, m.npf.perched, m.npf.rewet, m.npf.wetfct, m.npf.iwetit, m.npf.ihdwet, m.npf.highest_cell_saturation,
    )
    conv = _any_convertible(s1) || _any_convertible(s2)
    conv && opts(m1) != opts(m2) && unsupported(file, "BUY6 at exchange $name between models with different NEWTON or NPF options")
    conv && m1.npf.rewet && unsupported(file, "BUY6 at exchange $name between models with REWET")
    any(s -> any(!=(1.0), s.properties.sat0), (s1, s2)) &&
        unsupported(file, "BUY6 at exchange $name between models with THICKSTRT")
    return nothing
end

# The options of the interface model of an exchange with BUY6 in place of its own: those of the models.
_interface_options(ex::ExchangeSpec, m1::GwfSpec) =
    interface_buy(ex, m1) ? _with(ex; m1.npf.variablecv, m1.npf.dewatered, m1.newton) : ex

# Per symmetric connection of the merged model whether its lower-numbered cell is the second one for BUY6: at an exchange with an interface model, whose cells are sorted by
# elevation (highest first), y (largest first) and x (GridSorting.f90 `lessThan`; only by elevation when a grid has no coordinates). Equal cells keep our order; MF6's then depends on its quicksort.
function _interface_second(sol, conn::Connectivity)
    second = falses(conn.njas)
    for ex in sol.exchanges
        a, b = sol.models[ex.m1], sol.models[ex.m2]
        interface_buy(ex.spec, a.spec) || continue
        flat = any(p -> length(p.conn.xc) != p.conn.nodes, (a, b))
        xyz(p, n) = (
            (flat ? (0.0, 0.0) : _transform_xy(p.conn.xc[n], p.conn.yc[n], _grid_origin(p.spec.dis)...))..., 0.5 * (p.conn.top[n] + p.conn.bot[n]),
        )
        near(u, v) = isapprox(u, v; rtol = 10 * eps())
        for (i, p) in enumerate(ex.pos)
            u, v = xyz(a, ex.g1[i] - a.offset), xyz(b, ex.g2[i] - b.offset)
            before(u, v) = !near(u[3], v[3]) ? u[3] > v[3] : !near(u[2], v[2]) ? u[2] > v[2] : !near(u[1], v[1]) && u[1] < v[1]
            second[conn.jas[p]] = ex.g1[i] < ex.g2[i] ? before(v, u) : before(u, v)
        end
    end
    return second
end
