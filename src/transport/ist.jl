# Immobile domains (T9.9; IST6): gwt-ist.f90 (`ist_ad`, `ist_fc`, `ist_cq`, `ist_bd`, `get_ddterm`, `get_hcofrhs`, `get_ddconc`,
# `accumulate_budterm`, `get_freundlich_kd`, `get_langmuir_kd`).
#
# The balance of the immobile domain of a cell of volume V, with the terms `ddterm` d1 to d9 of MF6, cim its concentration and c that of
# the mobile domain:
#
#     d9·(c − cim) = d1·(cim − cim_old) + d3·cim − d4·cim_old + (d5 + d6)·cim + d7 + d8,
#
# d1 = d2 = θim·V/Δt, d3, d4 = f·ρ·V·Kd/Δt, d5 = θim·V·λ1, d6 = f·ρ·V·Kd·λ2, d7 = θim·V·γ1, d8 = f·ρ·V·γ2, d9 = V·sat·ζ. MF6 solves it for cim
# and has it in the equation of the mobile domain. It changes its immobile concentration only after the solve (`ist_cq`), and every solve starts with
# `ist_ad`, also each pass of MXITER. So in `ist_fc` and in `ist_cq` the concentration of "this iteration" is the old one: the Kd of
# d3 and d6 are those of cim_old (d3 = d4), and the limited zero-order rates are those of the first iteration. The domain is linear in c and
# the same in all outer iterations, whatever the isotherm and the decay. With g = d1 + d3 + d5 + d6, f = g + d9 and h = (d5 + d6)·cim_old + d7 + d8:
#
#     rate into the mobile domain = d9·(cim − c) = k·(cim_old − c) − s,     k = d9·g/f,  s = d9·h/f
#     cim − cim_old = (d9·(c − cim_old) − h)/f,
#
# MF6's `hcof·c − rhs` and `get_ddconc` without their cancellations. In Float64 k and s have the rounding of `get_hcofrhs`, and the products the order of `get_ddterm`. k and s are made once per solve (`start_immobile!`).

"""
    effective_kd(iso, n, c) -> Kd

The distribution coefficient of MF6's immobile domain. Linear: Kd. Langmuir: S(c)/c. Freundlich (`get_freundlich_kd`):
`Kf·(c + ε)^(a − 1) − Kf·ε^(a − 1)`, 0 for `c <= 0`. This is not S(c)/c: it is negative for an exponent below 1, down to −10/a. Device-safe.
"""
@inline effective_kd(s::LinearIsotherm, n, c) = @inbounds s.kd[n]
@inline function effective_kd(s::LangmuirIsotherm, n, c)
    c > zero(c) || return zero(c)
    @inbounds return s.kl[n] * s.sbar[n] / (one(c) + s.kl[n] * c)
end
@inline function effective_kd(s::FreundlichIsotherm, n, c::Float64)
    c > zero(c) || return zero(c)
    @inbounds begin
        kf, b, e = s.kf[n], s.a[n] - one(c), s.eps[n]
        return kf * ((c + e)^b - e^b)
    end
end
# Kf·ε^(a − 1) = 10/a: 10/a·(((c + ε)/ε)^(a − 1) − 1), without the powers of ε, which leave the range of Float32.
@inline function effective_kd(s::FreundlichIsotherm, n, c::T) where {T}
    c > zero(c) || return zero(c)
    @inbounds begin
        a, e = s.a[n], s.eps[n]
        _lost_in_offset(c, e) && return zero(c)
        l = c > e * T(1.0f7) ? log(c) - s.leps[n] : log1p(c / e)
        y = (a - one(c)) * l
        k = T(10) / a
        return y > zero(y) ? k * exp(y) * _one_minus_exp(y) : -k * _one_minus_exp(-y)
    end
end

"""
    ImmobileBalance

What the kernels need of an [`ImmobileDomain`](@ref ModflowGPU.ImmobileDomain) in a time step of length `delt`; `immobile_terms(b, n, cold)`: d1, d3, d5, d6, d7, d8, d9
of cell `n` (header of src/transport/ist.jl) with the old immobile concentration `cold`.
"""
struct ImmobileBalance{I, V, T}
    iso::I
    order::Int32
    pore::V
    volume::V
    zeta::V
    bulk::V
    decay::V
    decay_sorbed::V
    sat::V
    delt::T
    rdelt::T
end
Adapt.@adapt_structure ImmobileBalance

@inline function immobile_terms(b::ImmobileBalance, n, cold::T) where {T}
    z = zero(T)
    d3, d5, d6, d7, d8 = z, z, z, z, z
    @inbounds begin
        d1 = b.pore[n] * b.rdelt
        d9 = b.volume[n] * b.sat[n] * b.zeta[n]
        # The rate of the first iteration stays in the later ones, as the concentration does: `last` is not used.
        if b.order == Int32(1)
            d5 = b.pore[n] * b.decay[n]
        elseif b.order == Int32(2)
            d7 = b.pore[n] * zero_order_decay(b.decay[n], z, true, cold, cold, b.delt)
        end
        if b.iso !== nothing
            w = b.bulk[n]
            kd = effective_kd(b.iso, n, cold)
            d3 = w * kd * b.rdelt
            if b.order == Int32(1)
                d6 = w * kd * b.decay_sorbed[n]
            elseif b.order == Int32(2)
                srb = sorbed(b.iso, n, cold)
                d8 = w * zero_order_decay(b.decay_sorbed[n], z, true, srb, srb, b.delt)
            end
        end
    end
    return d1, d3, d5, d6, d7, d8, d9
end

"""
    ImmobileDomain

One IST6 package on the device (`TransportModel.immobile`): `iso` (the isotherm or `nothing`), `order` of the decay, `pore` (volume of immobile voids),
`volume` (of the cell), `zeta` (ZETAIM), `bulk` (solid mass of the domain), the decay rates, the concentrations `cim` and `cimold`, `k` and `s` of the
exchange in this solve (header of src/transport/ist.jl), and the mass rates of `calc_flows!`: `rate` (into the mobile domain), `storage`, `storage_sorbed`,
`rate_decay`, `rate_decay_sorbed`. Vectors that the options do not need are empty. `invalid`: as in `MobileReactions`; `empty`: cells without
immobile voids, in which MF6 may divide by zero; `sensitive`: whether the Freundlich coefficient is negative somewhere (`SENSITIVE_CLOSURE`).
"""
struct ImmobileDomain{I, V}
    spec::IstSpec
    iso::I
    order::Int32
    pore::V
    volume::V
    zeta::V
    bulk::V
    decay::V
    decay_sorbed::V
    cim::V
    cimold::V
    k::V
    s::V
    rate::V
    storage::V
    storage_sorbed::V
    rate_decay::V
    rate_decay_sorbed::V
    invalid::Vector{Int}
    empty::Vector{Int}
    sensitive::Bool
end

function ImmobileDomain(backend::Backend, ::Type{T}, ist::IstSpec, conn::Connectivity) where {T}
    sorbs, decays = ist.sorption !== :none, ist.decay_order != 0
    n, u = Int(conn.nodes), conn.nodeuser
    z(on = true) = KernelAbstractions.zeros(backend, T, on ? n : 0)
    dev(on, f) = on ? _device_copy(backend, T.(f())) : z(false)
    volume = conn.area .* (conn.top .- conn.bot)
    theta = ist.volfrac[u] .* ist.porosity[u]
    iso = sorbs ? make_isotherm(backend, T, ist.sorption, ist.distcoef[u], isnothing(ist.sp2) ? nothing : ist.sp2[u]) : nothing
    # `get_freundlich_kd` also has ε^(a − 1).
    valid(kf, a) = _valid_freundlich(kf, a) && isfinite(freundlich_offset(kf, a)^(a - 1))
    return ImmobileDomain(
        ist, iso, Int32(ist.decay_order), dev(true, () -> volume .* theta), dev(true, () -> volume), dev(true, () -> ist.zetaim[u]),
        dev(sorbs, () -> ist.volfrac[u] .* ist.bulk_density[u] .* volume), dev(decays, () -> ist.decay[u]), dev(sorbs && decays, () -> ist.decay_sorbed[u]),
        isnothing(ist.cim) ? z() : dev(true, () -> ist.cim[u]), z(), z(), z(), z(), z(), z(sorbs), z(decays), z(sorbs && decays),
        ist.sorption === :freundlich ? findall(i -> !valid(ist.distcoef[i], ist.sp2[i]), u) : Int[], findall(iszero, theta),
        ist.sorption === :freundlich && any(<(1), ist.sp2[u]),
    )
end

ImmobileBalance(d::ImmobileDomain, sat, delt::T) where {T} =
    ImmobileBalance(d.iso, d.order, d.pore, d.volume, d.zeta, d.bulk, d.decay, d.decay_sorbed, sat, delt, one(T) / delt)

"""
    mobile_fraction(spec::GwtSpec) -> Vector{Float64} or nothing

The volume fraction of the mobile domain per user node, 1 minus the VOLFRAC of all IST packages (`get_volfracm`); `nothing` without one.
"""
function mobile_fraction(spec::GwtSpec)
    isempty(spec.ist) && return nothing
    f = zeros(length(first(spec.ist).volfrac))
    foreach(i -> f .+= i.volfrac, spec.ist)
    return 1.0 .- f
end

# The MST package per volume of aquifer (`addto_volfracim`): `thetam` and `volfracm·bulk_density`.
_mobile_spec(mst::MstSpec, ::Nothing) = mst
_mobile_spec(mst::MstSpec, f::Vector{Float64}) = MstSpec(;
    (name => getfield(mst, name) for name in fieldnames(MstSpec))..., porosity = f .* mst.porosity,
    bulk_density = isnothing(mst.bulk_density) ? nothing : f .* mst.bulk_density,
)

@kernel function immobile_exchange_kernel!(k, s, total, first::Bool, b, @Const(cimold), @Const(ibound))
    n = @index(Global)
    @inbounds begin
        z = zero(eltype(k))
        kn, sn, cim = z, z, cimold[n]
        if ibound[n] > Int32(0)
            d1, d3, d5, d6, d7, d8, d9 = immobile_terms(b, n, cim)
            g = d1 + d3 + d5 + d6
            w = d9 / (g + d9)
            kn = w * g
            sn = w * ((d5 + d6) * cim + d7 + d8)
            if z isa Float64  # `get_hcofrhs` as it stands: with a large ZETAIM its rounding is the largest difference from MF6
                kn = d9 - d9 * d9 / (g + d9)
                sn = kn * cim - ((d1 + d3) * cim - d7 - d8) * d9 / (g + d9)
            end
        end
        k[n] = kn
        s[n] = sn
        # Σ k·(cim_old − c) − s = kt·(ct − c) + r, with ct the cim_old of a domain with a large k.
        kt, ct, r = first ? (z, cim, z) : (total.k[n], total.c[n], total.r[n])
        if abs(kn) > abs(kt)
            r += kt * (ct - cim)
            ct = cim
        end
        total.k[n] = kt + kn
        total.c[n] = ct
        total.r[n] = r + kn * (cim - ct) - sn
    end
end

"""
    advance_immobile!(m::TransportModel; retry)
    start_immobile!(m::TransportModel)

The start of a solve for the immobile domains: `ist_ad` (the concentrations become the old ones, or in a `retry` of a failed ATS step the
old ones are taken again), and, when the saturations and IBOUND of the step are there, their exchange with the mobile domain.
"""
function advance_immobile!(m; retry::Bool)
    foreach(d -> retry ? copyto!(d.cim, d.cimold) : copyto!(d.cimold, d.cim), m.immobile)
    return m
end

function start_immobile!(m)
    T = eltype(m)
    for (i, d) in enumerate(m.immobile)
        _check_freundlich(m, d.invalid, d.spec)
        immobile_exchange_kernel!(m.backend, _WG)(d.k, d.s, m.exchange, i == 1, ImmobileBalance(d, m.field.sat, T(m.delt)), d.cimold, m.status.ibound; ndrange = length(d.k))
        isempty(d.empty) || _check_empty(m, d)
    end
    return m
end

# MF6 stops with a floating-point exception where it divides zero by zero.
function _check_empty(m, d::ImmobileDomain)
    k = Array(d.k)
    i = findfirst(n -> !isfinite(k[n]), d.empty)
    isnothing(i) && return nothing
    throw(
        MF6InputError(
            d.spec.file, 0, "the immobile domain of cell $(_shape_string(cellid(grid_dims(m.spec.dis), m.conn.nodeuser[d.empty[i]]))) has no voids, no sorption and no exchange (none either where the cell is dry in a NEWTON model): " *
                "MODFLOW 6 divides by zero and stops with a floating-point exception. Give POROSITY and VOLFRAC, or ZETAIM, a small value instead of 0.",
        ),
    )
end

"""
    ImmobileTerm(k, c, r)

The exchange with all immobile domains in the equation of the mobile domain (`ist_fc`): `Σ k·(cim_old − c) − s`, written as `k·(c_ref − c) + r` with the sum of the `k` and
c_ref the `cim_old` of one of the domains (with one domain `r = −s`). The `k` of several domains may cancel (Freundlich), and their separate products with c would leave rounding
that keeps the outer iterations of `:single` going.
"""
struct ImmobileTerm{V}
    k::V
    c::V
    r::V
end
Adapt.@adapt_structure ImmobileTerm

@inline function node_term(t::ImmobileTerm, n, c, cold)
    @inbounds k, ref, r = t.k[n], t.c[n], t.r[n]
    return -k, k * (ref - c) + r, _pair_size(abs(k), ref, c) + abs(r)
end

@inline _linear_rate(t::ImmobileTerm, n, c, cold) = @inbounds (t.c[n], t.r[n])

_immobile_terms(m) = isempty(m.immobile) ? () : (m.exchange,)

@kernel function immobile_flow_kernel!(rate, storage, storage_sorbed, decay, decay_sorbed, cim, flowja, @Const(ia), b, @Const(k), @Const(s), @Const(cimold), @Const(c), @Const(ibound), remainder)
    n = @index(Global)
    T = eltype(rate)
    @inbounds begin
        z = zero(T)
        r, new, sto, srb, dcy, dcys = z, z, z, z, z, z
        if ibound[n] > Int32(0)
            cold = cimold[n]
            d1, d3, d5, d6, d7, d8, d9 = immobile_terms(b, n, cold)
            r = k[n] * (cold - c[n]) - s[n]
            remainder === nothing || (r -= k[n] * remainder.low[n])
            change = (d9 * (c[n] - cold) - (d5 + d6) * cold - d7 - d8) / (d1 + d3 + d5 + d6 + d9)
            new = cold + change
            sto = -d1 * change
            srb = -d3 * change
            dcy = -d5 * new - d7
            dcys = -d6 * new - d8
        end
        rate[n] = r
        flowja[ia[n]] += r
        cim[n] = new
        storage[n] = sto
        if b.iso !== nothing
            storage_sorbed[n] = srb
        end
        if b.order != Int32(0)
            decay[n] = dcy
            if b.iso !== nothing
                decay_sorbed[n] = dcys
            end
        end
    end
end

"""
    immobile_flows!(m::TransportModel)

`ist_cq`: the rates between the domains, on the diagonal of `m.flowja` too, the new immobile concentrations (0 in dry cells and in cells
with a constant concentration, as in MF6) and the rates of the budgets of the immobile domains.
"""
function immobile_flows!(m)
    T = eltype(m)
    for d in m.immobile
        immobile_flow_kernel!(m.backend, _WG)(
            d.rate, d.storage, d.storage_sorbed, d.rate_decay, d.rate_decay_sorbed, d.cim, m.flowja, m.csr.ia, ImmobileBalance(d, m.field.sat, T(m.delt)),
            d.k, d.s, d.cimold, m.c, m.status.ibound, m.remainder; ndrange = length(d.k),
        )
    end
    return m
end

# The terms of the budget of an immobile domain (`accumulate_budterm`) but the last, MOBILE-DOMAIN, which is `rate` seen from the other side.
_immobile_budget_terms(d::ImmobileDomain) =
    ("STORAGE-AQUEOUS" => d.storage, "STORAGE-SORBED" => d.storage_sorbed, "DECAY-AQUEOUS" => d.rate_decay, "DECAY-SORBED" => d.rate_decay_sorbed)
const _NIMMOBILE = 5

_immobile_name(d::ImmobileDomain) = uppercase(d.spec.name)

"The concentrations of an immobile domain per reduced node, on the host in Float64."
immobile_concentrations(d::ImmobileDomain) = Float64.(Array(d.cim))
