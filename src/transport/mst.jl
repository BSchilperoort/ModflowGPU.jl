# Decay and sorption in the mobile domain (T9.8; MST6): gwt-mst.f90 (`mst_fc_dcy`, `mst_fc_srb`, `mst_fc_dcy_srb`,
# `get_zero_order_decay`, the matching `mst_cq_*`, `mst_calc_csrb`) and Isotherm/. Each process is a `node_term` of
# src/transport/model.jl, used by the formulation and, for the rates, by `calc_flows!`.
#
# With S(c) the isotherm, ρ the bulk density and V the volume of the cell, MF6 linearizes the sorbed storage around the last iterate:
#
#     hcof = −ρ·V·sat/Δt·S'(c),     rate = hcof·c − rhs = −ρ·V/Δt·(sat·S(c) − sat_old·S(c_old)).
#
# The terms in S' cancel in the rate. It is computed as −ρ·V·sat/Δt·(S(c) − S(c_old)) + ρ·(strgss + strgsy)·S(c_old),
# with V·sat_old = V·sat + (strgss + strgsy)·Δt (`gwfsatold`).

# ---------------------------------------------------------------------------------------
# Isotherms
# ---------------------------------------------------------------------------------------

"Linear isotherm `S = Kd·c` (LinearIsotherm.f90)."
struct LinearIsotherm{V}
    kd::V
end
Adapt.@adapt_structure LinearIsotherm

"Langmuir isotherm `S = S̄·Kl·c/(1 + Kl·c)`, 0 for `c <= 0` (LangmuirIsotherm.f90)."
struct LangmuirIsotherm{V}
    kl::V
    sbar::V
end
Adapt.@adapt_structure LangmuirIsotherm

"""
    FreundlichIsotherm(kf, a, eps, leps)

Freundlich isotherm `S = Kf·(c + ε)^a − Kf·ε^a`, 0 for `c <= 0`, with `ε = (10/(a·Kf))^(1/(a − 1))`, which keeps the
derivative at 0 at 10 (FreundlichIsotherm.f90). `eps` is ε (from the host in Float64) and `leps` its logarithm.

Float64 evaluates MF6's expressions as they stand, because their rounding shows: with `a` a little above 1, ε is so large that
`c + ε` is ε and `S` is 0. Float32 takes the change from the larger concentration, without cancellation, and has the same 0.
"""
struct FreundlichIsotherm{V}
    kf::V
    a::V
    eps::V
    leps::V
end
Adapt.@adapt_structure FreundlichIsotherm

# ε in Float64. MF6's `**` gives NaN where Julia's `^` throws. Values for which ε is not finite do not get into a run (`check_isotherm`).
function freundlich_offset(kf::Float64, a::Float64)
    x, y = 10.0 / (a * kf), 1.0 / (a - 1.0)
    return x < 0 && !isinteger(y) ? NaN : x^y
end

function FreundlichIsotherm(backend::Backend, ::Type{T}, kf::Vector{Float64}, a::Vector{Float64}) where {T}
    e = freundlich_offset.(kf, a)
    # In Float32 a large ε matters only through its logarithm and through S = 0.
    eps = T === Float64 ? e : T.(min.(e, 1.0e37))
    return FreundlichIsotherm((_device_copy(backend, x) for x in (T.(kf), T.(a), eps, T[isnan(x) ? x : log(x) for x in e]))...)
end

make_isotherm(backend, ::Type{T}, kind::Symbol, distcoef, sp2) where {T} =
    kind === :linear ? LinearIsotherm(_device_copy(backend, T.(distcoef))) :
    kind === :langmuir ? LangmuirIsotherm(_device_copy(backend, T.(distcoef)), _device_copy(backend, T.(sp2))) :
    FreundlichIsotherm(backend, T, distcoef, sp2)

@inline _distcoef(s::LinearIsotherm, n) = @inbounds s.kd[n]
@inline _distcoef(s::LangmuirIsotherm, n) = @inbounds s.kl[n]
@inline _distcoef(s::FreundlichIsotherm, n) = @inbounds s.kf[n]

"""
    sorbed(iso, n, c) -> S(c)
    sorbed_derivative(iso, n, c) -> S'(c)
    sorbed_change(iso, n, c, cold) -> S(c) − S(cold)

The isotherm of cell `n` (`value`, `derivative`), and its change without cancellation where that is possible. Device-safe.
"""
@inline sorbed(s::LinearIsotherm, n, c) = @inbounds s.kd[n] * c
@inline sorbed_derivative(s::LinearIsotherm, n, c) = @inbounds s.kd[n]
@inline sorbed_change(s::LinearIsotherm, n, c, cold) = @inbounds s.kd[n] * (c - cold)

@inline function sorbed(s::LangmuirIsotherm, n, c)
    c > zero(c) || return zero(c)
    @inbounds return s.sbar[n] * s.kl[n] * c / (one(c) + s.kl[n] * c)
end
@inline function sorbed_derivative(s::LangmuirIsotherm, n, c)
    c > zero(c) || return zero(c)
    d = one(c) + @inbounds(s.kl[n]) * c
    @inbounds return s.sbar[n] * s.kl[n] / (d * d)
end
@inline function sorbed_change(s::LangmuirIsotherm, n, c, cold)
    (c > zero(c) && cold > zero(c)) || return sorbed(s, n, c) - sorbed(s, n, cold)
    @inbounds begin
        kl = s.kl[n]
        return s.sbar[n] * kl * (c - cold) / ((one(c) + kl * c) * (one(c) + kl * cold))
    end
end

@inline function sorbed(s::FreundlichIsotherm, n, c::Float64)
    c > zero(c) || return zero(c)
    @inbounds begin
        kf, a, e = s.kf[n], s.a[n], s.eps[n]
        return kf * ((c + e)^a - e^a)
    end
end
@inline function sorbed_derivative(s::FreundlichIsotherm, n, c::Float64)
    c > zero(c) || return zero(c)
    @inbounds return s.a[n] * s.kf[n] * (c + s.eps[n])^(s.a[n] - one(c))
end
@inline sorbed_change(s::FreundlichIsotherm, n, c::Float64, cold::Float64) = sorbed(s, n, c) - sorbed(s, n, cold)

# `1 - exp(-x)` for `x >= 0` without Float64: Julia's `expm1` for Float32 computes in Float64 where the GPU package has none of its own (AMDGPU).
@inline _one_minus_exp(x) = (t = tanh(x / 2); 2 * t / (one(t) + t))
# (c + ε)^a. `exp(a·log(c + ε))` has `|a·log(c + ε)|` times the rounding of `^`, several times what the outer iterations accept: only where ε is so large that `^` can overflow.
@inline _pow_offset(c, a, e, le) = e < oftype(c, 1.0f12) ? (c + e)^a : exp(a * (le + log1p(c / e)))
# c + ε is ε in Float64: MF6's S is 0.
@inline _lost_in_offset(c::T, e) where {T} = c <= e * T(1.110223f-16)
# S(hi) − S(lo) = Kf·(hi + ε)^a·(1 − ((lo + ε)/(hi + ε))^a) for hi >= lo >= 0.
@inline function _freundlich_difference(s::FreundlichIsotherm, n, hi, lo)
    @inbounds begin
        kf, a, e = s.kf[n], s.a[n], s.eps[n]
        _lost_in_offset(hi, e) && return zero(hi)
        x = (hi - lo) / (hi + e)
        l = 2 * x < one(x) ? -log1p(-x) : -log((lo + e) / (hi + e))
        return kf * _pow_offset(hi, a, e, s.leps[n]) * _one_minus_exp(a * l)
    end
end

@inline sorbed(s::FreundlichIsotherm, n, c::T) where {T} = c > zero(c) ? _freundlich_difference(s, n, c, zero(c)) : zero(c)
@inline function sorbed_derivative(s::FreundlichIsotherm, n, c::T) where {T}
    c > zero(c) || return zero(c)
    @inbounds return s.a[n] * s.kf[n] * _pow_offset(c, s.a[n] - one(c), s.eps[n], s.leps[n])
end
@inline function sorbed_change(s::FreundlichIsotherm, n, c::T, cold::T) where {T}
    c, cold = max(c, zero(c)), max(cold, zero(cold))
    return c >= cold ? _freundlich_difference(s, n, c, cold) : -_freundlich_difference(s, n, cold, c)
end

# ---------------------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------------------

"Storage of the sorbed mass (`mst_fc_srb`, `mst_cq_srb`): `bulk` is ρ·V, `rhob` ρ, `rdelt` `1/Δt`."
struct SorptionTerm{I, V, VS, T}
    iso::I
    bulk::V
    rhob::V
    sat::V
    strgss::VS
    strgsy::VS
    rdelt::T
end
Adapt.@adapt_structure SorptionTerm

@inline function node_term(t::SorptionTerm, n, c, cold)
    w = @inbounds t.bulk[n] * t.sat[n] * t.rdelt
    q = @inbounds(t.rhob[n]) * (_or_zero(t.strgss, n) + _or_zero(t.strgsy, n))
    d = sorbed_derivative(t.iso, n, c)
    ds = sorbed_change(t.iso, n, c, cold)
    old = sorbed(t.iso, n, cold)
    return -w * d, -w * ds + q * old, (c isa Float32 ? abs(w * ds) : w * (d * abs(c) + abs(ds) + abs(old))) + abs(q * old)
end
@inline _linear_rate(t::SorptionTerm{<:LinearIsotherm}, n, c, cold) = (cold, @inbounds(t.rhob[n]) * (_or_zero(t.strgss, n) + _or_zero(t.strgsy, n)) * sorbed(t.iso, n, cold))
@inline function _old_slope(t::SorptionTerm, n, cold)
    q = @inbounds(t.rhob[n]) * (_or_zero(t.strgss, n) + _or_zero(t.strgsy, n))
    return (@inbounds(t.bulk[n] * t.sat[n]) * t.rdelt + q) * sorbed_derivative(t.iso, n, cold)
end

"First-order decay of the dissolved mass (`mst_fc_dcy`): nothing where the concentration is not positive."
struct DecayTerm{V}
    decay::V
    pore::V
    sat::V
end
Adapt.@adapt_structure DecayTerm

@inline function node_term(t::DecayTerm, n, c, cold)
    c > zero(c) || return zero(c), zero(c), zero(c)
    w = @inbounds t.decay[n] * t.pore[n] * t.sat[n]
    return -w, -w * c, abs(w * c)
end
@inline _linear_rate(::DecayTerm, n, c, cold) = (zero(c), zero(c))

"""
    SorbedDecayTerm(iso, decay, bulk, sat)

First-order decay of the sorbed mass (`mst_fc_dcy_srb`): in the matrix for the linear isotherm (nothing where the concentration
is not positive), at the last iterate on the right-hand side for the others.
"""
struct SorbedDecayTerm{I, V}
    iso::I
    decay::V
    bulk::V
    sat::V
end
Adapt.@adapt_structure SorbedDecayTerm

@inline function node_term(t::SorbedDecayTerm, n, c, cold)
    c > zero(c) || return zero(c), zero(c), zero(c)
    r = @inbounds t.decay[n] * t.bulk[n] * t.sat[n] * sorbed(t.iso, n, c)
    return _sorbed_decay_hcof(t.iso, t, n, r), -r, abs(r)
end
@inline _linear_rate(::SorbedDecayTerm{<:LinearIsotherm}, n, c, cold) = (zero(c), zero(c))
@inline _sorbed_decay_hcof(iso, t, n, r) = zero(r)
@inline _sorbed_decay_hcof(iso::LinearIsotherm, t, n, r) = @inbounds -t.decay[n] * t.bulk[n] * t.sat[n] * iso.kd[n]

"""
    zero_order_decay(rate, last, first, cold, c, delt) -> rate

`get_zero_order_decay`: a negative `rate` is production and is not limited; a positive one is reduced so that it does not remove
more than there is: in the `first` outer iteration of a step to `cold/Δt`, later from the rate `last` of the previous iteration and the
concentration it gave. As in MF6 the rate can only grow back where `c > cold`.
"""
@inline function zero_order_decay(rate, last, first::Bool, cold, c, delt)
    rate < zero(rate) && return rate
    r = first ? cold / delt : (c < zero(c) || c > cold) ? last + c / delt : last
    return max(min(rate, r), zero(rate))
end

"""
    ZeroOrderDecayTerm(decay, last, pore, sat, delt, iteration)

Zero-order decay of the dissolved mass. `iteration`: 1 the first outer iteration of the time step, 2 a later one; both store the
rate in `last`. 0: the rate of the budget (`mst_cq_dcy`), from the last concentrations and `last`.
"""
struct ZeroOrderDecayTerm{V, T}
    decay::V
    last::V
    pore::V
    sat::V
    delt::T
    iteration::Int32
end
Adapt.@adapt_structure ZeroOrderDecayTerm

@inline function node_term(t::ZeroOrderDecayTerm, n, c, cold)
    @inbounds begin
        r = zero_order_decay(t.decay[n], t.last[n], t.iteration == Int32(1), cold, c, t.delt)
        t.iteration == Int32(0) || (t.last[n] = r)
        q = r * t.pore[n] * t.sat[n]
    end
    return zero(c), -q, abs(q)
end

"`ZeroOrderDecayTerm` for the sorbed mass, limited by the sorbed concentrations; nothing where DISTCOEF is not positive."
struct ZeroOrderSorbedDecayTerm{I, V, T}
    iso::I
    decay::V
    last::V
    bulk::V
    sat::V
    delt::T
    iteration::Int32
end
Adapt.@adapt_structure ZeroOrderSorbedDecayTerm

@inline function node_term(t::ZeroOrderSorbedDecayTerm, n, c, cold)
    _distcoef(t.iso, n) > zero(c) || return zero(c), zero(c), zero(c)
    @inbounds begin
        r = zero_order_decay(t.decay[n], t.last[n], t.iteration == Int32(1), sorbed(t.iso, n, cold), sorbed(t.iso, n, c), t.delt)
        t.iteration == Int32(0) || (t.last[n] = r)
        q = r * t.bulk[n] * t.sat[n]
    end
    return zero(c), -q, abs(q)
end

# ---------------------------------------------------------------------------------------
# The package
# ---------------------------------------------------------------------------------------

"""
    MobileReactions

Decay and sorption of a transport model on the device (`nothing` in `TransportModel.reactions` without either): `iso`, the
isotherm (or `nothing`), `order` of the decay (`idcy`), the rates `decay` and `decay_sorbed`, `bulk` (bulk density times cell volume), `rhob`,
the limited zero-order rates of the last outer iteration `last` and `last_sorbed` (`decaylast`, `decayslast`), and the mass rates
of `calc_flows!`: `rate_decay`, `rate_sorption`, `rate_decay_sorbed`. Vectors that the options do not need are empty. `first`: the next formulation is
that of the first outer iteration of a time step. `invalid`: the cells where MF6 cannot evaluate the Freundlich isotherm (`check_isotherm`).
"""
mutable struct MobileReactions{I, V}
    const iso::I
    const order::Int
    const decay::V
    const decay_sorbed::V
    const bulk::V
    const rhob::V
    const last::V
    const last_sorbed::V
    const rate_decay::V
    const rate_sorption::V
    const rate_decay_sorbed::V
    first::Bool
    const invalid::Vector{Int}
end

function MobileReactions(backend::Backend, ::Type{T}, mst::MstSpec, conn::Connectivity) where {T}
    sorbs, decays = mst.sorption !== :none, mst.decay_order != 0
    sorbs || decays || return nothing
    n, u = Int(conn.nodes), conn.nodeuser
    z(on) = KernelAbstractions.zeros(backend, T, on ? n : 0)
    dev(on, a) = on ? _device_copy(backend, T.(a[u])) : z(false)
    limited = mst.decay_order == 2
    iso = sorbs ? make_isotherm(backend, T, mst.sorption, mst.distcoef[u], isnothing(mst.sp2) ? nothing : mst.sp2[u]) : nothing
    volume = conn.area .* (conn.top .- conn.bot)
    return MobileReactions(
        iso, Int(mst.decay_order), dev(decays, mst.decay), dev(sorbs && decays, mst.decay_sorbed),
        sorbs ? _device_copy(backend, T.(volume .* mst.bulk_density[u])) : z(false), dev(sorbs, mst.bulk_density),
        z(limited), z(limited && sorbs), z(decays), z(sorbs), z(sorbs && decays), true,
        mst.sorption === :freundlich ? findall(k -> !_valid_freundlich(mst.distcoef[k], mst.sp2[k]), u) : Int[],
    )
end

# MF6 is compiled to stop at a division by zero, an overflow or an invalid operation.
_valid_freundlich(kf, a) = a * kf != 0 && a != 1 && (e = freundlich_offset(kf, a); all(isfinite, (e, e^a, kf * e^a)))

"""
    check_isotherm(m::TransportModel)

An `MF6InputError` when an active cell has a DISTCOEF and SP2 for which MF6 stops with a floating-point exception (and no message) in ε of
the Freundlich isotherm: a product of zero, SP2 = 1, or an ε for which ε, ε^SP2 or DISTCOEF·ε^SP2 is not a finite number.
"""
check_isotherm(m) = isnothing(m.reactions) ? nothing : _check_freundlich(m, m.reactions.invalid, m.spec.mst)

# `mst`: the MST or IST package with the cells `invalid`.
function _check_freundlich(m, invalid::Vector{Int}, mst)
    isempty(invalid) && return nothing
    ibound = Array(m.status.ibound)
    k = findfirst(n -> ibound[n] > 0, invalid)
    isnothing(k) && return nothing
    u = m.conn.nodeuser[invalid[k]]
    throw(
        MF6InputError(
            mst.file, 0, "the Freundlich isotherm cannot be evaluated with DISTCOEF $(mst.distcoef[u]) and SP2 $(mst.sp2[u]) in cell $(_shape_string(cellid(grid_dims(m.spec.dis), u))): " *
                "MODFLOW 6 divides by DISTCOEF, SP2 and SP2 - 1 and stops with a floating-point exception. Use SORPTION LINEAR for SP2 1, and a small DISTCOEF instead of 0.",
        ),
    )
end

# The terms in the order of `mst_fc`, each with the vector for its rate and its name in the budget. `iteration`: see `ZeroOrderDecayTerm`.
_reaction_terms(::Nothing, m, iteration) = ()
function _reaction_terms(r::MobileReactions, m, iteration::Integer)
    T, sat, it = eltype(m), m.field.sat, Int32(iteration)
    delt = T(m.delt)
    decay = r.order == 0 ? () : ((r.order == 1 ? DecayTerm(r.decay, m.pore, sat) : ZeroOrderDecayTerm(r.decay, r.last, m.pore, sat, delt, it), r.rate_decay, "DECAY-AQUEOUS"),)
    isnothing(r.iso) && return decay
    sorption = (SorptionTerm(r.iso, r.bulk, r.rhob, sat, m.field.strgss, m.field.strgsy, T(1.0 / m.delt)), r.rate_sorption, "STORAGE-SORBED")
    r.order == 0 && return (sorption,)
    sorbed = r.order == 1 ? SorbedDecayTerm(r.iso, r.decay_sorbed, r.bulk, sat) : ZeroOrderSorbedDecayTerm(r.iso, r.decay_sorbed, r.last_sorbed, r.bulk, sat, delt, it)
    return (decay..., sorption, (sorbed, r.rate_decay_sorbed, "DECAY-SORBED"))
end

# For the formulation: the iteration, which ends the first one of the step.
_next_iteration!(::Nothing) = 0
function _next_iteration!(r::MobileReactions)
    it = r.first ? 1 : 2
    r.first = false
    return it
end
_restart_reactions!(::Nothing) = nothing
_restart_reactions!(r::MobileReactions) = (r.first = true; nothing)

_limits_decay(r) = !isnothing(r) && r.order == 2
# T9.23: whether the terms are not linear in the concentrations of the step.
_nonlinear(r) = _limits_decay(r) || !isnothing(r) && r.iso isa Union{LangmuirIsotherm, FreundlichIsotherm}

@inline function _sorbed_concentration(n, out, iso, c, ibound)
    @inbounds out[n] = ibound[n] > Int32(0) ? sorbed(iso, n, c[n]) : zero(eltype(out))
    return nothing
end

"""
    sorbed_concentrations(m::TransportModel) -> Vector{Float64}
    sorbed_concentrations(m::TransportModel, iso, c) -> Vector{Float64}

The sorbed concentration per reduced node on the host (`mst_calc_csrb`): 0 in dry cells and, as in MF6, in cells with a constant concentration.
With the isotherm `iso` and the concentrations `c`: of an immobile domain (`ist_calc_csrb`); 0 without sorption (`iso` is `nothing`).
"""
sorbed_concentrations(m) = sorbed_concentrations(m, isnothing(m.reactions) ? nothing : m.reactions.iso, m.c)
sorbed_concentrations(m, ::Nothing, c) = zeros(length(c))
function sorbed_concentrations(m, iso, c)
    out = similar(c)
    _map!(m.backend, _sorbed_concentration, length(out), out, iso, c, m.status.ibound)
    return Float64.(Array(out))
end
