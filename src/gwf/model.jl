# One GWF model on a device: the host setup (connectivity, NPF, reference heads; Float64)
# and every device array the outer iterations, flows and budgets work on (PLAN.md
# sections 3.3, 3.4 and 3.7).

"""
    NumericalModel

A model on a device that one IMS solution solves: `GwfModel`, or a transport model
(`TransportModel`, T9.3).
"""
abstract type NumericalModel end

"""
    GwfModel{T}

A GWF model ready to run on a device in precision `T` (state and assembly):

- host: `spec::GwfSpec`, `conn::Connectivity`, `setup::NpfSetup` (condsat, reference heads
  `r` and differences, Float64), `ibound_host` (1 active, −1 constant head), `kper`
  (stress period applied last, 0 before the first), `offdiag` (the `symmetric` setting
  the off-diagonal entries of `sys.amat` were last assembled for, `nothing` when they are
  stale: T4.5, see `formulate!`), `offdiag_id` (T4.7: an id, unique in the session, of
  the last write of the off-diagonal entries by `formulate!`, 0 before; the solver reuses
  preconditioner data while it is unchanged);
- device: `csr::CsrStructure`, `npf::NpfModel{T}` (with `npf.cv`, the convertible data,
  T6.1), `sys::LinearSystem{T}`, `packages`
  (`BoundaryPackage`s in MF6's order, `GwfSpec.boundaries`), `sto` (`StoragePackage` or
  `nothing`), `area` (cell areas, for RCH/EVT), `ibound`, the offset heads `h` and the
  heads at the start of the step `hold`, the residual `res`, the correction `δ`, `flowja`
  (`nja`), `wd` (T6.1: the `WetDry` state of a model with convertible cells, else
  `nothing`; also `nothing` with the Newton formulation, which does not dry cells);
- T6.2: `newton` (the NEWTON option), `nurbot` (NEWTON UNDER_RELAXATION: per node the bottom
  of the lowest cell below it as an offset, `npf_nur`'s `ibotnode`; `-Inf` where it does
  not apply; empty without it), `vol` (cell volumes at full saturation, for the
  pseudo-transient continuation of steady-state Newton periods; empty without NEWTON) and
  `delt` (the length of the current time step, host);
- T6.5: `xt3d` (the `Xt3dNpf` of a model with the NPF XT3D option, else `nothing`) and
  `scsr`, the CSR structure of the system `sys` and the linear solver: `csr` itself, or with
  XT3D (without its RHS option) the stencil extended with the neighbours of neighbours.
  `csr` stays the connectivity (flows, `flowja`). T6.13: a model with GNC6 has the flux
  terms of its connections and ghost-node corrections in `xt3d` (src/gwf/gnc.jl), and with
  implicit GNC `scsr` is the connectivity plus GNC's entries.
- T6.6: `solution` (`nothing` for a single model; for the models of a multi-model solution
  the host `SolutionSetup`: the model is then the merged model of the solution, see
  src/gwf/exchange.jl) and `exgentry` (device Bool per CSR entry marking the exchange
  connections, or `nothing`).
- T6.11: `hfb` (the `HfbState` of a model with HFB6, else `nothing`; `apply_period!`
  applies its PERIOD blocks).
- T6.12: `tvk` (the `TvkState` of a model with TVK6, else `nothing`; `apply_period!` and
  `advance_time_series!` apply it). TVS6 is part of `sto` (`StoragePackage.tvs`).
- T6.14: `xvar` (the host `Xt3dVarSetup` of a model with XT3D or GNC6 on the head-dependent
  path, src/gwf/xt3d_var.jl: with convertible cells, NEWTON, HFB6 or TVK6; `xt3d` is then
  its `Xt3dVarNpf`; else `nothing`).
- T6.9: `conversions`, the cell conversions of `wetdry!` since the start of the time step
  (`(kiter, wet, dry)` with reduced nodes in MF6's order, one entry per call that converted
  a cell; the initial call of the constructor has `kiter` 0), for the listing
  (`write_conversions`).
- T9.22: `remainder`, the `Remainder` of `h` and `hold` in Float32, else `nothing`.
- T9.14: `buy` (`BuyState`, src/gwf/buy.jl, of a model with BUY6, else `nothing`).
- T6.16: `keephead` (host, one per node with convertible cells, else empty): cells that went
  dry in a failed ATS try and cannot rewet. The retry restores their head (`x ← xold`,
  gwf.f90 `gwf_ad`) and IBOUND stays 0, so MF6's `x` keeps the start-of-step head for the
  rest of the run (`npf_ad` sets HDRY only for wettable cells); the output writes that
  head, not HDRY (`absolute_heads`, observations).

With convertible cells IBOUND changes during the outer iterations (`wetdry!`: dry cells get
0); `ibound_host` follows it.

    GwfModel(backend, T, spec::GwfSpec, nper; variable = nothing)
    GwfModel(backend, T, sol::SolutionSetup, nper)

`variable` (T6.14, for tests): `true`/`false` forces the head-dependent XT3D/GNC path on
or off for a model with XT3D or GNC6 (default `xt3d_variable`).
"""
mutable struct GwfModel{T <: AbstractFloat, B <: Backend, C <: CsrStructure, N <: NpfModel{T}, S <: LinearSystem{T}, ST, V <: AbstractVector{T}, VI <: AbstractVector{Int32}, X} <: NumericalModel
    const spec::GwfSpec
    const backend::B
    const conn::Connectivity
    const setup::NpfSetup
    const csr::C
    const npf::N
    const sys::S
    const packages::Vector{BoundaryPackage}
    const sto::ST
    const area::V
    const ibound::VI
    ibound_host::Vector{Int32}
    const h::V
    const hold::V
    const res::V
    const δ::V
    const flowja::V
    kper::Int
    offdiag::Union{Nothing, Bool}
    offdiag_id::Int
    const wd::Any
    const newton::Bool
    const nurbot::V
    const vol::V
    delt::Float64
    const xt3d::X
    const scsr::C
    const solution::Any
    const exgentry::Any
    const conversions::Vector{Tuple{Int, Vector{Int32}, Vector{Int32}}}
    const hfb::Union{Nothing, HfbState}
    const tvk::Union{Nothing, TvkState}
    const xvar::Union{Nothing, Xt3dVarSetup}
    # T6.15: the cells rewetted across a GWF-GWF exchange since the start of the time step
    # (`(kiter, i, side)`: exchange connection `i` of the solution, in the order of the
    # exchanges, `side` 1 its model-1 cell, 2 its model-2 cell), for the listing.
    const exgrewet::Vector{NTuple{3, Int}}
    # T6.16: see the docstring.
    const keephead::Vector{Bool}
    # T9.14: BUY6 (`BuyState`), or `nothing`.
    const buy::Any
    # T9.22: the `Remainder` of the heads in Float32, else `nothing`.
    const remainder::Any
end

function GwfModel(backend::Backend, ::Type{T}, spec::GwfSpec, nper::Integer; variable::Union{Nothing, Bool} = nothing) where {T <: AbstractFloat}
    newton = spec.newton
    conn = build_connectivity(spec)
    setup = npf_setup(spec, conn; float64 = T === Float64)
    csr = CsrStructure(backend, conn)
    hfb = hfb_state(spec)
    npf = NpfModel(backend, T, setup; options = spec.npf, conn, newton, hfb = !isnothing(hfb))
    # T6.5: XT3D (confined models; checked by `npf_setup`).
    # T6.13: GNC6 as flux terms on the XT3D kernels (src/gwf/gnc.jl; XT3D with GNC is an error).
    # T6.14: with convertible cells, NEWTON, HFB6 or TVK6 the head-dependent path
    # (src/gwf/xt3d_var.jl).
    check_gnc(spec, setup.properties.icelltype)
    xvar = nothing
    xs = nothing
    # `variable` (tests): force the path for a model with XT3D or GNC6.
    if (spec.npf.xt3d || !isnothing(spec.gnc)) && something(variable, xt3d_variable(spec, setup.properties.icelltype) || any(setup.properties.drystart))
        xvar = spec.npf.xt3d ? xt3d_var_setup(conn, setup.properties, setup.r; rhs = spec.npf.xt3d_rhs, newton) :
            gnc_var_setup(spec, conn, setup)
        xt3d = Xt3dVarNpf(backend, T, xvar)
    else
        xs = spec.npf.xt3d ? xt3d_setup(conn, setup.properties, setup.r; rhs = spec.npf.xt3d_rhs) : gnc_setup(spec, conn, setup)
        xt3d = isnothing(xs) ? nothing : Xt3dNpf(backend, T, xs)
    end
    sx = isnothing(xvar) ? xs : xvar
    scsr = (isnothing(sx) || sx.rhs) ? csr : CsrStructure(backend, sx)
    sys = LinearSystem(backend, T, scsr)
    packages = BoundaryPackage[BoundaryPackage(backend, T, b, conn, spec.dis; icelltype = setup.properties.icelltype) for b in spec.boundaries]
    sto = isnothing(spec.sto) ? nothing : StoragePackage(backend, T, spec.sto, conn, nper; r = setup.r, newton, dis = spec.dis)
    tvk = tvk_state(spec, conn, setup)
    z(k = conn.nodes) = KernelAbstractions.zeros(backend, T, k)
    ibh = ones(Int32, conn.nodes)
    h = initial_heads(backend, T, spec.ic, conn, setup.r)
    hold = _device_copy(backend, Array(h))
    # The Newton formulation does not dry or rewet cells (`npf_cf`, `preprocess_input`).
    wd = (isnothing(npf.cv) || newton) ? nothing : WetDry(backend, T, setup.properties, spec.npf, conn; r = _row_references(T, setup.r, (spec,)))
    nurbot = newton && spec.newton_under_relaxation ? _device_copy(backend, T.(newton_ur_bottoms(conn, setup))) : z(0)
    # gwf_ptc: `get_cell_volume(n, top(n))`, the volume at full saturation.
    vol = newton ? _device_copy(backend, T.(conn.area .* (conn.top .- conn.bot))) : z(0)
    # T9.14
    buy = isnothing(spec.buy) ? nothing :
        buy_state(backend, T, conn, setup, npf, [(1:Int(conn.nodes), spec, eachindex(packages))], packages, falses(conn.njas); rabs = !isnothing(hfb))
    m = GwfModel(
        spec, backend, conn, setup, csr, npf, sys, packages, sto, _device_copy(backend, T.(conn.area)),
        _device_copy(backend, ibh), ibh, h, hold, z(), z(), KernelAbstractions.zeros(backend, T, conn.nja), 0,
        nothing, 0, wd, newton, nurbot, vol, 0.0, xt3d, scsr, nothing, nothing, Tuple{Int, Vector{Int32}, Vector{Int32}}[], hfb, tvk,
        xvar, NTuple{3, Int}[], zeros(Bool, isnothing(wd) ? 0 : conn.nodes), buy, Remainder(backend, T, conn.nodes),
    )
    # `preprocess_input`: `wd(0, hnew)` with the starting heads (IBOUND without the
    # constant heads, which `chd_rp` sets later).
    isnothing(wd) || (wetdry!(m, 0); _dry_start!(m))
    return m
end

# T9.15: the reference heads `r` for `drained_rows!` with a Float64 state when a model has DEWATERED
# and PERCHED, else empty.
_row_references(::Type{T}, r, specs) where {T} = T === Float64 && any(s -> !s.newton && bottom_reference(s.npf), specs) ? r : Float64[]

"""
    newton_ur_bottoms(conn::Connectivity, setup::NpfSetup) -> Vector{Float64}

The bottom NEWTON UNDER_RELAXATION uses (gwf-npf.f90 `npf_nur`, with the `ibotnode` search
of `preprocess_input`) per reduced node, as an offset from the node's reference head: the
bottom of the cell reached by following, from the node, the vertical connection to the
higher-numbered cell with the lowest bottom below the current minimum, as long as there is
one. `-Inf` (never applied) unless the node and that cell are convertible. Host, Float64.
"""
function newton_ur_bottoms(conn::Connectivity, setup::NpfSetup)
    ict = setup.properties.icelltype
    out = fill(-Inf, Int(conn.nodes))
    for n in 1:conn.nodes
        minbot = conn.bot[n]
        nn = n
        while true
            nextn = 0
            for ii in (conn.ia[nn] + 1):(conn.ia[nn + 1] - 1)
                m = conn.ja[ii]
                if conn.ihc[conn.jas[ii]] == 0 && m > nn && conn.bot[m] < minbot
                    nextn = m
                    minbot = conn.bot[m]
                end
            end
            nextn > 0 || break
            nn = nextn
        end
        (ict[n] > 0 && ict[nn] > 0) && (out[n] = conn.bot[nn] - setup.r[n])
    end
    return out
end

# Adapt, e.g. `adapt(backend, m)`: every device array moves (and `backend` becomes the
# backend of the adapted heads); the host setup is shared with `m`.
function Adapt.adapt_structure(to, m::GwfModel)
    h = adapt(to, m.h)
    csr = adapt(to, m.csr)
    scsr = m.scsr === m.csr ? csr : adapt(to, m.scsr)
    npf = adapt(to, m.npf)
    return GwfModel(
        m.spec, get_backend(h), m.conn, m.setup, csr, npf, adapt(to, m.sys),
        BoundaryPackage[adapt(to, p) for p in m.packages], adapt(to, m.sto), adapt(to, m.area), adapt(to, m.ibound),
        copy(m.ibound_host), h, adapt(to, m.hold), adapt(to, m.res), adapt(to, m.δ), adapt(to, m.flowja), m.kper,
        nothing, 0, adapt(to, m.wd), m.newton, adapt(to, m.nurbot), adapt(to, m.vol), m.delt, adapt(to, m.xt3d), scsr,
        m.solution, adapt(to, m.exgentry), copy(m.conversions), isnothing(m.hfb) ? nothing : copy(m.hfb),
        isnothing(m.tvk) ? nothing : copy(m.tvk), deepcopy(m.xvar), copy(m.exgrewet), copy(m.keephead), _adapt_buy(to, m.buy, npf), adapt(to, m.remainder),
    )
end

# T6.6: the merged model of a multi-model solution (src/gwf/exchange.jl): the merged
# connectivity and NPF setup, every model's stress packages (cells in the model's user
# numbering, `uoffset`), the merged storage and starting heads. T6.15: with convertible
# cells, ICONVERT, REWET and NEWTON (`_check_solution_convertible`): the NPF options of the
# models with convertible cells, the exchange connections with the standard conductance
# in a Newton solution (`ConvertibleNpf` bit 32), the exchange rewetting (`WetDry`), and
# per model its NEWTON UNDER_RELAXATION bottoms.
function GwfModel(backend::Backend, ::Type{T}, sol::SolutionSetup, nper::Integer) where {T <: AbstractFloat}
    conn = sol.conn
    setup = sol.setup
    csr = CsrStructure(backend, conn)
    spec = first(sol.models).spec
    mx = sol.mixed
    # T6.19: with per-model options (`mx`) `newton` is "a model or an exchange has NEWTON".
    newton = isnothing(mx) ? spec.newton : mx.anynewton
    kc = findfirst(p -> _any_convertible(p.setup), sol.models)
    options = (isnothing(kc) ? spec : sol.models[kc].spec).npf
    # The horizontal exchange connections of an exchange without NEWTON in a Newton
    # solution (`condcalc`: `hcond` with `iupstream = 0`).
    standard = falses(conn.njas)
    # T6.19 review: on equal heads the model-2 cell of an exchange with NEWTON is upstream
    # (`gwf_gwf_fn`); `_CV_TIELO` where it is the lower-numbered cell (the mixed options
    # set it in `_mixed_options`).
    tielo = falses(conn.njas)
    for ex in sol.exchanges, (i, p) in enumerate(ex.pos)
        (newton && isnothing(mx) && !ex.spec.newton && ex.spec.data.ihc[i] != 0) && (standard[conn.jas[p]] = true)
        (newton && isnothing(mx) && ex.spec.newton && ex.g2[i] < ex.g1[i] && !interface_buy(ex.spec, sol.models[ex.m1].spec)) && (tielo[conn.jas[p]] = true)
    end
    mixed = isnothing(mx) ? nothing : (; bits = mx.bits, cnewton = mx.newton)
    npf = NpfModel(backend, T, setup; options, conn, newton, standard, mixed, tielo)
    xs = sol.xt3d
    xt3d = isnothing(xs) ? nothing : Xt3dNpf(backend, T, xs)
    scsr = (isnothing(xs) || xs.rhs) ? csr : CsrStructure(backend, xs)
    sys = LinearSystem(backend, T, scsr)
    ict = setup.properties.icelltype
    packages = BoundaryPackage[
        BoundaryPackage(backend, T, b, conn, part.spec.dis; icelltype = ict, uoffset = part.uoffset)
            for part in sol.models for b in part.spec.boundaries
    ]
    smixed = isnothing(mx) ? nothing : (; iconf_ss = mx.iconf_ss, newton = mx.newton)
    sto = isnothing(sol.sto) ? nothing : StoragePackage(backend, T, sol.sto, conn, nper; r = setup.r, newton, mixed = smixed)
    z(k = conn.nodes) = KernelAbstractions.zeros(backend, T, k)
    ibh = ones(Int32, conn.nodes)
    h = initial_heads(backend, T, sol.ic, conn, setup.r)
    hold = _device_copy(backend, Array(h))
    # T6.15: wetting and drying; the exchange connections for `gwf_gwf_cf`'s rewetting.
    # T6.19: with per-model options, when a model without NEWTON has convertible cells (the
    # NEWTON models never dry, `MixedNpf.ictdry`), each cell with its model's REWET.
    wd = nothing
    drying = isnothing(mx) ? !newton : any(p -> !p.spec.newton && _any_convertible(p.setup), sol.models)
    if !isnothing(npf.cv) && drying
        xn1, xn2, xihc, xdr = Int32[], Int32[], Int32[], Float64[]
        for ex in sol.exchanges, i in eachindex(ex.g1)
            push!(xn1, ex.g1[i])
            push!(xn2, ex.g2[i])
            push!(xihc, ex.spec.data.ihc[i])
            push!(xdr, setup.r[ex.g2[i]] - setup.r[ex.g1[i]])
        end
        wmixed = isnothing(mx) ? nothing : (; mx.wetdry, mx.wetfct, mx.ihdwet, mx.iwetit, mx.iwetits)
        wd = WetDry(backend, T, setup.properties, options, conn; exchange = (xn1, xn2, xihc, xdr, sol.exgentry), mixed = wmixed, r = _row_references(T, setup.r, (p.spec for p in sol.models)))
    end
    # NEWTON UNDER_RELAXATION (`npf_nur`): the bottoms of each model's own grid (T6.19: −Inf,
    # never applied, in the models without NEWTON UNDER_RELAXATION).
    nur(p) = p.spec.newton && p.spec.newton_under_relaxation
    nurbot = (isnothing(mx) ? newton && spec.newton_under_relaxation : any(nur, sol.models)) ?
        _device_copy(backend, T.(reduce(vcat, (nur(p) ? newton_ur_bottoms(p.conn, p.setup) : fill(-Inf, Int(p.conn.nodes)) for p in sol.models)))) : z(0)
    # gwf_ptc: the volumes of the cells of the NEWTON models (T6.19: Inf elsewhere, so that
    # `|res|/V` leaves them out of the PTC factor).
    vols = conn.area .* (conn.top .- conn.bot)
    if !isnothing(mx)
        vols[.!mx.newton] .= Inf
    end
    vol = (isnothing(mx) ? newton : mx.ptc) ? _device_copy(backend, T.(vols)) : z(0)
    # T9.14: no density terms at the exchanges that MF6 does not give an interface model.
    buy = nothing
    if any(p -> !isnothing(p.spec.buy), sol.models)
        noterm = falses(conn.njas)
        for ex in sol.exchanges, p in ex.pos
            noterm[conn.jas[p]] = !interface_buy(ex.spec, sol.models[ex.m1].spec)
        end
        buy = buy_state(
            backend, T, conn, setup, npf, [((Int(p.offset) + 1):(Int(p.offset) + Int(p.conn.nodes)), p.spec, p.packages) for p in sol.models], packages, noterm;
            second = _interface_second(sol, conn),
        )
    end
    m = GwfModel(
        spec, backend, conn, setup, csr, npf, sys, packages, sto, _device_copy(backend, T.(conn.area)),
        _device_copy(backend, ibh), ibh, h, hold, z(), z(), KernelAbstractions.zeros(backend, T, conn.nja), 0,
        nothing, 0, wd, newton, nurbot, vol, 0.0, xt3d, scsr, sol, _device_copy(backend, sol.exgentry),
        Tuple{Int, Vector{Int32}, Vector{Int32}}[], nothing, nothing, nothing, NTuple{3, Int}[],
        zeros(Bool, isnothing(wd) ? 0 : conn.nodes), buy, Remainder(backend, T, conn.nodes),
    )
    # `preprocess_input` of every model: `wd(0, hnew)` with the starting heads.
    isnothing(wd) || (wetdry!(m, 0); _dry_start!(m))
    return m
end


Base.eltype(::GwfModel{T}) where {T} = T
KernelAbstractions.get_backend(m::GwfModel) = m.backend
function Base.show(io::IO, m::GwfModel{T}) where {T}
    name = isnothing(m.solution) ? m.spec.name : join((p.spec.name for p in m.solution.models), "+")
    return print(io, "GwfModel{", T, "}(\"", name, "\", ", m.conn.nodes, " cells, ", length(m.packages), " stress package(s))")
end

"""
    apply_period!(m::GwfModel, kper; window = nothing) -> m

Start stress period `kper` (`bnd_rp`, `sto_rp`, `chd_rp`), once per period: the period
data of every stress package (host, Float64, then copied), the storage setting, the
barriers of HFB6 (T6.11, `hfb_rp!`) and the IBOUND of the constant heads (copied to the
device when it changed). `window = (t0, t1)`
is the first time step of the period, for packages with time-series values (T6.3).
"""
function apply_period!(m::GwfModel, kper::Integer; window::Union{Nothing, NTuple{2, Float64}} = nothing)
    # The IBOUND of the constant heads depends on the CHD cells only (T4.6: not rebuilt
    # when no CHD package has new cells).
    chd = m.kper == 0
    # RCH/EVT records move to the highest active cell (convertible models only: elsewhere
    # IBOUND has no zeros, and passing it would turn off the T4.6 fast path).
    ibmove = isnothing(m.wd) ? nothing : m.ibound_host
    for (i, pkg) in enumerate(m.packages)
        st = _apply_period!(pkg, kper, m.setup.r, ibmove, window)
        (st === :unchanged || isnothing(m.buy)) || buy_records!(m.buy, i, pkg, m.setup.r)
        chd |= st === :structure && boundary_kind(pkg) === :CHD
    end
    isnothing(m.sto) || apply_period!(m.sto, kper)
    # T6.12: TVK6 and TVS6 without time series: the block of the period (`npf_rp` → `npf_ad`,
    # `sto_rp`); new saturated conductances make the off-diagonals stale.
    (!isnothing(m.tvk) && tvk_rp!(m.tvk, m.npf, kper; window)) && (m.offdiag = nothing)
    _xvar_tvk!(m)
    isnothing(m.sto) || tvs_rp!(m.sto, kper; window)
    # T6.11: HFB6 after the stress packages (`gwf_rp`: npf, hfb, oc, sto, then the packages;
    # independent of each other). Changed saturated conductances make the off-diagonals stale.
    if !isnothing(m.hfb)
        old = copy(m.hfb.xjs)
        if hfb_rp!(m.hfb, m.npf, m.conn, m.setup, kper)
            m.offdiag = nothing
            # T6.14: barriers on the XT3D coefficients (`xt3d_fhfb`).
            m.hfb.xt3d && xvar_hfb!(m.xvar, m.xt3d, old, m.hfb.xjs, m.hfb.xchr)
        end
    end
    if chd
        # chd_rp: the cells of the previous constant heads become active again, dry cells
        # stay dry (T6.1), the new constant-head cells get −1.
        ib = boundary_ibound(m.conn, m.packages, m.ibound_host)
        if ib != m.ibound_host
            m.ibound_host = ib
            copyto!(m.ibound, ib)
            _ibound_changed!(m)
        end
    end
    m.kper = kper
    return m
end

"""
    advance_time_series!(m::GwfModel, window) -> m

Evaluate the time series of every stress package for the time step `window = (t0, t1)`
(`[totimc, totimc + delt]`; `idm_ts_advance` at the end of `Mf6PrepareTimestep`) and send
the changed `bound` arrays to the device (T6.3). Packages without time series, or already
evaluated for `window` by `apply_period!`, are skipped. T6.12: TVK6 and TVS6 with a TS6
file are applied for the step.
"""
function advance_time_series!(m::GwfModel, window::NTuple{2, Float64})
    # T6.12: TVK6 and TVS6 with time series (`npf_ad`, `sto_ad` → TvBase.f90 `ad`).
    (!isnothing(m.tvk) && tvk_ad!(m.tvk, m.npf, window)) && (m.offdiag = nothing)
    _xvar_tvk!(m)
    isnothing(m.sto) || tvs_ad!(m.sto, window)
    for (i, pkg) in enumerate(m.packages)
        advance_time_series!(pkg, window, m.setup.r) && !isnothing(m.buy) && buy_records!(m.buy, i, pkg, m.setup.r)
    end
    return m
end

"""
    start_timestep!(m::GwfModel, delt) -> m

Start a time step of length `delt` (Float64, host): `rho = SC/delt` (`set_timestep!`),
`hold ← h` (`gwf_ad`; `npf_ad` with REWET: the bottom for dry wettable cells, T6.1), and
the constant heads applied to both (`chd_ad`).
"""
function start_timestep!(m::GwfModel, delt::Float64)
    m.delt = delt
    empty!(m.conversions)
    empty!(m.exgrewet)
    isnothing(m.sto) || set_timestep!(m.sto, delt)
    copyto!(m.hold, m.h)
    # buy_ad (T9.14): with the concentrations the transport models have now.
    isnothing(m.buy) || (buy_density!(m.buy) && (m.offdiag = nothing); m.buy.free[] = free_level(m))
    # npf_ad (T6.1): the old head of a dry cell that can rewet is its bottom.
    isnothing(m.wd) || npf_ad!(m.wd, m.npf.cv, m.hold, m.ibound)
    for pkg in m.packages
        if boundary_kind(pkg) === :CHD
            apply_chd_heads!(m.h, pkg)
            apply_chd_heads!(m.hold, pkg)
        end
    end
    start_remainder!(m.remainder, m.ibound)
    return m
end

# Ids of the writes of off-diagonal entries (`GwfModel.offdiag_id`), unique per session.
const _OFFDIAG_IDS = Threads.Atomic{Int}(0)

"""
    formulate!(m::GwfModel; symmetric = false, terms = true, scale = nothing, jac = m.newton) -> m

Formulate and assemble the system of an outer iteration from the current offset heads
(`bnd_cf`/`bnd_fc` of every stress package except CHD, `sto_fc`, `npf_fc`, `sln_ls`), then
the flux-form residual `m.res` (PLAN.md section 3.7, rule 2; with `scale`, also the
row sums `Σ |terms|`, see `flux_residual!`). Device work only: `formulate_system!` (T4.5;
since T4.7 it also formulates the package records), which rewrites the off-diagonal entries of the
matrix only when `ibound` or `symmetric` changed since they were last written.
`terms = false` (the outer iterations, T4.7) leaves `sys.rhs`, `sys.bdiag` and `sys.brhs`
unwritten (see `formulate_system!`). With the Newton formulation (T6.2) `jac` adds the
Newton–Raphson terms (`sln_buildsystem(kiter, inewton = 1)`; `jac = false` is the system
backtracking evaluates, `inewton = 0`).
"""
function formulate!(m::GwfModel; symmetric::Bool = false, terms::Bool = true, scale = nothing, jac::Bool = m.newton)
    # The package records are formulated in the row kernel (T4.7; `formulate!` per package
    # did it in a kernel of its own). Records without a cell keep their `hcof`/`rhs`; no
    # reader uses them (`calc_simvals!` skips them).
    pkgs = Tuple(
        (_record_kind(m, i, p), p.bound, m.area, p.hcof, p.rhs, p.nodeptr, p.noderec)
            for (i, p) in enumerate(m.packages) if boundary_kind(p) !== :CHD && p.nbound > 0
    )
    storage = nothing
    if !isnothing(m.sto) && m.sto.transient
        _check_timestep(m.sto)
        storage = storage_args(m.sto, m.hold)
    end
    # Valid while the off-diagonals depend only on the constant `condsat`, `ibound` and
    # `symmetric`. Whatever changes them must set `m.offdiag = nothing`: `apply_period!`
    # (IBOUND) does; with convertible cells (T6.1) the conductances depend on the heads, so
    # the saturations are recomputed (`npf_cf!`) and the off-diagonals rewritten every time
    # (a new `offdiag_id`: the preconditioner takes the full setup path). Calling
    # `assemble!` on `m.sys` directly also leaves `m.offdiag` stale.
    if !isnothing(m.npf.cv)
        npf_cf!(m.npf.cv, m.h, m.ibound, m.remainder)
        m.offdiag = nothing
        isnothing(m.buy) || buy_elevations!(m.buy)
    end
    # T6.14: on the head-dependent XT3D/GNC path the matrix is assembled every time.
    isnothing(m.xvar) || (m.offdiag = nothing)
    offdiag = m.offdiag !== symmetric
    offdiag && (m.offdiag_id = Threads.atomic_add!(_OFFDIAG_IDS, 1) + 1)
    if isnothing(m.xt3d)
        formulate_system!(m.sys, m.res, m.csr, _flow_npf(m), m.h, m.ibound, pkgs, storage; symmetric, offdiag, terms, scale, jac = jac && m.newton, rowsum = _rowsum(m.remainder))
        (isnothing(m.wd) || !isnothing(m.buy)) || drained_rows!(m.res, m.wd, m.npf, m.csr, m.h, m.ibound, pkgs, storage)
    elseif !isnothing(m.xvar)
        xvar_formulate_system!(m.sys, m.res, m.csr, m.scsr, m.xt3d, m.npf, m.h, m.ibound, pkgs, storage; offdiag, terms, scale, jac = jac && m.newton, rowsum = _rowsum(m.remainder))
    else
        # T6.5: XT3D (no CG, no Newton: `initialize`, `check_xt3d`).
        xt3d_formulate_system!(m.sys, m.res, m.csr, m.scsr, m.xt3d, m.h, m.ibound, pkgs, storage; offdiag, terms, scale, rowsum = _rowsum(m.remainder))
    end
    m.offdiag = symmetric
    remainder_residual!(m.res, m.remainder, m.sys.amat, m.scsr, m.ibound, storage)
    return m
end

"""
    absolute_heads(m::GwfModel) -> Vector{Float64}

The heads per reduced node on the host in Float64, `r + h'` (PLAN.md section 3.7, rule 1:
absolute heads exist only on the host).
"""
function absolute_heads(m::GwfModel)
    h = m.setup.r .+ _host_state(m.h, m.remainder)
    if !isnothing(m.wd)
        # Dry cells (T6.1): HDRY, as MF6 stores in `x` (`sgwf_npf_wetdry`); T6.16: not the
        # cells of `keephead`.
        for n in eachindex(h)
            (m.ibound_host[n] == 0 && !m.keephead[n]) && (h[n] = HDRY)
        end
    end
    return h
end

"""
    wetdry!(m::GwfModel, kiter) -> Bool

Wetting and drying before the formulation of outer iteration `kiter` (`npf_cf` →
`sgwf_npf_wetdry`; `kiter = 0` once at the start, `preprocess_input`), for a model with
convertible cells (T6.1; `wetdry_device!`). When IBOUND changed, `ibound_host` is updated,
the RCH/EVT records move to the highest active cell (`rch_cf`, `evt_cf`), and the
off-diagonals are marked stale. A constant-head cell going dry is an `MF6InputError`
("CONSTANT-HEAD CELL WENT DRY -- SIMULATION ABORTED"). Returns whether IBOUND changed.
"""
function wetdry!(m::GwfModel, kiter::Integer)
    isnothing(m.wd) && return false
    changed, chddry, flags, xflags = wetdry_device!(m.wd, m.npf.cv, m.csr, m.npf.Δr, m.h, m.ibound, kiter)
    chddry && throw(MF6InputError(m.spec.npf.file, 0, "CONSTANT-HEAD CELL WENT DRY -- SIMULATION ABORTED"))
    changed || return false
    old = copy(m.ibound_host)
    copyto!(m.ibound_host, m.ibound)
    # T6.15: the cells rewetted across an exchange (`rewet`'s message, not a conversion).
    xwet = Int32[]
    if !isnothing(xflags)
        xf = Array(xflags)
        k = 0
        for ex in m.solution.exchanges, i in eachindex(ex.g1)
            k += 1
            xf[2k - 1] != 0 && (push!(m.exgrewet, (Int(kiter), k, 1)); push!(xwet, ex.g1[i]))
            xf[2k] != 0 && (push!(m.exgrewet, (Int(kiter), k, 2)); push!(xwet, ex.g2[i]))
        end
    end
    # T6.9 (`sgwf_npf_wdmsg`): the cells rewetted (in node order), then the cells dried,
    # among them those rewetted and dried again in this call.
    wet = isnothing(flags) ? Int32[] : Int32.(findall(!=(0), Array(flags)))
    dry = Int32[n for n in eachindex(old) if m.ibound_host[n] == 0 && (old[n] != 0 || insorted(n, wet) || n in xwet)]
    (isempty(wet) && isempty(dry)) || push!(m.conversions, (Int(kiter), wet, dry))
    _ibound_changed!(m)
    return true
end

# T9.22: the THICKSTRT cells that `wd(0, hnew)` of `preprocess_input` dries (`NpfProperties.drystart`), after the convertible ones. All cells are active before
# that, so none rewets there.
function _dry_start!(m::GwfModel)
    dry = findall(m.setup.properties.drystart)
    isempty(dry) && return nothing
    m.ibound_host[dry] .= 0
    copyto!(m.ibound, m.ibound_host)
    others = isempty(m.conversions) ? Int32[] : pop!(m.conversions)[3]
    push!(m.conversions, (0, Int32[], sort!([others; Int32.(dry)])))
    return _ibound_changed!(m)
end

# What follows the cells that are active, after they dried or rewetted, or a dry cell got a constant head.
function _ibound_changed!(m::GwfModel)
    m.offdiag = nothing
    isnothing(m.wd) || for pkg in m.packages
        boundary_kind(pkg) in (:RCH, :EVT) && move_to_highest_active!(pkg, m.ibound_host, m.setup.r)
    end
    _xvar_ibound!(m)
    return nothing
end

# T6.19: the per-model options of a merged model (`SolutionSetup.mixed`), or `nothing`.
_model_mixed(m::GwfModel) = isnothing(m.solution) ? nothing : m.solution.mixed

# T9.14: what the row kernels take as `NpfModel`, and the record kind of stress package `i`, with the density terms of BUY6.
_flow_npf(m::GwfModel) = isnothing(m.buy) ? m.npf : m.buy.npf
_record_kind(m::GwfModel, i::Integer, pkg) = _density_kind(m.buy, i, record_kind(pkg, m.npf.cv; newton = _package_newton(m, i)))

# T6.19: the NEWTON of stress package `i` (its model's; `record_kind`).
function _package_newton(m::GwfModel, i::Integer)
    mx = _model_mixed(m)
    return isnothing(mx) ? m.newton : mx.pnewton[i]
end

"""
    ptc_period(m::GwfModel) -> Bool

Whether the pseudo-transient continuation applies in the current period (`gwf_ptc`, T6.2):
a NEWTON model in a steady-state period (no STO6, or a steady-state STO6 period). T6.19: in
a merged model with per-model options, a model with NEWTON (always, when the NEWTON models
have no STO6).
"""
function ptc_period(m::GwfModel)
    mx = _model_mixed(m)
    steady = isnothing(m.sto) || !m.sto.transient
    return isnothing(mx) ? m.newton && steady : mx.ptc && (steady || mx.ptcalways)
end

# T6.14: the NPF properties in force (TVK6 changes K).
_current_properties(m::GwfModel) = isnothing(m.tvk) ? m.setup.properties : m.tvk.props

# T6.14: XT3D terms after IBOUND changed (`xt3d_load`: inactive neighbours leave a stencil).
function _xvar_ibound!(m::GwfModel)
    isnothing(m.xvar) && return nothing
    xvar_ibound!(m.xvar, m.xt3d, m.conn, _current_properties(m), m.ibound_host) && (m.offdiag = nothing)
    return nothing
end

# T6.14: XT3D terms of the cells TVK6 changed (`npf_ad` → `xt3d_fcpc`).
function _xvar_tvk!(m::GwfModel)
    isnothing(m.tvk) && return nothing
    if !isnothing(m.xvar) && !isempty(m.tvk.nodes)
        xvar_recompute!(m.xvar, m.xt3d, m.conn, m.tvk.props, unique(m.tvk.nodes)) && (m.offdiag = nothing)
    end
    empty!(m.tvk.nodes)
    return nothing
end

# T6.6: a single model is its own view (`ModelView`, src/gwf/exchange.jl).
_vspec(m::GwfModel) = m.spec
_vconn(m::GwfModel) = m.conn
_vrange(m::GwfModel) = 1:Int(m.conn.nodes)
_voffset(::GwfModel) = 0
_vpackages(m::GwfModel) = eachindex(m.packages)
_vmodel(m::GwfModel) = m
_vsetup(m::GwfModel) = m.setup
_vname(m::GwfModel) = m.spec.name

_vspec(v::ModelView) = v.part.spec
_vconn(v::ModelView) = v.part.conn
_vrange(v::ModelView) = (Int(v.part.offset) + 1):(Int(v.part.offset) + Int(v.part.conn.nodes))
_voffset(v::ModelView) = Int(v.part.offset)
_vpackages(v::ModelView) = v.part.packages
_vmodel(v::ModelView) = v.model
_vsetup(v::ModelView) = v.part.setup
_vname(v::ModelView) = v.part.spec.name
Base.eltype(v::ModelView) = eltype(v.model)
KernelAbstractions.get_backend(v::ModelView) = v.model.backend

"""
    model_views(m::GwfModel) -> Vector

The models of `m` (T6.6): `[m]` for a single model, the `ModelView`s of the merged model of
a multi-model solution.
"""
model_views(m::GwfModel) = isnothing(m.solution) ? Any[m] : Any[ModelView(m, k, p) for (k, p) in enumerate(m.solution.models)]

"""
    absolute_heads(v::ModelView) -> Vector{Float64}

The heads of one model of a multi-model solution (its reduced nodes), `r + h'` on the host
in Float64; T6.15: HDRY for dry cells (T6.16: not those of `keephead`).
"""
function absolute_heads(v::ModelView)
    rg = _vrange(v)
    h = v.part.setup.r .+ _host_state(v.model.h, v.model.remainder, rg)
    if !isnothing(v.model.wd)
        for (i, n) in enumerate(rg)
            (v.model.ibound_host[n] == 0 && !v.model.keephead[n]) && (h[i] = HDRY)
        end
    end
    return h
end
