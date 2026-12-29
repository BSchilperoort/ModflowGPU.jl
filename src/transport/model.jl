# One transport model on a device (T9.3): storage, advection, dispersion (T9.5), constant concentrations and the
# sources and sinks of the flow packages, in the flux form of PLAN.md section 3.8. Ports
# gwt.f90 (`gwt_ad`, `gwt_fc`, `gwt_cq`), gwt-mst.f90 (`mst_fc_sto`, `mst_cq_sto`; decay and sorption: mst.jl), tsp-adv.f90
# (`adv_fc`, `adv_cq`), tsp-ssm.f90 (`ssm_term`, `ssm_fc`, `ssm_cq`), tsp-fmi.f90 (`fmi_fc`,
# `fmi_cq`), gwt-cnc.f90 and gwt-src.f90.
#
# MF6 assembles for an active cell n, with the flows q_nm (positive into n) of the flow field:
#
#     Σ_m [q_nm·(w_n·c_n + w_m·c_m) + D_nm·(c_m − c_n)] + Σ_terms (hcof·c_n − rhs) = 0,     w_n + w_m = 1.
#
# The matrix here is the same. The residual is written with concentration differences, so that a
# uniform concentration in a balanced flow gives rounding of the flows only, not of q·c:
#
#     Σ_m (q_nm·w_m + D_nm)·(c_m − c_n) + c_n·Σ_m q_nm + Σ_terms rate_n(c),
#
# with Σ_m q_nm by compensated summation. With TVD and UTVD the residual, but not the matrix, also has
# the limited fluxes from the last iterate (`high_order_flux`). The node terms are storage, the sources of each flow
# package and FLOW_IMBALANCE_CORRECTION; storage is
#
#     rate = −V_new/Δt·(c − c_old) + (strgss + strgsy)·c_old,
#
# MF6's `V_old/Δt·c_old − V_new/Δt·c` with V_old = V_new + (strgss + strgsy)·Δt (`gwfsatold`).
#
# A new process is one more node term (`node_term`: sorption and decay (mst.jl), SRC, IST (ist.jl), energy storage)
# or, between cells, one more term in the loop over the connections of
# `transport_formulate_kernel!` and in `transport_flowja_kernel!`.

"""
    SsmPackage

The sources of one flow package `flows` in SSM6 (tsp-ssm.f90): row `iaux` of its auxiliary
variables holds the concentration (0: no SOURCES record, concentration zero), `mixed` for
AUXMIXED, or `spc` the concentrations of an SPC6 file (`mixed` with MIXED). `rate` is the mass
rate per record of the last `calc_flows!` (device).
"""
mutable struct SsmPackage
    const flows::PackageFlows
    const iaux::Int
    const mixed::Bool
    const spc::Union{Nothing, SpcInput}
    rate::AbstractVector
end

"""
    TransportModel

A transport model on a device in precision `T`; `initialize` makes one per GWT6 model.

- host: `spec`, `conn` (the grid, reduced as in the flow model), `kper`, `delt`, `messages`
  (the listing lines since the last output: the origin of the flows, dried and rewetted cells),
  `offdiag` (whether the off-diagonal entries of `sys.amat` are up to date) and `offdiag_id` (as in `GwfModel`),
  `dispersion_stale` (no coefficients in `dsp` yet), `dry` (the dry cells of `scheme.gdry`: UTVD in Float32);
- flows: `flow` (the producer: `GwfFlows`, `FmiFlows`, or `nothing` for zero flows) and its
  `field::FlowField`, brought up to date in `start_timestep!`;
- device: `csr`, `scsr` (the structure of the matrix: `csr`, or with XT3D also the neighbours of the neighbours), `sys`, `status` (IBOUND: 1 active, 0 dry, −1 constant concentration),
  `scheme` (`UpstreamScheme`, `CentralScheme`, `TvdScheme`, `UtvdScheme`, or `nothing` without ADV6), `dsp` (`Xt3dDispersion`,
  `Dispersion` with XT3D_OFF, or `nothing` without DSP6), `pore` (mobile
  pore volumes at full saturation), `reactions` (`MobileReactions`: decay and sorption, or `nothing`), `immobile` (an `ImmobileDomain` per IST6 package) and `exchange` (with all of them), the concentrations `c` and
  `cold` (at the start of the step), `res`, `δ`, and the mass rates of `calc_flows!`: `flowja`
  (`nja`, the residual on the diagonal), `storage` and `correction` (empty without
  FLOW_IMBALANCE_CORRECTION);
- `packages` (CNC6, then SRC6), `srctop` (a `HighestSaturated` or `nothing` per package) and
  `sources` (`SsmPackage` per flow package);
- `eqnsclfac`: MF6's scale of the flow terms, 1 for GWT (GWE: ρ·c_p of water);
- `remainder` (T9.22): the `Remainder` of `c` and `cold` in Float32, else `nothing`;
- `part`: with several models in the solution (T9.10) the place of this one in it (`SolutionPart`): `c`, `cold`, `res`, `δ` and `status.ibound` are then views
  into the vectors of the `TransportSolution`, whose matrix has the rows of this model, and `sys` is empty. `nothing` for a model alone.
"""
mutable struct TransportModel{T <: AbstractFloat, S <: AbstractTransportSpec, B <: Backend, C <: CsrStructure, L <: LinearSystem{T}, V <: AbstractVector{T}, W <: AbstractVector{T}} <: NumericalModel
    const spec::S
    const backend::B
    const conn::Connectivity
    const csr::C
    const scsr::C
    const sys::L
    const flow::Any
    const field::FlowField
    const status::CellStatus
    const scheme::Any
    const dsp::Any
    const pore::V
    const reactions::Any
    const immobile::Vector{ImmobileDomain}
    const exchange::ImmobileTerm{V}
    const packages::Vector{BoundaryPackage}
    const srctop::Vector{Union{Nothing, HighestSaturated}}
    const sources::Vector{SsmPackage}
    const c::W
    const cold::W
    const res::W
    const δ::W
    const flowja::V
    const storage::V
    const correction::V
    const eqnsclfac::Float64
    kper::Int
    delt::Float64
    offdiag::Bool
    offdiag_id::Int
    dispersion_stale::Bool
    const dry::Vector{Bool}
    const messages::Vector{String}
    part::Any
    const remainder::Any
end

"""
    TransportModel(backend, T, spec::GwtSpec; flow = nothing, simdir = "", conn, state = nothing)

`flow`: the model of the GWF6-GWT6 exchange (`GwfModel` or `ModelView`); without it the flows
are read from the files of FMI6 (relative to `simdir`), or are zero. For a model of a `TransportSolution`: `state`, the views `c`, `cold`, `res`, `δ` and
`ibound` into its vectors, and `lagged`, whether the matrix is without the other terms of XT3D (`Xt3dDispersion`).
"""
function TransportModel(backend::Backend, ::Type{T}, spec::GwtSpec; flow = nothing, simdir::AbstractString = "", conn::Connectivity = _transport_grid(spec, flow), state = nothing) where {T <: AbstractFloat}
    csr = CsrStructure(backend, conn)
    spdis = !isnothing(spec.dsp)  # only for dispersion
    producer = if !isnothing(flow)
        GwfFlows(flow; spdis, limit_dry = true)
    elseif !isnothing(spec.fmi) && !isempty(spec.fmi.files)
        FmiFlows(backend, T, spec.fmi, spec.dis, conn; simdir, spdis)
    end
    field = isnothing(producer) ? zero_flow_field(backend, T, conn; spdis) : producer.field
    check_ssm_packages(spec, field.packages)
    n = Int(conn.nodes)
    z(k = n) = KernelAbstractions.zeros(backend, T, k)
    length(spec.ic.strt) == conn.nodesuser || throw(ArgumentError("TransportModel: length(strt) = $(length(spec.ic.strt)), expected $(conn.nodesuser) user nodes"))
    volume = conn.area .* (conn.top .- conn.bot)
    strt = _device_copy(backend, T.(spec.ic.strt[conn.nodeuser]))
    c, cold, res, δ = isnothing(state) ? (strt, _device_copy(backend, Array(strt)), z(), z()) : (copyto!(state.c, strt), copyto!(state.cold, strt), state.res, state.δ)
    correct = !isnothing(spec.fmi) && spec.fmi.flow_imbalance_correction
    scheme = advection_scheme(backend, T, spec.adv, conn)
    scheme isa TvdScheme && T !== Float64 && producer isa FmiFlows && resize!(producer.flowja64, conn.nja)
    sources = isnothing(spec.ssm) ? SsmPackage[] : [_ssm_package(spec, pf, z(0), backend, T, conn) for pf in field.packages]
    packages = BoundaryPackage[BoundaryPackage(backend, T, b, conn, spec.dis) for b in spec.boundaries]
    # Pore volumes and bulk densities of the mobile domain: a part of the cell with IST6.
    mst = _mobile_spec(spec.mst, mobile_fraction(spec))
    dsp, scsr = _dispersion(backend, T, spec, mst.porosity, conn, csr, flow, producer, isnothing(state) ? nothing : state.lagged)
    return TransportModel(
        spec, backend, conn, csr, scsr, isnothing(state) ? LinearSystem(backend, T, scsr) : LinearSystem{T, typeof(z(0))}((z(0) for _ in 1:5)...), producer, field,
        CellStatus(backend, T, n; ibound = isnothing(state) ? nothing : state.ibound),
        scheme, dsp,
        _device_copy(backend, T.(volume .* mst.porosity[conn.nodeuser])), MobileReactions(backend, T, mst, conn),
        ImmobileDomain[ImmobileDomain(backend, T, i, conn) for i in spec.ist], ImmobileTerm((z(isempty(spec.ist) ? 0 : n) for _ in 1:3)...),
        packages, Union{Nothing, HighestSaturated}[p.spec.highest_saturated ? HighestSaturated(p) : nothing for p in packages], sources,
        c, cold, res, δ, z(conn.nja), z(), z(correct ? n : 0), 1.0, 0, 0.0, false, 0, true, zeros(Bool, n), [_flow_message(spec, flow, producer)], nothing,
        isnothing(state) ? Remainder(backend, T, n) : state.remainder,
    )
end

# The dispersion of a model and the structure of its matrix. With XT3D_RHS that is the grid, as in MF6; also on a straight row
# whose saturations do not change, where the other terms are zero, so that it keeps its direct solve (T9.18).
function _dispersion(backend, ::Type{T}, spec, porosity, conn, csr, flow, producer, straight::Union{Nothing, Bool}) where {T}
    isnothing(spec.dsp) && return nothing, csr
    spec.dsp.xt3d === :off && return Dispersion(backend, T, spec.dsp, porosity, conn), csr
    check_xt3d_dispersion(spec, isnothing(flow) ? nothing : _vspec(flow).dis)
    lagged = spec.dsp.xt3d === :rhs || (isnothing(straight) ? _constant_saturation(producer) && _is_straight(conn) : straight)
    dsp = Xt3dDispersion(backend, T, spec.dsp, porosity, conn; lagged)
    lagged && return dsp, csr
    ia, ja, isym, _ = _xt3d_structure(conn)
    dev(x) = _device_copy(backend, x)
    n = Int(conn.nodes)
    # Without `jas`, which nothing reads (4 bytes per entry).
    return dsp, CsrStructure(n, length(ja), dev(ia), dev(ja), dev(Int32[]), dev(isym), dev(ia[1:n]), dev(collect(Int32(1):Int32(n))))
end

# FlowModelInterface.f90 `fmi_df`.
_flow_message(spec, flow, producer) = !isnothing(flow) ? "  FLOWS PROVIDED BY A GWF MODEL IN THIS SIMULATION" :
    isnothing(producer) ? "  FLOWS ARE ASSUMED TO BE ZERO." : "  FLOWS READ FROM " * join((last(f) for f in spec.fmi.files), ", ")

function _ssm_package(spec::AbstractTransportSpec, pf::PackageFlows, rate, backend, ::Type{T}, conn) where {T}
    k = findfirst(s -> s.package == pf.name, spec.ssm.sources)
    isnothing(k) && return SsmPackage(pf, 0, false, nothing, rate)
    s = spec.ssm.sources[k]
    mixed = s.srctype in (:auxmixed, :spc6mixed)
    isnothing(s.spc) || return SsmPackage(pf, 1, mixed, SpcInput(backend, T, s.spc, spec.dis, conn), rate)
    return SsmPackage(pf, findfirst(==(s.auxname), pf.auxnames), mixed, nothing, rate)
end

# The grid of the transport model. MF6 compares only the cell counts and IDOMAIN with the flow model
# (`_check_flow_transport`) and takes the lengths, areas and elevations from the transport model's own
# grid. The flow model's `Connectivity` is shared when the two are the same, which they nearly always are.
_transport_grid(spec::AbstractTransportSpec, ::Nothing) = build_connectivity(spec.dis)
function _transport_grid(spec::AbstractTransportSpec, flow)
    conn, dis = _vconn(flow), _vspec(flow).dis
    _same_geometry(dis, spec.dis) && return conn
    own = build_connectivity(spec.dis)
    # MF6 reads the flows by position in JA: it also runs with other connections, if there are as many of them.
    # With another number it reads past the end of the flows.
    length(own.ja) == length(conn.ja) || throw(MF6InputError(spec.dis.file, 0, "the grid of GWT model '$(spec.name)' has another number of connections than that of GWF model '$(_vspec(flow).name)'."))
    return own
end

_same_geometry(a::AbstractDisSpec, b::AbstractDisSpec) = false
function _same_geometry(a::D, b::D) where {D <: AbstractDisSpec}
    skip = (:file, :grb_file, :nogrb, :length_units, :xorigin, :yorigin, :angrot, :spherical)
    # A spherical grid (T7.2) comes with the flow model.
    return all(f -> f in skip || isequal(getfield(a, f), getfield(b, f)), fieldnames(D))
end

Base.eltype(::TransportModel{T}) where {T} = T
KernelAbstractions.get_backend(m::TransportModel) = m.backend
Base.show(io::IO, m::TransportModel{T}) where {T} = print(io, "TransportModel{", T, "}(\"", m.spec.name, "\", ", m.conn.nodes, " cells)")

# The view functions of `GwfModel`. A model of a `TransportSolution` has its own packages and vectors, and is its own view.
_vspec(m::TransportModel) = m.spec
_vconn(m::TransportModel) = m.conn
_vrange(m::TransportModel) = 1:Int(m.conn.nodes)
_voffset(::TransportModel) = 0
_vpackages(m::TransportModel) = eachindex(m.packages)
_vmodel(m::TransportModel) = m
_vname(m::TransportModel) = m.spec.name
_in_solution(m::TransportModel) = !isnothing(m.part)
_vsolution(m::TransportModel) = m.part.solution
_vindex(m::TransportModel) = m.part.index
_solution_range(m::TransportModel) = isnothing(m.part) ? _vrange(m) : m.part.offset .+ _vrange(m)
model_views(m::TransportModel) = Any[m]

"""
    dependent_values(m) -> Vector{Float64}

What MF6 holds in `x` per reduced node, on the host in Float64: the heads of a flow model
(`absolute_heads`), the concentrations of a transport model (`HDRY` in dry cells).
"""
dependent_values(m::Union{GwfModel, ModelView}) = absolute_heads(m)
function dependent_values(m::TransportModel{T}) where {T}
    dry = DHDRY(T)
    return Float64[x == dry ? HDRY : x for x in _host_state(m.c, m.remainder)]
end

# ---------------------------------------------------------------------------------------
# Periods and time steps
# ---------------------------------------------------------------------------------------

"""
    apply_period!(m::TransportModel, kper; window = nothing) -> m

Start stress period `kper` (`gwt_rp`): the period data of the SPC6 files (`ssm_rp`) and of the CNC
and SRC packages, and the IBOUND of the CNC cells (`cnc_rp`).
"""
function apply_period!(m::TransportModel, kper::Integer; window::Union{Nothing, NTuple{2, Float64}} = nothing)
    var = Symbol(dependent_name(m.spec))
    for s in m.sources
        isnothing(s.spc) && continue
        # `spc_rp` runs before `fmi_ad`: with FMI6 files NBOUND is that of the last time step. The
        # loader checks the packages of a flow model in memory (`_check_spc_flow`).
        spc_rp!(s.spc, var, kper) && !_ts_active(s.spc) && _check_spc_files(m, s)
        isnothing(window) || spc_ad!(s.spc, var, window)
    end
    for pkg in m.packages
        # Concentrations have no reference value: the third argument is not used.
        _apply_period!(pkg, kper, m.conn.bot, nothing, window)
    end
    if any(p -> p isa ConstantPackage, m.packages)
        # In every period, as `cnc_rp`: `set_active_status!` may have made such a cell active.
        old = Array(m.status.ibound)
        ibound = boundary_ibound(m.conn, m.packages, old)
        if ibound != old
            copyto!(m.status.ibound, ibound)
            m.offdiag = false
        end
    end
    m.kper = kper
    return m
end

function advance_time_series!(m::TransportModel, window::NTuple{2, Float64})
    foreach(s -> isnothing(s.spc) || spc_ad!(s.spc, Symbol(dependent_name(m.spec)), window), m.sources)
    foreach(pkg -> advance_time_series!(pkg, window, m.conn.bot), m.packages)
    return m
end

# `check_flow_package` with the records read from FMI6 files.
function _check_spc_files(m::TransportModel, s::SsmPackage)
    m.flow isa FmiFlows && check_spc_flow(s.spc.spec, length(s.spc.values), s.flows.name, s.flows.nbound, s.flows.text)
    return nothing
end

@kernel function advance_concentration_kernel!(c, cold, @Const(ibound), retry::Bool)
    n = @index(Global)
    @inbounds if retry
        c[n] = cold[n]
    else
        cold[n] = ibound[n] == Int32(0) ? zero(eltype(c)) : c[n]
    end
end

"""
    start_timestep!(m::TransportModel, step::TimeStep, last::Bool; retry = false) -> m

Start time step `step` (`gwt_ad`): the concentrations become the old ones (0 in a dry cell; in
a `retry` of a failed ATS step the old ones are taken again, so a cell that dried in the failed
try then has 0 and does not rewet), the flows of the step (`fmi_ad`: `update_flow!`,
`set_active_status!`), the concentrations of SPC6 per flow record (`ssm_ad`), the cells of the sources
with HIGHEST_SATURATED (`src_cf`), the constant concentrations (`cnc_ad`) and the immobile domains (`ist_ad`). `last`: the last step of the
simulation.
"""
function start_timestep!(m::TransportModel, step::TimeStep, last::Bool; retry::Bool = false)
    m.delt = step.delt
    _restart_reactions!(m.reactions)
    advance_immobile!(m; retry)
    advance_concentration_kernel!(m.backend, _WG)(m.c, m.cold, m.status.ibound, retry; ndrange = Int(m.conn.nodes))
    start_remainder!(m.remainder, m.status.ibound; retry)
    isnothing(m.flow) || update_flow!(m.flow, step, last)
    changed = set_active_status!(m.status, m.c, m.field, m.csr.ia, m.csr.ja)
    changed && _status_messages!(m)
    check_isotherm(m)
    # MF6 computes the coefficients in every step; they are the same while the flows are.
    (changed || (m.field.updated && !isnothing(m.flow))) && (m.offdiag = false)
    # `dsp_ad`. Without a flow model the field never changes: once.
    if !isnothing(m.dsp) && (m.dispersion_stale || (m.field.updated && !isnothing(m.flow)))
        _dispersion_coefficients!(m, m.dsp)
        m.dispersion_stale = false
    end
    for s in m.sources
        isnothing(s.spc) && continue
        _ts_active(s.spc) && _check_spc_files(m, s)
        spc_copy_arrays!(s.spc, Symbol(dependent_name(m.spec)))
        spc_sync!(s.spc, s.flows, s.mixed)
    end
    for (pkg, st) in zip(m.packages, m.srctop)
        if pkg isa ConstantPackage
            apply_chd_heads!(m.c, pkg)
            apply_chd_heads!(m.cold, pkg)
        elseif !isnothing(st) && (st.iblock != pkg.iblock || !_constant_saturation(m.flow))
            move_to_highest_saturated!(st, pkg, m.field.sat)
        end
    end
    start_immobile!(m)
    return m
end

_dispersion_coefficients!(m::TransportModel, dsp) = dispersion_coefficients!(dsp, m.field, m.csr)
_dispersion_coefficients!(m::TransportModel, dsp::Xt3dDispersion) = dispersion_coefficients!(dsp, m.field, m.csr; mask = _connection_mask(m))

# Whether the saturations never change: no flow, or a flow model without convertible cells.
_constant_saturation(::Nothing) = true
_constant_saturation(::FmiFlows) = false
_constant_saturation(p::GwfFlows) = isnothing(_vmodel(p.m).npf.cv)

# The messages of `set_active_status`: the cells dried, then those rewetted.
function _status_messages!(m::TransportModel)
    event = Array(m.status.event)
    c = Array(m.c)
    grid = grid_dims(m.spec.dis)
    cell(n) = _shape_string(cellid(grid, m.conn.nodeuser[n]))
    # G13.5: a number without exponent has four blanks in the place of it.
    function g(x)
        s = obs_format(Float64(x), 5; lead0 = true)
        return occursin('E', s) ? lpad(s, 13) : lpad(s, 9) * "    "
    end
    var = dependent_name(m.spec)
    for n in findall(==(CELL_DRIED), event)
        push!(m.messages, " WARNING: DRY CELL ENCOUNTERED AT $(cell(n)); RESET AS INACTIVE WITH DRY $var=$(g(HDRY))")
    end
    for n in findall(==(CELL_REWET), event)
        push!(m.messages, " DRY CELL REACTIVATED AT$(cell(n))WITH STARTING$var=$(g(c[n]))")
    end
    return nothing
end

"MF6's `depvartype` of a model: the OC record type and the text of the output file."
dependent_name(::GwfSpec) = "HEAD"
dependent_name(::GwtSpec) = "CONCENTRATION"

"""
    courant_timestep(red::Reducer, m::TransportModel) -> Float64

The largest stable time step of ATS_PERCEL (`adv_dt`), from the flows and saturations of the
last step: the smallest over the cells of `ATS_PERCEL` times the saturated pore volume over the
flow through the cell; `Inf` without ATS_PERCEL or flow. As in MF6 the flows over GWT-GWT exchanges, and others that an interface model
computes, do not count.
"""
function courant_timestep(red::Reducer, m::TransportModel)
    (isnothing(m.spec.adv) || isnan(m.spec.adv.ats_percel)) && return Inf
    f = m.field
    x = _mapreduce!(
        red, m.backend, _courant_term, (_MaxAbsOp(), _SumOp(), _SumOp(), _SumOp()), Int(m.conn.nodes), m.csr.ia, m.csr.ja, f.flowja, f.sat, m.pore,
        m.status.ibound, _connection_mask(m),
    )[1]
    return m.spec.adv.ats_percel / x
end

# ---------------------------------------------------------------------------------------
# Terms of a cell
# ---------------------------------------------------------------------------------------

"""
    node_term(term, n, c, cold) -> (hcof, rate, size)

The contribution of `term` to the equation of active cell `n`, linear in its concentration
`c`: MF6's `hcof` for the diagonal, the mass rate into the cell `rate = hcof·c − rhs`, computed
without cancellation, and the size of its parts (for the scale of the residual). Device-safe.
"""
function node_term end

"How fast the rate of a term rises with the old concentration of the cell, for the `Remainder` of the concentrations (T9.22)."
@inline _old_slope(term, n, cold) = zero(cold)

@inline _add_old_remainder(s, r, terms, n, cold, ::Nothing) = (s, r)
@inline _add_old_remainder(s, r, ::Tuple{}, n, cold, ::Remainder) = (s, r)
@inline function _add_old_remainder(s, r, terms::Tuple, n, cold, x::Remainder)
    s, r = _sum_add(s, r, -_old_slope(terms[1], n, cold) * @inbounds(x.lowold[n]))
    return _add_old_remainder(s, r, Base.tail(terms), n, cold, x)
end

# The size of `a·(x − y)` for the tolerance of a row. In Float32 (T9.22) that of the difference: the concentrations have their `Remainder`, so their rounding does not count.
@inline _pair_size(a, x, y) = a * (abs(x) + abs(y))
@inline _pair_size(a::Float32, x::Float32, y::Float32) = abs(a * (x - y))

"Storage in the mobile domain (`mst_fc_sto`, `mst_cq_sto`); `rdelt` is `1/Δt`."
struct StorageTerm{V, VS, T}
    pore::V
    sat::V
    strgss::VS
    strgsy::VS
    rdelt::T
end
Adapt.@adapt_structure StorageTerm

@inline function node_term(t::StorageTerm, n, c, cold)
    v = @inbounds t.pore[n] * t.sat[n] * t.rdelt
    q = _or_zero(t.strgss, n) + _or_zero(t.strgsy, n)
    return -v, -v * (c - cold) + q * cold, _pair_size(v, c, cold) + abs(q * cold)
end
@inline _old_slope(t::StorageTerm, n, cold) = @inbounds t.pore[n] * t.sat[n] * t.rdelt + _or_zero(t.strgss, n) + _or_zero(t.strgsy, n)

"FLOW_IMBALANCE_CORRECTION (`fmi_fc`)."
struct CorrectionTerm{V, VI, T}
    flowja::V
    ia::VI
    eqnsclfac::T
end
Adapt.@adapt_structure CorrectionTerm

@inline function node_term(t::CorrectionTerm, n, c, cold)
    h = flow_imbalance(t.flowja, t.ia, n, t.eqnsclfac)
    return h, h * c, abs(h * c)
end

"The records of one flow package in SSM6 (`ssm_term`)."
struct SourceTerm{V, M, VP, VI, T}
    q::V
    aux::M
    nodeptr::VP  # a view for a flow model with others in its solution
    noderec::VI
    iaux::Int32
    mixed::Bool
    eqnsclfac::T
end
Adapt.@adapt_structure SourceTerm

"""
    source_record(t::SourceTerm, i, c) -> (hcof, rate, csource)

`ssm_term` for record `i` in an active cell of concentration `c`: a source brings its
concentration, a sink takes `c`, or nothing where `c` is negative. With AUXMIXED a sink whose
auxiliary concentration is below `c` takes no mass: MF6 6.8.2 computes both its `hcof` and its
`rhs` as zero. `csource` is the concentration MF6 prints.
"""
@inline function source_record(t::SourceTerm, i, c)
    z = zero(c)
    @inbounds begin
        q = t.q[i]
        cs = t.iaux > Int32(0) ? t.aux[t.iaux, i] : z
    end
    q > z && return z, q * cs * t.eqnsclfac, cs
    q == z && !t.mixed && return z, z, cs
    if t.mixed
        (q == z || cs < c) && return z, z, cs
    elseif c < z
        return z, z, c
    end
    h = q * t.eqnsclfac
    return h, h * c, c
end

@inline function node_term(t::SourceTerm, n, c, cold)
    h, r, s = zero(c), zero(c), zero(c)
    @inbounds for k in t.nodeptr[n]:(t.nodeptr[n + 1] - Int32(1))
        hi, ri, _ = source_record(t, t.noderec[k], c)
        h += hi
        r += ri
        s += abs(ri)
    end
    return h, r, s
end

function _source_term(m::TransportModel{T}, s::SsmPackage) where {T}
    f = s.flows
    aux = isnothing(s.spc) ? f.aux : s.spc.conc
    return SourceTerm(f.q, aux, f.nodeptr, f.noderec, Int32(s.iaux), s.mixed, T(m.eqnsclfac))
end

"The records of one SRC6 package (`src_cf`, `src_fc`)."
struct LoadTerm{M, VI}
    bound::M
    nodeptr::VI
    noderec::VI
end
Adapt.@adapt_structure LoadTerm

@inline function node_term(t::LoadTerm, n, c, cold)
    r, s = zero(c), zero(c)
    @inbounds for k in t.nodeptr[n]:(t.nodeptr[n + 1] - Int32(1))
        q = t.bound[1, t.noderec[k]]
        r += q
        s += abs(q)
    end
    return zero(c), r, s
end

_storage_term(m::TransportModel{T}) where {T} = StorageTerm(m.pore, m.field.sat, m.field.strgss, m.field.strgsy, T(1.0 / m.delt))

# The terms of `gwt_fc` that depend on the cell alone.
function _node_terms(m::TransportModel{T}, iteration::Integer) where {T}
    correction = isempty(m.correction) ? () : (CorrectionTerm(m.field.flowja, m.csr.ia, T(m.eqnsclfac)),)
    loads = (LoadTerm(p.bound, p.nodeptr, p.noderec) for p in m.packages if boundary_kind(p) === :SRC && p.nbound > 0)
    return (_storage_term(m), map(first, _reaction_terms(m.reactions, m, iteration))..., correction..., (_source_term(m, s) for s in m.sources if s.flows.nbound > 0)..., loads..., _immobile_terms(m)...)
end

# T9.22: where the rate of a term is `hcof·(c − ref) + w`: `(ref, w)`, else `nothing`.
@inline _linear_rate(term, n, c, cold) = nothing
@inline _linear_rate(t::StorageTerm, n, c, cold) = (cold, (_or_zero(t.strgss, n) + _or_zero(t.strgsy, n)) * cold)
@inline _linear_rate(::CorrectionTerm, n, c, cold) = (zero(c), zero(c))
@inline function _linear_rate(t::SourceTerm, n, c, cold)
    w = zero(c)
    @inbounds for k in t.nodeptr[n]:(t.nodeptr[n + 1] - Int32(1))
        h, r, _ = source_record(t, t.noderec[k], c)
        h == zero(h) && (w += r)
    end
    return zero(c), w
end

# What the rounding of `rate` left of `h·(c − ref) + w`, in Float32. Without it the outer iterations go on with the rounding of a large term that depends on the last digit of the concentration.
@inline _rate_rounding(h, rate, c, linear) = zero(c)
@inline function _rate_rounding(h::Float32, rate::Float32, c::Float32, linear::Tuple)
    ref, w = linear
    d, e = _two_sum(c, -ref)
    p = h * d
    q, g = _two_sum(p, w)
    return (q - rate) + (g + fma(h, d, -p) + h * e)
end

@inline _add_node_terms(::Tuple{}, n, c, cold, d, s, r, sc) = (d, s, r, sc)
@inline function _add_node_terms(terms::Tuple, n, c, cold, d, s, r, sc)
    h, rate, size = node_term(terms[1], n, c, cold)
    s, r = _sum_add(s, r, -rate)
    c isa Float32 && (r -= _rate_rounding(h, rate, c, _linear_rate(terms[1], n, c, cold)))
    return _add_node_terms(Base.tail(terms), n, c, cold, d + h, s, r, sc + size)
end

# ---------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------

"""
    MatrixRows

Where a model of a `TransportSolution` is in the matrix, for the kernels: `own`, the entry before that of its first neighbour per cell (`_entry`), and `off`, the number of its
first column less one; `mask`, the connections it computes (`_computes`); `start`, the sums of the rows with those of the interface models (`_row_start`).
A model alone in its solution has `nothing`, 0, `nothing`, `nothing`.
"""
struct MatrixRows{O, M, S}
    own::O
    off::Int32
    mask::M
    start::S
end
Adapt.@adapt_structure MatrixRows

# The sums of a row: the residual (`s + r`, compensated), its scale, the diagonal, and the flow into the cell (`qs + qr`).
@inline _zero_sums(::Type{T}) where {T} = (zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))

"What the interface models add to the rows of a model: `values` `(6, k)`, the sums of `_zero_sums` for the cells with `index` k > 0."
struct RowStart{VI, M}
    index::VI
    values::M
end
Adapt.@adapt_structure RowStart

@inline _row_start(::Nothing, n, ::Type{T}) where {T} = _zero_sums(T)
@inline function _row_start(x::RowStart, n, ::Type{T}) where {T}
    @inbounds k = x.index[n]
    k == Int32(0) && return _zero_sums(T)
    v = x.values
    return @inbounds (v[1, k], v[2, k], v[3, k], v[4, k], v[5, k], v[6, k])
end

# Adds `a·(x − y)`, in Float32 with its rounding error (T9.22): with the CENTRAL scheme the terms of a cell can be 1e6 times what its concentration
# changes, and the outer iterations then go on with the rounding of the terms.
@inline _add_product(s, r, a, x, y) = _sum_add(s, r, a * (x - y))
@inline function _add_product(s::Float32, r::Float32, a::Float32, x::Float32, y::Float32)
    d, e = _two_sum(x, -y)
    p = a * d
    s, r = _sum_add(s, r, p)
    return s, r + (fma(a, d, -p) + a * e)
end

# Advection (`adv_fc`) and dispersion (`dsp_fc`) of the active cell `n`, added to `sums`; with `offdiag` the entries of the matrix.
@inline function _add_connections!(amat, sums, ia, ja, jas, flowja, scheme, disp, c, ibound, eqnsclfac, symmetric::Bool, offdiag::Bool, own, mask, n, remainder)
    T = eltype(amat)
    s, r, sc, d, qs, qr = sums
    @inbounds begin
        id = ia[n]
        i2 = ia[n + 1] - Int32(1)
        cn = c[n]
        for ii in (id + Int32(1)):i2
            _computes(mask, ii) || continue
            m = ja[ii]
            a = zero(T)
            if ibound[m] != Int32(0) && scheme !== nothing
                q = flowja[ii] * eqnsclfac
                a = q * face_weight(scheme, jas, n, m, ii, q)
                d += q - a
                s, r = _add_product(s, r, -a, c[m], cn)
                qs, qr = _sum_add(qs, qr, q)
                sc += T === Float32 ? _pair_size(a, c[m], cn) : abs(a * c[m]) + abs((q - a) * cn)
                s, r, sc = _add_high_order(scheme, s, r, sc, jas, n, m, ii, q, _summed(c, remainder))
            end
            if disp !== nothing
                # `dsp_fc`: `disp` is 0 for cells without water; IBOUND of `m` does not matter.
                if disp isa AbstractVector
                    g = disp[jas[ii]]
                    a += g
                    d -= g
                end
                q, e, size = _dispersion_sums(disp, jas, n, m, ii, c)
                if T === Float32
                    s, r = _sum_add(s, r, -q)
                    r -= e
                else
                    s, r = _sum_add(s, r, -(q + e))
                end
                sc += size
            end
            # `sln_ls` with a symmetric solver: the columns of constant cells.
            offdiag && (amat[_entry(own, n, id, ii)] = symmetric && ibound[m] <= Int32(0) ? zero(T) : a)
        end
        d = _dispersion_diagonal(disp, d, n)
    end
    return s, r, sc, d, qs, qr
end

@kernel function transport_formulate_kernel!(
        amat, diag, res, scale, @Const(sia), @Const(ia), @Const(ja), @Const(jas), @Const(flowja), scheme, disp, @Const(c), @Const(cold), @Const(ibound),
        terms, eqnsclfac, symmetric::Bool, offdiag::Bool, tiny, rows, remainder,
    )
    n = @index(Global)
    T = eltype(amat)
    @inbounds begin
        sid = sia[n]
        s, r, sc = zero(T), zero(T), zero(T)
        if ibound[n] > Int32(0)
            cn = c[n]
            s, r, sc, d, qs, qr = _add_connections!(
                amat, _row_start(rows.start, n, T), ia, ja, jas, flowja, scheme, disp, c, ibound, eqnsclfac, symmetric, offdiag, rows.own, rows.mask, n, remainder,
            )
            s, r = _add_product(s, r, -(qs + qr), cn, zero(T))
            T === Float32 && (sc += abs(cn * (qs + qr)))
            s, r = _add_old_remainder(s, r, terms, n, cold[n], remainder)
            if remainder === nothing
                d, s, r, sc = _add_node_terms(terms, n, cn, cold[n], d, s, r, sc)
            else
                # The entries of a row add up to the flow into the cell and what the terms have (`FluxMatrix`).
                h, s, r, sc = _add_node_terms(terms, n, cn, cold[n], zero(T), s, r, sc)
                d += h
                remainder.rowsum[n] = abs(d) < tiny ? -one(T) : (qs + qr) + h
            end
            abs(d) < tiny && (d = -one(T))
            amat[sid] = d
            diag[n] = d
        else
            amat[sid] = one(T)
            diag[n] = one(T)
            remainder === nothing || (remainder.rowsum[n] = one(T))
            if offdiag
                id = ia[n]
                for ii in (id + Int32(1)):(ia[n + 1] - Int32(1))
                    amat[_entry(rows.own, n, id, ii)] = zero(T)
                end
            end
        end
        res[n] = s + r
        scale === nothing || (scale[n] = sc)
    end
end

# The matrix of the solution, its diagonal and the rows of the model.
_matrix(m::TransportModel) = _matrix(m, m.part)
_matrix(m::TransportModel, ::Nothing) = (m.sys.amat, m.sys.diag, m.scsr.ia, m.scsr.ja, MatrixRows(nothing, Int32(0), nothing, nothing))
_connection_mask(m::TransportModel) = isnothing(m.part) ? nothing : m.part.rows.mask

"""
    formulate!(m::TransportModel; symmetric = false, scale = nothing) -> m

The matrix of `gwt_fc` and `sln_ls` in `m.sys` and the residual `m.res = b − A·c` of the current
concentrations in flux form (header of this file), in one kernel. `scale` gets per cell the sum
of the magnitudes `|a_nm·c_m|` and of the parts of the terms: `eps(T)` times it bounds the
effect of rounding the concentrations. The off-diagonal entries are written only when the flows
or IBOUND changed. With zero-order decay each call is an outer iteration: it limits the rates once more, from those of the call before
(`zero_order_decay`).
"""
function formulate!(m::TransportModel{T}; symmetric::Bool = false, terms::Bool = false, scale = nothing, jac::Bool = false) where {T}
    offdiag = !m.offdiag
    offdiag && (m.offdiag_id = Threads.atomic_add!(_OFFDIAG_IDS, 1) + 1)
    csr = m.csr
    # What a limiter takes from the flows and IBOUND changes when the off-diagonal entries do.
    offdiag && _update_scheme!(m, m.scheme)
    set_field!(m.scheme, csr, m.c, m.remainder)
    amat, diag, sia, sja, rows = _matrix(m)
    # The off-diagonal entries of XT3D have a structure and a kernel of their own.
    xt3d = m.dsp isa Xt3dDispersion
    xt3d && offdiag && xt3d_matrix_kernel!(m.backend, _WG)(
        amat, sia, sja, csr.jas, m.field.flowja, m.scheme, _coef(m.dsp, csr), m.status.ibound, T(m.eqnsclfac), m.dsp.lagged, rows.own, rows.off, rows.mask;
        ndrange = Int(csr.nodes),
    )
    transport_formulate_kernel!(m.backend, _WG)(
        amat, diag, m.res, scale, sia, csr.ia, csr.ja, csr.jas, m.field.flowja, m.scheme, _coef(m.dsp, csr), m.c, m.cold, m.status.ibound,
        _node_terms(m, _next_iteration!(m.reactions)), T(m.eqnsclfac), symmetric, offdiag && !xt3d, T(1.0e-15), rows, m.remainder; ndrange = Int(csr.nodes),
    )
    isnothing(m.part) && _add_remainder!(m, symmetric)
    m.offdiag = true
    return m
end

# The residual with the `Remainder` of the concentrations.
_add_remainder!(m, symmetric::Bool) = _add_remainder!(m, symmetric, m.remainder)
_add_remainder!(m, symmetric::Bool, ::Nothing) = nothing
function _add_remainder!(m, symmetric::Bool, x::Remainder)
    # A symmetric matrix is without the entries of cells with a constant concentration.
    symmetric && _map!(m.backend, _sum_row, length(x.rowsum), x.rowsum, m.sys.amat, m.scsr.ia)
    remainder_residual!(m.res, x, m.sys.amat, m.scsr, _ibound(m), nothing)
    return nothing
end
@inline function _sum_row(n, rowsum, amat, ia)
    s = c = zero(eltype(rowsum))
    @inbounds for ii in ia[n]:(ia[n + 1] - Int32(1))
        s, c = _sum_add(s, c, amat[ii])
    end
    @inbounds rowsum[n] = s + c
    return nothing
end

_update_scheme!(m::TransportModel{T}, scheme) where {T} = nothing

# With flows from files the second upstream cell of TVD follows their Float64 values also in Float32, on the host: in a uniform
# flow the inflows of a cell differ by 1e-10 or less, and which one is larger makes a difference of 0.1 in the concentrations.
function _update_scheme!(m::TransportModel{T}, s::TvdScheme) where {T}
    p, conn = m.flow, m.conn
    if !(p isa FmiFlows) || isempty(p.flowja64)
        second_upstream!(s, m.csr, m.field.flowja, m.status.ibound)
    else
        host = TvdScheme(conn.cl1 .+ conn.cl2, zeros(Int32, conn.nodes), zeros(conn.nodes))
        second_upstream!(host, conn, p.flowja64, Array(m.status.ibound))
        copyto!(s.up, host.up)
        copyto!(s.uplen, T.(host.uplen))
    end
    return nothing
end

# UTVD in Float32: the part of the dry cells in the gradients, when other cells are dry.
_update_scheme!(m::TransportModel{Float64}, s::UtvdScheme{V}) where {V} = nothing
_update_scheme!(m::TransportModel{T}, s::UtvdScheme) where {T} = _update_dry!(s, m.conn, m.c, m.dry)
function _update_dry!(s::UtvdScheme, conn::Connectivity, c, last::Vector{Bool})
    T = eltype(c)
    dry = Array(c) .== DHDRY(T)
    dry == last && return nothing
    copyto!(last, dry)
    copyto!(s.gdry, T.(dry_gradients!(zeros(size(s.gdry)), conn, connection_vectors(conn), last)))
    return nothing
end

# What the outer iterations (src/solver/picard.jl) ask of a model: this one has no Newton
# formulation and no wetting (the flow model dries and wets the cells), and its row sums for the
# Float32 floor of INNER_RCLOSE follow the concentrations.
_matrix_csr(m::TransportModel) = m.scsr
_matrix_colors(m::TransportModel) = m.scsr === m.csr ? grid_colors(m.conn, m.spec.dis) : greedy_colors(Array(m.scsr.ia), Array(m.scsr.ja))
auto_preconditioner(m::TransportModel) = m.scsr === m.csr && !isnothing(chain_order(m.conn.ia, m.conn.ja)) ? :tridiagonal : :auto
takeover(::TransportModel, first::Symbol, kind::Symbol) = _transport_takeover(first, kind)
timestep_start(::TransportModel, ::PicardSolver) = nothing

# The concentrations after `start_timestep!`: the old ones, and those of the cells that dried or rewetted in it.
@inline function _restart_concentration(n, c, cold, status, event, cwet)
    @inbounds status[n] == Int32(0) || (c[n] = event[n] == CELL_REWET ? cwet[n] : cold[n])
    return nothing
end
function restart_timestep!(m::TransportModel, ::PicardSolver, start)
    _restart_reactions!(m.reactions)
    _map!(m.backend, _restart_concentration, length(m.c), m.c, m.cold, m.status.ibound, m.status.event, m.status.cwet)
    start_remainder!(m.remainder, m.status.ibound; retry = true)
    # A cell can rewet in the step in which it gets a constant concentration.
    for pkg in m.packages
        pkg isa ConstantPackage && apply_chd_heads!(m.c, pkg)
    end
    return m
end
_dependent(m::TransportModel) = m.c
_remainder(m::TransportModel) = m.remainder
# With backtracking MF6 formulates once more for the solve (`sln_buildsystem` in `sln_calc_fc` after `sln_backtracking`), which limits
# the zero-order decay rates again. In the first outer iteration that changes nothing.
function _backtracking!(state::OuterState, ps::PicardSolver, m::TransportModel, it::Integer, scale)
    invoke(_backtracking!, Tuple{OuterState, PicardSolver, NumericalModel, Integer, Any}, state, ps, m, it, scale)
    it > 1 && _limits_decay(m.reactions) && formulate!(m; symmetric = ps.settings.symmetric, scale)
    return nothing
end
_ibound(m::TransportModel) = m.status.ibound
_newton(::TransportModel) = false
_drains(::TransportModel) = false
_newton_ur(::TransportModel) = false
_wets(::TransportModel) = false
_scale_changes(::TransportModel) = true
_limits_flux(m::TransportModel) = m.scheme isa Union{TvdScheme, UtvdScheme}
# The immobile domains (T9.9) do not: they are linear in this solve, whatever their isotherm and decay (src/transport/ist.jl).
_lags(m::TransportModel) = _limits_flux(m) || _nonlinear(m.reactions) || m.dsp isa Xt3dDispersion && m.spec.dsp.xt3d === :rhs
_formulation_state(m::TransportModel) = isnothing(m.reactions) ? () : (m.reactions.last, m.reactions.last_sorbed)
_closure_scale(m::TransportModel) = any(d -> d.sensitive, m.immobile) ? SENSITIVE_CLOSURE.scale : 1.0
_wide_matrix(m::TransportModel{T}) where {T} = T === Float64 && m.scsr !== m.csr
_dxmax_function(::TransportModel) = _dxmax_wet_term
ptc_period(::TransportModel) = false

# ---------------------------------------------------------------------------------------
# Flows and budget
# ---------------------------------------------------------------------------------------

_coef(::Nothing, csr) = nothing
_coef(d::Dispersion, csr) = d.coef

# The mass flow into `n` from `m` over entry `ii` (`adv_cq`, `dsp_cq`). `active`: advection between the cells.
@inline function _connection_flux(jas, flowja, scheme, disp, c, eqnsclfac, n, m, ii, active::Bool = true, remainder = nothing)
    f = zero(eltype(c))
    @inbounds if scheme !== nothing && active
        q = flowja[ii] * eqnsclfac
        w = face_weight(scheme, jas, n, m, ii, q)
        f = _plus_high_order(q * (one(q) - w) * c[n] + q * w * c[m], scheme, jas, n, m, ii, q, _summed(c, remainder))
    end
    if disp !== nothing
        f += first(dispersion_flux(disp, jas, n, m, ii, c))
    end
    return f + _low_flux(remainder, jas, flowja, scheme, disp, eqnsclfac, n, m, ii, active)
end
# The same for the remainders of the concentrations, without the limiters (they have them already).
@inline _low_flux(::Nothing, jas, flowja, scheme, disp, eqnsclfac, n, m, ii, active) = false
@inline function _low_flux(x::Remainder, jas, flowja, scheme, disp, eqnsclfac, n, m, ii, active)
    f = zero(eltype(x.low))
    @inbounds if scheme !== nothing && active
        q = flowja[ii] * eqnsclfac
        w = face_weight(scheme, jas, n, m, ii, q)
        f = q * (one(q) - w) * x.low[n] + q * w * x.low[m]
    end
    return disp === nothing ? f : f + first(dispersion_flux(disp, jas, n, m, ii, x.low))
end

@kernel function transport_flowja_kernel!(out, @Const(ia), @Const(ja), @Const(jas), @Const(irow), @Const(flowja), scheme, disp, @Const(c), @Const(ibound), eqnsclfac, remainder)
    ii = @index(Global)
    T = eltype(out)
    @inbounds begin
        n = irow[ii]
        m = ja[ii]
        active = ibound[n] != Int32(0) && ibound[m] != Int32(0)
        out[ii] = ii == ia[n] ? zero(T) : _connection_flux(jas, flowja, scheme, disp, c, eqnsclfac, n, m, ii, active, remainder)
    end
end

@kernel function node_rate_kernel!(rate, flowja, @Const(ia), term, @Const(c), @Const(cold), @Const(ibound), remainder)
    n = @index(Global)
    @inbounds begin
        r = zero(eltype(rate))
        if ibound[n] > Int32(0)
            h, r, _ = node_term(term, n, c[n], cold[n])
            remainder === nothing || (r += h * remainder.low[n] + _old_slope(term, n, cold[n]) * remainder.lowold[n])
        end
        rate[n] = r
        flowja[ia[n]] += r
    end
end

@kernel function source_rate_kernel!(rate, term, @Const(nodelist), @Const(c), @Const(ibound), remainder)
    i = @index(Global)
    @inbounds begin
        n = nodelist[i]
        r = zero(eltype(rate))
        if n > Int32(0) && ibound[n] > Int32(0)
            h, r, _ = source_record(term, i, c[n])
            remainder === nothing || (r += h * remainder.low[n])
        end
        rate[i] = r
    end
end

"""
    calc_flows!(m::TransportModel) -> m

The mass rates of the step from the final concentrations (`gwt_cq`): `flowja` over the
connections (`adv_cq`, `dsp_cq`) with the residual of each cell on the diagonal, and the rates of storage, decay and sorption,
the flow packages, FLOW_IMBALANCE_CORRECTION, the SRC packages, the constant concentrations and the immobile domains.
"""
function calc_flows!(m::TransportModel{T}) where {T}
    b, csr, ibound = m.backend, m.csr, m.status.ibound
    n = Int(csr.nodes)
    set_field!(m.scheme, csr, m.c, m.remainder)
    transport_flowja_kernel!(b, _WG)(m.flowja, csr.ia, csr.ja, csr.jas, csr.irow, m.field.flowja, m.scheme, _coef(m.dsp, csr), m.c, ibound, T(m.eqnsclfac), m.remainder; ndrange = Int(csr.nja))
    node_rate_kernel!(b, _WG)(m.storage, m.flowja, csr.ia, _storage_term(m), m.c, m.cold, ibound, m.remainder; ndrange = n)
    for (term, rate, _) in _reaction_terms(m.reactions, m, 0)
        node_rate_kernel!(b, _WG)(rate, m.flowja, csr.ia, term, m.c, m.cold, ibound, m.remainder; ndrange = n)
    end
    for s in m.sources
        f = s.flows
        length(s.rate) == length(f.q) || (s.rate = KernelAbstractions.zeros(b, T, length(f.q)))
        f.nbound == 0 && continue
        source_rate_kernel!(b, _WG)(s.rate, _source_term(m, s), f.nodelist, m.c, ibound, m.remainder; ndrange = f.nbound)
        boundary_flowja_kernel!(b, _WG)(m.flowja, csr.ia, s.rate, f.nodeptr, f.noderec; ndrange = n)
    end
    isempty(m.correction) ||
        node_rate_kernel!(b, _WG)(m.correction, m.flowja, csr.ia, CorrectionTerm(m.field.flowja, csr.ia, T(m.eqnsclfac)), m.c, m.cold, ibound, m.remainder; ndrange = n)
    for pkg in m.packages
        if pkg isa ConstantPackage
            calc_chd_rate!(pkg, m.flowja, csr.ia, csr.ja, ibound)
        elseif pkg.nbound > 0
            formulate!(pkg, m.c, ibound, m.pore)  # `src_cf`; no head or area in it
            calc_simvals!(pkg, m.c, ibound)
            boundary_flowja_kernel!(b, _WG)(m.flowja, csr.ia, pkg.simvals, pkg.nodeptr, pkg.noderec; ndrange = n)
        end
    end
    immobile_flows!(m)
    diagsum_kernel!(b, _WG)(m.flowja, csr.ia; ndrange = n)
    return m
end

_budget_rates(p::ConstantPackage) = (p.ratein, p.rateout)
_budget_rates(p::BoundaryPackage) = (p.simvals, nothing)

# The budget terms of a model in MF6's order (`gwt_bd`): name, package, and the device vectors
# whose positive and negative parts are the rates in and out (CNC: the rates in and out).
function _budget_terms(m::TransportModel)
    n = Int(m.conn.nodes)
    t = Any[("STORAGE-AQUEOUS", "MST", n, m.storage, nothing)]
    append!(t, [(name, "MST", n, rate, nothing) for (_, rate, name) in _reaction_terms(m.reactions, m, 0)])
    append!(t, [(s.flows.text, "SSM_$(s.flows.name)", s.flows.nbound, s.rate, nothing) for s in m.sources])
    isempty(m.correction) || push!(t, ("FLOW-CORRECTION", "", n, m.correction, nothing))
    append!(t, [(String(strip(budget_text(p))), uppercase(p.spec.name), p.nbound, _budget_rates(p)...) for p in m.packages])
    append!(t, [("IMMOBILE DOMAIN", _immobile_name(d), n, d.rate, nothing) for d in m.immobile])
    return t
end

function BudgetAccumulator(m::TransportModel{T}) where {T}
    t = _budget_terms(m)
    # Flow packages read from files may grow (`_set_package!`): `model_budget!` splits them.
    len = max(Int(m.conn.nodes), maximum((length(p.nodelist_host) for p in m.packages); init = 0))
    # After the terms of the model those of the budget of each immobile domain.
    names = String[x[1] for x in t]
    packages = String[x[2] for x in t]
    for d in m.immobile
        append!(names, first.(_immobile_budget_terms(d)), ("MOBILE-DOMAIN",))
        append!(packages, fill(_immobile_name(d), _NIMMOBILE))
    end
    # Then the exchanges (`model_budget!` with `ExchangeFlows`).
    rows = _transport_exchange_rows(m)
    append!(names, fill("FLOW-JA-FACE", length(rows)))
    append!(packages, [_exchange_setups(m)[ie].name for (ie, _) in rows])
    return BudgetAccumulator(names, packages, zeros(length(names)), zeros(length(names)), Reducer(m.backend, len, accumulation_type(m.backend, T)))
end

"""
    model_budget!(acc::BudgetAccumulator, m::TransportModel, step::TimeStep) -> ModelBudget

The mass budget of the step after `calc_flows!` (`gwt_bd`: `mst_bd`, `ssm_bd`, `fmi_bd`,
`cnc_bd`, `bnd_bd` of SRC, `ist_bd`), with those of the immobile domains in `immobile`.
"""
function model_budget!(acc::BudgetAccumulator, m::TransportModel, step::TimeStep)
    terms = BudgetTerm[]
    nmax = Int(m.conn.nodes)
    function term(i, name, package, rin, rout)
        acc.cum_in[i] += rin * step.delt
        acc.cum_out[i] += rout * step.delt
        return BudgetTerm(name, package, rin, rout, acc.cum_in[i], acc.cum_out[i])
    end
    parts(n, a) = _mapreduce!(acc.reducer, m.backend, _inout_term, _SUM4, n, a)
    for (i, (name, package, n, a, b)) in enumerate(_budget_terms(m))
        rin = rout = 0.0
        if isnothing(b)
            for k in 1:nmax:n
                len = min(nmax, n - k + 1)
                x, y, _, _ = parts(len, k == 1 ? a : view(a, k:(k + len - 1)))
                rin += x
                rout += y
            end
        elseif n > 0
            rin, rout, _, _ = _mapreduce!(acc.reducer, m.backend, _sum2_term, _SUM4, n, a, b)
        end
        push!(terms, term(i, name, package, rin, rout))
    end
    # `ist_ot_bdsummary`.
    n = length(terms)
    immobile = map(enumerate(m.immobile)) do (j, d)
        name = _immobile_name(d)
        exchange = terms[n - length(m.immobile) + j]
        i = n + (j - 1) * _NIMMOBILE
        rows = [term(i + l, what, name, parts(length(a), a)[1:2]...) for (l, (what, a)) in enumerate(_immobile_budget_terms(d))]
        push!(rows, term(i + _NIMMOBILE, "MOBILE-DOMAIN", name, exchange.rate_out, exchange.rate_in))
        ModelBudget(step.kstp, step.kper, rows, name)
    end
    return ModelBudget(step.kstp, step.kper, terms, m.spec.name, immobile)
end
