# T9.2: the flow field a transport or particle model reads (FlowModelInterface.f90, tsp-fmi.f90,
# prt-fmi.f90, PackageBudget.f90), on the device, in the reduced numbering of its flow model.
# Two producers fill it, both through `update_flow!` once per time step (`fmi_ad`):
#
# - `GwfFlows`, the GWF model in memory (exg-gwfgwt.f90 `exg_ar`, `gwfbnd2gwtfmi`): the arrays
#   of the model themselves, as MF6 sets pointers, or for a model of a multi-model
#   solution copies on the device. Nothing runs unless a consumer builds one.
# - `FmiFlows`, the files of FMI6 (`advance_bfr`, `advance_hfr`), read on the host one time
#   step at a time.
#
# The state a transport model adds to it is in src/transport/cell_status.jl.

"""
    PackageFlows

The flows of one stress package of the flow model (PackageBudget.f90 `PackageBudgetType`):
`name`, `text` (the budget text: `WEL`, `RCH`, ...), `auxnames`, `nbound` records and, on the
device, per record `nodelist` (the model's reduced node; 0 without a cell), `q` (the flow into
the cell) and `aux` (`(naux, n)`, in `T`). The arrays may be longer than `nbound`. The records
of node `n` are `noderec[nodeptr[n]:nodeptr[n+1]-1]`, in record order; a node may have
several.
"""
mutable struct PackageFlows
    const name::String
    const text::String
    const auxnames::Vector{String}
    nbound::Int
    nodelist::AbstractVector{Int32}
    nodeptr::AbstractVector{Int32}
    noderec::AbstractVector{Int32}
    q::AbstractVector
    aux::AbstractMatrix
end

"""
    FlowField

The flows of one GWF model at the end of a time step, as device arrays in the state
precision `T` (T9.2). `nodes` and `nja` are those of the model alone:

- `flowja` `(nja)`: MF6's FLOW-JA-FACE. Entry `ii` of row `n` is the flow into cell `n` from
  `ja[ii]`; the diagonal is the flow residual of the cell, storage and packages included
  (without the flows of GWF-GWF exchanges at constant-head cells, as MF6);
- `sat` `(nodes)`: the saturation of NPF (`DATA-SAT`);
- `head` `(nodes)`: heads as offsets from the host references `r` (Float64), `r + head`;
- `dry` `(nodes)`: 1 where MF6's head is HDRY (the value in `head` has no meaning there);
  empty when no cell can dry;
- `spdis` `(3, nodes)`: the specific discharge at the cell centres (`DATA-SPDIS`), with the
  exchange flows; `(3, 0)` when not asked for;
- `strgss`, `strgsy` `(nodes)`: the rates of STO-SS and STO-SY into the cell, each empty when
  the flow model does not have the term (`igwfstrgss`, `igwfstrgsy`);
- `packages`: the stress packages in the order of the flow model (`PackageFlows`);
- `updated`: whether the last `update_flow!` changed the flows (MF6's `iflowsupdated`).

The arrays may belong to the flow model: read them only, and only until it solves again.
`absolute_heads(ff)` gives MF6's heads on the host.
"""
mutable struct FlowField{V <: AbstractVector, VI <: AbstractVector{Int32}, M <: AbstractMatrix}
    const flowja::V
    const sat::V
    const head::V
    const r::Vector{Float64}
    const dry::VI
    const spdis::M
    const strgss::V
    const strgsy::V
    const packages::Vector{PackageFlows}
    updated::Bool
end

function absolute_heads(ff::FlowField)
    h = ff.r .+ Float64.(Array(ff.head))
    isempty(ff.dry) || (h[Array(ff.dry) .!= 0] .= HDRY)
    return h
end

"""
    zero_flow_field(backend, T, conn::Connectivity; spdis = true, strgss = false, strgsy = false) -> FlowField

The flow field of a transport model without a flow model or FMI6 ("FLOWS ARE ASSUMED TO BE
ZERO"; `allocate_arrays`): zero flows and heads, saturation 1, no packages.
"""
function zero_flow_field(backend::Backend, ::Type{T}, conn::Connectivity; spdis::Bool = true, strgss::Bool = false, strgsy::Bool = false) where {T}
    n = Int(conn.nodes)
    z(dims...) = KernelAbstractions.zeros(backend, T, dims...)
    return FlowField(
        z(conn.nja), KernelAbstractions.ones(backend, T, n), z(n), zeros(n), KernelAbstractions.zeros(backend, Int32, 0),
        z(3, spdis ? n : 0), z(strgss ? n : 0), z(strgsy ? n : 0), PackageFlows[], true,
    )
end

# ---------------------------------------------------------------------------------------
# Producer 1: the GWF model in memory
# ---------------------------------------------------------------------------------------

# A deliberate deviation from MF6 (which has no such rule), T9.19. The owner's decision (2026-12-24): what matches MF6 best.
# The flow from a completely dry cell of an in-memory NEWTON model to the cell below is only rounding, or what the solver
# leaves, when no water enters that cell or the dry cells above it: by their water balance it is 0. It would set the
# concentration the cell rewets with, so for transport it is 0 (`dry_cell_flows!`). There is no tolerance: any flow into
# the dry cells other than 0 keeps the flows below. Measurements: docs/dev/precision.md.
# T9.14: not with BUY6. There the concentration of a dry cell sets its density at the start of the step in which it rewets, and what matches MF6
# best is its own way: the flows as they are (henry_nr, henrytidal: 5e-4 of the largest concentration with the rule, 2e-5 without).

# The cell below each cell: 0 if there is none, -1 if there are several (DISU). A cell is above those with a higher number, as in MF6.
function _cells_below(conn::Connectivity)
    below = zeros(Int32, conn.nodes)
    for n in 1:conn.nodes, ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
        m = conn.ja[ii]
        m > n && conn.ihc[conn.jas[ii]] == 0 && (below[n] = below[n] == 0 ? m : Int32(-1))
    end
    return below
end

# The number of cells in the longest chain of vertical connections (a cell is above those with a higher number, as in MF6).
function _vertical_depth(conn::Connectivity)
    depth = ones(Int32, conn.nodes)
    for n in 1:conn.nodes, ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
        m = conn.ja[ii]
        m < n && conn.ihc[conn.jas[ii]] == 0 && (depth[n] = max(depth[n], depth[m] + Int32(1)))
    end
    return Int(maximum(depth; init = Int32(1)))
end

"""
    GwfFlows(m::Union{GwfModel, ModelView}; spdis = true, limit_dry = false)

The producer of the `FlowField` (`.field`) of a GWF model in memory. `update_flow!(p)` after
the `finalize_solve` of its solution brings it up to date. For a model alone in its
solution the field holds the model's own arrays, and only the specific discharge (with
`spdis`; `check_spdis`), the dry cells and changed auxiliary values are computed or copied. For
a model of a multi-model solution its part is copied on the device.

With `limit_dry` (transport) and a `NEWTON` model with convertible cells, `flowja` is a copy in which the flow below a
completely dry cell is 0 when no water enters it or the dry cells above it (`dry_cell_flows!`), but not in a model with BUY6.
"""
struct GwfFlows{F <: FlowField, G, S, X, L}
    field::F
    m::G
    sd::S
    split::X
    limit::L
    auxfor::Vector{Tuple{Int, NTuple{2, Float64}}}
end

function GwfFlows(m::Union{GwfModel, ModelView}; spdis::Bool = true, limit_dry::Bool = false)
    mm = _vmodel(m)
    spec, conn = _vspec(m), _vconn(m)
    T = eltype(mm)
    backend = mm.backend
    n = Int(conn.nodes)
    part = m isa ModelView
    spdis && check_spdis(spec.dis, conn, spec.npf.file)
    zt(k) = KernelAbstractions.zeros(backend, T, k)
    own(a) = part ? zt(n) : a
    cv = mm.npf.cv
    sd = spdis ? SpdisDevice(m) : nothing
    ss = !isnothing(spec.sto)
    sy = part ? _view_uses_sy(m) : _uses_sy(mm)
    packages = map(_vpackages(m)) do ip
        pkg = mm.packages[ip]
        off = Int(_voffset(m))
        PackageFlows(
            uppercase(pkg.spec.name), strip(budget_text(pkg)), uppercase.(pkg.spec.auxnames), 0,
            off == 0 ? pkg.nodelist : KernelAbstractions.zeros(backend, Int32, length(pkg.nodelist)),
            part ? view(pkg.nodeptr, (off + 1):(off + n + 1)) : pkg.nodeptr, pkg.noderec, pkg.simvals,
            KernelAbstractions.zeros(backend, T, length(pkg.spec.auxnames), length(pkg.nodelist)),
        )
    end
    limited = limit_dry && spec.newton && !isnothing(cv) && isnothing(spec.buy)
    field = FlowField(
        part || limited ? zt(Int(conn.nja)) : mm.flowja,
        isnothing(cv) ? _device_copy(backend, T.(cell_saturation(m))) : own(cv.sat),
        own(mm.h), _vsetup(m).r, KernelAbstractions.zeros(backend, Int32, isnothing(mm.wd) ? 0 : n),
        spdis ? sd.out : KernelAbstractions.zeros(backend, T, 3, 0),
        ss ? own(mm.sto.strgss) : zt(0), sy ? own(mm.sto.strgsy) : zt(0),
        collect(PackageFlows, packages), true,
    )
    split = part ? (; jamap = _device_copy(backend, m.part.jamap), ia = _device_copy(backend, conn.ia)) : nothing
    limit = if limited && part
        _dry_limit(backend, conn, split.ia, _device_copy(backend, conn.ja), _device_copy(backend, conn.jas))
    elseif limited
        _dry_limit(backend, conn, mm.csr.ia, mm.csr.ja, mm.csr.jas)
    end
    return GwfFlows(field, m, sd, split, limit, fill((-1, (NaN, NaN)), length(packages)))
end

"""
    update_flow!(p::GwfFlows, step = nothing, last = false) -> FlowField
    update_flow!(p::FmiFlows, step::TimeStep, last::Bool) -> FlowField

The flow field at the end of time step `step` (tsp-fmi.f90 `fmi_ad`, without
`set_active_status`). As in MF6, call it in every `prepare_solve` of the transport or particle
model, also when a step is tried again: an `FmiFlows` then applies its rules once more. `last` tells whether it is the last step of the simulation
(`endofsimulation`). A `GwfFlows` takes the state of its model, so call it after the
model's `finalize_solve`.
"""
function update_flow!(p::GwfFlows, step = nothing, last = false)
    ff = p.field
    m = p.m
    mm = _vmodel(m)
    off = Int(_voffset(m))
    backend = mm.backend
    if !isnothing(p.split)
        obs_gather!(ff.flowja, mm.flowja, p.split.jamap, 0)
        chd_residual_kernel!(backend, _WG)(ff.flowja, p.split.ia, mm.csr.ia, mm.exgentry, mm.flowja, mm.ibound, Int32(off); ndrange = length(ff.head))
        part!(a, b) = isempty(a) || copyto!(a, 1, b, off + 1, length(a))
        part!(ff.head, mm.h)
        isnothing(mm.npf.cv) || part!(ff.sat, mm.npf.cv.sat)
        isempty(ff.strgss) || part!(ff.strgss, mm.sto.strgss)
        isempty(ff.strgsy) || part!(ff.strgsy, mm.sto.strgsy)
    end
    isnothing(p.limit) || dry_cell_flows!(p)
    if !isempty(ff.dry)
        keep = any(mm.keephead) ? _device_copy(backend, Int32.(mm.keephead)) : nothing
        dry_cells_kernel!(backend, _WG)(ff.dry, mm.ibound, keep, Int32(off); ndrange = length(ff.dry))
    end
    isnothing(p.sd) || specific_discharge!(p.sd, m)
    for (k, ip) in enumerate(_vpackages(m))
        pkg = mm.packages[ip]
        pf = ff.packages[k]
        pf.nbound = pkg.nbound
        off > 0 && pkg.nbound > 0 && shift_nodes_kernel!(backend, _WG)(pf.nodelist, pkg.nodelist, Int32(off); ndrange = pkg.nbound)
        now = (pkg.iblock + pkg.aux_version, pkg.tswindow)
        if !isempty(pf.aux) && !isequal(p.auxfor[k], now)  # the window is NaN without time series
            a = eltype(ff.head).(_record_aux(pkg))
            copyto!(pf.aux, 1, a, 1, length(a))
            p.auxfor[k] = now
        end
    end
    return ff
end

# What `dry_cell_flows!` needs of the grid, and its work arrays. Each pass of `dry_column_kernel!` doubles the number of cells it covers.
function _dry_limit(backend, conn::Connectivity, ia, ja, jas)
    z() = KernelAbstractions.zeros(backend, Int32, Int(conn.nodes))
    passes = ceil(Int, log2(_vertical_depth(conn)))
    return (; ia, ja, jas, ihc = _device_copy(backend, conn.ihc), below = _device_copy(backend, _cells_below(conn)), passes, water = z(), next = (z(), z()))
end

# The flows of the model in `p.field.flowja`, with 0 below each completely dry cell that no water enters, nor the dry cells above it.
# Water enters a cell by a flow other than 0 from a stress package, from its sides, from a cell above that is not
# completely dry, or through a GWF-GWF exchange; a constant-head cell can give water too. The flows of a dry cell with several cells below
# (DISU) are kept. The package flows come from their records: the diagonal of FLOW-JA-FACE loses small ones by rounding.
function dry_cell_flows!(p::GwfFlows)
    ff, m, limit = p.field, p.m, p.limit
    mm = _vmodel(m)
    (; ia, ja, jas, ihc, below, water) = limit
    backend, n, off = mm.backend, length(ff.head), Int32(_voffset(m))
    q = isnothing(p.split) ? mm.flowja : ff.flowja
    next, next2 = limit.next
    water_enters_kernel!(backend, _WG)(water, next, q, ia, ja, jas, ihc, below, ff.sat, ff.strgss, ff.strgsy, mm.ibound, off; ndrange = n)
    for (pf, ip) in zip(ff.packages, _vpackages(m))
        mm.packages[ip].nbound > 0 && package_water_kernel!(backend, _WG)(water, pf.nodeptr, pf.noderec, pf.q; ndrange = n)
    end
    isnothing(p.split) || exchange_water_kernel!(backend, _WG)(water, mm.csr.ia, mm.exgentry, mm.flowja, off; ndrange = n)
    for _ in 1:limit.passes
        dry_column_kernel!(backend, _WG)(water, next2, next; ndrange = n)
        next, next2 = next2, next
    end
    dry_cell_flows_kernel!(backend, _WG)(ff.flowja, q, water, ia, ja, jas, ihc; ndrange = n)
    return ff.flowja
end

# `water`: 1 for the cells whose flow to the cell below stays: those that are not completely dry, and those that water enters
# (packages and exchanges: the next two kernels). `next`: the cell below if that is completely dry too, else 0.
@kernel function water_enters_kernel!(water, next, @Const(q), @Const(ia), @Const(ja), @Const(jas), @Const(ihc), @Const(below), @Const(sat), @Const(strgss), @Const(strgsy), @Const(ibound), off::Int32)
    i = @index(Global)
    @inbounds begin
        n = Int32(i)
        w, to = true, Int32(0)
        if _holds_no_water(sat, strgss, strgsy, n)
            w = ibound[n + off] < Int32(0)
            for ii in (ia[n] + Int32(1)):(ia[n + 1] - Int32(1))
                q[ii] == zero(eltype(q)) && continue
                m = ja[ii]
                upper, lower = min(n, m), max(n, m)
                # Only the flow from a dry cell to its one cell below is no water from outside.
                w |= ihc[jas[ii]] != Int32(0) || below[upper] != lower || !_holds_no_water(sat, strgss, strgsy, upper)
            end
            b = below[n]
            b > Int32(0) && _holds_no_water(sat, strgss, strgsy, b) && (to = b)
        end
        water[n] = Int32(w)
        next[n] = to
    end
end

@kernel function package_water_kernel!(water, @Const(nodeptr), @Const(noderec), @Const(q))
    n = @index(Global)
    @inbounds for k in nodeptr[n]:(nodeptr[n + 1] - Int32(1))
        q[noderec[k]] != zero(eltype(q)) && (water[n] = Int32(1))
    end
end

@kernel function exchange_water_kernel!(water, @Const(gia), exgentry, @Const(gflowja), off::Int32)
    n = @index(Global)
    @inbounds for ii in (gia[n + off] + Int32(1)):(gia[n + off + Int32(1)] - Int32(1))
        _is_exchange(exgentry, ii) && gflowja[ii] != zero(eltype(gflowja)) && (water[n] = Int32(1))
    end
end

# One pass down the columns (pointer jumping): each cell with water marks the cell it points to, and then points to where that one points.
# Several cells may write to one cell (DISU), but all write 1.
@kernel function dry_column_kernel!(water, next2, @Const(next))
    n = @index(Global)
    @inbounds begin
        b = next[n]
        b > Int32(0) && water[n] != Int32(0) && (water[b] = Int32(1))
        next2[n] = b > Int32(0) ? next[b] : Int32(0)
    end
end

# The flows `q` with 0 below the cells without `water`, on both sides of the connection, and taken out of the flow residual on the
# diagonal (`flow_imbalance`). `out` may be `q`: a row reads only its own flows.
@kernel function dry_cell_flows_kernel!(out, q, @Const(water), @Const(ia), @Const(ja), @Const(jas), @Const(ihc))
    i = @index(Global)
    T = eltype(out)
    @inbounds begin
        n = Int32(i)
        id = ia[n]
        s, r = q[id], zero(T)
        for ii in (id + Int32(1)):(ia[n + 1] - Int32(1))
            x = q[ii]
            if x != zero(T) && ihc[jas[ii]] == Int32(0) && water[min(n, ja[ii])] == Int32(0)
                s, r = _sum_add(s, r, -x)
                x = zero(T)
            end
            out[ii] = x
        end
        out[id] = s + r
    end
end

# Whether cell `n` is dry during the whole step. Transport has the water volumes V_new = V·sat and
# V_old = V_new + (strgss + strgsy)·Δt (gwt-mst.f90 `mst_fc_sto`): both must be 0. A cell that drains in this step
# (sat 0, storage not 0) still sends its water and mass to its neighbours.
@inline function _holds_no_water(sat, strgss, strgsy, n)
    z = zero(eltype(sat))
    return @inbounds sat[n] == z && _or_zero(strgss, n) == z && _or_zero(strgsy, n) == z
end

# The diagonal of a constant-head cell without the flows of its exchange connections, as
# `model_flowja` (exg-gwfgwf.f90 `gwf_gwf_add_to_flowja`).
@kernel function chd_residual_kernel!(flowja, @Const(ia), @Const(gia), exgentry, @Const(gflowja), @Const(ibound), off::Int32)
    i = @index(Global)
    @inbounds begin
        g = Int32(i) + off
        if ibound[g] < Int32(0)
            q = flowja[ia[i]]
            for ii in (gia[g] + Int32(1)):(gia[g + 1] - Int32(1))
                _is_exchange(exgentry, ii) && (q -= gflowja[ii])
            end
            flowja[ia[i]] = q
        end
    end
end

# 1 for the dry cells whose head is HDRY (`absolute_heads`: not the cells of `keephead`).
@kernel function dry_cells_kernel!(dry, @Const(ibound), keep, off::Int32)
    i = @index(Global)
    @inbounds dry[i] = Int32(ibound[i + off] == Int32(0) && (isnothing(keep) || keep[i + off] == Int32(0)))
end

# Nodes of the solution to nodes of the model; 0 stays 0.
@kernel function shift_nodes_kernel!(out, @Const(nodelist), off::Int32)
    i = @index(Global)
    @inbounds n = nodelist[i]
    @inbounds out[i] = n > Int32(0) ? n - off : Int32(0)
end

"""
    exchange_flow(x::ExchangeFlows, ie) -> device vector

The flow of every connection of GWF-GWF exchange `ie` of a solution (positive into the cell
of model 1, MF6's `gwfsimvals`), in `T` on the device, from its last `finalize_solve`.
"""
exchange_flow(x::ExchangeFlows, ie::Integer) = view(x.vals, x.ranges[ie])

# ---------------------------------------------------------------------------------------
# Producer 2: FMI6 files
# ---------------------------------------------------------------------------------------

"""
    FmiFlows(backend, T, fmi::FmiSpec, dis, conn::Connectivity; simdir = "", component = :GWT, spdis = true)

The producer of the `FlowField` (`.field`) of a model with FMI6 files (GWFBUDGET, GWFHEAD
and GWFGRID; `source_packagedata`, `initialize_gwfterms_from_bfr`, `read_grid`). `dis` and
`conn` are the grid of the transport or particle model, which must be that of the flow model;
file names are relative to `simdir`. `component` (`:GWT`, `:GWE` or `:PRT`) decides on the other
flow types. The constructor reads the headers of the files; `update_flow!(p, step, last)`
reads the data of one time step, or keeps the flows, by MF6's rules (`_reads_next`). Without
`spdis` the DATA-SPDIS records are not read (MF6 requires them all the same). `flowja64` holds FLOW-JA-FACE as in the
file, on the host, once it has the length `nja` (T9.7: the TVD scheme in Float32); empty otherwise.
"""
mutable struct FmiFlows{F <: FlowField, C}
    const field::F
    const conn::C
    const budget::Union{Nothing, BudgetFile}
    const heads::Union{Nothing, HeadFile}
    const nterms::Int
    ibudget::Int
    ihead::Int
    const flowja64::Vector{Float64}
end

# tsp-fmi.f90 `initialize_gwfterms_from_bfr`; PRT has the same text in capitals
# (FlowModelInterface.f90).
const _FMI_NOT_FOUND = (
    ("DATA-SPDIS", "Specific discharge not found in budget file. SAVE_SPECIFIC_DISCHARGE and SAVE_FLOWS must be activated in the NPF package."),
    ("DATA-SAT", "Saturation not found in budget file. SAVE_SATURATION and SAVE_FLOWS must be activated in the NPF package."),
    ("FLOW-JA-FACE", "FLOWJA not found in budget file. SAVE_FLOWS must be activated in the NPF package."),
)
const _FMI_ARRAYS = ("FLOW-JA-FACE", "DATA-SPDIS", "DATA-SAT", "STO-SS", "STO-SY")

function FmiFlows(
        backend::Backend, ::Type{T}, fmi::FmiSpec, dis::AbstractDisSpec, conn::Connectivity;
        simdir::AbstractString = "", component::Symbol = :GWT, spdis::Bool = true,
    ) where {T}
    errs = String[]
    budget = heads = nothing
    for (type, fname) in fmi.files
        path = _resolve_path(fname, simdir)
        if !isfile(path)
            push!(errs, "Could not find file $fname")
        elseif type == "GWFBUDGET"
            budget = open_budget_file(path)
        elseif type == "GWFHEAD"
            heads = open_head_file(path)
        elseif type == "GWFGRID"
            _check_fmi_grid(path, fmi, dis, conn, component, errs)
        elseif type == "GWFMOVER"
            # gwt.f90/gwe.f90 `ar`: MVT6 is needed, which the loader rejects. PRT reads the file
            # and does not use it.
            component === :PRT ||
                push!(errs, "GWF water mover is active but the $component $(component === :GWE ? "MVE" : "MVT") package has not been specified.  activate $component $(component === :GWE ? "MVE" : "MVT") package.")
        elseif component === :PRT
            push!(errs, "UNKNOWN PRTFMI PACKAGEDATA: $type")
        else
            # tsp-fmi.f90 `source_packagedata_other`: the budget file of an advanced package.
            unsupported(fmi.file, "FMI6 PACKAGEDATA $type (the flows of an advanced package)")
        end
    end
    _throw_errors(fmi.file, errs)
    # `initialize_gwfterms_from_bfr`: the terms of the first time step.
    recs = isnothing(budget) ? BudgetRecord[] : budget.records
    nterms = something(findfirst(r -> (r.kstp, r.kper) != (recs[1].kstp, recs[1].kper), recs), length(recs) + 1) - 1
    texts = [strip(r.text) for r in view(recs, 1:nterms)]
    _throw_errors(fmi.file, [component === :PRT ? uppercase(msg) : msg for (t, msg) in _FMI_NOT_FOUND if !(t in texts)])
    field = zero_flow_field(backend, T, conn; spdis, strgss = "STO-SS" in texts, strgsy = "STO-SY" in texts)
    zi(n) = KernelAbstractions.zeros(backend, Int32, n)
    for (t, r) in zip(texts, recs)
        t in _FMI_ARRAYS && continue
        aux = String.(strip.(r.auxtxt))
        push!(
            field.packages, PackageFlows(
                strip(r.paknam2), t, aux, 0, zi(0), KernelAbstractions.ones(backend, Int32, Int(conn.nodes) + 1), zi(0),
                KernelAbstractions.zeros(backend, T, 0), KernelAbstractions.zeros(backend, T, length(aux), 0),
            ),
        )
    end
    if !isnothing(heads)  # heads may be HDRY
        field = FlowField(
            field.flowja, field.sat, field.head, field.r, zi(conn.nodes), field.spdis, field.strgss, field.strgsy, field.packages, true,
        )
    end
    return FmiFlows(field, conn, budget, heads, nterms, 0, 0, Float64[])
end

# `read_grid`: the GWFGRID file must have the grid of this model (only compared when both
# have the same type, as MF6). MF6 stops at such an error, with those found before it (`errs`).
# Its ICELLTYPE (`gwfceltyp`) is not used: no code of MF6 6.8.2 reads that array.
function _check_fmi_grid(path, fmi::FmiSpec, dis::AbstractDisSpec, conn::Connectivity, component, errs)
    g = read_grb(path)
    if g.grid == (dis isa DisSpec ? "DIS" : dis isa DisvSpec ? "DISV" : "DISU")
        text = "$(component)FMI"
        n = Int(g[g.grid == "DISU" ? "NODES" : "NCELLS"])
        if n != conn.nodesuser
            push!(
                errs, "Error in $text: Models do not have the same discretization. GWF model has $n user nodes, this model has $(conn.nodesuser). " *
                    "Ensure discretization packages, including IDOMAIN, are identical.",
            )
        elseif vec(g["IDOMAIN"]) != idomain_user(dis)
            push!(
                errs, "Error in $text: models do not have the same discretization. Models have different IDOMAIN arrays. " *
                    "Ensure discretization packages, including IDOMAIN, are identical.",
            )
        end
        _throw_errors(fmi.file, errs)
    end
    return nothing
end

function update_flow!(p::FmiFlows, step::TimeStep, last::Bool)
    p.field.updated = true
    isnothing(p.budget) || _advance_budget!(p, step, last)
    isnothing(p.heads) || _advance_heads!(p, step)
    return p.field
end

# Whether to read the next time step of a file (`advance_bfr`, `advance_hfr`), when the last
# one read has number `kstp` in its period (0 before the first) and `next` is the period of the
# next one (`nothing` at the end of the file). A period with one time step in the file is used
# for all time steps of the model in it, and the last one of the file for the rest of the
# simulation.
function _reads_next(step::TimeStep, kstp::Integer, next, what, path)
    step.kstp * step.kper > 1 || return true
    kstp == 1 && (isnothing(next) || next == step.kper + 1) && return false
    kstp != 1 && isnothing(next) && throw(
        MF6InputError(path, 0, "REACHED END OF GWF $what FILE BEFORE READING SUFFICIENT $(what == "HEAD" ? "HEAD" : "BUDGET") INFORMATION FOR THIS GWT SIMULATION."),
    )
    return true
end

const _FMI_BAD_TDIS = "TIME DISCRETIZATION IN BUDGET FILE IS INCOMPATIBLE WITH TIME DISCRETIZATION IN COUPLED MODEL. " *
    "IF THERE IS MORE THAN ONE TIME STEP IN THE BUDGET FILE FOR A GIVEN STRESS PERIOD, BUDGET FILE TIME STEPS MUST MATCH THE " *
    "COUPLED MODEL TIME STEPS ONE-FOR-ONE IN THAT STRESS PERIOD."

# `advance_bfr`.
function _advance_budget!(p::FmiFlows, step::TimeStep, last::Bool)
    path, recs = p.budget.path, p.budget.records
    fail(msg) = throw(MF6InputError(path, 0, msg))
    next() = p.ibudget < length(recs) ? recs[p.ibudget + 1].kper : nothing
    if !_reads_next(step, p.ibudget == 0 ? 0 : recs[p.ibudget].kstp, next(), "BUDGET", path)
        p.field.updated = false
        return nothing
    end
    ip = 0
    open(path, "r") do io
        for _ in 1:p.nterms
            p.ibudget < length(recs) || fail("GWF BUDGET READ NOT SUCCESSFUL")
            p.ibudget += 1
            r = recs[p.ibudget]
            (r.kper != step.kper || (r.kstp > 1 && r.kstp != step.kstp)) && fail(_FMI_BAD_TDIS)
            t = strip(r.text)
            if t in _FMI_ARRAYS
                _read_flow_array!(p, io, r, t)
            else
                ip += 1
                ip <= length(p.field.packages) || fail("the budget terms of stress period $(r.kper), time step $(r.kstp) are not those of the first time step")
                r.imeth == 6 || fail("budget term $t is not a list (IMETH $(r.imeth))")
                _set_package!(p.field.packages[ip], p.field, p.conn, _read_budget(io, r))
            end
        end
    end
    last && next() == step.kper && fail(_FMI_BAD_TDIS)
    return nothing
end

# One record of `_FMI_ARRAYS` into the field. Entries for cells outside the model are left out,
# cells without an entry keep their values, as in MF6.
function _read_flow_array!(p::FmiFlows, io::IO, r::BudgetRecord, t)
    ff, conn = p.field, p.conn
    T = eltype(ff.flowja)
    if t == "FLOW-JA-FACE"
        # The IMETH 6 records are GWF-GWF exchanges: MF6 does not use them.
        r.imeth == 1 || return nothing
        r.n == conn.nja || throw(MF6InputError(p.budget.path, 0, "FLOW-JA-FACE has $(r.n) values, this model has $(conn.nja) connections: the models do not have the same discretization."))
        q = _read_budget(io, r)
        isempty(p.flowja64) || copyto!(p.flowja64, q)
        copyto!(ff.flowja, T.(q))
    elseif t in ("STO-SS", "STO-SY")
        (r.imeth == 1 && r.n == conn.nodesuser) || throw(MF6InputError(p.budget.path, 0, "$t has $(r.n) values, this model has $(conn.nodesuser) user nodes: the models do not have the same discretization."))
        q = _read_budget(io, r)
        copyto!(t == "STO-SS" ? ff.strgss : ff.strgsy, T[q[u] for u in conn.nodeuser])
    else
        dst = t == "DATA-SAT" ? ff.sat : ff.spdis
        isempty(dst) && return nothing
        nrow = t == "DATA-SAT" ? 1 : 3
        (r.imeth == 6 && length(r.auxtxt) >= nrow) || throw(MF6InputError(p.budget.path, 0, "$t is not a list with $nrow auxiliary value(s)"))
        l = _read_budget(io, r)
        a = Array(dst)
        for i in 1:length(l)
            1 <= l.id1[i] <= conn.nodesuser || continue
            n = conn.nodereduced[l.id1[i]]
            n > 0 || continue
            for k in 1:nrow
                a[nrow * (n - 1) + k] = l.aux[k, i]
            end
        end
        copyto!(dst, a)
    end
    return nothing
end

# PackageBudget.f90 `copy_values`, with the arrays enlarged when needed.
function _set_package!(pf::PackageFlows, ff::FlowField, conn::Connectivity, l::BudgetList)
    T = eltype(ff.flowja)
    n = length(l)
    backend = get_backend(ff.flowja)
    if n > length(pf.q)
        pf.nodelist = KernelAbstractions.zeros(backend, Int32, n)
        pf.noderec = KernelAbstractions.zeros(backend, Int32, n)
        pf.q = KernelAbstractions.zeros(backend, T, n)
        pf.aux = KernelAbstractions.zeros(backend, T, length(pf.auxnames), n)
    end
    pf.nbound = n
    size(l.aux, 1) == length(pf.auxnames) || throw(ArgumentError("package $(pf.name): the number of auxiliary variables in the budget file changes"))
    nodes = Int32[1 <= u <= conn.nodesuser ? conn.nodereduced[u] : 0 for u in l.id1]
    ptr, rec = zeros(Int32, Int(conn.nodes) + 1), zeros(Int32, n)
    _node_records!(ptr, rec, nodes, n)
    copyto!(pf.nodeptr, ptr)
    n == 0 && return nothing
    copyto!(pf.nodelist, 1, nodes, 1, n)
    copyto!(pf.noderec, 1, rec, 1, n)
    copyto!(pf.q, 1, T.(l.q), 1, n)
    isempty(l.aux) || copyto!(pf.aux, 1, T.(l.aux), 1, length(l.aux))
    return nothing
end

const _FMI_BAD_HEADS = "HEAD FILE DOES NOT MATCH % NUMBER IN TRANSPORT MODEL.  IF THERE IS MORE THAN ONE TIME STEP IN THE HEAD FILE FOR A GIVEN " *
    "STRESS PERIOD, HEAD FILE TIME STEPS MUST MATCH GWT MODEL TIME STEPS ONE-FOR-ONE IN THAT STRESS PERIOD."

# `advance_hfr`. The references `r` are the heads of the first step read (the cell bottom
# where that is HDRY or not a head).
function _advance_heads!(p::FmiFlows, step::TimeStep)
    path, steps = p.heads.path, p.heads.steps
    ff, conn = p.field, p.conn
    fail(msg) = throw(MF6InputError(path, 0, msg))
    next = p.ihead < length(steps) ? steps[p.ihead + 1].kper : nothing
    _reads_next(step, p.ihead == 0 ? 0 : steps[p.ihead].kstp, next, "HEAD", path) || return nothing
    isnothing(next) && fail("GWF HEAD READ NOT SUCCESSFUL")
    s = steps[p.ihead + 1]
    s.kper == step.kper || fail("PERIOD NUMBER IN " * replace(_FMI_BAD_HEADS, "%" => "PERIOD"))
    (s.kstp > 1 && s.kstp != step.kstp) && fail("TIME STEP NUMBER IN " * replace(_FMI_BAD_HEADS, "%" => "TIME STEP"))
    h = vec(read_head(p.heads, p.ihead + 1))
    length(h) == conn.nodesuser || fail("the head file has $(length(h)) heads, this model has $(conn.nodesuser) user nodes: the models do not have the same discretization.")
    h = h[conn.nodeuser]
    p.ihead == 0 && (ff.r .= ifelse.(abs.(h) .< 1.0e20, h, conn.bot))
    p.ihead += 1
    T = eltype(ff.head)
    copyto!(ff.head, T[x == HDRY ? 0.0 : x - r for (x, r) in zip(h, ff.r)])
    copyto!(ff.dry, Int32.(h .== HDRY))
    return nothing
end
