# Boundary packages without atomics (PLAN.md section 3.4; BoundaryPackage.f90).
#
# Each list package keeps MF6's layout: `nodelist[nbound]` (reduced nodes), `bound[ncol,
# nbound]`, `hcof[nbound]`, `rhs[nbound]`, `simvals[nbound]`. Per outer iteration:
#
# 1. `formulate!` runs one work item per record (`bnd_cf` and the package `*_cf`) and
#    computes `hcof`/`rhs` from the current offset head;
# 2. `add_to_system!` runs one work item per node over a node→record CSR map built on the
#    host when period data are applied (`bnd_fc`), and adds the records of that node in
#    record order to the diagonal and the right-hand side. No atomics; the summation order
#    is MF6's, so CPU and GPU results agree to the last bit;
# 3. `calc_simvals!` computes the flow into the model per record (`bnd_cq_simrate`).
#
# Heads are offsets from the per-cell references `r` (section 3.7, rule 1). Head-like
# columns of `bound` (CHD head, GHB bhead, RIV stage and rbot, DRN elev, EVT surface) are converted to offsets on the host in Float64
# when period data are applied (`to_offsets`), so `rhs` holds `rhs_mf6 − hcof·r[n]` and
# `hcof·h' − rhs` equals MF6's `hcof·h − rhs`. The MULTIPLIER auxiliary variable
# (`AUXMULTNAME`) is applied on the host in Float64 at the same time, before the offset
# (MF6 multiplies on use, e.g. `head_mult`, `cond_mult`; the values are the same because
# both are re-applied whenever a value changes: new period data, a stepping API write, or
# a time series).
#
# Time series (T6.3, PLAN.md 3.7: host, Float64). A PERIOD block with time-series values
# (`TsRef`s of a list, TIMEARRAYSERIES arrays) is applied through a working copy of the
# block (`tsblock`) whose linked entries hold the series values of the current time step
# (`ts_value`, `tas_values!` over `[totimc, totimc + delt]`, TimeSeriesManager.f90
# `tsmgr_ad`, TimeArraySeriesManager.f90 `tasmgr_ad`). `advance_time_series!` re-evaluates
# them at every time step and sends `bound` to the device through the same staging pass
# as period data (multiplier and offsets in Float64, one cast, one copy), so a MULTIPLIER
# given as a time series and head-like series (CHD head, RIV stage, ...) are handled as
# any other period data.

"""
    BoundaryKind{K}

Singleton for the package kind `K` (`:CHD`, `:WEL`, `:RCH`, `:GHB`, ...), passed to the
kernels to select the package formulation.
"""
struct BoundaryKind{K} end

"""
    bound_columns(::BoundaryKind) -> Tuple of String

The columns of `bound` of a package kind: DFN names of the PERIOD block list columns
(the READASARRAYS array for RCHA).
"""
function bound_columns end

"""
    bound_layout(kind::BoundaryKind, spec::BoundarySpec) -> Vector

Where each column of `bound` comes from, for the package `spec`: a `(name, j)` tuple for
element `j` of the PERIOD list column (or READASARRAYS array) `name`, `(:aux, iaux)` for
auxiliary variable `iaux`, or a `Float64` constant. The default is one `(name, 1)` per
`bound_columns(kind)`; DRN (AUXDEPTHNAME) and EVT (NSEG, SURF_RATE_SPECIFIED) override it.
"""
bound_layout(kind::BoundaryKind, ::BoundarySpec) = Any[(name, 1) for name in bound_columns(kind)]

"""
    check_records(kind::BoundaryKind, pkg, bound, n)

Check the first `n` host records of `pkg` after period data are read: `bound[c, i]` are
the values with the MULTIPLIER applied, before offsets (Float64, a `BoundSource`; the
package `*_ck` routine). Throws `MF6InputError`. The default checks nothing.
"""
check_records(::BoundaryKind, pkg, bound, n) = nothing

# Whether `check_records` of a kind is MF6's `bnd_ck` (called in `gwf_ad` only when
# `isimcheck > 0`, i.e. without the simulation option NOCHECK; T6.10). EVT's check is
# `check_pxdp`, called in `evt_rp` regardless of NOCHECK.
_is_bnd_ck(::BoundaryKind) = true
_is_bnd_ck(::BoundaryKind{:EVT}) = false

# `check_records` unless the package has `nocheck` set and the check is a `bnd_ck`.
function _check_records!(pkg, n)
    kind = BoundaryKind{boundary_kind(pkg)}()
    (pkg.nocheck && _is_bnd_ck(kind)) && return nothing
    return check_records(kind, pkg, _bound_source(pkg), n)
end

# Column `c` of record `i` before the MULTIPLIER, and the multiplier (1 without) of a
# `BoundSource` (other matrices: the value, 1).
_unmultiplied(b, c, i) = b[c, i]
_multiplier(b, i) = 1.0

# Whether the cell of record `i` is convertible (NPF ICELLTYPE /= 0; T6.1, the cell-bottom
# checks of `riv_ck`, `drn_ck`, `ghb_ck`), and its bottom.
_convertible_cell(pkg, i) = (nd = pkg.nodelist_host[i]; nd > 0 && !isempty(pkg.icelltype) && pkg.icelltype[nd] != 0)
_cell_bottom(pkg, i) = pkg.conn.bot[pkg.nodelist_host[i]]

# The conductance checks of `riv_ck`, `drn_ck`, `ghb_ck` (T6.1: MF6 checks the multiplier
# and the conductance as given separately): pushes MF6's messages to `errors`.
function _check_cond_mult!(errors, kname, b, i, ccol)
    mult = _multiplier(b, i)
    mult < 0 && push!(errors, "$kname BOUNDARY ($i) CONDUCTANCE MULTIPLIER ($mult) IS LESS THAN ZERO")
    cond = _unmultiplied(b, ccol, i)
    cond < 0 && push!(errors, "$kname BOUNDARY ($i) CONDUCTANCE ($cond) IS LESS THAN ZERO")
    return errors
end

# The cell of record `i` as MF6 prints it (`noder_to_string`).
_record_cell(pkg, i) = _shape_string(cellid(pkg.grid, Int(pkg.conn.nodeuser[pkg.nodelist_host[i]]) - Int(pkg.uoffset)))

function _throw_record_errors(pkg, errors)
    isempty(errors) || throw(MF6InputError(pkg.spec.file, 0, "$(pkg.spec.name): " * join(errors, "\n")))
    return nothing
end

"""
    head_columns(::BoundaryKind) -> Tuple of Int

The columns of `bound` that hold heads or elevations; they are stored as offsets from the
cell reference (PLAN.md section 3.4).
"""
head_columns(::BoundaryKind) = ()

"""
    mult_column(::BoundaryKind) -> Int

The column of `bound` that the MULTIPLIER auxiliary variable (`AUXMULTNAME`) scales
(MF6's `iscloc`).
"""
mult_column(::BoundaryKind) = 1

"""
    check_boundary_spec(spec::BoundarySpec)

Throw `MF6UnsupportedError` for options of a stress package that the engine does not
support yet (MVR), `MF6InputError` for invalid EVT dimensions
(NSEG < 1, NSEG > 1 or SURF_RATE_SPECIFIED with READASARRAYS) and `ArgumentError` for
kinds without a formulation.
"""
function check_boundary_spec(spec::BoundarySpec{K}) where {K}
    K in (:CHD, :WEL, :RCH, :GHB, :RIV, :DRN, :EVT, :CNC, :SRC) ||
        throw(ArgumentError("$(spec.name): boundary package $K has no engine formulation yet"))
    spec.mover && throw(MF6UnsupportedError(spec.file, "unsupported: MOVER option of $(spec.name)"))
    if K === :WEL
        # gwf-wel.f90 `source_options` (AUTO_FLOW_REDUCE since T6.1; its CSV output since
        # T6.17, src/output/csv.jl).
        spec.auto_flow_reduce <= 0 && spec.flow_reduction_length && spec.auto_flow_reduce != 0 && throw(
            MF6InputError(
                spec.file, 0,
                "An AUTO_FLOW_REDUCTION value less than or equal to zero cannot be specified if the FLOW_REDUCTION_LENGTH option is specified.",
            ),
        )
    end
    K === :EVT && _check_evt_spec(spec)
    return nothing
end

"""
    BoundaryPackage{K, T}(backend, spec::BoundarySpec{K}, conn::Connectivity, dis::AbstractDisSpec)
    BoundaryPackage(backend, T, spec, conn, dis)

A stress package of kind `K` on the device in precision `T` (PLAN.md section 3.4). Arrays
are allocated for `maxbound` records (NCPL for READASARRAYS) and filled by
`apply_period!`.

Device arrays: `nodelist` (reduced node per record, 0 when the record has no cell),
`bound` `(ncol, maxbound)` (multiplier applied, head-like columns as offsets), `hcof`,
`rhs`, `simvals`; `nodeptr` `(nodes + 1)` and `noderec` `(maxbound)`, the node→record CSR
map (records of node `n` are `noderec[nodeptr[n]:nodeptr[n+1]-1]`, in record order). CHD and CNC
also have `ratein` and `rateout` (`calc_chd_rate`; empty for other kinds).

Host fields: `spec`, `nbound`, `iblock` (index of the PERIOD block in force, 0 before the
first one), `nodelist_host`, `bound_user` (the values as given: absolute, before the
multiplier; what the stepping API reads and writes, see `bound_user!` and `set_bound!`), `boundname`,
`bound_version` (incremented whenever the values change: new period data or a stepping
API write), `user_stale` (`bound_user` not yet filled from the PERIOD block in force: read
it with `bound_user!`), `staging` (`(ncol, maxbound)` in `T`: the values copied to `bound`, registered
with `pin_memory!`, whose result is kept in `pinned`), `nodeptr_host` / `noderec_host` (the
node→record map on the host), `rrec` / `rrec_for` (the reference `r[nodelist[i]]` per
record, 0 without a cell, for heads of the packages with head-like columns, and the `r` it
was taken from; `nothing` after the cells change), `tsblock` (T6.3: the working copy of
the PERIOD block in force when it has time-series values, `nothing` otherwise) and
`tswindow` (the time step `(t0, t1)` its series values are for), `icelltype` (T6.1: NPF
ICELLTYPE by reduced node for the cell-bottom checks of `*_ck`, empty when not given),
`moved` (T6.1: a RCH/EVT record is on another cell than given, `highest_active`, or an SRC record, T9.4) and
`uoffset` (T6.6: in a multi-model solution, the model's first user node minus one in the
solution's numbering, keyword `uoffset`; 0 otherwise), `device_written` (T6.9: `bound` was
written on the device through `device_bound!` since it was last staged in full from the host)
`tsscatter` (T6.9: the entries of `bound` linked to time series in the block in force,
host and device index and value buffers, built on first use; `nothing` otherwise) and
`nocheck` (T6.10: the simulation option NOCHECK, set by `initialize`; skips the `bnd_ck`
checks of `check_records`, i.e. all but EVT's `check_pxdp`, and the RIV part of the
device BOUND check; `false` on construction) and `aux_version` (T9.14: the number of `set_aux!` calls).
`bound_values(pkg, r)` gives the Float64 values of `bound`.
"""
mutable struct BoundaryPackage{K, T <: AbstractFloat, VI <: AbstractVector{Int32}, VT <: AbstractVector{T}, MT <: AbstractMatrix{T}}
    const spec::BoundarySpec{K}
    const conn::Connectivity
    const grid::GridDims
    const nodelist::VI
    const bound::MT
    const hcof::VT
    const rhs::VT
    const simvals::VT
    const ratein::VT
    const rateout::VT
    const nodeptr::VI
    const noderec::VI
    nbound::Int
    iblock::Int
    const nodelist_host::Vector{Int32}
    const bound_user::Matrix{Float64}
    const boundname::Vector{String}
    bound_version::Int
    user_stale::Bool
    const staging::Matrix{T}
    const pinned::Any
    const nodeptr_host::Vector{Int32}
    const noderec_host::Vector{Int32}
    const rrec::Vector{Float64}
    rrec_for::Union{Nothing, Vector{Float64}}
    tsblock::Union{Nothing, PeriodList, ArrayPeriod}
    tswindow::NTuple{2, Float64}
    const icelltype::Vector{Int32}
    moved::Bool
    const uoffset::Int32
    device_written::Bool
    tsscatter::Any
    nocheck::Bool
    aux_version::Int
end

# The staging buffer of `bound` on the host, and the result of `pin_memory!` (kept so the
# registration lives as long as the package).
function _staging_buffer(backend::Backend, ::Type{T}, ncol, maxbound) where {T}
    staging = zeros(T, ncol, maxbound)
    pinned = isempty(staging) ? nothing : pin_memory!(backend, staging)
    return staging, pinned
end

function BoundaryPackage{K, T}(
        backend::Backend, spec::BoundarySpec{K}, conn::Connectivity, dis::AbstractDisSpec;
        icelltype::AbstractVector{<:Integer} = Int32[], uoffset::Integer = 0,
    ) where {K, T <: AbstractFloat}
    check_boundary_spec(spec)
    grid = grid_dims(dis)
    maxbound = spec.readasarrays ? prod(grid.mshape[2:end]) : Int(spec.maxbound)
    ncol = length(bound_layout(BoundaryKind{K}(), spec))
    zi(n) = KernelAbstractions.zeros(backend, Int32, n)
    zt(dims...) = KernelAbstractions.zeros(backend, T, dims...)
    nchd = K in (:CHD, :CNC) ? maxbound : 0
    staging, pinned = _staging_buffer(backend, T, ncol, maxbound)
    return BoundaryPackage(
        spec, conn, grid, zi(maxbound), zt(ncol, maxbound), zt(maxbound), zt(maxbound), zt(maxbound),
        zt(nchd), zt(nchd), KernelAbstractions.ones(backend, Int32, conn.nodes + 1), zi(maxbound), 0, 0,
        zeros(Int32, maxbound), zeros(Float64, ncol, maxbound), String[], 0, false, staging, pinned,
        zeros(Int32, conn.nodes + 1), zeros(Int32, maxbound),
        zeros(isempty(head_columns(BoundaryKind{K}())) ? 0 : maxbound), nothing, nothing, (NaN, NaN),
        Vector{Int32}(icelltype), false, Int32(uoffset), false, nothing, false, 0,
    )
end

BoundaryPackage(backend::Backend, ::Type{T}, spec::BoundarySpec{K}, conn::Connectivity, dis::AbstractDisSpec; kw...) where {K, T} =
    BoundaryPackage{K, T}(backend, spec, conn, dis; kw...)

# Adapt (e.g. `adapt(backend, pkg)`): the device arrays move; the host period state is
# copied, so the two packages can take different periods (with a new staging buffer,
# pinned for the target backend).
function Adapt.adapt_structure(to, p::BoundaryPackage)
    bound = adapt(to, p.bound)
    staging, pinned = _staging_buffer(get_backend(bound), eltype(bound), size(p.staging)...)
    copyto!(staging, p.staging)
    return BoundaryPackage(
        p.spec, p.conn, p.grid, adapt(to, p.nodelist), bound, adapt(to, p.hcof), adapt(to, p.rhs),
        adapt(to, p.simvals), adapt(to, p.ratein), adapt(to, p.rateout), adapt(to, p.nodeptr), adapt(to, p.noderec),
        p.nbound, p.iblock, copy(p.nodelist_host), copy(p.bound_user), copy(p.boundname), p.bound_version, p.user_stale,
        staging, pinned, copy(p.nodeptr_host), copy(p.noderec_host), copy(p.rrec), p.rrec_for,
        isnothing(p.tsblock) ? nothing : _ts_working_copy(p.tsblock), p.tswindow, p.icelltype, p.moved, p.uoffset,
        p.device_written, nothing, p.nocheck, p.aux_version,
    )
end

boundary_kind(::BoundaryPackage{K}) where {K} = K
Base.eltype(::BoundaryPackage{K, T}) where {K, T} = T
Base.show(io::IO, p::BoundaryPackage{K, T}) where {K, T} =
    print(io, "BoundaryPackage{:", K, ", ", T, "}(\"", p.spec.name, "\", ", p.nbound, " of ", length(p.nodelist_host), " records)")

# ---------------------------------------------------------------------------------------
# Period data (host)
# ---------------------------------------------------------------------------------------

"""
    highest_active(conn::Connectivity, n, ibound, lastuser = conn.nodesuser) -> Int

The highest active cell at or below reduced node `n` (`highest_active` in
DiscretizationBase.f90): follow the vertical connections (`ihc == 0`) downward from `n`
while `ibound` is 0. Returns the bottom cell of the column when all are inactive. T9.10: in the
connectivity of a multi-model solution, `lastuser` is the last user node of the model: MF6
follows the connections of the model, not those of an exchange with a model below.
"""
function highest_active(conn::Connectivity, n::Integer, ibound::AbstractVector{<:Integer}, lastuser::Integer = conn.nodesuser)
    n = Int(n)
    while true
        next = 0
        for ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
            m = conn.ja[ii]
            if conn.ihc[conn.jas[ii]] == 0 && m > n && conn.nodeuser[m] <= lastuser
                next = m
                break
            end
        end
        next == 0 && return n  # bottom cell
        n = next
        ibound[n] != 0 && return n
    end
    return
end

# The reduced node of user node `nu` (0 when the cell is not in the reduced grid).
_reduced(conn::Connectivity, nu::Integer) = (nu < 1 || nu > conn.nodesuser) ? Int32(0) : max(conn.nodereduced[nu], Int32(0))
# T6.6: a package of a model in a multi-model solution has the solution's connectivity and
# the model's first user node minus one (`uoffset`); its cells are the model's user nodes.
_reduced(pkg::BoundaryPackage, nu::Integer) = nu < 1 ? Int32(0) : _reduced(pkg.conn, nu + pkg.uoffset)

# Period data (T4.6). A new PERIOD block is applied in at most three host passes:
#
# 1. the cells (`_period_nodes!`: cellid → reduced node, then the node→record map,
#    `_upload_structure!`), only when the block's cells differ from those in force;
# 2. the checks (`check_records`) on the values with the multiplier applied;
# 3. one fused pass that reads the values straight from the PERIOD block, applies the
#    multiplier and the offsets in Float64, casts to `T` into the (pinned) staging buffer,
#    and one `copyto!` of it to `bound` (`_stage_bound!`).
#
# `bound_user` (the values as given, for the stepping API) is filled from the block only
# when it is asked for (`bound_user!`), so period data without the stepping API do not
# copy the values twice.

"""
    BoundSource <: AbstractMatrix{Float64}

Lazy host view of the `bound` values of a package's records `(ncol, n)` in Float64,
before the offsets: column `c` is row `rows[c]` of `mats[c]` (a list PERIOD block's
`bound` or `auxvar`, an array period's values, or `bound_user`), or the constant
`consts[c]` when `rows[c] == 0`. With `aux`, the MULTIPLIER (`aux[imult, i]`) is applied to
column `mcol` (`bnd_rp`, `cond_mult`). What the `check_records` hooks see.
"""
struct BoundSource{N, A <: Union{Nothing, Matrix{Float64}}} <: AbstractMatrix{Float64}
    mats::NTuple{N, Matrix{Float64}}
    rows::NTuple{N, Int}
    consts::NTuple{N, Float64}
    n::Int
    aux::A
    imult::Int
    mcol::Int
end
BoundSource(mats::AbstractVector, rows::AbstractVector, consts::AbstractVector, n, aux, imult, mcol) =
    BoundSource(Tuple(mats), Tuple(rows), Tuple(consts), n, aux, imult, mcol)
Base.size(b::BoundSource{N}) where {N} = (N, b.n)
Base.@propagate_inbounds function Base.getindex(b::BoundSource, c::Int, i::Int)
    k = b.rows[c]
    v = k == 0 ? b.consts[c] : b.mats[c][k, i]
    (b.aux !== nothing && c == b.mcol) && (v *= b.aux[b.imult, i])
    return v
end
_unmultiplied(b::BoundSource, c, i) = (k = b.rows[c]; k == 0 ? b.consts[c] : b.mats[c][k, i])
_multiplier(b::BoundSource, i) = b.aux === nothing ? 1.0 : b.aux[b.imult, i]

# The PERIOD block in force: its working copy with the time-series values of the current
# step when it has time series (T6.3), else the block itself. Needs `pkg.iblock > 0`.
_block_data(pkg::BoundaryPackage) = isnothing(pkg.tsblock) ? pkg.spec.periods.data[pkg.iblock] : pkg.tsblock

# The MULTIPLIER aux values of the PERIOD block in force (`(naux, n)`), or `nothing`.
function _mult_aux(pkg::BoundaryPackage)
    imult = Int(pkg.spec.auxmultcol)
    (imult > 0 && pkg.iblock > 0) || return nothing
    return _block_data(pkg).auxvar::Matrix{Float64}
end

# A `BoundSource` for the values of `pkg` (`mult`: with the multiplier): from the PERIOD
# block in force while `bound_user` is stale, else from `bound_user`.
function _bound_source(pkg::BoundaryPackage{K}; mult::Bool = true) where {K}
    ncol = size(pkg.bound_user, 1)
    aux = mult ? _mult_aux(pkg) : nothing
    imult = Int(pkg.spec.auxmultcol)
    mcol = mult_column(BoundaryKind{K}())
    if !pkg.user_stale
        return BoundSource(fill(pkg.bound_user, ncol), collect(1:ncol), zeros(ncol), size(pkg.bound_user, 2), aux, imult, mcol)
    end
    spec = pkg.spec
    data = _block_data(pkg)
    mats = Vector{Matrix{Float64}}(undef, ncol)
    rows = zeros(Int, ncol)
    consts = zeros(ncol)
    for (c, src) in enumerate(bound_layout(BoundaryKind{K}(), spec))
        if src isa Float64
            mats[c] = pkg.bound_user   # unused
            consts[c] = src
        elseif src[1] === :aux
            mats[c] = data.auxvar
            rows[c] = src[2]
        elseif data isa PeriodList
            col = list_column(spec.schema, src[1])
            isnothing(col) && throw(ArgumentError("$(spec.name): no column $(src[1]) in the list schema"))
            mats[c] = data.bound
            rows[c] = col.first + src[2] - 1
        else
            v = (data::ArrayPeriod).values[src[1]]
            mats[c] = reshape(v, 1, length(v))   # shares the memory
            rows[c] = 1
        end
    end
    return BoundSource(mats, rows, consts, pkg.nbound, aux, imult, mcol)
end

"""
    bound_user!(pkg::BoundaryPackage) -> Matrix{Float64}

`pkg.bound_user` (the values as given: absolute, before the multiplier, `(ncol,
maxbound)`), filled from the PERIOD block in force first if a new block was applied since
(T4.6: `apply_period!` reads the values from the block directly). Get it through this
function before reading or changing `bound_user`, then call `set_bound!`.
"""
function bound_user!(pkg::BoundaryPackage)
    pkg.user_stale || return pkg.bound_user
    _fill_user!(pkg.bound_user, _bound_source(pkg; mult = false))
    pkg.user_stale = false
    return pkg.bound_user
end

function _fill_user!(user, b::BoundSource)
    @inbounds for i in 1:b.n, c in 1:size(b, 1)
        user[c, i] = b[c, i]
    end
    return user
end

# ---------------------------------------------------------------------------------------
# Time series (T6.3)
# ---------------------------------------------------------------------------------------

_has_time_series(p::PeriodList) = !isempty(p.ts)
_has_time_series(a::ArrayPeriod) = !isempty(a.tas)

# A copy of a PERIOD block whose time-series entries can be written: the value matrices
# (and arrays) that hold linked entries are copied, the rest is shared with the spec.
function _ts_working_copy(p::PeriodList)
    aux = any(r -> r.aux, p.ts)
    return PeriodList(p.nodeu, copy(p.bound), aux ? copy(p.auxvar) : p.auxvar, p.boundname, p.ts)
end

function _ts_working_copy(a::ArrayPeriod)
    values = copy(a.values)
    aux = false
    for name in keys(a.tas)
        haskey(values, name) ? (values[name] = copy(values[name])) : (aux = true)
    end
    return ArrayPeriod(a.layer, values, aux ? copy(a.auxvar) : a.auxvar, a.tas, a.given)
end

function _series(spec::BoundarySpec, name::Symbol, d::Dict)
    s = get(d, name, nothing)
    isnothing(s) && throw(MF6InputError(spec.file, 0, "$(spec.name): time series \"$name\" not found in the TS6/TAS6 files of the package"))
    return s
end

# Write the series values for the step `(t0, t1)` into the working copy (tsmgr_ad: every
# link gets `GetValue(totimc, totimc + delt)`; tasmgr_ad: `GetAverageValues`).
function _eval_time_series!(spec::BoundarySpec, p::PeriodList, (t0, t1))
    for r in p.ts
        v = ts_value(_series(spec, r.name, spec.timeseries), t0, t1)
        (r.aux ? p.auxvar : p.bound)[r.col, r.row] = v
    end
    return p
end

function _eval_time_series!(spec::BoundarySpec, a::ArrayPeriod, (t0, t1))
    for (name, tname) in a.tas
        s = _series(spec, tname, spec.timearrayseries)
        if haskey(a.values, name)
            tas_values!(a.values[name], s, t0, t1)
        else
            iaux = findfirst(==(name), spec.auxnames)
            tas_values!(view(a.auxvar, iaux, :), s, t0, t1)
        end
    end
    return a
end

# The column of `bound` (and `bound_user`) that holds list row `row` of `bound` (`aux =
# false`) or of `auxvar` (`aux = true`), or the array `name`; 0 when none does.
function _user_column(pkg::BoundaryPackage{K}, aux::Bool, row::Integer) where {K}
    for (c, src) in enumerate(bound_layout(BoundaryKind{K}(), pkg.spec))
        src isa Float64 && continue
        if src[1] === :aux
            aux && src[2] == row && return c
        elseif !aux
            col = list_column(pkg.spec.schema, src[1])
            !isnothing(col) && col.first + src[2] - 1 == row && return c
        end
    end
    return 0
end

function _user_column(pkg::BoundaryPackage{K}, name::AbstractString) where {K}
    iaux = findfirst(==(name), pkg.spec.auxnames)
    for (c, src) in enumerate(bound_layout(BoundaryKind{K}(), pkg.spec))
        src isa Float64 && continue
        if isnothing(iaux)
            src[1] == name && return c
        else
            src[1] === :aux && src[2] == iaux && return c
        end
    end
    return 0
end

# After a stepping API write (`bound_user` in force, not stale): the time-series entries
# overwrite the written values of their columns, as MF6's time-series links overwrite
# their elements at every time step.
function _ts_to_user!(pkg::BoundaryPackage, p::PeriodList)
    for r in p.ts
        c = _user_column(pkg, r.aux, r.col)
        c > 0 && (pkg.bound_user[c, r.row] = (r.aux ? p.auxvar : p.bound)[r.col, r.row])
    end
    return nothing
end

function _ts_to_user!(pkg::BoundaryPackage, a::ArrayPeriod)
    for name in keys(a.tas)
        c = _user_column(pkg, name)
        c > 0 || continue
        iaux = findfirst(==(name), pkg.spec.auxnames)
        src = isnothing(iaux) ? a.values[name] : view(a.auxvar, iaux, :)
        for i in 1:pkg.nbound
            pkg.bound_user[c, i] = src[i]
        end
    end
    return nothing
end

"""
    advance_time_series!(pkg::BoundaryPackage, window, r) -> Bool

Evaluate the time series of the PERIOD block in force for the time step `window = (t0,
t1)` (`[totimc, totimc + delt]`, Float64; TimeSeriesManager.f90 `tsmgr_ad`,
TimeArraySeriesManager.f90 `tasmgr_ad`) and send the entries of `bound` linked to a series
to the device (multiplier and offsets from `r` in Float64, as period data; T6.3). Only those
entries are written (T6.9: as MF6's links overwrite only their own elements), so values
written on the device (`device_bound!`) in the other entries are kept. Returns `false`
(nothing done) when the block has no time series or was already evaluated for `window`.
The records are checked on the new values (`check_records`, T6.9: MF6 calls `bnd_ck` in
every `gwf_ad`, after `idm_ts_advance` has set the step's series values). After a stepping
API write, the series entries replace the written values of their columns.
"""
function advance_time_series!(pkg::BoundaryPackage, window::NTuple{2, Float64}, r::AbstractVector{Float64})
    blk = pkg.tsblock
    (isnothing(blk) || !_has_time_series(blk) || pkg.tswindow == window) && return false
    _eval_time_series!(pkg.spec, blk, window)
    pkg.tswindow = window
    pkg.user_stale || _ts_to_user!(pkg, blk)
    pkg.bound_version += 1
    _check_records!(pkg, pkg.nbound)
    _stage_linked!(pkg, r)
    return true
end

# The linear indices into `bound` (column-major `(ncol, maxbound)`) of the entries that a
# time series of the block in force sets (T6.9): a linked list value or array, and the
# multiplied column of a record whose MULTIPLIER aux is linked. Sorted, unique.
function _linked_entries(pkg::BoundaryPackage{K}, blk) where {K}
    ncol = size(pkg.bound_user, 1)
    imult = Int(pkg.spec.auxmultcol)
    mcol = mult_column(BoundaryKind{K}())
    idx = Int32[]
    add(c, i) = (c > 0 && i <= pkg.nbound) && push!(idx, Int32((i - 1) * ncol + c))
    if blk isa PeriodList
        for t in blk.ts
            add(_user_column(pkg, t.aux, t.col), t.row)
            (t.aux && t.col == imult) && add(mcol, t.row)
        end
    else
        for name in keys(blk.tas)
            c = _user_column(pkg, name)
            ismult = imult > 0 && name == pkg.spec.auxnames[imult]
            for i in 1:pkg.nbound
                add(c, i)
                ismult && add(mcol, i)
            end
        end
    end
    return unique!(sort!(idx))
end

@kernel function bound_scatter_kernel!(bound, @Const(idx), @Const(vals))
    k = @index(Global)
    @inbounds bound[idx[k]] = vals[k]
end

@kernel function bound_shift_kernel!(bound, @Const(idx), @Const(vals))
    k = @index(Global)
    @inbounds bound[idx[k]] += vals[k]
end

# `bound[idx] = vals` (`shift`: `bound[idx] += vals`) on the device, for host index and
# value vectors.
function _scatter_bound!(bound::AbstractMatrix{T}, idx::AbstractVector{Int32}, vals::AbstractVector{T}; shift::Bool = false) where {T}
    isempty(idx) && return bound
    backend = get_backend(bound)
    di = _device_copy(backend, idx)
    dv = _device_copy(backend, vals)
    _scatter_bound!(bound, di, dv, shift)
    return bound
end

function _scatter_bound!(bound, di, dv, shift::Bool)
    backend = get_backend(bound)
    kernel = shift ? bound_shift_kernel!(backend, _WG) : bound_scatter_kernel!(backend, _WG)
    kernel(bound, di, dv; ndrange = length(di))
    return bound
end

# Stage the time-series entries of `bound` (T6.9): values as `_stage_bound!` computes them
# (Float64 multiplier and offsets, one cast), scattered to the device. The index buffers
# are kept per block (`tsscatter`).
function _stage_linked!(pkg::BoundaryPackage{K, T}, r::AbstractVector{Float64}) where {K, T}
    pkg.nbound == 0 && return pkg
    if isnothing(pkg.tsscatter)
        idx = _linked_entries(pkg, pkg.tsblock)
        backend = get_backend(pkg.bound)
        pkg.tsscatter = (idx, _device_copy(backend, idx), zeros(T, length(idx)), KernelAbstractions.zeros(backend, T, length(idx)))
    end
    idx, di, vals, dv = pkg.tsscatter
    isempty(idx) && return pkg
    b = _bound_source(pkg)
    hcols = head_columns(BoundaryKind{K}())
    ncol = size(pkg.bound_user, 1)
    @inbounds for k in eachindex(idx)
        c = (idx[k] - 1) % ncol + 1
        i = (idx[k] - 1) ÷ ncol + 1
        vals[k] = T(_staged_value(b, hcols, pkg.nodelist_host, r, c, i))
    end
    copyto!(dv, vals)
    _scatter_bound!(pkg.bound, di, dv, false)
    return pkg
end

# Whether two PERIOD blocks of a package give the same cells (user nodes; array input: the
# same layer per cell column), so the reduced nodes and the node→record map carry over.
_same_cells(a::PeriodList, b::PeriodList) = a.nodeu === b.nodeu || a.nodeu == b.nodeu
_same_cells(a::ArrayPeriod, b::ArrayPeriod) = a.layer === b.layer || a.layer == b.layer
_same_cells(a, b) = false

# Fill `pkg.nodelist_host` from the cells of `data`; returns the number of records.
function _period_nodes!(pkg::BoundaryPackage, data::ArrayPeriod)
    nodeu = array_nodes(data, pkg.grid)
    n = length(nodeu)
    n <= length(pkg.nodelist_host) || throw(ArgumentError("$(pkg.spec.name): $n cells for $(length(pkg.nodelist_host)) records"))
    for i in 1:n
        pkg.nodelist_host[i] = _reduced(pkg, nodeu[i])
    end
    return n
end

function _period_nodes!(pkg::BoundaryPackage, p::PeriodList)
    spec = pkg.spec
    n = length(p.nodeu)
    n <= length(pkg.nodelist_host) ||
        throw(MF6InputError(spec.file, 0, "$(spec.name): $n records in a PERIOD block, but MAXBOUND is $(length(pkg.nodelist_host))"))
    for i in 1:n
        nd = _reduced(pkg, p.nodeu[i])
        # cellid_to_nlist (BoundaryPackageExt.f90): a list record in a cell outside the
        # reduced grid (IDOMAIN <= 0) is an error.
        nd > 0 || throw(MF6InputError(spec.file, 0, "$(spec.name): Cell is outside active grid domain (user node $(p.nodeu[i]))."))
        pkg.nodelist_host[i] = nd
    end
    return n
end

# Record i of the staging pass, column c: the multiplier (Float64, in `b`), then the offset
# from the reference of the record's cell (`to_offsets`: `v − r[n]`; records without a cell
# keep their value). The caller casts to T once.
Base.@propagate_inbounds function _staged_value(b::BoundSource, hcols, nodes, r, c, i)
    v = b[c, i]
    if c in hcols
        nd = nodes[i]
        nd > 0 && (v = v - r[nd])
    end
    return v
end

"""
    bound_values(pkg::BoundaryPackage, r) -> Matrix{Float64}

The `bound` of the records in force `(ncol, nbound)` in Float64 before the cast to `T`: the
MULTIPLIER aux variable applied and the head-like columns as offsets from `r`. What
`apply_period!` and `set_bound!` cast and copy to the device (allocates; for inspection
and tests).
"""
function bound_values(pkg::BoundaryPackage{K}, r::AbstractVector{Float64}) where {K}
    b = _bound_source(pkg)
    hcols = head_columns(BoundaryKind{K}())
    return Float64[_staged_value(b, hcols, pkg.nodelist_host, r, c, i) for c in axes(pkg.bound_user, 1), i in 1:pkg.nbound]
end

# Records i in `range`: staging[:, i] = T(multiplier and offsets of record i), with the
# record references `rrec` (`r[nodes[i]]`, 0 without a cell: `v − 0.0 == v`, so this is
# `_staged_value`).
function _stage_range!(staging::AbstractMatrix{T}, b::BoundSource{N}, hcols, rrec, range) where {T, N}
    @inbounds for i in range
        ref = isempty(hcols) ? 0.0 : rrec[i]
        for c in 1:N
            v = b[c, i]
            c in hcols && (v -= ref)
            staging[c, i] = T(v)
        end
    end
    return nothing
end

# The matrix whose first `ncol·n` values are `bound` as it is, when no pass is needed:
# `T == Float64`, no multiplier, no head-like columns and one source matrix with exactly
# the columns of `bound` (e.g. RCH and WEL lists in `:double`); otherwise `nothing`.
function _direct_source(::Type{T}, b::BoundSource{N}, hcols) where {T, N}
    (T === Float64 && b.aux === nothing && isempty(hcols)) || return nothing
    m = b.mats[1]
    size(m, 1) == N || return nothing
    for c in 1:N
        (b.mats[c] === m && b.rows[c] == c) || return nothing
    end
    return m
end

# The record references `pkg.rrec[1:nbound]` for `r` (recomputed when the cells or `r`
# changed).
function _record_refs!(pkg::BoundaryPackage{K}, r::AbstractVector{Float64}) where {K}
    isempty(head_columns(BoundaryKind{K}())) && return pkg.rrec
    pkg.rrec_for === r && return pkg.rrec
    for i in 1:pkg.nbound
        nd = pkg.nodelist_host[i]
        pkg.rrec[i] = nd > 0 ? r[nd] : 0.0
    end
    pkg.rrec_for = r
    return pkg.rrec
end

# Records per task of the threaded staging pass.
const STAGING_CHUNK = 1 << 16

# The fused host pass for the records in force (Float64 multiplier and offsets, one cast to
# T, into the preallocated staging buffer; threaded when Julia has threads), then one
# `copyto!` of the `ncol·nbound` values to the device. Elementwise, so the result does not
# depend on the number of threads.
function _stage_bound!(pkg::BoundaryPackage{K, T}, r::AbstractVector{Float64}) where {K, T}
    n = pkg.nbound
    n == 0 && return pkg
    # A copy from pinned memory may still be in flight: wait before overwriting the buffer.
    isnothing(pkg.pinned) || KernelAbstractions.synchronize(get_backend(pkg.bound))
    b = _bound_source(pkg)
    hcols = head_columns(BoundaryKind{K}())
    m = _direct_source(T, b, hcols)
    if isnothing(m)
        _stage_records!(pkg.staging, b, hcols, _record_refs!(pkg, r), n)
        m = pkg.staging
    end
    copyto!(pkg.bound, 1, m, 1, size(pkg.staging, 1) * n)
    pkg.device_written = false
    return pkg
end

function _stage_records!(staging, b::BoundSource, hcols, rrec, n)
    if Threads.nthreads() > 1 && n > 2STAGING_CHUNK
        Threads.@threads for k in 1:cld(n, STAGING_CHUNK)
            _stage_range!(staging, b, hcols, rrec, ((k - 1) * STAGING_CHUNK + 1):min(k * STAGING_CHUNK, n))
        end
    else
        _stage_range!(staging, b, hcols, rrec, 1:n)
    end
    return nothing
end

"""
    apply_period!(pkg::BoundaryPackage, kper, r; ibound = nothing, window = nothing) -> Bool

Apply the period data of stress period `kper` (`bnd_rp`): the last PERIOD block with
number `<= kper` (no block yet: no records). When that block is already in force nothing
changes and `false` is returned. Otherwise, on the host in Float64: convert cellids to
reduced nodes, take the columns of `bound` from the block (`bound_layout`), apply the
MULTIPLIER auxiliary variable, check the records (`check_records`: `riv_ck`, `drn_ck`,
`check_pxdp`), for RCH and EVT without FIXED_CELL move each record whose cell has
`ibound == 0` to the highest active cell below (`rch_cf`, `evt_cf`, `highest_active`), and
convert the head-like columns to offsets from the references `r` of the (moved) cell
(`to_offsets`; `ibound` is the host IBOUND by reduced node, `nothing` when every cell
is active). Then cast to `T`, copy to the device and rebuild the node→record map.
Returns `true`.

When the new block has the same cells as the block in force (array input with the same
layers; ModflowCoupling changing only the values), the reduced nodes, the highest-active
moves and the node→record map carry over and only `bound` is copied (T4.6); the records
are still checked. This fast path is not taken for RCH and EVT without FIXED_CELL when an
`ibound` is given. `bound_user` is filled from the block on demand (`bound_user!`).

A block with time-series values (`TsRef`s, TIMEARRAYSERIES; T6.3) is applied through a
working copy whose linked entries hold the series values for the time step `window =
(t0, t1)` (required then; an `ArgumentError` without it), before the checks; later steps
of the periods it is in force update them with `advance_time_series!`.
"""
function apply_period!(
        pkg::BoundaryPackage, kper::Integer, r::AbstractVector{Float64};
        ibound::Union{Nothing, AbstractVector{<:Integer}} = nothing, window::Union{Nothing, NTuple{2, Float64}} = nothing,
    )
    return _apply_period!(pkg, kper, r, ibound, window) !== :unchanged
end

# `apply_period!`; returns `:unchanged` (block in force), `:values` (same cells, new
# values) or `:structure` (new cells: nodes and the node→record map rebuilt).
function _apply_period!(pkg::BoundaryPackage{K, T}, kper::Integer, r::AbstractVector{Float64}, ibound, window = nothing) where {K, T}
    length(r) == pkg.conn.nodes || throw(ArgumentError("apply_period!: length(r) = $(length(r)), expected $(pkg.conn.nodes)"))
    ib = period_block(pkg.spec.periods, kper)
    ib == pkg.iblock && return :unchanged
    spec = pkg.spec
    moves = K in (:RCH, :EVT) && !spec.fixed_cell && !isnothing(ibound)
    data = ib == 0 ? nothing : spec.periods.data[ib]
    # Time series (T6.3): a working copy of the block with the values of this time step.
    pkg.tsblock = nothing
    pkg.tswindow = (NaN, NaN)
    pkg.tsscatter = nothing
    if !isnothing(data) && _has_time_series(data)
        isnothing(window) &&
            throw(ArgumentError("apply_period!: $(spec.name) has time-series values in period $kper: give the time step as `window = (t0, t1)`"))
        # MF6 reads list values in `idm_rp`, before `tdis_set_timestep`: a linked element
        # first gets `GetValue(totimsav, totim)` (read_value_or_time_series), at the first
        # step `get_value_at_time(0)`, an error for a series without a value at time 0.
        if data isa PeriodList && window[1] == 0.0
            foreach(r -> ts_value(_series(spec, r.name, spec.timeseries), 0.0, 0.0), data.ts)
        end
        pkg.tsblock = _eval_time_series!(spec, _ts_working_copy(data), window)
        pkg.tswindow = window
    end
    # T6.1: not after a block whose records were moved (`highest_active`), whose nodes are
    # not those of the cells given.
    same = !moves && !pkg.moved && ib > 0 && pkg.iblock > 0 && _same_cells(spec.periods.data[pkg.iblock], data)
    n = same ? pkg.nbound : isnothing(data) ? 0 : _period_nodes!(pkg, data)
    empty!(pkg.boundname)
    data isa PeriodList && append!(pkg.boundname, data.boundname)
    pkg.bound_version += 1
    pkg.iblock = ib
    pkg.nbound = n
    pkg.user_stale = !isnothing(data)
    _check_records!(pkg, n)
    same || (pkg.moved = false)
    moves && _move_records!(pkg, ibound)
    same || (_upload_structure!(pkg); pkg.rrec_for = nothing)
    _stage_bound!(pkg, r)
    return same ? :values : :structure
end

# RCH/EVT (`rch_cf`, `evt_cf`): records in a cell with IBOUND 0 move to the highest active
# cell below; sets `pkg.moved` when one did.
function _move_records!(pkg::BoundaryPackage, ibound)
    nodes = pkg.nodelist_host
    lastuser = pkg.uoffset + prod(pkg.grid.mshape)
    for i in 1:pkg.nbound
        nd = nodes[i]
        if nd > 0 && ibound[nd] == 0
            nodes[i] = highest_active(pkg.conn, nd, ibound, lastuser)
            pkg.moved |= nodes[i] != nd
        end
    end
    return pkg
end

"""
    move_to_highest_active!(pkg::BoundaryPackage, ibound, r) -> Bool

Re-place the records of a RCH or EVT package without FIXED_CELL after IBOUND changed (T6.1;
`rch_cf`/`evt_cf` start from the cells given, `nodesontop`, and move a record in a cell with
IBOUND 0 to the highest active cell below, `highest_active`). When a record changes cell,
the node list and the node→record map are uploaded. The values of `bound` stay (T6.9): only
the head-like columns (EVT surface) of the moved records change, to offsets from the
reference of the new cell; restaged from the host values, or, when `bound` was written on
the device (`device_bound!`), shifted on the device by the difference of the two
references, so the device values are kept. Returns whether a record moved.
"""
function move_to_highest_active!(pkg::BoundaryPackage{K, T}, ibound::AbstractVector{<:Integer}, r::AbstractVector{Float64}) where {K, T}
    (K in (:RCH, :EVT) && !pkg.spec.fixed_cell && pkg.nbound > 0 && pkg.iblock > 0) || return false
    old = pkg.nodelist_host[1:pkg.nbound]
    _period_nodes!(pkg, _block_data(pkg))
    pkg.moved = false
    _move_records!(pkg, ibound)
    view(pkg.nodelist_host, 1:pkg.nbound) == old && return false
    _upload_structure!(pkg)
    pkg.rrec_for = nothing
    hcols = head_columns(BoundaryKind{K}())
    isempty(hcols) && return true
    if pkg.device_written
        ncol = size(pkg.bound_user, 1)
        idx = Int32[]
        vals = T[]
        for i in 1:pkg.nbound
            nold, nnew = old[i], pkg.nodelist_host[i]
            nold == nnew && continue
            d = (nold > 0 ? r[nold] : 0.0) - (nnew > 0 ? r[nnew] : 0.0)
            for c in hcols
                push!(idx, Int32((i - 1) * ncol + c))
                push!(vals, T(d))
            end
        end
        _scatter_bound!(pkg.bound, idx, vals; shift = true)
    else
        _stage_bound!(pkg, r)
    end
    return true
end

"""
    set_bound!(pkg::BoundaryPackage, r) -> pkg

After a change of `pkg.bound_user` (the stepping API, `set_value` of `BOUND`; get the array
with `bound_user!`): apply the MULTIPLIER aux variable of the PERIOD block in force and
convert the head-like columns to offsets from `r`, exactly as `apply_period!` does for
period data (host, Float64), then cast to `T` and copy `bound` to the device (one fused
pass into the staging buffer and one copy). Records are not checked (`riv_ck` etc. run in
`apply_period!` and `advance_time_series!` only; MF6 runs them in every `gwf_ad`) and are not moved (RCH/EVT
keep their cells).
"""
function set_bound!(pkg::BoundaryPackage, r::AbstractVector{Float64})
    pkg.user_stale = false
    pkg.bound_version += 1
    _stage_bound!(pkg, r)
    return pkg
end

"""
    aux_values(pkg::BoundaryPackage) -> Matrix{Float64}

The auxiliary variables of the records `(naux, maxbound)` (T9.14, `AUXVAR_IDM` of the stepping API); 0 after the records in force.
"""
function aux_values(pkg::BoundaryPackage)
    a = zeros(length(pkg.spec.auxnames), length(pkg.nodelist_host))
    pkg.iblock > 0 && copyto!(view(a, :, 1:pkg.nbound), view(_block_data(pkg).auxvar, :, 1:pkg.nbound))
    return a
end

"""
    set_aux!(pkg::BoundaryPackage, x, r) -> pkg

Set the auxiliary variables to `x` `(naux, maxbound)` until new period data replace them (T9.14; a time series sets its own in every step). They go into a
working copy of the PERIOD block, not into the spec. Columns of `bound` that depend on them (MULTIPLIER, a value given as an auxiliary variable) are sent to
the device again, as `set_bound!` does. Before the first PERIOD block there are no records and nothing is done.
"""
function set_aux!(pkg::BoundaryPackage{K}, x::AbstractArray, r::AbstractVector{Float64}) where {K}
    pkg.iblock > 0 || return pkg
    bound_user!(pkg)
    p = _block_data(pkg)
    x = reshape(x, length(pkg.spec.auxnames), :)
    aux = copy(p.auxvar)
    copyto!(view(aux, :, 1:pkg.nbound), view(x, :, 1:pkg.nbound))
    pkg.tsblock = p isa PeriodList ? PeriodList(p.nodeu, p.bound, aux, p.boundname, p.ts) : ArrayPeriod(p.layer, p.values, aux, p.tas, p.given)
    pkg.aux_version += 1
    uses = pkg.spec.auxmultcol > 0
    for (c, src) in enumerate(bound_layout(BoundaryKind{K}(), pkg.spec))
        (src isa Float64 || src[1] !== :aux) && continue
        uses = true
        copyto!(view(pkg.bound_user, c, 1:pkg.nbound), view(aux, src[2], 1:pkg.nbound))
    end
    return uses ? set_bound!(pkg, r) : pkg
end

# The node→record map of the first `n` records of `nodelist` (reduced nodes, 0 without a
# cell): counting sort of the records by node; stable: record order within a node. `ptr` has
# `nodes + 1` entries, `rec` at least `n`.
function _node_records!(ptr::Vector{Int32}, rec::Vector{Int32}, nodelist::AbstractVector{Int32}, n::Integer)
    nodes = length(ptr) - 1
    fill!(ptr, Int32(0))
    fill!(rec, Int32(0))
    for i in 1:n
        nd = nodelist[i]
        nd > 0 && (ptr[nd + 1] += Int32(1))
    end
    ptr[1] = 1
    for nd in 1:nodes
        ptr[nd + 1] += ptr[nd]
    end
    # Fill: `ptr[nd]` advances to the end of node nd's range, then shift back.
    for i in 1:n
        nd = nodelist[i]
        nd > 0 || continue
        rec[ptr[nd]] = i
        ptr[nd] += Int32(1)
    end
    for nd in nodes:-1:2
        ptr[nd] = ptr[nd - 1]
    end
    ptr[1] = 1
    return nothing
end

# Copy the node list of `pkg` to the device and rebuild the node→record map, with the host
# buffers `nodeptr_host` and `noderec_host`.
function _upload_structure!(pkg::BoundaryPackage)
    _node_records!(pkg.nodeptr_host, pkg.noderec_host, pkg.nodelist_host, pkg.nbound)
    copyto!(pkg.nodelist, pkg.nodelist_host)
    copyto!(pkg.nodeptr, pkg.nodeptr_host)
    copyto!(pkg.noderec, pkg.noderec_host)
    return pkg
end

"""
    boundary_ibound(conn::Connectivity, packages, current = nothing) -> Vector{Int32}

The IBOUND array by reduced node for the boundary kernels: 1 for active cells and −1 for
constant-head cells (the nodes of the CHD packages among `packages`, `chd_rp`; in a transport
model the constant-concentration cells of CNC, `cnc_rp`). A cell given twice is an error
("Cell is already a constant head"). With
`current` (T6.1, the IBOUND in force), its dry cells (0) stay 0 unless they become constant
heads, and its constant-head cells become active (`chd_rp`).
"""
function boundary_ibound(conn::Connectivity, packages, current::Union{Nothing, AbstractVector{<:Integer}} = nothing)
    ibound = isnothing(current) ? ones(Int32, conn.nodes) : Int32[c < 0 ? Int32(1) : Int32(c) for c in current]
    for pkg in packages
        kind = boundary_kind(pkg)
        kind in (:CHD, :CNC) || continue
        twice = String[]
        for i in 1:pkg.nbound
            n = pkg.nodelist_host[i]
            n > 0 || continue
            if ibound[n] < 0
                kind === :CHD &&
                    throw(MF6InputError(pkg.spec.file, 0, "Cell is already a constant head (reduced node $n, user node $(conn.nodeuser[n]))."))
                push!(twice, "Cell is already a constant concentration: $(_record_cell(pkg, i))")
            end
            ibound[n] = -1
        end
        isempty(twice) || throw(MF6InputError(pkg.spec.file, 0, join(twice, "\n")))
    end
    return ibound
end

# ---------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------

"""
    formulate_record(kind, i, n, bound, h, area) -> (hcof, rhs)

`hcof` and `rhs` of record `i` in active cell `n` (the package `*_cf` routine), with the
current offset heads `h` and the cell areas `area`. Device-safe; one method per kind.
"""
function formulate_record end

"""
    newton_record(kind, i, n, bound, h, area) -> J

The Newton–Raphson term of record `i` in active cell `n` on the diagonal (the package `*_fn`
routine, T6.2; the right-hand side gets `J·h'`, so the residual does not change): 0 for
every kind except those of a Newton model with head-dependent terms (WEL
AUTO_FLOW_REDUCE, DRN AUXDEPTHNAME). Device-safe.
"""
@inline newton_record(kind, i, n, bound, h, area) = zero(eltype(bound))

@kernel function boundary_formulate_kernel!(hcof, rhs, kind, @Const(nodelist), @Const(bound), @Const(h), @Const(ibound), @Const(area))
    i = @index(Global)
    @inbounds begin
        n = nodelist[i]
        if n > 0 && ibound[n] > 0
            hc, r = formulate_record(kind, i, n, bound, h, area)
            hcof[i] = hc
            rhs[i] = r
        else
            # No cell, constant-head or inactive cell: no contribution (bnd_cf).
            hcof[i] = zero(eltype(hcof))
            rhs[i] = zero(eltype(rhs))
        end
    end
end

"""
    formulate!(pkg::BoundaryPackage, h, ibound, area) -> pkg

Compute `hcof` and `rhs` of every record (`bnd_cf` / `*_cf`) from the offset heads `h`,
the IBOUND array `ibound` (`boundary_ibound`) and the cell areas `area` (device arrays by
reduced node). Records in constant-head or inactive cells get zeros. `kind`: the record
kind (`record_kind`, e.g. WEL with AUTO_FLOW_REDUCE, T6.1).
"""
function formulate!(pkg::BoundaryPackage{K}, h, ibound, area; kind = BoundaryKind{K}()) where {K}
    pkg.nbound == 0 && return pkg
    backend = get_backend(pkg.hcof)
    boundary_formulate_kernel!(backend, _WG)(
        pkg.hcof, pkg.rhs, kind, pkg.nodelist, pkg.bound, h, ibound, area; ndrange = pkg.nbound,
    )
    return pkg
end

@kernel function boundary_add_kernel!(amat, b, @Const(idiag), @Const(hcof), @Const(rhs), @Const(nodeptr), @Const(noderec))
    n = @index(Global)
    @inbounds begin
        k1 = nodeptr[n]
        k2 = nodeptr[n + 1] - Int32(1)
        if k2 >= k1
            id = idiag[n]
            d = amat[id]
            s = b[n]
            for k in k1:k2
                i = noderec[k]
                d += hcof[i]
                s += rhs[i]
            end
            amat[id] = d
            b[n] = s
        end
    end
end

"""
    add_to_system!(amat, b, idiag, pkg::BoundaryPackage) -> amat

Add `hcof` to the diagonal `amat[idiag[n]]` and `rhs` to `b[n]` of every node with
records (`bnd_fc`), one work item per node, records in order. For MF6's CSR layout
`idiag = ia[1:nodes]`; for a separate diagonal vector `idiag = 1:nodes`.
"""
function add_to_system!(amat, b, idiag, pkg::BoundaryPackage)
    pkg.nbound == 0 && return amat
    backend = get_backend(b)
    boundary_add_kernel!(backend, _WG)(amat, b, idiag, pkg.hcof, pkg.rhs, pkg.nodeptr, pkg.noderec; ndrange = pkg.conn.nodes)
    return amat
end

# In Float32 with one rounding: with a large conductance the two terms nearly cancel.
@inline record_flow(hcof, rhs, h) = hcof * h - rhs
@inline record_flow(hcof::Float32, rhs::Float32, h::Float32) = fma(hcof, h, -rhs)

@kernel function boundary_simvals_kernel!(simvals, @Const(nodelist), @Const(hcof), @Const(rhs), @Const(h), @Const(ibound), remainder)
    i = @index(Global)
    @inbounds begin
        n = nodelist[i]
        q = zero(eltype(simvals))
        if n > 0 && ibound[n] > 0
            q = record_flow(hcof[i], rhs[i], h[n])
            remainder === nothing || (q += hcof[i] * remainder.low[n])
        end
        simvals[i] = q
    end
end

"""
    calc_simvals!(pkg::BoundaryPackage, h, ibound; remainder = nothing) -> pkg

The flow from the package into the model per record, `simvals[i] = hcof·h' − rhs`
(`bnd_cq_simrate`; equal to MF6's `hcof·h − rhs`, see the file header), zero in
constant-head and inactive cells. `remainder`: the [`Remainder`](@ref ModflowGPU.Remainder) of the heads. Not for CHD: use `calc_chd_rate!`.
"""
function calc_simvals!(pkg::BoundaryPackage{K}, h, ibound; remainder = nothing) where {K}
    K in (:CHD, :CNC) && throw(ArgumentError("calc_simvals!: $K flows come from calc_chd_rate!"))
    pkg.nbound == 0 && return pkg
    backend = get_backend(pkg.simvals)
    boundary_simvals_kernel!(backend, _WG)(pkg.simvals, pkg.nodelist, pkg.hcof, pkg.rhs, h, ibound, remainder; ndrange = pkg.nbound)
    return pkg
end

"""
    synchronize_boundaries(pkg::BoundaryPackage)

Wait for the kernels launched on the backend of `pkg`.
"""
synchronize_boundaries(pkg::BoundaryPackage) = KernelAbstractions.synchronize(get_backend(pkg.hcof))
