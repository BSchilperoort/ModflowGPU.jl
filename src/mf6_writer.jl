# MF6 input files from a `SimulationSpec` (for parity runs of built models with mf6).
#
# Generalised from ModflowCoupling's `mf6_writer.jl` (`fmt`, `write_array`, `write_block`,
# `write_list_package`, `write_simulation`): the same file layout (one file per package,
# `<model>.<ext>`, INTERNAL arrays with one record per model row, LAYERED 3-D arrays,
# shortest round-trip decimals), but driven by the spec instead of ModflowCoupling's
# fixed package set, so that `load_simulation(write_simulation(dir, spec))` gives `spec`
# back (`spec_identical`, apart from `simdir`). Arrays whose values are all bitwise equal
# are written as CONSTANT.
#
# Scope ("small specs"): one or more GWF models on DIS, DISV or DISU grids (T6.9) with the
# packages of `BOUNDARY_KINDS`, STO, OC, OBS6 (T6.9), TDIS, IMS and GWF6-GWF6 exchanges
# (T6.9, with their OBS6), and the TS6 and TAS6 files of the stress packages (T6.10).
# TVK6 and TVS6 files (T6.12) with their TS6 files; the ATS6 file of TDIS (T6.16).
# T9.11: GWT models with all their packages, GWF6-GWT6 and GWT6-GWT6 exchanges, and the option
# EXPORT_ARRAY_ASCII. The files that FMI6 names are not written: they are output of another simulation.

"Shortest round-trip decimal representation, readable by Fortran (ModflowCoupling `fmt`)."
function _mf6_fmt(x::Real)
    x isa Integer && return string(x)
    isfinite(x) || throw(ArgumentError("write_simulation: non-finite value $x in MODFLOW input"))
    return repr(Float64(x))
end

function _write_block(f, io, name)
    println(io, "BEGIN ", name)
    f()
    println(io, "END ", name, "\n")
    return nothing
end

_put(io, words...) = println(io, "  ", join(words, " "))

const _VALUES_PER_LINE = 10

# One 2-D layer `(ncol, nrow)` (or a 1-D array): CONSTANT when all values are bitwise
# equal, else INTERNAL with each row on its own lines (MF6 reads a row per record).
function _write_layer(io, a::AbstractArray)
    if all(x -> isequal(x, first(a)), a)
        println(io, "    CONSTANT ", _mf6_fmt(first(a)))
        return nothing
    end
    println(io, "    INTERNAL")
    rows = ndims(a) == 1 ? (a,) : eachcol(a)
    for row in rows, chunk in Iterators.partition(row, _VALUES_PER_LINE)
        println(io, "      ", join(_mf6_fmt.(chunk), " "))
    end
    return nothing
end

# A 3-D grid array `(ncol, nrow, nlay)`, LAYERED (ModflowCoupling `write_array`).
function _write_array(io, name, a::AbstractArray{<:Any, 3})
    println(io, "  ", name, " LAYERED")
    foreach(layer -> _write_layer(io, layer), eachslice(a; dims = 3))
    return nothing
end

_write_node_array(io, name, a::AbstractVector, dis::DisSpec) =
    _write_array(io, name, reshape(a, Int(dis.ncol), Int(dis.nrow), Int(dis.nlay)))

# T6.9: DISV arrays `(ncpl, nlay)`, LAYERED; DISU arrays by node.
function _write_node_array(io, name, a::AbstractVector, dis::DisvSpec)
    println(io, "  ", name, " LAYERED")
    foreach(layer -> _write_layer(io, layer), eachcol(reshape(a, Int(dis.ncpl), Int(dis.nlay))))
    return nothing
end

function _write_node_array(io, name, a::AbstractVector, ::DisuSpec)
    println(io, "  ", name)
    _write_layer(io, a)
    return nothing
end

# The cells of one layer of a READASARRAYS array (`(ncol, nrow)` on DIS, `ncpl` on DISV).
_layer_shape(a, dis::DisSpec) = reshape(a, Int(dis.ncol), Int(dis.nrow))
_layer_shape(a, ::DisvSpec) = a

function _check_writable(cond, what)
    cond || throw(ArgumentError("write_simulation: $what is not supported by the writer"))
    return nothing
end

# T9.11: EXPORT_ARRAY_ASCII of the packages with arrays in `spec.array_exports` (`<model>-<package>.<array>`, lower case). `exports`: the names of these arrays
# by package. IDOMAIN is written (and so exported) only if the input had it.
_exports(spec::SimulationSpec) = (d = Dict{String, Set{String}}(); foreach(e -> push!(get!(d, _export_package(e), Set{String}()), last(rsplit(e.name, '.'; limit = 2))), spec.array_exports); d)
_export_package(e::ArrayExport) = String(first(rsplit(e.name, '.'; limit = 2)))
_export_option(io, exported) = isnothing(exported) || _put(io, "EXPORT_ARRAY_ASCII")
_writes_idomain(exported) = isnothing(exported) || "idomain" in exported

_bool_options(io, x, fields) = foreach(f -> getfield(x, f) && _put(io, uppercase(String(f))), fields)

# ---------------------------------------------------------------------------------------
# Packages
# ---------------------------------------------------------------------------------------

const _LENGTH_UNIT_WORDS = Dict(:feet => "FEET", :meters => "METERS", :centimeters => "CENTIMETERS")

function _write_dis(io, d::DisSpec, exported = nothing)
    _write_block(io, "OPTIONS") do
        _export_option(io, exported)
        d.length_units === :undefined || _put(io, "LENGTH_UNITS", _LENGTH_UNIT_WORDS[d.length_units])
        d.nogrb && _put(io, "NOGRB")
        isempty(d.grb_file) || _put(io, "GRB6 FILEOUT", d.grb_file)
        d.xorigin === 0.0 || _put(io, "XORIGIN", _mf6_fmt(d.xorigin))
        d.yorigin === 0.0 || _put(io, "YORIGIN", _mf6_fmt(d.yorigin))
        d.angrot === 0.0 || _put(io, "ANGROT", _mf6_fmt(d.angrot))
    end
    _write_block(io, "DIMENSIONS") do
        _put(io, "NLAY", d.nlay)
        _put(io, "NROW", d.nrow)
        _put(io, "NCOL", d.ncol)
    end
    _write_block(io, "GRIDDATA") do
        println(io, "  DELR")
        _write_layer(io, d.delr)
        println(io, "  DELC")
        _write_layer(io, d.delc)
        println(io, "  TOP")
        _write_layer(io, d.top)
        _write_array(io, "BOTM", d.botm)
        _writes_idomain(exported) && _write_array(io, "IDOMAIN", d.idomain)
    end
    return nothing
end

function _write_grid_options(io, d::AbstractDisSpec, exported)
    _export_option(io, exported)
    d.length_units === :undefined || _put(io, "LENGTH_UNITS", _LENGTH_UNIT_WORDS[d.length_units])
    d.nogrb && _put(io, "NOGRB")
    isempty(d.grb_file) || _put(io, "GRB6 FILEOUT", d.grb_file)
    d.xorigin === 0.0 || _put(io, "XORIGIN", _mf6_fmt(d.xorigin))
    d.yorigin === 0.0 || _put(io, "YORIGIN", _mf6_fmt(d.yorigin))
    d.angrot === 0.0 || _put(io, "ANGROT", _mf6_fmt(d.angrot))
    return nothing
end

# VERTICES and CELL2D (Disv.f90 / Disu.f90 `source_vertices`, `source_cell2d`).
function _write_vertices(io, d::Union{DisvSpec, DisuSpec})
    _write_block(io, "VERTICES") do
        for iv in 1:size(d.vertices, 2)
            _put(io, iv, _mf6_fmt(d.vertices[1, iv]), _mf6_fmt(d.vertices[2, iv]))
        end
    end
    _write_block(io, "CELL2D") do
        for (j, iv) in enumerate(d.cell_vertices)
            _put(io, j, _mf6_fmt(d.cell_center[1, j]), _mf6_fmt(d.cell_center[2, j]), length(iv), iv...)
        end
    end
    return nothing
end

# T6.9: DISV6 (Disv.f90 input).
function _write_dis(io, d::DisvSpec, exported = nothing)
    _write_block(() -> _write_grid_options(io, d, exported), io, "OPTIONS")
    _write_block(io, "DIMENSIONS") do
        _put(io, "NLAY", d.nlay)
        _put(io, "NCPL", d.ncpl)
        _put(io, "NVERT", d.nvert)
    end
    _write_block(io, "GRIDDATA") do
        println(io, "  TOP")
        _write_layer(io, d.top)
        _write_node_array(io, "BOTM", vec(d.botm), d)
        _writes_idomain(exported) && _write_node_array(io, "IDOMAIN", vec(d.idomain), d)
    end
    _write_vertices(io, d)
    return nothing
end

# T6.9: DISU6 (Disu.f90 input; CONNECTIONDATA as given, user node numbers).
function _write_dis(io, d::DisuSpec, exported = nothing)
    _write_block(io, "OPTIONS") do
        _write_grid_options(io, d, exported)
        d.vertical_offset_tolerance === 0.0 || _put(io, "VERTICAL_OFFSET_TOLERANCE", _mf6_fmt(d.vertical_offset_tolerance))
    end
    _write_block(io, "DIMENSIONS") do
        _put(io, "NODES", d.nodes)
        _put(io, "NJA", d.nja)
        d.nvert > 0 && _put(io, "NVERT", d.nvert)
    end
    _write_block(io, "GRIDDATA") do
        for (name, a) in (("TOP", d.top), ("BOT", d.bot), ("AREA", d.area), ("IDOMAIN", d.idomain))
            name == "IDOMAIN" && !_writes_idomain(exported) && continue
            _write_node_array(io, name, a, d)
        end
    end
    _write_block(io, "CONNECTIONDATA") do
        for (name, a) in (("IAC", d.iac), ("JA", d.ja), ("IHC", d.ihc), ("CL12", d.cl12), ("HWVA", d.hwva))
            _write_node_array(io, name, a, d)
        end
        isnothing(d.angldegx) || _write_node_array(io, "ANGLDEGX", d.angldegx, d)
    end
    d.nvert > 0 && _write_vertices(io, d)
    return nothing
end

const _CELL_AVERAGING_WORDS = Dict(:logarithmic => "LOGARITHMIC", :amt_lmk => "AMT-LMK", :amt_hmk => "AMT-HMK")

function _write_npf(io, n::NpfSpec, dis, exported = nothing)
    _check_tv_writable(n.tvk_files, n.tvk, "NPF TVK6")
    _write_block(io, "OPTIONS") do
        _export_option(io, exported)
        foreach(f -> _put(io, "TVK6 FILEIN", f), n.tvk_files)
        n.cell_averaging === :harmonic || _put(io, "ALTERNATIVE_CELL_AVERAGING", _CELL_AVERAGING_WORDS[n.cell_averaging])
        _bool_options(io, n, (:thickstrt,))
        n.variablecv && _put(io, "VARIABLECV", n.dewatered ? "DEWATERED" : "")
        _bool_options(io, n, (:perched,))
        n.rewet && _put(io, "REWET WETFCT", _mf6_fmt(n.wetfct), "IWETIT", n.iwetit, "IHDWET", n.ihdwet)
        n.xt3d && _put(io, "XT3D", n.xt3d_rhs ? "RHS" : "")
        _bool_options(io, n, (:highest_cell_saturation, :k22overk, :k33overk, :save_flows, :print_flows, :save_specific_discharge, :save_saturation))
    end
    _write_block(io, "GRIDDATA") do
        _write_node_array(io, "ICELLTYPE", n.icelltype, dis)
        _write_node_array(io, "K", n.k, dis)
        for f in (:k22, :k33, :angle1, :angle2, :angle3, :wetdry)
            a = getfield(n, f)
            isnothing(a) || _write_node_array(io, uppercase(String(f)), a, dis)
        end
    end
    return nothing
end

function _write_ic(io, ic::IcSpec, dis, exported = nothing)
    _write_block(() -> _export_option(io, exported), io, "OPTIONS")
    _write_block(() -> _write_node_array(io, "STRT", ic.strt, dis), io, "GRIDDATA")
    return nothing
end

function _write_sto(io, s::StoSpec, dis, exported = nothing)
    _check_tv_writable(s.tvs_files, s.tvs, "STO TVS6")
    _write_block(io, "OPTIONS") do
        _export_option(io, exported)
        _bool_options(io, s, (:storagecoefficient, :ss_confined_only, :save_flows))
        foreach(f -> _put(io, "TVS6 FILEIN", f), s.tvs_files)
    end
    _write_block(io, "GRIDDATA") do
        _write_node_array(io, "ICONVERT", s.iconvert, dis)
        _write_node_array(io, "SS", s.ss, dis)
        isnothing(s.sy) || _write_node_array(io, "SY", s.sy, dis)
    end
    for (k, v) in zip(s.periods.iper, s.periods.data)
        _write_block(() -> _put(io, v === :steady_state ? "STEADY-STATE" : "TRANSIENT"), io, "PERIOD $k")
    end
    return nothing
end

function _oc_text(r::OcRecord)
    w = [uppercase(String(r.action)), r.rtype, uppercase(String(r.setting))]
    append!(w, string.(r.steps))
    return join(w, " ")
end

_put_print_format(io, name, ::Nothing) = nothing
_put_print_format(io, name, f::PrintFormat) = _put(io, name, "PRINT_FORMAT COLUMNS", f.columns, "WIDTH", f.width, "DIGITS", f.digits, f.format)

# `dependent`: HEAD, or CONCENTRATION in a GWT model.
function _write_oc(io, o::OcSpec, dependent = "HEAD")
    _write_block(io, "OPTIONS") do
        isempty(o.budget_file) || _put(io, "BUDGET FILEOUT", o.budget_file)
        isempty(o.budgetcsv_file) || _put(io, "BUDGETCSV FILEOUT", o.budgetcsv_file)
        isempty(o.head_file) || _put(io, "$dependent FILEOUT", o.head_file)
        _put_print_format(io, dependent, o.head_print_format)
    end
    for (k, recs) in zip(o.periods.iper, o.periods.data)
        _write_block(() -> foreach(r -> _put(io, _oc_text(r)), recs), io, "PERIOD $k")
    end
    return nothing
end

function _write_boundary_options(io, b::BoundarySpec)
    _check_writable(b.auto_flow_reduce == 0 && !b.mover, "WEL AUTO_FLOW_REDUCE / MOVER (package $(b.name))")
    _write_block(io, "OPTIONS") do
        b.readasarrays && _put(io, "READASARRAYS")
        b.fixed_cell && _put(io, "FIXED_CELL")
        isempty(b.auxnames) || _put(io, "AUXILIARY", b.auxnames...)
        isempty(b.auxmultname) || _put(io, "AUXMULTNAME", b.auxmultname)
        isempty(b.auxdepthname) || _put(io, "AUXDEPTHNAME", b.auxdepthname)
        _bool_options(io, b, (:boundnames, :print_input, :print_flows, :save_flows, :surf_rate_specified, :highest_saturated))
        foreach(f -> _put(io, "TS6 FILEIN", f), b.ts_files)
        foreach(f -> _put(io, "TAS6 FILEIN", f), b.tas_files)
        foreach(f -> _put(io, "OBS6 FILEIN", f), b.obs_files)
    end
    return nothing
end

function _write_list_boundary(io, b::BoundarySpec)
    s = b.schema
    _write_boundary_options(io, b)
    _write_block(io, "DIMENSIONS") do
        _put(io, "MAXBOUND", b.maxbound)
        boundary_kind(b) === :EVT && _put(io, "NSEG", b.nseg)
    end
    for (k, p) in zip(b.periods.iper, b.periods.data)
        # T6.10: a value linked to a time series is written as the series name.
        tsname = Dict((Int(t.row), Int(t.col), t.aux) => String(t.name) for t in p.ts)
        val(a, i, r, aux) = get(() -> _mf6_fmt(a[i, r]), tsname, (r, i, aux))
        _write_block(io, "PERIOD $k") do
            for r in eachindex(p.nodeu)
                w = String[]
                for c in s.columns
                    if c.kind === :cellid
                        append!(w, string.(cellid(s.grid, p.nodeu[r])))
                    elseif c.kind === :double
                        append!(w, [val(p.bound, i, r, false) for i in c.first:(c.first + c.width - 1)])
                    elseif c.kind === :aux
                        append!(w, [val(p.auxvar, i, r, true) for i in c.first:(c.first + c.width - 1)])
                    elseif c.kind === :boundname
                        isempty(p.boundname[r]) || push!(w, p.boundname[r])
                    end
                end
                _put(io, w...)
            end
        end
    end
    return nothing
end

# T6.12: TVK6 / TVS6 file names come with their input (`NpfSpec.tvk`, `StoSpec.tvs`).
_check_tv_writable(files, tv, what) = _check_writable(isempty(files) || (length(files) == 1 && !isnothing(tv)), "$what without its input")

# T6.12: TVK6 and TVS6 (Mf6FileKeystring records: cellid, the property, the value or the
# name of the time series).
function _write_tv(io, t::TvSpec, dis::AbstractDisSpec)
    g = grid_dims(dis)
    _write_block(io, "OPTIONS") do
        t.disable_storage_change_integration && _put(io, "DISABLE_STORAGE_CHANGE_INTEGRATION")
        t.print_input && _put(io, "PRINT_INPUT")
        foreach(f -> _put(io, "TS6 FILEIN", f), t.ts_files)
    end
    for (k, p) in zip(t.periods.iper, t.periods.data)
        _write_block(io, "PERIOD $k") do
            for r in eachindex(p.nodeu)
                v = p.ts[r] === Symbol("") ? _mf6_fmt(p.value[r]) : String(p.ts[r])
                _put(io, string.(cellid(g, p.nodeu[r]))..., String(p.var[r]), v)
            end
        end
    end
    return nothing
end

function _write_tv_files(dir, t::TvSpec, file, dis, simdir)
    _write_file(io -> _write_tv(io, t, dis), dir, file)
    for f in t.ts_files
        ss = _series_of_file(t.timeseries, f, simdir, (; name = String(t.kind)), "TS6")
        _write_file(io -> _write_ts(io, ss), dir, f)
    end
    return nothing
end

# T6.13: GNC6 (GhostNode.f90 input: cellidn, cellidm, NUMALPHAJ cellidsj and alphasj per
# record; `dis1` the grid of cellidn and cellidsj, `dis2` that of cellidm).
function _write_gnc(io, g::GncSpec, dis1::AbstractDisSpec, dis2::AbstractDisSpec = dis1)
    g1, g2 = grid_dims(dis1), grid_dims(dis2)
    zero1 = fill("0", ncelldim(g1))
    _write_block(io, "OPTIONS") do
        _bool_options(io, g, (:print_input, :print_flows, :explicit))
        g.i2kn && _put(io, "I2KN")
    end
    _write_block(io, "DIMENSIONS") do
        _put(io, "NUMGNC", length(g.noden))
        _put(io, "NUMALPHAJ", g.numalphaj)
    end
    _write_block(io, "GNCDATA") do
        for k in eachindex(g.noden)
            w = String[string.(cellid(g1, g.noden[k]))..., string.(cellid(g2, g.nodem[k]))...]
            for j in view(g.nodesj, :, k)
                append!(w, j == 0 ? zero1 : string.(cellid(g1, j)))
            end
            append!(w, _mf6_fmt.(view(g.alphasj, :, k)))
            _put(io, w...)
        end
    end
    return nothing
end

# T6.11: HFB6 (two cellids and HYDCHR per record).
function _write_hfb(io, h::HfbSpec, dis::AbstractDisSpec)
    g = grid_dims(dis)
    _write_block(() -> h.print_input && _put(io, "PRINT_INPUT"), io, "OPTIONS")
    _write_block(() -> _put(io, "MAXHFB", h.maxhfb), io, "DIMENSIONS")
    for (k, p) in zip(h.periods.iper, h.periods.data)
        _write_block(io, "PERIOD $k") do
            for r in eachindex(p.cell1)
                _put(io, string.(cellid(g, p.cell1[r]))..., string.(cellid(g, p.cell2[r]))..., _mf6_fmt(p.hydchr[r]))
            end
        end
    end
    return nothing
end

# T9.14: BUY6.
function _write_buy(io, b::BuySpec)
    _write_block(io, "OPTIONS") do
        b.formulation === :hh_rhs && _put(io, "HHFORMULATION_RHS")
        b.formulation === :efh && _put(io, "DEV_EFH_FORMULATION")
        _put(io, "DENSEREF", _mf6_fmt(b.denseref))
        isempty(b.density_file) || _put(io, "DENSITY FILEOUT", b.density_file)
    end
    _write_block(() -> _put(io, "NRHOSPECIES", length(b.drhodc)), io, "DIMENSIONS")
    _write_block(io, "PACKAGEDATA") do
        for i in eachindex(b.drhodc)
            _put(io, i, _mf6_fmt(b.drhodc[i]), _mf6_fmt(b.crhoref[i]), b.modelname[i], b.auxspeciesname[i])
        end
    end
    return nothing
end

function _write_array_boundary(io, b::BoundarySpec, dis::Union{DisSpec, DisvSpec})
    _write_boundary_options(io, b)
    return _write_array_periods(io, b.periods, b.auxnames, boundary_kind(b) === :RCH ? "irch" : "ievt", dis)
end

function _write_array_periods(io, periods::StressPeriods{ArrayPeriod}, auxnames, layername, dis)
    for (k, p) in zip(periods.iper, periods.data)
        _write_block(io, "PERIOD $k") do
            for name in p.given
                # T6.10: an array linked to a time-array series.
                haskey(p.tas, name) && (_put(io, uppercase(name), "TIMEARRAYSERIES", p.tas[name]); continue)
                iaux = findfirst(==(name), auxnames)
                a = !isnothing(iaux) ? p.auxvar[iaux, :] : name == layername ? p.layer : p.values[name]
                println(io, "  ", uppercase(name))
                _write_layer(io, _layer_shape(a, dis))
            end
        end
    end
    return nothing
end

# T6.10: the series of TS6 or TAS6 file `fname` of package `b` (`series`: its
# `timeseries` or `timearrayseries`), matched by the path each series was read from
# (`_resolve_path` against `simdir`; else by base name). In file order of the names
# (`sort` by name: a `Dict` has no order).
function _series_of_file(series::AbstractDict, fname, simdir, b, what)
    p = _resolve_path(fname, simdir)
    out = [s for s in values(series) if s.file == p]
    isempty(out) && (out = [s for s in values(series) if basename(s.file) == basename(fname)])
    _check_writable(!isempty(out), "$what file $fname whose series are not in the spec (package $(b.name))")
    return sort!(out; by = s -> s.name)
end

const _TS_METHOD_WORDS = Dict(:stepwise => "STEPWISE", :linear => "LINEAR", :linearend => "LINEAREND")

# T6.10: a TS6 file (TimeSeries.f90 input): NAMES and METHODS, then one TIMESERIES record
# per time with a value per series; SFAC is already applied (none written), and a series
# without a record at a time of another one gets DNODATA there (dropped on reading).
function _write_ts(io, series::Vector{TimeSeries})
    for s in series
        _check_writable(allunique(s.times), "time series $(s.name) with repeated times")
    end
    _write_block(io, "ATTRIBUTES") do
        _put(io, "NAMES", String.(getfield.(series, :name))...)
        _put(io, "METHODS", [_TS_METHOD_WORDS[s.method] for s in series]...)
    end
    times = sort!(unique(reduce(vcat, (s.times for s in series))))
    at = [Dict(zip(s.times, s.values)) for s in series]
    _write_block(io, "TIMESERIES") do
        for t in times
            _put(io, _mf6_fmt(t), (_mf6_fmt(get(d, t, DNODATA)) for d in at)...)
        end
    end
    return nothing
end

# T6.10: a TAS6 file (TimeArraySeries.f90 input): NAME and METHOD, then one TIME block per
# array (`_write_layer`; SFAC already applied).
function _write_tas(io, s::TimeArraySeries, dis)
    _write_block(io, "ATTRIBUTES") do
        _put(io, "NAME", s.name)
        _put(io, "METHOD", _TS_METHOD_WORDS[s.method])
    end
    for (t, a) in zip(s.times, s.arrays)
        _write_block(() -> _write_layer(io, _layer_shape(a, dis)), io, "TIME $(_mf6_fmt(t))")
    end
    return nothing
end

# T6.9: OBS6 (Obs.f90 input): DIGITS, PRINT_INPUT, then one CONTINUOUS block per output
# file with each observation's name, type and ID string as given.
function _write_obs(io, o::ObsSpec)
    _write_block(io, "OPTIONS") do
        o.digits == 0 || _put(io, "DIGITS", o.digits)
        o.print_input && _put(io, "PRINT_INPUT")
    end
    for out in o.outputs
        _write_block(io, "CONTINUOUS FILEOUT $(out.file)$(out.binary ? " BINARY" : "")") do
            foreach(e -> _put(io, e.name, e.type, e.idstring), out.observations)
        end
    end
    return nothing
end

# T6.9: a GWF6-GWF6 exchange file (exg-gwfgwf.f90 input).
function _write_exchange(io, e::ExchangeSpec, m1::GwfSpec, m2::GwfSpec)
    _write_block(io, "OPTIONS") do
        isempty(e.auxnames) || _put(io, "AUXILIARY", e.auxnames...)
        _bool_options(io, e, (:boundnames, :print_input, :print_flows, :save_flows))
        e.cell_averaging === :harmonic || _put(io, "CELL_AVERAGING", _CELL_AVERAGING_WORDS[e.cell_averaging])
        e.variablecv && _put(io, "VARIABLECV", e.dewatered ? "DEWATERED" : "")
        _bool_options(io, e, (:newton, :xt3d))
        isnothing(e.gnc) || _put(io, "GNC6 FILEIN", e.gnc.file)
        foreach(f -> _put(io, "OBS6 FILEIN", f), e.obs_files)
    end
    return _write_exchange_data(io, e, m1, m2)
end

# T9.11: a GWT6-GWT6 exchange file (exg-gwtgwt.f90 input).
function _write_exchange(io, e::TransportExchangeSpec, m1::GwtSpec, m2::GwtSpec)
    _write_block(io, "OPTIONS") do
        _put(io, "GWFMODELNAME1", e.flowmodel1)
        _put(io, "GWFMODELNAME2", e.flowmodel2)
        isempty(e.auxnames) || _put(io, "AUXILIARY", e.auxnames...)
        _bool_options(io, e, (:boundnames, :print_input, :print_flows, :save_flows))
        e.adv_scheme === :upstream || _put(io, "ADV_SCHEME", uppercase(String(e.adv_scheme)))
        e.dsp_xt3d === :lhs || _put(io, "DSP_XT3D_$(uppercase(String(e.dsp_xt3d)))")
        foreach(f -> _put(io, "OBS6 FILEIN", f), e.obs_files)
    end
    return _write_exchange_data(io, e, m1, m2)
end

function _write_exchange_data(io, e, m1, m2)
    d = e.data
    _write_block(() -> _put(io, "NEXG", length(d.nodem1)), io, "DIMENSIONS")
    g1, g2 = grid_dims(m1.dis), grid_dims(m2.dis)
    _write_block(io, "EXCHANGEDATA") do
        for i in eachindex(d.nodem1)
            w = String[string.(cellid(g1, d.nodem1[i]))..., string.(cellid(g2, d.nodem2[i]))..., string(d.ihc[i])]
            append!(w, _mf6_fmt.((d.cl1[i], d.cl2[i], d.hwva[i])))
            append!(w, _mf6_fmt.(view(d.auxvar, :, i)))
            (e.boundnames && i <= length(d.boundname) && !isempty(d.boundname[i])) && push!(w, d.boundname[i])
            _put(io, w...)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Transport packages (T9.11)
# ---------------------------------------------------------------------------------------

function _write_package(io, a::AdvSpec, dis, exported)
    _write_block(io, "OPTIONS") do
        _put(io, "SCHEME", uppercase(String(a.scheme)))
        isnan(a.ats_percel) || _put(io, "ATS_PERCEL", _mf6_fmt(a.ats_percel))
    end
    return nothing
end

function _write_griddata(io, x, dis, fields)
    _write_block(io, "GRIDDATA") do
        for f in fields
            a = getfield(x, f)
            isnothing(a) || _write_node_array(io, uppercase(String(f)), a, dis)
        end
    end
    return nothing
end

function _write_package(io, d::DspSpec, dis, exported)
    _write_block(io, "OPTIONS") do
        _export_option(io, exported)
        d.xt3d === :lhs || _put(io, "XT3D_$(uppercase(String(d.xt3d)))")
    end
    return _write_griddata(io, d, dis, (:diffc, :alh, :alv, :ath1, :ath2, :atv))
end

function _put_sorption_options(io, x::Union{MstSpec, IstSpec}, exported)
    _export_option(io, exported)
    _bool_options(io, x, (:save_flows,))
    x.sorption === :none || _put(io, "SORPTION", uppercase(String(x.sorption)))
    x.decay_order == 0 || _put(io, x.decay_order == 1 ? "FIRST_ORDER_DECAY" : "ZERO_ORDER_DECAY")
    isempty(x.sorbate_file) || _put(io, "SORBATE FILEOUT", x.sorbate_file)
    return nothing
end
const _SORPTION_ARRAYS = (:decay, :decay_sorbed, :bulk_density, :distcoef, :sp2)

function _write_package(io, x::MstSpec, dis, exported)
    _write_block(() -> _put_sorption_options(io, x, exported), io, "OPTIONS")
    return _write_griddata(io, x, dis, (:porosity, _SORPTION_ARRAYS...))
end

function _write_package(io, x::IstSpec, dis, exported)
    _write_block(io, "OPTIONS") do
        _put_sorption_options(io, x, exported)
        isempty(x.budget_file) || _put(io, "BUDGET FILEOUT", x.budget_file)
        isempty(x.budgetcsv_file) || _put(io, "BUDGETCSV FILEOUT", x.budgetcsv_file)
        isempty(x.cim_file) || _put(io, "CIM FILEOUT", x.cim_file)
        _put_print_format(io, "CIM", x.cim_print_format)
    end
    return _write_griddata(io, x, dis, (:porosity, :volfrac, :zetaim, :cim, _SORPTION_ARRAYS...))
end

function _write_package(io, x::FmiSpec, dis, exported)
    _write_block(() -> _bool_options(io, x, (:save_flows, :flow_imbalance_correction)), io, "OPTIONS")
    isempty(x.files) || _write_block(() -> foreach(f -> _put(io, first(f), "FILEIN", last(f)), x.files), io, "PACKAGEDATA")
    return nothing
end

function _write_package(io, x::SsmSpec, dis, exported)
    _write_block(() -> _bool_options(io, x, (:print_flows, :save_flows)), io, "OPTIONS")
    aux, files = filter(s -> isnothing(s.spc), x.sources), filter(s -> !isnothing(s.spc), x.sources)
    _write_block(() -> foreach(s -> _put(io, s.package, uppercase(String(s.srctype)), s.auxname), aux), io, "SOURCES")
    isempty(files) && return nothing
    _write_block(() -> foreach(s -> _put(io, s.package, "SPC6 FILEIN", s.spc.file, s.srctype === :spc6mixed ? "MIXED" : ""), files), io, "FILEINPUT")
    return nothing
end

function _write_spc(io, s::SpcSpec, dis)
    _write_block(io, "OPTIONS") do
        s.readasarrays && _put(io, "READASARRAYS")
        s.print_input && _put(io, "PRINT_INPUT")
        foreach(f -> _put(io, "TS6 FILEIN", f), s.ts_files)
        foreach(f -> _put(io, "TAS6 FILEIN", f), s.tas_files)
    end
    s.readasarrays && return _write_array_periods(io, s.periods, String[], "", dis)
    _write_block(() -> _put(io, "MAXBOUND", s.maxbound), io, "DIMENSIONS")
    for (k, p) in zip(s.periods.iper, s.periods.data)
        _write_block(io, "PERIOD $k") do
            for r in eachindex(p.bndno)
                _put(io, p.bndno[r], p.var[r], p.ts[r] === Symbol("") ? _mf6_fmt(p.value[r]) : p.ts[r])
            end
        end
    end
    return nothing
end

# The TS6 and TAS6 files of `b` (a stress package or an SPC6 file).
function _write_series_files(dir, b, name, dis, simdir)
    for f in b.ts_files
        ss = _series_of_file(b.timeseries, f, simdir, (; name), "TS6")
        _write_file(io -> _write_ts(io, ss), dir, f)
    end
    for f in b.tas_files
        ss = _series_of_file(b.timearrayseries, f, simdir, (; name), "TAS6")
        _write_file(io -> _write_tas(io, only(ss), dis), dir, f)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Name files, TDIS, IMS
# ---------------------------------------------------------------------------------------

function _write_model_nam(io, m::Union{GwfSpec, GwtSpec})
    _write_block(io, "OPTIONS") do
        isempty(m.list_file) || _put(io, "LIST", m.list_file)
        _bool_options(io, m, (:print_input, :print_flows, :save_flows))
        m isa GwtSpec && _bool_options(io, m, (:dependent_variable_scaling,))
        m isa GwfSpec && m.newton && _put(io, "NEWTON", m.newton_under_relaxation ? "UNDER_RELAXATION" : "")
    end
    _write_block(() -> foreach(e -> _put(io, e.ftype, e.file, e.name), m.packages), io, "PACKAGES")
    return nothing
end

const _TIME_UNIT_WORDS = Dict(:seconds => "SECONDS", :minutes => "MINUTES", :hours => "HOURS", :days => "DAYS", :years => "YEARS")

function _write_tdis(io, t::TdisSpec)
    _check_writable(isempty(t.ats_file) == isnothing(t.ats), "an ATS6 file name without ATS6 input (or the reverse)")
    _write_block(io, "OPTIONS") do
        t.time_units === :undefined || _put(io, "TIME_UNITS", _TIME_UNIT_WORDS[t.time_units])
        isempty(t.start_date_time) || _put(io, "START_DATE_TIME", t.start_date_time)
        isempty(t.ats_file) || _put(io, "ATS6", "FILEIN", t.ats_file)
    end
    _write_block(() -> _put(io, "NPER", nper(t)), io, "DIMENSIONS")
    _write_block(io, "PERIODDATA") do
        for k in 1:nper(t)
            _put(io, _mf6_fmt(t.perlen[k]), t.nstp[k], _mf6_fmt(t.tsmult[k]))
        end
    end
    return nothing
end

# T6.16: the ATS6 file (ats.f90 `ats_read_dimensions`, `ats_read_timing`).
function _write_ats(io, a::AtsSpec)
    _write_block(() -> _put(io, "MAXATS", length(a.iperats)), io, "DIMENSIONS")
    _write_block(io, "PERIODDATA") do
        for n in eachindex(a.iperats)
            _put(io, a.iperats[n], _mf6_fmt(a.dt0[n]), _mf6_fmt(a.dtmin[n]), _mf6_fmt(a.dtmax[n]), _mf6_fmt(a.dtadj[n]), _mf6_fmt(a.dtfailadj[n]))
        end
    end
    return nothing
end

const _IMS_BLOCK = Dict(
    f => (
        f in (:print_option, :complexity, :csv_outer_output, :csv_inner_output, :no_ptc, :ats_outer_maximum_fraction) ? "OPTIONS" :
            startswith(String(f), "outer_") || startswith(String(f), "under_") || startswith(String(f), "backtracking_") ? "NONLINEAR" : "LINEAR"
    )
        for f in fieldnames(ImsSpec) if !(f in _IMS_NOT_KEYWORDS)
)

const _RCLOSE_WORDS = Dict(:infinity_norm => "", :strict => "STRICT", :l2norm => "L2NORM_RCLOSE", :relative => "RELATIVE_RCLOSE", :l2norm_relative => "L2NORM_RELATIVE_RCLOSE")

function _ims_value(s::ImsSpec, f::Symbol)
    v = getfield(s, f)
    f === :inner_rclose && return strip(_mf6_fmt(v) * " " * _RCLOSE_WORDS[s.rclose_option])
    f in (:csv_outer_output, :csv_inner_output) && return "FILEOUT $v"
    v isa Symbol && return uppercase(String(v))
    return _mf6_fmt(v)
end

# The keywords given, plus every setting that differs from the COMPLEXITY defaults (in
# field order, which is block order).
function _write_ims(io, s::ImsSpec)
    d = ims_defaults(s.complexity)
    fields = Symbol[]
    for f in fieldnames(ImsSpec)
        f in _IMS_NOT_KEYWORDS && continue
        g = f === :rclose_option ? :inner_rclose : f
        g in fields && continue
        differs = !isequal(getfield(s, f), getfield(d, f))
        (_ims_keyword(f) in s.given || differs || (f === :complexity && s.complexity !== :simple)) && push!(fields, g)
    end
    for block in ("OPTIONS", "NONLINEAR", "LINEAR")
        _write_block(io, block) do
            for f in fields
                _IMS_BLOCK[f] == block && _put(io, _ims_keyword(f), _ims_value(s, f))
            end
        end
    end
    return nothing
end

# The file of a GWF6-GWT6 exchange has no input, so the spec has no name for it.
_flow_transport_file(e::FlowTransportExchangeSpec) = lowercase("$(e.flow)_$(e.transport).gwfgwt")

function _write_mfsim(io, spec::SimulationSpec)
    _write_block(io, "OPTIONS") do
        spec.continue_on_nonconvergence && _put(io, "CONTINUE")
        spec.nocheck && _put(io, "NOCHECK")
        isempty(spec.memory_print_option) || _put(io, "MEMORY_PRINT_OPTION", spec.memory_print_option)
        isempty(spec.profile_option) || _put(io, "PROFILE_OPTION", spec.profile_option)
        spec.maxerrors == 0 || _put(io, "MAXERRORS", spec.maxerrors)
        spec.print_input && _put(io, "PRINT_INPUT")
    end
    _write_block(() -> _put(io, "TDIS6", spec.tdis.file), io, "TIMING")
    # T9.11: flow and transport models in the order of `model_names`, the exchanges by their number.
    names = isempty(spec.model_names) ? [m.name for m in spec.models] : spec.model_names
    _write_block(io, "MODELS") do
        for n in names
            m = model_spec(spec, n)
            _put(io, m isa GwfSpec ? "GWF6" : "GWT6", m.file, m.name)
        end
    end
    exchanges = Dict{Int, Any}(id => (e.exgtype, e.file, e.model1, e.model2) for (id, e) in zip(gwf_exchange_ids(spec), spec.exchanges))
    foreach(e -> exchanges[e.id] = (e.exgtype, _flow_transport_file(e), e.flow, e.transport), spec.flow_transport)
    foreach(e -> exchanges[e.id] = (e.exgtype, e.file, e.model1, e.model2), spec.transport_exchanges)
    _write_block(() -> foreach(k -> _put(io, exchanges[k]...), sort!(collect(keys(exchanges)))), io, "EXCHANGES")
    for (g, sg) in enumerate(spec.solution_groups)
        _write_block(io, "SOLUTIONGROUP $g") do
            sg.mxiter == 1 || _put(io, "MXITER", sg.mxiter)
            foreach(s -> _put(io, "IMS6", s.file, s.models...), sg.solutions)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------------------

function _write_file(f, dir, name)
    isempty(name) && throw(ArgumentError("write_simulation: a package has no file name (build it with build_model / build_simulation)"))
    isabspath(name) && throw(ArgumentError("write_simulation: absolute file name $name"))
    path = joinpath(dir, name)
    mkpath(dirname(path))
    open(f, path, "w")
    return path
end

"""
    write_simulation(dir, spec::SimulationSpec) -> dir

Write `spec` as MF6 input files into `dir` (created when missing): `mfsim.nam` and every
file under the name in its spec (`file` fields, `PackageEntry`s), as `build_model` and
`build_simulation` set them. `load_simulation(dir)` gives `spec` back
(`spec_identical(spec, load_simulation(dir); ignore = (:simdir,))`), and mf6 runs it.

Supported: GWF models on DIS, DISV and DISU grids with NPF, IC, STO, OC, OBS6, HFB6 (T6.11), TVK6
and TVS6 (T6.12, with their TS6 files), GNC6 (T6.13, also on exchanges), the
stress packages of `BOUNDARY_KINDS` (lists, and READASARRAYS on DIS and DISV), TDIS, ATS6, IMS and
GWF6-GWF6 exchanges (with their OBS6), and the TS6 and TAS6 files of the stress packages
(T6.10: the series as loaded, SFAC applied; values linked to a series written as its
name). T9.11: GWT models with MST, IST, IC, ADV, DSP, SSM (with SPC6), FMI, CNC, SRC, OC and OBS6, their GWF6-GWT6 and
GWT6-GWT6 exchanges, and the option EXPORT_ARRAY_ASCII. The flow files named in FMI6 are not copied: their names stay as they are, relative to `dir`.
An `ArgumentError`: AUTO_FLOW_REDUCE of WEL6 and a DIS grid with spherical geometry
(T7.2, [`SphericalGeometry`](@ref): MODFLOW 6 has none). Ported from ModflowCoupling's `write_simulation` (src/mf6_writer.jl
there).

# Example
```jldoctest; setup = :(dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = fill(-10.0, 10, 5, 1)); chd = build_boundary(:CHD, dis; periods = [1 => (; cells = [(1, 1, 1), (1, 5, 10)], values = [0.0, -2.0])]); sim = build_simulation(build_model("flow"; dis, npf = build_npf(dis; k = 10.0), ic = build_ic(dis; strt = 0.0), boundaries = [chd]); tdis = build_tdis(; perlen = 1.0)))
julia> dir = write_simulation(mktempdir(), sim);

julia> readdir(dir)
8-element Vector{String}:
 "flow.chd-1"
 "flow.dis"
 "flow.ic"
 "flow.ims"
 "flow.nam"
 "flow.npf"
 "flow.tdis"
 "mfsim.nam"

julia> load_simulation(dir)
SimulationSpec(1 model(s): FLOW; 1 period(s); 0 exchange(s))
```
"""
function write_simulation(dir::AbstractString, spec::SimulationSpec)
    for m in Iterators.flatten((spec.models, spec.transport))
        # T7.2: MF6 has no spherical DIS; a DIS file would be read with plane geometry.
        m.dis isa DisSpec && !isnothing(m.dis.spherical) && throw(
            ArgumentError(
                "write_simulation: model $(m.name) has a spherical DIS grid (SphericalGeometry), which MODFLOW 6 cannot read as DIS; write the model with a DISU grid of the same geometry instead",
            ),
        )
    end
    mkpath(dir)
    open(io -> _write_mfsim(io, spec), joinpath(dir, "mfsim.nam"), "w")
    _write_file(io -> _write_tdis(io, spec.tdis), dir, spec.tdis.file)
    isnothing(spec.tdis.ats) || _write_file(io -> _write_ats(io, spec.tdis.ats), dir, spec.tdis.ats_file)
    for sg in spec.solution_groups, s in sg.solutions
        _write_file(io -> _write_ims(io, s), dir, s.file)
    end
    exports = _exports(spec)
    exported(m, package) = get(exports, lowercase("$(m.name)-$package"), nothing)
    for m in spec.models
        dis = m.dis
        _write_file(io -> _write_model_nam(io, m), dir, m.file)
        isnothing(m.obs) || _write_file(io -> _write_obs(io, m.obs), dir, only(m.obs_files))
        _write_file(io -> _write_dis(io, dis, exported(m, rstrip(_ftype(dis), '6'))), dir, dis.file)
        _write_file(io -> _write_npf(io, m.npf, dis, exported(m, "npf")), dir, m.npf.file)
        _write_file(io -> _write_ic(io, m.ic, dis, exported(m, "ic")), dir, m.ic.file)
        isnothing(m.sto) || _write_file(io -> _write_sto(io, m.sto, dis, exported(m, "sto")), dir, m.sto.file)
        isnothing(m.oc) || _write_file(io -> _write_oc(io, m.oc), dir, m.oc.file)
        isnothing(m.hfb) || _write_file(io -> _write_hfb(io, m.hfb, dis), dir, m.hfb.file)
        isnothing(m.gnc) || _write_file(io -> _write_gnc(io, m.gnc, dis), dir, m.gnc.file)
        isnothing(m.buy) || _write_file(io -> _write_buy(io, m.buy), dir, m.buy.file)
        isnothing(m.npf.tvk) || _write_tv_files(dir, m.npf.tvk, only(m.npf.tvk_files), dis, spec.simdir)
        (isnothing(m.sto) || isnothing(m.sto.tvs)) || _write_tv_files(dir, m.sto.tvs, only(m.sto.tvs_files), dis, spec.simdir)
        _write_boundaries(dir, m, spec.simdir)
    end
    for m in spec.transport
        dis = m.dis
        _write_file(io -> _write_model_nam(io, m), dir, m.file)
        isnothing(m.obs) || _write_file(io -> _write_obs(io, m.obs), dir, only(m.obs_files))
        _write_file(io -> _write_dis(io, dis, exported(m, rstrip(_ftype(dis), '6'))), dir, dis.file)
        _write_file(io -> _write_ic(io, m.ic, dis, exported(m, "ic")), dir, m.ic.file)
        for (name, x) in (("mst", m.mst), ("fmi", m.fmi), ("adv", m.adv), ("dsp", m.dsp), ("ssm", m.ssm), ((i.name, i) for i in m.ist)...)
            isnothing(x) || _write_file(io -> _write_package(io, x, dis, exported(m, name)), dir, x.file)
        end
        for s in (isnothing(m.ssm) ? SsmSource[] : m.ssm.sources)
            isnothing(s.spc) && continue
            _write_file(io -> _write_spc(io, s.spc, dis), dir, s.spc.file)
            _write_series_files(dir, s.spc, s.package, dis, spec.simdir)
        end
        isnothing(m.oc) || _write_file(io -> _write_oc(io, m.oc, "CONCENTRATION"), dir, m.oc.file)
        _write_boundaries(dir, m, spec.simdir)
    end
    foreach(x -> _write_file(io -> _write_block(() -> nothing, io, "OPTIONS"), dir, _flow_transport_file(x)), spec.flow_transport)
    byname = Dict(m.name => m for m in Iterators.flatten((spec.models, spec.transport)))
    for e in Iterators.flatten((spec.exchanges, spec.transport_exchanges))
        _write_file(io -> _write_exchange(io, e, byname[e.model1], byname[e.model2]), dir, e.file)
        isnothing(e.obs) || _write_file(io -> _write_obs(io, e.obs), dir, only(e.obs_files))
        e isa TransportExchangeSpec || isnothing(e.gnc) || _write_file(io -> _write_gnc(io, e.gnc, byname[e.model1].dis, byname[e.model2].dis), dir, e.gnc.file)
    end
    return dir
end

function _write_boundaries(dir, m, simdir)
    dis = m.dis
    for b in m.boundaries
        b.readasarrays && _check_writable(!(dis isa DisuSpec), "READASARRAYS on DISU (package $(b.name))")
        _write_file(dir, b.file) do io
            b.readasarrays ? _write_array_boundary(io, b, dis) : _write_list_boundary(io, b)
        end
        isnothing(b.obs) || _write_file(io -> _write_obs(io, b.obs), dir, only(b.obs_files))
        _write_series_files(dir, b, b.name, dis, simdir)
    end
    return nothing
end
