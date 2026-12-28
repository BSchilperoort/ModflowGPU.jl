# Simulation loader: MF6 input files → `SimulationSpec` (host only).
#
# Ports the loading of a simulation by MF6 6.8.2:
# - SimulationCreate.f90 (`options_create`, `timing_create`, `models_create`,
#   `check_model_name`, `exchanges_create`, `solution_groups_create`,
#   `solution_group_check`, `check_model_assignment`): mfsim.nam, model names, exchange
#   models, solution groups (consecutive numbers, MXITER, model membership).
# - tdis.f90 (`tdis_source_options`, `tdis_source_dimensions`, `tdis_source_timing`,
#   `check_tdis_timing`).
# - ModelPackageInputs.f90 (`modelpkgs_create`, `modelpkgs_pkgcount`,
#   `LoadablePackageType%add`) and gwf.f90 (`GWF_BASEPKG`, `GWF_MULTIPKG`,
#   `ftype_check`, `package_create`): name file package types, default package names
#   (`WEL-1`, ...), one instance of each base package, required DIS/IC/NPF, unique
#   stress package names, and the order of the stress packages (by type in
#   `GWF_MULTIPKG` order, then name file order).
# - The `source_*` routines of Dis.f90, Disv.f90, Disu.f90, gwf-npf.f90, gwf-sto.f90,
#   gwf-ic.f90, gwf-oc.f90 / OutputControl.f90 (`oc_rp` record types),
#   BoundaryPackageExt.f90 (`source_options`: AUXMULTNAME; `cellid_to_nlist`: "Cell is
#   outside active grid domain"), DisConnExchange.f90 (`source_data`) and the IMS readers
#   (NumericalSolution.f90 `sln_read_options`/`sln_setouter`, ImsLinearSettings.f90
#   `preset_config`/`read_from_file`), with their error messages.
#
# Design:
# - The spec stays in user node numbers. MF6 converts list cellids to reduced nodes when
#   it reads them and fails on a cell outside the active domain (IDOMAIN < 1); the loader
#   raises that error (with the record's file and line) but keeps user nodes: the
#   reduced numbering is made by T2.1, and T2.3 maps the period data. READASARRAYS
#   (RCHA/EVTA) data are not checked: MF6 drops inactive cells there (`nodeu_to_nlist`),
#   and FIXED_CELL / highest-active-cell handling is T2.3's.
# - PERIOD blocks numbered above NPER are never read by MF6 (`dynamic_read_ionper` stops
#   after the last period); the loader drops them with a warning before reading the
#   period data, so their content is not checked either.
# - Support levels and the `strict` keyword are described in src/input/supported.jl:
#   out-of-scope models, exchanges and packages are always an error; with
#   `strict = true` (the default) every option, option value and feature outside the
#   central tables (`SUPPORTED_OPTIONS`, `SUPPORTED_VALUES`, `SUPPORTED_FEATURES`) is an
#   `MF6UnsupportedError` "unsupported: <thing>"; with `strict = false` all in-scope
#   input is read into the spec.
# - Errors in the input are `MF6InputError`s naming the file (and line, where there is
#   one); input MF6 only warns about gives a warning.
#
# Differences from MF6 (documented):
# - Grid checks done at setup in MF6 (cell thickness, active nodes, DISU symmetry) are
#   done by `build_connectivity` (`check_dis_grid`; DISV/DISU in T6.4); missing
#   DELR/DELC/TOP/BOTM (DIS), TOP/BOTM (DISV) or TOP/BOT/AREA (DISU) arrays are an error
#   here (MF6 does not check that they were given and would run with unset values).
#   Value checks of NPF arrays (K <= 0, ...), done by MF6 in `prepcheck`, are done by
#   `npf_properties` (src/gwf/npf.jl, T2.2).
# - READARRAYGRID input (CHDG, WELG, DRNG, RIVG, GHBG; T6.18) is read into the list
#   records of the list form (`read_arraygrid_periods`). Records at inactive cells are
#   dropped (`nodeu_to_nlist`); MF6 6.8.2 lowers NBOUND there but does not move the later
#   records up, so its values shift to other cells when such a record is not the last one.
# - NPF option combinations rejected in `check_options` (NEWTON with PERCHED, XT3D with
#   ALTERNATIVE_CELL_AVERAGING, ...) are checked by `check_npf_options` (src/gwf/npf.jl,
#   T2.2), not here.
# - File references (TS6, TAS6, OBS6) must exist; they are read (T6.3; OBS6 by T6.7,
#   `read_obs_file`: model and package observations, `GwfSpec.obs`/`BoundarySpec.obs`).

const LENMODELNAME = 16    # ConstantsModule
const LENPACKAGENAME = 16

# gwf.f90 GWF_BASEPKG / GWF_MULTIPKG (in scope; the rest is in UNSUPPORTED_PACKAGES).
const _GWF_BASE_FTYPES = ("DIS6", "DISV6", "DISU6", "NPF6", "STO6", "IC6", "OC6", "OBS6", "HFB6", "GNC6", "BUY6")
const _GWF_MULTI_FTYPES = ("WEL6", "DRN6", "RIV6", "GHB6", "RCH6", "EVT6", "CHD6")

# gwf.f90 ftype_check
function _check_gwf_ftypes(entries, file)
    missing_ = String[]
    any(e -> e.ftype == "IC6", entries) || push!(missing_, "Initial Conditions (IC6) package not specified.")
    any(e -> e.ftype == "NPF6", entries) || push!(missing_, "Node Property Flow (NPF6) Package not specified.")
    isempty(missing_) || throw(MF6InputError(file, 0, join(missing_, " ") * " One or more required package(s) not specified."))
    return nothing
end

# What `_model_packages` needs to know of a model type (T9.1; GWT: src/input/transport.jl).
const _GWF_FTYPES = (;
    component = "GWF", base = _GWF_BASE_FTYPES, multi = _GWF_MULTI_FTYPES, unsupported = UNSUPPORTED_PACKAGES, check = _check_gwf_ftypes,
)

# Loading context. `named`: the line that names each input file (T6.22: where an
# `openfile` error is reported), by file name as written.
struct _Loader
    simdir::String
    strict::Bool
    named::Dict{String, InputLine}
    exports::Vector{ArrayExport}
end
_Loader(simdir, strict) = _Loader(simdir, strict, Dict{String, InputLine}(), ArrayExport[])

_name!(ld::_Loader, fname, l::InputLine) = (get!(ld.named, String(fname), l); nothing)

# T6.22: the file types MF6 loads through IdmMf6File.f90 `open_mf6file`, which reports a
# blank name as 'File unspecified' (models, exchanges, IDM packages and their FILEIN
# subpackages TVK6, TVS6); the others go straight to `openfile` (IMS6, ATS6, TS6, TAS6,
# OBS6 FILEIN, GNC6 FILEIN of an exchange, and CHD6, DRN6, EVT6, GHB6, RCH6, RIV6, WEL6,
# which ModflowInput.f90 `readarray` opens first to look for READASARRAYS/READARRAYGRID).
const _READARRAY_FTYPES = ("CHD6", "DRN6", "EVT6", "GHB6", "RCH6", "RIV6", "WEL6", "SPC6")
const _OPENFILE_FTYPES = ("IMS6", "ATS6 FILEIN", "TS6 FILEIN", "TAS6 FILEIN", "OBS6 FILEIN", "GNC6 FILEIN", _READARRAY_FTYPES...)

_rel(ld::_Loader, path) = relpath(path, ld.simdir)

function _read_package(ld::_Loader, fname::AbstractString, ftype::AbstractString, component::AbstractString; nper = nothing)
    _check_input_file(ld, fname, ftype)
    at = get(ld.named, fname, nothing)
    return read_input_file(_resolve_path(fname, ld.simdir); ftype, component, simdir = ld.simdir, fname, at, nper)
end

# T6.22: whether input file `fname` of type `ftype` opens as in MF6: a blank name is
# 'File unspecified' (`open_mf6file`) or `openfile`'s error (`_OPENFILE_FTYPES`); TDIS6
# first checks that the file exists (SourceLoad.F90 `load_simnam`: `inquire(exist)`,
# false for a directory); then `openfile` (`check_openfile`).
function _check_input_file(ld::_Loader, fname::AbstractString, ftype::AbstractString; at = get(ld.named, fname, nothing))
    path = _resolve_path(fname, ld.simdir)
    if isempty(strip(fname)) && !(ftype in _OPENFILE_FTYPES)
        msg = "File unspecified, cannot load model or package type \"$(first(split(ftype)))\"."
        at isa InputLine ? input_error(at, msg) : throw(MF6InputError(something(at, ld.simdir), 0, msg))
    elseif ftype == "TDIS6" && !isfile(path)
        msg = "Simulation TIMING input file \"$(strip(fname))\" does not exist."
        at isa InputLine ? input_error(at, msg) : throw(MF6InputError(path, 0, msg))
    end
    check_openfile(path, strip(fname); at)
    return nothing
end

# T6.22: a FILEOUT (or LIST) name of option set `o` (`name`, on the line of `tag`) as MF6
# opens it (`openfile` with status REPLACE): a blank name, a directory that does not exist
# or a name that is a directory fail at load, the rest when the output is opened
# (`_output_path`, which also checks that the file may be written). `binary`: an
# UNFORMATTED STREAM file.
function _fileout(ld::_Loader, o::OptionSet, name::AbstractString, tag::AbstractString; binary::Bool = false)
    fname = option(o, name, nothing)
    isnothing(fname) && return ""
    _check_fileout(ld.simdir, fname; binary, at = option_line(o, tag))
    return fname
end

# FILEIN names of an option set, checked to open (T6.22: `_check_input_file`; a blank
# name is '' from `load_io_tag`).
function _filein(ld::_Loader, o::OptionSet, name::AbstractString, tag::AbstractString)
    files = option(o, name, String[])::Vector{String}
    l = option_line(o, tag; last = true)
    for fname in files
        _check_input_file(ld, fname, tag in ("TVK6", "TVS6") ? tag : "$tag FILEIN"; at = l)
        isnothing(l) || _name!(ld, fname, l)
    end
    return copy(files)
end

function _required(arrays, name, file, block = "GRIDDATA")
    haskey(arrays, name) || throw(MF6InputError(file, 0, "Error in $block block: $(uppercase(name)) not found."))
    return arrays[name]
end

_opt_array(arrays, name) = haskey(arrays, name) ? vec(arrays[name]) : nothing

# ---------------------------------------------------------------------------------------
# TDIS
# ---------------------------------------------------------------------------------------

const _TIME_UNITS = ("UNKNOWN", "SECONDS", "MINUTES", "HOURS", "DAYS", "YEARS")
const _TIME_UNIT_SYMBOLS = (:undefined, :seconds, :minutes, :hours, :days, :years)

# tdis.f90 check_tdis_timing: the first problem only (it returns after each).
function _check_tdis_timing(path, perlen, nstp, tsmult)
    tstart = 0.0
    for kper in eachindex(perlen)
        nstp[kper] <= 0 && throw(MF6InputError(path, 0, "Number of time steps less than one  for stress period $kper"))
        if perlen[kper] == 0.0
            @warn "$path: PERLEN is zero for stress period $kper. PERLEN must not be zero for transient periods."
            return nothing
        end
        tsmult[kper] <= 0.0 && throw(MF6InputError(path, 0, "TSMULT must be greater than 0.0  for stress period $kper"))
        perlen[kper] < 0.0 && throw(MF6InputError(path, 0, "PERLEN cannot be less than 0.0  for stress period $kper"))
        dt = 0.0
        tend = tstart
        for kstp in 1:nstp[kper]
            if kstp == 1
                dt = perlen[kper] / nstp[kper]
                tsmult[kper] != 1.0 && (dt = perlen[kper] * (1.0 - tsmult[kper]) / (1.0 - tsmult[kper]^nstp[kper]))
            else
                dt *= tsmult[kper]
            end
            tend = tstart + dt
            tstart == tend && throw(MF6InputError(path, 0, "Time step length of $dt is too small in period $kper and time step $kstp"))
        end
        tstart = tend
    end
    return nothing
end

function _load_tdis(ld::_Loader, fname)
    f = _read_package(ld, fname, "TDIS6", "SIM")
    o = read_options(f, "OPTIONS")
    ld.strict && check_options(o, "sim-tdis", "TDIS6", "simulation")
    time_units = :undefined
    if has_option(o, "time_units")
        i = findfirst(==(o.values["time_units"]), _TIME_UNITS)
        isnothing(i) && input_error(option_line(o, "TIME_UNITS"), "Unrecognized input value for TIME_UNITS option.")
        time_units = _TIME_UNIT_SYMBOLS[i]
    end
    ats = _filein(ld, o, "ats6_filename", "ATS6")
    length(ats) > 1 && input_error(option_line(o, "ATS6"; last = true), "Multiple ATS6 FILEIN entries; only one is allowed")
    d = read_options(f, "DIMENSIONS")
    np = option(d, "nper", 1)
    np >= 1 || input_error(option_line(d, "NPER"), "NPER must be greater than zero")
    pd = read_tdis_perioddata(f)
    _check_tdis_timing(f.path, pd.perlen, pd.nstp, pd.tsmult)
    return TdisSpec(;
        perlen = pd.perlen, nstp = Int32.(pd.nstp), tsmult = pd.tsmult, time_units,
        start_date_time = option(o, "start_date_time", ""), ats_file = isempty(ats) ? "" : ats[1],
        ats = isempty(ats) ? nothing : _load_ats(ld, ats[1], length(pd.perlen)), file = _rel(ld, f.path),
    )
end

# ATS6 (T6.16; ats.f90 `ats_read_options`, `ats_read_dimensions`, `ats_read_timing`,
# `ats_check_timing`): up to MAXATS PERIODDATA records; records not given stay zero (and
# fail the IPERATS check, as in MF6).
function _load_ats(ld::_Loader, fname::AbstractString, np::Integer)
    f = _read_package(ld, fname, "ATS6", "SIM")
    # ats.f90 `ats_read_options`: MF6 knows no ATS option (also without `strict`).
    ob = find_block(f, "OPTIONS")
    if !isnothing(ob) && !isempty(ob.lines)
        input_error(ob.lines[1], "Unknown ATS option: $(keyword(ob.lines[1], 1))")
    end
    # `ats_read_dimensions` (the required blocks are checked by `read_input_file`);
    # MAXATS is 0 unless given (`ats_allocate_scalars`).
    maxats = 0
    for l in find_block(f, "DIMENSIONS").lines
        k = keyword(l, 1)
        k == "MAXATS" || input_error(l, "Unknown ATS dimension: $k")
        maxats = get_int(l, 2; name = "MAXATS", block = "DIMENSIONS", caps = true)
    end
    # `ats_read_timing`: MAXATS records, then `terminateblock` reads the END line.
    lines = find_block(f, "PERIODDATA").lines
    length(lines) > maxats && input_error(lines[maxats + 1], "LOOKING FOR 'END PERIODDATA'.  FOUND: '$(strip(lines[maxats + 1].text))'.")
    length(lines) < maxats && throw(MF6InputError(f.path, 0, "Unexpected end of file reached."))
    col(i, T, name) = T[T === Int32 ? get_int(l, i; name, block = "PERIODDATA") : get_double(l, i; name, block = "PERIODDATA") for l in lines]
    ats = AtsSpec(;
        iperats = col(1, Int32, "IPERATS"), dt0 = col(2, Float64, "DT0"), dtmin = col(3, Float64, "DTMIN"),
        dtmax = col(4, Float64, "DTMAX"), dtadj = col(5, Float64, "DTADJ"), dtfailadj = col(6, Float64, "DTFAILADJ"),
        file = String(fname),
    )
    # `ats_check_timing` (numbers as Fortran G15.7).
    g(x) = _fortran_g15_7(x)
    errs = String[]
    for n in 1:maxats
        k, dt0, dtmin, dtmax = ats.iperats[n], ats.dt0[n], ats.dtmin[n], ats.dtmax[n]
        k < 1 && push!(errs, "IPERATS must be greater than zero.  Found $k for ATS PERIODDATA record $n")
        k > np && @warn "$(f.path): IPERATS greater than NPER.  Found $k for ATS PERIODDATA record $n"
        dt0 < 0.0 && push!(errs, "DT0 must be >= zero.  Found $(g(dt0)) for ATS PERIODDATA record $n")
        dtmin <= 0.0 && push!(errs, "DTMIN must be > zero.  Found $(g(dtmin)) for ATS PERIODDATA record $n")
        dtmax <= 0.0 && push!(errs, "DTMAX must be > zero.  Found $(g(dtmax)) for ATS PERIODDATA record $n")
        dtmin > dtmax && push!(errs, "DTMIN must be < dtmax.  Found $(g(dtmin))$(g(dtmax)) for ATS PERIODDATA record $n")
        for (name, v) in (("DTADJ", ats.dtadj[n]), ("DTFAILADJ", ats.dtfailadj[n]))
            v != 0.0 && v < 1.0 && push!(errs, "$name must be 0 or >= 1.0.  Found $(g(v)) for ATS PERIODDATA record $n")
        end
    end
    isempty(errs) || throw(MF6InputError(f.path, 0, join(errs, "\n")))
    return ats
end

# Fortran `G15.7` (no scale factor): fixed notation for 0.1 <= |x| < 1e7 and 0 (as
# `1PG15.7`, `_fortran_g`), else `E15.7` with a mantissa in [0.1, 1).
function _fortran_g15_7(x::Float64)
    (x == 0 || 0.1 <= abs(x) < 1.0e7) && return _fortran_g(x, 15, 7)
    s = @sprintf("%.6E", x)
    p = findfirst('E', s)
    ex = parse(Int, s[(p + 1):end]) + 1
    m = (x < 0 ? "-" : "") * "0." * replace(s[1:(p - 1)], "-" => "", "." => "")
    return lpad(m * "E" * (ex < 0 ? "-" : "+") * lpad(string(abs(ex)), 2, '0'), 15)
end

# ---------------------------------------------------------------------------------------
# Discretization
# ---------------------------------------------------------------------------------------

const _LENGTH_UNITS = ("FEET", "METERS", "CENTIMETERS")
const _LENGTH_UNIT_SYMBOLS = (:feet, :meters, :centimeters)

# Dis.f90 source_options: an unknown LENGTH_UNITS leaves the unit undefined (no error).
function _dis_options(o::OptionSet)
    lu = option(o, "length_units", "")
    i = findfirst(==(lu), _LENGTH_UNITS)
    return (;
        length_units = isnothing(i) ? :undefined : _LENGTH_UNIT_SYMBOLS[i],
        nogrb = option(o, "nogrb", false), grb_file = option(o, "grb6_filename", ""),
        xorigin = option(o, "xorigin", 0.0), yorigin = option(o, "yorigin", 0.0),
        angrot = option(o, "angrot", 0.0),
    )
end

# VERTICES block: `iv xv yv`, iv = 1..nvert in order (Disv.f90 source_vertices).
function _read_vertices(b::InputBlock, nvert::Integer)
    length(b.lines) == nvert || input_error(b, "found $(length(b.lines)) vertices, expected NVERT = $nvert")
    v = zeros(2, nvert)
    for (r, l) in enumerate(b.lines)
        get_int(l, 1; name = "IV", block = b.name) == r || input_error(l, "VERTICES input sequence violation (expected vertex $r).")
        v[1, r] = get_double(l, 2; name = "XV", block = b.name)
        v[2, r] = get_double(l, 3; name = "YV", block = b.name)
    end
    return v
end

# CELL2D block: `icell2d xc yc ncvert icvert(ncvert)` (Disv.f90 source_cell2d).
function _read_cell2d(b::InputBlock, ncell::Integer, nvert::Integer)
    length(b.lines) == ncell || input_error(b, "found $(length(b.lines)) CELL2D records, expected $ncell")
    xy = zeros(2, ncell)
    icv = Vector{Vector{Int32}}(undef, ncell)
    for (r, l) in enumerate(b.lines)
        get_int(l, 1; name = "ICELL2D", block = b.name) == r || input_error(l, "ICELL2D input sequence violation.")
        xy[1, r] = get_double(l, 2; name = "XC", block = b.name)
        xy[2, r] = get_double(l, 3; name = "YC", block = b.name)
        nc = get_int(l, 4; name = "NCVERT", block = b.name)
        nc >= 0 || input_error(l, "NCVERT must not be negative")
        iv = Vector{Int32}(undef, nc)
        for j in 1:nc
            x = get_int(l, 4 + j; name = "ICVERT", block = b.name)
            1 <= x <= nvert || input_error(l, "ICVERT $x of cell $r is not a vertex number (NVERT = $nvert)")
            iv[j] = x
        end
        icv[r] = iv
    end
    return xy, icv
end

# T9.3: the GRIDDATA arrays of a package with EXPORT_ARRAY_ASCII (LoadMf6File.f90
# `load_*_type`, IdmLogger.f90 `idm_export`): one file per layer on DIS and DISV grids
# (`distype_export_dim`), except for arrays without layers (`flat`), and one file on DISU.
function _export_arrays!(ld::_Loader, o, mname, package, arrays, g::GridDims; flat = ())
    option(o, "export_array_ascii", false) || return nothing
    for name in sort!(collect(keys(arrays)))
        a = arrays[name]
        layers = (length(g.mshape) == 1 || name in flat) ? 0 : g.mshape[1]
        ncol = layers == 0 ? (ndims(a) == 2 ? size(a, 1) : length(a)) : last(g.mshape)
        push!(ld.exports, ArrayExport(lowercase("$mname-$package.$name"), layers, ncol, vec(a)))
    end
    return nothing
end

function _load_dis(ld::_Loader, e::PackageEntry, mname, component = "GWF")
    f = _read_package(ld, e.file, e.ftype, component)
    ctx = "model '$mname'"
    o = read_options(f, "OPTIONS")
    kind = f.dfn.subcomponent
    if ld.strict
        kind == "DISV" && check_feature(f.path, :disv, "DISV6 discretization ($ctx)")
        kind == "DISU" && check_feature(f.path, :disu, "DISU6 discretization ($ctx)")
        check_options(o, f.dfn.name, e.ftype, ctx)
    end
    g = grid_dims(f)
    gd = find_block(f, "GRIDDATA")
    arrays = read_array_block(gd, f.dfn, g; simdir = ld.simdir)
    _export_arrays!(ld, o, mname, kind, arrays, g; flat = ("delr", "delc", "top"))
    req(n) = _required(arrays, n, f.path)
    common = _dis_options(o)
    # T6.22: DiscretizationBase.f90 `dis_ar` opens the GRB6 FILEOUT file (`write_grb`)
    common.nogrb || _fileout(ld, o, "grb6_filename", "GRB6"; binary = true)
    file = _rel(ld, f.path)
    if kind == "DIS"
        nlay, nrow, ncol = g.mshape
        idomain = haskey(arrays, "idomain") ? arrays["idomain"] : ones(Int32, ncol, nrow, nlay)
        return DisSpec(;
            nlay, nrow, ncol, delr = req("delr"), delc = req("delc"), top = req("top"),
            botm = req("botm"), idomain, common..., file,
        )
    elseif kind == "DISV"
        nlay, ncpl = g.mshape
        nvert = g.dims["NVERT"]
        nvert >= 1 || input_error(find_block(f, "DIMENSIONS"), "required input dimension \"NVERT\" not found or not positive")
        vb = find_block(f, "VERTICES")
        cb = find_block(f, "CELL2D")
        isnothing(vb) && throw(MF6InputError(f.path, 0, "Required Vertex arrays not found."))
        isnothing(cb) && throw(MF6InputError(f.path, 0, "Required cell vertex array(s) [ICELL2D, NCVERT, ICVERT] not found."))
        xy, icv = _read_cell2d(cb, ncpl, nvert)
        idomain = haskey(arrays, "idomain") ? arrays["idomain"] : ones(Int32, ncpl, nlay)
        return DisvSpec(;
            nlay, ncpl, nvert, top = req("top"), botm = req("botm"), idomain,
            vertices = _read_vertices(vb, nvert), cell_center = xy, cell_vertices = icv, common..., file,
        )
    else
        nodes = g.mshape[1]
        nja = g.dims["NJA"]
        nja >= 1 || input_error(find_block(f, "DIMENSIONS"), "required input dimension \"NJA\" not found or not positive")
        nvert = g.dims["NVERT"]
        cd = find_block(f, "CONNECTIONDATA")
        conn = read_array_block(cd, f.dfn, g; simdir = ld.simdir)
        creq(n) = _required(conn, n, f.path, "CONNECTIONDATA")
        vertices = zeros(2, 0)
        xy = zeros(2, 0)
        icv = Vector{Int32}[]
        if nvert > 0
            vb = find_block(f, "VERTICES")
            cb = find_block(f, "CELL2D")
            isnothing(vb) || (vertices = _read_vertices(vb, nvert))
            isnothing(cb) || ((xy, icv) = _read_cell2d(cb, nodes, nvert))
        end
        iac = creq("iac")
        sum(Int, iac) == nja || input_error(cd, "The sum of IAC ($(sum(Int, iac))) does not equal NJA ($nja).")
        return DisuSpec(;
            nodes, nja, nvert, top = req("top"), bot = req("bot"), area = req("area"),
            idomain = haskey(arrays, "idomain") ? arrays["idomain"] : ones(Int32, nodes),
            iac, ja = creq("ja"), ihc = creq("ihc"), cl12 = creq("cl12"), hwva = creq("hwva"),
            angldegx = haskey(conn, "angldegx") ? conn["angldegx"] : nothing,
            vertices, cell_center = xy, cell_vertices = icv,
            vertical_offset_tolerance = option(o, "vertical_offset_tolerance", 0.0), common..., file,
        )
    end
end

# The active cells (IDOMAIN > 0) by user node.
_active(dis::AbstractDisSpec) = idomain_user(dis) .> 0

# ---------------------------------------------------------------------------------------
# NPF, STO, IC, OC
# ---------------------------------------------------------------------------------------

const _CELL_AVERAGING = Dict("LOGARITHMIC" => :logarithmic, "AMT-LMK" => :amt_lmk, "AMT-HMK" => :amt_hmk, "HARMONIC" => :harmonic)

function _load_npf(ld::_Loader, e::PackageEntry, mname, dis::AbstractDisSpec, np::Integer)
    f = _read_package(ld, e.file, e.ftype, "GWF")
    ctx = "model '$mname'"
    o = read_options(f, "OPTIONS")
    ld.strict && check_options(o, f.dfn.name, e.ftype, ctx)
    arrays = read_array_block(find_block(f, "GRIDDATA"), f.dfn, grid_dims(dis); simdir = ld.simdir)
    _export_arrays!(ld, o, mname, "NPF", arrays, grid_dims(dis))
    icelltype = vec(_required(arrays, "icelltype", f.path))
    k = vec(_required(arrays, "k", f.path))
    k22overk = option(o, "k22overk", false)
    k33overk = option(o, "k33overk", false)
    (k33overk && !haskey(arrays, "k33")) && throw(MF6InputError(f.path, 0, "K33OVERK option specified but K33 not specified."))
    (k22overk && !haskey(arrays, "k22")) && throw(MF6InputError(f.path, 0, "K22OVERK option specified but K22 not specified."))
    if ld.strict
        act = _active(dis)
        any(i -> act[i] && icelltype[i] != 0, eachindex(icelltype)) &&
            check_feature(f.path, :convertible, "convertible cells (NPF6 ICELLTYPE /= 0 in an active cell, $ctx)")
    end
    tvk_files = _filein(ld, o, "tvk6_filename", "TVK6")
    return NpfSpec(;
        icelltype, k, k22 = _opt_array(arrays, "k22"), k33 = _opt_array(arrays, "k33"),
        angle1 = _opt_array(arrays, "angle1"), angle2 = _opt_array(arrays, "angle2"),
        angle3 = _opt_array(arrays, "angle3"), wetdry = _opt_array(arrays, "wetdry"),
        cell_averaging = _CELL_AVERAGING[option(o, "alternative_cell_averaging", "HARMONIC")],
        thickstrt = option(o, "thickstrt", false), variablecv = option(o, "variablecv", false),
        dewatered = option(o, "dewatered", false), perched = option(o, "perched", false),
        rewet = option(o, "rewet", false), wetfct = option(o, "wetfct", 1.0),
        iwetit = option(o, "iwetit", 1), ihdwet = option(o, "ihdwet", 0),
        xt3d = option(o, "xt3d", false), xt3d_rhs = option(o, "rhs", false),
        highest_cell_saturation = option(o, "highest_cell_saturation", false), k22overk, k33overk,
        save_flows = option(o, "save_flows", false), print_flows = option(o, "print_flows", false),
        save_specific_discharge = option(o, "save_specific_discharge", false),
        save_saturation = option(o, "save_saturation", false),
        tvk_files, tvk = _load_tv(ld, tvk_files, "TVK6", f.path, mname, dis, np), file = _rel(ld, f.path),
    )
end

# gwf-sto.f90 source_data: negative SS / SY in an active cell.
function _check_nonnegative(f, name, a, dis::AbstractDisSpec)
    g = grid_dims(dis)
    act = _active(dis)
    for n in eachindex(a)
        if act[n] && a[n] < 0
            throw(MF6InputError(f.path, 0, "Error in $name DATA: $name value in cell $(_shape_string(cellid(g, n))) is less than zero ($(a[n]))."))
        end
    end
    return nothing
end

function _load_sto(ld::_Loader, e::PackageEntry, mname, dis::AbstractDisSpec, np::Integer)
    f = _read_package(ld, e.file, e.ftype, "GWF"; nper = np)
    ctx = "model '$mname'"
    o = read_options(f, "OPTIONS")
    ld.strict && check_options(o, f.dfn.name, e.ftype, ctx)
    arrays = read_array_block(find_block(f, "GRIDDATA"), f.dfn, grid_dims(dis); simdir = ld.simdir)
    _export_arrays!(ld, o, mname, "STO", arrays, grid_dims(dis))
    iconvert = vec(_required(arrays, "iconvert", f.path))
    ss = vec(_required(arrays, "ss", f.path))
    sy = _opt_array(arrays, "sy")
    act = _active(dis)
    isconv = any(i -> act[i] && iconvert[i] != 0, eachindex(iconvert))  # MF6 checks reduced nodes
    (isconv && isnothing(sy)) && throw(MF6InputError(f.path, 0, "Error in GRIDDATA block: SY not found."))
    _check_nonnegative(f, "SS", ss, dis)
    isnothing(sy) || _check_nonnegative(f, "SY", sy, dis)
    tvs_files = _filein(ld, o, "tvs6_filename", "TVS6")
    sto = StoSpec(;
        iconvert, ss, sy, storagecoefficient = option(o, "storagecoefficient", false),
        ss_confined_only = option(o, "ss_confined_only", false), save_flows = option(o, "save_flows", false),
        periods = read_sto_periods(f), tvs_files,
        tvs = _load_tv(ld, tvs_files, "TVS6", f.path, mname, dis, np), file = _rel(ld, f.path),
    )
    if ld.strict && any(i -> act[i] && iconvert[i] != 0, eachindex(iconvert)) && any(k -> is_transient(sto, k), 1:np)
        check_feature(f.path, :convertible_storage, "convertible storage (STO6 ICONVERT /= 0 in an active cell with a transient period, $ctx)")
    end
    return sto
end

function _load_ic(ld::_Loader, e::PackageEntry, mname, dis::AbstractDisSpec, component = "GWF")
    f = _read_package(ld, e.file, e.ftype, component)
    o = read_options(f, "OPTIONS")
    ld.strict && check_options(o, f.dfn.name, e.ftype, "model '$mname'")
    arrays = read_array_block(find_block(f, "GRIDDATA"), f.dfn, grid_dims(dis); simdir = ld.simdir)
    _export_arrays!(ld, o, mname, "IC", arrays, grid_dims(dis))
    return IcSpec(; strt = vec(_required(arrays, "strt", f.path)), file = _rel(ld, f.path))
end

function _load_oc(ld::_Loader, e::PackageEntry, mname, np::Integer, component = "GWF")
    f = _read_package(ld, e.file, e.ftype, component; nper = np)
    dv = OC_RTYPES[f.dfn.name][2]  # T9.1: the dependent variable, HEAD or CONCENTRATION
    o = read_options(f, "OPTIONS")
    ld.strict && check_options(o, f.dfn.name, e.ftype, "model '$mname'")
    # OutputControl.f90 `oc_source_options`: the files are opened as the options are read
    # (T6.22).
    head_file = _fileout(ld, o, "$(lowercase(dv))file", dv; binary = true)
    budget_file = _fileout(ld, o, "budgetfile", "BUDGET"; binary = true)
    budgetcsv_file = _fileout(ld, o, "budgetcsvfile", "BUDGETCSV")
    periods = read_oc_periods(f)
    # OutputControl.f90 oc_rp; T6.21: OutputControlData.f90 `ocd_rp_check`, a SAVE that
    # selects steps (`save_steps%any()`) needs the file of the OPTIONS block (also after
    # `HEAD` alone there).
    for (b, recs) in zip(find_blocks(f, "PERIOD"), periods.data)
        for (r, rec) in enumerate(recs)
            anystep = rec.setting in (:all, :first, :last) || (rec.setting === :frequency ? only(rec.steps) > 0 : !isempty(rec.steps))
            if rec.action === :save && anystep && isempty(rec.rtype == dv ? head_file : budget_file)
                t = rec.rtype
                input_error(b.lines[r], " REQUESTING TO SAVE $t BUT $t SAVE FILE NOT SPECIFIED. $t SAVE FILE MUST BE SPECIFIED IN OUTPUT CONTROL OPTIONS.")
            end
        end
    end
    return OcSpec(;
        head_file, budget_file, budgetcsv_file, head_print_format = _print_format(o), periods,
        file = _rel(ld, f.path),
    )
end

# OutputControl.f90 `source_options` (also gwt-ist.f90): a print format only when COLUMNS,
# WIDTH, DIGITS and FORMAT are all given (T6.23: not for `PRINT_FORMAT` alone, nor a record
# that ends early).
_print_format(o::OptionSet) = all(k -> has_option(o, k), ("columns", "width", "digits", "format")) ?
    PrintFormat(option(o, "columns", 10), option(o, "width", 15), option(o, "digits", 6), option(o, "format", "GENERAL")) : nothing

# ---------------------------------------------------------------------------------------
# Stress packages
# ---------------------------------------------------------------------------------------

# BoundaryPackageExt.f90 cellid_to_nlist: a list cellid must be in an active cell.
function _check_active_list(f::InputFile, sp::StressPeriods{PeriodList}, dis::AbstractDisSpec)
    g = grid_dims(dis)
    idom = idomain_user(dis)
    for (b, p) in zip(find_blocks(f, "PERIOD"), sp.data)
        for (r, n) in enumerate(p.nodeu)
            idom[n] > 0 && continue
            msg = "Cell is outside active grid domain: $(_shape_string(cellid(g, n)))"
            length(b.lines) == length(p.nodeu) ? input_error(b.lines[r], msg) :
                input_error(b, "PERIOD $(block_number(b)), record $r: $msg")
        end
    end
    return nothing
end

# READARRAYGRID (T6.18): BoundaryPackageExt.f90 `nodeu_to_nlist` leaves out the records at
# cells that are not active (`get_nodenumber(nodeu, 0) <= 0`), without an error.
function _drop_inactive(sp::StressPeriods{PeriodList}, dis::AbstractDisSpec)
    idom = idomain_user(dis)
    data = map(sp.data) do p
        keep = [idom[n] > 0 for n in p.nodeu]
        all(keep) && return p
        PeriodList(p.nodeu[keep], p.bound[:, keep], p.auxvar[:, keep], p.boundname, p.ts)
    end
    return StressPeriods(sp.iper, data)
end

# TS6 and TAS6 files of a stress package (T6.3; TimeSeriesManager.f90 `HashBndTimeSeries`:
# a later series of the same name replaces the earlier one), and every name the period
# data use must be one of them (`read_value_or_time_series`, `MakeTasLink`).
function _load_time_series(ld::_Loader, f::InputFile, ts_files, tas_files, periods, g::GridDims)
    ts = Dict{Symbol, TimeSeries}()
    # TimeSeriesManager.f90 `add_tsfile` (T6.1, from the T6.3 merge): a file named twice.
    seen = Set{String}()
    for fname in ts_files
        fname in seen && throw(MF6InputError(f.path, 0, "Found duplicate time-series file name: $fname"))
        push!(seen, fname)
    end
    for fname in ts_files, s in read_time_series_file(_resolve_path(fname, ld.simdir); simdir = ld.simdir, file = fname)
        ts[s.name] = s
    end
    tas = Dict{Symbol, TimeArraySeries}()
    # TimeArraySeries.f90 read_next_array: DIS and DISV only (MODEL_SHAPE of length 2 or 3).
    (isempty(tas_files) || length(g.mshape) >= 2) ||
        throw(MF6InputError(f.path, 0, "Time array series is not supported for selected discretization type."))
    ncpl = prod(g.mshape[2:end])
    for fname in tas_files
        s = read_time_array_series_file(_resolve_path(fname, ld.simdir), ncpl; simdir = ld.simdir, rowlen = g.mshape[end], file = fname)
        tas[s.name] = s
    end
    for (k, p) in zip(periods.iper, periods.data)
        if p isa PeriodList
            for r in p.ts
                haskey(ts, r.name) ||
                    throw(MF6InputError(f.path, 0, "PERIOD $k, record $(r.row): Error in list input. Expected numeric value or time-series name, but found '$(r.name)'."))
            end
        else
            for name in values(p.tas)
                haskey(tas, name) || throw(MF6InputError(f.path, 0, "PERIOD $k: Error: Time-array series \"$name\" not found."))
            end
        end
    end
    return ts, tas
end

function _load_boundary(ld::_Loader, e::PackageEntry, mname, dis::AbstractDisSpec, np::Integer, component = "GWF")
    f = _read_package(ld, e.file, e.ftype, component; nper = np)
    ctx = "model '$mname'"
    kind = Symbol(rstrip(e.ftype, '6'))
    o = read_options(f, "OPTIONS")
    d = read_options(f, "DIMENSIONS")
    option(o, "mover", false) && unsupported(f.path, "$(e.ftype) option MOVER (MVR6 is out of scope; package '$(e.name)', $ctx)")
    ld.strict && check_options(o, f.dfn.name, e.ftype, "package '$(e.name)', $ctx")
    auxnames = option(o, "auxiliary", String[])::Vector{String}
    # BoundaryPackageExt.f90 source_options: AUXMULTNAME names an auxiliary variable.
    auxmultname = option(o, "auxmultname", "")
    auxmultcol = 0
    if !isempty(auxmultname)
        l = option_line(o, "AUXMULTNAME")
        isempty(auxnames) && input_error(l, "AUXMULTNAME was specified as $auxmultname but no AUX variables specified.")
        auxmultcol = something(findfirst(==(auxmultname), auxnames), 0)
        auxmultcol == 0 && input_error(l, "AUXMULTNAME was specified as $auxmultname but no AUX variable found with this name.")
    end
    g = grid_dims(dis)
    readasarrays = f.dfn.name in ("gwf-rcha", "gwf-evta")
    readarraygrid = f.dfn.name in _ARRAYGRID_PACKAGES
    if readasarrays
        schema = nothing
        periods = read_array_periods(f, g; simdir = ld.simdir)
    elseif readarraygrid
        schema, periods = read_arraygrid_periods(f, g; simdir = ld.simdir)
        periods = _drop_inactive(periods, dis)
    else
        schema, periods = read_list_periods(f, g; simdir = ld.simdir)
        _check_active_list(f, periods, dis)
    end
    if ld.strict
        hasts = readasarrays ? any(p -> !isempty(p.tas), periods.data) : any(p -> !isempty(p.ts), periods.data)
        hasts && check_feature(f.path, :timeseries, "time-series values ($(readasarrays ? "TAS6" : "TS6")) in package '$(e.name)' ($ctx)")
    end
    ts_files = _filein(ld, o, "ts6_filename", "TS6")
    tas_files = _filein(ld, o, "tas6_filename", "TAS6")
    timeseries, timearrayseries = _load_time_series(ld, f, ts_files, tas_files, periods, g)
    obs_files = _filein(ld, o, "obs6_filename", "OBS6")
    # BoundaryPackage.f90 bnd_options: one OBS6 file per package.
    length(obs_files) > 1 && input_error(
        option_line(o, "OBS6"; last = true), "Multiple OBS6 keywords detected in OPTIONS block. Only one OBS6 entry allowed for a package.",
    )
    obs = isempty(obs_files) ? nothing :
        read_obs_file(_resolve_path(only(obs_files), ld.simdir), kind, dis; simdir = ld.simdir, file = only(obs_files))
    return BoundarySpec{kind}(;
        name = e.name, readasarrays, auxnames, auxmultname, auxmultcol,
        auxdepthname = option(o, "auxdepthname", ""), boundnames = option(o, "boundnames", false),
        fixed_cell = option(o, "fixed_cell", false), nseg = option(d, "nseg", 1),
        surf_rate_specified = option(o, "surf_rate_specified", false),
        maxbound = readarraygrid ? schema.maxbound : option(d, "maxbound", 0),
        print_input = option(o, "print_input", false), print_flows = option(o, "print_flows", false),
        save_flows = option(o, "save_flows", false), auto_flow_reduce = option(o, "auto_flow_reduce", 0.0),
        flow_reduction_length = option(o, "flow_reduction_length", false),
        auto_flow_reduce_auxname = option(o, "auto_flow_reduce_auxname", ""),
        afrcsv_file = _fileout(ld, o, "afrcsvfile", "AUTO_FLOW_REDUCE_CSV"), mover = false,
        ts_files, tas_files, obs_files, obs, timeseries, timearrayseries,
        schema, periods, file = _rel(ld, f.path), highest_saturated = option(o, "highest_saturated", false),
    )
end

# HFB6 (T6.11; gwf-hfb.f90 `source_options`, `source_dimensions`; the PERIOD blocks are
# read here, the cells resolved to reduced nodes by the engine, `hfb_barriers`).
function _load_hfb(ld::_Loader, e::PackageEntry, mname, dis::AbstractDisSpec, np::Integer)
    f = _read_package(ld, e.file, e.ftype, "GWF"; nper = np)
    o = read_options(f, "OPTIONS")
    d = read_options(f, "DIMENSIONS")
    ld.strict && check_options(o, f.dfn.name, e.ftype, "package '$(e.name)', model '$mname'")
    maxhfb = option(d, "maxhfb", 0)
    maxhfb > 0 || throw(MF6InputError(f.path, 0, "MAXHFB must be specified with value greater than zero."))
    s = list_schema(f.dfn, grid_dims(dis), PackageOptions(; maxbound = maxhfb))
    blocks = find_blocks(f, "PERIOD")
    data = HfbPeriod[]
    for b in blocks
        p = read_list_block(b, s; simdir = ld.simdir)
        cells = reshape(p.nodeu, 2, :)
        push!(data, HfbPeriod(cells[1, :], cells[2, :], p.bound[1, :]))
    end
    return HfbSpec(;
        name = e.name, print_input = option(o, "print_input", false), maxhfb,
        periods = StressPeriods([block_number(b) for b in blocks], data), file = _rel(ld, f.path),
    )
end

# GNC6 (T6.13; GhostNode.f90 `read_options`, `read_dimensions`, `read_data`): read with
# MF6's own parser rules, not IDM. `dis1` is the grid of the ghost-node cells (`cellidn`)
# and of the contributing cells (`cellidsj`), `dis2` that of `cellidm` (another model's grid
# for an exchange). A contributing cell of all zeros is none (`allow_zero`). The cells must
# be active (IDOMAIN > 0): MF6's "Cell is outside active grid domain"; a contributing cell
# with IDOMAIN 0 has reduced node 0 in MF6 (`nodeu_to_noder`) and counts as none, only
# IDOMAIN < 0 is the error there (`nodesj < 0`).
function _load_gnc(ld::_Loader, fname, name, dis1::AbstractDisSpec, mname1, dis2::AbstractDisSpec = dis1, mname2 = mname1)
    f = _read_package(ld, fname, "GNC6", "GWF")
    opts = Dict{String, Bool}("PRINT_INPUT" => false, "PRINT_FLOWS" => false, "I2KN" => false, "EXPLICIT" => false)
    ob = find_block(f, "OPTIONS")
    if !isnothing(ob)
        for l in ob.lines
            k = keyword(l, 1)
            haskey(opts, k) || input_error(l, "Unknown GNC option: $k")
            opts[k] = true
        end
    end
    numgnc = 0
    numalphaj = 0
    for l in find_block(f, "DIMENSIONS").lines
        k = keyword(l, 1)
        if k == "NUMGNC"
            numgnc = get_int(l, 2; name = "NUMGNC", block = "DIMENSIONS", caps = true)
        elseif k == "NUMALPHAJ"
            numalphaj = get_int(l, 2; name = "NUMALPHAJ", block = "DIMENSIONS", caps = true)
        else
            input_error(l, "Unknown GNC dimension: $k")
        end
    end
    g1, g2 = grid_dims(dis1), grid_dims(dis2)
    nd1, nd2 = ncelldim(g1), ncelldim(g2)
    idom1, idom2 = idomain_user(dis1), idomain_user(dis2)
    b = find_block(f, "GNCDATA")
    length(b.lines) == numgnc || input_error(b, "GNCDATA has $(length(b.lines)) records, but NUMGNC is $numgnc")
    noden = zeros(Int32, numgnc)
    nodem = zeros(Int32, numgnc)
    nodesj = zeros(Int32, numalphaj, numgnc)
    alphasj = zeros(numalphaj, numgnc)
    for (k, l) in enumerate(b.lines)
        # GhostNode.f90 `read_data`: GetCellid (GetInteger per index) and GetDouble, so a
        # value missing at the end of the line is `ReadScalarError` (T6.21).
        pos = 0
        function cid(g, nd, idom, mname; allow_zero = false)
            c = ntuple(d -> get_int(l, pos + d; name = "cellid", block = b.name), nd)
            pos += nd
            allow_zero && all(==(0), c) && return Int32(0)
            valid_cellid(g, c) || input_error(l, "Cell is outside the model grid: $(_shape_string(c)) (grid $(_shape_string(g.mshape)))")
            u = user_node(g, c)
            (idom[u] > 0 || (allow_zero && idom[u] == 0)) ||
                input_error(l, "$(uppercase(mname)) Cell is outside active grid domain: $(_shape_string(c))")
            return Int32(u)
        end
        noden[k] = cid(g1, nd1, idom1, mname1)
        nodem[k] = cid(g2, nd2, idom2, mname2)
        for j in 1:numalphaj
            nodesj[j, k] = cid(g1, nd1, idom1, mname1; allow_zero = true)
        end
        for j in 1:numalphaj
            alphasj[j, k] = get_double(l, pos + j; name = "alphasj", block = b.name)
        end
    end
    return GncSpec(;
        name, print_input = opts["PRINT_INPUT"], print_flows = opts["PRINT_FLOWS"], explicit = opts["EXPLICIT"],
        i2kn = opts["I2KN"], numalphaj, noden, nodem, nodesj, alphasj, file = _rel(ld, f.path),
    )
end

# TVK6 and TVS6 (T6.12; TvBase.f90 `tvbase_source_options`, gwf-tvs.f90
# `tvs_source_package_options`, the keystring PERIOD records of Mf6FileKeystring.f90:
# `cellid  K|K22|K33|SS|SY  value`, the value a number or, with a TS6 file, a series name).
# One file per package (`TVK6_FILENAME`, `TVS6_FILENAME` hold one name). The cells are
# checked against the grid shape here and against the active domain by the engine.
const _TV_VARIABLES = Dict(:TVK => (:K, :K22, :K33), :TVS => (:SS, :SY))

function _load_tv(ld::_Loader, files::Vector{String}, ftype::AbstractString, owner::AbstractString, mname, dis::AbstractDisSpec, np::Integer)
    isempty(files) && return nothing
    length(files) > 1 && throw(MF6InputError(owner, 0, "Multiple $ftype FILEIN entries; only one is allowed"))
    f = _read_package(ld, only(files), ftype, "GWF"; nper = np)
    kind = Symbol(rstrip(ftype, '6'))
    o = read_options(f, "OPTIONS")
    ld.strict && check_options(o, f.dfn.name, ftype, "model '$mname'")
    ts_files = _filein(ld, o, "ts6_filename", "TS6")
    tsactive = !isempty(ts_files)
    g = grid_dims(dis)
    nd = ncelldim(g)
    vars = _TV_VARIABLES[kind]
    blocks = find_blocks(f, "PERIOD")
    data = TvPeriod[]
    for b in blocks
        p = TvPeriod(Int32[], Symbol[], Float64[], Symbol[])
        for l in b.lines
            # T6.21, StructArray.f90 keystring rows: the cellid with GetInteger, the
            # setting with GetString, the value with GetDouble (or as a word with TS6): a
            # word missing at the end of the line is MF6's error of that reader.
            cid = ntuple(d -> get_int(l, d; name = "cellid", block = b.name), nd)
            valid_cellid(g, cid) || input_error(l, "Cell is outside the model grid: $(_shape_string(cid))")
            var = Symbol(keyword(l, nd + 1))
            var in vars || input_error(l, "Unrecognized keystring keyword \"$var\" in PERIOD block.")
            v, ts = _keystring_value(l, nd + 2, var, b.name, tsactive)
            push!(p.nodeu, user_node(g, cid))
            push!(p.var, var)
            push!(p.value, v)
            push!(p.ts, ts)
        end
        push!(data, p)
    end
    timeseries = _keystring_series(ld, f, ts_files, blocks, data)
    return TvSpec(;
        kind, print_input = option(o, "print_input", false),
        disable_storage_change_integration = option(o, "disable_storage_change_integration", false),
        ts_files, timeseries, periods = StressPeriods([block_number(b) for b in blocks], data), file = _rel(ld, f.path),
    )
end

# The value of a keystring record (word `i` of `l`): a number, or with a TS6 file
# (`tsactive`) a series name (value NaN).
function _keystring_value(l::InputLine, i, var::Symbol, block, tsactive::Bool)
    t = token(l, i)
    if isnothing(t)
        tsactive && input_error(l, "Error in list input. Expected numeric value or time-series name, but found ''.")
        scalar_error(l, block, "DOUBLE PRECISION")  # the setting is not upper case in the line
    end
    v = parse_double(t)
    isnothing(v) || return v, Symbol("")
    # T6.24: a null value is read as a number (GetDouble, `read_token`), undefined.
    is_null_value(t) && null_value_error(l, t, String(var))
    tsactive || input_error(l, _conversion_error(t, "a real number"))
    return NaN, Symbol(uppercase(t))
end

# The series of the TS6 files of a keystring package; every name in the period data (`ts`)
# must be one of them. TimeSeriesManager.f90 `add_tsfile` (a file named twice) and
# `HashBndTimeSeries` (a later series of the same name replaces the earlier one).
function _keystring_series(ld::_Loader, f::InputFile, ts_files, blocks, data)
    allunique(ts_files) || throw(MF6InputError(f.path, 0, "Found duplicate time-series file name: $(first(x for x in ts_files if count(==(x), ts_files) > 1))"))
    timeseries = Dict{Symbol, TimeSeries}()
    for fname in ts_files, s in read_time_series_file(_resolve_path(fname, ld.simdir); simdir = ld.simdir, file = fname)
        timeseries[s.name] = s
    end
    for (k, p) in zip(blocks, data), name in p.ts
        (name === Symbol("") || haskey(timeseries, name)) ||
            input_error(k, "PERIOD $(block_number(k)): Error in list input. Expected numeric value or time-series name, but found '$name'.")
    end
    return timeseries
end

# ---------------------------------------------------------------------------------------
# GWF model
# ---------------------------------------------------------------------------------------

# Name file PACKAGES block (ModelPackageInputs.f90 modelpkgs_create / LoadablePackageType%add).
function _model_packages(ld::_Loader, nam::InputFile, mname, types = _GWF_FTYPES)
    pb = find_block(nam, "PACKAGES")
    entries = PackageEntry[]
    counts = Dict{String, Int}()
    for l in pb.lines
        ftype = keyword(l, 1)
        # T6.21, T6.22: a missing name is ''; IdmMf6File.f90 `open_mf6file` ('File
        # unspecified') or `openfile` (`_check_input_file`). Other files are opened when
        # the package is read.
        fname = something(token(l, 2), "")
        isempty(fname) && _check_input_file(ld, fname, ftype; at = l)
        _name!(ld, fname, l)
        pname = token(l, 3)
        if ftype in types.unsupported
            what = isnothing(pname) ? "" : " '$(uppercase(pname))'"
            unsupported(nam.path, "$ftype package$what in model '$mname'")
        end
        ftype in types.base || ftype in types.multi || input_error(l, "Model package type not supported [model=$mname, type=$ftype].")
        n = counts[ftype] = get(counts, ftype, 0) + 1
        sub = rstrip(ftype, '6')
        name = isnothing(pname) ? (ftype in types.multi ? "$sub-$n" : sub) : uppercase(pname)
        length(name) > LENPACKAGENAME && input_error(l, "Input name \"$name\" exceeds maximum allowed length ($LENPACKAGENAME) for PACKAGENAME.")
        push!(entries, PackageEntry(ftype, String(fname), name))
    end
    for (ftype, n) in counts
        (ftype in types.base && n > 1) &&
            input_error(pb, "Multiple instances specified for model base package type [model=$mname, type=$ftype].")
    end
    ndis = count(e -> startswith(e.ftype, "DIS"), entries)
    ndis == 0 && throw(MF6InputError(nam.path, 0, "Discretization package not specified for model \"$mname\"."))
    ndis > 1 && input_error(pb, "more than one discretization package (DIS6, DISV6, DISU6) for model \"$mname\"")
    types.check(entries, nam.path)
    return entries
end

# The model-level OBS6 file (T6.7: gwf-obs.f90, tsp-obs.f90; one per model,
# `_model_packages`): its name in a list, and the file read.
function _load_model_obs(ld::_Loader, entries, owner::Symbol, dis::AbstractDisSpec)
    i = findfirst(e -> e.ftype == "OBS6", entries)
    isnothing(i) && return String[], nothing
    e = entries[i]
    _check_input_file(ld, e.file, e.ftype)
    return [e.file], read_obs_file(_resolve_path(e.file, ld.simdir), owner, dis; simdir = ld.simdir, file = e.file)
end

# gwf.f90, gwt.f90 package_create: unique stress package names.
function _check_package_names(file, names)
    for (i, n) in enumerate(names)
        n in view(names, 1:(i - 1)) && throw(MF6InputError(file, 0, "Cannot create package.  Package name  already exists: $n"))
    end
    return nothing
end

# BUY6 (T9.14; gwf-buy.f90 `source_options`, `source_dimensions`, `source_packagedata`): the density file is opened as the options are read.
function _load_buy(ld::_Loader, e::PackageEntry, mname)
    f = _read_package(ld, e.file, e.ftype, "GWF")
    o = read_options(f, "OPTIONS")
    d = read_options(f, "DIMENSIONS")
    ld.strict && check_options(o, f.dfn.name, e.ftype, "package '$(e.name)', model '$mname'")
    density_file = _fileout(ld, o, "densityfile", "DENSITY"; binary = true)
    n = option(d, "nrhospecies", 0)
    n < 1 && throw(MF6InputError(f.path, 0, "NRHOSPECIES must be greater than zero."))
    b = find_block(f, "PACKAGEDATA")
    lines = isnothing(b) ? InputLine[] : b.lines
    # StructArray.f90 `read_from_parser`
    length(lines) > n && input_error(lines[n + 1], "Input error: line count exceeds input dimension. Expected rows=$n.")
    drhodc, crhoref, model, aux = zeros(n), zeros(n), fill("", n), fill("", n)
    seen = falses(n)
    bad(i, l) = input_error(
        l, "Invalid value for IRHOSPEC ($i) detected in BUY Package. IRHOSPEC must be > 0 and <= NRHOSPECIES, and duplicate values are not allowed.",
    )
    for l in lines
        i = get_int(l, 1; name = "irhospec", block = "PACKAGEDATA")
        (1 <= i <= n && !seen[i]) || bad(i, l)
        seen[i] = true
        drhodc[i] = get_double(l, 2; name = "drhodc", block = "PACKAGEDATA")
        crhoref[i] = get_double(l, 3; name = "crhoref", block = "PACKAGEDATA")
        model[i], aux[i] = (uppercase(something(token(l, k), "")) for k in (4, 5))
    end
    all(seen) || throw(
        MF6InputError(
            f.path, 0, "Invalid value for IRHOSPEC (0) detected in BUY Package. IRHOSPEC must be > 0 and <= NRHOSPECIES, and duplicate values are not allowed.",
        ),
    )
    has_option(o, "dev_efh_formulation") && input_error(option_line(o, "DEV_EFH_FORMULATION"), "Invalid keyword 'DEV_EFH_FORMULATION' detected in block 'OPTIONS'.")
    formulation = option(o, "hhformulation_rhs", false) ? :hh_rhs : :hh
    return BuySpec(;
        name = e.name, denseref = option(o, "denseref", 1000.0), formulation, density_file, drhodc, crhoref, modelname = model,
        auxspeciesname = aux, file = _rel(ld, f.path),
    )
end

function _load_gwf(ld::_Loader, fname, mname, np::Integer)
    nam = _read_package(ld, fname, "GWF6", "GWF")
    ctx = "model '$mname'"
    o = read_options(nam, "OPTIONS")
    entries = _model_packages(ld, nam, mname)  # out-of-scope packages fail first
    newton = option(o, "newton", false)
    if ld.strict
        newton && check_feature(nam.path, :newton, "NEWTON ($ctx)")
        check_options(o, "gwf-nam", "GWF6 name file", ctx)
    end
    entry(ftype) = (i = findfirst(e -> e.ftype == ftype, entries); isnothing(i) ? nothing : entries[i])
    dis = _load_dis(ld, entries[findfirst(e -> startswith(e.ftype, "DIS"), entries)], mname)
    npf = _load_npf(ld, entry("NPF6"), mname, dis, np)
    sto = isnothing(entry("STO6")) ? nothing : _load_sto(ld, entry("STO6"), mname, dis, np)
    ic = _load_ic(ld, entry("IC6"), mname, dis)
    oc = isnothing(entry("OC6")) ? nothing : _load_oc(ld, entry("OC6"), mname, np)
    hfb = isnothing(entry("HFB6")) ? nothing : _load_hfb(ld, entry("HFB6"), mname, dis, np)
    gnc = isnothing(entry("GNC6")) ? nothing : _load_gnc(ld, entry("GNC6").file, entry("GNC6").name, dis, mname)
    buy = isnothing(entry("BUY6")) ? nothing : _load_buy(ld, entry("BUY6"), mname)
    obs, obsspec = _load_model_obs(ld, entries, :GWF, dis)
    # Stress packages in MF6's order: by type (GWF_MULTIPKG), then name file order.
    boundaries = BoundarySpec[]
    for ftype in _GWF_MULTI_FTYPES, e in entries
        e.ftype == ftype && push!(boundaries, _load_boundary(ld, e, mname, dis, np))
    end
    _check_package_names(nam.path, [b.name for b in boundaries])
    return GwfSpec(;
        name = mname, list_file = _fileout(ld, o, "list", "LIST"), print_input = option(o, "print_input", false),
        print_flows = option(o, "print_flows", false), save_flows = option(o, "save_flows", false),
        newton, newton_under_relaxation = option(o, "under_relaxation", false), packages = entries,
        dis, npf, ic, sto, oc, boundaries, obs_files = obs, obs = obsspec, file = _rel(ld, nam.path), hfb, gnc, buy,
    )
end

# ---------------------------------------------------------------------------------------
# Exchanges
# ---------------------------------------------------------------------------------------

# DisConnExchange.f90 source_data: the EXCHANGEDATA; both cells must be active.
function _exchange_data(f::InputFile, m1, m2)
    data = read_exchange_data(f, grid_dims(m1.dis), grid_dims(m2.dis))
    b = find_block(f, "EXCHANGEDATA")
    for (m, nodes) in ((m1, data.nodem1), (m2, data.nodem2))
        idom = idomain_user(m.dis)
        g = grid_dims(m.dis)
        for (r, n) in enumerate(nodes)
            idom[n] > 0 || input_error(b.lines[r], "$(m.name) Cell is outside active grid domain $(_shape_string(cellid(g, n))).")
        end
    end
    return data
end

# T6.6: OBS6 of an exchange (Obs.f90: at most one file; exg-gwfgwf.f90 `gwf_gwf_rp_obs`,
# exg-gwtgwt.f90 `gwt_gwt_rp_obs`: every observation names an exchange connection or a
# boundary name of one). `name` is the exchange's name (`GWF-GWF_1`).
function _load_exchange_obs(ld::_Loader, o::OptionSet, dis1::AbstractDisSpec, data::ExchangeData, owner::Symbol, name)
    obs_files = _filein(ld, o, "obs6_filename", "OBS6")
    length(obs_files) > 1 && input_error(option_line(o, "OBS6"; last = true), "Multiple OBS6 keywords detected in OPTIONS block. Only one OBS6 entry allowed.")
    isempty(obs_files) && return obs_files, nothing
    obs = read_obs_file(_resolve_path(only(obs_files), ld.simdir), owner, dis1; simdir = ld.simdir, file = only(obs_files))
    for out in obs.outputs, e in out.observations
        if isempty(e.boundname)
            1 <= e.cells[1] <= length(data.nodem1) ||
                throw(MF6InputError(obs.file, e.line, "Exchange id \"$(e.cells[1])\" for observation \"$(e.type)\" is invalid in package \"$name\""))
        else
            e.boundname in data.boundname ||
                throw(MF6InputError(obs.file, e.line, "Exchange \"$(e.boundname)\" for observation \"$(e.type)\" is invalid in package \"$name\""))
        end
    end
    return obs_files, obs
end

function _load_exchange(ld::_Loader, fname, m1::GwfSpec, m2::GwfSpec, id::Integer)
    f = _read_package(ld, fname, "GWF6-GWF6", "EXG")
    o = read_options(f, "OPTIONS")
    ld.strict && check_options(o, f.dfn.name, "GWF6-GWF6", "exchange $(m1.name) - $(m2.name)")
    # T6.13: GNC6 (exg-gwfgwf.f90 `source_options`: at most one GNC6 file; `read_gnc`).
    gnc_files = _filein(ld, o, "gnc6_filename", "GNC6")
    length(gnc_files) > 1 && input_error(option_line(o, "GNC6"; last = true), "Multiple GNC6 keywords detected in OPTIONS block. Only one GNC6 entry allowed.")
    gnc = isempty(gnc_files) ? nothing : _load_gnc(ld, only(gnc_files), "GNC", m1.dis, m1.name, m2.dis, m2.name)
    has_option(o, "mvr6_filename") && unsupported(f.path, "MVR6 on a GWF6-GWF6 exchange (out of scope)")
    data = _exchange_data(f, m1, m2)
    obs_files, obs = _load_exchange_obs(ld, o, m1.dis, data, :GWFGWF, "GWF-GWF_$id")
    return ExchangeSpec(;
        model1 = m1.name, model2 = m2.name, auxnames = data.auxnames, boundnames = option(o, "boundnames", false),
        print_input = option(o, "print_input", false), print_flows = option(o, "print_flows", false),
        save_flows = option(o, "save_flows", false),
        cell_averaging = _CELL_AVERAGING[option(o, "cell_averaging", "HARMONIC")],
        variablecv = option(o, "variablecv", false), dewatered = option(o, "dewatered", false),
        newton = option(o, "newton", false), xt3d = option(o, "xt3d", false),
        obs_files, obs, data, file = _rel(ld, f.path), gnc,
    )
end

# ---------------------------------------------------------------------------------------
# IMS
# ---------------------------------------------------------------------------------------

function _ims_choice(l::InputLine, choices, what)
    w = keyword(l, 2)
    i = findfirst(==(w), first.(choices))
    isnothing(i) && input_error(l, "Unknown $what ($w).")
    return last(choices[i])
end

# NumericalSolution.f90 `sln_read_options`: the file is opened as it is read (T6.22: a
# missing name is '', GetString).
function _ims_fileout(ld::_Loader, l::InputLine, k)
    keyword(l, 2) == "FILEOUT" || input_error(l, "Optional $k keyword must be followed by FILEOUT")
    fname = String(something(token(l, 3), ""))
    _check_fileout(ld.simdir, fname; at = l)
    return fname
end

# The keywords of the IMS readers (sln_read_options, ImsLinearSettings.read_from_file).
const _IMS_KEYWORDS = Dict(
    "OPTIONS" => (
        "PRINT_OPTION", "COMPLEXITY", "CSV_OUTER_OUTPUT", "CSV_INNER_OUTPUT", "NO_PTC",
        "ATS_OUTER_MAXIMUM_FRACTION",
    ),
    "NONLINEAR" => (
        "OUTER_DVCLOSE", "OUTER_MAXIMUM", "UNDER_RELAXATION", "LINEAR_SOLVER", "UNDER_RELAXATION_THETA",
        "UNDER_RELAXATION_KAPPA", "UNDER_RELAXATION_GAMMA", "UNDER_RELAXATION_MOMENTUM", "BACKTRACKING_NUMBER",
        "BACKTRACKING_TOLERANCE", "BACKTRACKING_REDUCTION_FACTOR", "BACKTRACKING_RESIDUAL_LIMIT",
    ),
    "LINEAR" => (
        "INNER_DVCLOSE", "INNER_RCLOSE", "INNER_MAXIMUM", "LINEAR_ACCELERATION", "SCALING_METHOD",
        "RED_BLACK_ORDERING", "REORDERING_METHOD", "NUMBER_ORTHOGONALIZATIONS", "RELAXATION_FACTOR",
        "PRECONDITIONER_LEVELS", "PRECONDITIONER_DROP_TOLERANCE",
    ),
)

# The IMS file `fname` for `models` (NumericalSolution.f90 sln_read_options,
# ImsLinearSettings.f90 read_from_file; blocks OPTIONS, NONLINEAR, LINEAR, all optional).
function _load_ims(ld::_Loader, fname, models::Vector{String})
    f = _read_package(ld, fname, "IMS6", "SLN")
    given = String[]
    # Unknown keywords are input errors (below); known ones outside the table unsupported.
    strict_check(l, block, k) = (ld.strict && k in _IMS_KEYWORDS[block] && !(k in SUPPORTED_OPTIONS[("sln-ims", block)])) &&
        unsupported(f.path, "IMS6 option $k (line $(l.line))")
    dev(l, k) = input_error(l, "$k is a development option (needs a develop-mode build of MF6)")
    # OPTIONS
    kw = Dict{Symbol, Any}()
    replaced = String[]
    complexity = :simple
    ob = find_block(f, "OPTIONS")
    for l in (isnothing(ob) ? InputLine[] : ob.lines)
        k = keyword(l, 1)
        push!(given, k)
        startswith(k, "DEV_") && dev(l, k)
        strict_check(l, "OPTIONS", k)
        if k == "PRINT_OPTION"
            kw[:print_option] = _ims_choice(l, ("NONE" => :none, "SUMMARY" => :summary, "ALL" => :all), "IMS print option")
        elseif k == "COMPLEXITY"
            complexity = _ims_choice(l, ("SIMPLE" => :simple, "MODERATE" => :moderate, "COMPLEX" => :complex), "IMS COMPLEXITY option")
        elseif k in ("CSV_OUTER_OUTPUT", "CSV_INNER_OUTPUT")
            # T6.23, `sln_read_options`: each line opens its file (REPLACE), so a name
            # given before the last of its kind is created and stays empty.
            s = k == "CSV_OUTER_OUTPUT" ? :csv_outer_output : :csv_inner_output
            fname = _ims_fileout(ld, l, k)
            haskey(kw, s) && push!(replaced, kw[s])
            kw[s] = fname
        elseif k == "NO_PTC"
            kw[:no_ptc] = keyword(l, 2) == "FIRST" ? :first : :all
        elseif k == "ATS_OUTER_MAXIMUM_FRACTION"
            v = get_double(l, 2; name = k, block = "OPTIONS", caps = true)
            0.0 <= v <= 0.5 || input_error(l, "Value for ATS_OUTER_MAXIMUM_FRAC must be between 0 and 0.5.  Found $(_csv_g0(v))")  # G0 (Intel build)
            kw[:ats_outer_maximum_fraction] = v
        else
            input_error(l, "Unknown IMS option ($k).")
        end
    end
    # NONLINEAR (sln_read_options)
    nb = find_block(f, "NONLINEAR")
    blk = Ref("NONLINEAR")  # the block of `dbl` and `int` (T6.21: MF6's ReadScalarError)
    dbl(l, k, s) = (kw[s] = get_double(l, 2; name = k, block = blk[], caps = true))
    int(l, k, s) = (kw[s] = Int32(get_int(l, 2; name = k, block = blk[], caps = true)))
    for l in (isnothing(nb) ? InputLine[] : nb.lines)
        k = keyword(l, 1)
        push!(given, k)
        strict_check(l, "NONLINEAR", k)
        if k == "OUTER_DVCLOSE"
            dbl(l, k, :outer_dvclose)
        elseif k == "OUTER_MAXIMUM"
            int(l, k, :outer_maximum)
        elseif k == "UNDER_RELAXATION"
            kw[:under_relaxation] = _ims_choice(l, ("NONE" => :none, "SIMPLE" => :simple, "COOLEY" => :cooley, "DBD" => :dbd), "UNDER_RELAXATION specified")
            ld.strict && check_value(f.path, "sln-ims", "IMS6", k, keyword(l, 2), "line $(l.line)")
        elseif k == "LINEAR_SOLVER"
            _ims_choice(l, ("DEFAULT" => :default, "LINEAR" => :default), "LINEAR_SOLVER specified")
        elseif k == "UNDER_RELAXATION_THETA"
            dbl(l, k, :under_relaxation_theta)
        elseif k == "UNDER_RELAXATION_KAPPA"
            dbl(l, k, :under_relaxation_kappa)
        elseif k == "UNDER_RELAXATION_GAMMA"
            dbl(l, k, :under_relaxation_gamma)
        elseif k == "UNDER_RELAXATION_MOMENTUM"
            dbl(l, k, :under_relaxation_momentum)
        elseif k == "BACKTRACKING_NUMBER"
            int(l, k, :backtracking_number)
        elseif k == "BACKTRACKING_TOLERANCE"
            dbl(l, k, :backtracking_tolerance)
        elseif k == "BACKTRACKING_REDUCTION_FACTOR"
            dbl(l, k, :backtracking_reduction_factor)
        elseif k == "BACKTRACKING_RESIDUAL_LIMIT"
            dbl(l, k, :backtracking_residual_limit)
        else
            input_error(l, "Unknown IMS NONLINEAR keyword ($k).")
        end
    end
    # LINEAR (ImsLinearSettings.read_from_file)
    lb = find_block(f, "LINEAR")
    blk[] = "LINEAR"
    for l in (isnothing(lb) ? InputLine[] : lb.lines)
        k = keyword(l, 1)
        push!(given, k)
        strict_check(l, "LINEAR", k)
        if k == "INNER_DVCLOSE"
            dbl(l, k, :inner_dvclose)
        elseif k == "INNER_RCLOSE"
            dbl(l, k, :inner_rclose)
            w = keyword(l, 3)  # other words are ignored, as in MF6
            opt = w == "STRICT" ? :strict : w == "L2NORM_RCLOSE" ? :l2norm : w == "RELATIVE_RCLOSE" ? :relative :
                w == "L2NORM_RELATIVE_RCLOSE" ? :l2norm_relative : nothing
            isnothing(opt) || (kw[:rclose_option] = opt)
        elseif k == "INNER_MAXIMUM"
            int(l, k, :inner_maximum)
        elseif k == "LINEAR_ACCELERATION"
            kw[:linear_acceleration] = _ims_choice(l, ("CG" => :cg, "BICGSTAB" => :bicgstab), "IMSLINEAR LINEAR_ACCELERATION method")
        elseif k == "SCALING_METHOD"
            kw[:scaling_method] = _ims_choice(l, ("NONE" => :none, "DIAGONAL" => :diagonal, "L2NORM" => :l2norm), "IMSLINEAR SCALING_METHOD")
            ld.strict && check_value(f.path, "sln-ims", "IMS6", k, keyword(l, 2), "line $(l.line)")
        elseif k == "RED_BLACK_ORDERING"
            # ignored by MF6
        elseif k == "REORDERING_METHOD"
            kw[:reordering_method] = _ims_choice(l, ("NONE" => :none, "RCM" => :rcm, "MD" => :md), "IMSLINEAR REORDERING_METHOD")
            ld.strict && check_value(f.path, "sln-ims", "IMS6", k, keyword(l, 2), "line $(l.line)")
        elseif k == "NUMBER_ORTHOGONALIZATIONS"
            int(l, k, :number_orthogonalizations)
        elseif k == "RELAXATION_FACTOR"
            dbl(l, k, :relaxation_factor)
        elseif k == "PRECONDITIONER_LEVELS"
            int(l, k, :preconditioner_levels)
            kw[:preconditioner_levels] < 0 && input_error(l, "IMSLINEAR PRECONDITIONER_LEVELS must be greater than or equal to zero")
        elseif k == "PRECONDITIONER_DROP_TOLERANCE"
            dbl(l, k, :preconditioner_drop_tolerance)
            kw[:preconditioner_drop_tolerance] < 0 && input_error(l, "IMSLINEAR PRECONDITIONER_DROP_TOLERANCE must be greater than or equal to zero")
        else
            input_error(l, "Unknown IMSLINEAR keyword ($k).")
        end
    end
    d = ims_defaults(complexity)
    vals = Dict{Symbol, Any}(n => getfield(d, n) for n in fieldnames(ImsSpec))
    merge!(vals, kw)
    vals[:under_relaxation_theta] = max(vals[:under_relaxation_theta], 1.0e-3)  # sln_read_options
    vals[:outer_maximum] > 0 || throw(MF6InputError(f.path, 0, "Outer iteration number must be > 0."))
    (vals[:under_relaxation] === :simple && vals[:under_relaxation_gamma] == 0) &&
        throw(MF6InputError(f.path, 0, "GAMMA must be greater than zero if SIMPLE under-relaxation is used."))
    if vals[:preconditioner_levels] == 0 && vals[:preconditioner_drop_tolerance] > 0  # check_settings
        @warn "$(f.path): PRECONDITIONER_DROP_TOLERANCE is ignored because PRECONDITIONER_LEVELS equals zero."
    end
    vals[:models] = models
    vals[:given] = given
    vals[:file] = _rel(ld, f.path)
    vals[:csv_replaced] = replaced
    return ImsSpec(; vals...)
end

# ---------------------------------------------------------------------------------------
# mfsim.nam
# ---------------------------------------------------------------------------------------

# SimulationCreate.f90 check_model_name
function _check_model_name(l::InputLine, name, existing)
    length(name) > LENMODELNAME && input_error(l, "Invalid model name: $name. Name length of $(length(name)) exceeds maximum length of $LENMODELNAME")
    name in existing && input_error(l, "Invalid model name: $name. Model names must be unique.")
    return nothing
end

# The `*_cr` routines of exg-gwfgwf.f90, exg-gwfgwt.f90 and exg-gwtgwt.f90 (T9.1): the
# models of an exchange have its types.
function _check_exchange_models(l::InputLine, etype, id, type1, type2)
    t1, t2 = split(etype, '-')
    name = replace(etype, "6" => "")
    a, b = name == "GWF-GWT" ? ("Specified GWF", "Specified GWT") : ("First specified $(t1[1:3])", "Second specified $(t2[1:3])")
    for (t, type, what) in ((t1, type1, a), (t2, type2, b))
        t == type || input_error(l, "Problem with $name exchange $(name)_$id.  $what Model does not appear to be of the correct type.")
    end
    return nothing
end

"""
    load_simulation(simdir; strict = true) -> SimulationSpec

Read the MF6 simulation in directory `simdir` (`mfsim.nam`, TDIS, the GWF6 and GWT6 models
and their packages, the exchanges between them and the IMS6 solutions) into a `SimulationSpec`, with
MF6's checks and error messages (`MF6InputError`; design and differences in the header of
`src/input/simulation.jl`).

Other model types and their
exchanges, EMS6 and the out-of-scope packages (`UNSUPPORTED_PACKAGES`,
`UNSUPPORTED_TRANSPORT_PACKAGES`) are always an `MF6UnsupportedError`
("unsupported: SFR6 package 'SFR-1' in model 'GWF'"). With `strict = true`, so are
options, values and features not (yet) implemented by the engine (`SUPPORTED_OPTIONS`,
`SUPPORTED_VALUES`, `SUPPORTED_FEATURES` in `src/input/supported.jl`); `strict = false`
reads all in-scope input (for inspection; the engine may then not run it).

Loading only reads files on the host; nothing is allocated on a device. Pass the result
to [`run_simulation`](@ref) or [`initialize`](@ref), or change it and write it back with
[`write_simulation`](@ref).

# Example
```julia
spec = load_simulation("path/to/simulation")   # the directory with mfsim.nam
result = run_simulation(spec; outdir = "output")
```
"""
function load_simulation(simdir::AbstractString; strict::Bool = true)
    simdir = abspath(simdir)
    isdir(simdir) || throw(MF6InputError(simdir, 0, "simulation directory not found"))
    ld = _Loader(simdir, strict)
    # comarg.f90 `GetCommandLineArguments`: `inquire(exist)` (false for a directory)
    isfile(joinpath(simdir, "mfsim.nam")) ||
        throw(MF6InputError(joinpath(simdir, "mfsim.nam"), 0, "mf6: mfsim.nam is not present in working directory."))
    sim = _read_package(ld, "mfsim.nam", "SIM", "SIM")
    o = read_options(sim, "OPTIONS")
    has_option(o, "hpc6_filename") && unsupported(sim.path, "HPC6 (parallel) input")
    strict && check_options(o, "sim-nam", "mfsim.nam", "simulation")
    # TIMING (timing_create)
    t = read_options(sim, "TIMING")
    tdis6 = option(t, "tdis6", "")
    isempty(tdis6) && throw(MF6InputError(sim.path, 0, "TIMING block variable TDIS6 is unset in simulation control input."))
    _name!(ld, tdis6, option_line(t, "TDIS6"))
    # MODELS (models_create); types first, so that out-of-scope models fail early.
    mb = find_block(sim, "MODELS")
    models_in = Tuple{String, String}[]  # (file, name)
    mtypes = Dict{String, String}()      # name => type
    for l in mb.lines
        mtype = keyword(l, 1)
        # T6.22: missing words are '' (IDM): a model without a file is `open_mf6file`'s
        # 'File unspecified' (SourceLoad.F90 `load_modelnam`), one without a name is ''.
        fname = String(something(token(l, 2), ""))
        mname = uppercase(something(token(l, 3), ""))
        mtype in UNSUPPORTED_MODELS && unsupported(sim.path, "$mtype model '$mname' (only GWF6 and GWT6 models are read)")
        mtype in ("GWF6", "GWT6") || input_error(l, "Unknown simulation model type: $mtype")
        isempty(fname) && _check_input_file(ld, fname, mtype; at = l)
        _name!(ld, fname, l)
        _check_model_name(l, mname, last.(models_in))
        push!(models_in, (String(fname), mname))
        mtypes[mname] = mtype
    end
    isempty(models_in) && input_error(mb, "no models in the MODELS block")
    strict && length(models_in) > 1 && check_feature(sim.path, :multi_model, "more than one model ($(join(last.(models_in), ", ")))")
    # EXCHANGES (exchanges_create)
    eb = find_block(sim, "EXCHANGES")
    exg_in = Tuple{Int, String, String, String}[]  # GWF6-GWF6: (id, file, model names)
    ftexg_in = empty(exg_in)                       # GWF6-GWT6 (T9.1)
    texg_in = empty(exg_in)                        # GWT6-GWT6
    for (id, l) in enumerate(eb.lines)
        etype = keyword(l, 1)
        # T6.22: missing words are '' (IDM); IdmLoad.f90 `load_exchanges` checks the model
        # names first, then the file is opened (a blank one: 'File unspecified').
        fname = String(something(token(l, 2), ""))
        n1 = uppercase(something(token(l, 3), ""))
        n2 = uppercase(something(token(l, 4), ""))
        bad = filter(n -> !(n in last.(models_in)), [n1, n2])
        isempty(bad) || input_error(l, join(["Exchange has invalid (unrecognized) model name(s):"; filter(!isempty, bad)], ' '))
        _name!(ld, fname, l)
        if !(etype in ("GWF6-GWF6", "GWF6-GWT6", "GWT6-GWT6"))
            occursin(r"^[A-Z]+6-[A-Z]+6$", etype) || input_error(l, "Unknown simulation exchange type: $etype")
            # T9.1: not a type of MF6 (IdmExgDfnSelector.f90).
            etype in ("GWF6-GWE6", "GWE6-GWE6", "GWF6-PRT6", "CHF6-GWF6", "OLF6-GWF6") ||
                input_error(l, "Idm selector subcomponent not found; component=\"EXG\", subcomponent=\"$(replace(etype, r"6|-" => ""))\".")
            unsupported(sim.path, "$etype exchange (only exchanges between GWF6 and GWT6 models are read)")
        end
        strict && check_feature(sim.path, :exchange, "$etype exchange ($n1 - $n2)")
        _check_exchange_models(l, etype, id, mtypes[n1], mtypes[n2])
        push!(etype == "GWF6-GWF6" ? exg_in : etype == "GWF6-GWT6" ? ftexg_in : texg_in, (id, String(fname), n1, n2))
    end
    # SOLUTIONGROUP (solution_groups_create)
    groups_in = Tuple{Int, Vector{Tuple{String, Vector{String}}}}[]  # (mxiter, [(file, models)])
    assigned = Dict{String, Int}()
    sgid = 0
    # T6.24: `mxiter` is a local of `solution_groups_create`, one for all groups: a null
    # value (`3*`) reads nothing (istat 0) and sets the group's MXITER to it, the value
    # of the last MXITER read (undefined before the first).
    mxiter_read = nothing
    for b in find_blocks(sim, "SOLUTIONGROUP")
        n = block_number(b)
        n == sgid + 1 || input_error(b, "Solution group blocks are not listed consecutively. Found $n when looking for $(sgid + 1).")
        sgid = n
        mxiter = 1
        sols = Tuple{String, Vector{String}}[]
        for l in b.lines
            stype = keyword(l, 1)
            if stype == "MXITER"
                # T6.21, SimulationCreate.f90 `solution_groups_create`: `read(fname, *,
                # iostat=istat) mxiter` keeps the default (1) when the word is missing or is
                # not an integer (istat /= 0).
                t = token(l, 2)
                if !isnothing(t) && is_null_value(t)
                    isnothing(mxiter_read) && null_value_error(l, t, "MXITER")
                    mxiter = mxiter_read
                else
                    v = isnothing(t) ? nothing : parse_int(t)
                    isnothing(v) || (mxiter = mxiter_read = v)
                end
            elseif stype == "IMS6"
                # T6.22: a missing name is '', which `openfile` cannot open
                fname = String(something(token(l, 2), ""))
                isempty(fname) && _check_input_file(ld, fname, "IMS6"; at = l)
                _name!(ld, fname, l)
                names = [uppercase(t) for t in Iterators.drop(eachtoken(l), 2)]
                for m in names
                    m in last.(models_in) || input_error(l, "Invalid model name: $m")
                    haskey(assigned, m) && input_error(l, "Model $m is already in solution $(assigned[m])")
                    assigned[m] = length(assigned) + 1
                end
                push!(sols, (String(fname), names))
            elseif stype == "EMS6"
                unsupported(sim.path, "EMS6 solution (explicit models are out of scope)")
            else
                input_error(l, "Input file tag not found: \"$stype\" in block \"SOLUTIONGROUP\".")
            end
        end
        isempty(sols) && input_error(b, "There are no solutions for solution group $n")
        (length(sols) == 1 && mxiter > 1) && input_error(b, "MXITER is set to $mxiter but there is only one solution in SOLUTION GROUP $n. Set MXITER to 1 in simulation control file.")
        push!(groups_in, (mxiter, sols))
    end
    isempty(groups_in) && throw(MF6InputError(sim.path, 0, "There are no solution groups."))
    for (_, m) in models_in
        haskey(assigned, m) || throw(MF6InputError(sim.path, 0, "Model was not assigned to a solution: $m"))
    end
    strict && sum(g -> length(g[2]), groups_in) > 1 && check_feature(sim.path, :multi_solution, "more than one solution")
    # Load
    tdis = _load_tdis(ld, tdis6)
    np = nper(tdis)
    models = GwfSpec[_load_gwf(ld, fname, mname, np) for (fname, mname) in models_in if mtypes[mname] == "GWF6"]
    byname = Dict(m.name => m for m in models)
    exchanges = ExchangeSpec[_load_exchange(ld, fname, byname[n1], byname[n2], id) for (id, fname, n1, n2) in exg_in]
    # Transport models (T9.1): after the flow models, whose packages SSM6 names.
    flow_transport = [FlowTransportExchangeSpec(; flow = n1, transport = n2, id) for (id, fname, n1, n2) in ftexg_in]
    foreach(x -> _check_input_file(ld, x[2], "GWF6-GWT6"), ftexg_in)
    flowof = Dict(x.transport => byname[x.flow] for x in flow_transport)
    # mf6 6.8.2 has no check of its own: it corrupts its memory and stops on a reading error.
    length(flowof) == length(flow_transport) || input_error(eb, "a GWT6 model can have only one GWF6-GWT6 exchange")
    position = Dict(m => k for (k, (_, m)) in enumerate(models_in))
    flow_first(m) = !haskey(flowof, m) || position[flowof[m].name] < position[m]
    transport = AbstractTransportSpec[
        _load_gwt(ld, fname, mname, np, get(flowof, mname, nothing), flow_first(mname)) for (fname, mname) in models_in if mtypes[mname] == "GWT6"
    ]
    tbyname = Dict(m.name => m for m in transport)
    solution = Dict(m => k for (k, names) in enumerate(last(sol) for g in groups_in for sol in g[2]) for m in names)
    transport_exchanges = TransportExchangeSpec[
        _load_transport_exchange(ld, fname, tbyname[n1], tbyname[n2], id, solution) for (id, fname, n1, n2) in texg_in
    ]
    for x in flow_transport
        _check_flow_transport(x, byname[x.flow], tbyname[x.transport], solution, sim.path)
        _check_flow_exchanges(x, exchanges, transport_exchanges, sim.path)
    end
    groups = SolutionGroupSpec[
        SolutionGroupSpec(; mxiter, solutions = ImsSpec[_load_ims(ld, fname, names) for (fname, names) in sols])
            for (mxiter, sols) in groups_in
    ]
    return SimulationSpec(;
        simdir, continue_on_nonconvergence = option(o, "continue", false), nocheck = option(o, "nocheck", false),
        memory_print_option = option(o, "memory_print_option", ""), profile_option = option(o, "profile_option", ""),
        maxerrors = option(o, "maxerrors", 0), print_input = option(o, "print_input", false),
        tdis, models, exchanges, solution_groups = groups, transport, flow_transport, transport_exchanges,
        model_names = isempty(transport) ? String[] : String[m for (_, m) in models_in],
        array_exports = ld.exports,
    )
end
