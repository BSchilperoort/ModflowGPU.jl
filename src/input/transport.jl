# Loader of transport models (T9.1): GWT6 models and their packages, and the GWF6-GWT6 and
# GWT6-GWT6 exchanges, as the GWF loader of src/input/simulation.jl (its rules and helpers
# hold here too: IDM reading, `strict`, user node numbers, error messages).
#
# Ports, of MF6 6.8.2:
# - gwt.f90 (`GWT_BASEPKG`, `GWT_MULTIPKG`, `package_create`), tsp.f90 `ftype_check`;
# - the `source_*` routines of tsp-adv.f90, gwt-dsp.f90, gwt-mst.f90, gwt-ist.f90 (with the
#   MST consistency checks of `ist_ar`), tsp-ssm.f90, tsp-fmi.f90 / FlowModelInterface.f90,
#   gwt-oc.f90, and the CNC6 and SRC6 options (BoundaryPackageExt.f90, gwt-src.f90);
# - TspSpc.f90 (`initialize`, `check_flow_package`) with Mf6FileKeystring.f90 and
#   StructArray.f90 `read_from_parser_keystring` (the list SPC6 file);
# - exg-gwfgwt.f90 (`set_model_pointers`, `exg_df`, `exg_ar`, `gwfconn2gwtconn`: the checks)
#   and exg-gwtgwt.f90 (`source_options`, `gwt_gwt_df`, `validate_exchange`,
#   `gwt_gwt_rp_obs`), gwt.f90 `gwt_df` and tsp-ssm.f90 `ssm_ar` (flow packages and SSM).
#
# Not checked here, because MF6 finds it while it runs or in a file another simulation
# writes: the FMI6 files, with the flow package names SSM needs from them (FMI6 without
# exchange), and the values of CNC6 (duplicate cells, negative concentrations).

# gwt.f90 GWT_BASEPKG / GWT_MULTIPKG.
const _GWT_BASE_FTYPES = ("DIS6", "DISV6", "DISU6", "IC6", "FMI6", "MST6", "ADV6", "DSP6", "SSM6", "OC6", "OBS6")
const _GWT_MULTI_FTYPES = ("CNC6", "SRC6", "IST6")

# tsp.f90 `ftype_check` (the discretization is checked before, ModelPackageInputs.f90).
function _check_gwt_ftypes(entries, file)
    missing_ = String[]
    any(e -> e.ftype == "IC6", entries) || push!(missing_, "Initial conditions (IC6) package not specified.")
    any(e -> e.ftype == "MST6", entries) || push!(missing_, "Mass storage and transfer (MST6) package not specified.")
    isempty(missing_) || throw(MF6InputError(file, 0, join(missing_, " ") * " Required package(s) not specified."))
    return nothing
end

const _GWT_FTYPES = (;
    component = "GWT", base = _GWT_BASE_FTYPES, multi = _GWT_MULTI_FTYPES,
    unsupported = UNSUPPORTED_TRANSPORT_PACKAGES, check = _check_gwt_ftypes,
)

_throw_errors(path, errs) = isempty(errs) ? nothing : throw(MF6InputError(path, 0, join(errs, "\n")))

# MF6 looks up a variable of its input memory that the file did not give and has no message
# for: the error of the memory manager.
_not_in_memory(path, name, where) = throw(
    MF6InputError(path, 0, "Programming error in memory manager. Variable '$name' in '__INPUT__/$where' cannot be assigned because it does not exist in memory manager."),
)

# The word `i` of a record as IDM reads it: upper case, '' when missing.
_word(l::InputLine, i) = uppercase(something(token(l, i), ""))

function _package_input(ld::_Loader, e::PackageEntry, component, ctx)
    f = _read_package(ld, e.file, e.ftype, component)
    o = read_options(f, "OPTIONS")
    ld.strict && check_options(o, f.dfn.name, e.ftype, ctx)
    return f, o
end

# ---------------------------------------------------------------------------------------
# ADV, DSP, MST, IST
# ---------------------------------------------------------------------------------------

function _load_adv(ld::_Loader, e::PackageEntry, mname, component)
    f, o = _package_input(ld, e, component, "model '$mname'")
    percel = option(o, "ats_percel", NaN)
    return AdvSpec(;
        scheme = Symbol(lowercase(option(o, "scheme", "UPSTREAM"))), ats_percel = percel == 0 ? NaN : percel, file = _rel(ld, f.path),
    )
end

function _load_dsp(ld::_Loader, e::PackageEntry, mname, dis::AbstractDisSpec)
    f, o = _package_input(ld, e, "GWT", "model '$mname'")
    b = find_block(f, "GRIDDATA")
    arrays = isnothing(b) ? Dict{String, Array}() : read_array_block(b, f.dfn, grid_dims(dis); simdir = ld.simdir)
    _export_arrays!(ld, o, mname, "DSP", arrays, grid_dims(dis))
    # gwt-dsp.f90 `source_griddata`: `idisp` counts these four, not ATV.
    if any(k -> haskey(arrays, k), ("alh", "alv", "ath1", "ath2")) && !(haskey(arrays, "alh") && haskey(arrays, "ath1"))
        throw(MF6InputError(f.path, 0, "if dispersivities are specified then ALH and ATH1 are required."))
    end
    a(name) = _opt_array(arrays, name)
    return DspSpec(;
        xt3d = option(o, "xt3d_rhs", false) ? :rhs : option(o, "xt3d_off", false) ? :off : :lhs,
        diffc = a("diffc"), alh = a("alh"), alv = a("alv"), ath1 = a("ath1"), ath2 = a("ath2"), atv = a("atv"), file = _rel(ld, f.path),
    )
end

# The options and arrays MST6 and IST6 share (`source_options`, `source_data` of
# gwt-mst.f90 and gwt-ist.f90): zero-order decay replaces first-order decay when both are
# given. `sorbed_always`: IST6 needs DECAY_SORBED with decay, also without sorption.
# `errs` gets MF6's errors; arrays without the option that uses them give its warnings.
function _sorption_decay(ld::_Loader, f::InputFile, o::OptionSet, arrays, errs; sorbed_always::Bool)
    sorption = Symbol(lowercase(option(o, "sorption", "NONE")))
    decay_order = option(o, "zero_order_decay", false) ? 2 : option(o, "first_order_decay", false) ? 1 : 0
    has(name) = haskey(arrays, name)
    warn(msg) = @warn "$(f.path): $msg"
    if sorption !== :none
        has("bulk_density") || push!(errs, "Sorption is active but BULK_DENSITY not specified.  BULK_DENSITY must be specified in GRIDDATA block.")
        has("distcoef") || push!(errs, "Sorption is active but distribution coefficient not specified.  DISTCOEF must be specified in GRIDDATA block.")
        sorption === :linear || has("sp2") ||
            push!(errs, "Freundlich or langmuir sorption is active but SP2 not specified.  SP2 must be specified in GRIDDATA block.")
    else
        has("bulk_density") && warn("Sorption is not active but BULK_DENSITY was specified.  BULK_DENSITY will have no affect on simulation results.")
        has("distcoef") && warn("Sorption is not active but distribution coefficient was specified.  DISTCOEF will have no affect on simulation results.")
        has("sp2") && warn("Sorption is not active but SP2 was specified.  SP2 will have no affect on simulation results.")
    end
    if decay_order != 0
        has("decay") || push!(errs, "First or zero order decay is active but the first rate coefficient is not specified.  DECAY must be specified in GRIDDATA block.")
        (has("decay_sorbed") || (sorption === :none && !sorbed_always)) ||
            push!(errs, "DECAY_SORBED not provided in GRIDDATA block but decay and sorption are active.  Specify DECAY_SORBED in GRIDDATA block.")
    else
        has("decay") && warn("First- or zero-order decay is not active but decay was specified.  DECAY will have no affect on simulation results.")
        has("decay_sorbed") && warn("First- or zero-order decay is not active but DECAY_SORBED was specified.  DECAY_SORBED will have no affect on simulation results.")
    end
    return (;
        save_flows = option(o, "save_flows", false), sorption, decay_order,
        sorbate_file = _fileout(ld, o, "sorbatefile", "SORBATE"; binary = true),
        decay = _opt_array(arrays, "decay"), decay_sorbed = _opt_array(arrays, "decay_sorbed"),
        bulk_density = _opt_array(arrays, "bulk_density"), distcoef = _opt_array(arrays, "distcoef"), sp2 = _opt_array(arrays, "sp2"),
        file = _rel(ld, f.path),
    )
end

function _load_mst(ld::_Loader, e::PackageEntry, mname, dis::AbstractDisSpec)
    f, o = _package_input(ld, e, "GWT", "model '$mname'")
    arrays = read_array_block(find_block(f, "GRIDDATA"), f.dfn, grid_dims(dis); simdir = ld.simdir)
    _export_arrays!(ld, o, mname, "MST", arrays, grid_dims(dis))
    errs = String[]
    haskey(arrays, "porosity") || push!(errs, "POROSITY not specified in GRIDDATA block.")
    common = _sorption_decay(ld, f, o, arrays, errs; sorbed_always = false)
    _throw_errors(f.path, errs)
    return MstSpec(; porosity = vec(arrays["porosity"]), common...)
end

function _load_ist(ld::_Loader, e::PackageEntry, mname, dis::AbstractDisSpec, mst::MstSpec)
    f, o = _package_input(ld, e, "GWT", "package '$(e.name)', model '$mname'")
    arrays = read_array_block(find_block(f, "GRIDDATA"), f.dfn, grid_dims(dis); simdir = ld.simdir)
    _export_arrays!(ld, o, mname, e.name, arrays, grid_dims(dis))
    budget_file = _fileout(ld, o, "budgetfile", "BUDGET"; binary = true)
    budgetcsv_file = _fileout(ld, o, "budgetcsvfile", "BUDGETCSV")
    cim_file = _fileout(ld, o, "cimfile", "CIM"; binary = true)
    errs = String[]
    common = _sorption_decay(ld, f, o, arrays, errs; sorbed_always = true)
    haskey(arrays, "zetaim") ||
        push!(errs, "Dual domain is active but dual domain mass transfer rate (ZETAIM) was not specified.  ZETAIM must be specified in GRIDDATA block.")
    haskey(arrays, "porosity") ||
        push!(errs, "Dual domain is active but immobile domain POROSITY was not specified.  POROSITY must be specified in GRIDDATA block.")
    haskey(arrays, "volfrac") || push!(
        errs, "Dual domain is active but immobile domain VOLFRAC was not specified.  VOLFRAC must be specified in GRIDDATA block. " *
            "This is a new requirement for MODFLOW versions later than version 6.4.1.",
    )
    _throw_errors(f.path, errs)
    common.decay_order == mst.decay_order || push!(
        errs, "DECAY must be activated consistently between the MST and IST Packages.  Activate or deactivate DECAY for both Packages.",
    )
    common.sorption === mst.sorption || push!(
        errs, "SORPTION must be activated consistently between the MST and IST Packages.  Activate or deactivate SORPTION for both Packages.  " *
            "If activated, the same type of sorption (LINEAR, FREUNDLICH, or LANGMUIR) must be specified in the options block of both the MST and IST Packages.",
    )
    _throw_errors(f.path, errs)
    return IstSpec(;
        name = e.name, budget_file, budgetcsv_file, cim_file, cim_print_format = _print_format(o),
        porosity = vec(arrays["porosity"]), volfrac = vec(arrays["volfrac"]), zetaim = vec(arrays["zetaim"]), cim = _opt_array(arrays, "cim"), common...,
    )
end

# ---------------------------------------------------------------------------------------
# FMI, SSM, SPC
# ---------------------------------------------------------------------------------------

# FlowModelInterface.f90 `source_packagedata`: `flowtype FILEIN fname` (the keyword is
# checked there; only read without an exchange with a flow model).
function _load_fmi(ld::_Loader, e::PackageEntry, mname, component, flow::Bool)
    f, o = _package_input(ld, e, component, "model '$mname'")
    files = Pair{String, String}[]
    b = find_block(f, "PACKAGEDATA")
    isnothing(b) && !flow && _not_in_memory(f.path, "FLOWTYPE", "$mname/FMI")
    for l in (isnothing(b) ? InputLine[] : b.lines)
        flow || _word(l, 2) == "FILEIN" || input_error(l, "Unexpected packagedata input keyword read: \"$(_word(l, 2))\".")
        push!(files, _word(l, 1) => String(something(token(l, 3), "")))
    end
    return FmiSpec(;
        save_flows = option(o, "save_flows", false), flow_imbalance_correction = option(o, "flow_imbalance_correction", false),
        files, file = _rel(ld, f.path),
    )
end

# SSM6. `flowpackages` are the packages of the flow model of the exchange (`nothing` when the
# flows come from FMI6 files: `check_ssm_packages` checks the names, T9.2).
# `flow_first`: the flow model is before this model in MODELS. `ssm_ar` runs in that order, so
# otherwise MF6 finds no auxiliary variables and no READASARRAYS in the flow packages yet.
function _load_ssm(ld::_Loader, e::PackageEntry, mname, component, dis::AbstractDisSpec, flowpackages, flow_first::Bool, np::Integer)
    f, o = _package_input(ld, e, component, "model '$mname'")
    sources = SsmSource[]
    # tsp-ssm.f90 `source_sources`, `source_fileinput`: the flow package of a record.
    function flowpackage(l)
        name = _word(l, 1)
        if !isnothing(flowpackages)
            i = findfirst(b -> b.name == name, flowpackages)
            isnothing(i) && input_error(l, "Flow package cannot be found: $name")
        end
        any(s -> s.package == name, sources) &&
            input_error(l, "A package cannot be specified more than once in the SSM SOURCES block.  The following package was specified more than once: $name")
        return name, isnothing(flowpackages) ? nothing : flowpackages[i]
    end
    # IDM loads the SPC6 files before SSM looks at the records.
    fb = find_block(f, "FILEINPUT")
    flines = isnothing(fb) ? InputLine[] : fb.lines
    spcs = [_load_spc(ld, l, String(something(token(l, 4), "")), mname, component, dis, np, n) for (n, l) in enumerate(flines)]
    if !isnothing(flowpackages) && isempty(flowpackages)  # `ssm_ar`
        throw(MF6InputError(f.path, 0, _NO_FLOW_PACKAGES))
    end
    for l in find_block(f, "SOURCES").lines
        name, pkg = flowpackage(l)
        t = _word(l, 2)
        t in ("AUX", "AUXMIXED") || input_error(l, "SRCTYPE must be AUX or AUXMIXED.  Found: $t")
        auxname = _word(l, 3)
        isnothing(pkg) || (flow_first && auxname in pkg.auxnames) || input_error(l, "Auxiliary name cannot be found: $auxname")
        push!(sources, SsmSource(; package = name, srctype = Symbol(lowercase(t)), auxname))
    end
    for (l, spc) in zip(flines, spcs)
        name, pkg = flowpackage(l)
        _word(l, 2) == "SPC6" || input_error(l, "SRCTYPE must be SPC6. Found: $(_word(l, 2))")
        _word(l, 3) == "FILEIN" || input_error(l, "SPC6 keyword must be followed by \"FILEIN\" then by filename and optionally by <MIXED>.")
        isnothing(pkg) || _check_spc_flow(spc, pkg, flow_first && pkg.readasarrays, np, _resolve_path(spc.file, ld.simdir))
        push!(sources, SsmSource(; package = name, srctype = _word(l, 5) == "MIXED" ? :spc6mixed : :spc6, spc))
    end
    return SsmSpec(;
        print_flows = option(o, "print_flows", false), save_flows = option(o, "save_flows", false), sources, file = _rel(ld, f.path),
    )
end

const _NO_SSM = "Flow model has boundary packages, but there is no SSM package.  The SSM package must be activated."
const _NO_FLOW_PACKAGES = "SSM package does not detect any boundary flows that require SSM terms.  Activate GWF-GWT (or GWF-GWE, as appropriate) " *
    "exchange or activate FMI package and provide a budget file that contains boundary flows.  If no boundary flows are present in " *
    "corresponding GWF model then this SSM package should be removed."

# The SPC6 file `fname` of FILEINPUT record `n` (line `l`).
function _load_spc(ld::_Loader, l::InputLine, fname, mname, component, dis::AbstractDisSpec, np::Integer, n::Integer)
    _name!(ld, fname, l)
    f = _periods_upto(_read_package(ld, fname, "SPC6", component), np)
    o = read_options(f, "OPTIONS")
    ld.strict && check_options(o, f.dfn.name, "SPC6", "model '$mname'")
    g = grid_dims(dis)
    ts_files = _filein(ld, o, "ts6_filename", "TS6")
    tas_files = _filein(ld, o, "tas6_filename", "TAS6")
    common = (; print_input = option(o, "print_input", false), ts_files, tas_files, file = _rel(ld, f.path))
    if f.dfn.name == "utl-spca"
        periods = read_array_periods(f, g; simdir = ld.simdir)
        _, timearrayseries = _load_time_series(ld, f, ts_files, tas_files, periods, g)
        return SpcSpec(; readasarrays = true, timearrayseries, periods, common...)
    end
    d = read_options(f, "DIMENSIONS")
    has_option(d, "maxbound") || _not_in_memory(f.path, "MAXBOUND", "$mname/SSM-SPC$n")
    maxbound = option(d, "maxbound", 0)
    maxbound > 0 || _not_in_memory(f.path, "CONCENTRATION", "$mname/SSM-SPC$n")
    # Mf6FileKeystring.f90 `rp`: rows `bndno CONCENTRATION|TEMPERATURE value`; `apply_items`
    # checks BNDNO when all rows of the block are read.
    blocks = find_blocks(f, "PERIOD")
    data = SpcPeriod[]
    for b in blocks
        p = SpcPeriod(Int32[], Symbol[], Float64[], Symbol[])
        for l in b.lines
            k = get_int(l, 1; name = "BNDNO", block = b.name)
            var = Symbol(keyword(l, 2))
            var in (:CONCENTRATION, :TEMPERATURE) || input_error(l, "Unrecognized keystring keyword \"$var\" in PERIOD block.")
            v, ts = _keystring_value(l, 3, var, b.name, !isempty(ts_files))
            push!(p.bndno, k)
            push!(p.var, var)
            push!(p.value, v)
            push!(p.ts, ts)
        end
        r = findfirst(n -> !(1 <= n <= maxbound), p.bndno)
        isnothing(r) || input_error(b.lines[r], "BNDNO $(p.bndno[r]) on row $r must be greater than 0 and less than or equal to $maxbound.")
        push!(data, p)
    end
    timeseries = _keystring_series(ld, f, ts_files, blocks, data)
    return SpcSpec(; maxbound, timeseries, periods = StressPeriods([block_number(b) for b in blocks], data), common...)
end

# TspSpc.f90 `check_flow_package`, which `spc_rp` calls in the periods with a PERIOD block of
# the SPC6 file, and with time series `spc_ad` in every period. `readasarrays`: that of the
# flow package as SSM6 knows it (`_load_ssm`).
function _check_spc_flow(spc::SpcSpec, pkg::BoundarySpec, readasarrays::Bool, np::Integer, path)
    ts = !isempty(spc.ts_files) || !isempty(spc.tas_files)
    for k in (ts ? (1:np) : spc.periods.iper)
        p = period_data(pkg.periods, k)
        n = p isa PeriodList ? nbound(p) : pkg.readasarrays && !isempty(pkg.periods.data) ? length(first(pkg.periods.data).layer) : 0  # arrays: NCPL
        !spc.readasarrays && spc.maxbound < n && throw(
            MF6InputError(
                path, 0, "The SPC Package corresponding to flow package $(pkg.name) has MAXBOUND set less than the number of boundaries active in this package.  " *
                    "Found MAXBOUND equal $(spc.maxbound) and number of flow boundaries (NBOUND) equal $n. Increase MAXBOUND in the SPC input file for this package.",
            ),
        )
        readasarrays == spc.readasarrays && continue
        msg = if readasarrays
            what = boundary_kind(pkg) === :RCH ? "recharge" : "evapotranspiration"
            "Array-based $what must be used with array-based stress package concentrations.  GWF Package $(pkg.name) is being used with " *
                "list-based SPC6 input.  Use array-based SPC6 input instead."
        else
            "List-based packages must be used with list-based stress package concentrations.  GWF Package $(pkg.name) is being used with " *
                "array-based SPC6 input.  Use list-based SPC6 input instead."
        end
        throw(MF6InputError(path, 0, msg))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# GWT model
# ---------------------------------------------------------------------------------------

# `gwf` is the flow model of the GWF6-GWT6 exchange, or `nothing`; `flow_first`: `_load_ssm`.
function _load_gwt(ld::_Loader, fname, mname, np::Integer, gwf::Union{Nothing, GwfSpec}, flow_first::Bool)
    nam = _read_package(ld, fname, "GWT6", "GWT")
    o = read_options(nam, "OPTIONS")
    entries = _model_packages(ld, nam, mname, _GWT_FTYPES)  # out-of-scope packages fail first
    ld.strict && check_options(o, "gwt-nam", "GWT6 name file", "model '$mname'")
    entry(ftype) = (i = findfirst(e -> e.ftype == ftype, entries); isnothing(i) ? nothing : entries[i])
    load(f, ftype, args...) = (e = entry(ftype); isnothing(e) ? nothing : f(ld, e, mname, args...))
    dis = _load_dis(ld, entries[findfirst(e -> startswith(e.ftype, "DIS"), entries)], mname, "GWT")
    fmi = load(_load_fmi, "FMI6", "GWT", !isnothing(gwf))
    # The flow packages known here: those of the flow model, none without flows, and
    # `nothing` with FMI6 files, whose budget file names them.
    flowpackages = !isnothing(gwf) ? gwf.boundaries : isnothing(fmi) ? BoundarySpec[] : nothing
    isnothing(entry("SSM6")) && !isnothing(flowpackages) && !isempty(flowpackages) &&
        throw(MF6InputError(nam.path, 0, _NO_SSM))
    ic = _load_ic(ld, entry("IC6"), mname, dis, "GWT")
    mst = _load_mst(ld, entry("MST6"), mname, dis)
    adv = load(_load_adv, "ADV6", "GWT")
    dsp = load(_load_dsp, "DSP6", dis)
    ssm = load(_load_ssm, "SSM6", "GWT", dis, flowpackages, flow_first, np)
    oc = load(_load_oc, "OC6", np, "GWT")
    obs_files, obs = _load_model_obs(ld, entries, :GWT, dis)
    # MF6's order of the package list: by type (GWT_MULTIPKG), then name file order.
    boundaries = BoundarySpec[_load_boundary(ld, e, mname, dis, np, "GWT") for t in ("CNC6", "SRC6") for e in entries if e.ftype == t]
    ist = IstSpec[_load_ist(ld, e, mname, dis, mst) for e in entries if e.ftype == "IST6"]
    _check_package_names(nam.path, [[b.name for b in boundaries]; [i.name for i in ist]])
    return GwtSpec(;
        name = mname, list_file = _fileout(ld, o, "list", "LIST"), print_input = option(o, "print_input", false),
        print_flows = option(o, "print_flows", false), save_flows = option(o, "save_flows", false),
        dependent_variable_scaling = option(o, "dependent_variable_scaling", false), packages = entries,
        dis, ic, mst, fmi, adv, dsp, ssm, oc, boundaries, ist, obs_files, obs, file = _rel(ld, nam.path),
    )
end

# ---------------------------------------------------------------------------------------
# Exchanges
# ---------------------------------------------------------------------------------------

# exg-gwfgwt.f90 `exg_df` and `exg_ar`: the flow model is in an earlier solution (`solution`:
# the solution number of each model) and has the same grid.
function _check_flow_transport(x::FlowTransportExchangeSpec, gwf::GwfSpec, gwt::AbstractTransportSpec, solution, path)
    name = "GWF-GWT_$(x.id)"
    fail(msg) = throw(MF6InputError(path, 0, msg))
    solution[gwf.name] < solution[gwt.name] || fail(
        "Problem with GWF-GWT exchange $name.  The GWF model must be solved by a different IMS than the GWT model. " *
            "Furthermore, the IMS specified for GWF must be listed in mfsim.nam before the IMS for GWT.",
    )
    id1, id2 = idomain_user(gwf.dis), idomain_user(gwt.dis)
    n1, n2 = count(>(0), id1), count(>(0), id2)
    prefix = "GWF and GWT Models do not have the same discretization for exchange $name.  "
    suffix = "  Ensure discretization packages, including IDOMAIN, are identical."
    (length(id1) == length(id2) && n1 == n2) || fail(
        prefix * "GWF Model has $(length(id1)) user nodes and $n1 reduced nodes.  GWT Model has $(length(id2)) user nodes and $n2 reduced nodes." * suffix,
    )
    # MF6 compares IDOMAIN only between grids of the same type.
    typeof(gwf.dis) == typeof(gwt.dis) && vec(id1) != vec(id2) &&
        fail(prefix * "GWF Model and GWT Model have different IDOMAIN arrays." * suffix)
    return nothing
end

# exg-gwfgwt.f90 `gwfconn2gwtconn`: every GWT-GWT exchange of a model with a flow model needs
# the GWF-GWF exchange of the flow models it names, with the same cells.
function _check_flow_exchanges(x::FlowTransportExchangeSpec, exchanges, transport_exchanges, path)
    errs = String[]
    for t in transport_exchanges
        x.transport in (t.model1, t.model2) || continue
        any(exchanges) do e
            x.flow in (e.model1, e.model2) && e.model1 == t.flowmodel1 && e.model2 == t.flowmodel2 &&
                e.data.nodem1 == t.data.nodem1 && e.data.nodem2 == t.data.nodem2
        end && continue
        push!(
            errs, "Cannot find GWF-GWF exchange when connecting GWT model $(x.transport) with exchange GWT-GWT_$(t.id) to GWF model $(x.flow). " *
                "Note: GWF-GWF and GWT-GWT need identical exchange data (both in value and order) for the match to succeed.",
        )
    end
    return _throw_errors(path, errs)
end

function _load_transport_exchange(ld::_Loader, fname, m1::GwtSpec, m2::GwtSpec, id::Integer, solution)
    f = _read_package(ld, fname, "GWT6-GWT6", "EXG")
    o = read_options(f, "OPTIONS")
    has_option(o, "mvt6_filename") && unsupported(f.path, "MVT6 on a GWT6-GWT6 exchange (T12.9)")
    # A development option: LoadMf6File.f90 rejects it in a release build.
    has_option(o, "dev_interfacemodel_on") &&
        input_error(option_line(o, "DEV_INTERFACEMODEL_ON"), "Invalid keyword 'DEV_INTERFACEMODEL_ON' detected in block 'OPTIONS'.")
    ld.strict && check_options(o, f.dfn.name, "GWT6-GWT6", "exchange $(m1.name) - $(m2.name)")
    data = _exchange_data(f, m1, m2)
    name = "GWT-GWT_$id"
    # exg-gwtgwt.f90 `gwt_gwt_df`, `source_options`, `validate_exchange`
    solution[m1.name] == solution[m2.name] || throw(
        MF6InputError(
            f.path, 0, "Two models are connected in a GWT exchange but they are in different solutions. " *
                "GWT models must be in same solution: $(m1.name) $(m2.name)",
        ),
    )
    off, rhs = option(o, "dsp_xt3d_off", false), option(o, "dsp_xt3d_rhs", false)
    off && rhs && throw(MF6InputError(f.path, 0, "DSP_XT3D_OFF and DSP_XT3D_RHS cannot both be set as options."))
    flow1, flow2 = option(o, "gwfmodelname1", ""), option(o, "gwfmodelname2", "")
    obs_files, obs = _load_exchange_obs(ld, o, m1.dis, data, :GWTGWT, name)
    errs = String[]
    isempty(flow1) && push!(errs, "GWT-GWT exchange $name requires that GWFMODELNAME1 be entered in the OPTIONS block.")
    isempty(flow2) && push!(errs, "GWT-GWT exchange $name requires that GWFMODELNAME2 be entered in the OPTIONS block.")
    m1.name == m2.name && !off && push!(errs, "GWT-GWT exchange $name is a periodic boundary condition which cannot be configured with XT3D")
    if !("ANGLDEGX" in data.auxnames)
        need = "GWT-GWT exchange $name requires that ANGLDEGX be specified as an auxiliary variable because "
        (isnothing(m1.dsp) && isnothing(m2.dsp)) || push!(errs, need * "dispersion was specified in one or both transport models.")
        off || push!(errs, need * "XT3D is enabled")
    end
    _throw_errors(f.path, errs)
    return TransportExchangeSpec(;
        model1 = m1.name, model2 = m2.name, id, flowmodel1 = flow1, flowmodel2 = flow2,
        adv_scheme = Symbol(lowercase(option(o, "adv_scheme", "UPSTREAM"))), dsp_xt3d = rhs ? :rhs : off ? :off : :lhs,
        auxnames = data.auxnames, boundnames = option(o, "boundnames", false),
        print_input = option(o, "print_input", false), print_flows = option(o, "print_flows", false),
        save_flows = option(o, "save_flows", false), obs_files, obs, data, file = _rel(ld, f.path),
    )
end

"""
    check_no_transport(sim::SimulationSpec)

Throw an `MF6UnsupportedError` when `sim` has transport models, which `write_simulation` cannot
write yet (T9.11).
"""
function check_no_transport(sim::SimulationSpec)
    isempty(sim.transport) && return nothing
    m = first(sim.transport)
    return unsupported(isempty(m.file) ? m.name : m.file, "writing a GWT6 model ('$(m.name)')")
end
