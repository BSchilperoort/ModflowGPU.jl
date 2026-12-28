# In-memory construction of transport models (T9.11): the GWT6 packages, models and exchanges for `build_simulation`, by the rules of src/builder.jl. What MF6
# rejects is an `MF6InputError` with its message, from the same checks as the loader (src/input/transport.jl); shapes, names and options are `ArgumentError`s.

const _SORPTIONS = (:none, :linear, :freundlich, :langmuir)
const _DECAY_ORDERS = (:none, :first_order, :zero_order)

"""
    build_adv(; scheme = :upstream, ats_percel = nothing, file = "") -> AdvSpec

Advection (ADV6): `scheme` is `:upstream`, `:central`, `:tvd` or `:utvd`; `ats_percel` limits adaptive time steps to
that fraction of a cell (ATS_PERCEL).

# Example
```jldoctest
julia> build_adv(; scheme = :tvd).scheme
:tvd
```
"""
function build_adv(; scheme::Symbol = :upstream, ats_percel::Union{Nothing, Real} = nothing, file::AbstractString = "")
    _check_choice("build_adv", "scheme", scheme, (:upstream, :central, :tvd, :utvd))
    percel = isnothing(ats_percel) || ats_percel == 0 ? NaN : Float64(ats_percel)
    return AdvSpec(; scheme, ats_percel = percel, file = String(file))
end

"""
    build_dsp(dis; diffc = nothing, alh = nothing, alv = nothing, ath1 = nothing, ath2 = nothing,
              atv = nothing, xt3d = :lhs, file = "") -> DspSpec

Dispersion (DSP6) on grid `dis`: the diffusion coefficient `diffc` (L²/T) and the dispersivities (L), each a scalar, one
value per layer, by user node or grid-shaped; `nothing` means not given. With dispersivities `alh` and `ath1` are required.
`xt3d` is `:lhs` (XT3D, the default of MODFLOW 6), `:rhs` (XT3D_RHS) or `:off` (XT3D_OFF).

# Example
```jldoctest; setup = :(dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = zeros(10, 5, 1) .- 10))
julia> dsp = build_dsp(dis; alh = 10.0, ath1 = 1.0, xt3d = :off);

julia> length(dsp.alh)
50
```
"""
function build_dsp(
        dis::AbstractDisSpec; diffc = nothing, alh = nothing, alv = nothing, ath1 = nothing, ath2 = nothing, atv = nothing,
        xt3d::Symbol = :lhs, file::AbstractString = "",
    )
    ctx = "build_dsp"
    _check_choice(ctx, "xt3d", xt3d, (:lhs, :rhs, :off))
    given = (; diffc, alh, alv, ath1, ath2, atv)
    arrays = map((x, name) -> _opt_node_array(x, dis, ctx, String(name)), given, NamedTuple{keys(given)}(keys(given)))
    _check_dispersivities(ctx, name -> !isnothing(arrays[Symbol(name)]))
    return DspSpec(; xt3d, arrays..., file = String(file))
end

# The options and arrays of MST6 and IST6.
function _sorption_fields(ctx, dis, sorption, decay_order; sorbed_always, sorbate_file, arrays...)
    _check_choice(ctx, "sorption", sorption, _SORPTIONS)
    _check_choice(ctx, "decay_order", decay_order, _DECAY_ORDERS)
    order = findfirst(==(decay_order), _DECAY_ORDERS) - 1
    a = NamedTuple(k => _opt_node_array(x, dis, ctx, String(k)) for (k, x) in arrays)
    _throw_errors(ctx, _check_sorption_decay(ctx, name -> !isnothing(a[Symbol(name)]), sorption, order, String[]; sorbed_always))
    return (; sorption, decay_order = Int32(order), sorbate_file = String(sorbate_file), a...)
end

"""
    build_mst(dis; porosity, sorption = :none, decay_order = :none, decay = nothing, decay_sorbed = nothing,
              bulk_density = nothing, distcoef = nothing, sp2 = nothing, sorbate_file = "",
              save_flows = false, file = "") -> MstSpec

Mobile storage and transfer (MST6) on grid `dis`. `sorption` is `:none`, `:linear`, `:freundlich` or `:langmuir` (these need
`bulk_density` and `distcoef`, the last two also `sp2`); `decay_order` is `:none`, `:first_order` or `:zero_order` (these need
`decay`, and with sorption `decay_sorbed`). Arrays as in [`build_npf`](@ref), in the units of the model.
`sorbate_file` is the binary output file of the sorbed concentrations.

# Example
```jldoctest; setup = :(dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = zeros(10, 5, 1) .- 10))
julia> mst = build_mst(dis; porosity = 0.25, decay_order = :first_order, decay = 1e-3);

julia> mst.decay[1]
0.001
```
"""
function build_mst(
        dis::AbstractDisSpec; porosity, sorption::Symbol = :none, decay_order::Symbol = :none, decay = nothing, decay_sorbed = nothing,
        bulk_density = nothing, distcoef = nothing, sp2 = nothing, sorbate_file::AbstractString = "", save_flows::Bool = false,
        file::AbstractString = "",
    )
    ctx = "build_mst"
    common = _sorption_fields(ctx, dis, sorption, decay_order; sorbed_always = false, sorbate_file, decay, decay_sorbed, bulk_density, distcoef, sp2)
    return MstSpec(; save_flows, porosity = _node_array(porosity, dis, ctx, "porosity"), common..., file = String(file))
end

"""
    build_ist(dis; porosity, volfrac, zetaim, cim = nothing, name = "", budget_file = "",
              budgetcsv_file = "", cim_file = "", cim_print_format = nothing, options...) -> IstSpec

An immobile domain (IST6) on grid `dis`: the `porosity` and volume fraction `volfrac` of the domain, the transfer rate
`zetaim` (1/T) and the initial concentration `cim` (0 when not given). `options` are the sorption and decay options and arrays, `sorbate_file`,
`save_flows` and `file` of [`build_mst`](@ref); with decay `decay_sorbed` is always required. Sorption and decay must be of the same kind as in the MST
package of the model. `cim_file`, `budget_file` and `budgetcsv_file` are output files.

# Example
```jldoctest; setup = :(dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = zeros(10, 5, 1) .- 10))
julia> ist = build_ist(dis; porosity = 0.1, volfrac = 0.3, zetaim = 1e-2, cim_file = "trans.cim");

julia> ist.volfrac[1]
0.3
```
"""
function build_ist(
        dis::AbstractDisSpec; porosity, volfrac, zetaim, cim = nothing, name::AbstractString = "", sorption::Symbol = :none, decay_order::Symbol = :none,
        decay = nothing, decay_sorbed = nothing, bulk_density = nothing, distcoef = nothing, sp2 = nothing, sorbate_file::AbstractString = "",
        budget_file::AbstractString = "", budgetcsv_file::AbstractString = "", cim_file::AbstractString = "",
        cim_print_format::Union{Nothing, PrintFormat} = nothing, save_flows::Bool = false, file::AbstractString = "",
    )
    ctx = "build_ist$(isempty(name) ? "" : "(\"$name\")")"
    common = _sorption_fields(ctx, dis, sorption, decay_order; sorbed_always = true, sorbate_file, decay, decay_sorbed, bulk_density, distcoef, sp2)
    array(x, what) = _node_array(x, dis, ctx, what)
    return IstSpec(;
        name = uppercase(String(name)), save_flows, porosity = array(porosity, "porosity"), volfrac = array(volfrac, "volfrac"), zetaim = array(zetaim, "zetaim"),
        cim = _opt_node_array(cim, dis, ctx, "cim"), budget_file = String(budget_file), budgetcsv_file = String(budgetcsv_file), cim_file = String(cim_file),
        cim_print_format, common..., file = String(file),
    )
end

"""
    build_spc(; periods, maxbound = 0, print_input = false, file = "") -> SpcSpec
    build_spc(dis; periods, print_input = false, file = "") -> SpcSpec

The concentrations of the records of a flow package (SPC6), for [`build_ssm`](@ref). `periods` are `kper => values` pairs:

- for a flow package with a list ([`build_boundary`](@ref)): `values` is a vector (record 1, 2, ...) or a list of `record => concentration`
  pairs; records that are not named keep their value, which is 0 at the start. `maxbound = 0` uses the largest record number; it must not be less than the
  number of records of the flow package;
- with the grid `dis`, for a flow package with arrays ([`build_array_boundary`](@ref)): a scalar, `(ncol, nrow)` or a vector of `ncpl`.

# Example
```jldoctest
julia> spc = build_spc(; periods = [1 => [35.0, 0.0], 3 => [2 => 10.0]]);

julia> spc.maxbound
2
```
"""
function build_spc(; periods, maxbound::Integer = 0, print_input::Bool = false, file::AbstractString = "")
    ctx = "build_spc"
    function period(k, values)
        records = values isa AbstractVector{<:Real} ? collect(pairs(values)) : collect(values)
        all(r -> r isa Pair, records) || _bad(ctx, "period $k: values must be a vector of numbers or a list of `record => concentration` pairs")
        n = length(records)
        value = _check_finite(Float64[last(r) for r in records], "$ctx, period $k", "values")
        return SpcPeriod(Int32[_to_int32(first(r), ctx, "record") for r in records], fill(:CONCENTRATION, n), value, fill(Symbol(""), n))
    end
    sp = _stress_periods(SpcPeriod, periods, ctx, period)
    nmax = maximum(p -> maximum(p.bndno; init = Int32(0)), sp.data; init = Int32(0))
    mb = maxbound == 0 ? max(nmax, 1) : maxbound
    for (k, p) in zip(sp.iper, sp.data), (r, n) in enumerate(p.bndno)
        1 <= n <= mb || throw(MF6InputError("$ctx, period $k", 0, "BNDNO $n on row $r must be greater than 0 and less than or equal to $mb."))
    end
    return SpcSpec(; maxbound = Int32(mb), print_input, periods = sp, file = String(file))
end

function build_spc(dis::AbstractDisSpec; periods, print_input::Bool = false, file::AbstractString = "")
    sp = _array_periods("build_spc", "utl-spca", "", String[], dis, _stress_periods(Any, periods, "build_spc", (_, x) -> (; concentration = x)))
    return SpcSpec(; readasarrays = true, print_input, periods = sp, file = String(file))
end

"""
    build_ssm(sources = []; mixed = String[], print_flows = false, save_flows = false, file = "") -> SsmSpec

The concentrations of the sources and sinks of the flow model (SSM6). `sources` are `package => concentration` pairs, `package` the name of a stress
package of the flow model and `concentration` the name of one of its auxiliary variables or a [`build_spc`](@ref). Water that enters by a package
without a record has concentration 0; water that leaves takes the concentration of the cell. For the packages named in `mixed` water leaves with the
smaller of the two concentrations (AUXMIXED, MIXED). A transport model needs an SSM package when its flow model has stress packages.

# Example
```jldoctest
julia> ssm = build_ssm(["CHD-1" => "SALINITY", "WEL-1" => build_spc(; periods = [1 => [35.0]])]);

julia> [s.srctype for s in ssm.sources]
2-element Vector{Symbol}:
 :aux
 :spc6
```
"""
function build_ssm(sources = []; mixed = String[], print_flows::Bool = false, save_flows::Bool = false, file::AbstractString = "")
    ctx = "build_ssm"
    all(p -> p isa Pair, sources) || _bad(ctx, "sources must be `package => auxiliary variable` or `package => build_spc(...)` pairs")
    mix = [uppercase(String(m)) for m in mixed]
    names = [uppercase(String(first(p))) for p in sources]
    for m in mix
        m in names || _bad(ctx, "mixed: $m is not one of the sources ($(join(names, ", ")))")
    end
    records = SsmSource[
        c isa SpcSpec ? SsmSource(; package = n, srctype = n in mix ? :spc6mixed : :spc6, spc = c) :
            SsmSource(; package = n, srctype = n in mix ? :auxmixed : :aux, auxname = uppercase(String(c))) for (n, c) in zip(names, last.(sources))
    ]
    # The SOURCES records, then those of FILEINPUT.
    sort!(records; by = s -> !isnothing(s.spc), alg = MergeSort)
    return SsmSpec(; print_flows, save_flows, sources = records, file = String(file))
end

"""
    build_fmi(; head_file = "", budget_file = "", grid_file = "", mover_file = "", save_flows = false,
              flow_imbalance_correction = false, file = "") -> FmiSpec

The flow model interface (FMI6): the output files of a flow model that ran before (`head_file`, `budget_file` and, when used, `grid_file` and `mover_file`,
relative to the directory of the simulation), or, in a simulation with a flow model, only the options.

# Example
```jldoctest
julia> fmi = build_fmi(; head_file = "../flow/flow.hds", budget_file = "../flow/flow.cbc");

julia> first.(fmi.files)
2-element Vector{String}:
 "GWFHEAD"
 "GWFBUDGET"
```
"""
function build_fmi(;
        head_file::AbstractString = "", budget_file::AbstractString = "", grid_file::AbstractString = "", mover_file::AbstractString = "",
        save_flows::Bool = false, flow_imbalance_correction::Bool = false, file::AbstractString = "",
    )
    files = ["GWFHEAD" => String(head_file), "GWFBUDGET" => String(budget_file), "GWFGRID" => String(grid_file), "GWFMOVER" => String(mover_file)]
    return FmiSpec(; save_flows, flow_imbalance_correction, files = filter(f -> !isempty(last(f)), files), file = String(file))
end

function _check_node_arrays(ctx, x, package, n)
    for f in fieldnames(typeof(x))
        a = getfield(x, f)
        a isa Vector{Float64} && length(a) != n && _bad(ctx, "$package.$f has $(length(a)) values; the grid has $n cells")
    end
    return nothing
end

"""
    build_transport_model(name; dis, mst, ic, adv = nothing, dsp = nothing, ssm = nothing, fmi = nothing,
                          oc = nothing, boundaries = [], ist = [], list_file = "", print_input = false,
                          print_flows = false, save_flows = false, dependent_variable_scaling = false,
                          file = "") -> GwtSpec

A GWT model from package specs: `dis` (the grid of the flow model), [`build_mst`](@ref), [`build_ic`](@ref) (the starting concentrations),
[`build_adv`](@ref), [`build_dsp`](@ref), [`build_ssm`](@ref), [`build_fmi`](@ref), [`build_oc`](@ref) (with `concentration_file`), [`build_ist`](@ref) (one spec
or several) and `boundaries` of kind `:CNC` (constant concentration) and `:SRC` (mass source) from [`build_boundary`](@ref). Names of packages and files as in
[`build_model`](@ref); an SPC6 file without a name gets `<name>.<flow package>.spc`.

The flows come from a flow model of the same simulation (`exchanges = [build_exchange(flow, trans)]` in [`build_simulation`](@ref)) or from the files of
`fmi`; without either they are zero.

# Example
```jldoctest; setup = :(dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = zeros(10, 5, 1) .- 10))
julia> cnc = build_boundary(:CNC, dis; periods = [1 => (; cells = [(1, 1, 1)], values = [35.0])]);

julia> gwt = build_transport_model("trans"; dis, mst = build_mst(dis; porosity = 0.2), ic = build_ic(dis; strt = 0.0),
                                   adv = build_adv(; scheme = :tvd), boundaries = [cnc])
GwtSpec("TRANS", DisSpec, boundaries: CNC-1)
```
"""
function build_transport_model(
        name::AbstractString; dis::AbstractDisSpec, mst::MstSpec, ic::IcSpec, adv::Union{Nothing, AdvSpec} = nothing, dsp::Union{Nothing, DspSpec} = nothing,
        ssm::Union{Nothing, SsmSpec} = nothing, fmi::Union{Nothing, FmiSpec} = nothing, oc::Union{Nothing, OcSpec} = nothing, boundaries = BoundarySpec[],
        ist = IstSpec[], list_file::AbstractString = "", print_input::Bool = false, print_flows::Bool = false, save_flows::Bool = false,
        dependent_variable_scaling::Bool = false, file::AbstractString = "",
    )
    mname = uppercase(String(name))
    ctx = "build_transport_model(\"$mname\")"
    _check_name(ctx, "model name", mname, LENMODELNAME)
    base, n = lowercase(mname), nodes_user(dis)
    entries, files = PackageEntry[], String[]
    # The spec with its file name, and its line in the name file.
    function package(x, ftype, ext = lowercase(rstrip(ftype, '6')), pname = rstrip(ftype, '6'))
        isnothing(x) && return nothing
        x isa AbstractDisSpec || _check_node_arrays(ctx, x, lowercase(pname), n)
        x = _with(x; file = _default_file(x.file, base, ext))
        push!(entries, PackageEntry(ftype, x.file, String(pname)))
        push!(files, x.file)
        return x
    end
    dis = package(dis, _ftype(dis), "dis", rstrip(_ftype(dis), '6'))
    ic, mst, fmi, adv, dsp = package(ic, "IC6"), package(mst, "MST6"), package(fmi, "FMI6"), package(adv, "ADV6"), package(dsp, "DSP6")
    if !isnothing(ssm)
        sources = map(ssm.sources) do s
            isnothing(s.spc) && return s
            f = _default_file(s.spc.file, base, lowercase(s.package) * ".spc")
            push!(files, f)
            _with(s; spc = _with(s.spc; file = f))
        end
        ssm = package(_with(ssm; sources), "SSM6")
    end
    names = String[]
    function named(x, kind, k)
        pname = isempty(x.name) ? "$kind-$k" : uppercase(x.name)
        _check_name(ctx, "package name", pname, LENPACKAGENAME)
        pname in names && _bad(ctx, "package name $pname is used twice")
        push!(names, pname)
        return package(_with(x; name = pname), "$(kind)6", lowercase(pname), pname)
    end
    bs = boundaries isa BoundarySpec ? [boundaries] : collect(boundaries)
    counts = Dict{Symbol, Int}()
    function boundary(b)
        (b isa BoundarySpec && boundary_kind(b) in TRANSPORT_BOUNDARY_KINDS) ||
            _bad(ctx, "boundaries must be CNC or SRC packages (build_boundary), got $(b isa BoundarySpec ? boundary_kind(b) : typeof(b))")
        _check_boundary_grid(ctx, b, dis)
        kind = boundary_kind(b)
        counts[kind] = get(counts, kind, 0) + 1
        return named(b, kind, counts[kind])
    end
    bs = BoundarySpec[boundary(b) for b in bs]
    ists = IstSpec[named(x, :IST, k) for (k, x) in enumerate(ist isa IstSpec ? [ist] : ist)]
    foreach(x -> _check_ist_mst(x, mst, ctx), ists)
    oc = package(oc, "OC6")
    _check_oc_records(ctx, oc, "CONCENTRATION")
    allunique(files) || _bad(ctx, "two packages share a file name: $(join(files, ", "))")
    return GwtSpec(;
        name = mname, list_file = String(list_file), print_input, print_flows, save_flows, dependent_variable_scaling, packages = entries, dis, ic, mst, fmi, adv, dsp,
        ssm, oc, boundaries = BoundarySpec[b for k in TRANSPORT_BOUNDARY_KINDS for b in bs if boundary_kind(b) === k], ist = ists,
        file = _default_file(String(file), base, "nam"),
    )
end

"""
    build_exchange(flow::GwfSpec, transport::GwtSpec) -> FlowTransportExchangeSpec
    build_exchange(t1::GwtSpec, t2::GwtSpec, flow::ExchangeSpec; adv_scheme = :upstream, dsp_xt3d = :lhs,
                   print_input = false, print_flows = false, save_flows = false, file = "") -> TransportExchangeSpec

The exchanges of transport models. `build_exchange(flow, transport)` (GWF6-GWT6) gives a transport model the flows of a flow model with the same grid.

`build_exchange(t1, t2, flow)` (GWT6-GWT6) connects two transport models where `flow`, the GWF6-GWF6 exchange, connects their flow models: MODFLOW 6 needs
the same connections in both, so they are taken from `flow`, with its auxiliary variables and boundary names. With dispersion, or unless `dsp_xt3d = :off`,
`flow` needs the auxiliary variable `ANGLDEGX`. `adv_scheme` is as in [`build_adv`](@ref), `dsp_xt3d` as `xt3d` in [`build_dsp`](@ref).
The file is `<t1>_<t2>.gwtgwt` unless `file` is given.
"""
build_exchange(flow::GwfSpec, transport::AbstractTransportSpec) = FlowTransportExchangeSpec(; flow = flow.name, transport = transport.name, id = 0)

function build_exchange(
        t1::GwtSpec, t2::GwtSpec, flow::ExchangeSpec; adv_scheme::Symbol = :upstream, dsp_xt3d::Symbol = :lhs, print_input::Bool = false,
        print_flows::Bool = false, save_flows::Bool = false, file::AbstractString = "",
    )
    ctx = "build_exchange $(t1.name)-$(t2.name)"
    _check_choice(ctx, "adv_scheme", adv_scheme, (:upstream, :central, :tvd, :utvd))
    _check_choice(ctx, "dsp_xt3d", dsp_xt3d, (:lhs, :rhs, :off))
    d = flow.data
    for (t, nodes) in ((t1, d.nodem1), (t2, d.nodem2))
        idom = idomain_user(t.dis)
        r = findfirst(n -> !(n <= length(idom) && idom[n] > 0), nodes)
        isnothing(r) || _bad(ctx, "connection $r: cell $(nodes[r]) of model $(t.name) is outside the grid or not active")
    end
    return TransportExchangeSpec(;
        model1 = t1.name, model2 = t2.name, id = 0, flowmodel1 = flow.model1, flowmodel2 = flow.model2, adv_scheme, dsp_xt3d, flow.auxnames, flow.boundnames,
        print_input, print_flows, save_flows, data = d, file = isempty(file) ? lowercase("$(t1.name)_$(t2.name).gwtgwt") : String(file),
    )
end

# The checks of a transport model with its flow model `gwf` (or `nothing`), as in `_load_gwt` and `_load_ssm`.
function _check_transport_sources(t::GwtSpec, gwf::Union{Nothing, GwfSpec}, flow_first::Bool, np::Integer)
    fail(file, msg) = throw(MF6InputError(file, 0, msg))
    if !isnothing(t.fmi) && isempty(t.fmi.files) && isnothing(gwf)
        _not_in_memory(t.fmi.file, "FLOWTYPE", "$(t.name)/FMI")
    end
    flowpackages = !isnothing(gwf) ? gwf.boundaries : isnothing(t.fmi) ? BoundarySpec[] : nothing
    if isnothing(t.ssm)
        !isnothing(flowpackages) && !isempty(flowpackages) && fail(t.file, _NO_SSM)
        return nothing
    end
    file, seen = t.ssm.file, String[]
    !isnothing(flowpackages) && isempty(flowpackages) && fail(file, _NO_FLOW_PACKAGES)
    for s in t.ssm.sources
        i = isnothing(flowpackages) ? nothing : findfirst(b -> b.name == s.package, flowpackages)
        !isnothing(flowpackages) && isnothing(i) && fail(file, "Flow package cannot be found: $(s.package)")
        s.package in seen && fail(file, "A package cannot be specified more than once in the SSM SOURCES block.  The following package was specified more than once: $(s.package)")
        push!(seen, s.package)
        isnothing(i) && continue
        pkg = flowpackages[i]
        if isnothing(s.spc)
            (flow_first && s.auxname in pkg.auxnames) || fail(file, "Auxiliary name cannot be found: $(s.auxname)")
        else
            _check_spc_flow(s.spc, pkg, flow_first, np, s.spc.file)
        end
    end
    return nothing
end

# The transport models and the exchanges of a simulation: numbers the exchanges in the order given and does the checks of `load_simulation`.
function _check_transport(ctx, models, transport, exchanges, solutions, np)
    names = [m.name for m in models]
    solution = Dict(m => k for (k, ims) in enumerate(solutions) for m in ims.models)
    flows, ts = Dict(m.name => m for m in models if m isa GwfSpec), Dict(t.name => t for t in transport)
    gwfgwf = ExchangeSpec[e for e in exchanges if e isa ExchangeSpec]
    flow_transport = FlowTransportExchangeSpec[_with(e; id = k) for (k, e) in enumerate(exchanges) if e isa FlowTransportExchangeSpec]
    gwtgwt = TransportExchangeSpec[_with(e; id = k) for (k, e) in enumerate(exchanges) if e isa TransportExchangeSpec]
    for x in flow_transport
        (haskey(flows, x.flow) && haskey(ts, x.transport)) || _bad(ctx, "exchange $(x.flow)-$(x.transport): the models are not both in the simulation")
    end
    for e in gwtgwt
        (haskey(ts, e.model1) && haskey(ts, e.model2)) || _bad(ctx, "exchange $(e.file): models $(e.model1) and $(e.model2) are not both in the simulation")
    end
    allunique(x.transport for x in flow_transport) || _bad(ctx, "a GWT6 model can have only one GWF6-GWT6 exchange")
    flowof = Dict(x.transport => flows[x.flow] for x in flow_transport)
    position = Dict(n => k for (k, n) in enumerate(names))
    for t in transport
        gwf = get(flowof, t.name, nothing)
        _check_transport_sources(t, gwf, isnothing(gwf) || position[gwf.name] < position[t.name], np)
    end
    for e in gwtgwt
        _check_same_solution(e.file, e.model1, e.model2, solution)
        _check_transport_exchange(e.file, "GWT-GWT_$(e.id)", ts[e.model1], ts[e.model2], e.flowmodel1, e.flowmodel2, e.dsp_xt3d === :off, e.auxnames)
    end
    for x in flow_transport
        _check_flow_transport(x, flows[x.flow], ts[x.transport], solution, "mfsim.nam")
        _check_flow_exchanges(x, gwfgwf, gwtgwt, "mfsim.nam")
    end
    return gwfgwf, flow_transport, gwtgwt
end
