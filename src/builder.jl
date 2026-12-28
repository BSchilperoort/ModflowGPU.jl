# In-memory model construction (PLAN.md sections 3.2 and 3.6): a `SimulationSpec` from
# Julia arrays, without files. `load_simulation` (src/input/simulation.jl) and this builder
# produce the same structs; for the same model they are identical (`spec_identical`), down
# to the Float64 bit patterns and the record order (test group builder).
#
# Grid arrays are given in MF6's memory shape, as ModflowCoupling holds them: `(ncol,
# nrow)` for TOP and READASARRAYS arrays, `(ncol, nrow, nlay)` for the cell arrays (`A[j,
# i, k]`, column-major, so `vec(A)` is in user node order). Node arrays also accept a
# scalar (every cell), a vector of `nlay` values (one per layer) or a vector by user node.
# Boundary records are cell lists plus value matrices `(nrecords, ncolumns)` with the
# columns of the DFN PERIOD record (e.g. RIV: stage, cond, rbot).
#
# The builder validates what the loader would reject (shapes, cells outside the grid or
# in inactive cells, non-finite values, names, period numbers) with an `ArgumentError`
# that names the package and the problem; the DIS geometry goes through `check_dis_grid`
# (MF6's messages, `MF6InputError`).
#
# File names: specs built here carry the names `write_simulation` (src/mf6_writer.jl)
# writes them under, `<model>.<ext>` in lower case by default (`<model>.<package name>`
# for stress packages), so that spec → write → load gives the same spec again.

# ---------------------------------------------------------------------------------------
# Array helpers
# ---------------------------------------------------------------------------------------

_bad(ctx, msg) = throw(ArgumentError("$ctx: $msg"))

function _check_finite(a, ctx, name)
    for (i, x) in enumerate(a)
        isfinite(x) || _bad(ctx, "$name[$i] = $x is not finite")
    end
    return a
end

function _to_int32(x, ctx, name)
    (x isa Integer || (x isa Real && isinteger(x))) || _bad(ctx, "$name: $x is not an integer")
    return Int32(x)
end

# A node array (by user node) from a scalar, a per-layer vector, a vector by user node or
# an array in the grid's shape.
function _node_array(x, dis::AbstractDisSpec, ctx, name; int::Bool = false)
    g = grid_dims(dis)
    nodes = prod(g.mshape)
    nlay = length(g.mshape) == 1 ? 0 : g.mshape[1]
    conv(v) = int ? _to_int32(v, ctx, name) : Float64(v)
    if x isa Real
        out = fill(conv(x), nodes)
    elseif x isa AbstractArray
        shape = reverse(Tuple(g.mshape))  # (ncol, nrow, nlay) / (ncpl, nlay) / (nodes,)
        if size(x) == shape || (x isa AbstractVector && length(x) == nodes)
            out = [conv(v) for v in vec(x)]
        elseif x isa AbstractVector && length(x) == nlay
            ncpl = nodes ÷ nlay
            out = [conv(x[k]) for k in 1:nlay for _ in 1:ncpl]
        else
            per_layer = nlay > 0 ? ", $nlay (one value per layer)" : ""
            _bad(ctx, "$name has size $(size(x)); expected a scalar, $shape, $nodes (by user node)$per_layer")
        end
    else
        _bad(ctx, "$name must be a number or an array, got $(typeof(x))")
    end
    int || _check_finite(out, ctx, name)
    return out
end

_opt_node_array(x, dis, ctx, name) = isnothing(x) ? nothing : _node_array(x, dis, ctx, name)

# A cell-column array (`ncpl` values, READASARRAYS) from a scalar, `(ncol, nrow)` or a
# vector of `ncpl`.
function _cpl_array(x, dis::AbstractDisSpec, ctx, name; int::Bool = false)
    g = grid_dims(dis)
    length(g.mshape) == 1 && _bad(ctx, "READASARRAYS input needs a DIS or DISV grid")
    ncpl = prod(g.mshape[2:end])
    conv(v) = int ? _to_int32(v, ctx, name) : Float64(v)
    if x isa Real
        out = fill(conv(x), ncpl)
    elseif x isa AbstractArray && (length(x) == ncpl && (x isa AbstractVector || size(x) == reverse(Tuple(g.mshape[2:end]))))
        out = [conv(v) for v in vec(x)]
    else
        _bad(ctx, "$name must be a scalar, a $(Tuple(reverse(g.mshape[2:end]))) array or a vector of $ncpl values, got $(x isa AbstractArray ? size(x) : typeof(x))")
    end
    int || _check_finite(out, ctx, name)
    return out
end

_active_nodes(dis::AbstractDisSpec) = [d > 0 for d in idomain_user(dis)]

function _check_positive_active(a, dis, ctx, name)
    isnothing(a) && return nothing
    g = grid_dims(dis)
    for (n, act) in enumerate(_active_nodes(dis))
        (act && !(a[n] > 0)) && _bad(ctx, "$name in cell $(cellid(g, n)) is $(a[n]); it must be greater than zero")
    end
    return nothing
end

function _check_nonnegative_active(a, dis, ctx, name)
    isnothing(a) && return nothing
    g = grid_dims(dis)
    for (n, act) in enumerate(_active_nodes(dis))
        (act && a[n] < 0) && _bad(ctx, "$name in cell $(cellid(g, n)) is $(a[n]); it must not be negative")
    end
    return nothing
end

_check_choice(ctx, name, v, choices) =
    v in choices || _bad(ctx, "$name = $(repr(v)) is not one of $(join(repr.(choices), ", "))")

function _check_name(ctx, what, name, maxlen)
    isempty(name) && _bad(ctx, "empty $what")
    any(isspace, name) && _bad(ctx, "$what \"$name\" contains white space")
    length(name) <= maxlen || _bad(ctx, "$what \"$name\" is longer than $maxlen characters")
    return name
end

# `StressPeriods` from `kper => data` pairs (or a dict), sorted by period.
function _stress_periods(::Type{D}, periods, ctx, f) where {D}
    ps = periods isa AbstractDict ? collect(pairs(periods)) : collect(periods)
    all(p -> p isa Pair, ps) || _bad(ctx, "periods must be `kper => data` pairs or a dict")
    sort!(ps; by = first)
    iper = Int[Int(first(p)) for p in ps]
    for (b, k) in enumerate(iper)
        k >= 1 || _bad(ctx, "stress period $k: periods are numbered from 1")
        (b > 1 && iper[b - 1] == k) && _bad(ctx, "stress period $k is given twice")
    end
    return StressPeriods(iper, D[f(k, last(p)) for (k, p) in zip(iper, ps)])
end

# Rebuild a keyword-constructed struct with some fields replaced.
_with(x::T; kw...) where {T} = T(; (f => getfield(x, f) for f in fieldnames(T))..., kw...)

# ---------------------------------------------------------------------------------------
# Discretization, NPF, IC, STO, OC
# ---------------------------------------------------------------------------------------

"""
    build_dis(; delr, delc, top, botm, idomain = nothing, xorigin = 0.0, yorigin = 0.0,
              angrot = 0.0, length_units = :undefined, nogrb = false, grb_file = "",
              file = "", spherical = nothing) -> DisSpec

A structured grid. `botm` is `(ncol, nrow, nlay)` (a matrix for one layer); `delr` is a
scalar or a vector of `ncol`, `delc` a scalar or a vector of `nrow`, `top` a scalar or
`(ncol, nrow)`; `idomain` is `nothing` (all active), `(ncol, nrow)` (the same in every
layer, as ModflowCoupling's land mask) or `(ncol, nrow, nlay)`. The geometry is checked
as MF6 does (`check_dis_grid`: positive thickness of active cells, at least one active
cell); invalid input is an `ArgumentError`.

Lengths (`delr`, `delc`, `top`, `botm`, origins) are in the model's length units
(`length_units`, e.g. `:meters`); `angrot` is in degrees. `file` is the file name the
spec is written to by [`write_simulation`](@ref) (default `<model>.dis`).

`spherical` (a ModflowGPU extension, not a MODFLOW 6 option) is `nothing` (MODFLOW 6's
plane geometry) or a [`SphericalGeometry`](@ref): then `delr` and `delc` are in degrees of
longitude and latitude, and the cell areas, face widths and distances are those of the
sphere, row by row. MODFLOW 6 cannot read such a grid as DIS, so
[`write_simulation`](@ref) rejects it; the same model as an MF6 DISU grid is described on
[Differences from MODFLOW 6](@ref "Spherical geometry").

# Example
A grid of 10 columns, 5 rows and 2 layers of 100 m × 100 m cells:
```jldoctest
julia> botm = cat(fill(-10.0, 10, 5), fill(-50.0, 10, 5); dims = 3);

julia> dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm, length_units = :meters);

julia> (dis.ncol, dis.nrow, dis.nlay)
(10, 5, 2)
```
A 1° × 1° grid from 60°N to 50°N (row 1 at the north), with the areas of the sphere:
```jldoctest
julia> dis = build_dis(; delr = 1.0, delc = 1.0, top = 0.0, botm = fill(-50.0, 4, 10, 1),
                       spherical = SphericalGeometry(; latitude = 60.0), length_units = :meters);

julia> c = ModflowGPU.build_connectivity(dis);

julia> round.(c.area[[1, end]] ./ 1.0e6; digits = 1)  # km² in rows 1 and 10
2-element Vector{Float64}:
 6275.3
 7864.6
```
"""
function build_dis(;
        delr, delc, top, botm, idomain = nothing, xorigin::Real = 0.0, yorigin::Real = 0.0, angrot::Real = 0.0,
        length_units::Symbol = :undefined, nogrb::Bool = false, grb_file::AbstractString = "", file::AbstractString = "",
        spherical::Union{Nothing, SphericalGeometry} = nothing,
    )
    ctx = "build_dis"
    botm isa AbstractArray && ndims(botm) in (2, 3) || _bad(ctx, "botm must be a (ncol, nrow, nlay) array")
    ncol, nrow, nlay = size(botm, 1), size(botm, 2), size(botm, 3)
    vec_of(x, n, name) = x isa Real ? fill(Float64(x), n) :
        (x isa AbstractVector && length(x) == n ? Float64.(x) : _bad(ctx, "$name must be a scalar or a vector of $n values"))
    delr_ = _check_finite(vec_of(delr, ncol, "delr"), ctx, "delr")
    delc_ = _check_finite(vec_of(delc, nrow, "delc"), ctx, "delc")
    for (name, v) in (("delr", delr_), ("delc", delc_)), (i, x) in enumerate(v)
        x > 0 || _bad(ctx, "$name[$i] = $x; cell widths must be greater than zero")
    end
    top_ = top isa Real ? fill(Float64(top), ncol, nrow) :
        (top isa AbstractMatrix && size(top) == (ncol, nrow) ? Matrix{Float64}(top) : _bad(ctx, "top must be a scalar or a ($ncol, $nrow) matrix"))
    botm_ = Array{Float64, 3}(reshape(botm, ncol, nrow, nlay))
    idom = if isnothing(idomain)
        ones(Int32, ncol, nrow, nlay)
    elseif idomain isa AbstractArray && size(idomain) == (ncol, nrow)
        Int32[_to_int32(idomain[j, i], ctx, "idomain") for j in 1:ncol, i in 1:nrow, _ in 1:nlay]
    elseif idomain isa AbstractArray && size(idomain) == (ncol, nrow, nlay)
        Int32[_to_int32(x, ctx, "idomain") for x in idomain]
    else
        _bad(ctx, "idomain must be nothing, a ($ncol, $nrow) or a ($ncol, $nrow, $nlay) array")
    end
    _check_finite(top_, ctx, "top")
    _check_finite(botm_, ctx, "botm")
    _check_choice(ctx, "length_units", length_units, (:undefined, :feet, :meters, :centimeters))
    dis = DisSpec(;
        nlay = Int32(nlay), nrow = Int32(nrow), ncol = Int32(ncol), delr = delr_, delc = delc_, top = top_,
        botm = botm_, idomain = idom, xorigin = Float64(xorigin), yorigin = Float64(yorigin), angrot = Float64(angrot),
        length_units, nogrb, grb_file = String(grb_file), file = String(file), spherical,
    )
    check_dis_grid(dis)
    return dis
end

"""
    build_npf(dis; k, icelltype = 0, k22 = nothing, k33 = nothing, angle1 = nothing,
              angle2 = nothing, angle3 = nothing, wetdry = nothing, options...) -> NpfSpec

Node property flow on grid `dis`. Each array is a scalar, one value per layer, a vector by
user node or a grid-shaped array (`(ncol, nrow, nlay)`); `nothing` means not given (MF6
then uses K22 = K33 = K and zero angles). K, K22 and K33 must be positive in active
cells. `options` are the other `NpfSpec` fields (`cell_averaging`, `save_flows`, ...).

`k`, `k22` and `k33` are hydraulic conductivities (L/T, model units); `icelltype` 0 is a
confined cell, other values a convertible cell (as MF6); angles are in degrees.

# Example
```jldoctest; setup = :(dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = cat(fill(-10.0, 10, 5), fill(-50.0, 10, 5); dims = 3)))
julia> npf = build_npf(dis; k = [10.0, 1.0], k33 = 0.1, icelltype = [1, 0]);

julia> npf.k[[1, 51]]   # the first cell of each layer
2-element Vector{Float64}:
 10.0
  1.0
```
"""
function build_npf(
        dis::AbstractDisSpec; k, icelltype = 0, k22 = nothing, k33 = nothing, angle1 = nothing, angle2 = nothing,
        angle3 = nothing, wetdry = nothing, options...,
    )
    ctx = "build_npf"
    for o in keys(options)
        o in fieldnames(NpfSpec) || _bad(ctx, "unknown option $o")
    end
    haskey(options, :cell_averaging) && _check_choice(ctx, "cell_averaging", options[:cell_averaging], (:harmonic, :logarithmic, :amt_lmk, :amt_hmk))
    npf = NpfSpec(;
        icelltype = _node_array(icelltype, dis, ctx, "icelltype"; int = true), k = _node_array(k, dis, ctx, "k"),
        k22 = _opt_node_array(k22, dis, ctx, "k22"), k33 = _opt_node_array(k33, dis, ctx, "k33"),
        angle1 = _opt_node_array(angle1, dis, ctx, "angle1"), angle2 = _opt_node_array(angle2, dis, ctx, "angle2"),
        angle3 = _opt_node_array(angle3, dis, ctx, "angle3"), wetdry = _opt_node_array(wetdry, dis, ctx, "wetdry"),
        options...,
    )
    (npf.k22overk && isnothing(npf.k22)) && _bad(ctx, "K22OVERK needs k22")
    (npf.k33overk && isnothing(npf.k33)) && _bad(ctx, "K33OVERK needs k33")
    for (name, a) in (("k", npf.k), ("k22", npf.k22), ("k33", npf.k33))
        _check_positive_active(a, dis, ctx, name)
    end
    return npf
end

"""
    build_ic(dis; strt, file = "") -> IcSpec

Initial heads on grid `dis` (a scalar, one value per layer, by user node or
grid-shaped), in the model's length units.

# Example
```jldoctest; setup = :(dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = zeros(10, 5, 1) .- 10))
julia> ic = build_ic(dis; strt = fill(-1.0, 10, 5, 1));

julia> length(ic.strt)
50
```
"""
build_ic(dis::AbstractDisSpec; strt, file::AbstractString = "") =
    IcSpec(; strt = _node_array(strt, dis, "build_ic", "strt"), file = String(file))

"""
    build_sto(dis; ss, iconvert = 0, sy = nothing, periods = (), options...) -> StoSpec

Storage on grid `dis`. `periods` are `kper => :steady_state` / `kper => :transient`
pairs (MF6's PERIOD blocks; before the first one a model with STO is transient).
SS and SY must not be negative in active cells; convertible cells need SY. `options`
are the other `StoSpec` fields (`storagecoefficient`, `ss_confined_only`, `save_flows`,
`file`).

`ss` is the specific storage (1/L; with `storagecoefficient = true` the storage
coefficient, dimensionless), `sy` the specific yield (dimensionless).

# Example
Steady state in the first stress period, transient from the second on:
```jldoctest; setup = :(dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = zeros(10, 5, 1) .- 10))
julia> sto = build_sto(dis; ss = 1e-5, sy = 0.15, iconvert = 1,
                       periods = [1 => :steady_state, 2 => :transient]);

julia> sto.sy[1]
0.15
```
"""
function build_sto(dis::AbstractDisSpec; ss, iconvert = 0, sy = nothing, periods = (), options...)
    ctx = "build_sto"
    for o in keys(options)
        o in fieldnames(StoSpec) || _bad(ctx, "unknown option $o")
    end
    sp = _stress_periods(Symbol, periods, ctx, (k, s) -> (_check_choice(ctx, "period $k", s, (:steady_state, :transient)); s))
    sto = StoSpec(;
        iconvert = _node_array(iconvert, dis, ctx, "iconvert"; int = true), ss = _node_array(ss, dis, ctx, "ss"),
        sy = _opt_node_array(sy, dis, ctx, "sy"), periods = sp, options...,
    )
    act = _active_nodes(dis)
    (isnothing(sto.sy) && any(n -> act[n] && sto.iconvert[n] != 0, eachindex(act))) && _bad(ctx, "convertible cells (iconvert /= 0) need sy")
    _check_nonnegative_active(sto.ss, dis, ctx, "ss")
    _check_nonnegative_active(sto.sy, dis, ctx, "sy")
    return sto
end

"""
    ModflowGPU.oc_record(action, rtype, setting = :all, steps = Int[]) -> OcRecord
    ModflowGPU.oc_record(text) -> OcRecord

One OC PERIOD record: `oc_record(:save, "HEAD")`, `oc_record(:print, "BUDGET", :steps,
[1, 5])` or `oc_record("SAVE HEAD FREQUENCY 2")`. `action` is `:save` or `:print`,
`rtype` `"HEAD"` (`"CONCENTRATION"` in a transport model) or `"BUDGET"`, `setting` `:all`, `:first`, `:last`, `:frequency` (one
step number) or `:steps`. Used in the `periods` of [`build_oc`](@ref).

# Example
```jldoctest
julia> ModflowGPU.oc_record(:save, "HEAD", :frequency, [5]) == ModflowGPU.oc_record("SAVE HEAD FREQUENCY 5")
true
```
"""
function oc_record(action::Symbol, rtype::AbstractString, setting::Symbol = :all, steps = Int[])
    ctx = "oc_record"
    _check_choice(ctx, "action", action, (:save, :print))
    _check_choice(ctx, "rtype", uppercase(rtype), ("HEAD", "CONCENTRATION", "BUDGET"))
    _check_choice(ctx, "setting", setting, (:all, :first, :last, :frequency, :steps))
    st = Int[Int(s) for s in steps]
    setting === :frequency && length(st) != 1 && _bad(ctx, "FREQUENCY takes one step interval")
    setting === :steps && (isempty(st) || any(<=(0), st)) && _bad(ctx, "STEPS takes positive step numbers")
    setting in (:all, :first, :last) && !isempty(st) && _bad(ctx, "$(uppercase(String(setting))) takes no step numbers")
    return OcRecord(action, uppercase(rtype), setting, st)
end

function oc_record(text::AbstractString)
    dfn = occursin(r"\bCONCENTRATION\b"i, text) ? "gwt-oc" : "gwf-oc"
    r = _oc_record(InputLine(text, "oc_record", 0), OC_RTYPES[dfn])
    return oc_record(r.action, r.rtype, r.setting, r.steps)
end

_oc_records(recs) = OcRecord[r isa OcRecord ? oc_record(r.action, r.rtype, r.setting, r.steps) : oc_record(r) for r in recs]

"""
    build_oc(; head_file = "", budget_file = "", budgetcsv_file = "", concentration_file = "",
             head_print_format = nothing, periods = (), file = "") -> OcSpec

Output control. `periods` are `kper => records` pairs, the records `OcRecord`s or their
text (`"SAVE HEAD ALL"`, see [`oc_record`](@ref)); an empty list turns output off from
that period on. `head_file` and `budget_file` are the names of the binary output files
(none written when empty). For a transport model ([`build_transport_model`](@ref)) give `concentration_file` instead of `head_file` and
records of `CONCENTRATION` instead of `HEAD`; `head_print_format` is then the format of the concentrations.

# Example
Save heads and budgets at every time step:
```jldoctest
julia> oc = build_oc(; head_file = "model.hds", budget_file = "model.cbc",
                     periods = [1 => ["SAVE HEAD ALL", "SAVE BUDGET ALL", "PRINT BUDGET LAST"]]);

julia> length(oc.periods.data[1])
3
```
"""
function build_oc(;
        head_file::AbstractString = "", budget_file::AbstractString = "", budgetcsv_file::AbstractString = "", concentration_file::AbstractString = "",
        head_print_format::Union{Nothing, PrintFormat} = nothing, periods = (), file::AbstractString = "",
    )
    isempty(head_file) || isempty(concentration_file) || _bad("build_oc", "give head_file (flow model) or concentration_file (transport model), not both")
    sp = _stress_periods(Vector{OcRecord}, periods, "build_oc", (_, r) -> _oc_records(r))
    return OcSpec(; head_file = String(isempty(head_file) ? concentration_file : head_file), budget_file = String(budget_file), budgetcsv_file = String(budgetcsv_file), head_print_format, periods = sp, file = String(file))
end

"""
    build_buy(species; denseref = 1000.0, formulation = :hh, density_file = "", file = "") -> BuySpec

Variable density (BUY6) for the keyword `buy` of [`build_model`](@ref). The density of the water in a cell is `denseref + Σ drhodc·(c − crhoref)`, with the
concentrations `c` of transport models in the same simulation. `species` are `transport model name => (; drhodc, crhoref = 0.0, auxname = "CONCENTRATION")`
pairs, or `name => drhodc`, one per species. `auxname` is the auxiliary variable of GHB6 and RIV6 packages that holds the concentration of the water that
enters there; an auxiliary variable `DENSITY` gives the density itself, and without either it is `denseref`.

`formulation`: `:hh` (all terms with the head in the matrix, which is then not symmetric) or `:hh_rhs` (HHFORMULATION_RHS: part of them on the right-hand
side). `density_file`: the binary output file of the densities, written in the steps in which the output control saves the heads.

# Example
Seawater with 35 g/L and 1025 kg/m³:
```jldoctest
julia> buy = build_buy(["trans" => 25 / 35]; density_file = "flow.density")
BuySpec("BUY", 1 species, denseref 1000.0, hh)
```
"""
function build_buy(species; denseref::Real = 1000.0, formulation::Symbol = :hh, density_file::AbstractString = "", file::AbstractString = "")
    ctx = "build_buy"
    _check_choice(ctx, "formulation", formulation, (:hh, :hh_rhs))
    sp = species isa Pair ? [species] : collect(species)
    isempty(sp) && _bad(ctx, "NRHOSPECIES must be greater than zero.")
    function values(name, x)
        v = x isa Real ? (; drhodc = x) : x
        haskey(v, :drhodc) || _bad(ctx, "species $name has no drhodc")
        extra = setdiff(keys(v), (:drhodc, :crhoref, :auxname))
        isempty(extra) || _bad(ctx, "species $name: unknown $(join(extra, ", ")) (expected drhodc, crhoref, auxname)")
        return Float64(v.drhodc), Float64(get(v, :crhoref, 0.0)), uppercase(String(get(v, :auxname, "CONCENTRATION")))
    end
    v = [values(String(k), x) for (k, x) in sp]
    model = [uppercase(String(first(p))) for p in sp]
    foreach(n -> _check_name(ctx, "transport model name", n, LENMODELNAME), model)
    foreach(x -> _check_name(ctx, "auxiliary variable name", x[3], LENAUXNAME), v)
    _check_finite([denseref; first.(v); getindex.(v, 2)], ctx, "denseref, drhodc or crhoref")
    denseref > 0 || _bad(ctx, "denseref must be greater than zero")
    return BuySpec(;
        denseref, formulation, density_file = String(density_file), drhodc = first.(v), crhoref = getindex.(v, 2), modelname = model, auxspeciesname = last.(v),
        file = String(file),
    )
end

# The records of the OC package of a model: `dependent` is `"HEAD"` or `"CONCENTRATION"`.
function _check_oc_records(ctx, oc, dependent)
    isnothing(oc) && return nothing
    for r in Iterators.flatten(oc.periods.data)
        r.rtype in (dependent, "BUDGET") || _bad(ctx, "OC record $(r.rtype): this model has $dependent and BUDGET")
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Stress packages
# ---------------------------------------------------------------------------------------

_dfn_list_name(kind::Symbol) = (kind in TRANSPORT_BOUNDARY_KINDS ? "gwt-" : "gwf-") * lowercase(String(kind))

# User nodes of a cell list: MF6 cellids (tuples `(k, i, j)`), array indices into the grid
# shape (`CartesianIndex(j, i, k)`, or `CartesianIndex(j, i)` with `layer`) or user nodes.
function _cell_nodes(cells, layer, g::GridDims, ctx)
    shape = reverse(Tuple(g.mshape))
    n = length(cells)
    layers = layer isa Integer ? fill(Int(layer), n) :
        (length(layer) == n ? Int.(layer) : _bad(ctx, "layer must be one integer or one per cell ($n)"))
    nodes = Vector{Int32}(undef, n)
    for (r, c) in enumerate(cells)
        if c isa Integer
            1 <= c <= prod(shape) || _bad(ctx, "record $r: user node $c is outside the grid (1..$(prod(shape)))")
            nodes[r] = c
        elseif c isa Tuple
            (length(c) == length(shape) && valid_cellid(g, c)) || _bad(ctx, "record $r: cellid $c is outside the grid $(Tuple(g.mshape))")
            nodes[r] = user_node(g, c)
        elseif c isa CartesianIndex
            ci = length(c) == length(shape) - 1 ? CartesianIndex(Tuple(c)..., layers[r]) : c
            (length(ci) == length(shape) && checkbounds(Bool, CartesianIndices(shape), ci)) ||
                _bad(ctx, "record $r: cell $ci is outside the grid $shape")
            nodes[r] = LinearIndices(shape)[ci]
        else
            _bad(ctx, "record $r: a cell must be a cellid tuple, a CartesianIndex or a user node, got $(typeof(c))")
        end
    end
    return nodes
end

function _record_matrix(x, n::Int, ncol::Int, ctx, name)
    (ncol == 0 || n == 0) && (isnothing(x) || isempty(x)) && return zeros(ncol, n)
    isnothing(x) && _bad(ctx, "$name not given ($ncol column(s) expected)")
    m = x isa AbstractVector && ncol == 1 ? reshape(x, :, 1) : x
    (m isa AbstractMatrix && size(m) == (n, ncol)) ||
        _bad(ctx, "$name has size $(size(x)); expected ($n, $ncol) (one row per record)")
    out = Matrix{Float64}(permutedims(m))
    return _check_finite(out, ctx, name)
end

# One period's list from `(; cells, values, aux, boundnames, layer)`.
function _period_list(rec, s::ListSchema, idom, ctx)
    rec isa PeriodList && return rec
    rec isa NamedTuple || _bad(ctx, "period data must be a NamedTuple (cells, values[, aux, boundnames, layer]) or a PeriodList")
    for k in keys(rec)
        k in (:cells, :values, :aux, :boundnames, :layer) || _bad(ctx, "unknown period field $k")
    end
    cells = rec.cells
    n = length(cells)
    n <= s.maxbound || _bad(ctx, "$n records exceed MAXBOUND = $(s.maxbound)")
    nodes = _cell_nodes(cells, get(rec, :layer, 1), s.grid, ctx)
    for (r, nd) in enumerate(nodes)
        idom[nd] > 0 || _bad(ctx, "record $r: cell $(cellid(s.grid, nd)) is outside the active grid domain (IDOMAIN <= 0)")
    end
    bound = _record_matrix(get(rec, :values, nothing), n, s.nbound_rows, ctx, "values")
    auxvar = _record_matrix(get(rec, :aux, nothing), n, length(s.auxnames), ctx, "aux")
    bn = get(rec, :boundnames, nothing)
    names = String[]
    if s.boundnames
        names = isnothing(bn) ? fill("", n) :
            (length(bn) == n ? [uppercase(String(b)) for b in bn] : _bad(ctx, "boundnames: $(length(bn)) names for $n records"))
        for b in names
            isempty(b) || _check_name(ctx, "boundname", b, LENBOUNDNAME)
        end
    else
        isnothing(bn) || _bad(ctx, "boundnames given without boundnames = true")
    end
    return PeriodList(nodes, bound, auxvar, names, TsRef[])
end

function _boundary_options(ctx, kind, auxnames, auxmultname)
    kind in (BOUNDARY_KINDS..., TRANSPORT_BOUNDARY_KINDS...) ||
        _bad(ctx, "unknown stress package kind $kind (expected one of $(join((BOUNDARY_KINDS..., TRANSPORT_BOUNDARY_KINDS...), ", ")))")
    aux = [uppercase(String(a)) for a in auxnames]
    for a in aux
        _check_name(ctx, "auxiliary name", a, LENAUXNAME)
    end
    allunique(aux) || _bad(ctx, "auxiliary names are not unique: $(join(aux, ", "))")
    mult = uppercase(String(auxmultname))
    col = isempty(mult) ? 0 : something(findfirst(==(mult), aux), 0)
    (!isempty(mult) && col == 0) && _bad(ctx, "auxmultname $mult is not an auxiliary variable ($(join(aux, ", ")))")
    return aux, mult, Int32(col)
end

"""
    build_boundary(kind, dis; periods, name = "", auxnames = String[], auxmultname = "",
                   auxdepthname = "", boundnames = false, maxbound = 0, nseg = 1,
                   surf_rate_specified = false, fixed_cell = false, print_input = false,
                   print_flows = false, save_flows = false, highest_saturated = false,
                   file = "") -> BoundarySpec{kind}

A list stress package (`kind` one of `BOUNDARY_KINDS`, or `:CNC` and `:SRC` of a transport model) on grid `dis`. `periods` are
`kper => (; cells, values, aux, boundnames, layer)` pairs, the records of each PERIOD
block (they apply until the next block; an empty `cells` list removes all stresses):

- `cells`: MF6 cellids `(k, i, j)`, array indices `CartesianIndex(j, i, k)` (the
  `(ncol, nrow, nlay)` shape), `CartesianIndex(j, i)` with `layer` (one integer or one per
  cell; default 1), or user node numbers. Cells must be active.
- `values`: `(nrecords, ncolumns)`, the double columns of the DFN record in order (CHD
  head; WEL q; RCH recharge; GHB bhead cond; RIV stage cond rbot; DRN elev cond; EVT
  surface rate depth, then `pxdp`, `petm` (`nseg - 1` each) and `petm0` with
  `surf_rate_specified`; CNC concentration; SRC mass rate); a vector when there is one column.
- `aux`: `(nrecords, length(auxnames))`; `boundnames`: one name per record (with
  `boundnames = true`).

`highest_saturated` (SRC) puts a source in the highest saturated cell at or below its cell.
`maxbound = 0` uses the largest number of records of a period. An empty `name` gets
MF6's default (`"WEL-1"`, ...) in [`build_model`](@ref).

Values are in the model's units: heads, stages and elevations in L, conductances in
L²/T, well rates in L³/T (negative for pumping), recharge and evapotranspiration rates in
L/T.

# Example
Two constant-head cells and a river cell in stress period 1, the river stage raised in
period 2:
```jldoctest; setup = :(dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = zeros(10, 5, 1) .- 10))
julia> chd = build_boundary(:CHD, dis; periods = [1 => (; cells = [(1, 1, 1), (1, 5, 10)], values = [0.0, -2.0])]);

julia> riv = build_boundary(:RIV, dis; name = "river",
                            periods = [1 => (; cells = [(1, 3, 5)], values = [-1.0 500.0 -3.0]),
                                       2 => (; cells = [(1, 3, 5)], values = [-0.5 500.0 -3.0])])
BoundarySpec{:RIV}("RIVER", list, periods [1, 2])
```
"""
function build_boundary(
        kind::Symbol, dis::AbstractDisSpec; periods, name::AbstractString = "", auxnames = String[],
        auxmultname::AbstractString = "", auxdepthname::AbstractString = "", boundnames::Bool = false,
        maxbound::Integer = 0, nseg::Integer = 1, surf_rate_specified::Bool = false, fixed_cell::Bool = false,
        print_input::Bool = false, print_flows::Bool = false, save_flows::Bool = false, highest_saturated::Bool = false,
        file::AbstractString = "",
    )
    ctx = "build_boundary($(repr(kind))$(isempty(name) ? "" : ", \"$name\""))"
    aux, mult, col = _boundary_options(ctx, kind, auxnames, auxmultname)
    depth = uppercase(String(auxdepthname))
    (!isempty(depth) && !(depth in aux)) && _bad(ctx, "auxdepthname $depth is not an auxiliary variable")
    (!isempty(depth) && kind !== :DRN) && _bad(ctx, "auxdepthname is a DRN option")
    nseg >= 1 || _bad(ctx, "nseg must be at least 1")
    (kind !== :EVT && (nseg != 1 || surf_rate_specified)) && _bad(ctx, "nseg and surf_rate_specified are EVT options")
    (fixed_cell && !(kind in (:RCH, :EVT))) && _bad(ctx, "fixed_cell is an RCH/EVT option")
    (highest_saturated && kind !== :SRC) && _bad(ctx, "highest_saturated is an SRC option")
    ps = periods isa AbstractDict ? collect(pairs(periods)) : collect(periods)
    nmax = maximum((length(last(p) isa PeriodList ? last(p).nodeu : last(p).cells) for p in ps); init = 0)
    mb = maxbound == 0 ? max(nmax, 1) : Int(maxbound)
    o = PackageOptions(; auxnames = aux, boundnames, surf_rate_specified, maxbound = mb, nseg = Int(nseg))
    g = grid_dims(dis)
    schema = list_schema(dfn_definition(_dfn_list_name(kind)), g, o)
    idom = idomain_user(dis)
    sp = _stress_periods(PeriodList, ps, ctx, (k, r) -> _period_list(r, schema, idom, "$ctx, period $k"))
    return BoundarySpec{kind}(;
        name = uppercase(String(name)), auxnames = aux, auxmultname = mult, auxmultcol = col, auxdepthname = depth,
        boundnames, fixed_cell, nseg = Int32(nseg), surf_rate_specified, maxbound = Int32(mb), print_input, print_flows,
        save_flows, highest_saturated, schema, periods = sp, file = String(file),
    )
end

# The PERIOD arrays of a READASARRAYS package (DFN `dfn`; `layername`: its layer array, or "") from `kper => (; name = array, ...)` pairs.
function _array_periods(ctx, dfn, layername, aux, dis, periods)
    g = grid_dims(dis)
    length(g.mshape) == 1 && _bad(ctx, "READASARRAYS input needs a DIS or DISV grid")
    nlay = g.mshape[1]
    ncpl = prod(g.mshape[2:end])
    pb = dfn_block(dfn_definition(dfn), "PERIOD")
    # read_array_periods: the state carried from block to block.
    layer = fill(Int32(1), ncpl)
    values = Dict{String, Vector{Float64}}(v.name => zeros(ncpl) for v in pb.variables if v.type === :double && v.name != "aux")
    auxvar = zeros(length(aux), ncpl)
    function period(k, arrays)
        pctx = "$ctx, period $k"
        arrays isa Union{NamedTuple, AbstractDict} || _bad(pctx, "period data must be a NamedTuple or a dict of arrays")
        values = copy(values)
        auxvar = copy(auxvar)
        given = String[]
        for (key, x) in pairs(arrays)
            kname = String(key)
            iaux = findfirst(==(uppercase(kname)), aux)
            if !isnothing(iaux)
                auxvar[iaux, :] .= _cpl_array(x, dis, pctx, kname)
                push!(given, aux[iaux])
            elseif !isempty(layername) && lowercase(kname) == layername
                layer = _cpl_array(x, dis, pctx, kname; int = true)
                for (j, l) in enumerate(layer)
                    1 <= l <= nlay || _bad(pctx, "$layername[$j] = $l is not a layer (1..$nlay)")
                end
                push!(given, layername)
            elseif haskey(values, lowercase(kname))
                values[lowercase(kname)] = _cpl_array(x, dis, pctx, kname)
                push!(given, lowercase(kname))
            else
                _bad(pctx, "\"$kname\" is not a PERIOD array ($(join(filter(!isempty, [layername; sort!(collect(keys(values)))]), ", "))) nor an auxiliary variable")
            end
        end
        allunique(given) || _bad(pctx, "an array is given twice")
        return ArrayPeriod(layer, values, auxvar, Dict{String, Symbol}(), given)
    end
    return periods isa StressPeriods ? StressPeriods(periods.iper, ArrayPeriod[period(k, x) for (k, x) in zip(periods.iper, periods.data)]) :
        _stress_periods(ArrayPeriod, periods, ctx, period)
end

"""
    build_array_boundary(kind, dis; periods, name = "", auxnames = String[],
                         auxmultname = "", fixed_cell = false, print_input = false,
                         print_flows = false, save_flows = false, file = "")
        -> BoundarySpec{kind}

A READASARRAYS stress package (RCHA: `kind = :RCH`; EVTA: `kind = :EVT`) on a DIS or
DISV grid. `periods` are `kper => (; name = array, ...)` pairs: the arrays given in
that PERIOD block (`recharge`, `irch`; `surface`, `rate`, `depth`, `ievt`; auxiliary
variables by name), each a scalar, `(ncol, nrow)` or a vector of `ncpl`. Arrays not
given keep their previous values (zero, layer 1 at first), as in MF6. Rates are in L/T
in the model's units.

# Example
Recharge on the top layer, a uniform rate in period 1 and a map in period 2:
```jldoctest; setup = :(dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = zeros(10, 5, 1) .- 10))
julia> rcha = build_array_boundary(:RCH, dis;
                                   periods = [1 => (; recharge = 1e-3), 2 => (; recharge = fill(2e-3, 10, 5))])
BoundarySpec{:RCH}("", arrays, periods [1, 2])
```
"""
function build_array_boundary(
        kind::Symbol, dis::AbstractDisSpec; periods, name::AbstractString = "", auxnames = String[],
        auxmultname::AbstractString = "", fixed_cell::Bool = false, print_input::Bool = false,
        print_flows::Bool = false, save_flows::Bool = false, file::AbstractString = "",
    )
    ctx = "build_array_boundary($(repr(kind))$(isempty(name) ? "" : ", \"$name\""))"
    kind in (:RCH, :EVT) || _bad(ctx, "READASARRAYS input exists for RCH and EVT only")
    aux, mult, col = _boundary_options(ctx, kind, auxnames, auxmultname)
    sp = _array_periods(ctx, _dfn_list_name(kind) * "a", kind === :RCH ? "irch" : "ievt", aux, dis, periods)
    return BoundarySpec{kind}(;
        name = uppercase(String(name)), readasarrays = true, auxnames = aux, auxmultname = mult, auxmultcol = col,
        fixed_cell, print_input, print_flows, save_flows, schema = nothing, periods = sp, file = String(file),
    )
end

# ---------------------------------------------------------------------------------------
# Model and simulation
# ---------------------------------------------------------------------------------------

_ftype(::DisSpec) = "DIS6"
_ftype(::DisvSpec) = "DISV6"
_ftype(::DisuSpec) = "DISU6"

_default_file(file, base, ext) = isempty(file) ? "$base.$ext" : file

function _check_model_arrays(ctx, dis, npf, ic, sto)
    n = nodes_user(dis)
    for (name, a) in (
            ("npf.icelltype", npf.icelltype), ("npf.k", npf.k), ("npf.k22", npf.k22), ("npf.k33", npf.k33),
            ("npf.angle1", npf.angle1), ("npf.angle2", npf.angle2), ("npf.angle3", npf.angle3), ("npf.wetdry", npf.wetdry),
            ("ic.strt", ic.strt), ("sto.iconvert", isnothing(sto) ? nothing : sto.iconvert),
            ("sto.ss", isnothing(sto) ? nothing : sto.ss), ("sto.sy", isnothing(sto) ? nothing : sto.sy),
        )
        isnothing(a) || length(a) == n || _bad(ctx, "$name has $(length(a)) values; the grid has $n cells")
    end
    return nothing
end

function _check_boundary_grid(ctx, b::BoundarySpec, dis)
    g = grid_dims(dis)
    idom = idomain_user(dis)
    if b.readasarrays
        ncpl = prod(g.mshape[2:end])
        for p in b.periods.data
            length(p.layer) == ncpl || _bad(ctx, "package $(b.name): $(length(p.layer)) cell columns; the grid has $ncpl")
        end
    else
        b.schema.grid.mshape == g.mshape || _bad(ctx, "package $(b.name) was built for grid $(b.schema.grid.mshape), not $(g.mshape)")
        for p in b.periods.data, nd in p.nodeu
            idom[nd] > 0 || _bad(ctx, "package $(b.name): cell $(cellid(g, nd)) is outside the active grid domain")
        end
    end
    return nothing
end

"""
    build_model(name; dis, npf, ic, sto = nothing, oc = nothing, boundaries = [],
                buy = nothing, list_file = "", print_input = false, print_flows = false,
                save_flows = false, newton = false, newton_under_relaxation = false,
                file = "") -> GwfSpec

A GWF model from package specs (`build_dis`, `build_npf`, `build_ic`, `build_sto`,
`build_oc`, `build_boundary`, `build_array_boundary`). `boundaries` are given in name-file
order; the spec holds them in MF6's order (WEL, DRN, RIV, GHB, RCH, EVT, CHD, then this
order). Unnamed stress packages get MF6's default names (`"CHD-1"`, ...). Files without a
name get `<name>.<ext>` (lower case; `<name>.<package name>` for stress packages), the
names [`write_simulation`](@ref) uses. Model names have at most 16 characters (MF6).
`buy` ([`build_buy`](@ref)) makes the density depend on concentrations.

# Example
```jldoctest; setup = :(dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = zeros(10, 5, 1) .- 10))
julia> chd = build_boundary(:CHD, dis; periods = [1 => (; cells = [(1, 1, 1), (1, 5, 10)], values = [0.0, -2.0])]);

julia> wel = build_boundary(:WEL, dis; periods = [1 => (; cells = [(1, 3, 5)], values = [-100.0])]);

julia> gwf = build_model("flow"; dis, npf = build_npf(dis; k = 10.0), ic = build_ic(dis; strt = 0.0),
                         boundaries = [chd, wel])
GwfSpec("FLOW", DisSpec, boundaries: WEL-1, CHD-1)
```
"""
function build_model(
        name::AbstractString; dis::AbstractDisSpec, npf::NpfSpec, ic::IcSpec, sto::Union{Nothing, StoSpec} = nothing,
        oc::Union{Nothing, OcSpec} = nothing, boundaries = BoundarySpec[], buy::Union{Nothing, BuySpec} = nothing, list_file::AbstractString = "",
        print_input::Bool = false, print_flows::Bool = false, save_flows::Bool = false, newton::Bool = false,
        newton_under_relaxation::Bool = false, file::AbstractString = "",
    )
    mname = uppercase(String(name))
    ctx = "build_model(\"$mname\")"
    _check_name(ctx, "model name", mname, LENMODELNAME)
    _check_model_arrays(ctx, dis, npf, ic, sto)
    base = lowercase(mname)
    dis = _with(dis; file = _default_file(dis.file, base, "dis"))
    npf = _with(npf; file = _default_file(npf.file, base, "npf"))
    ic = _with(ic; file = _default_file(ic.file, base, "ic"))
    isnothing(sto) || (sto = _with(sto; file = _default_file(sto.file, base, "sto")))
    isnothing(oc) || (oc = _with(oc; file = _default_file(oc.file, base, "oc")))
    entries = PackageEntry[PackageEntry(_ftype(dis), dis.file, "DIS"), PackageEntry("NPF6", npf.file, "NPF"), PackageEntry("IC6", ic.file, "IC")]
    isnothing(sto) || push!(entries, PackageEntry("STO6", sto.file, "STO"))
    isnothing(buy) || (buy = _with(buy; file = _default_file(buy.file, base, "buy")); push!(entries, PackageEntry("BUY6", buy.file, buy.name)))
    counts = Dict{Symbol, Int}()
    named = BoundarySpec[]
    for b in boundaries
        b isa BoundarySpec || _bad(ctx, "boundaries must be BoundarySpecs (build_boundary), got $(typeof(b))")
        kind = boundary_kind(b)
        kind in BOUNDARY_KINDS || _bad(ctx, "$kind is a package of a transport model (build_transport_model)")
        counts[kind] = get(counts, kind, 0) + 1
        bname = isempty(b.name) ? "$kind-$(counts[kind])" : uppercase(b.name)
        _check_name(ctx, "package name", bname, LENPACKAGENAME)
        any(c -> c.name == bname, named) && _bad(ctx, "package name $bname is used twice")
        _check_boundary_grid(ctx, b, dis)
        b = _with(b; name = bname, file = _default_file(b.file, base, lowercase(bname)))
        push!(named, b)
        push!(entries, PackageEntry("$(kind)6", b.file, bname))
    end
    isnothing(oc) || push!(entries, PackageEntry("OC6", oc.file, "OC"))
    _check_oc_records(ctx, oc, "HEAD")
    allunique(e.file for e in entries) || _bad(ctx, "two packages share a file name: $(join((e.file for e in entries), ", "))")
    order = Symbol.(rstrip.(_GWF_MULTI_FTYPES, '6'))
    sorted = BoundarySpec[b for k in order for b in named if boundary_kind(b) === k]
    return GwfSpec(;
        name = mname, list_file = String(list_file), print_input, print_flows, save_flows, newton, newton_under_relaxation,
        packages = entries, dis, npf, ic, sto, oc, boundaries = sorted, buy, file = _default_file(String(file), base, "nam"),
    )
end

"""
    build_tdis(; perlen, nstp = 1, tsmult = 1.0, time_units = :undefined,
               start_date_time = "", file = "") -> TdisSpec

Time discretization: `perlen` (the length of each stress period, in `time_units`, e.g.
`:days`); `nstp` (time steps per period) and `tsmult` (the ratio of successive step
lengths) a scalar (every period) or one value per period. Checked as MF6's
`check_tdis_timing`.

# Example
A steady-state period of one day, then ten periods of 30 days with 5 steps each:
```jldoctest
julia> tdis = build_tdis(; perlen = [1.0; fill(30.0, 10)], nstp = [1; fill(5, 10)], time_units = :days);

julia> sum(tdis.nstp)
51
```
"""
function build_tdis(; perlen, nstp = 1, tsmult = 1.0, time_units::Symbol = :undefined, start_date_time::AbstractString = "", file::AbstractString = "")
    ctx = "build_tdis"
    p = perlen isa Real ? [Float64(perlen)] : Float64.(collect(perlen))
    isempty(p) && _bad(ctx, "no stress periods")
    n = length(p)
    per(x, name) = x isa Real ? fill(x, n) : (length(x) == n ? collect(x) : _bad(ctx, "$name must be a scalar or $n values"))
    ns = Int32[_to_int32(x, ctx, "nstp") for x in per(nstp, "nstp")]
    tm = Float64.(per(tsmult, "tsmult"))
    _check_finite(p, ctx, "perlen")
    _check_finite(tm, ctx, "tsmult")
    _check_choice(ctx, "time_units", time_units, _TIME_UNIT_SYMBOLS)
    _check_tdis_timing(ctx, p, ns, tm)
    return TdisSpec(; perlen = p, nstp = ns, tsmult = tm, time_units, start_date_time = String(start_date_time), file = String(file))
end

# ImsSpec fields that are not IMS keywords, and the keyword of the others.
const _IMS_NOT_KEYWORDS = (:models, :given, :file, :csv_replaced)
_ims_keyword(f::Symbol) = f === :rclose_option ? "INNER_RCLOSE" : uppercase(String(f))

const _IMS_CHOICES = Dict(
    :print_option => (:none, :summary, :all), :complexity => (:simple, :moderate, :complex),
    :no_ptc => (:none, :all, :first), :under_relaxation => (:none, :simple, :cooley, :dbd),
    :rclose_option => (:infinity_norm, :strict, :l2norm, :relative, :l2norm_relative),
    :linear_acceleration => (:cg, :bicgstab), :scaling_method => (:none, :diagonal, :l2norm),
    :reordering_method => (:none, :rcm, :md),
)

"""
    build_ims(; complexity = nothing, models = String[], file = "", settings...) -> ImsSpec

An IMS solution: MF6's defaults of `complexity` (`:simple` when not given) with the
`ImsSpec` fields in `settings` (`outer_dvclose = 1e-6`, `linear_acceleration =
:bicgstab`, ...). `given` lists the keywords passed (COMPLEXITY included when given), in
the order `write_simulation` writes them. `models` is filled in by
[`build_simulation`](@ref) when empty. Closures are in the model's units (head change in
L for the `dvclose` settings).

The linear-solver preconditioner of IMS (ILU0, MILU0, ILUT) is not used: ModflowGPU
replaces it by its own (the `preconditioner` keyword of [`run_simulation`](@ref)).

# Example
```jldoctest
julia> ims = build_ims(; complexity = :moderate, outer_dvclose = 1e-4, linear_acceleration = :bicgstab);

julia> ims.given
3-element Vector{String}:
 "COMPLEXITY"
 "OUTER_DVCLOSE"
 "LINEAR_ACCELERATION"
```
"""
function build_ims(; complexity::Union{Nothing, Symbol} = nothing, models = String[], file::AbstractString = "", settings...)
    ctx = "build_ims"
    passed = Set{Symbol}(keys(settings))
    isnothing(complexity) || push!(passed, :complexity)
    for k in keys(settings)
        (k in fieldnames(ImsSpec) && !(k in _IMS_NOT_KEYWORDS)) || _bad(ctx, "unknown IMS setting $k")
    end
    cx = something(complexity, :simple)
    _check_choice(ctx, "complexity", cx, _IMS_CHOICES[:complexity])
    d = ims_defaults(cx)
    vals = Dict{Symbol, Any}(f => getfield(d, f) for f in fieldnames(ImsSpec))
    merge!(vals, Dict(settings))
    for (k, choices) in _IMS_CHOICES
        _check_choice(ctx, String(k), vals[k], choices)
    end
    vals[:under_relaxation_theta] = max(vals[:under_relaxation_theta], 1.0e-3)  # sln_read_options
    vals[:outer_maximum] > 0 || _bad(ctx, "outer_maximum must be > 0")
    (vals[:under_relaxation] === :simple && vals[:under_relaxation_gamma] == 0) && _bad(ctx, "under_relaxation_gamma must be > 0 with SIMPLE under-relaxation")
    given = String[]
    for f in fieldnames(ImsSpec)
        f in passed || continue
        kw = _ims_keyword(f)
        kw in given || push!(given, kw)
    end
    vals[:given] = given
    vals[:models] = [uppercase(String(m)) for m in models]
    vals[:file] = String(file)
    return ImsSpec(; vals...)
end

"""
    build_exchange(m1, m2; cells1, cells2, ihc, cl1, cl2, hwva, aux = (;), boundnames = nothing,
                   print_input = false, print_flows = false, save_flows = false,
                   cell_averaging = :harmonic, variablecv = false, dewatered = false,
                   newton = false, xt3d = false, file = "") -> ExchangeSpec

A GWF6-GWF6 exchange (T6.9) between the models `m1` and `m2` (`build_model`; the same
model for a periodic exchange): connection `i` joins cell `cells1[i]` of `m1` and
`cells2[i]` of `m2` (MF6 cellids, `CartesianIndex`es or user nodes, as for
`build_boundary`), with `ihc` (0 vertical, 1 horizontal, 2 vertically staggered), the
distances `cl1`, `cl2` from each cell centre to the shared face and `hwva` (face width or,
vertical, area); scalars apply to every connection. `aux` gives auxiliary variables by
name (e.g. `(; ANGLDEGX = ..., CDIST = ...)`, which XT3D and SAVE_SPECIFIC_DISCHARGE
need), `boundnames` a name per connection. Both cells must be active. The file is
`<model1>_<model2>.gwfgwf` unless `file` is given. Pass the exchanges to
[`build_simulation`](@ref).
"""
function build_exchange(
        m1::GwfSpec, m2::GwfSpec; cells1, cells2, ihc, cl1, cl2, hwva, aux = (;), boundnames = nothing,
        print_input::Bool = false, print_flows::Bool = false, save_flows::Bool = false, cell_averaging::Symbol = :harmonic,
        variablecv::Bool = false, dewatered::Bool = false, newton::Bool = false, xt3d::Bool = false,
        file::AbstractString = "",
    )
    ctx = "build_exchange $(m1.name)-$(m2.name)"
    _check_choice(ctx, "cell_averaging", cell_averaging, (:harmonic, :logarithmic, :amt_lmk, :amt_hmk))
    n1 = _cell_nodes(cells1, 1, grid_dims(m1.dis), ctx)
    n2 = _cell_nodes(cells2, 1, grid_dims(m2.dis), ctx)
    n = length(n1)
    length(n2) == n || _bad(ctx, "cells1 and cells2 have $(n) and $(length(n2)) cells")
    for (m, nodes) in ((m1, n1), (m2, n2))
        idom = idomain_user(m.dis)
        for (r, nd) in enumerate(nodes)
            idom[nd] > 0 || _bad(ctx, "connection $r: cell $(cellid(grid_dims(m.dis), nd)) of model $(m.name) is not active")
        end
    end
    vec_of(x, name) = (x isa Number ? fill(x, n) : (length(x) == n ? collect(x) : _bad(ctx, "$name: $(length(x)) values for $n connections")))
    ihcv = Int32.(vec_of(ihc, "ihc"))
    all(in((0, 1, 2)), ihcv) || _bad(ctx, "ihc must be 0, 1 or 2")
    c1, c2, hw = (Float64.(vec_of(x, name)) for (x, name) in ((cl1, "cl1"), (cl2, "cl2"), (hwva, "hwva")))
    foreach(((x, name),) -> _check_finite(x, ctx, name), ((c1, "cl1"), (c2, "cl2"), (hw, "hwva")))
    auxnames = String[uppercase(String(k)) for k in keys(aux)]
    auxvar = zeros(length(auxnames), n)
    for (i, k) in enumerate(keys(aux))
        auxvar[i, :] .= Float64.(vec_of(aux[k], String(k)))
    end
    bn = isnothing(boundnames) ? String[] : String[uppercase(String(b)) for b in vec_of(boundnames, "boundnames")]
    data = ExchangeData(n1, n2, ihcv, c1, c2, hw, auxvar, auxnames, bn)
    f = isempty(file) ? lowercase("$(m1.name)_$(m2.name).gwfgwf") : String(file)
    return ExchangeSpec(;
        model1 = m1.name, model2 = m2.name, auxnames, boundnames = !isnothing(boundnames), print_input, print_flows,
        save_flows, cell_averaging, variablecv, dewatered, newton, xt3d, data, file = f,
    )
end

"""
    build_simulation(models; tdis, ims = build_ims(), transport_ims = nothing, mxiter = 1, simdir = "",
                     continue_on_nonconvergence = false, nocheck = false,
                     memory_print_option = "", profile_option = "", maxerrors = 0,
                     print_input = false, exchanges = ExchangeSpec[]) -> SimulationSpec

A simulation of one or more models ([`build_model`](@ref), [`build_transport_model`](@ref)), connected by the
`exchanges` ([`build_exchange`](@ref)), in one solution group. The flow models are solved by the IMS solution `ims` and the transport models after them by
`transport_ims` (by default `build_ims(; linear_acceleration = :bicgstab)`: with advection the matrix is not symmetric).
For other solutions give `ims` a list of `build_ims(; models = [...], ...)` in the order in which they are solved.

An IMS solution without `models` gets those names. TDIS
and IMS files without a name get `<first model>.tdis` / `.ims`. Period data must not
refer to stress periods after the last one. List a flow model before its transport model, as MODFLOW 6 needs for the auxiliary variables of SSM.

The result can be run directly ([`run_simulation`](@ref), with `outdir` for the output
files) or written as MF6 input ([`write_simulation`](@ref)).

# Example
A one-layer model with two constant heads and a well, in steady state:
```jldoctest
julia> dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = fill(-10.0, 10, 5, 1));

julia> chd = build_boundary(:CHD, dis; periods = [1 => (; cells = [(1, 1, 1), (1, 5, 10)], values = [0.0, -2.0])]);

julia> wel = build_boundary(:WEL, dis; periods = [1 => (; cells = [(1, 3, 5)], values = [-100.0])]);

julia> oc = build_oc(; head_file = "flow.hds", budget_file = "flow.cbc",
                     periods = [1 => ["SAVE HEAD ALL", "SAVE BUDGET ALL"]]);

julia> gwf = build_model("flow"; dis, npf = build_npf(dis; k = 10.0), ic = build_ic(dis; strt = 0.0),
                         oc, boundaries = [chd, wel]);

julia> sim = build_simulation(gwf; tdis = build_tdis(; perlen = 1.0))
SimulationSpec(1 model(s): FLOW; 1 period(s); 0 exchange(s))
```
Transport with these flows; the well and the constant heads have concentration 0:
```jldoctest; setup = :(dis = build_dis(; delr = 100.0, delc = 100.0, top = 0.0, botm = fill(-10.0, 10, 5, 1)); chd = build_boundary(:CHD, dis; periods = [1 => (; cells = [(1, 1, 1), (1, 5, 10)], values = [0.0, -2.0])]); gwf = build_model("flow"; dis, npf = build_npf(dis; k = 10.0), ic = build_ic(dis; strt = 0.0), boundaries = [chd]))
julia> gwt = build_transport_model("trans"; dis, mst = build_mst(dis; porosity = 0.2), ic = build_ic(dis; strt = 1.0),
                                   adv = build_adv(), ssm = build_ssm(),
                                   oc = build_oc(; concentration_file = "trans.ucn", periods = [1 => ["SAVE CONCENTRATION ALL"]]));

julia> sim = build_simulation([gwf, gwt]; tdis = build_tdis(; perlen = 100.0, nstp = 10), exchanges = [build_exchange(gwf, gwt)])
SimulationSpec(2 model(s): FLOW, TRANS; 1 period(s); 1 exchange(s))
```
"""
function build_simulation(
        models; tdis::TdisSpec, ims = nothing, transport_ims::Union{Nothing, ImsSpec} = nothing, mxiter::Integer = 1, simdir::AbstractString = "",
        continue_on_nonconvergence::Bool = false, nocheck::Bool = false, memory_print_option::AbstractString = "",
        profile_option::AbstractString = "", maxerrors::Integer = 0, print_input::Bool = false,
        exchanges = [],
    )
    ctx = "build_simulation"
    ms = models isa Union{GwfSpec, AbstractTransportSpec} ? Any[models] : Any[m for m in models]
    isempty(ms) && _bad(ctx, "no models")
    all(m -> m isa Union{GwfSpec, AbstractTransportSpec}, ms) || _bad(ctx, "models must come from build_model or build_transport_model")
    flow, transport = GwfSpec[m for m in ms if m isa GwfSpec], AbstractTransportSpec[m for m in ms if m isa AbstractTransportSpec]
    names = [m.name for m in ms]
    allunique(names) || _bad(ctx, "model names are not unique: $(join(names, ", "))")
    files = [m.file for m in ms]
    allunique(files) || _bad(ctx, "model name files are not unique: $(join(files, ", "))")
    np = nper(tdis)
    for m in ms
        sps = Any[("OC", m.oc)]
        m isa GwfSpec && push!(sps, ("STO", m.sto))
        m isa GwfSpec || isnothing(m.ssm) || append!(sps, (("SPC of $(x.package)", x.spc) for x in m.ssm.sources))
        append!(sps, ((b.name, b) for b in m.boundaries))
        for (pname, p) in sps
            isnothing(p) && continue
            isempty(p.periods.iper) || last(p.periods.iper) <= np ||
                _bad(ctx, "model $(m.name), package $pname: PERIOD $(last(p.periods.iper)) after the last stress period ($np)")
        end
    end
    base = lowercase(ms[1].name)
    solutions = _build_solutions(ctx, ims, transport_ims, [m.name for m in flow], [m.name for m in transport])
    tdis = _with(tdis; file = _default_file(tdis.file, base, "tdis"))
    mxiter >= 1 || _bad(ctx, "mxiter must be at least 1")
    all(e -> e isa Union{ExchangeSpec, FlowTransportExchangeSpec, TransportExchangeSpec}, exchanges) || _bad(ctx, "exchanges must come from build_exchange")
    exs, flow_transport, transport_exchanges = _check_transport(ctx, ms, transport, exchanges, solutions, np)
    for m in flow, t in (isnothing(m.buy) ? String[] : m.buy.modelname)
        any(x -> x.flow == m.name && x.transport == t, flow_transport) ||
            _bad(ctx, "BUY6 of model $(m.name) needs the concentrations of $t: add that transport model and build_exchange(<flow model>, <transport model>)")
    end
    for e in exs
        (e.model1 in names && e.model2 in names) || _bad(ctx, "exchange $(e.file): models $(e.model1) and $(e.model2) are not both in the simulation")
    end
    allunique([[e.file for e in exs]; [e.file for e in transport_exchanges]]) || _bad(ctx, "exchange files are not unique")
    return SimulationSpec(;
        simdir = String(simdir), continue_on_nonconvergence, nocheck, memory_print_option = String(memory_print_option),
        profile_option = String(profile_option), maxerrors = Int32(maxerrors), print_input, tdis, models = flow,
        exchanges = exs, solution_groups = [SolutionGroupSpec(; mxiter = Int32(mxiter), solutions)],
        transport, flow_transport, transport_exchanges, model_names = isempty(transport) ? String[] : names,
    )
end

# The IMS solutions of `build_simulation`, with the names of their models and files.
function _build_solutions(ctx, ims, transport_ims, flow, transport)
    sols = if ims isa Union{Nothing, ImsSpec}
        a = ImsSpec[]
        isempty(flow) || push!(a, _solution_models(something(ims, build_ims()), flow))
        # Without flow models `ims` is that of the transport models.
        t = something(transport_ims, isempty(flow) ? ims : nothing, build_ims(; linear_acceleration = :bicgstab))
        isempty(transport) || push!(a, _solution_models(t, transport))
        a
    else
        isnothing(transport_ims) || _bad(ctx, "transport_ims goes with a single `ims`, not with a list of solutions")
        ImsSpec[x for x in ims]
    end
    names, given = sort([flow; transport]), sort(reduce(vcat, (x.models for x in sols); init = String[]))
    given == names || _bad(ctx, "the models of the IMS solution(s) ($(join(given, ", "))) are not the simulation's ($(join(names, ", ")))")
    any(x -> isempty(x.models), sols) && _bad(ctx, "an IMS solution has no models")
    sols = ImsSpec[_with(x; file = _default_file(x.file, lowercase(first(x.models)), "ims")) for x in sols]
    allunique(x.file for x in sols) || _bad(ctx, "IMS files are not unique: $(join((x.file for x in sols), ", "))")
    return sols
end
_solution_models(ims, names) = isempty(ims.models) ? _with(ims; models = names) : ims

# ---------------------------------------------------------------------------------------
# Structural equality
# ---------------------------------------------------------------------------------------

"""
    spec_difference(a, b; ignore = ()) -> Union{Nothing, String}

The first difference between two specs (or any values made of structs, arrays, dicts,
tuples, strings and numbers), as a field path and the two values, or `nothing` when they
are identical: the same types, the same array shapes and order, and floating-point values
with the same bit pattern (`-0.0` differs from `0.0`; NaN equals NaN only bitwise).
Fields named in `ignore` (e.g. `(:simdir,)`) are skipped at any depth.
"""
spec_difference(a, b; ignore = ()) = _spec_diff(a, b, "spec", Tuple(ignore))

"""
    spec_identical(a, b; ignore = ()) -> Bool

Whether `spec_difference(a, b; ignore)` finds no difference.
"""
spec_identical(a, b; ignore = ()) = isnothing(spec_difference(a, b; ignore))

_short(x) = (s = repr(x); length(s) > 80 ? s[1:77] * "..." : s)

function _spec_diff(a, b, path, ignore)
    typeof(a) === typeof(b) || return "$path: type $(typeof(a)) vs $(typeof(b))"
    if a isa AbstractFloat
        return reinterpret(Unsigned, a) == reinterpret(Unsigned, b) ? nothing : "$path: $(repr(a)) vs $(repr(b)) (bits differ)"
    elseif a isa Union{Number, Symbol, Nothing, AbstractString, Char}
        return isequal(a, b) ? nothing : "$path: $(_short(a)) vs $(_short(b))"
    elseif a isa AbstractArray
        size(a) == size(b) || return "$path: size $(size(a)) vs $(size(b))"
        if isbitstype(eltype(a)) && eltype(a) <: Number  # fast path: no path string per element
            for i in eachindex(a, b)
                x, y = a[i], b[i]
                (x isa AbstractFloat ? reinterpret(Unsigned, x) == reinterpret(Unsigned, y) : isequal(x, y)) ||
                    return _spec_diff(x, y, "$path[$i]", ignore)
            end
            return nothing
        end
        for i in eachindex(a, b)
            d = _spec_diff(a[i], b[i], "$path[$i]", ignore)
            isnothing(d) || return d
        end
        return nothing
    elseif a isa AbstractDict
        ka, kb = sort!(collect(keys(a))), sort!(collect(keys(b)))
        ka == kb || return "$path: keys $(_short(ka)) vs $(_short(kb))"
        for k in ka
            d = _spec_diff(a[k], b[k], "$path[$(repr(k))]", ignore)
            isnothing(d) || return d
        end
        return nothing
    elseif a isa Tuple
        for i in eachindex(a)
            d = _spec_diff(a[i], b[i], "$path[$i]", ignore)
            isnothing(d) || return d
        end
        return nothing
    elseif isstructtype(typeof(a))
        for f in fieldnames(typeof(a))
            f in ignore && continue
            d = _spec_diff(getfield(a, f), getfield(b, f), "$path.$f", ignore)
            isnothing(d) || return d
        end
        return nothing
    end
    return a === b ? nothing : "$path: $(_short(a)) vs $(_short(b))"
end
