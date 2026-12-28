# Output control and the output of a model run (gwf-oc.f90, OutputControl.f90,
# PrintSaveManager.f90, TimeStepSelect.f90; gwf.f90 `gwf_ot`): heads (HDS), cell-by-cell
# flows (CBC) and a short listing file with the budget tables. Host only: the heads are
# absolute Float64 values `r + h'` (PLAN.md section 3.7, rule 1).

"""
    oc_selected(oc, action, rtype, step::TimeStep) -> Bool

Whether output control `oc` (`OcSpec` or `nothing`) selects `action` (`:save`, `:print`)
of `rtype` (`"HEAD"`, `"BUDGET"`) in time step `step` (`oc_save`/`oc_print`,
`TimeStepSelect` `is_selected`): the records of the last PERIOD block at or before the
step's period (none before the first block; an empty block selects nothing), with
ALL, FIRST (`kstp == 1`), LAST (end of period), FREQUENCY n (`kstp mod n == 0`) or STEPS.
"""
function oc_selected(oc::Union{Nothing, OcSpec}, action::Symbol, rtype::AbstractString, step::TimeStep)
    isnothing(oc) && return false
    ib = period_block(oc.periods, step.kper)
    ib == 0 && return false
    for rec in oc.periods.data[ib]
        (rec.action === action && rec.rtype == rtype) || continue
        _step_selected(rec, step) && return true
    end
    return false
end

function _step_selected(rec::OcRecord, step::TimeStep)
    s = rec.setting
    s === :all && return true
    s === :first && return step.kstp == 1
    s === :last && return step.endofperiod
    s === :frequency && return !isempty(rec.steps) && rec.steps[1] > 0 && mod(step.kstp, rec.steps[1]) == 0
    s === :steps && return step.kstp in rec.steps
    return false
end

"""
    ModelOutput

The open output files of a model run: `head` and `budget` (`IO` or `nothing` when OC
names no file), `listing` (`IO`), the `layout` (`OutputLayout`), the paths and `obs`, the
observation files (`ObservationOutput`, T6.7; `nothing` without OBS6 input). T6.9: the
binary grid file is written when the output is opened (`dis_ar` → `write_grb`, unless
NOGRB; `grb_path`, `""` without one). T6.10: `spdis`, the device geometry of DATA-SPDIS
(`SpdisDevice`, built at the first write; `nothing` before or on the host path). T9.8: `sorbate`, the file of MST6 SORBATE, or `nothing`.
T9.14: `density`, the file of BUY6 DENSITY, or `nothing`.
T9.9: `immobile`, per IST6 package its files `cim` and `sorbate` (or `nothing`).

    ModelOutput(m, simdir, outdir)
`m`: a `GwfModel`, a `ModelView` (T6.6: one per model of a multi-model solution) or a
`TransportModel` (T9.3: `head` is the concentration file; no grid file).
"""
struct ModelOutput
    head::Union{Nothing, IO}
    budget::Union{Nothing, IO}
    listing::IO
    layout::OutputLayout
    head_path::String
    budget_path::String
    listing_path::String
    obs::Union{Nothing, ObservationOutput}
    grb_path::String
    spdis::Base.RefValue{Any}
    sorbate::Union{Nothing, IO}
    immobile::Vector{NamedTuple{(:cim, :sorbate), NTuple{2, Union{Nothing, IO}}}}
    density::Union{Nothing, IO}
end

# The input file `file` of a spec (relative to `simdir`), for errors; `nothing` when the
# spec has none (built in code).
_input_name(simdir, file) = isempty(file) ? nothing : joinpath(simdir, file)

# The path of output file `name` (as named in the input) under `outdir`. T6.22: MF6 opens
# it in the simulation directory with `openfile` (status REPLACE), which fails when its
# directory does not exist there, when it is a directory, or when it may not be written
# (`_check_fileout`, `check_openfile`: MF6's message). A directory that exists in the
# simulation directory is made under `outdir` (any directory for a spec built in code,
# `simdir` empty). `binary`: UNFORMATTED STREAM; `at`: the input file that names it.
function _output_path(simdir, outdir, name; binary::Bool = false, at = nothing)
    isempty(simdir) || _check_fileout(simdir, name; binary, at)
    rel = isabspath(name) ? relpath(name, simdir) : name
    p = joinpath(outdir, rel)
    mkpath(dirname(p))
    check_openfile(p, name; status = "REPLACE", binary, at)
    return p
end

function ModelOutput(m, simdir::AbstractString, outdir::AbstractString)
    spec = _vspec(m)
    oc = spec.oc
    ocfile = isnothing(oc) ? nothing : _input_name(simdir, oc.file)
    hp = (isnothing(oc) || isempty(oc.head_file)) ? "" : _output_path(simdir, outdir, oc.head_file; binary = true, at = ocfile)
    bp = (isnothing(oc) || isempty(oc.budget_file)) ? "" : _output_path(simdir, outdir, oc.budget_file; binary = true, at = ocfile)
    lname = isempty(spec.list_file) ? splitext(basename(spec.file))[1] * ".lst" : spec.list_file
    lp = _output_path(simdir, outdir, lname; at = _input_name(simdir, spec.file))
    # T6.9: DATA-SPDIS (`calc_spdis` needs ANGLDEGX and, on DISU, the vertices).
    flow = spec isa GwfSpec
    flow && spec.npf.save_specific_discharge && check_spdis(spec.dis, _vconn(m), spec.npf.file)
    # T6.7: the observations first (input errors before any file is opened).
    obs = ObservationOutput(m, simdir, outdir)
    # T6.9: the binary grid file (DiscretizationBase.f90 `dis_ar`: GRB6 FILEOUT, else the
    # DIS input file name + ".grb").
    gp = ""
    sp = flow || isempty(spec.mst.sorbate_file) ? "" : _output_path(simdir, outdir, spec.mst.sorbate_file; binary = true, at = _input_name(simdir, spec.mst.file))
    ists = flow ? IstSpec[] : spec.ist
    ist_path(i, name) = isempty(name) ? "" : _output_path(simdir, outdir, name; binary = true, at = _input_name(simdir, i.file))
    ist_paths = [(ist_path(i, i.cim_file), ist_path(i, i.sorbate_file), ist_path(i, i.budget_file)) for i in ists]
    dp = flow && !isnothing(spec.buy) && !isempty(spec.buy.density_file) ?
        _output_path(simdir, outdir, spec.buy.density_file; binary = true, at = _input_name(simdir, spec.buy.file)) : ""
    head = budget = sorbate = density = nothing
    immobile = NamedTuple{(:cim, :sorbate), NTuple{2, Union{Nothing, IO}}}[]
    try  # T6.10: on an error, close what is open
        if flow && !spec.dis.nogrb
            dis = spec.dis
            ext = dis isa DisSpec ? "dis" : dis isa DisvSpec ? "disv" : "disu"
            name = !isempty(dis.grb_file) ? dis.grb_file : isempty(dis.file) ? lowercase(spec.name) * ".$ext.grb" : dis.file * ".grb"
            gp = _output_path(simdir, outdir, name; binary = true, at = _input_name(simdir, dis.file))
            write_grb(gp, grb_file(dis, _vconn(m), _mf6_icelltype(spec.npf)))
        end
        head = isempty(hp) ? nothing : open(hp, "w")
        budget = isempty(bp) ? nothing : open(bp, "w")
        sorbate = isempty(sp) ? nothing : open(sp, "w")
        density = isempty(dp) ? nothing : open(dp, "w")
        for (cim, srb, bud) in ist_paths
            isempty(bud) || close(open(bud, "w"))  # MF6 opens the file of BUDGET FILEOUT and writes nothing to it
            push!(immobile, (; cim = nothing, sorbate = nothing))
            isempty(cim) || (immobile[end] = (; cim = open(cim, "w"), sorbate = nothing))
            isempty(srb) || (immobile[end] = (; immobile[end].cim, sorbate = open(srb, "w")))
        end
        listing = open(lp, "w")
        return ModelOutput(head, budget, listing, OutputLayout(spec.dis), hp, bp, lp, obs, gp, Ref{Any}(nothing), sorbate, immobile, density)
    catch
        isnothing(obs) || close(obs)
        isnothing(head) || close(head)
        isnothing(budget) || close(budget)
        isnothing(sorbate) || close(sorbate)
        isnothing(density) || close(density)
        foreach(io -> isnothing(io) || close(io), Iterators.flatten(immobile))
        rethrow()
    end
end

"""
    write_array_exports(sim::SimulationSpec, outdir)

The files of EXPORT_ARRAY_ASCII (IdmLogger.f90 `idm_export_*`; T9.3): `<model>-<package>.<array>.txt`,
or per layer `....l<k>.txt`, one line per row, integers as `I0`, reals as `G0.10`.
"""
function write_array_exports(sim::SimulationSpec, outdir::AbstractString)
    text(x::Integer) = string(x)
    text(x::Float64) = x == 0 ? ".000000000" : obs_format(x, 10)
    for e in sim.array_exports
        len = length(e.values) ÷ max(e.layers, 1)
        for k in 1:max(e.layers, 1)
            open(_output_path(sim.simdir, outdir, e.layers == 0 ? "$(e.name).txt" : "$(e.name).l$k.txt"), "w") do io
                for i in ((k - 1) * len + 1):e.ncol:(k * len)
                    foreach(j -> print(io, text(e.values[j]), " "), i:(i + e.ncol - 1))
                    println(io)
                end
            end
        end
    end
    return nothing
end

function Base.close(o::ModelOutput)
    isnothing(o.head) || close(o.head)
    isnothing(o.budget) || close(o.budget)
    isnothing(o.sorbate) || close(o.sorbate)
    isnothing(o.density) || close(o.density)
    foreach(io -> isnothing(io) || close(io), Iterators.flatten(o.immobile))
    close(o.listing)
    isnothing(o.obs) || close(o.obs)
    return nothing
end

"""
    write_heads(o::ModelOutput, m::GwfModel, step, heads)

Append the absolute heads `heads` (Float64, per reduced node; T9.3: or the concentrations) to the head file
(`gwf_ot_dv`, `record_array`): HNOFLO in user nodes outside the reduced grid.
"""
function write_heads(o::ModelOutput, m, step::TimeStep, heads::Vector{Float64})
    isnothing(o.head) && return nothing
    write_head_record(o.head, o.layout, heads; kstp = step.kstp, kper = step.kper, pertim = step.pertim, totim = step.totim, nodeuser = _vconn(m).nodeuser, text = dependent_name(_vspec(m)))
    return nothing
end

# `buy_ot_dv` (T9.14): the density of every cell, whenever OC saves heads.
function write_density(o::ModelOutput, m, step::TimeStep)
    isnothing(o.density) && return nothing
    write_head_record(
        o.density, o.layout, buy_densities(_vmodel(m).buy, _vrange(m)); kstp = step.kstp, kper = step.kper, pertim = step.pertim, totim = step.totim,
        nodeuser = _vconn(m).nodeuser, text = lpad("DENSITY", 16),
    )
    return nothing
end

# Aux values of the records in force (naux × nbound), for the budget list records.
function _record_aux(pkg::BoundaryPackage)
    naux = length(pkg.spec.auxnames)
    (naux == 0 || pkg.iblock == 0) && return zeros(Float64, naux, pkg.nbound)
    return Matrix{Float64}(_block_data(pkg).auxvar[:, 1:pkg.nbound])  # T6.3: with time-series values
end

"""
    write_budget(o::ModelOutput, m::GwfModel, step)

Append the cell-by-cell flows of the time step to the budget file in MF6's order and
format (`gwf_ot_flow`): STO-SS (and STO-SY) as full arrays over the user nodes when STO
saves flows, FLOW-JA-FACE (`nja` values) when NPF saves flows, then one IMETH 6 list per
stress package that saves flows (`q` = `simvals`, the net rate into the model; `id1` the
user node, `id2` the record number; with the package's auxiliary values; records without
a cell left out). A package saves flows with its own
SAVE_FLOWS or the model's. T6.9: with NPF SAVE_SPECIFIC_DISCHARGE the DATA-SPDIS list after
FLOW-JA-FACE (`write_spdis`); T6.10: with NPF SAVE_SATURATION the DATA-SAT list after
that (`write_sat`).

T6.6: for a model of a multi-model solution (`ModelView`), the model's own values, then the
flows of each exchange with SAVE_FLOWS, from the model's side (`write_exchange_budget`, with
the `ExchangeFlows` `exflows` of the step).
"""
function write_budget(o::ModelOutput, m::Union{GwfModel, ModelView}, step::TimeStep; exflows = nothing)
    io = o.budget
    isnothing(io) && return nothing
    spec = _vspec(m)
    mm = _vmodel(m)
    conn = _vconn(m)
    off = _voffset(m)
    kw = (; kstp = step.kstp, kper = step.kper, delt = step.delt, pertim = step.pertim, totim = step.totim)
    nu = nodesuser(o.layout)
    if !isnothing(spec.sto) && (spec.save_flows || spec.sto.save_flows)
        v = zeros(nu)
        v[conn.nodeuser] .= _model_values(m, mm.sto.strgss)
        write_budget_array(io, o.layout, "STO-SS", v; kw...)
        if m isa ModelView ? _view_uses_sy(m) : _uses_sy(mm)
            v = zeros(nu)
            v[conn.nodeuser] .= _model_values(m, mm.sto.strgsy)
            write_budget_array(io, o.layout, "STO-SY", v; kw...)
        end
    end
    if spec.save_flows || spec.npf.save_flows
        fja = model_flowja(m)
        write_budget_array(io, "FLOW-JA-FACE", fja; kw..., dims = (Int(conn.nja), 1, 1))
        # T6.9: DATA-SPDIS after FLOW-JA-FACE (`npf_save_model_flows` → `sav_spdis`).
        spec.npf.save_specific_discharge && write_spdis(io, o.layout, m, fja; cache = o.spdis, kw...)
        # T6.10: DATA-SAT after it (`sav_sat`).
        spec.npf.save_saturation && write_sat(io, o.layout, m; kw...)
    end
    name = uppercase(spec.name)
    for ip in _vpackages(m)
        pkg = mm.packages[ip]
        (spec.save_flows || pkg.spec.save_flows) || continue
        # Records without a cell (node 0) are left out (save_print_model_flows).
        keep = [i for i in 1:pkg.nbound if pkg.nodelist_host[i] > 0]
        sim = Float64.(Array(pkg.simvals))[keep]
        nodeu = Int32[conn.nodeuser[pkg.nodelist_host[i] - off] for i in keep]
        list = BudgetList(nodeu, Int32.(keep), sim, _record_aux(pkg)[:, keep])
        write_budget_list(
            io, o.layout, budget_text(pkg), list; kw..., modelnam1 = name, paknam1 = name, modelnam2 = name,
            paknam2 = uppercase(pkg.spec.name), auxtxt = pkg.spec.auxnames,
        )
    end
    m isa ModelView && write_exchange_budget(o, m, step, exflows)
    return nothing
end

# The values of a model's nodes of a merged-model array (host, Float64).
_model_values(m::GwfModel, a) = Float64.(Array(a))
_model_values(v::ModelView, a) = Float64.(Array(a)[_vrange(v)])

"""
    model_flowja(m::GwfModel) -> Vector{Float64}
    model_flowja(v::ModelView) -> Vector{Float64}

FLOW-JA-FACE of a model as MF6 writes it (`nja` of the model, host Float64). For a model of
a multi-model solution (T6.6) the model's entries of the merged flows; the diagonal of a
constant-head cell leaves out its exchange flows, which MF6 does not add there
(exg-gwfgwf.f90 `gwf_gwf_add_to_flowja`: active cells only).
"""
model_flowja(m::GwfModel) = Float64.(Array(m.flowja))
function model_flowja(v::ModelView)
    mm = v.model
    f = Float64.(Array(mm.flowja))
    part = v.part
    c = part.conn
    out = f[part.jamap]
    ia, ex = mm.conn.ia, mm.solution.exgentry
    for n in 1:c.nodes
        g = n + part.offset
        mm.ibound_host[g] < 0 || continue
        for ii in (ia[g] + 1):(ia[g + 1] - 1)
            ex[ii] && (out[c.ia[n]] -= f[ii])
        end
    end
    return out
end

"""
    write_conversions(io, m::GwfModel, kstp, kper)

The cell conversions of `m.conversions` (T6.9) in the listing as MF6 writes them
(gwf-npf.f90 `sgwf_npf_wdmsg`): per `wetdry!` call a header `CELL CONVERSIONS FOR
ITER.=<kiter>  STEP=<kstp>  PERIOD=<kper>   (NODE or LRC)`, then five conversions per line
(`(1X,3X,5(A4, A20))`: `WET` or `DRY`, the cell as `(layer,row,col)` on DIS, `(layer,cell2d)`
on DISV, `(node)` on DISU, `nodeu_to_string`). The initial call (`kiter` 0) is written
with step and period 0.
"""
function write_conversions(io::IO, m::GwfModel, kstp::Integer, kper::Integer)
    isempty(m.conversions) && return nothing
    grid = grid_dims(m.spec.dis)
    cell(n) = "(" * join(cellid(grid, m.conn.nodeuser[n]), ",") * ")"
    for (kiter, wet, dry) in m.conversions
        _write_conversion_block(io, kiter, kstp, kper, wet, dry, cell)
    end
    return nothing
end

function _write_conversion_block(io::IO, kiter, kstp, kper, wet, dry, cell)
    @printf(io, "\n CELL CONVERSIONS FOR ITER.=%d  STEP=%d  PERIOD=%d   (NODE or LRC)\n", kiter, kiter == 0 ? 0 : kstp, kiter == 0 ? 0 : kper)
    items = vcat([("WET", n) for n in wet], [("DRY", n) for n in dry])
    for chunk in Iterators.partition(items, 5)
        print(io, "    ")
        for (a, n) in chunk
            print(io, lpad(a, 4), lpad(cell(n), 20))
        end
        println(io)
    end
    return nothing
end

# T6.15: one model of a multi-model solution: its cells of the merged model's conversions,
# and before the block of an outer iteration the cells rewetted across an exchange in it
# (exg-gwfgwf.f90 `rewet`: `CELL <cell> REWET FROM GWF MODEL <other model> CELL <cell> FOR
# ITER. <kiter> STEP <kstp> PERIOD <kper>`, in the listing of the rewetted cell's model).
function write_conversions(io::IO, v::ModelView, kstp::Integer, kper::Integer)
    mm = v.model
    (isempty(mm.conversions) && isempty(mm.exgrewet)) && return nothing
    rg = _vrange(v)
    off = _voffset(v)
    sol = mm.solution
    cellof(k, n) = (p = sol.models[k]; "(" * join(cellid(grid_dims(p.spec.dis), p.conn.nodeuser[n - p.offset]), ",") * ")")
    cell(n) = cellof(v.index, n)
    xcon = [(ex, i) for ex in sol.exchanges for i in eachindex(ex.g1)]
    kiters = sort!(unique!(vcat(Int[c[1] for c in mm.conversions], Int[x[1] for x in mm.exgrewet])))
    for kiter in kiters
        for (k, i, side) in mm.exgrewet
            k == kiter || continue
            ex, j = xcon[i]
            g, o, mo = side == 1 ? (ex.g1[j], ex.g2[j], ex.m2) : (ex.g2[j], ex.g1[j], ex.m1)
            g in rg || continue
            @printf(io, " CELL %s REWET FROM GWF MODEL %s CELL %s FOR ITER. %d STEP %d PERIOD %d\n", cell(g), uppercase(sol.models[mo].spec.name), cellof(mo, o), kiter, kstp, kper)
        end
        for (k, wet, dry) in mm.conversions
            k == kiter || continue
            w = filter(in(rg), wet)
            d = filter(in(rg), dry)
            (isempty(w) && isempty(d)) || _write_conversion_block(io, kiter, kstp, kper, w, d, cell)
        end
    end
    return nothing
end

"""
    write_head_listing(io, m::GwfModel, step, heads, name = dependent_name(spec))

PRINT HEAD (T9.3: or CONCENTRATION): the values by layer in the listing file (10 values per line, `%12.4E`;
OC HEAD PRINT_FORMAT is not applied). `name`: the variable in the header of each layer.
"""
function write_head_listing(io::IO, m, step::TimeStep, heads::Vector{Float64}, name::AbstractString = dependent_name(_vspec(m)))
    layout = OutputLayout(_vspec(m).dis)
    v = head_output_values(layout, heads; nodeuser = _vconn(m).nodeuser)
    nlay = layout.kind === :disu ? 1 : layout.nlay
    per = length(v) ÷ nlay
    for k in 1:nlay
        @printf(io, "\n  %s IN LAYER %3d AT END OF TIME STEP %3d IN STRESS PERIOD %4d\n", name, k, step.kstp, step.kper)
        vals = view(v, ((k - 1) * per + 1):(k * per))
        for (i, x) in enumerate(vals)
            @printf(io, "%12.4E", x)
            (i % 10 == 0 || i == per) && print(io, "\n")
        end
    end
    return nothing
end
