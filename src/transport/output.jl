# Output of a transport model (tsp.f90 `tsp_ot`, gwt.f90 `gwt_ot_flow`): the concentration file,
# the budget file and the listing file. As in MF6 no binary grid file is written (gwt.f90
# `gwt_ar` does not call `dis_ar`).

# MF6's `bdtype` and `bddim` of a model's budget table.
_budget_labels(::GwfSpec) = (; title = "VOLUME", unit = "L**3")
_budget_labels(::GwtSpec) = (; title = "MASS", unit = "M")

_model_type(::GwfSpec) = "groundwater flow"
_model_type(::GwtSpec) = "groundwater transport"

function write_conversions(io::IO, m::TransportModel, kstp::Integer, kper::Integer)
    foreach(s -> println(io, s), m.messages)
    empty!(m.messages)
    return nothing
end

model_flowja(m::TransportModel) = Float64.(Array(m.flowja))

"""
    write_budget(o::ModelOutput, m::TransportModel, step)

The mass flows of the time step in the budget file, in MF6's order (`gwt_ot_flow`):
STORAGE-AQUEOUS, DECAY-AQUEOUS, STORAGE-SORBED and DECAY-SORBED (arrays over the user nodes) with MST SAVE_FLOWS, FLOW-JA-FACE with SAVE_FLOWS
of the model, FLOW-CORRECTION with FMI SAVE_FLOWS, the list SOURCE-SINK MIX of the records of
every flow package with SSM SAVE_FLOWS (`id2` the number of the record in its package) and the
lists of the boundary packages and the immobile domains (IMMOBILE DOMAIN, every cell), and those of the GWT-GWT exchanges with SAVE_FLOWS (`write_exchange_budget`). SAVE_FLOWS of the model holds for every package.
"""
function write_budget(o::ModelOutput, m::TransportModel, step::TimeStep; exflows = nothing)
    io = o.budget
    isnothing(io) && return nothing
    spec, conn = m.spec, m.conn
    name = uppercase(spec.name)
    kw = (; kstp = step.kstp, kper = step.kper, delt = step.delt, pertim = step.pertim, totim = step.totim)
    function cell_array(text, a)
        v = zeros(nodesuser(o.layout))
        v[conn.nodeuser] .= Float64.(Array(a))
        return write_budget_array(io, o.layout, text, v; kw...)
    end
    list(text, package, id1, id2, q, aux, auxtxt) = write_budget_list(
        io, o.layout, text, BudgetList(id1, id2, q, aux); kw..., modelnam1 = name, paknam1 = name, modelnam2 = name,
        paknam2 = uppercase(package), auxtxt,
    )
    if spec.save_flows || spec.mst.save_flows
        cell_array("STORAGE-AQUEOUS", m.storage)
        foreach(((_, rate, name),) -> cell_array(name, rate), _reaction_terms(m.reactions, m, 0))
    end
    spec.save_flows && write_budget_array(io, "FLOW-JA-FACE", model_flowja(m); kw..., dims = (Int(conn.nja), 1, 1))
    isempty(m.correction) || !(spec.save_flows || spec.fmi.save_flows) || cell_array("FLOW-CORRECTION", m.correction)
    if !isnothing(spec.ssm) && (spec.save_flows || spec.ssm.save_flows)
        id1, id2, q = Int32[], Int32[], Float64[]
        for s in m.sources
            nodes = Array(s.flows.nodelist)
            rate = Array(s.rate)
            for i in 1:s.flows.nbound
                nodes[i] > 0 || continue
                push!(id1, conn.nodeuser[nodes[i]])
                push!(id2, i)
                push!(q, rate[i])
            end
        end
        list("SOURCE-SINK MIX", "SSM", id1, id2, q, zeros(0, length(q)), String[])
    end
    for pkg in m.packages
        (spec.save_flows || pkg.spec.save_flows) || continue
        keep = [i for i in 1:pkg.nbound if pkg.nodelist_host[i] > 0]
        list(
            budget_text(pkg), pkg.spec.name, Int32[conn.nodeuser[pkg.nodelist_host[i]] for i in keep], Int32.(keep),
            Float64.(Array(pkg.simvals))[keep], _record_aux(pkg)[:, keep], pkg.spec.auxnames,
        )
    end
    # `ist_ot_model_flows`: every cell, also with rate 0.
    for d in m.immobile
        spec.save_flows || d.spec.save_flows || continue
        q = Float64.(Array(d.rate))
        list(" IMMOBILE DOMAIN", d.spec.name, conn.nodeuser, conn.nodeuser, q, zeros(0, length(q)), String[])
    end
    _in_solution(m) && write_exchange_budget(o, m, step, exflows)
    return nothing
end

_solution_ibound(m::TransportModel) = Array(m.part.solution_ibound)
function _listed_flows(m::TransportModel, ex, q)
    ib = _solution_ibound(m)
    return [ib[a] == 0 || ib[b] == 0 ? 0.0 : x for (a, b, x) in zip(ex.g1, ex.g2, q)]
end

# `gwt_ot_dv`: with the concentrations also those of the sorbed mass (`mst_ot_dv`) and the
# immobile domains.
function write_heads(o::ModelOutput, m::TransportModel, step::TimeStep, heads::Vector{Float64})
    record(io, a, text) = write_head_record(io, o.layout, a; kstp = step.kstp, kper = step.kper, pertim = step.pertim, totim = step.totim, nodeuser = m.conn.nodeuser, text)
    if !isnothing(o.sorbate)
        # Without sorption MF6 has one value, 0.
        record(o.sorbate, sorbed_concentrations(m), "         SORBATE")
    end
    # `ist_ot_dv`.
    for (files, d) in zip(o.immobile, m.immobile)
        isnothing(files.cim) || record(files.cim, immobile_concentrations(d), "CIM")
        isnothing(files.sorbate) || record(files.sorbate, sorbed_concentrations(m, d.iso, d.cim), "         SORBATE")
    end
    return invoke(write_heads, Tuple{ModelOutput, Any, TimeStep, Vector{Float64}}, o, m, step, heads)
end

# `ist_ot_dv`: before the concentrations of the model, with OC PRINT CONCENTRATION and always at the end of a period.
write_immobile_listing(io::IO, m, step::TimeStep) = nothing
write_immobile_listing(io::IO, m::TransportModel, step::TimeStep) =
    foreach(d -> write_head_listing(io, m, step, immobile_concentrations(d), "CIM"), m.immobile)
