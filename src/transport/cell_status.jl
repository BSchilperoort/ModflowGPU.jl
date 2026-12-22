# T9.2: what a transport model adds to the `FlowField` of its flow model (tsp-fmi.f90): the
# cell status when flow cells dry and rewet (`set_active_status`), the saturation at the
# start of the step (`gwfsatold`) and FLOW_IMBALANCE_CORRECTION (`fmi_fc`, `fmi_cq`). Device
# kernels; used by the transport model from T9.3 on.

"""
    DHDRY(T)

The concentration or temperature of an inactive (dry) cell, MF6's DHDRY = -1e30 in `T`.
"""
DHDRY(::Type{T}) where {T} = T(HDRY)

const CELL_SAME = Int32(0)
const CELL_DRIED = Int32(1)      # made inactive: "DRY CELL ENCOUNTERED AT"
const CELL_REWET = Int32(2)      # made active: "DRY CELL REACTIVATED AT"
const _CELL_PENDING = Int32(3)   # to be made active
const _CELL_COMPUTED = Int32(4)  # its concentration is in `cwet`

"""
    CellStatus(backend, T, nodes)

The status of the cells of a transport model on the device: `ibound` (1 active, 0 dry, -1
constant concentration, which CNC sets; initially 1), `wet` (MF6's `ibdgwfsat0`: 1 where the
flow saturation is above 0; initially 1) and `event`, what the last `set_active_status!` did
with the cell (`CELL_SAME`, `CELL_DRIED`, `CELL_REWET`, for the listing). `cwet` is scratch.
"""
struct CellStatus{VI, V}
    ibound::VI
    wet::VI
    event::VI
    cwet::V
end

function CellStatus(backend::Backend, ::Type{T}, nodes::Integer) where {T}
    ones() = KernelAbstractions.ones(backend, Int32, Int(nodes))
    return CellStatus(ones(), ones(), KernelAbstractions.zeros(backend, Int32, Int(nodes)), KernelAbstractions.zeros(backend, T, Int(nodes)))
end

Adapt.@adapt_structure CellStatus

"""
    set_active_status!(st::CellStatus, c, ff::FlowField, ia, ja) -> changed::Bool

tsp-fmi.f90 `set_active_status`, after `update_flow!`; not for GWE, where conduction goes on in
dry cells (`idryinactive`). An active cell whose flow cell is dry (head HDRY) becomes
inactive with concentration `c` DHDRY. A cell with DHDRY whose flow cell is wet becomes active
with the flow-weighted concentration of its inflows (`FlowField.flowja` > 0) from active
neighbours, or 0 without any. `ia`, `ja` is the connectivity of the model on the device.
Returns whether a cell changed (`st.event`).

MF6 rewets the cells in node order, so an inflow from a lower cell rewetted in the same call
counts, with its new concentration, and one from a higher cell does not. The device gives
the same result in passes: a cell waits until its lower neighbours with inflow are done.
"""
function set_active_status!(st::CellStatus, c, ff::FlowField, ia, ja)
    backend = get_backend(c)
    n = length(c)
    dry = isempty(ff.dry) ? nothing : ff.dry
    cell_status_kernel!(backend, _WG)(st.ibound, st.wet, st.event, c, ff.sat, dry; ndrange = n)
    most = maximum(st.event; init = CELL_SAME)
    while most > CELL_REWET
        rewet_kernel!(backend, _WG)(st.cwet, st.event, st.ibound, c, ia, ja, ff.flowja; ndrange = n)
        rewet_commit_kernel!(backend, _WG)(c, st.ibound, st.event, st.cwet; ndrange = n)
        most = maximum(st.event; init = CELL_SAME)
    end
    return most > CELL_SAME
end

@kernel function cell_status_kernel!(ibound, wet, event, c, @Const(sat), dry)
    n = @index(Global)
    T = eltype(c)
    @inbounds begin
        wet[n] = Int32(sat[n] > zero(T))
        isdry = !isnothing(dry) && dry[n] != Int32(0)
        ev = CELL_SAME
        if isdry
            if ibound[n] > Int32(0)
                ibound[n] = Int32(0)
                c[n] = DHDRY(T)
                ev = CELL_DRIED
            end
        elseif c[n] == DHDRY(T)
            ev = _CELL_PENDING
        end
        event[n] = ev
    end
end

@kernel function rewet_kernel!(cwet, event, @Const(ibound), @Const(c), @Const(ia), @Const(ja), @Const(flowja))
    n = @index(Global)
    T = eltype(cwet)
    @inbounds if event[n] == _CELL_PENDING
        cq = zero(T)
        qsum = zero(T)
        ready = true
        for ii in (ia[n] + Int32(1)):(ia[n + 1] - Int32(1))
            q = flowja[ii]
            q > zero(T) || continue
            m = ja[ii]
            ev = event[m]
            if m < n && ev >= _CELL_PENDING  # also one computed in this pass: not in `c` yet
                ready = false
            elseif ibound[m] != Int32(0) && !(m > n && ev == CELL_REWET)
                cq += c[m] * q
                qsum += q
            end
        end
        if ready
            cwet[n] = qsum > zero(T) ? cq / qsum : zero(T)
            event[n] = _CELL_COMPUTED
        end
    end
end

@kernel function rewet_commit_kernel!(c, ibound, event, @Const(cwet))
    n = @index(Global)
    @inbounds if event[n] == _CELL_COMPUTED
        c[n] = cwet[n]
        ibound[n] = Int32(1)
        event[n] = CELL_REWET
    end
end

"""
    saturation_old(sat, vcell, ss, sy, delt)

The flow saturation of a cell of volume `vcell` at the start of a time step of length `delt`
(tsp-fmi.f90 `gwfsatold`) from that at the end and the storage rates into the cell; `ss`
and `sy` 0 without the term.
"""
@inline saturation_old(sat, vcell, ss, sy, delt) = (vcell * sat + ss * delt + sy * delt) / vcell

"""
    saturation_old!(satold, ff::FlowField, vcell, delt) -> satold

`saturation_old` for every cell on the device; `vcell` the cell volumes.
"""
function saturation_old!(satold, ff::FlowField, vcell, delt::Real)
    T = eltype(satold)
    saturation_old_kernel!(get_backend(satold), _WG)(satold, ff.sat, vcell, ff.strgss, ff.strgsy, T(delt); ndrange = length(satold))
    return satold
end

@kernel function saturation_old_kernel!(satold, @Const(sat), @Const(vcell), @Const(strgss), @Const(strgsy), delt)
    n = @index(Global)
    @inbounds satold[n] = saturation_old(sat[n], vcell[n], _or_zero(strgss, n), _or_zero(strgsy, n), delt)
end

"""
    flow_imbalance(flowja, ia, n, eqnsclfac)

FLOW_IMBALANCE_CORRECTION of cell `n` as a coefficient of its concentration (tsp-fmi.f90
`fmi_fc`: added to the diagonal of every cell): minus the flow residual, times `eqnsclfac`
(1 for GWT).
"""
@inline flow_imbalance(flowja, ia, n, eqnsclfac) = @inbounds -flowja[ia[n]] * eqnsclfac

"""
    flow_correction!(rate, ff::FlowField, c, ibound, ia, eqnsclfac = 1) -> rate

The mass rate of FLOW_IMBALANCE_CORRECTION per cell (`fmi_cq`, the FLOW-CORRECTION budget
term), 0 for cells that are not active; the caller adds it to the diagonal of its own
FLOW-JA-FACE.
"""
function flow_correction!(rate, ff::FlowField, c, ibound, ia, eqnsclfac::Real = 1)
    flow_correction_kernel!(get_backend(rate), _WG)(rate, ff.flowja, c, ibound, ia, eltype(rate)(eqnsclfac); ndrange = length(rate))
    return rate
end

@kernel function flow_correction_kernel!(rate, @Const(flowja), @Const(c), @Const(ibound), @Const(ia), eqnsclfac)
    n = @index(Global)
    T = eltype(rate)
    @inbounds rate[n] = ibound[n] > Int32(0) ? flow_imbalance(flowja, ia, n, eqnsclfac) * c[n] : zero(T)
end

"""
    check_ssm_packages(spec::AbstractTransportSpec, packages::Vector{PackageFlows})

The SSM6 package of a transport model (or its absence) against the flow packages of a
`FlowField` from FMI6 files, with MF6's errors (gwt.f90 `gwt_df`; tsp-ssm.f90 `ssm_ar`, `source_sources`, `source_fileinput`). With a GWF6-GWT6 exchange the
loader checks them.
"""
function check_ssm_packages(spec::AbstractTransportSpec, packages::Vector{PackageFlows})
    ssm = spec.ssm
    if isnothing(ssm)
        isempty(packages) || throw(MF6InputError(spec.file, 0, _NO_SSM))
        return nothing
    end
    isempty(packages) && throw(MF6InputError(ssm.file, 0, _NO_FLOW_PACKAGES))
    for aux in (true, false)  # SOURCES, then FILEINPUT: MF6 stops at the end of each block
        errs = String[]
        for s in ssm.sources
            isnothing(s.spc) == aux || continue
            i = findfirst(p -> p.name == s.package, packages)
            if isnothing(i)
                push!(errs, "Flow package cannot be found: $(s.package)")
            elseif aux && !(s.auxname in packages[i].auxnames)
                push!(errs, "Auxiliary name cannot be found: $(s.auxname)")
            end
        end
        _throw_errors(ssm.file, errs)
    end
    return nothing
end
