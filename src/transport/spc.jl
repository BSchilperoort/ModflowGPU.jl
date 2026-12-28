# SPC6: the concentrations of the records of one flow package from a file of their own (T9.4;
# TspSpc.f90, tsp-ssm.f90 `ssm_rp`, `ssm_ad`, `get_ssm_conc`). The values are kept on the host in
# Float64 and copied to a device array of one concentration per record when they change; the
# kernels then read it as they read the auxiliary variables of the flow package (`SourceTerm`).

"""
    SpcInput

The state of an SPC6 file (`spec`) during a run: `values` (MF6's `dblvec`: by BNDNO for list
input, by cell column with READASARRAYS; zero at the start), `ts` (list input: the time series
linked to each BNDNO), `block` (array input: the arrays in force, a working copy with time-array
series), `iblock` (the last PERIOD block applied), `window` (the time step the series were
evaluated for), and `conc`, the `(1, n)` device array of the concentrations per flow record, up to
date unless `stale`. `nbound`: the number of values in `conc`.
"""
mutable struct SpcInput{T <: AbstractFloat, M <: AbstractMatrix{T}}
    const spec::SpcSpec
    const values::Vector{Float64}
    const ts::Vector{Symbol}
    block::Union{Nothing, ArrayPeriod}
    iblock::Int
    window::NTuple{2, Float64}
    conc::M
    host::Matrix{T}
    const nodeuser::Vector{Int32}
    nbound::Int
    stale::Bool
end

# `ncpl`: the cells of a layer (`dis%get_ncpl`), MAXBOUND of array input.
function SpcInput(backend::Backend, ::Type{T}, spec::SpcSpec, dis::AbstractDisSpec, conn::Connectivity) where {T}
    n = spec.readasarrays ? prod(grid_dims(dis).mshape[2:end]) : Int(spec.maxbound)
    return SpcInput(
        spec, zeros(n), fill(Symbol(""), spec.readasarrays ? 0 : n), nothing, 0, (NaN, NaN),
        KernelAbstractions.zeros(backend, T, 1, n), zeros(T, 1, n), Vector{Int32}(conn.nodeuser), -1, true,
    )
end

# TspSpc.f90 `ts_active`: a TS6 or TAS6 file, whether or not a series is used.
_ts_active(s::SpcInput) = !isempty(s.spec.ts_files) || !isempty(s.spec.tas_files)

function _spc_series(spec::SpcSpec, name::Symbol)
    s = get(spec.readasarrays ? spec.timearrayseries : spec.timeseries, name, nothing)
    isnothing(s) && throw(MF6InputError(spec.file, 0, "time series \"$name\" not found in the TS6/TAS6 files of the package"))
    return s
end

"""
    spc_rp!(s::SpcInput, var::Symbol, kper) -> Bool

The PERIOD block of stress period `kper` (Mf6FileKeystring.f90 `apply_items`,
Mf6FileLayerArray.f90; `var` is `:CONCENTRATION`, rows of the other variable are not used): a
row changes its BNDNO only; the rows with a time series first, then the numbers, which end a
series (StructArray.f90 `ts_update_dedup`). Returns whether there is a block for `kper`.
"""
function spc_rp!(s::SpcInput, var::Symbol, kper::Integer)
    ib = period_block(s.spec.periods, kper)
    ib == s.iblock && return false
    for k in (s.iblock + 1):ib
        p = s.spec.periods.data[k]
        if p isa ArrayPeriod
            s.block = _has_time_series(p) ? _ts_working_copy(p) : p
            copyto!(s.values, s.block.values[lowercase(String(var))])
        else
            for i in eachindex(p.bndno)
                (p.var[i] === var && p.ts[i] !== Symbol("")) || continue
                s.ts[p.bndno[i]] = p.ts[i]
                # As in `_apply_period!`: MF6 reads the block before it sets the time step.
                kper == 1 && ts_value(_spc_series(s.spec, p.ts[i]), 0.0, 0.0)
            end
            for i in eachindex(p.bndno)
                (p.var[i] === var && p.ts[i] === Symbol("")) || continue
                s.ts[p.bndno[i]] = Symbol("")
                s.values[p.bndno[i]] = p.value[i]
            end
        end
    end
    s.iblock = ib
    s.window = (NaN, NaN)
    s.stale = true
    return true
end

"""
    spc_ad!(s::SpcInput, var::Symbol, window)

The time series of `s` for the time step `window = (t0, t1)` (`tsmgr_ad`, `tasmgr_ad`).
"""
function spc_ad!(s::SpcInput, var::Symbol, window::NTuple{2, Float64})
    s.window == window && return nothing
    s.window = window
    name = lowercase(String(var))
    if s.block isa ArrayPeriod
        haskey(s.block.tas, name) || return nothing
        tas_values!(s.values, _spc_series(s.spec, s.block.tas[name]), window...)
        s.stale = true
    else
        for n in eachindex(s.ts)
            s.ts[n] === Symbol("") && continue
            s.values[n] = ts_value(_spc_series(s.spec, s.ts[n]), window...)
            s.stale = true
        end
    end
    return nothing
end

# T9.11: `spc_ad` runs in `prepare_solve`: with a TAS6 file it copies the arrays of the input to `dblvec` in every step, over what a coupled model wrote after
# `prepare_time_step` (measured with libmf6). List input has no copy: values written after `prepare_time_step` count.
function spc_copy_arrays!(s::SpcInput, var::Symbol)
    (s.spec.readasarrays && _ts_active(s)) || return nothing
    name = lowercase(String(var))
    if isnothing(s.block)
        fill!(s.values, 0.0)
    elseif haskey(s.block.tas, name)
        tas_values!(s.values, _spc_series(s.spec, s.block.tas[name]), s.window...)
    else
        copyto!(s.values, s.block.values[name])
    end
    s.stale = true
    return nothing
end

"""
    spc_sync!(s::SpcInput, pf::PackageFlows, mixed::Bool) -> s

Bring `s.conc` up to date for the records of `pf` (`get_value`): list input by record number;
array input by cell column when the flow package has a record per column, else (a budget file, which
leaves out the columns without a cell) record `i` takes the value of the user node of cell `i`, as
in MF6, whatever the cell of the record is. `mixed`: the MIXED option of the SSM6 record.

With FMI6 files MF6 checks NBOUND of the step before (`check_flow_package` runs before the flows are
read), so a record can lie beyond the array. MF6 then reads other memory, which has no effect for a
sink without MIXED; for any other record its result is undefined, and here it is an error.
"""
function spc_sync!(s::SpcInput{T}, pf::PackageFlows, mixed::Bool) where {T}
    n = length(s.values)
    nb = pf.nbound
    bynode = s.spec.readasarrays && nb != n && nb > 0
    # The index into `values` of record `i`.
    at(i) = bynode ? Int(s.nodeuser[i]) : i
    if nb > n || (bynode && any(i -> at(i) > n, 1:nb))
        q = Array(pf.q)
        k = findfirst(i -> at(i) > n && (mixed || q[i] > 0), 1:nb)
        isnothing(k) || throw(
            MF6InputError(
                s.spec.file, 0, s.spec.readasarrays ?
                    "The array-based SPC6 input of flow package $(pf.name) has no value for record $k of the budget file: " *
                    "MF6 takes that of user node $(at(k)), but the array has $n values (its result is undefined)." :
                    _spc_maxbound_error(pf.name, n, nb),
            ),
        )
    end
    # T9.11: while the order is that of `values`, the number of records changes nothing (values written to `conc` on the device stay).
    now = bynode ? nb : n
    s.stale || (s.spec.readasarrays && now != s.nbound) || nb > size(s.conc, 2) || return s
    if max(n, nb) > size(s.conc, 2)
        s.conc = KernelAbstractions.zeros(get_backend(s.conc), T, 1, nb)
        s.host = zeros(T, 1, nb)
    end
    fill!(s.host, zero(T))
    for i in 1:(bynode ? nb : n)
        at(i) <= n && (s.host[1, i] = T(s.values[at(i)]))
    end
    copyto!(s.conc, s.host)
    s.nbound = now
    s.stale = false
    return s
end

_spc_maxbound_error(package, maxbound, nbound) =
    "The SPC Package corresponding to flow package $package has MAXBOUND set less than the number of boundaries active in this package.  " *
    "Found MAXBOUND equal $maxbound and number of flow boundaries (NBOUND) equal $nbound. Increase MAXBOUND in the SPC input file for this package."

"""
    check_spc_flow(spc::SpcSpec, maxbound, package, nbound, text, path)

TspSpc.f90 `check_flow_package`: MAXBOUND of an SPC6 file against the `nbound` records of flow
package `package`, and array input for (only) the packages whose budget text is `RCHA` or `EVTA`.
"""
function check_spc_flow(spc::SpcSpec, maxbound::Integer, package, nbound::Integer, text, path = spc.file)
    maxbound < nbound && throw(MF6InputError(path, 0, _spc_maxbound_error(package, maxbound, nbound)))
    what = text == "RCHA" ? "recharge" : text == "EVTA" ? "evapotranspiration" : ""
    isempty(what) != spc.readasarrays && return nothing
    msg = if spc.readasarrays
        "List-based packages must be used with list-based stress package concentrations.  GWF Package $package is being used with " *
            "array-based SPC6 input.  Use list-based SPC6 input instead."
    else
        "Array-based $what must be used with array-based stress package concentrations.  GWF Package $package is being used with " *
            "list-based SPC6 input.  Use array-based SPC6 input instead."
    end
    throw(MF6InputError(path, 0, msg))
end
