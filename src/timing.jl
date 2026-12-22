# Time discretization (tdis.f90 `tdis_set_timestep`, `tdis_set_delt`), on the host in
# Float64 (PLAN.md section 3.7, rule 4).

"""
    TimeStep

One time step of the simulation (`tdis_set_timestep`): `kper`, `kstp`, the step length
`delt`, the time since the start of the period `pertim` and of the simulation `totim`
(both at the end of the step), and `endofperiod`. All times are Float64 on the host.
"""
struct TimeStep
    kper::Int
    kstp::Int
    delt::Float64
    pertim::Float64
    totim::Float64
    endofperiod::Bool
end

"""
    time_steps(tdis::TdisSpec) -> Vector{TimeStep}

Every time step of the simulation as MF6 computes them (`tdis_set_delt`,
`tdis_set_timestep`; a simulation with ATS6 is an `ArgumentError`: its steps depend on the
solution, see `TdisClock`): the first step of a period is `perlen/nstp`, or
`perlen·(1 − tsmult)/(1 − tsmult^nstp)` with TSMULT ≠ 1; later steps are `tsmult·delt`,
except the last one of a period, `topertim + perlen − totim` (so the period ends exactly
at `perlen`); `pertim` is set to `perlen` at the end of each period.
"""
function time_steps(tdis::TdisSpec)
    isnothing(tdis.ats) || throw(ArgumentError("time_steps: the simulation has ATS6 (adaptive time stepping): its time steps depend on the solution (use a TdisClock)"))
    isempty(tdis.ats_file) || throw(ArgumentError("time_steps: TDIS names the ATS6 file $(tdis.ats_file) but has no ATS6 input (`TdisSpec.ats`)"))
    steps = TimeStep[]
    totim = 0.0
    delt = 0.0
    for kper in 1:nper(tdis)
        perlen, nstp, mult = tdis.perlen[kper], Int(tdis.nstp[kper]), tdis.tsmult[kper]
        topertim = totim
        pertim = 0.0
        for kstp in 1:nstp
            if kstp == 1
                # MF6 divides by float(nstp) (default real); exact for any realistic nstp.
                delt = mult != 1.0 ? perlen * (1.0 - mult) / (1.0 - mult^nstp) : perlen / Float64(Float32(nstp))
            elseif kstp == nstp
                delt = topertim + perlen - totim
            else
                delt = mult * delt
            end
            totim += delt
            pertim += delt
            eop = kstp == nstp
            eop && (pertim = perlen)
            push!(steps, TimeStep(kper, kstp, delt, pertim, totim, eop))
        end
    end
    return steps
end

"""
    time_step_window(steps::Vector{TimeStep}, i) -> (t0, t1)

The interval of time step `i` of `steps` as MF6's time-series managers use it (`tsmgr_ad`,
`tasmgr_ad`): `t0 = totimc`, the total time at the end of the previous step (0 for the
first), and `t1 = t0 + delt` (Float64, host; T6.3).
"""
function time_step_window(steps::AbstractVector{TimeStep}, i::Integer)
    t0 = i == 1 ? 0.0 : steps[i - 1].totim
    return (t0, t0 + steps[i].delt)
end

# ---------------------------------------------------------------------------------------
# Adaptive time stepping (T6.16): tdis.f90 and ats.f90 step by step
# ---------------------------------------------------------------------------------------

# ConstantsModule DNODATA: `AtsType%dtstable` when no solution submitted a step.
const _ATS_NODATA = 3.0e30

"""
    TdisClock(tdis::TdisSpec)

The TDIS state of a simulation that is stepped one time step at a time, as MF6 keeps it
(tdis.f90 module variables; T6.16): `kper`, `kstp`, `delt`, `pertim`, `topertim`, `totim`,
`totimc` (the time at the start of the step), `totimsav`, `pertimsav`, `endofperiod`,
`endofsimulation`, `totalsimtime` (the sum of PERLEN), and for ATS6 (`AtsSpec`) the record
of each period (`kperats`) and `dtstable` (the step the solutions submitted, `ats_submit_delt`).
A step is `tdis_set_counters!`, then `sln_dt!` for every solution, then
`tdis_set_timestep!`; a failed step of an adaptive period is retried with `ats_reset_delt!`.
Periods without ATS get the steps of `time_steps`, bitwise.
"""
mutable struct TdisClock
    const tdis::TdisSpec
    const ats::Union{Nothing, AtsSpec}
    const kperats::Vector{Int}
    kper::Int
    kstp::Int
    delt::Float64
    pertim::Float64
    topertim::Float64
    totim::Float64
    totimc::Float64
    totimsav::Float64
    pertimsav::Float64
    endofperiod::Bool
    endofsimulation::Bool
    dtstable::Float64
    const totalsimtime::Float64
end

function TdisClock(tdis::TdisSpec)
    np = nper(tdis)
    kperats = isnothing(tdis.ats) ? zeros(Int, np) : ats_periods(tdis.ats, np)
    # tdis_source_timing: `totalsimtime = totalsimtime + perlen(n)`.
    total = foldl(+, tdis.perlen; init = 0.0)
    # tdis_allocate_scalars: `endofperiod = .true.` (the first step starts period 1).
    return TdisClock(tdis, tdis.ats, kperats, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, true, false, _ATS_NODATA, total)
end

Base.copy(c::TdisClock) = TdisClock((getfield(c, f) for f in fieldnames(TdisClock))...)

"""
    is_adaptive(c::TdisClock, kper) -> Bool

Whether ATS6 sets the time steps of stress period `kper` (ats.f90 `isAdaptivePeriod`).
"""
is_adaptive(c::TdisClock, kper::Integer) = 1 <= kper <= length(c.kperats) && c.kperats[kper] > 0

"""
    has_next_step(c::TdisClock) -> Bool

Whether another time step can start: not after the last step of the last period.
"""
has_next_step(c::TdisClock) = !(c.endofperiod && c.kper >= nper(c.tdis))

"""
    current_step(c::TdisClock) -> TimeStep

The current time step (after `tdis_set_timestep!` or `tdis_delt_reset!`).
"""
current_step(c::TdisClock) = TimeStep(c.kper, c.kstp, c.delt, c.pertim, c.totim, c.endofperiod)

"""
    step_window(c::TdisClock) -> (t0, t1)

The interval of the current time step for the time series (`tsmgr_ad`, `tasmgr_ad`:
`(totimc, totimc + delt)`).
"""
step_window(c::TdisClock) = (c.totimc, c.totimc + c.delt)

"""
    tdis_set_counters!(c::TdisClock) -> c

The next time step's counters (tdis.f90 `tdis_set_counters`): `kstp + 1`, or the first step
of the next period after the end of a period; resets the submitted ATS step `dtstable`.
"""
function tdis_set_counters!(c::TdisClock)
    isnothing(c.ats) || (c.dtstable = _ATS_NODATA)
    if c.endofperiod
        c.kstp = 1
        c.kper += 1
    else
        c.kstp += 1
    end
    return c
end

"""
    sln_dt!(c::TdisClock, iouttot, mxiter, atsfrac) -> c

A solution's preferred step for an adaptive period (NumericalSolution.f90 `sln_dt`, ats.f90
`ats_submit_delt`): from the outer iterations `iouttot` of the solution's last solve, the
last step `delt` is multiplied by DTADJ when `iouttot < int(mxiter·atsfrac)`, divided by it
when `iouttot > int(mxiter − mxiter·atsfrac)` (`atsfrac`: IMS ATS_OUTER_MAXIMUM_FRACTION,
1/3 by default; 0 turns this off), and kept otherwise; the smallest submission is used.
Call it after `tdis_set_counters!`, before `tdis_set_timestep!`.
"""
function sln_dt!(c::TdisClock, iouttot::Integer, mxiter::Integer, atsfrac::Float64)
    atsfrac > 0.0 || return c
    fact_lower = mxiter * atsfrac
    fact_upper = mxiter - fact_lower
    idir = iouttot < trunc(Int, fact_lower) ? 1 : iouttot > trunc(Int, fact_upper) ? -1 : 0
    is_adaptive(c, c.kper) || return c
    tsfact = c.ats.dtadj[c.kperats[c.kper]]
    dt_temp = 0.0
    if tsfact > 1.0
        idir == -1 && (dt_temp = c.delt / tsfact)
        idir == 1 && (dt_temp = c.delt * tsfact)
    end
    (dt_temp > 0.0 && dt_temp < c.dtstable) && (c.dtstable = dt_temp)
    return c
end

"""
    ats_submit_delt!(c::TdisClock, dt) -> c

A step length `dt` that a model asks for its own stability in an adaptive period (ats.f90
`ats_submit_delt` without `idir`; T9.3: ATS_PERCEL). Call it before `sln_dt!`.
"""
function ats_submit_delt!(c::TdisClock, dt::Float64)
    (is_adaptive(c, c.kper) && dt > 0.0 && dt < c.dtstable) && (c.dtstable = dt)
    return c
end

"""
    tdis_set_timestep!(c::TdisClock) -> TimeStep

Set the length of the step and the times at its end (tdis.f90 `tdis_set_timestep`): in an
adaptive period `ats_set_delt` (DT0 at the first step, else the submitted step, within
[DTMIN, DTMAX], and the rest of the period when less than DTMIN would remain) and
`ats_set_endofperiod` (`|pertim − perlen| < DTMIN`), otherwise `tdis_set_delt`.
"""
function tdis_set_timestep!(c::TdisClock)
    kper, kstp = c.kper, c.kstp
    t = c.tdis
    if kstp == 1
        c.pertim = 0.0
        c.topertim = 0.0
    end
    adaptive = is_adaptive(c, kper)
    if adaptive
        _ats_set_delt!(c)
    else
        # tdis_set_delt (as `time_steps`).
        nstp, mult, perlen = Int(t.nstp[kper]), t.tsmult[kper], t.perlen[kper]
        if kstp == 1
            c.topertim = c.totim
            c.delt = mult != 1.0 ? perlen * (1.0 - mult) / (1.0 - mult^nstp) : perlen / Float64(Float32(nstp))
        elseif kstp == nstp
            c.delt = c.topertim + perlen - c.totim
        else
            c.delt = mult * c.delt
        end
    end
    c.totimsav = c.totim
    c.pertimsav = c.pertim
    c.totimc = c.totimsav
    c.totim = c.totimsav + c.delt
    c.pertim = c.pertimsav + c.delt
    c.endofperiod = adaptive ? _ats_endofperiod(c) : kstp == t.nstp[kper]
    c.endofperiod && (c.pertim = t.perlen[kper])
    (c.endofperiod && kper == nper(t)) && (c.endofsimulation = true)
    return current_step(c)
end

# ats.f90 `ats_set_delt`.
function _ats_set_delt!(c::TdisClock)
    a = c.ats
    n = c.kperats[c.kper]
    tstart = c.pertim
    if c.kstp == 1
        a.dt0[n] != 0.0 && (c.delt = a.dt0[n])
    elseif c.dtstable != _ATS_NODATA
        c.delt = c.dtstable
        c.dtstable = _ATS_NODATA
    end
    c.delt < a.dtmin[n] && (c.delt = a.dtmin[n])
    c.delt > a.dtmax[n] && (c.delt = a.dtmax[n])
    perlen = c.tdis.perlen[c.kper]
    tstart + c.delt > perlen - a.dtmin[n] && (c.delt = perlen - tstart)
    return c
end

# ats.f90 `ats_set_endofperiod`.
_ats_endofperiod(c::TdisClock) = abs(c.pertim - c.tdis.perlen[c.kper]) < c.ats.dtmin[c.kperats[c.kper]]

"""
    ats_reset_delt!(c::TdisClock) -> Bool

After a time step that did not converge (mf6core.f90 `sim_step_retry`, ats.f90
`ats_reset_delt`, tdis.f90 `tdis_delt_reset`): in an adaptive period with DTFAILADJ > 1,
divide the step by DTFAILADJ and return `true` (retry the step) when the result is at least
DTMIN; otherwise return `false` and change nothing. The retried step keeps `kstp`; its end
time, `pertim` and `endofperiod` are recomputed. As in MF6, `pertim` is not set to PERLEN
and `endofsimulation` is not cleared: a step that first reached the end of the simulation
still ends it after a retry (MF6 6.8.2 `tdis_delt_reset`).
"""
function ats_reset_delt!(c::TdisClock)
    is_adaptive(c, c.kper) || return false
    n = c.kperats[c.kper]
    tsfact = c.ats.dtfailadj[n]
    tsfact > 1.0 || return false
    d = c.delt / tsfact
    d >= c.ats.dtmin[n] || return false
    # tdis_delt_reset
    c.delt = d
    c.totim = c.totimsav + d
    c.pertim = c.pertimsav + d
    c.endofperiod = _ats_endofperiod(c)
    if c.endofperiod && c.kper == nper(c.tdis)
        c.endofsimulation = true
        c.totim = c.totalsimtime
    end
    return true
end

"""
    peek_step(c::TdisClock) -> TimeStep

The next time step as `tdis_set_counters!` and `tdis_set_timestep!` would set it without a
step submitted by a solution (`c` is not changed). For the length of the first step before
it starts.
"""
function peek_step(c::TdisClock)
    d = copy(c)
    tdis_set_counters!(d)
    return tdis_set_timestep!(d)
end
