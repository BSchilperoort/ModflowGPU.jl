# Stepping API (PLAN.md section 3.6): the time loop of `run_simulation` cut into the
# libmf6/XMI calls (srcbmi/mf6xmi.F90, mf6core.f90), with libmf6 memory addresses.
#
#   initialize               load, build the model on the device (`Mf6Initialize`)
#   prepare_time_step(dt)    next TDIS step; period data at the first step of a period
#                            (`Mf6PrepareTimestep`: `tdis_set_timestep`, `model_rp`)
#   prepare_solve            start the step: storage `rho`, `hold ← h`, CHD heads
#                            (`prepareSolve`: `model_ad`)
#   solve -> converged       one outer iteration (`xmi_solve`: `sln_ca` loop body); the last one also repeats a step
#                            that does not converge with another preconditioner (T9.11, `_repeat_step!`)
#   finalize_solve           flows and budget (`finalizeSolve`: `model_cq`, `model_bd`)
#   finalize_time_step       output (`Mf6FinalizeTimestep`: `model_ot`)
#   do_time_step, update     the steps above in one call; finalize_simulation
#
# Values. Addresses are libmf6's, e.g. "RDE/X", "RDE/DIS/NODEUSER", "RDE/RIV/BOUND",
# "RDE/DRN/SIMVALS", "SLN_1/MXITER", "TDIS/DELT" (`get_var_address`). `get_value_ptr`
# returns a host mirror in Float64 with absolute heads (head-like BOUND columns and X are
# absolute, BOUND before the MULTIPLIER aux variable, as given in the input). The engine
# keeps offsets in precision T on the device (PLAN.md 3.7, rule 1), so the mirror is a
# copy, synchronised at the call boundaries:
#
#   - writes into a writable mirror (X, BOUND) are sent to the device at the start of
#     `prepare_time_step` and of `prepare_solve` (when the mirror differs from what was
#     last synchronised), through the same conversion as period data (`set_bound!`);
#   - a mirror is filled when `get_value_ptr` creates it, and refreshed from the engine
#     at the end of `prepare_time_step`, `prepare_solve` and `finalize_solve` (so X during the outer
#     iterations is the X at the start of the step; read it with `get_value`). BOUND and
#     NODELIST mirrors are versioned (T4.6): they are copied only when the engine value
#     changed (new period data, a write) or, in `finalize_solve`, when the mirror differs.
#   - writes into a mirror between `prepare_solve` and `finalize_solve` are discarded by
#     the refresh in `finalize_solve`, with a warning (use `set_value` there).
#
# `get_value_ptr(sim, address; device = true)` returns the engine arrays themselves
# (device, precision T, head-like values as offsets from "<model>/HREF", BOUND with the
# multiplier applied); writes there bypass the conversions and the mirrors. Device writes
# into BOUND (T5.2: ModflowCoupling's device-resident coupling writes them in kernels) go
# through `device_bound!` (T5.4), which opens the array for writing between
# `prepare_time_step` and `prepare_solve` only; `prepare_solve` checks the written records
# on the device (finite values, `riv_ck`). They are replaced by new period data, and are
# not seen by host reads of BOUND (`get_value`, mirrors), which keep the last values set on
# the host. A host mirror of the same BOUND does not overwrite them unless it is written.
# `finalize_simulation` frees the device arrays (T5.4: two models on one GPU). A caller that
# keeps no host mirrors (reads through `get_value` only) makes a time step move no array
# between host and device: the mirrors are the only per-step copies of the stepping API,
# and the output of `finalize_time_step` copies the heads only when OC saves or prints them.

"""
    StepResult

The result of one time step, in `RunResult.steps` and `Simulation.results`.

Fields:
- `step`: the TDIS time step, with `kper`, `kstp` (stress period and time step numbers),
  `delt` (step length), `pertim` and `totim` (time in the period and in the simulation at
  the end of the step), in the model's time units;
- `outer`: the outer-iteration result, with `converged::Bool`, `iterations` (outer
  iterations) and `inner` (total inner, linear-solver, iterations).

# Example
```julia
result = run_simulation("path/to/simulation")
[(r.step.kper, r.step.kstp, r.outer.iterations) for r in result.steps]
```
"""
struct StepResult
    step::TimeStep
    outer::OuterResult
end

# A variable reachable by address: `get(sim)` returns a new host array (Float64 values
# absolute; Int32 indices), `set(sim, values)` writes the engine (nothing: read-only),
# `device(sim)` the engine array (nothing: host only). Versioned variables (T4.6: BOUND,
# NODELIST) also have `version(sim)`, a counter that changes whenever the engine value
# changes, and `source(sim)`, the engine's host array itself (equal to `get(sim)`, not
# copied).
struct _Variable
    get::Function
    set::Union{Nothing, Function}
    device::Union{Nothing, Function}
    units::String
    version::Union{Nothing, Function}
    source::Union{Nothing, Function}
end
_Variable(get, set, device, units) = _Variable(get, set, device, units, nothing, nothing)

# A host mirror (`get_value_ptr`), its value at the last synchronisation (`synced`; empty
# for a versioned variable, whose engine array `source` is that value) and the engine
# version at the last synchronisation.
struct _Mirror
    var::_Variable
    host::Array
    synced::Array
    version::Base.RefValue{Int}
end
function _Mirror(s, var::_Variable)
    h = var.get(s)
    isnothing(var.version) && return _Mirror(var, h, copy(h), Ref(0))
    return _Mirror(var, h, similar(h, 0), Ref(var.version(s)))
end

"""
    Simulation

A simulation driven one time step at a time, created by [`initialize`](@ref) and used by
the other functions of the stepping API. It is also the model type of the BMI methods
(`BasicModelInterface.initialize(Simulation, dir)`).

Fields that are useful to read (do not change them):
- `spec`: the [`SimulationSpec`](@ref) it was built from;
- `T`, `Ts`, `Tp`: the precision types (see [`resolve_precision`](@ref));
- `steps`: the TDIS time steps, and `istep`, the index of the current one (0 before the
  first [`prepare_time_step`](@ref)). T6.16: with adaptive time stepping (ATS6) the steps
  are not known in advance: `steps` holds the steps taken so far (the current one last; a
  retried step has its final length);
- `retried` (T6.16): with ATS6, the [`StepResult`](@ref)s of the tries of a time step that
  did not converge and were retried with a shorter step (empty otherwise);
- `results` and `budgets`: per completed time step its [`StepResult`](@ref) and
  [`ModelBudget`](@ref) (in a multi-model solution one per model and step, in the order of
  the solution's models; `ModelBudget.model` names the model; T6.15: with several
  solutions one `StepResult` per solution and step, in the order the solutions were
  finalized, and the budgets in the same order);
- `models`: the names of the models, in the solution's order (T6.6; T6.15: the models of
  every solution, one solution after the other, in the order of the solution groups).

The other fields (the model on the device, the solver, the output files, the call stage)
are internal.

# Example
```julia
sim = initialize("path/to/simulation")
sim.istep, length(sim.steps)   # (0, number of time steps)
```
"""
mutable struct Simulation{M <: NumericalModel, P <: PicardSolver, A <: BudgetAccumulator}
    const spec::SimulationSpec
    const model::M
    const solver::P
    const acc::A
    const output::Union{Nothing, ModelOutput}
    const T::Type
    const Ts::Type
    const Tp::Type
    const steps::Vector{TimeStep}
    istep::Int
    stage::Symbol
    outer::OuterState
    const results::Vector{StepResult}
    const budgets::Vector{ModelBudget}
    const mirrors::Dict{String, _Mirror}
    # T5.4: packages whose device BOUND was opened for writing in this step
    # (`device_bound!`), checked at `prepare_solve`; the check's result buffer (lazy).
    # T6.15: the packages themselves (of any solution's model).
    const device_writes::Vector{BoundaryPackage}
    check::Any
    # T6.6: the models (`model_views`: the model itself, or the `ModelView`s of a
    # multi-model solution), their names, outputs and budget accumulators, and the
    # exchange flows (`ExchangeFlows`, `nothing` for a single model). `output` and `acc`
    # are those of the first model. T6.15: the views of every solution.
    const views::Vector{Any}
    const models::Vector{String}
    const outputs::Vector{ModelOutput}
    const accs::Vector{BudgetAccumulator}
    const exflows::Any
    # T6.6: the observation output of the exchanges (`ExchangeObservations`), or `nothing`.
    const exobs::Any
    # T6.9: without `write_output`, the observation output of each model (`ObservationOutput`
    # or `nothing`): MF6 writes OBS6 output in every run.
    const obsonly::Vector{Any}
    # T6.17: the CSV files (`CsvOutput`), or `nothing`.
    const csv::Union{Nothing, CsvOutput}
    # T6.15: the IMS solutions (`SolutionRun`; `model`, `solver`, `outer`, `exflows`,
    # `exobs` and `csv` above are those of the first), the solution of each view, the
    # solution of the last `prepare_solve` (0 before) and, per solution and per view, the
    # result and budget of the current time step (`nothing` until its `finalize_solve`).
    const sols::Vector{Any}
    const viewsol::Vector{Int}
    isol::Int
    const stepres::Vector{Any}
    const stepbud::Vector{Any}
    # T6.16: with ATS6 the TDIS state (`TdisClock`; `nothing` without ATS6: `steps` holds
    # every time step), the retry of the current step (MF6's `iFailedStepRetry`: 0 for the
    # first try) and the results of the tries that failed and were retried.
    const clock::Union{Nothing, TdisClock}
    retry::Int
    const retried::Vector{StepResult}
end

"""
    AmgStart

When a stress period of a flow model starts with `:amg` instead of `:mc_ilu0` (T9.23, `preconditioner = :auto`; `_start_period!`):
after a period whose first solve needed it (`_inner_solve!`). Without this every period loses up to `AUTO_ITERATIONS` iterations before the change.

- `kper`: the stress period of the last time step;
- `first`: whether the current solve is the first of a period that started with `:mc_ilu0`;
- `delt`: the step length of the last such solve that needed `:amg` (`Inf` in steady state). Storage makes the matrix easier to solve, so a period with
  steps below half of this starts with `:mc_ilu0` (a coupling model after its steady state);
- `needed`: how many such solves needed it in a row; `left`: how many more periods start with `:amg` before `:mc_ilu0` is tried again: 1, 2, 4 and
  then 8, as the matrix may have become easier.
"""
mutable struct AmgStart
    kper::Int
    first::Bool
    delt::Float64
    needed::Int
    left::Int
end
AmgStart() = AmgStart(0, false, Inf, 0, 0)

"""
    SolutionRun

One IMS solution of a [`Simulation`](@ref) (T6.15, internal): its `model` (a single model
or the merged model of a multi-model solution; T9.3: or a transport model), the outer `solver`, the `OuterState`
`outer` of the current time step, the `ims` settings, `views` (its models' indices in
`Simulation.views`), `group` (its solution group), the exchange flows and observations
(`exflows`, `exobs`; `nothing` without exchanges) and its `csv` output (`nothing` without).
T9.20, T9.25: `solvers`, the outer solvers by preconditioner (`solver` and what `takeover` names, made when a time step needs it), `kind`, the preconditioner with which the next time
step starts, and `kindkper`, the stress period for which that is not the one of `solver` (0: none); `active_solver(sol)` is the one in use. T9.23: `amg`, see `AmgStart`, and
`jacobi`, a `JacobiStart` or `nothing`. T9.11: `start`, the start of the time step for another try (`Some(timestep_start(...))`; `nothing` when the step is not
solved again, or not once more), `fallback`, the preconditioner that the next step starts with when this one does not converge, and `gaveup`, whether the other
tries have failed too: `solve` then does nothing more.
"""
mutable struct SolutionRun
    const model::NumericalModel
    const solver::PicardSolver
    outer::OuterState
    const ims::ImsSpec
    const views::UnitRange{Int}
    const group::Int
    const exflows::Any
    const exobs::Any
    const csv::Union{Nothing, CsvOutput}
    const auto::Bool  # preconditioner = :auto
    const solvers::Dict{Symbol, PicardSolver}
    kind::Symbol
    kindkper::Int
    const amg::AmgStart
    const jacobi::Union{Nothing, JacobiStart}
    start::Any
    fallback::Symbol
    gaveup::Bool
end

active_solver(sol::SolutionRun) = _solver!(sol.solvers, sol.solver, sol.kind)
_primary(sol::SolutionRun) = sol.solver.settings.krylov.preconditioner

# Start the next time steps of stress period `kper` with `kind`.
function _start_with!(sol::SolutionRun, kind::Symbol, kper::Integer)
    sol.kind = kind
    sol.kindkper = kind === _primary(sol) ? 0 : kper
    return sol
end

Base.show(io::IO, s::Simulation) = print(
    io, "Simulation(\"", join(s.models, "\", \""), "\", T = ", s.T, ", step ", s.istep, isnothing(s.clock) ? " of $(length(s.steps))" : " (ATS)", ", ",
    s.stage, ")",
)

"""
    initialize(simdir::AbstractString; kwargs...) -> Simulation
    initialize(spec::SimulationSpec; kwargs...) -> Simulation

Start a simulation to be run one time step at a time: load the MF6 simulation in directory
`simdir` (or take a loaded or built `spec`; GWF models in IMS solutions, connected by
GWF6-GWF6 exchanges when a solution has several, and GWT models, one per solution), build the models, the outer solvers and
the budget accumulators on the device, and open the output files (libmf6's `initialize`).
The models of a multi-model solution are solved as one system (T6.6); each writes its own
output files, and its variables have its own addresses (`"<model>/X"`, ...). T6.15: the
solutions of a simulation with several are solved one after the other in the order of the
solution groups, each with its own IMS settings (addresses `"SLN_<k>/MXITER"`).

The keywords are those of [`run_simulation`](@ref): `backend`, `precision`, `outdir`,
`closures`, `write_output`, `preconditioner` and `precond_options`.

Before the first [`prepare_time_step`](@ref) (or [`ModflowGPU.update`](@ref)) the heads are the
starting heads and no period data is applied. End with [`finalize_simulation`](@ref),
which closes the output files and frees the device memory.

Throws an [`ModflowGPU.MF6InputError`](@ref) or [`MF6UnsupportedError`](@ref) for invalid
or unsupported input (an `MF6InputError`, as in MF6, for an exchange between models of
different solutions).

# Example
```julia
sim = initialize("path/to/simulation"; backend = select_backend("auto"))
while get_current_time(sim) < get_end_time(sim)
    ModflowGPU.update(sim) || error("time step did not converge")
end
finalize_simulation(sim)
```
"""
function initialize(
        simdir::AbstractString; backend::Backend = CPU(), precision::Symbol = :auto, outdir::AbstractString = simdir,
        closures = nothing, write_output::Bool = true, preconditioner::Symbol = :auto,
        precond_options::NamedTuple = (;),
    )
    return initialize(load_simulation(simdir); backend, precision, outdir, closures, write_output, preconditioner, precond_options)
end

# NumericalSolution.f90 `sln_ar`: the Newton formulation (T6.2) and XT3D (T6.5,
# `gwf_get_iasym`; T6.6: also XT3D on an exchange, `gwf_gwf_connection` of the interface
# model) give a nonsymmetric matrix. T6.13: implicit GNC6 (`read_options`: `iasym = 1`), in
# a model or on an exchange.
function _check_asymmetric(ims::ImsSpec, models, exchanges, ids)
    ims.linear_acceleration === :cg || return nothing
    gnc_implicit(g) = !isnothing(g) && !g.explicit
    asymmetric(spec::GwfSpec) = spec.newton || spec.npf.xt3d || gnc_implicit(spec.gnc)
    asymmetric(spec::GwtSpec) = !isnothing(spec.adv) || (!isnothing(spec.dsp) && spec.dsp.xt3d !== :off)  # T9.3, T9.6: gwt.f90 `gwt_get_iasym`
    for spec in models
        asymmetric(spec) && throw(
            MF6InputError(
                ims.file, 0,
                "MODEL **$(uppercase(spec.name))** PRODUCES AN ASYMMETRIC COEFFICIENT MATRIX, BUT THE CONJUGATE GRADIENT METHOD WAS SELECTED. USE BICGSTAB INSTEAD.",
            ),
        )
    end
    for (id, ex) in zip(ids, exchanges)
        ex.xt3d && throw(
            MF6InputError(
                ims.file, 0,
                "MODEL **$(ex.model1)** PRODUCES AN ASYMMETRIC COEFFICIENT MATRIX, BUT THE CONJUGATE GRADIENT METHOD WAS SELECTED. USE BICGSTAB INSTEAD.",
            ),
        )
        # exg-gwfgwf.f90 `gwf_gwf_get_iasym` (T6.15: also NEWTON on the exchange).
        (gnc_implicit(ex.gnc) || ex.newton) && throw(
            MF6InputError(
                ims.file, 0,
                "EXCHANGE **GWF-GWF_$id** PRODUCES AN ASYMMETRIC COEFFICIENT MATRIX, BUT THE CONJUGATE GRADIENT METHOD WAS SELECTED. USE BICGSTAB INSTEAD.",
            ),
        )
    end
    return nothing
end

function initialize(
        sim::SimulationSpec; backend::Backend = CPU(), precision::Symbol = :auto, outdir::AbstractString = sim.simdir,
        closures = nothing, write_output::Bool = true, preconditioner::Symbol = :auto,
        precond_options::NamedTuple = (;),
    )
    # T6.15: every IMS solution of every solution group (SimulationCreate.f90
    # `solution_groups_create`, `assign_exchanges`).
    solspecs = simulation_solutions(sim)
    for sol in solspecs
        flow = !(first(sol.models) isa AbstractTransportSpec)
        _check_asymmetric(sol.ims, sol.models, flow ? sim.exchanges[sol.exchanges] : ExchangeSpec[], flow ? gwf_exchange_ids(sim)[sol.exchanges] : Int[])
    end
    if write_output
        _check_output_dir(outdir)
        write_array_exports(sim, outdir)  # T9.3: EXPORT_ARRAY_ASCII
    end
    T, Ts, Tp = resolve_precision(backend, precision)
    # T6.16: with ATS6 the steps are set one at a time (`TdisClock`).
    clock = isnothing(sim.tdis.ats) ? nothing : TdisClock(sim.tdis)
    steps = isnothing(clock) ? time_steps(sim.tdis) : TimeStep[]
    # T9.3: the flow models are built first, as a transport model takes the flows of one (GWF6-GWT6 exchange).
    istransport(sol) = first(sol.models) isa AbstractTransportSpec
    models = Vector{Any}(nothing, length(solspecs))
    multis = [length(sol.models) > 1 || !isempty(sol.exchanges) for sol in solspecs]
    for (k, sol) in enumerate(solspecs)
        istransport(sol) && continue
        models[k] = multis[k] ? GwfModel(backend, T, solution_setup(sol.models, sim.exchanges[sol.exchanges]; ids = gwf_exchange_ids(sim)[sol.exchanges], float64 = T === Float64), nper(sim.tdis)) :
            GwfModel(backend, T, only(sol.models), nper(sim.tdis))
    end
    flowviews = Any[v for m in models if !isnothing(m) for v in model_views(m)]
    exflows = Any[multis[k] && !isnothing(m) ? ExchangeFlows(m) : nothing for (k, m) in enumerate(models)]
    for (k, sol) in enumerate(solspecs)
        istransport(sol) || continue
        if multis[k]
            exchanges = sim.transport_exchanges[sol.exchanges]
            models[k] = TransportSolution(
                backend, T, sol.models, exchanges; flowmodels = [_flow_model(sim, spec, flowviews) for spec in sol.models],
                exchangeflows = [_exchange_water_flow(ex, models, exflows) for ex in exchanges], sim.simdir,
            )
            exflows[k] = ExchangeFlows(models[k])
        else
            spec = only(sol.models)
            models[k] = TransportModel(backend, T, spec; flow = _flow_model(sim, spec, flowviews), sim.simdir)
        end
    end
    # T9.14: the concentrations for BUY6 (exg-gwfgwt.f90 `exg_ar`).
    for m in models
        m isa GwfModel && !isnothing(m.buy) && link_density!(m.buy, _concentrations(sim, models))
    end
    runs = Any[]
    for (k, sol) in enumerate(solspecs)
        m, multi = models[k], multis[k]
        # T6.10: NOCHECK (SimulationCreate.f90 `isimcheck = 0`): no `bnd_ck` in `gwf_ad`.
        for pkg in m.packages
            pkg.nocheck = sim.nocheck
        end
        pc = preconditioner === :auto && isempty(precond_options) ? auto_preconditioner(m) : preconditioner
        # T9.14: `gwf_get_iasym` does not look at BUY6, so MF6 runs CG on a nonsymmetric matrix. BiCGSTAB has the same solution.
        ims = m isa GwfModel && _density_asymmetric(m.buy) ? _with(sol.ims; linear_acceleration = :bicgstab) : sol.ims
        ps = PicardSolver(m, PicardSettings(ims, T; relative = !(m isa GwfModel), scaled = solution_scaled(sol.models), closures, preconditioner = pc, precond_options); Ts, Tp)
        push!(runs, (; sol, m, ps, multi))
    end
    views = Any[]
    viewsol = Int[]
    ranges = UnitRange{Int}[]
    for (k, r) in enumerate(runs)
        vs = model_views(r.m)
        push!(ranges, (length(views) + 1):(length(views) + length(vs)))
        append!(views, vs)
        append!(viewsol, fill(k, length(vs)))
    end
    accs = BudgetAccumulator[BudgetAccumulator(v) for v in views]
    outs = ModelOutput[]
    obsonly = Any[]
    exobs = Any[]
    csvs = Any[]
    # T6.10: a step that throws closes every output file opened before it (the model
    # output, the observation files of a run without `write_output`, the exchange
    # observation files, T6.17: the CSV files).
    try
        write_output && for v in views
            push!(outs, ModelOutput(v, sim.simdir, outdir))
        end
        out = isempty(outs) ? nothing : first(outs)
        # T6.9: observations are written also without `write_output` (MF6 writes OBS6 output in
        # every run, e.g. through libmf6), into `outdir`.
        hasobs = any(v -> _has_obs(_vspec(v)), views) || any(r -> r.multi && any(ex -> !isnothing(ex.spec.obs), _solution_setup(r.m).exchanges), runs)
        !write_output && hasobs && _check_output_dir(outdir)
        write_output || for v in views
            push!(obsonly, ObservationOutput(v, sim.simdir, outdir))
        end
        for r in runs
            push!(exobs, r.multi ? ExchangeObservations(_solution_setup(r.m), sim.simdir, outdir) : nothing)
        end
        # T6.17: CSV files, also without `write_output` (as MF6 writes them).
        !write_output && !hasobs && has_csv_output(sim) && _check_output_dir(outdir)
        for r in runs
            push!(csvs, CsvOutput(sim, r.sol.ims, r.m, r.ps, outdir))
        end
        sols = Any[
            SolutionRun(
                r.m, r.ps, OuterState(r.ps), r.sol.ims, ranges[k], r.sol.group, exflows[k], exobs[k], csvs[k],
                preconditioner === :auto, Dict{Symbol, PicardSolver}(r.ps.settings.krylov.preconditioner => r.ps), r.ps.settings.krylov.preconditioner, 0, AmgStart(), preconditioner === :auto ? JacobiStart(r.ps, r.m) : nothing,
                nothing, r.ps.settings.krylov.preconditioner, false,
            ) for (k, r) in enumerate(runs)
        ]
        s1 = first(sols)
        s = Simulation(
            sim, s1.model, s1.solver, first(accs), out, T, Ts, Tp, steps, 0, :initialized, s1.outer, StepResult[], ModelBudget[],
            Dict{String, _Mirror}(), BoundaryPackage[], nothing, views, String[_vname(v) for v in views], outs, accs, s1.exflows,
            s1.exobs, obsonly, s1.csv, sols, viewsol, 0, Any[nothing for _ in sols], Any[nothing for _ in views], clock, 0,
            StepResult[],
        )
        for (k, (v, o)) in enumerate(zip(views, outs))
            _listing_header(o.listing, v, sols[viewsol[k]].model, sols[viewsol[k]].solver, T, Ts, Tp, backend)
        end
        return s
    catch
        foreach(close, outs)
        foreach(o -> isnothing(o) || close(o), obsonly)
        foreach(o -> isnothing(o) || close(o), exobs)
        foreach(o -> isnothing(o) || close(o), csvs)
        rethrow()
    end
end

# T9.3: the flow model (one of `flowviews`) that the GWF6-GWT6 exchange of `spec` names, or `nothing`.
function _flow_model(sim::SimulationSpec, spec::GwtSpec, flowviews)
    i = findfirst(x -> x.transport == spec.name, sim.flow_transport)
    return isnothing(i) ? nothing : flowviews[findfirst(v -> _vname(v) == sim.flow_transport[i].flow, flowviews)]
end

# T9.14: `(flow model, transport model, concentrations, IBOUND)` of every GWF6-GWT6 exchange.
function _concentrations(sim::SimulationSpec, models)
    parts = TransportModel[p for m in models for p in (m isa TransportSolution ? m.parts : m isa TransportModel ? [m] : [])]
    return Any[
        (x.flow, x.transport, p.c, p.status.ibound) for x in sim.flow_transport for p in parts if p.spec.name == x.transport
    ]
end

_solution_setup(m::GwfModel) = m.solution
_solution_setup(m::TransportSolution) = m.setup

# T9.10: the flows of the GWF-GWF exchange that belongs to a GWT-GWT exchange (exg-gwfgwt.f90 `gwfconn2gwtconn`: that of its two flow models with the
# same cells; the loader has checked that there is one).
function _exchange_water_flow(ex::TransportExchangeSpec, models, exflows)
    for (m, x) in zip(models, exflows)
        (m isa GwfModel && !isnothing(x)) || continue
        for (ie, e) in enumerate(m.solution.exchanges)
            e.spec.model1 == ex.flowmodel1 && e.spec.model2 == ex.flowmodel2 && e.spec.data.nodem1 == ex.data.nodem1 && e.spec.data.nodem2 == ex.data.nodem2 &&
                return exchange_flow(x, ie)
        end
    end
    return unsupported(isempty(ex.file) ? "GWT6-GWT6" : ex.file, "GWT6-GWT6 exchange GWT-GWT_$(ex.id) without a GWF6-GWF6 exchange that gives its flows")
end

# T6.2 (from T6.1): output written next to the inputs (the default `outdir`) once overwrote
# an MF6 reference run of the parity tests. With the environment variable REFERENCE_DIR set
# (the reference tree of validation/fetch_reference.sh) an `outdir` inside it is an error.
function _check_output_dir(outdir::AbstractString)
    ref = get(ENV, "REFERENCE_DIR", "")
    (isempty(ref) || !isdir(ref)) && return nothing
    r = realpath(ref)
    o = abspath(outdir)
    o = ispath(o) ? realpath(o) : o
    (o == r || startswith(o, joinpath(r, ""))) && throw(
        ArgumentError(
            "refusing to write output into $outdir: it is inside REFERENCE_DIR ($ref), the MF6 reference runs; pass another `outdir` or `write_output = false`",
        ),
    )
    return nothing
end

function _check_stage(s::Simulation, f::Symbol, allowed::Symbol...)
    s.stage in allowed ||
        throw(ArgumentError("$f: called after $(s.stage) (allowed after: $(join(allowed, ", ")))"))
    return nothing
end

"""
    prepare_time_step(sim::Simulation, dt = 0.0) -> sim

Advance to the next TDIS time step and, at the first step of a stress period, apply the
period data (libmf6's `prepare_time_step`). `dt` is ignored, as in libmf6: the step length
is TDIS's. With adaptive time stepping (ATS6, T6.16) the length is set here, from the outer
iterations of the previous step (`sln_dt`, `ats_set_delt`); [`get_time_step`](@ref) returns it
afterwards. [`do_time_step`](@ref) may then shorten it (a retry after a failed solve). Values
set through the stepping API before this call are kept unless the period has new data for
that package (as in MF6). Values written into host mirrors ([`get_value_ptr`](@ref)) are
sent to the device first.

Allowed after [`initialize`](@ref) and after [`finalize_time_step`](@ref); throws an
`ArgumentError` otherwise, or when the simulation has ended.

# Example
One time step, call by call (what [`ModflowGPU.update`](@ref) does):
```julia
prepare_time_step(sim)
prepare_solve(sim)
for _ in 1:only(get_value(sim, "SLN_1/MXITER"))
    ModflowGPU.solve(sim) && break
end
finalize_solve(sim)
finalize_time_step(sim)
```
"""
function prepare_time_step(s::Simulation, dt::Real = 0.0)
    _check_stage(s, :prepare_time_step, :initialized, :finalized_time_step)
    _has_next_step(s) || throw(ArgumentError("prepare_time_step: the simulation has ended (time $(get_current_time(s)))"))
    _push_mirrors!(s)
    if isnothing(s.clock)
        s.istep += 1
        step = s.steps[s.istep]
        window = time_step_window(s.steps, s.istep)
    else
        # T6.16, Mf6PrepareTimestep: `tdis_set_counters`, `sln_dt` of every solution (from
        # its outer iterations in the last try of the previous step), `tdis_set_timestep`.
        c = s.clock
        tdis_set_counters!(c)
        # T9.3: gwt.f90 `gwt_dt` (ATS_PERCEL), before `sln_dt`.
        for sol in s.sols
            for i in sol.views
                s.views[i] isa TransportModel && ats_submit_delt!(c, courant_timestep(s.accs[i].reducer, s.views[i]))
            end
        end
        for sol in s.sols
            sln_dt!(c, sol.outer.kiter, Int(sol.ims.outer_maximum), _atsfrac(sol.ims))
        end
        step = tdis_set_timestep!(c)
        push!(s.steps, step)
        s.istep += 1
        window = step_window(c)
    end
    s.retry = 0
    # T6.15: every solution's model.
    if step.kstp == 1
        for sol in s.sols
            @timed_section :period_data apply_period!(sol.model, step.kper; window)
        end
        # gwf.f90 `steady_period_check` (end of `gwf_rp`, each period reached): MF6's
        # warning for a steady-state period with ATS.
        if !isnothing(s.clock) && is_adaptive(s.clock, step.kper)
            for x in s.spec.models
                is_transient(x.sto, step.kper) ||
                    @warn "GWF Model ($(uppercase(x.name))) is steady state for period $(step.kper) and adaptive time stepping is active.  Adaptive time stepping may not work properly for steady-state conditions."
            end
        end
    end
    # Observations (T6.7, `bnd_rp_obs`): the records of the package observations.
    if step.kstp == 1
        for (k, o) in enumerate(s.outputs)
            isnothing(o.obs) || obs_rp!(o.obs, _vmodel(s.views[k]))
        end
        for (k, o) in enumerate(s.obsonly)
            isnothing(o) || obs_rp!(o, _vmodel(s.views[k]))
        end
    end
    # Time series (T6.3): `idm_ts_advance` after `tdis_set_timestep`.
    for sol in s.sols
        @timed_section :period_data advance_time_series!(sol.model, window)
    end
    s.isol = 0
    fill!(s.stepres, nothing)
    fill!(s.stepbud, nothing)
    s.stage = :prepared_time_step
    _pull_mirrors!(s)
    return s
end

"""
    prepare_solve(sim::Simulation, isol = 1) -> sim

Start the outer iterations of the current time step (libmf6's `prepare_solve`): the
storage term for the step length, the heads of the previous step and the constant heads;
it resets the iteration counter. Values written into host mirrors since the last call are
sent to the device first, and BOUND arrays opened with [`ModflowGPU.device_bound!`](@ref)
are checked. `isol` is the solution number (T6.15: 1 to the number of IMS solutions, in
the order of the solution groups; solve them one after the other, each from
`prepare_solve` to [`finalize_solve`](@ref), as [`do_time_step`](@ref) does).

Allowed after [`prepare_time_step`](@ref), and after `finalize_solve` of a solution of
the same time step; see [`prepare_time_step`](@ref) for an example.
"""
function prepare_solve(s::Simulation, isol::Integer = 1)
    _check_solution(s, isol)
    _check_stage(s, :prepare_solve, :prepared_time_step, :finalized_solve)
    _check_device_writes!(s)
    _push_mirrors!(s)
    sol = s.sols[isol]
    # T6.16: the retry of a failed ATS step starts again from the heads at the start of the
    # step (gwf.f90 `gwf_ad` with `iFailedStepRetry > 0`: `x ← xold`), on the device.
    # (A transport model does that in `start_timestep!`.)
    if s.retry > 0 && sol.model isa GwfModel
        copyto!(sol.model.h, sol.model.hold)
        start_remainder!(sol.model.remainder, sol.model.ibound; retry = true)
    end
    # `sln_ad`: MF6 writes the CSV headers at every try of step 1 of period 1.
    step = s.steps[s.istep]
    (s.retry > 0 && step.kper == 1 && step.kstp == 1 && !isnothing(sol.csv)) && csv_retry_headers!(sol.csv)
    @timed_section :start_timestep _start_timestep!(s, sol.model, step)
    sol.amg.kper == step.kper || _start_period!(sol, step.kper)
    _start_outer!(s, sol)
    _allow_repeat!(s, sol)
    s.isol = isol
    s.stage = :prepared_solve
    _pull_mirrors!(s)
    return s
end

# T9.23: the preconditioner at the start of stress period `kper` (after `start_timestep!`).
function _start_period!(sol::SolutionRun, kper::Integer)
    a, m = sol.amg, sol.model
    a.kper = kper
    _start_period!(sol.jacobi)
    sol.kindkper == kper || _start_with!(sol, _primary(sol), kper)
    # Not where `:amg` waits for INNER_MAXIMUM (`_switch_iterations`).
    a.first = sol.auto && _primary(sol) === :mc_ilu0 && _switch_iterations(m, :mc_ilu0) < typemax(Int)
    if a.first && a.left > 0 && _step_length(m) >= a.delt / 2
        a.first = false
        a.left -= 1
        _start_with!(sol, :amg, kper)
    end
    return sol
end

# After a time step: what the first solve of the stress period needed.
function _record_start!(sol::SolutionRun)
    a, length = sol.amg, _step_length(sol.model)
    if a.first && sol.kindkper > 0 && sol.outer.switched == 1
        a.delt = length
        a.needed += 1
        a.left = min(2^(a.needed - 1), 8)
    elseif a.first && length >= a.delt / 2
        a.needed = a.left = 0
    end
    a.first = false
    # `:mc_ilu0` took over again.
    sol.outer.first === :amg && sol.kindkper == 0 && (a.needed = a.left = 0)
    return nothing
end

_step_length(m::GwfModel) = !isnothing(m.sto) && m.sto.transient ? m.delt : Inf
_step_length(::NumericalModel) = 0.0

# T9.21, T9.25: with `switch` another preconditioner takes over in the step when an inner solve needs it (`takeover`).
function _start_outer!(s::Simulation, sol::SolutionRun, failed = nothing; switch::Bool = true)
    others = sol.auto && switch ? collect(Symbol, takeover(sol.model, _primary(sol), sol.kind)) : Symbol[]
    before = sol.outer.residual0
    sol.outer = OuterState(active_solver(sol); trace = isnothing(sol.csv) ? nothing : sol.csv.trace, failed, others, sol.solvers)
    # T9.25: a later step of a period can start with its solution.
    s.steps[s.istep].kstp > 1 && (sol.outer.residual0 = before)
    s.outer = sol.outer
    return nothing
end

_start_timestep!(::Simulation, m::GwfModel, step::TimeStep) = start_timestep!(m, step.delt)
function _start_timestep!(s::Simulation, m::Union{TransportModel, TransportSolution}, step::TimeStep)
    last = isnothing(s.clock) ? s.istep == length(s.steps) : s.clock.endofsimulation
    return start_timestep!(m, step, last; retry = s.retry > 0)
end

"""
    ModflowGPU.solve(sim::Simulation, isol = 1) -> Bool

One outer (Picard) iteration of the current time step (libmf6's `solve`); returns whether
the step has converged. Call it up to MXITER times (`get_value(sim, "SLN_1/MXITER")`).
`isol` is the solution number (T6.15: that of the last [`prepare_solve`](@ref)).

With `preconditioner = :auto` the call that ends the step without convergence (call MXITER, or an earlier one after which more iterations are of no use) solves the whole
step once more, as described at [`do_time_step`](@ref), and returns whether that converged (T9.11). It takes as long as a whole step. After it, more calls
do nothing and return `false`. A step in which you set values with [`set_value`](@ref) between the calls is not repeated, because your code would have to set them again.

Not exported, because `solve` is also exported by CommonSolve (the SciML packages) and
would be ambiguous next to it: write `ModflowGPU.solve`. See [`prepare_time_step`](@ref)
for an example.
"""
function solve(s::Simulation, isol::Integer = 1)
    _check_solution(s, isol)
    _check_stage(s, :solve, :prepared_solve, :solving)
    _check_current(s, :solve, isol)
    s.stage = :solving
    sol = s.sols[isol]
    sol.gaveup && return false
    converged = _outer_iteration!(s, sol)
    # T9.11: the last iteration of `sln_ca`, or one after which more are of no use.
    failed = !converged && (sol.outer.diverged || sol.outer.kiter >= sol.solver.settings.maxiter)
    return failed && !isnothing(sol.start) ? _repeat_step!(s, sol) : converged
end

function _outer_iteration!(s::Simulation, sol::SolutionRun)
    step = s.steps[s.istep]
    isnothing(sol.csv) && return outer_iteration!(sol.outer, active_solver(sol), sol.model, step.kstp)
    # T6.17: the outer and inner CSV rows of this outer iteration.
    inner0, kiter0 = sol.outer.inner, sol.outer.kiter
    converged = outer_iteration!(sol.outer, active_solver(sol), sol.model, step.kstp)
    sol.outer.kiter == kiter0 || csv_outer_iteration!(sol.csv, sol.outer, step, inner0)
    return converged
end

# T6.15: `solve` and `finalize_solve` act on the solution of the last `prepare_solve`.
_check_current(s::Simulation, f::Symbol, isol) = isol == s.isol ||
    throw(ArgumentError("$f: solution $isol was not prepared (prepare_solve was called for solution $(s.isol))"))

"""
    finalize_solve(sim::Simulation, isol = 1) -> Bool

End the outer iterations of the current time step (libmf6's `finalize_solve`): compute the
flows (the `SIMVALS` of the stress packages) and the budget of the step. Returns whether
the step converged (libmf6 reports a failure status when it did not). `isol` is the
solution number (T6.15: that of the last [`prepare_solve`](@ref)). See
[`prepare_time_step`](@ref) for an example.
"""
function finalize_solve(s::Simulation, isol::Integer = 1)
    _check_solution(s, isol)
    _check_stage(s, :finalize_solve, :solving, :prepared_solve)
    _check_current(s, :finalize_solve, isol)
    sol = s.sols[isol]
    m = sol.model
    step = s.steps[s.istep]
    @timed_section :flows calc_flows!(m)
    if isnothing(sol.exflows)
        k = first(sol.views)
        b = @timed_section :budget model_budget!(s.accs[k], m, step)
        push!(s.budgets, b)
        s.stepbud[k] = b
    else
        # T6.6: the exchange flows, then the budget of every model.
        @timed_section :flows exchange_flows!(sol.exflows, m)
        for k in sol.views
            b = @timed_section :budget model_budget!(s.accs[k], s.views[k], step, sol.exflows)
            push!(s.budgets, b)
            s.stepbud[k] = b
        end
    end
    # The next steps of the stress period start with the preconditioner that took over.
    _start_with!(sol, sol.outer.krylov.settings.preconditioner, step.kper)
    _record_start!(sol)
    sol.start = nothing
    r = StepResult(step, OuterResult(sol.outer))
    push!(s.results, r)
    s.stepres[isol] = r
    s.stage = :finalized_solve
    _pull_mirrors!(s; lost = true)
    # A step that fails changes nothing for the next one: `:ilu0` is slow.
    sol.outer.converged || _start_with!(sol, sol.fallback, step.kper)
    return sol.outer.converged
end

"""
    finalize_time_step(sim::Simulation) -> Bool

End the current time step (libmf6's `finalize_time_step`): write the output selected by
OC (head file, budget file, listing file). Returns `false` when the step did not converge
and the simulation has no CONTINUE option (libmf6 returns a failure status;
[`run_simulation`](@ref) throws a [`ConvergenceError`](@ref) there), `true` otherwise.
See [`prepare_time_step`](@ref) for an example.
"""
function finalize_time_step(s::Simulation)
    _check_stage(s, :finalize_time_step, :finalized_solve)
    # T6.15: the models of every solution finalized in this step (a solution not solved in
    # the step writes no output for it).
    step = s.steps[s.istep]
    for (k, (v, o)) in enumerate(zip(s.views, s.outputs))
        r = s.stepres[s.viewsol[k]]
        b = s.stepbud[k]
        (isnothing(r) || isnothing(b)) && continue
        @timed_section :output _write_step(o, v, r.step, r.outer, b, s.spec; exflows = s.sols[s.viewsol[k]].exflows)
    end
    # T6.9: the observations of a run without output (`gwf_ot_obs`).
    for (k, o) in enumerate(s.obsonly)
        isnothing(o) || write_observations(o, _vmodel(s.views[k]), step.totim)
    end
    for (isol, sol) in enumerate(s.sols)
        isnothing(sol.exobs) || write_exchange_observations(sol.exobs, sol.exflows, step.totim)
        # T6.17: the budget CSV and AUTO_FLOW_REDUCE_CSV rows (`gwf_ot`).
        if !isnothing(sol.csv) && !isnothing(s.stepres[isol])
            csv_time_step!(sol.csv, sol.model, ModelBudget[s.stepbud[k] for k in sol.views], step)
        end
    end
    s.stage = :finalized_time_step
    ok = true
    for r in s.stepres
        (isnothing(r) || r.outer.converged) && continue
        ok = s.spec.continue_on_nonconvergence
        if s.spec.continue_on_nonconvergence
            @warn "Time step $(r.step.kstp) of stress period $(r.step.kper) did not converge ($(r.outer.iterations) outer iterations); continuing (CONTINUE)"
        end
    end
    return ok
end

"""
    do_time_step(sim::Simulation) -> Bool

Solve the current time step: [`prepare_solve`](@ref), up to MXITER
[`ModflowGPU.solve`](@ref) calls, [`finalize_solve`](@ref) (libmf6's `do_time_step`).
Returns whether the step converged. Call [`prepare_time_step`](@ref) before it and
[`finalize_time_step`](@ref) after it.

With adaptive time stepping (ATS6, T6.16), a step of an adaptive period that does not
converge is retried with the step divided by DTFAILADJ, as long as it stays at least DTMIN
(mf6core.f90 `Mf6DoTimestep`, `sim_step_retry`): the heads go back to those at the start of
the step (on the device), the time series are evaluated for the shorter step, and the
results, budgets and cumulative volumes of the failed try are dropped (the results are kept
in `sim.retried`). [`get_time_step`](@ref) and [`get_current_time`](@ref) then return the
length and end of the retried step. Only `do_time_step` (and [`ModflowGPU.update`](@ref))
retries with a shorter step: a step solved with `prepare_solve`, `solve` and `finalize_solve` does not, as in
libmf6.

With `preconditioner = :auto` (T9.21, T9.25) another preconditioner takes over, for the rest of the stress
period, when an inner solve needs too many iterations: `:amg` for flow (after 100 iterations or
INNER_MAXIMUM), `:amg` and then `:ilu0` for transport (at INNER_MAXIMUM). This also holds in adaptive periods, with
MXITER above 1 and in a loop over `solve` of your own. After a period whose first solve needed `:amg` (T9.23), the next periods
start with it (1, 2, 4 and then 8 of them before `:mc_ilu0` is tried again), unless their time step is less than half as long.
A solution that does not converge within OUTER_MAXIMUM is solved once more from the start of the step, the way MODFLOW 6 does
it: with `:ilu0`, and inner solves that stop at the closures of IMS. When that converges, `:ilu0` stays in use until the end of the stress
period. The listing file names the step. In an adaptive period this is done before the step gets shorter, and with MXITER above 1 in every pass of the group
(both not in `:single` for a flow model in which cells can dry).
[`ModflowGPU.solve`](@ref) does it too, so a loop over `solve` of your own gives the same results (T9.11).

# Example
```julia
prepare_time_step(sim)
# ... set boundary values of this step with set_value ...
do_time_step(sim) || @warn "no convergence"
finalize_time_step(sim)
```
"""
function do_time_step(s::Simulation)
    isnothing(s.clock) && return _do_groups!(s)[1]
    # T6.16: Mf6DoTimestep's retry loop. The state the retry undoes: the results, budgets
    # and cumulative volumes of the step (host).
    nres, nbud = length(s.results), length(s.budgets)
    cum = [(copy(a.cum_in), copy(a.cum_out)) for a in s.accs]
    ib0 = [!_wets(sol.model) ? nothing : copy(sol.model.ibound_host) for sol in s.sols]
    # A `keephead` cell active again (only a constant head can do that: it cannot rewet)
    # has MF6's `x` again; should it go dry later, `x` is HDRY (`sgwf_npf_wetdry`).
    for sol in s.sols
        m = sol.model
        if m isa GwfModel && any(m.keephead)
            m.keephead .&= m.ibound_host .== 0
            _sync_keephead!(m)
        end
    end
    while true
        ok, last = _do_groups!(s)
        # `sim_step_retry`: `lastStepFailed` is that of the last solution group.
        (last || !ats_reset_delt!(s.clock)) && return ok
        # The cells that went dry in the failed try and cannot rewet keep the head of the
        # start of the step (`keephead`; gwf.f90 `gwf_ad` restores `x`, IBOUND stays 0).
        for (sol, ib) in zip(s.sols, ib0)
            isnothing(ib) || _keep_dried_heads!(sol.model, ib)
        end
        # MF6 writes the cell conversions of the failed try to the model listing during its
        # outer iterations (`sgwf_npf_wdmsg`); `start_timestep!` of the retry clears them.
        step = s.steps[s.istep]
        for (k, (v, o)) in enumerate(zip(s.views, s.outputs))
            isnothing(s.stepres[s.viewsol[k]]) || write_conversions(o.listing, v, step.kstp, step.kper)
        end
        append!(s.retried, @view s.results[(nres + 1):end])
        resize!(s.results, nres)
        resize!(s.budgets, nbud)
        for (a, (ci, co)) in zip(s.accs, cum)
            copyto!(a.cum_in, ci)
            copyto!(a.cum_out, co)
        end
        fill!(s.stepres, nothing)
        fill!(s.stepbud, nothing)
        s.steps[s.istep] = current_step(s.clock)
        s.retry += 1
        # `idm_ts_advance` for the shorter step (`iFailedStepRetry > 0`).
        window = step_window(s.clock)
        for sol in s.sols
            @timed_section :period_data advance_time_series!(sol.model, window)
        end
    end
    return
end

# T6.16: cells with IBOUND 0 now and not at the start of the step (`ib0`) that cannot rewet
# (no REWET, or WETDRY 0: `npf_ad` sets HDRY only for the others).
function _keep_dried_heads!(m::GwfModel, ib0::Vector{Int32})
    # T6.19: per-model REWET (`wd.mx`): the WETDRY in force (0 for models without REWET).
    wet = isnothing(m.wd.mx) ? m.setup.properties.wetdry : Array(m.wd.wetdry)
    rewet = m.wd.rewet
    for n in eachindex(ib0)
        (m.ibound_host[n] == 0 && ib0[n] != 0) || continue
        (rewet && wet[n] != 0) && continue
        m.keephead[n] = true
    end
    _sync_keephead!(m)
    return m
end

# T6.20: `keephead` on the device where a kernel reads it (GNC6 on the head-dependent path:
# MF6's `x` of such a contributing cell in `gnc_fc`; T6.21: the models of a solution with
# different options, `MixedNpf.keep`, MF6's `x` next to an exchange with NEWTON in
# `gwf_gwf_fn`). Only when `keephead` changes (a retry, the start of a step), never in the
# outer loop.
function _sync_keephead!(m::GwfModel)
    m.xt3d isa Xt3dVarNpf && xvar_keephead!(m.xt3d, m.keephead)
    mixed_keephead!(m.npf.cv, m.keephead)
    return m
end

# Every solution group once (`sgp_ca` of each): whether all converged, and whether the last
# group did (MF6's `lastStepFailed`).
function _do_groups!(s::Simulation)
    ok = last = true
    for g in eachindex(s.spec.solution_groups)
        last = _solution_group!(s, g)
        ok &= last
    end
    return ok, last
end

# IMS ATS_OUTER_MAXIMUM_FRACTION, 1/3 when not given (NumericalSolution.f90 `atsfrac =
# DONETHIRD`).
_atsfrac(ims::ImsSpec) = isnan(ims.ats_outer_maximum_fraction) ? 1.0 / 3.0 : ims.ats_outer_maximum_fraction

# Whether `prepare_time_step` may start another step (without ATS6: until the last TDIS step;
# with ATS6 until the end of the last period, `TdisClock`), and whether `run_simulation`
# stops (with ATS6 MF6's `endofsimulation`, which a retry does not clear).
_has_next_step(s::Simulation) = isnothing(s.clock) ? s.istep < length(s.steps) : has_next_step(s.clock)
_simulation_ended(s::Simulation) = isnothing(s.clock) ? s.istep >= length(s.steps) : s.clock.endofsimulation

# One `sln_ca`: the outer iterations of solution `k` (prepare_solve, solve, finalize_solve).
function _sln_ca!(s::Simulation, k::Integer)
    prepare_solve(s, k)
    _outer_iterations!(s, k)
    return finalize_solve(s, k)
end

# With `preconditioner = :auto` a step that does not converge within OUTER_MAXIMUM is solved once more from its start, the way MF6 does it
# (T9.20 to T9.25; docs/dev/precision.md, "The decision path of `:auto`"): with ILU0 in natural order alone and the closures of IMS, without
# the `InnerGoal`. Cells that dry and rewet can go on doing that with accurate corrections and settle with these. With CONTINUE the run goes on
# from what this leaves, which is the closest to what MF6 goes on from (T9.23). When it converges, the other steps of the stress period start
# with `:ilu0`.
#
# T9.11: this is part of the last `solve` of a step (`_repeat_step!`), so that a loop over `solve` gets it as `run_simulation` does, and it is done in every
# `sln_ca`: also in an adaptive period, before the step is made shorter (mf6 makes it shorter only when its own solver fails), and in every pass of the
# Picard loop of a solution group.
function _allow_repeat!(s::Simulation, sol::SolutionRun)
    m, step = sol.model, s.steps[s.istep]
    # Whether a step is solved once: not in an adaptive period, nor with MXITER above 1.
    once = (isnothing(s.clock) || !is_adaptive(s.clock, step.kper)) && s.spec.solution_groups[sol.group].mxiter <= 1
    # Not in Float32 where cells can dry: a failed step was the only sign that a bad solve had dried half of the cells some steps before (flow model 143 of the sweep).
    repeats = sol.auto && !isempty(takeover(m, _primary(sol), sol.kind)) && (once || !(eltype(m) === Float32 && m isa GwfModel && _wets(m)))
    sol.fallback, sol.gaveup = sol.kind, false
    csv_start!(sol.csv)
    sol.start = repeats ? Some(timestep_start(m, sol.solver)) : nothing
    # The solves with Jacobi (T9.23).
    repeats && once && (sol.outer.jacobi = sol.jacobi)
    return nothing
end

# The outer iterations of the step of `sol` have failed: solve it again from its start; returns whether it converged.
function _repeat_step!(s::Simulation, sol::SolutionRun)
    m, step, start, kind = sol.model, s.steps[s.istep], something(sol.start), sol.kind
    sol.start = nothing
    # `new`: the preconditioner; `failed`: the try before it. `mf6`: `new` alone, with the closures of IMS.
    function again!(new, failed; mf6 = false)
        _start_with!(sol, new, step.kper)
        restart_timestep!(m, sol.solver, start)
        csv_again!(sol.csv)
        _start_outer!(s, sol, failed; switch = !mf6)
        mf6 && (sol.outer.krylov = _with_settings(sol.outer.krylov, _with(sol.outer.krylov.settings; goal = InnerGoal())))
        for _ in 1:sol.solver.settings.maxiter
            (_outer_iteration!(s, sol) || sol.outer.diverged) && break
        end
        return sol.outer.converged
    end
    # T9.23: first as without the solves with Jacobi.
    if sol.outer.quick
        _stop!(sol.jacobi)
        again!(kind, OuterResult(sol.outer; preconditioner = :jacobi)) && return true
    end
    if kind === :ilu0
        # The step before needed `:ilu0`; another repetition with it could be the same iterations: first as every other step.
        kind = sol.fallback = _primary(sol)
        again!(kind, OuterResult(sol.outer)) && return true
    end
    failed = OuterResult(sol.outer)
    @info "Time step $(step.kstp) of stress period $(step.kper) did not converge with the preconditioner $(failed.preconditioner) ($(sol.outer.kiter) outer iterations); repeating it with ilu0 (the listing file names such steps)" maxlog = 1
    converged = again!(:ilu0, failed; mf6 = true) && _confirmed!(sol, step.kstp)
    sol.gaveup = !converged
    return converged
end

# T9.25: the closures of IMS alone can accept heads that are far from the solution. After the last try: solve the equations of the final heads (or concentrations)
# further, with `:amg` or `:ilu0`. The change is the distance to their solution, in random models to two digits. When it is above the closures, it is applied and the equations are solved again, up to
# `CONFIRMED.passes` times; but not where a cell could dry or rewet, because cells could go on doing that. The step has converged if the last change is within `CONFIRMED`; if not, the result of the try is put back.
function _confirmed!(sol::SolutionRun, kstp::Integer)
    m, ps, state = sol.model, _solver!(sol.solvers, sol.solver, :amg), sol.outer
    x, n = _dependent(m), Int(m.conn.nodes)
    kept = (_formulation_state(m)..., x, (isnothing(_remainder(m)) ? () : (_remainder(m).low,))...)
    first = copy.(kept)
    check = OuterState(ps; others = [:ilu0], sol.solvers)
    closure, ok = state.dvclose * state.dscale, false
    for pass in 1:CONFIRMED.passes
        before = copy.(kept)
        formulate!(m; symmetric = ps.settings.symmetric, terms = false, jac = _newton(m))
        kw = (; kstp, diag = m.sys.diag, offdiag_id = m.offdiag_id, newton = _newton(m), colscale = _drains(m), tol = nothing)
        res = _inner_solve!(check, ps, m, check.krylov, false, kw)
        (change, _, _, _), _ = _mapreduce_loc!(ps.reducer, m.backend, _dxmax_function(m), _DXMAX_OPS, n, m.δ, _ibound(m), x)
        size = m isa GwfModel ? 1.0 : abs(_mapreduce!(ps.reducer, m.backend, _correction_size_term, _CORRECTION_SIZE_OPS, n, x, m.res, m.sys.diag, _ibound(m))[1])
        near, closures = max(closure, CONFIRMED.size * size), _rewets(m) ? CONFIRMED.rewet : CONFIRMED.closures
        far = max(near, m isa GwfModel ? closures * closure : min(closures * closure, CONFIRMED.concentration * size))
        solved = isfinite(change) && (res.converged || _reached(res))
        ok = solved && abs(change) <= far
        if !solved || abs(change) <= near || pass == CONFIRMED.passes || _converts(ps, m)
            copyto!.(kept, before)
            break
        end
        underrelax!(ps.ur, x, m.δ, _ibound(m), 1, change; converged = true, remainder = _remainder(m))
    end
    ok || copyto!.(kept, first)
    state.converged &= ok
    return ok
end

"""
    CONFIRMED

How far the result of the last try of a time step may be from the solution of its equations (`_confirmed!`): OUTER_DVCLOSE, or `size` times the largest concentration (heads: `size` m). Where the
iterations of the check do not get there, `closures` times OUTER_DVCLOSE (`rewet` times in a model with REWET), for concentrations at most `concentration` times the largest one. `passes`: the most iterations of the check.
"""
const CONFIRMED = (; closures = 10.0, rewet = 100.0, size = 1.0e-3, concentration = 1.0e-2, passes = 5)

# Whether the correction `m.δ` could dry a cell or make one wet again.
_rewets(::NumericalModel) = false
_rewets(m::GwfModel) = _wets(m) && m.wd.rewet
_converts(::PicardSolver, ::NumericalModel) = false
function _converts(ps::PicardSolver, m::GwfModel)
    (_wets(m) && !m.wd.rewet) || return _wets(m)
    return _mapreduce!(ps.reducer, m.backend, _drying_term, _MAXSCALE_OPS, Int(m.conn.nodes), m.h, m.δ, m.ibound, m.npf.cv.icelltype, m.npf.cv.botoff)[1] > 0
end
@inline _drying_term(::Type{Ta}, i, h, δ, ibound, icelltype, botoff) where {Ta} =
    @inbounds (ibound[i] > 0 && icelltype[i] != 0 && h[i] + δ[i] <= botoff[i] ? one(Ta) : zero(Ta), zero(Ta), zero(Ta), zero(Ta))

# T9.23: whether the outer iterations of the current step failed on what the residual takes from the last iteration
# (`_lags`): every inner solve met its closures, and the correction is still too large.
_nonlinear_failure(sol::SolutionRun) = _nonlinear_failure(sol.model, sol.outer)
_nonlinear_failure(m::NumericalModel, r::Union{OuterState, OuterResult}) = _lags(m) && r.unsolved == 0 && abs(r.hncg) > r.dvclose

function _outer_iterations!(s::Simulation, k::Integer)
    sol = s.sols[k]
    for _ in 1:sol.solver.settings.maxiter
        (solve(s, k) || sol.outer.diverged || sol.gaveup) && break
    end
    return sol.outer.converged
end

# T6.15: solution group `g` (SolutionGroup.f90 `sgp_ca`): its solutions one after the
# other; with MXITER > 1 the group's Picard loop, every solution solved again (from the
# heads of the previous pass: `gwf_ad` copies them into the old heads) until all converge
# in one pass, then once more for the output. Only the last pass's results and budgets
# are kept (the cumulative budget volumes of the other passes are undone).
function _solution_group!(s::Simulation, g::Integer)
    ks = [k for (k, sol) in enumerate(s.sols) if sol.group == g]
    isempty(ks) && return true
    mxiter = s.spec.solution_groups[g].mxiter
    if mxiter <= 1
        ok = true
        for k in ks
            ok &= _sln_ca!(s, k)
        end
        return ok
    end
    vs = reduce(vcat, (collect(s.sols[k].views) for k in ks))
    cum = [(copy(s.accs[v].cum_in), copy(s.accs[v].cum_out)) for v in vs]
    nres, nbud = length(s.results), length(s.budgets)
    function pass!()
        resize!(s.results, nres)
        resize!(s.budgets, nbud)
        for (v, (ci, co)) in zip(vs, cum)
            copyto!(s.accs[v].cum_in, ci)
            copyto!(s.accs[v].cum_out, co)
        end
        conv = true
        for k in ks
            conv &= _sln_ca!(s, k)
        end
        return conv
    end
    conv = false
    for _ in 1:mxiter
        (conv = pass!()) && break
    end
    # `sgp_ca`: after a converged Picard loop the time step is solved once more (output).
    conv && (conv = pass!())
    return conv
end

"""
    ModflowGPU.update(sim::Simulation) -> Bool

Run one full time step: [`prepare_time_step`](@ref), [`do_time_step`](@ref),
[`finalize_time_step`](@ref) (libmf6's `update`). Returns the result of
`finalize_time_step`: `false` when the step did not converge and the simulation has no
CONTINUE option.

Not exported, because CUDA.jl exports an `update` (for CUDA graphs) and
`using CUDA, ModflowGPU` would make `update` ambiguous: write `ModflowGPU.update`.

This is not `BasicModelInterface.update`, which throws a [`ConvergenceError`](@ref) in
that case and returns `nothing`.

# Example
```julia
sim = initialize("path/to/simulation")
ModflowGPU.update(sim) # the first time step
get_current_time(sim)  # the time at its end
```
"""
function update(s::Simulation)
    prepare_time_step(s)
    do_time_step(s)
    return finalize_time_step(s)
end

"""
    finalize_simulation(sim::Simulation; free = true) -> sim

End a simulation started with [`initialize`](@ref) (libmf6's `finalize`): close the
output files and, with `free` (the default), release the device memory of the model now
([`ModflowGPU.free_device_arrays!`](@ref)) rather than when the garbage collector runs.
This matters when another model on the same GPU allocates next.

Afterwards the simulation cannot be stepped, and with `free = true` not read either
([`get_value`](@ref) and [`get_value_ptr`](@ref) throw); device arrays obtained before
(`get_value_ptr(...; device = true)`) must not be used, while host mirrors keep their
last values. With `free = false` the model stays readable ([`run_simulation`](@ref)
returns it) and its memory is released by the garbage collector. A second call does
nothing.

[`ModflowGPU.finalize`](@ref) is the same function under its earlier name.

# Example
```julia
sim = initialize("path/to/simulation")
ModflowGPU.update(sim)
finalize_simulation(sim)
```
"""
function finalize_simulation(s::Simulation; free::Bool = true)
    s.stage === :freed && return s
    foreach(close, s.outputs)
    foreach(o -> isnothing(o) || close(o), s.obsonly)
    for sol in s.sols
        isnothing(sol.exobs) || close(sol.exobs)
        isnothing(sol.csv) || close(sol.csv)
    end
    s.stage = :finalized
    if free
        backend = get_backend(s.model)
        backend isa CPU || KernelAbstractions.synchronize(backend)
        for sol in s.sols
            free_device_arrays!((sol.model, sol.solver, sol.solvers, sol.outer, sol.exflows))
        end
        free_device_arrays!((s.accs, s.check, s.outputs, s.obsonly))
        s.stage = :freed
    end
    return s
end

"""
    ModflowGPU.finalize(sim::Simulation; free = true) -> sim

The same function as [`finalize_simulation`](@ref), under the name used before it was
exported. Not exported, because it would clash with `Base.finalize`; it is kept (not
deprecated) for code that calls `ModflowGPU.finalize`.
"""
const finalize = finalize_simulation

"""
    ModflowGPU.device_bound!(sim, address) -> device BOUND array

For coupling on the device: open the device BOUND array at `address`
(`"<model>/<package>/BOUND"`) for writing in the current time step, so that kernels of
the coupled model can write boundary values without a copy to the host. Allowed
only between `prepare_time_step` and `prepare_solve` (otherwise an `ArgumentError`).
Returns the engine array, as `get_value_ptr(sim, address; device = true)`: precision `T`,
`(ncol, maxbound)`, head-like columns as offsets from the reference of the record's cell
(`rrec`), multiplier applied. `prepare_solve` then checks the first `NBOUND` records of
every opened BOUND on the device (one kernel and one host-mapped flag per package): all
values finite, for RIV stage ≥ bottom and conductance ≥ 0 (`riv_ck`), and for CNC concentrations ≥ 0 (`cnc_ck`); a violation
throws an `MF6InputError` naming the first bad record. The written values are used by the
step and kept in later steps until new period data or a host write of BOUND replace them
(T6.9: a time series of the package rewrites only its own entries, and RCH/EVT records
moved to another cell keep their values), and are not seen by host reads of BOUND
(`get_value`, mirrors), which keep the values last set on the host. Writes into a device
BOUND that was not opened this way are not checked (the stepping API cannot see them).

Not exported: it is for code that writes device arrays in its own kernels.

# Example
```julia
prepare_time_step(sim)
bound = ModflowGPU.device_bound!(sim, "GWF/RIV-1/BOUND")   # (3, maxbound) on the device
my_stage_kernel!(bound, ...)   # write the stages (row 1) as offsets from the references
do_time_step(sim)
finalize_time_step(sim)
```
"""
function device_bound!(s::Simulation, address::AbstractString)
    _check_readable(s)
    parts = split(uppercase(address), '/')
    (length(parts) == 3 && parts[3] == "BOUND") ||
        throw(ArgumentError("device_bound!: \"$address\" is not a BOUND address (<model>/<package>/BOUND)"))
    s.stage === :prepared_time_step ||
        throw(ArgumentError("device_bound!: device BOUND writes are allowed only between prepare_time_step and prepare_solve (called after $(s.stage))"))
    arr = _variable(s, address).device(s)
    pkg = _package(s, parts[1], parts[2])
    any(p -> p === pkg, s.device_writes) || push!(s.device_writes, pkg)
    pkg.device_written = true
    return arr
end

# Whether record `i` of a device BOUND is acceptable (the device form of `check_records`
# for what ModflowCoupling writes; offsets compare as the absolute values do, since a
# record's head-like columns share one reference).
@inline function _finite_record(bound, i)
    ok = true
    for c in axes(bound, 1)
        ok &= isfinite(bound[c, i])
    end
    return ok
end
@inline _device_record_ok(::BoundaryKind, bound, i) = _finite_record(bound, i)
# With NOCHECK (T6.10) only the finite-value check, which is not an MF6 check.
_device_check_kind(pkg::BoundaryPackage{K}) where {K} = pkg.nocheck ? BoundaryKind{:NOCHECK}() : BoundaryKind{K}()
# `cnc_ck`
@inline _device_record_ok(::BoundaryKind{:CNC}, bound, i) = _finite_record(bound, i) && bound[1, i] >= zero(eltype(bound))
@inline _device_record_ok(::BoundaryKind{:RIV}, bound, i) =
    _finite_record(bound, i) && bound[1, i] >= bound[3, i] && bound[2, i] >= zero(eltype(bound))

@kernel function device_bound_check_kernel!(flag, @Const(bound), kind)
    i = @index(Global)
    @inbounds _device_record_ok(kind, bound, i) || (flag[1] = Int32(1))
end

# The flag of the device BOUND check: a host-mapped Int32 where the backend allows it
# (no copy to read it), else a device array.
function _check_flag(s::Simulation)
    isnothing(s.check) || return s.check
    backend = get_backend(s.model)
    mapped = host_mapped_zeros(backend, Int32, 1)
    s.check = isnothing(mapped) ? (KernelAbstractions.zeros(backend, Int32, 1), nothing) : mapped
    return s.check
end

# `prepare_solve`: check the device BOUND arrays opened with `device_bound!` in this step.
function _check_device_writes!(s::Simulation)
    isempty(s.device_writes) && return nothing
    backend = get_backend(s.model)
    flag, host = _check_flag(s)
    for pkg in s.device_writes
        pkg.nbound > 0 || continue
        isnothing(host) ? fill!(flag, Int32(0)) : (host[1] = Int32(0))
        device_bound_check_kernel!(backend, _WG)(flag, pkg.bound, _device_check_kind(pkg); ndrange = pkg.nbound)
        KernelAbstractions.synchronize(backend)
        bad = isnothing(host) ? Array(flag)[1] : host[1]
        bad == 0 || _device_bound_error(pkg)
    end
    empty!(s.device_writes)
    return nothing
end

# Error path: find the first bad record on the host and name it.
function _device_bound_error(pkg::BoundaryPackage{K}) where {K}
    bound = Array(pkg.bound)
    for i in 1:pkg.nbound
        _device_record_ok(_device_check_kind(pkg), bound, i) && continue
        rec = Float64.(bound[:, i])
        reason = !all(isfinite, rec) ? "non-finite value" :
            K === :CNC ? "CONCENTRATION IS LESS THAN ZERO" :
            rec[1] < rec[3] ? "RIVER STAGE IS LESS THAN RIVER BOTTOM" : "CONDUCTANCE IS LESS THAN ZERO"
        throw(MF6InputError(pkg.spec.file, 0, "$(pkg.spec.name): BOUND record $i written on the device: $reason (values as offsets: $(join(rec, ", ")))"))
    end
    return nothing
end

_check_readable(s::Simulation) = s.stage === :freed &&
    throw(ArgumentError("the simulation was finalized and its device memory freed (finalize_simulation(sim; free = false) keeps it readable)"))

_check_solution(s::Simulation, isol) = 1 <= isol <= length(s.sols) ||
    throw(ArgumentError("solution $isol: the simulation has $(length(s.sols)) solution(s) (SLN_1$(length(s.sols) > 1 ? " to SLN_$(length(s.sols))" : ""))"))

"""
    get_current_time(sim::Simulation) -> Float64

The simulation time at the end of the current time step (TDIS `totim`, in the model's
time units; 0 before the first [`prepare_time_step`](@ref)).

# Example
```julia
sim = initialize("path/to/simulation")
get_current_time(sim)   # 0.0
ModflowGPU.update(sim)
get_current_time(sim)   # the length of the first time step
```
"""
get_current_time(s::Simulation) = s.istep == 0 ? 0.0 : s.steps[s.istep].totim

"""
    get_start_time(sim::Simulation) -> Float64

The start time of the simulation: always 0.0, in the model's time units.
"""
get_start_time(::Simulation) = 0.0

"""
    get_end_time(sim::Simulation) -> Float64

The end time of the simulation: the sum of the stress-period lengths (TDIS PERLEN), in
the model's time units. Without ATS6 it is the end of the last time step as TDIS computes
it (equal to the sum up to rounding); with ATS6 (T6.16) the sum itself (MF6's
`totalsimtime`).

# Example
```julia
while get_current_time(sim) < get_end_time(sim)
    ModflowGPU.update(sim)
end
```
"""
get_end_time(s::Simulation) = !isnothing(s.clock) ? s.clock.totalsimtime : isempty(s.steps) ? 0.0 : last(s.steps).totim

"""
    get_time_step(sim::Simulation) -> Float64

The length of the current time step (TDIS `delt`, in the model's time units, as libmf6's
`get_time_step`; before the first step, that of the first step).

With adaptive time stepping (ATS6, T6.16) the length of a step is known only once
[`prepare_time_step`](@ref) has set it (from the outer iterations of the previous step), and
[`do_time_step`](@ref) shortens it when it retries a failed step: after `prepare_time_step`
this is the length the step is tried with, after `do_time_step` the length it was solved
with. Before the first step it is the first step's length as ATS6 starts it (DT0 within
DTMIN and DTMAX).
"""
get_time_step(s::Simulation) = s.istep > 0 ? s.steps[s.istep].delt : !isnothing(s.clock) ? peek_step(s.clock).delt :
    isempty(s.steps) ? 0.0 : s.steps[1].delt

# ---------------------------------------------------------------------------------------
# Addresses
# ---------------------------------------------------------------------------------------

"""
    get_var_address(sim::Simulation, var, component; subcomponent_name = "") -> String

The address of variable `var` of `component` (a model name, `"SLN_1"` or `"TDIS"`) and
an optional subcomponent (a package name), as libmf6's `get_var_address`: the names in
upper case, joined by `/`. The address is not checked; [`var_addresses`](@ref) lists the
valid ones.

# Example
```julia
get_var_address(sim, "bound", "gwf"; subcomponent_name = "riv-1")   # "GWF/RIV-1/BOUND"
get_var_address(sim, "x", "gwf")                                     # "GWF/X"
```
"""
get_var_address(::Simulation, var::AbstractString, component::AbstractString; subcomponent_name::AbstractString = "") =
    join(filter(!isempty, uppercase.([component, subcomponent_name, var])), "/")

_scalar(x) = [x]

_dis_names(m::NumericalModel) = _dis_names(m.spec)
function _dis_names(spec)
    names = Set(["DIS"])
    for p in spec.packages
        p.ftype in ("DIS6", "DISV6", "DISU6") && push!(names, uppercase(p.name))
    end
    return names
end

_tdis_step(s::Simulation) = s.istep > 0 ? s.steps[s.istep] : isnothing(s.clock) ? s.steps[1] : peek_step(s.clock)

_find_package(m::NumericalModel, name) = findfirst(p -> uppercase(p.spec.name) == name, m.packages)

# T6.6: the model `mname` (upper case) of the simulation (its view), or `nothing`.
_find_view(s::Simulation, mname) = (k = findfirst(v -> uppercase(_vname(v)) == mname, s.views); isnothing(k) ? nothing : s.views[k])

# The index in the packages of its solution's model (`_vmodel` of its view) of package
# `pname` of model `mname` (upper case), or `nothing`.
function _find_package(s::Simulation, mname, pname)
    v = _find_view(s, mname)
    isnothing(v) && return nothing
    m = _vmodel(v)
    i = findfirst(ip -> uppercase(m.packages[ip].spec.name) == pname, _vpackages(v))
    return isnothing(i) ? nothing : _vpackages(v)[i]
end

# T6.15: the package `pname` of model `mname` (upper case; it must exist).
_package(s::Simulation, mname, pname) = _vmodel(_find_view(s, mname)).packages[_find_package(s, mname, pname)]

# T6.15: the solution number of a component name `SLN_<k>`, or 0.
function _sln_index(s::Simulation, name)
    startswith(name, "SLN_") || return 0
    k = tryparse(Int, name[5:end])
    return (isnothing(k) || !(1 <= k <= length(s.sols))) ? 0 : k
end

# The variable at `address` (uppercase), or an error listing the supported addresses.
function _variable(s::Simulation, address::AbstractString)
    parts = split(uppercase(address), '/')
    T = s.T
    spc = _spc_source(s, uppercase(address))
    isnothing(spc) || return _spc_variable(spc...)
    # T6.6: a model of a multi-model solution; T6.15: the model of any solution.
    mv = length(parts) in (2, 3) ? _find_view(s, parts[1]) : nothing
    mv isa ModelView && return _view_variable(s, mv, address, parts)
    m = isnothing(mv) ? s.model : mv
    mname = isnothing(mv) ? "" : uppercase(m.spec.name)
    # T9.3: concentrations have no reference values.
    r = m isa GwfModel ? m.setup.r : nothing
    ksol = length(parts) == 2 ? _sln_index(s, parts[1]) : 0
    if ksol > 0
        parts[2] == "MXITER" && return _Variable(s -> _scalar(Int32(s.sols[ksol].solver.settings.maxiter)), nothing, nothing, "-")
    elseif length(parts) == 2 && parts[1] == "TDIS"
        step = _tdis_step
        v = parts[2]
        v == "DELT" && return _Variable(s -> _scalar(get_time_step(s)), nothing, nothing, "T")
        v == "TOTIM" && return _Variable(s -> _scalar(get_current_time(s)), nothing, nothing, "T")
        v == "PERTIM" && return _Variable(s -> _scalar(s.istep == 0 ? 0.0 : step(s).pertim), nothing, nothing, "T")
        v == "KPER" && return _Variable(s -> _scalar(Int32(s.istep == 0 ? 0 : step(s).kper)), nothing, nothing, "-")
        v == "KSTP" && return _Variable(s -> _scalar(Int32(s.istep == 0 ? 0 : step(s).kstp)), nothing, nothing, "-")
        v == "NPER" && return _Variable(s -> _scalar(Int32(nper(s.spec.tdis))), nothing, nothing, "-")
    elseif length(parts) == 2 && parts[1] == mname
        v = parts[2]
        if m isa TransportModel
            v == "X" && return _Variable(_ -> dependent_values(m), (_, x) -> _copy_values!(m.c, T.(vec(x))), _ -> m.c, "M/L3")
            v == "XOLD" && return _Variable(_ -> Float64.(Array(m.cold)), nothing, _ -> m.cold, "M/L3")
            v == "IBOUND" && return _Variable(_ -> Array(m.status.ibound), nothing, _ -> m.status.ibound, "-")
            v = ""
        end
        v == "X" && return _Variable(
            _ -> absolute_heads(m),
            (_, x) -> copyto!(m.h, T.(to_offsets(r, vec(x)))),
            _ -> m.h, "L",
        )
        v == "XOLD" && return _Variable(_ -> r .+ Float64.(Array(m.hold)), nothing, _ -> m.hold, "L")
        v == "HREF" && return _Variable(_ -> copy(r), nothing, _ -> r, "L")
        v == "IBOUND" && return _Variable(_ -> copy(m.ibound_host), nothing, _ -> m.ibound, "-")
    elseif length(parts) == 3 && parts[1] == mname && parts[2] in _dis_names(m)
        c = m.conn
        v = parts[3]
        v == "NODEUSER" && return _Variable(_ -> copy(c.nodeuser), nothing, nothing, "-")
        v == "NODEREDUCED" && return _Variable(_ -> copy(c.nodereduced), nothing, nothing, "-")
        v == "TOP" && return _Variable(_ -> copy(c.top), nothing, nothing, "L")
        v == "BOT" && return _Variable(_ -> copy(c.bot), nothing, nothing, "L")
        v == "AREA" && return _Variable(_ -> copy(c.area), nothing, nothing, "L2")
        v == "NODES" && return _Variable(_ -> _scalar(Int32(c.nodes)), nothing, nothing, "-")
        v == "NODESUSER" && return _Variable(_ -> _scalar(Int32(c.nodesuser)), nothing, nothing, "-")
    elseif length(parts) == 3 && parts[1] == mname && !isnothing(_find_package(m, parts[2]))
        pkg = let ip = _find_package(m, parts[2])
            _ -> m.packages[ip]
        end
        v = parts[3]
        v == "BOUND" && return _Variable(
            s -> copy(bound_user!(pkg(s))),
            (s, x) -> (copyto!(pkg(s).bound_user, x); set_bound!(pkg(s), isnothing(r) ? m.conn.bot : r)),
            s -> pkg(s).bound, "-", s -> pkg(s).bound_version, s -> bound_user!(pkg(s)),
        )
        # T9.11: the only column of BOUND as a vector, under libmf6's name.
        v == _vector_name(pkg(s)) && return _Variable(
            s -> vec(copy(bound_user!(pkg(s)))),
            (s, x) -> (copyto!(pkg(s).bound_user, x); set_bound!(pkg(s), m.conn.bot)),
            s -> vec(pkg(s).bound), v == "TSPVAR" ? "M/L3" : "M/T", s -> pkg(s).bound_version, s -> vec(bound_user!(pkg(s))),
        )
        v == "AUXVAR_IDM" && !isempty(pkg(s).spec.auxnames) && return _aux_variable(m, _find_package(m, parts[2]), isnothing(r) ? m.conn.bot : r)
        v == "NODELIST" && return _Variable(
            s -> copy(pkg(s).nodelist_host), nothing, s -> pkg(s).nodelist, "-", s -> pkg(s).bound_version, s -> pkg(s).nodelist_host,
        )
        v == "SIMVALS" && return _Variable(s -> Float64.(Array(pkg(s).simvals)), nothing, s -> pkg(s).simvals, isnothing(r) ? "M/T" : "L3/T")
        v == "NBOUND" && return _Variable(s -> _scalar(Int32(pkg(s).nbound)), nothing, nothing, "-")
        v == "MAXBOUND" && return _Variable(s -> _scalar(Int32(length(pkg(s).nodelist_host))), nothing, nothing, "-")
    end
    throw(ArgumentError("unknown address \"$address\"; supported: $(join(var_addresses(s), ", "))"))
end

# T9.14: the auxiliary variables of package `ip` of `m` (BoundaryPackageExt.f90 `bnd_ext_allocate_arrays`), used at once: by the MULTIPLIER, BUY6 and SSM6.
_aux_variable(m, ip, r) = _Variable(
    _ -> aux_values(m.packages[ip]),
    (_, x) -> (set_aux!(m.packages[ip], x, r); m isa GwfModel && !isnothing(m.buy) && buy_records!(m.buy, ip, m.packages[ip], r)),
    nothing, "-",
)

# gwt-cnc.f90, gwt-src.f90: the name of the array with the values of a transport package. (BOUND exists too in libmf6 6.8.2, but stays 0.)
_vector_name(::BoundaryPackage) = nothing
_vector_name(::BoundaryPackage{:CNC}) = "TSPVAR"
_vector_name(::BoundaryPackage{:SRC}) = "SMASSRATE"

# To the device; `dest` can be the part of a model in the arrays of its solution.
_copy_values!(dest::AbstractVector, x::Vector) = copyto!(dest, x)
_copy_values!(dest::SubArray, x::Vector) = copyto!(parent(dest), first(only(parentindices(dest))), x, 1, length(x))

# T9.11: the concentrations of the SPC6 files of model `v` by address. List input is read into the input context of SSM6: `SSM-SPC<n>`, `n` the number of the
# record in FILEINPUT (Mf6FileKeystring.f90). Array input into `DBLVEC` of `SPC-<ip>`, `ip` the number of the flow package (tsp-ssm.f90 `set_ssmivec`).
_spc_addresses(v) = _spc_addresses(v, _vmodel(v))
_spc_addresses(v, ::NumericalModel) = Pair{String, SsmPackage}[]
function _spc_addresses(v, m::TransportModel)
    a = Pair{String, SsmPackage}[]
    isnothing(m.spec.ssm) && return a
    name, records = uppercase(m.spec.name), [x.package for x in m.spec.ssm.sources if !isnothing(x.spc)]
    for (ip, src) in enumerate(m.sources)
        isnothing(src.spc) && continue
        n = findfirst(==(src.flows.name), records)
        push!(a, (src.spc.spec.readasarrays ? "$name/SPC-$ip/DBLVEC" : "__INPUT__/$name/SSM-SPC$n/$(uppercase(String(dependent_name(m.spec))))") => src)
    end
    return a
end

# The model and the source of an address (upper case) of SPC6 concentrations, or `nothing`.
function _spc_source(s::Simulation, address)
    occursin("SPC", address) || return nothing
    for v in s.views, (a, src) in _spc_addresses(v)
        a == address && return _vmodel(v), src
    end
    return nothing
end

function _spc_variable(m::TransportModel, src::SsmPackage)
    spc = src.spc
    function set(s, x)
        copyto!(spc.values, x)
        spc.stale = true
        # `prepare_solve` has sent the values of the step already.
        s.stage in (:prepared_solve, :solving) && _solves(s.sols[s.isol].model, m) && spc_sync!(spc, src.flows, src.mixed)
        return nothing
    end
    return _Variable(_ -> copy(spc.values), set, _ -> vec(spc_sync!(spc, src.flows, src.mixed).conc), "M/L3")
end
_solves(a::NumericalModel, m::TransportModel) = a === m
_solves(a::TransportSolution, m::TransportModel) = any(p -> p === m, a.parts)

# The name of the model in an address split at `/`.
_address_model(parts) = first(parts) == "__INPUT__" ? parts[2] : first(parts)

# T6.6: the variables of model `v` of a multi-model solution: its slice of the merged
# model's arrays (`X`, `XOLD`, `IBOUND`: device views), its own grid and packages. NODELIST
# holds the model's reduced nodes on the host and the solution's on the device.
function _view_variable(s::Simulation, v::ModelView, address::AbstractString, parts)
    T = s.T
    mm = _vmodel(v)
    rg = _vrange(v)
    off = _voffset(v)
    r = _vsetup(v).r
    nn = length(rg)
    if length(parts) == 2
        x = parts[2]
        x == "X" && return _Variable(
            s -> absolute_heads(v),
            (_, xs) -> copyto!(mm.h, off + 1, T.(to_offsets(r, vec(xs))), 1, nn),
            _ -> view(mm.h, rg), "L",
        )
        x == "XOLD" && return _Variable(_ -> r .+ Float64.(Array(mm.hold)[rg]), nothing, _ -> view(mm.hold, rg), "L")
        x == "HREF" && return _Variable(_ -> copy(r), nothing, _ -> r, "L")
        x == "IBOUND" && return _Variable(_ -> mm.ibound_host[rg], nothing, _ -> view(mm.ibound, rg), "-")
    elseif parts[2] in _dis_names(_vspec(v))
        c = _vconn(v)
        x = parts[3]
        x == "NODEUSER" && return _Variable(_ -> copy(c.nodeuser), nothing, nothing, "-")
        x == "NODEREDUCED" && return _Variable(_ -> copy(c.nodereduced), nothing, nothing, "-")
        x == "TOP" && return _Variable(_ -> copy(c.top), nothing, nothing, "L")
        x == "BOT" && return _Variable(_ -> copy(c.bot), nothing, nothing, "L")
        x == "AREA" && return _Variable(_ -> copy(c.area), nothing, nothing, "L2")
        x == "NODES" && return _Variable(_ -> _scalar(Int32(c.nodes)), nothing, nothing, "-")
        x == "NODESUSER" && return _Variable(_ -> _scalar(Int32(c.nodesuser)), nothing, nothing, "-")
    else
        ip = _find_package(s, parts[1], parts[2])
        if !isnothing(ip)
            pkg = _ -> mm.packages[ip]
            x = parts[3]
            x == "BOUND" && return _Variable(
                s -> copy(bound_user!(pkg(s))),
                (s, xs) -> (copyto!(pkg(s).bound_user, xs); set_bound!(pkg(s), mm.setup.r)),
                s -> pkg(s).bound, "-", s -> pkg(s).bound_version, s -> bound_user!(pkg(s)),
            )
            x == "AUXVAR_IDM" && !isempty(pkg(s).spec.auxnames) && return _aux_variable(mm, ip, mm.setup.r)
            x == "NODELIST" && return _Variable(
                s -> Int32[n > 0 ? n - off : n for n in pkg(s).nodelist_host], nothing, s -> pkg(s).nodelist, "-",
            )
            x == "SIMVALS" && return _Variable(s -> Float64.(Array(pkg(s).simvals)), nothing, s -> pkg(s).simvals, "L3/T")
            x == "NBOUND" && return _Variable(s -> _scalar(Int32(pkg(s).nbound)), nothing, nothing, "-")
            x == "MAXBOUND" && return _Variable(s -> _scalar(Int32(length(pkg(s).nodelist_host))), nothing, nothing, "-")
        end
    end
    throw(ArgumentError("unknown address \"$address\"; supported: $(join(var_addresses(s), ", "))"))
end

"""
    var_addresses(sim::Simulation) -> Vector{String}

Every address that [`get_value`](@ref), [`get_value_ptr`](@ref) and the BMI accept, as
libmf6 names them, for a model `<model>` with stress packages `<package>`:

- `<model>/X`, `XOLD` (heads now and at the end of the previous step), `HREF` (the
  per-cell reference heads), `IBOUND`; for a transport model (T9.3) `X` and `XOLD` are
  concentrations and there is no `HREF`;
- `<model>/DIS/NODEUSER`, `NODEREDUCED`, `TOP`, `BOT`, `AREA`, `NODES`, `NODESUSER`;
- `<model>/<package>/BOUND`, `NODELIST`, `SIMVALS` (simulated flows), `NBOUND`,
  `MAXBOUND`; for a transport model (T9.11) also `TSPVAR` of a CNC6 and `SMASSRATE` of a SRC6 package: the
  values of BOUND as a vector, the name that libmf6 uses for them;
- `<model>/<package>/AUXVAR_IDM` (T9.14) of a package with auxiliary variables: their values `(naux, maxbound)`, in the order of the
  AUXILIARY option (a density or concentration for BUY6 or SSM6, a multiplier);
- `__INPUT__/<model>/SSM-SPC<n>/CONCENTRATION` (T9.11): the concentrations of an SPC6 file with list input, by record of the flow
  package (length MAXBOUND of the file); `n` is the number of the file in the FILEINPUT block of SSM6. With READASARRAYS
  `<model>/SPC-<i>/DBLVEC`, one value per cell of a layer; `i` is the number of the flow package in the flow model;
- `SLN_1/MXITER` and `TDIS/DELT`, `TOTIM`, `PERTIM`, `KPER`, `KSTP`, `NPER`.

With several models in the solution (T6.6) the model addresses are there for every model
(`<model>` its name); with several solutions (T6.15) for the models of every solution, and
`SLN_<k>/MXITER` for every solution `k`. The device arrays of `X`, `XOLD` and `IBOUND` (`get_value_ptr(...;
device = true)`) are then views of the solution's arrays, and the device NODELIST holds the
solution's node numbers (the host NODELIST the model's).

The writable ones are listed by [`input_addresses`](@ref).

# Example
```julia
sim = initialize("path/to/simulation")
filter(contains("/RIV"), var_addresses(sim))
```
"""
function var_addresses(s::Simulation)
    a = String[]
    for mv in s.views
        mn = uppercase(_vname(mv))
        append!(a, ["$mn/$v" for v in (_vmodel(mv) isa TransportModel ? ("X", "XOLD", "IBOUND") : ("X", "XOLD", "HREF", "IBOUND"))])
        append!(a, ["$mn/DIS/$v" for v in ("NODEUSER", "NODEREDUCED", "TOP", "BOT", "AREA", "NODES", "NODESUSER")])
        for ip in _vpackages(mv)
            p = _vmodel(mv).packages[ip]
            append!(a, ["$mn/$(uppercase(p.spec.name))/$v" for v in ("BOUND", "NODELIST", "SIMVALS", "NBOUND", "MAXBOUND")])
            isempty(p.spec.auxnames) || push!(a, "$mn/$(uppercase(p.spec.name))/AUXVAR_IDM")
            isnothing(_vector_name(p)) || push!(a, "$mn/$(uppercase(p.spec.name))/$(_vector_name(p))")
        end
        append!(a, first.(_spc_addresses(mv)))
    end
    append!(a, ["SLN_$k/MXITER" for k in eachindex(s.sols)])
    append!(a, ["TDIS/$v" for v in ("DELT", "TOTIM", "PERTIM", "KPER", "KSTP", "NPER")])
    return a
end

"""
    input_addresses(sim::Simulation) -> Vector{String}

The addresses that [`set_value`](@ref) accepts (and whose [`get_value_ptr`](@ref) mirrors
may be written): `"<model>/X"`, `"<model>/<package>/BOUND"` and `AUXVAR_IDM` of every stress package and, for transport models, `TSPVAR`, `SMASSRATE` and
the concentrations of SPC6 files.
"""
input_addresses(s::Simulation) = filter(a -> !isnothing(_variable(s, a).set), var_addresses(s))

"""
    get_value_ptr(sim::Simulation, address; device = false) -> Array

A host array that mirrors the variable at `address` (see [`var_addresses`](@ref)), as
libmf6's `get_value_ptr`. Values are Float64 with absolute heads (in the model's length
units), indices Int32; BOUND is `(ncol, maxbound)`, with the values before the MULTIPLIER
auxiliary variable is applied.

The same array is returned on every call and stays valid until
[`finalize_simulation`](@ref). It is a copy of the engine data, filled when it is created
and refreshed at the end of [`prepare_time_step`](@ref), [`prepare_solve`](@ref) and
[`finalize_solve`](@ref). Writes into the mirror of `X` or `BOUND` are sent to the device
at the next `prepare_time_step` or `prepare_solve`; writes between `prepare_solve` and
`finalize_solve` are discarded with a warning (use [`set_value`](@ref) there).

With `device = true`: the engine array itself, on the device (values in the precision `T`
of the simulation, indices Int32), with head-like values as offsets from `"<model>/HREF"` and BOUND with the
multiplier applied; only for `X`, `XOLD`, `HREF`, `IBOUND`, `BOUND`, `NODELIST`,
`SIMVALS` (`HREF` is the host Float64 vector of the references) and, for transport models, `TSPVAR`, `SMASSRATE` and the
concentrations of SPC6. No mirror is made. The device array of SPC6 concentrations may be written between `prepare_time_step` and
`prepare_solve`; it is not checked, and what is in it stays until period data, a time series or a write on the host replaces it.
Fetch it in every step: with array input and FMI6 files it can be another array.
Write a device BOUND only through [`ModflowGPU.device_bound!`](@ref).

# Example
```julia
heads = get_value_ptr(sim, "GWF/X")          # updated by every time step
riv = get_value_ptr(sim, "GWF/RIV-1/BOUND")  # stage, cond, rbot per river cell
prepare_time_step(sim)
riv[1, :] .+= 0.1                            # raise the stages for this step
do_time_step(sim)
finalize_time_step(sim)
```
"""
function get_value_ptr(s::Simulation, address::AbstractString; device::Bool = false)
    _check_readable(s)
    var = _variable(s, address)
    if device
        isnothing(var.device) && throw(ArgumentError("get_value_ptr: \"$address\" has no device array (use device = false)"))
        return var.device(s)
    end
    key = uppercase(address)
    mir = get!(() -> _Mirror(s, var), s.mirrors, key)
    return mir.host
end

"""
    get_value(sim::Simulation, address) -> Array
    get_value(sim::Simulation, address, dest) -> dest

A new host array (or `dest`, filled) with the current value of the variable at `address`
(see [`var_addresses`](@ref)), read from the engine now. Values are as in
[`get_value_ptr`](@ref): Float64 with absolute heads, Int32 indices; scalars are
one-element vectors.

# Example
```julia
h = get_value(sim, "GWF/X")                     # heads per model node
q = get_value(sim, "GWF/RIV-1/SIMVALS")         # river flows of the last step
kper = only(get_value(sim, "TDIS/KPER"))
```
"""
get_value(s::Simulation, address::AbstractString) = (_check_readable(s); _variable(s, address).get(s))
get_value(s::Simulation, address::AbstractString, dest::AbstractArray) = copyto!(dest, get_value(s, address))

"""
    set_value(sim::Simulation, address, values) -> sim

Set the variable at `address` (one of [`input_addresses`](@ref)) and send it to the
device now. `X` takes absolute heads per model node (cells with IDOMAIN > 0); `BOUND`
takes `(ncol, maxbound)` values (or the same values flattened), before the MULTIPLIER
auxiliary variable, with head-like columns (stage, head, elevation) absolute, in the model's units. A host mirror of
the address ([`get_value_ptr`](@ref)) is updated as well. The values are used from the
next solve until new period data for the package replaces them.

# Example
```julia
prepare_time_step(sim)
bound = get_value(sim, "GWF/WEL-1/BOUND")
bound[1, :] .= -100.0                   # pumping rate of every well
set_value(sim, "GWF/WEL-1/BOUND", bound)
do_time_step(sim)
finalize_time_step(sim)
```
"""
function set_value(s::Simulation, address::AbstractString, values::AbstractArray)
    _check_readable(s)
    var = _variable(s, address)
    isnothing(var.set) && throw(ArgumentError("set_value: \"$address\" is read-only"))
    cur = var.get(s)
    length(values) == length(cur) || throw(DimensionMismatch("set_value: $(length(values)) values for \"$address\" of length $(length(cur))"))
    copyto!(cur, Float64.(vec(values)))
    var.set(s, cur)
    # T9.11: another try from the start of the step would not have the values that a coupled model sets from one outer iteration to the next, nor its first heads.
    (s.stage === :solving || s.stage === :prepared_solve && endswith(uppercase(address), "/X")) && (s.sols[s.isol].start = nothing)
    mir = get(s.mirrors, uppercase(address), nothing)
    if !isnothing(mir)
        copyto!(mir.host, cur)
        isnothing(var.version) ? copyto!(mir.synced, cur) : (mir.version[] = var.version(s))
    end
    return s
end

function _push_mirrors!(s::Simulation)
    isempty(s.mirrors) && return nothing
    @timed_section :mirrors _push_mirrors_all!(s)
    return nothing
end

# Whether two host arrays hold the same bits (a memcmp for bits types; -0.0 and 0.0
# differ, which only costs an unneeded push).
function _same_bits(a::Array{T}, b::Array{T}) where {T}
    size(a) == size(b) || return false
    isbitstype(T) || return isequal(a, b)
    return GC.@preserve a b ccall(:memcmp, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t), a, b, sizeof(a)) == 0
end
_same_bits(a, b) = isequal(a, b)

# The value a mirror was last synchronised with (versioned: the engine array, unless the
# engine changed since; then `nothing`).
function _synced_value(s::Simulation, mir::_Mirror)
    var = mir.var
    isnothing(var.version) && return mir.synced
    return var.version(s) == mir.version[] ? var.source(s) : nothing
end

# Send the writable mirrors that were written since the last synchronisation (dirty: they
# differ from the synchronised value). A versioned mirror whose engine value changed
# outside the API (no stepping call in between) is not pushed; the next pull replaces it.
function _push_mirrors_all!(s::Simulation)
    for mir in values(s.mirrors)
        isnothing(mir.var.set) && continue
        ref = _synced_value(s, mir)
        (isnothing(ref) || _same_bits(mir.host, ref)) && continue
        mir.var.set(s, mir.host)
        if isnothing(mir.var.version)
            copyto!(mir.synced, mir.host)
        else
            mir.version[] = mir.var.version(s)
        end
    end
    return nothing
end

# `lost = true` (finalize_solve): warn about writes into a writable mirror since
# `prepare_solve`, which the refresh discards (they are not sent during the outer iterations).
function _pull_mirrors!(s::Simulation; lost::Bool = false)
    isempty(s.mirrors) && return nothing
    @timed_section :mirrors _pull_mirrors_all!(s, lost)
    return nothing
end

#
# Versioned mirrors are refreshed only when the engine value changed (new period data, a
# write) or, with `lost`, when the mirror was written: no copy otherwise.
function _pull_mirrors_all!(s::Simulation, lost::Bool)
    for (key, mir) in s.mirrors
        var = mir.var
        ref = _synced_value(s, mir)
        dirty = lost && !isnothing(ref) && !_same_bits(mir.host, ref)
        lost && !isnothing(var.set) && dirty &&
            @warn "\"$key\" was written through get_value_ptr after prepare_solve; the write is discarded (write before prepare_solve, or use set_value)"
        if isnothing(var.version)
            v = var.get(s)
            copyto!(mir.host, v)
            copyto!(mir.synced, v)
        elseif isnothing(ref) || dirty
            copyto!(mir.host, var.source(s))
            mir.version[] = var.version(s)
        end
    end
    return nothing
end
