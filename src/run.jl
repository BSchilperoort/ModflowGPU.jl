# Running a simulation: `run_simulation(simdir)`, alias `ModflowGPU.run` (the time loop of MF6's `Sim`, with
# `tdis_set_timestep`, `sln_ca` and `gwf_ot` per step), on the stepping API (src/stepping.jl).

"""
    RunResult

What [`run_simulation`](@ref) returns. Fields:

- `converged::Bool`: every time step converged;
- `heads::Vector{Float64}`: the absolute heads at the end of the run, per model node
  (cells with IDOMAIN > 0, in MF6's reduced node order), in the model's length units; with
  several models (T6.6) the nodes of every model, one model after the other in the order
  of the solution (`models[k].nodes` gives each model's range); T6.15: with several
  solutions the models of solution 1, then those of solution 2, ...; T9.3: a transport
  model has its concentrations here;
- `steps::Vector{StepResult}`: per time step its [`StepResult`](@ref) (time, iterations;
  T6.15: one per solution and time step); T6.16: with adaptive time stepping (ATS6) the
  steps taken, and in `retried` the tries of time steps that did not converge and were
  retried with a shorter step (empty without ATS6);
- `budgets::Vector{ModelBudget}`: per time step the volumetric (transport model: mass) budget
  ([`ModelBudget`](@ref)); with several models one per model and time step (in the order
  of `models`; `ModelBudget.model` is the model's name);
- `head_file`, `budget_file`, `listing_file`: the paths of the output files (`""` when
  not written); with several models those of the first model;
- `obs_files`: the paths of the observation output files (OBS6 `CONTINUOUS FILEOUT`; the
  model's, then the stress packages'), empty without observations or output; read them
  with [`read_observations`](@ref); with several models those of every model, then those
  of the GWF-GWF exchanges;
- `csv_files`: the paths of the CSV files (T6.17: IMS `CSV_OUTER_OUTPUT` and
  `CSV_INNER_OUTPUT`, OC `BUDGETCSV`, WEL `AUTO_FLOW_REDUCE_CSV`; written in every run, as
  MF6 does), empty when the input asks for none;
- `models`: per model (T6.6; one entry for a single model) a `NamedTuple` with `name`,
  `nodes` (its range in `heads`), `head_file`, `budget_file`, `listing_file`,
  `obs_files` and `grb_file` (T6.9: the binary grid file, `""` with NOGRB or without
  output);
- `T`, `Ts`, `Tp`: the precision types used (see [`resolve_precision`](@ref));
- `model`: the model, still on the device (internal; with several models the merged model
  of the solution, with several solutions that of the first; its memory is released by
  the garbage collector).

# Example
```julia
result = run_simulation("path/to/simulation")
result.converged
result.budgets[end].terms   # budget terms of the last time step

# several models (e.g. a parent and a child grid connected by a GWF-GWF exchange):
[(m.name, m.head_file) for m in result.models]
child = result.models[2]
result.heads[child.nodes]                                 # its final heads
filter(b -> b.model == child.name, result.budgets)        # its budgets
```
"""
struct RunResult{M <: NumericalModel}
    model::M
    T::Type
    Ts::Type
    Tp::Type
    steps::Vector{StepResult}
    budgets::Vector{ModelBudget}
    heads::Vector{Float64}
    converged::Bool
    head_file::String
    budget_file::String
    listing_file::String
    obs_files::Vector{String}
    models::Vector{NamedTuple{(:name, :nodes, :head_file, :budget_file, :listing_file, :obs_files, :grb_file), Tuple{String, UnitRange{Int}, String, String, String, Vector{String}, String}}}
    csv_files::Vector{String}
    retried::Vector{StepResult}
end

"""
    ConvergenceError(kper, kstp, iterations, hint = "")

Thrown by [`run_simulation`](@ref) (and `BasicModelInterface.update`) when time step
`kstp` of stress period `kper` did not converge within OUTER_MAXIMUM (`iterations` outer
iterations) and the simulation has no CONTINUE option. `hint` says which settings to try. As MF6, the run stops after writing
the output of that step.

# Example
```julia
try
    run_simulation("path/to/simulation")
catch e
    e isa ConvergenceError || rethrow()
    @warn "stopped in stress period \$(e.kper), time step \$(e.kstp)"
end
```
"""
struct ConvergenceError <: Exception
    kper::Int
    kstp::Int
    iterations::Int
    hint::String
end

ConvergenceError(kper, kstp, iterations) = ConvergenceError(kper, kstp, iterations, "")

Base.showerror(io::IO, e::ConvergenceError) = print(
    io, "ConvergenceError: the solution did not converge in time step ", e.kstp, " of stress period ", e.kper,
    " (", e.iterations, " outer iterations); add CONTINUE to the mfsim.nam OPTIONS to continue", isempty(e.hint) ? "" : ". ", e.hint,
)

# What to try after a step that did not converge (T9.16): what helps the MF6 examples that converge in
# mf6 with their own solver settings, but not here with the defaults (docs/dev/precision.md).
function _convergence_hint(s::Simulation)
    k = something(findfirst(r -> !isnothing(r) && !r.outer.converged, s.stepres), 1)
    _cannot_converge(s.sols[k].model) && return "XT3D counts the concentration -1e30 of a dry cell next to a GWT6-GWT6 exchange, as MODFLOW 6 does. What may help: XT3D_OFF in the DSP6 packages, or the models as one"
    st = active_solver(s.sols[k]).settings
    r = isnothing(s.stepres[k]) ? nothing : s.stepres[k].outer
    tried = Symbol[]
    while !isnothing(r)
        # Every change goes to or from AMG (`takeover`), but on a row of cells.
        between = r.switched > 0 && r.first_preconditioner !== :tridiagonal ? (:amg,) : ()
        prepend!(tried, (r.first_preconditioner, between..., r.preconditioner))
        r = r.failed
    end
    unique!(tried)
    what = String[]
    s.T === Float32 && push!(what, "precision = :mixed")
    # T9.23: another linear solver does not help.
    if !isnothing(s.stepres[k]) && _nonlinear_failure(s.sols[k].model, s.stepres[k].outer)
        append!(what, ["shorter time steps", "a larger OUTER_DVCLOSE or OUTER_MAXIMUM"])
        return "All linear solves converged, but not the outer iterations of the limiter (TVD, UTVD), the sorption, the zero-order decay or XT3D_RHS. What may help: " * join(what, ", ")
    end
    (st.krylov.preconditioner === :amg || :amg in tried) || push!(what, "preconditioner = :amg")
    # The perched flow is in the row of the cell below only: the matrix is not symmetric.
    st.symmetric && _drains(s.sols[k].model) && push!(what, "LINEAR_ACCELERATION BICGSTAB (PERCHED makes the matrix nonsymmetric)")
    push!(what, "a larger INNER_MAXIMUM or OUTER_MAXIMUM")
    both = length(tried) > 1 ? "Tried with the preconditioners $(join(tried, ", ", " and ")). " : ""
    return both * "What may help: " * join(what, ", ")
end

"""
    run_simulation(simdir::AbstractString; kwargs...) -> RunResult
    run_simulation(spec::SimulationSpec; kwargs...) -> RunResult

Run the MF6 simulation in directory `simdir` (the directory with `mfsim.nam`), or a
loaded or built [`SimulationSpec`](@ref), from start to end. Each IMS solution of the
simulation has one GWF model, or several connected by GWF6-GWF6 exchanges (T6.6; solved as
one system, as MF6 does), or one GWT model (T9.3) with the flows of its GWF6-GWT6 exchange
or of the files in FMI6; several solutions (T6.15) are solved one after the other in
every time step. Each time step applies the stress-period data, solves the
heads with the outer (Picard) iterations, computes flows and the budget, and writes the
output that the OC package of each model asks for: the head file, the budget file and the
model listing file (budget tables), under the names given in the input.

Keywords:
- `backend = CPU()`: the KernelAbstractions backend, e.g. from [`select_backend`](@ref);
- `precision = :auto`: a precision preset, see [`resolve_precision`](@ref) (`:auto` is
  `:mixed` on backends with Float64, else `:single`);
- `outdir = simdir`: the directory for the output files (`spec.simdir` for a spec); a
  directory inside the one named by the environment variable `REFERENCE_DIR` (the MF6
  reference runs of the parity tests) is an `ArgumentError`;
- `write_output = true`: `false` writes no head, budget, grid or listing files (T6.9:
  the OBS6 observation files are written in every run, as MF6 does; T6.17: so are the
  CSV files);
- `closures = nothing`: a `NamedTuple` that overrides IMS settings, with any of
  `outer_dvclose`, `outer_maximum`, `inner_dvclose`, `inner_rclose`, `inner_maximum`
  (closures in the model's units); in `:single`, closures below what Float32 can reach
  are raised (logged);
- `preconditioner = :auto`: the linear-solver preconditioner, replacing the ILU0, MILU0
  or ILUT of IMS (a ModflowGPU option, not in MF6 input): `:auto` (`:mc_ilu0`,
  or a direct solve on rows of cells without branches; inner solves go on to 0.05 times the
  closures, `:amg` takes over where they need too many iterations, and a time step that does
  not converge is solved once more with `:ilu0`, see [`do_time_step`](@ref)),
  `:jacobi`, `:chebyshev`, `:mc_sgs`, `:mc_ilu0`, `:ilu0` or `:amg`;
- `precond_options = (;)`: keywords for the preconditioner: `degree` for `:chebyshev`,
  `relax` for `:mc_sgs`, `:mc_ilu0` and `:ilu0`, the AMG options for `:amg` (developer notes,
  docs/dev/mf6_notes.md).

Returns a [`RunResult`](@ref) with the heads, the budgets and the iteration counts. A
time step that does not converge throws a [`ConvergenceError`](@ref) after writing its
output, unless the simulation has the CONTINUE option. Invalid or unsupported input
throws an [`ModflowGPU.MF6InputError`](@ref) or an [`MF6UnsupportedError`](@ref) before
anything runs.

[`ModflowGPU.run`](@ref) is the same function under its earlier name.

# Example
```julia
using ModflowGPU
backend = select_backend("auto")
result = run_simulation("path/to/simulation"; backend)
result.converged

# on a GPU without Float64, or to save memory:
result = run_simulation("path/to/simulation"; backend, precision = :single)
```
"""
function run_simulation(
        simdir::AbstractString; backend::Backend = CPU(), precision::Symbol = :auto, outdir::AbstractString = simdir,
        closures = nothing, write_output::Bool = true, preconditioner::Symbol = :auto,
        precond_options::NamedTuple = (;),
    )
    sim = load_simulation(simdir)
    return run_simulation(sim; backend, precision, outdir, closures, write_output, preconditioner, precond_options)
end

function run_simulation(
        sim::SimulationSpec; backend::Backend = CPU(), precision::Symbol = :auto, outdir::AbstractString = sim.simdir,
        closures = nothing, write_output::Bool = true, preconditioner::Symbol = :auto,
        precond_options::NamedTuple = (;),
    )
    s = initialize(sim; backend, precision, outdir, closures, write_output, preconditioner, precond_options)
    try
        # T6.16: with ATS6 until MF6's `endofsimulation` (`Mf6Run`).
        while !_simulation_ended(s)
            update(s) || (r = _failed_result(s); throw(ConvergenceError(r.step.kper, r.step.kstp, r.outer.iterations, _convergence_hint(s))))
        end
    finally
        finalize_simulation(s; free = false)   # the model is returned (RunResult)
    end
    out = s.output
    paths = isnothing(out) ? ("", "", "") : (out.head_path, out.budget_path, out.listing_path)
    allconv = all(r -> r.outer.converged, s.results)
    _obs_paths(o) = (isnothing(o) || isnothing(o.obs)) ? String[] : copy(o.obs.paths)
    obs = reduce(vcat, (_obs_paths(o) for o in s.outputs); init = String[])
    foreach(o -> isnothing(o) || append!(obs, o.paths), s.obsonly)   # T6.9: without write_output
    for sol in s.sols
        isnothing(sol.exobs) || append!(obs, sol.exobs.paths)
    end
    # T6.15: the heads of every solution's model, one solution after the other.
    hoff = cumsum([0; [Int(sol.model.conn.nodes) for sol in s.sols]])
    models = map(enumerate(s.views)) do (k, v)
        o = get(s.outputs, k, nothing)
        f = isnothing(o) ? ("", "", "", "") : (o.head_path, o.budget_path, o.listing_path, o.grb_path)
        oo = get(s.obsonly, k, nothing)
        of = isnothing(oo) ? _obs_paths(o) : copy(oo.paths)
        (; name = _vname(v), nodes = _vrange(v) .+ hoff[s.viewsol[k]], head_file = f[1], budget_file = f[2], listing_file = f[3], obs_files = of, grb_file = f[4])
    end
    csv = reduce(vcat, (copy(sol.csv.paths) for sol in s.sols if !isnothing(sol.csv)); init = String[])
    heads = reduce(vcat, (dependent_values(sol.model) for sol in s.sols))
    return RunResult(s.model, s.T, s.Ts, s.Tp, s.results, s.budgets, heads, allconv, paths..., obs, models, csv, s.retried)
end

# The result of the time step that did not converge (T6.15: the first solution that did not).
function _failed_result(s::Simulation)
    k = findfirst(r -> !isnothing(r) && !r.outer.converged, s.stepres)
    return isnothing(k) ? last(s.results) : s.stepres[k]
end

"""
    ModflowGPU.run(simdir; kwargs...) -> RunResult

The same function as [`run_simulation`](@ref), under the name used before it was
exported. Not exported, because it would clash with `Base.run`; it is kept (not
deprecated) for code that calls `ModflowGPU.run`.
"""
const run = run_simulation

# `mm`: the model of the solution of `m`.
function _listing_header(io::IO, m, mm::NumericalModel, ps::PicardSolver, T, Ts, Tp, backend)
    st = ps.settings
    println(io, "ModflowGPU listing file (MODFLOW 6 ", _model_type(_vspec(m)), " on KernelAbstractions)")
    println(io, " MODEL: ", _vname(m), ", ", _vconn(m).nodes, " active cells, ", _vconn(m).nja, " connections")
    if _in_solution(m)
        sol = _vsolution(m)
        others = [p.spec.name for (k, p) in enumerate(sol.models) if k != _vindex(m)]
        println(io, " SOLUTION: with model(s) ", join(others, ", "), "; ", sum(p -> Int(p.conn.nodes), sol.models), " cells, ", length(sol.exchanges), m isa ModelView ? " GWF-GWF" : " GWT-GWT", " exchange(s)")
    end
    println(io, " BACKEND: ", backend_name(backend), ", PRECISION: T = ", T, ", Ts = ", Ts, ", Tp = ", Tp)
    k = st.krylov
    @printf(io, " OUTER_DVCLOSE = %.4e, OUTER_MAXIMUM = %d, UNDER_RELAXATION = %s\n", st.dvclose, st.maxiter, uppercase(String(st.ims.under_relaxation)))
    @printf(io, " LINEAR_ACCELERATION = %s (%s), INNER_MAXIMUM = %d, INNER_DVCLOSE = %.4e, INNER_RCLOSE = %.4e (option %d)\n", uppercase(String(k.method)), k.preconditioner === :jacobi ? "Jacobi" : String(k.preconditioner), k.maxiter, k.dvclose, k.rclose, k.icnvgopt)
    if k.goal.factor < 1
        @printf(io, " INNER SOLVES GO ON TO %g TIMES THE INNER CLOSURES AND %g TIMES THE FIRST RESIDUAL\n", k.goal.factor, k.goal.reduction)
    end
    _starts_with_jacobi(k, mm) && println(io, " INNER SOLVES START WITH Jacobi WHERE A TIME STEP CAN BE REPEATED; mc_ilu0 TAKES OVER WHERE THAT NEEDS MORE THAN ABOUT ", JACOBI_ITERATIONS.first, " ITERATIONS (XT3D)")
    st.scaled && println(io, " DEPENDENT_VARIABLE_SCALING: THE DVCLOSE VALUES ARE RELATIVE TO THE LARGEST DEPENDENT VARIABLE")
    T === Float32 && println(io, " FLOAT32: OUTER_DVCLOSE and INNER_DVCLOSE are raised where Float32 cannot reach them")
    # T6.9: the cells dried by the initial `wetdry!` (`preprocess_input`).
    write_conversions(io, m, 0, 0)
    return nothing
end

function _write_step(out::ModelOutput, m, step::TimeStep, r::OuterResult, b::ModelBudget, sim::SimulationSpec; exflows = nothing)
    io = out.listing
    oc = _vspec(m).oc
    write_conversions(io, m, step.kstp, step.kper)   # T6.9: during the outer iterations
    @printf(io, "\n %d CALLS TO NUMERICAL SOLUTION IN TIME STEP %d STRESS PERIOD %d\n %d TOTAL ITERATIONS\n", r.iterations, step.kstp, step.kper, r.inner)
    r.rounding_residual > 0 && @printf(io, " FLOAT32: CONVERGED AT THE RESIDUAL OF THE ROUNDED HEADS (%.4e) INSTEAD OF INNER_RCLOSE (%.4e)\n", r.rounding_residual, r.inner_rclose)
    tries = [r]
    while !isnothing(first(tries).failed)
        pushfirst!(tries, first(tries).failed)
    end
    for (f, q) in zip(tries, @view tries[2:end])
        @printf(io, " TIME STEP REPEATED WITH PRECONDITIONER %s: NO CONVERGENCE WITH %s IN %d CALLS AND %d ITERATIONS\n", q.preconditioner, f.preconditioner, f.iterations, f.inner)
    end
    if r.switched > 0
        from = r.first_preconditioner === r.preconditioner ? "BACK" : "FROM $(r.first_preconditioner)"
        @printf(io, " PRECONDITIONER CHANGED %s TO %s IN CALL %d: AN INNER SOLVE NEEDED TOO MANY ITERATIONS\n", from, r.preconditioner, r.switched)
    end
    r.converged || @printf(io, "\n Solution did not converge for stress period %d and time step %d\n", step.kper, step.kstp)
    oc_selected(oc, :save, "BUDGET", step) && write_budget(out, m, step; exflows)
    # Heads are copied from the device only when OC saves or prints them (T5.2: a step
    # with budget output only moves no array between device and host).
    rtype = dependent_name(_vspec(m))
    save_head, print_head = oc_selected(oc, :save, rtype, step), oc_selected(oc, :print, rtype, step)
    heads = (save_head || print_head) ? dependent_values(m) : nothing
    save_head && write_heads(out, m, step, heads)
    save_head && write_density(out, m, step)  # `gwf_ot_dv` (T9.14)
    # set_print_flag: also at the end of a period and after a failed step (without CONTINUE); not for the heads or concentrations themselves (`oc_ot`).
    always = step.endofperiod || (!r.converged && !sim.continue_on_nonconvergence)
    (print_head || always) && write_immobile_listing(io, m, step)
    print_head && write_head_listing(io, m, step, heads)
    if oc_selected(oc, :print, "BUDGET", step) || always
        rows(x) = [(t.name, t.package, t.cum_in, t.cum_out, t.rate_in, t.rate_out) for t in x.terms]
        labels = _budget_labels(_vspec(m))
        foreach(x -> write_listing_budget(io, step.kstp, step.kper, rows(x); labels.title, labels.unit, zone = x.model, labeled = false), b.immobile)
        write_listing_budget(io, step.kstp, step.kper, rows(b); labels.title, labels.unit)
    end
    # Observations (T6.7, gwf_ot_obs): every time step.
    isnothing(out.obs) || write_observations(out.obs, _vmodel(m), step.totim)
    r.converged || @printf(io, "\n         ****FAILED TO MEET SOLVER CONVERGENCE CRITERIA IN TIME STEP %d OF STRESS PERIOD %d****\n", step.kstp, step.kper)
    @printf(io, "\n TIME STEP LENGTH = %.6g, STRESS PERIOD TIME = %.6g, TOTAL SIMULATION TIME = %.6g\n", step.delt, step.pertim, step.totim)
    # T6.9: the exchange PRINT_FLOWS tables (`gwf_gwf_bdsav_model`: when OC saves the budget).
    (_in_solution(m) && !isnothing(exflows) && oc_selected(oc, :save, "BUDGET", step)) && write_exchange_flow_tables(io, m, step, exflows)
    flush(io)
    return nothing
end
