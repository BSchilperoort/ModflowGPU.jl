# Runs of the transport cases against MF6's own output (T9.3; used by
# test/parity/transport_test.jl and docs/parity/collect.jl). A case is a reference run
# (`reference/runs/<case>/tight`) of one GWT model; it runs with the flows
# - `:fmi`: MF6's, read through FMI6 (the adv-schemes runs do that themselves, the others get
#   an FMI6 package and lose their flow model), or
# - `:memory`: of our flow model in the same simulation.
# OBS6 of the transport model is left out until T9.4.

const TRANSPORT_AUTOTESTS = [
    "autotest-$g" for g in (
            "adv01__adv01a", "adv01__adv01b", "adv02__adv02a", "adv02__adv02b", "adv03__adv03a", "adv03__adv03b",
            "adv04__adv04a", "adv04__adv04b", "disu01__disu01a", "tsp_adv_ats__gwtadvats01",
            "tsp_adv_ats_dtadj__advdtadj0gwt", "tsp_adv_ats_dtadj__advdtadj1gwt",
        )
]
const ADV_SCHEMES = [
    "ex-gwt-adv-schemes__$(g)_$(w)_$s" for g in ("structured", "triangle", "voronoi") for w in ("sin2-wave", "square-wave", "step-wave")
        for s in ("upstream", "central")
]
# mf6 is unstable here (concentrations -2e10 to 5e9): no reference.
const NO_REFERENCE = "ex-gwt-adv-schemes__voronoi_square-wave_central"

transport_reference(case) = joinpath(REFERENCE_DIR, "runs", case, "tight")

_edit(f, path) = write(path, f(read(path, String)))
_drop_lines(txt, pattern) = join(filter(l -> !occursin(pattern, l), split(txt, '\n')), '\n')

"Files of the transport model of simulation directory `dir`: its name file and name."
function _transport_model_entry(dir)
    m = match(r"^\s*gwt6\s+(\S+)\s+(\S+)"im, read(joinpath(dir, "mfsim.nam"), String))
    return String(m[1]), String(m[2])
end

"""
    transport_rundir(f, case, flow) -> f(dir, ref)

Call `f` with a temporary copy `dir` of the simulation directory of `case`, prepared for `flow`
(`:fmi` or `:memory`), and the directory `ref` of MF6's output.
"""
function transport_rundir(f, case, flow::Symbol)
    src = transport_reference(case)
    return mktempdir() do tmp
        run = joinpath(tmp, "run")
        cp(src, run)
        foreach(p -> chmod(p, 0o755), [d for (d, _, _) in walkdir(run)])
        sub = ""
        if startswith(case, "ex-gwt-adv-schemes")
            sub = only(filter(startswith("gwt_"), readdir(run)))
            flow === :fmi || error("$case reads its flows from files")
        else
            nam, name = _transport_model_entry(run)
            _edit(s -> _drop_lines(s, r"^\s*OBS6"i), joinpath(run, nam))
            flow === :fmi && _use_flow_files!(run, nam, name)
        end
        f(joinpath(run, sub), joinpath(src, sub))
    end
end

# Replace the flow model of the simulation in `dir` by an FMI6 package on its output files.
function _use_flow_files!(dir, nam, name)
    sim = joinpath(dir, "mfsim.nam")
    flow = String(match(r"^\s*gwf6\s+(\S+)\.nam"im, read(sim, String))[1])
    _edit(sim) do s
        s = _drop_lines(s, r"^\s*(gwf6|GWF6-GWT6)\s"i)
        _drop_lines(s, Regex("^\\s*ims6\\s+$flow\\.ims", "i"))
    end
    _edit(s -> replace(s, r"^(\s*)(MST6)"im => s"\1FMI6 flows.fmi\n\1\2"), joinpath(dir, nam))
    write(
        joinpath(dir, "flows.fmi"),
        "BEGIN OPTIONS\nEND OPTIONS\nBEGIN PACKAGEDATA\n GWFHEAD FILEIN $flow.hds\n GWFBUDGET FILEIN $flow.cbc\nEND PACKAGEDATA\n",
    )
    return nothing
end

"""
    run_transport_case(case, flow, precision; backend, keywords...) -> NamedTuple

Run `case` and compare with MF6: `conc` and `budget` (the largest differences of the
concentration and budget files), `listing` (of the listing budgets; digits as printed), and the outer and
inner iterations of the transport solution of ours and of mf6. `outdir`: where to write
(default: a temporary directory).
"""
function run_transport_case(case, flow::Symbol, precision::Symbol; backend = TEST_BACKEND, outdir = nothing, kw...)
    return transport_rundir(case, flow) do dir, ref
        out = isnothing(outdir) ? joinpath(dir, "ours") : outdir
        mkpath(out)
        r = ModflowGPU.run(dir; backend, precision, outdir = out, kw...)
        m = last(r.models)
        nsol = length(r.models)
        mine = r.steps[nsol:nsol:end]
        its = sum(s -> s.outer.iterations, mine), sum(s -> s.outer.inner, mine)
        # With ATS_PERCEL the step lengths follow the flows, in :single to Float32 rounding.
        time_rtol = precision === :single ? 1.0e-5 : 1.0e-12
        file(p) = joinpath(ref, basename(p))
        dif(f, p; k...) = isempty(p) ? 0.0 : f(file(p), p; k...)
        return (;
            r.converged, conc = dif(dependent_file_difference, m.head_file; time_rtol), budget = dif(budget_file_difference, m.budget_file),
            listing = dif(listing_budget_difference, m.listing_file), iterations = its, steps = length(mine),
            mf6 = mf6_solution_iterations(joinpath(ref, "mfsim.lst"), nsol), flows = nsol == 1 ? 0.0 :
                dif(dependent_file_difference, first(r.models).head_file; scale = :range, time_rtol),
        )
    end
end

"Total outer and inner iterations of the last of the `nsol` solutions of an mfsim.lst."
function mf6_solution_iterations(path, nsol)
    outer = inner = 0
    for (k, m) in enumerate(eachmatch(r"(\d+) CALLS TO NUMERICAL SOLUTION IN TIME STEP +\d+ STRESS PERIOD +\d+\s*\n\s*(\d+) TOTAL ITERATIONS", read(path, String)))
        k % nsol == 0 || continue
        outer += parse(Int, m[1])
        inner += parse(Int, m[2])
    end
    return outer, inner
end
