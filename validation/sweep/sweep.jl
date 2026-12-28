# Random models against MF6 (T9.24): the module that makes the models, runs mf6 and the engine, and compares. run.jl is the command line tool; how to use it
# and how to add an option, a family or a kind of result: docs/dev/test_suite.md, "Random models against MF6".
#
# The generators and the comparison are those of the test suite of this repository, also when the engine (`ModflowGPU`) comes from another commit.
module Sweep

using ModflowGPU, Test
using KernelAbstractions: KernelAbstractions, CPU

const TEST_BACKEND = CPU()  # for the test files; the backend of the engine is an argument of `run_engine`
for file in ("testutils", "selection", "input_files", "compare", "run_parity", "transport_models", "dispersion_models", "transport_exchange_models", "transport_runs")
    include(joinpath(@__DIR__, "..", "..", "test", "$file.jl"))
end
for file in ("draws", "ims", "flow_model", "families", "reference", "verdict")
    include("$file.jl")
end

"One line of text of an error, without tabs."
one_line(e, n = 300) = first(replace(sprint(showerror, e), r"\s+" => " "), n)

"The steps that the engine solved more than once, by the preconditioner of the last try, for the notes: these are the results to be suspicious of."
function repeated_steps(steps)
    again = [String(s.outer.preconditioner) for s in steps if !isnothing(s.outer.failed)]
    return isempty(again) ? "" : "repeated steps: " * join(("$(count(==(k), again)) $k" for k in sort!(unique(again))), ", ")
end

"""
    LOOPS

How the engine is run (option `loop`; T9.11): `run`, with `run_simulation`; the others are the loops of a user of the stepping API: `steps` calls `do_time_step`, and `solve` the outer iterations
one by one, up to OUTER_MAXIMUM. With ATS6 a loop over `solve` does not retry with a shorter step, and with MXITER above 1 it solves each solution once, as with libmf6.
"""
const LOOPS = Dict{Symbol, Any}(
    :run => ModflowGPU.run_simulation,
    :steps => (dir; kw...) -> own_loop(ModflowGPU.do_time_step, dir; kw...),
    :solve => (dir; kw...) -> own_loop(outer_iterations, dir; kw...),
)

function outer_iterations(s)
    for k in eachindex(s.sols)
        ModflowGPU.prepare_solve(s, k)
        for _ in 1:only(ModflowGPU.get_value(s, "SLN_$k/MXITER"))
            ModflowGPU.solve(s, k) && break
        end
        ModflowGPU.finalize_solve(s, k)
    end
    return s
end

function own_loop(step, dir; kw...)
    s = ModflowGPU.initialize(dir; kw...)
    try
        # As `run_simulation`, which with ATS6 can stop before the end time.
        while !ModflowGPU._simulation_ended(s)
            ModflowGPU.prepare_time_step(s)
            step(s)
            ModflowGPU.finalize_time_step(s) || throw(ModflowGPU.ConvergenceError(s.steps[end].kper, s.steps[end].kstp, 0, "in an own loop"))
        end
        return (; converged = all(r -> r.outer.converged, s.results), steps = s.results)
    finally
        ModflowGPU.finalize_simulation(s)
    end
end

"Run the engine on the model in `dir`, with the output in `out`; `loop`: one of `LOOPS`."
function run_engine(dir, out, input; backend, preset, preconditioner = :auto, loop = :run)
    t = time()
    run(ended, message = "", results = nothing, iterations = (0, 0)) = EngineRun(ended, message, results, iterations, time() - t)
    try
        r = LOOPS[loop](dir; backend, precision = preset, outdir = out, preconditioner)
        iterations = sum(s -> Int(s.outer.iterations), r.steps; init = 0), sum(s -> Int(s.outer.inner), r.steps; init = 0)
        return run(r.converged ? :converged : :stopped, repeated_steps(r.steps), read_results(out, input), iterations)
    catch e
        e isa InterruptException && rethrow()
        e isa ModflowGPU.ConvergenceError && return run(:stopped, one_line(e, 2000))
        e isa ModflowGPU.MF6UnsupportedError && return run(:unsupported, one_line(e))
        return run(:error, one_line(e))
    end
end

"One line of the output file: a model in one preset. The fields are in `COLUMNS` (tables.jl)."
struct Outcome
    family::String
    seed::Int
    preset::Symbol
    verdict::String
    model::UInt64    # hash of the input
    results::UInt64  # hash of the results
    ours::Errors
    mf6::Errors
    changed::Errors
    float32::Errors
    iterations::NTuple{2, Int}
    seconds::NTuple{2, Float64}  # of the engine and of mf6
    description::String
    note::String
end

text(e::Errors) = isempty(e) ? "-" : join(("$k=$(round(e[k]; sigdigits = 3))" for k in sort!(collect(keys(e)))), ",")
text(x::UInt64) = string(x; base = 16)
text(x::Tuple) = join((x isa Float64 ? round(x; digits = 2) : x for x in x), "/")
text(x) = replace(string(x), r"\s+" => " ")
line(o::Outcome) = join((text(getfield(o, f)) for f in fieldnames(Outcome)), '\t')

"""
    judge(family, seed; presets, backend, cache, tmp, preconditioner = :auto, engine = run_engine, report = identity) -> Vector{Outcome}

Make a model in the folder `tmp`, take or make its reference, and run and judge the engine in each preset; `report` gets a line
`model <hash> <description>` when the reference is there, and the line of each outcome at once. Everything written to
`tmp` is removed.
"""
function judge(family, seed; presets = (:double, :mixed, :single), backend = CPU(), cache = nothing, tmp = tempdir(), preconditioner = :auto, engine = run_engine, report = identity)
    return mktempdir(tmp) do top
        dir = joinpath(top, "model")
        description = FAMILIES[family](dir, Draws(family, seed))
        input = readdir(dir)
        ref = reference(dir, "$family-$seed", cache)
        report("model\t$(text(ref.hash))\t$(text(description))")
        largest = Errors()
        foreach(e -> isnothing(e) || mergewith!(max, largest, e), values(ref.changed))
        map(collect(presets)) do preset
            out = mkpath(joinpath(top, "out"))
            r = engine(dir, out, input; backend, preset, preconditioner)
            v, e, note = verdict(ref, r, preset)
            note = join(filter(!isempty, unique([note, r.message])), ": ")
            hash = isnothing(r.results) ? zero(UInt64) : results_hash(r.results)
            rm(out; recursive = true)
            o = Outcome(family, seed, preset, v, ref.hash, hash, e, ref.own, largest, something(ref.float32, Errors()), r.iterations, (r.seconds, ref.seconds), description, note)
            report(line(o))
            o
        end
    end
end

end
