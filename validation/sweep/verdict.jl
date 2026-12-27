# The verdict on one run of the engine: PLAN.md section 4, "Ordinary closures" and the paragraph on `:single`, and section 8, decision 16.

"The error that is always allowed per kind of result (`errors`): for `:single` the limits of PLAN.md section 4 and 4.2."
const LIMITS = Dict(
    :double => Errors(:head => 1.0e-3, :conc => 1.0e-3, :budget => 1.0e-3, :dry => 1.0e-3),
    :single => Errors(:head => 1.0e-3, :conc => 1.0e-4, :budget => 1.0e-4, :dry => 1.0e-3),
)

"What the engine did: `ended` is `:converged`, `:stopped` (no convergence, in any step), `:error` or `:unsupported`."
struct EngineRun
    ended::Symbol
    message::String
    results::Union{Nothing, Results}
    iterations::NTuple{2, Int}  # outer and inner
    seconds::Float64
end

"""
    verdict(ref::Reference, run::EngineRun, preset) -> (verdict, errors, note)

A run is within the limit if every error against the tight run of mf6 is at most that of `LIMITS` or 10 times that of mf6 with the same input; for `:single` also 10 times the change
of mf6 when its input is rounded to Float32. Beyond that it is `undetermined` where mf6 changes its own result by as much (within 10 %), and else `WRONG`.
"""
function verdict(ref::Reference, run::EngineRun, preset::Symbol)
    none = Errors()
    run.ended === :unsupported && return "not supported", none, run.message
    ref.status === :fails && startswith(run.message, "MF6InputError") && return "mf6 fails too", none, run.message
    run.ended === :error && return "error", none, run.message
    ref.status === :fails && return (run.ended === :converged ? "only mf6 fails" : "mf6 fails too"), none, ""
    failing = sort!([name for (name, e) in ref.changed if isnothing(e)])
    if run.ended === :stopped
        note = isempty(failing) ? "" : "mf6 neither with: $(join(failing, ", "))"
        # Decision 16: `:single` must name the preset that can do it.
        preset === :single && !isempty(run.message) && !occursin(":mixed", run.message) && (note *= " THE MESSAGE DOES NOT NAME :mixed")
        return "does not converge", none, strip(note)
    end
    ref.status === :no_tight_run && return "no tight run", none, ""
    e = errors(ref.tight, run.results)
    limits = LIMITS[preset === :single ? :single : :double]
    at(d, kind) = isnothing(d) ? 0.0 : get(d, kind, 0.0)
    limit(kind) = max(limits[kind], 10 * at(ref.own, kind), preset === :single ? 10 * at(ref.float32, kind) : 0.0)
    beyond = sort!([kind for (kind, x) in e if x > limit(kind)])
    isempty(beyond) && return "agrees", e, ""
    note = join(("$kind $(round(e[kind]; sigdigits = 2)) > $(round(limit(kind); sigdigits = 2))" for kind in beyond), ", ")
    change(kind) = maximum(at(c, kind) for c in values(ref.changed); init = 0.0)
    undetermined = all(kind -> 1.1 * change(kind) >= e[kind], beyond)
    isempty(failing) || (note *= "; mf6 does not converge with: $(join(failing, ", "))")
    return undetermined ? "undetermined" : "WRONG", e, note
end
