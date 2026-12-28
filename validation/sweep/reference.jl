# What mf6 says about a model (T9.24): its error with the settings of the model against a run with tight closures, and how much its own result changes
# when something is changed that should not matter. One small file per model is kept (`Reference`), never the output of mf6.
using Serialization: serialize, deserialize

"""
Output files that are compared, by extension: the kind of result, and whether the error is relative to the largest value of the file.
A package with a new kind of output adds a line here (and a limit in `LIMITS`, verdict.jl). Budget files (`cbc`, `bud`) are read by `read_budgets`.
"""
const FIELD_FILES = Dict(".hds" => (:head, false), ".ucn" => (:conc, true), ".csrb" => (:conc, true))
const BUDGET_FILES = (".cbc", ".bud")

"The results of a run, by file: the arrays, and the budget terms `(0, 0, text, package) => (in, out)`, of every saved time."
struct Results
    fields::Dict{String, Vector{Tuple{Float64, Vector{Float64}}}}
    budgets::Dict{String, Vector{Tuple{Float64, Dict{NTuple{4, Any}, NTuple{2, Float64}}}}}
end

function read_budgets(path)
    times = Dict((Int(r.kper), Int(r.kstp)) => r.totim for r in ModflowGPU.open_budget_file(path).records)
    out = Dict(t => Dict{NTuple{4, Any}, NTuple{2, Float64}}() for t in values(times))
    for ((kper, kstp, text, package), q) in budget_totals(path)
        out[times[(kper, kstp)]][(0, 0, text, package)] = q
    end
    return sort!([(t, terms) for (t, terms) in out]; by = first)
end

"The results in `dir` of a model whose input is in `input` (output files that belong to the input, as the flows for FMI6, are left out)."
function read_results(dir, input)
    r = Results(Dict(), Dict())
    for f in filter(f -> !(f in input), readdir(dir))
        ext, path = splitext(f)[2], joinpath(dir, f)
        if haskey(FIELD_FILES, ext)
            h = ModflowGPU.open_head_file(path)
            r.fields[f] = [(h.steps[i].totim, vec(Float64.(ModflowGPU.read_head(h, i)))) for i in 1:length(h)]
        elseif ext in BUDGET_FILES && filesize(path) > 0  # mf6 leaves the budget file of IST6 empty
            r.budgets[f] = read_budgets(path)
        end
    end
    return r
end

"A hash of every bit of the results: two runs with the same one are bitwise equal."
function results_hash(r::Results)
    h = fnv(())
    for f in sort!(collect(keys(r.fields))), (t, v) in r.fields[f]
        h = fnv(reinterpret(UInt64, v), fnv((reinterpret(UInt64, t),), h))
    end
    for f in sort!(collect(keys(r.budgets))), (t, terms) in r.budgets[f], k in sort!(collect(keys(terms)); by = string)
        h = fnv(reinterpret.(UInt64, terms[k]), h)
    end
    return h
end

const Errors = Dict{Symbol, Float64}

# The pairs of the steps of `a` and `b` that end at the same time. ATS can take other steps; the last ones must be the same.
function common_steps(a, b)
    same(x, y) = isapprox(first(x), first(y); rtol = 1.0e-7)
    (isempty(a) || isempty(b) || !same(a[end], b[end])) && return nothing
    pairs, j = Tuple{Int, Int}[], 1
    for i in eachindex(a)
        while j < length(b) && first(b[j]) < first(a[i]) && !same(a[i], b[j])
            j += 1
        end
        same(a[i], b[j]) && push!(pairs, (i, j))
    end
    return pairs
end

"""
    errors(ref::Results, run::Results) -> Errors

The largest difference in any saved step: `:head` (m), `:conc` (dissolved, immobile and sorbed concentrations, relative to the largest of the file), `:budget`
(the terms of every package, relative to the total of the step), `:dry`, the number of cells that are dry in one of the two only, and `:steps`, the number of saved
steps of one file that only one of the two has (they are not compared). `Inf` for a missing file or last step, and for NaN.
"""
function errors(ref::Results, run::Results)
    e = Errors()
    worse!(kind, x) = e[kind] = max(get(e, kind, 0.0), isnan(x) ? Inf : x)
    unpaired!(a, b, pairs) = worse!(:steps, Float64(length(a) + length(b) - 2 * length(pairs)))
    for (f, a) in ref.fields
        kind, relative = FIELD_FILES[splitext(f)[2]]
        steps = common_steps(a, get(run.fields, f, []))
        isnothing(steps) && (worse!(kind, Inf); continue)
        unpaired!(a, run.fields[f], steps)
        dry(x) = 1.0e29 <= abs(x) < Inf
        scale = relative ? maximum(abs(x) for (_, v) in a for x in v if !dry(x); init = 0.0) : 1.0
        for (i, j) in steps
            x, y = a[i][2], run.fields[f][j][2]
            length(x) == length(y) || (worse!(kind, Inf); continue)
            worse!(:dry, count(k -> dry(x[k]) != dry(y[k]), eachindex(x)))
            worse!(kind, maximum(k -> dry(x[k]) || dry(y[k]) ? 0.0 : abs(x[k] - y[k]), eachindex(x); init = 0.0) / (scale > 0 ? scale : 1.0))
        end
    end
    for (f, a) in ref.budgets
        steps = common_steps(a, get(run.budgets, f, []))
        isnothing(steps) && (worse!(:budget, Inf); continue)
        unpaired!(a, run.budgets[f], steps)
        foreach(((i, j),) -> worse!(:budget, _term_difference(a[i][2], run.budgets[f][j][2])), steps)
    end
    return e
end

"Whether there are results, all of them finite."
all_finite(r::Results) = !(isempty(r.fields) && isempty(r.budgets)) && all(x -> isfinite(x), (x for a in values(r.fields) for (_, v) in a for x in v)) &&
    all(q -> all(isfinite, q), (q for a in values(r.budgets) for (_, terms) in a for q in values(terms)))

"Whether mf6 runs the model in `dir` to its end and every step converges (with CONTINUE it ends normally in any case)."
function mf6_converges(dir; seconds = 30)
    out = read(pipeline(ignorestatus(Cmd(`timeout $seconds $RUN_MF6`; dir)); stderr = devnull), String)
    occursin("Normal termination", out) || return false
    occursin(r"^\s*CONTINUE"im, read(joinpath(dir, "mfsim.nam"), String)) || return true
    return !occursin(r"FAILED TO MEET SOLVER CONVERGENCE CRITERIA|did not converge"i, read(joinpath(dir, "mfsim.lst"), String))
end

# The changes of the reference runs, on a copy of the input.
each_ims(f) = dir -> foreach(file -> _edit(f, file), filter(endswith(".ims"), readdir(dir; join = true)))
tight(outer) = each_ims(
    s -> set_ims(
        s, ("OUTER_DVCLOSE" => outer, "OUTER_MAXIMUM" => 500, "INNER_MAXIMUM" => 1000, "INNER_DVCLOSE" => outer / 10, "INNER_RCLOSE" => 10 * outer),
    ),
)
"""
Every real number of the grid and package files through `f`. Equal numbers stay equal, since mf6 checks that the connections of a DISU grid are symmetric and
its cells touch. Integers have no decimal point and are left alone; the files with settings, times and names too.
"""
function each_real(f)
    number = r"(?<![\w.+-])-?(\d+\.\d*([eEdD][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w.])"
    settings = (".ims", ".tdis", ".ats", ".nam", ".oc", ".obs", ".adv", ".fmi", ".hds", ".cbc", ".gwfgwt")
    return dir -> foreach(filter(f -> !(splitext(f)[2] in settings), readdir(dir; join = true))) do file
        _edit(s -> replace(s, number => x -> string(f(parse(Float64, x)))), file)
    end
end
last_digits(x) = x * (1 + 1.0e-14 * (2 * unit(Draws("shake", 0), repr(x)) - 1))

"What is changed to see how sensitive mf6 is: solver settings and the last digits of the input."
const CHANGES = [
    "closures x 0.5" => each_ims(s -> scale_closures(s, 0.5)),
    # With ILUT: mf6's ILU0 often does not converge on a reordered matrix.
    "RCM ordering" => each_ims(s -> set_ims(s, ("REORDERING_METHOD" => "RCM", "PRECONDITIONER_LEVELS" => 5, "PRECONDITIONER_DROP_TOLERANCE" => 1.0e-4))),
    "input x (1 + 1e-14)" => each_real(last_digits),
    "RELAXATION_FACTOR" => each_ims(other_relaxation),  # T9.22
]
const FLOAT32_CHANGE = each_real(x -> Float64(Float32(x)))
const REFERENCE_VERSION = 3  # another number when anything above changes

"The reference of one model; see `reference`. `changed` has `nothing` for a change with which mf6 does not converge."
struct Reference
    hash::UInt64
    status::Symbol                                  # :ok, :fails (mf6 with the settings of the model) or :no_tight_run
    tight::Results
    own::Errors                                     # error of mf6 with the settings of the model
    changed::Dict{String, Union{Nothing, Errors}}   # change of mf6 by each of `CHANGES`
    float32::Union{Nothing, Errors}                 # change of mf6 when its input is rounded to Float32
    seconds::Float64                                # of mf6 with the settings of the model
    ats::Bool                                       # adaptive time steps: which steps there are can differ
end

model_hash(dir) = foldl((h, f) -> fnv(read(joinpath(dir, f)), fnv(codeunits(f), h)), readdir(dir); init = fnv(()))

"""
    reference(dir, name, cache) -> Reference

The reference of the model in `dir`, from the file `<name>.ref` in the folder `cache` (`nothing`: none) or from new runs of mf6. The file is used only for the same
input, reference version and mf6, so a changed generator cannot use an old one.
"""
function reference(dir, name, cache)
    h = fnv(codeunits("$REFERENCE_VERSION $(filesize(RUN_MF6)) $VERSION"), model_hash(dir))
    file = isnothing(cache) ? "" : joinpath(cache, "$name.ref")
    if isfile(file)
        old = try
            deserialize(file)
        catch  # cut off, or of another version of this struct
            nothing
        end
        old isa Reference && old.hash == h && return old
    end
    ref = make_reference(dir, h)
    if !isempty(file)
        serialize("$file.$(getpid())", ref)
        mv("$file.$(getpid())", file; force = true)
    end
    return ref
end

function make_reference(dir, h)
    input = readdir(dir)
    ats = any(endswith(".ats"), input)
    # mf6 on a changed copy: its results, or `nothing` (also when it ends normally with NaN: any error would be within 10 times that).
    function run(change)
        return mktempdir(dirname(dir)) do tmp
            copy = joinpath(tmp, "m")
            cp(dir, copy)
            change(copy)
            mf6_converges(copy) || return nothing
            r = read_results(copy, input)
            all_finite(r) ? r : nothing
        end
    end
    none = Results(Dict(), Dict())
    seconds = @elapsed own = run(identity)
    isnothing(own) && return Reference(h, :fails, none, Errors(), Dict(), nothing, seconds, ats)
    best = nothing
    for outer in (1.0e-9, 1.0e-7, 1.0e-6, 1.0e-5)
        best = run(tight(outer))
        isnothing(best) || break
    end
    isnothing(best) && return Reference(h, :no_tight_run, none, Errors(), Dict(), nothing, seconds, ats)
    difference(r) = isnothing(r) ? nothing : errors(own, r)
    return Reference(h, :ok, best, errors(best, own), Dict(name => difference(run(f)) for (name, f) in CHANGES), difference(run(FLOAT32_CHANGE)), seconds, ats)
end
