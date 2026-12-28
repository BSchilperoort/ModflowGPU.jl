# Comparison of transport, energy and particle results (T9.0, PLAN.md section 4.2).
# Loaded by runtests.jl; the readers are those of the package.

"""
    dependent_difference(ref, ours; scale = :max) -> Float64

Largest absolute difference of two concentration or temperature arrays relative to the
scale of section 4.2: the largest value of `ref` (`scale = :max`, concentrations) or the
range of `ref` (`:range`, temperatures). A zero scale gives the absolute difference.
Cells that hold `HNOFLO` or `HDRY` in either array must hold the same value in both and
are left out; if they do not, the result is `Inf`.
"""
function dependent_difference(ref, ours; scale::Symbol = :max)
    return _relative_difference(_difference_range(ref, ours), scale)
end

"Largest difference of two arrays, and the lowest, highest and largest absolute value of `ref`."
function _difference_range(ref, ours)
    lo, hi, big, d = Inf, -Inf, 0.0, 0.0
    size(ref) == size(ours) || return (Inf, lo, hi, big)
    sentinel(x) = x == ModflowGPU.HNOFLO || x == ModflowGPU.HDRY
    for (a, b) in zip(ref, ours)
        if sentinel(a) || sentinel(b)
            a == b || return (Inf, lo, hi, big)
            continue
        end
        lo, hi, big = min(lo, a), max(hi, a), max(big, abs(a))
        diff = abs(a - b)
        isnan(diff) && return (Inf, lo, hi, big)
        d = max(d, diff)
    end
    return (d, lo, hi, big)
end

function _relative_difference((d, lo, hi, big), scale)
    scale in (:max, :range) || throw(ArgumentError("scale must be :max or :range"))
    s = scale === :max ? big : max(hi - lo, 0.0)
    return isfinite(d) && s > 0 ? d / s : d
end

"""
    dependent_file_difference(ref, ours; scale = :max, cells = nothing) -> Float64

As `dependent_difference`, for all arrays of two concentration (`.ucn`) or temperature
files. The scale is that of the whole file, not of each array: a uniform initial
temperature or a plume that has almost left the model would give a scale near zero.
`Inf` if the files do not save the same texts at the same times. T9.14: `cells(i)` gives a mask of the
values of save `i` to compare.
"""
function dependent_file_difference(ref::AbstractString, ours::AbstractString; scale::Symbol = :max, time_rtol = 1.0e-12, cells = nothing)
    a, b = ModflowGPU.open_head_file(ref), ModflowGPU.open_head_file(ours)
    length(a) == length(b) || return Inf
    total = (0.0, Inf, -Inf, 0.0)
    for i in 1:length(a)
        x, y = a.steps[i], b.steps[i]
        same = x.kstp == y.kstp && x.kper == y.kper && strip(x.text) == strip(y.text) &&
            isapprox(x.totim, y.totim; rtol = time_rtol)
        same || return Inf
        p, q = ModflowGPU.read_head(a, i), ModflowGPU.read_head(b, i)
        if !isnothing(cells)
            w = cells(i)
            p, q = p[w], q[w]
        end
        r = _difference_range(p, q)
        total = (max(total[1], r[1]), min(total[2], r[2]), max(total[3], r[3]), max(total[4], r[4]))
    end
    return _relative_difference(total, scale)
end

"""
    budget_totals(path) -> Dict

Inflow and outflow (both positive) of every term of a budget file, by
`(kper, kstp, text, package)`. FLOW-JA-FACE arrays of the model and the DATA-* records
are not terms; the flows of an exchange (an IMETH 6 FLOW-JA-FACE list) are.
"""
function budget_totals(path::AbstractString)
    bf = ModflowGPU.open_budget_file(path)
    out = Dict{Tuple{Int, Int, String, String}, Tuple{Float64, Float64}}()
    for (i, r) in enumerate(bf.records)
        text = String(strip(r.text))
        (startswith(text, "DATA-") || (text == "FLOW-JA-FACE" && r.imeth == 1)) && continue
        data = ModflowGPU.read_budget(bf, i)
        q = r.imeth == 1 ? data : data.q
        key = (Int(r.kper), Int(r.kstp), text, String(strip(r.paknam2)))
        a, b = get(out, key, (0.0, 0.0))
        out[key] = (a + sum(x -> max(x, 0.0), q; init = 0.0), b - sum(x -> min(x, 0.0), q; init = 0.0))
    end
    return out
end

"""
Largest difference of the terms of `ref` and `ours` (`key => (in, out)`, the first `n`
entries of a key being the time step and, T9.9, the budget), relative to the total inflow of `ref` in that time
step, or its total outflow if that is larger. A term missing on one side counts as zero.
"""
function _term_difference(ref, ours; n = 2)
    totals = Dict{Any, NTuple{2, Float64}}()
    for (k, q) in ref
        totals[k[1:n]] = get(totals, k[1:n], (0.0, 0.0)) .+ q
    end
    d = 0.0
    for k in union(keys(ref), keys(ours))
        a, b = get(ref, k, (0.0, 0.0)), get(ours, k, (0.0, 0.0))
        diff = max(abs(a[1] - b[1]), abs(a[2] - b[2]))
        s = maximum(get(totals, k[1:n], 0.0))
        d = max(d, s > 0 ? diff / s : diff)
    end
    return d
end

"""
    budget_file_difference(ref, ours) -> Float64

Largest difference of the budget terms (mass or energy rates per package and time step)
of two budget files, relative to the total inflow of `ref` in that time step (section
4.2), or to the total outflow if that is larger: the file of a model with an exchange that is not
saved lacks the mass that comes in over it (T9.10).
"""
budget_file_difference(ref::AbstractString, ours::AbstractString) =
    _term_difference(budget_totals(ref), budget_totals(ours))

"""
    listing_budget_difference(ref, ours) -> Float64

As `budget_file_difference`, for the rates of the budget tables of two model listing
files (VOLUME, MASS or ENERGY budgets; T9.9: also those of immobile domains), limited by the digits MF6 prints. `Inf` if the
files have different tables.
"""
function listing_budget_difference(ref::AbstractString, ours::AbstractString)
    function terms(path)
        out = Dict{Tuple{Int, Int, String, String, String}, Tuple{Float64, Float64}}()
        tables = ModflowGPU.read_listing_budgets(path)
        for b in tables, t in b.terms
            key = (b.kper, b.kstp, b.zone, t.name, t.package)
            a = get(out, key, (0.0, 0.0))
            out[key] = (a[1] + t.rate_in, a[2] + t.rate_out)
        end
        return [(b.kper, b.kstp, b.title, b.zone) for b in tables], out
    end
    (ta, a), (tb, b) = terms(ref), terms(ours)
    return ta == tb ? _term_difference(a, b; n = 3) : Inf
end

const TRACK_INTEGERS = (:kper, :kstp, :imdl, :iprp, :irpt, :ilay, :icell, :izone, :istatus, :ireason)
const TRACK_REALS = (:trelease, :t, :x, :y, :z)
const TrackRow = NamedTuple{
    (TRACK_INTEGERS..., TRACK_REALS..., :name), Tuple{ntuple(_ -> Int, 10)..., ntuple(_ -> Float64, 5)..., String},
}

"""
    read_tracks(path) -> Vector{TrackRow}

The rows of a PRT track CSV file (TRACKCSV), sorted by release point, release time and
time (section 4.2). Rows with equal keys (several events of a particle at one time) keep
the order of the file.
"""
function read_tracks(path::AbstractString)
    lines = readlines(path)
    columns = join((TRACK_INTEGERS..., TRACK_REALS..., :name), ",")
    (isempty(lines) || strip(lines[1]) != columns) && error("$path is not a PRT track CSV file")
    rows = TrackRow[]
    for line in Iterators.drop(lines, 1)
        f = split(line, ','; limit = 16)
        push!(rows, TrackRow((parse.(Int, f[1:10])..., parse.(Float64, f[11:15])..., String(strip(f[16])))))
    end
    return sort!(rows; by = r -> (r.imdl, r.iprp, r.irpt, r.trelease, r.t), alg = MergeSort)
end

"""
    track_difference(ref, ours; cellsize) -> (; same_events, first_mismatch, position, time)

Compare two sorted track tables (`read_tracks`). `same_events`: the same number of rows
with the same cells, events, termination codes, time steps and names; `first_mismatch` is
the first row that differs (0 if none). `position` is the largest coordinate difference
relative to `cellsize`, `time` the largest difference of the event and release times
relative to the longest travel time of `ref`; both are `Inf` when the events differ.
"""
function track_difference(ref, ours; cellsize::Real)
    same(a, b) = all(k -> getfield(a, k) == getfield(b, k), (TRACK_INTEGERS..., :name))
    n = min(length(ref), length(ours))
    i = findfirst(i -> !same(ref[i], ours[i]), 1:n)
    i === nothing && length(ref) != length(ours) && (i = n + 1)
    i === nothing || return (; same_events = false, first_mismatch = i, position = Inf, time = Inf)
    travel = maximum(r -> r.t - r.trelease, ref; init = 0.0)
    position = time = 0.0
    for (a, b) in zip(ref, ours)
        position = max(position, abs(a.x - b.x), abs(a.y - b.y), abs(a.z - b.z))
        time = max(time, abs(a.t - b.t), abs(a.trelease - b.trelease))
    end
    return (; same_events = true, first_mismatch = 0, position = position / cellsize, time = travel > 0 ? time / travel : time)
end
