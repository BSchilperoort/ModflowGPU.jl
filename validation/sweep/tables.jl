# The verdicts and the output files of run.jl: tables, and the comparison of two of them. Needs only Base.

"""
The verdicts, in the order of the tables. `WRONG` is an error beyond the limit in a run that ended without a message: the only one that a user cannot see.
"""
const VERDICTS = ["agrees", "WRONG", "undetermined", "does not converge", "error", "time limit", "mf6 fails too", "only mf6 fails", "no tight run", "not supported"]

const COLUMNS = (:family, :seed, :preset, :verdict, :model, :results, :ours, :mf6, :changed, :float32, :iterations, :seconds, :description, :note)

"The lines of an output file, by (family, seed, preset)."
function read_outcomes(path)
    out = Dict{Tuple{String, Int, String}, NamedTuple}()
    for l in eachline(path)
        f = split(l, '\t')
        length(f) == length(COLUMNS) || continue  # the header, or a line cut off by a stop
        r = NamedTuple{COLUMNS}(String.(f))
        out[(r.family, parse(Int, r.seed), r.preset)] = r
    end
    return out
end

in_order(keys) = sort!(collect(keys); by = k -> (k[1], findfirst(==(k[3]), ["double", "mixed", "single"]), k[2]))
seeds_text(seeds) = join(seeds, " ")

"Print the table of verdicts per family and preset, and every model that is not in agreement."
function print_table(io, outcomes, verdicts)
    all_keys = in_order(keys(outcomes))
    shown = [v for v in verdicts if v in ("agrees", "WRONG", "undetermined", "does not converge") || any(r -> r.verdict == v, values(outcomes))]
    println(io, "\n| Family | Preset | Models | ", join(shown, " | "), " |\n| --- | --- | --- |", " --- |"^length(shown))
    for (family, preset) in unique((k[1], k[3]) for k in all_keys)
        rows = [outcomes[k] for k in all_keys if (k[1], k[3]) == (family, preset)]
        println(io, "| $family | `:$preset` | $(length(rows)) | ", join((count(r -> r.verdict == v, rows) for v in shown), " | "), " |")
    end
    println(io, "\nWRONG: a run that ends without a message, with an error beyond the limit (PLAN.md section 4).")
    for v in shown
        ks = [k for k in all_keys if outcomes[k].verdict == v]
        (v == "agrees" || isempty(ks)) && continue
        println(io, "\n== $v: $(length(ks))")
        for k in ks
            r = outcomes[k]
            v in ("mf6 fails too", "only mf6 fails", "not supported", "no tight run") && continue
            println(io, "  $(k[1]) $(k[2]) :$(k[3]) [$(r.description)] ours $(r.ours), mf6 $(r.mf6), mf6 changed $(r.changed)$(k[3] == "single" ? ", Float32 input $(r.float32)" : "") $(first(r.note, 400))")
        end
        v in ("mf6 fails too", "only mf6 fails", "not supported", "no tight run") &&
            foreach(((f, p),) -> println(io, "  $f :$p seeds ", seeds_text(k[2] for k in ks if (k[1], k[3]) == (f, p))), unique((k[1], k[3]) for k in ks))
    end
    return print_passing(io, outcomes)
end

"""
Print the largest errors that `agrees` lets pass per preset, because mf6 is as bad with these settings, and for how many models the limit is so wide that a wrong result would pass too.
"""
function print_passing(io, outcomes)
    println(io, "\nLargest errors that pass (below 10 times that of mf6; heads in m, concentrations and budgets relative):")
    for preset in unique(k[3] for k in in_order(keys(outcomes)))
        agree = [k => (parse_errors(outcomes[k].ours), parse_errors(outcomes[k].mf6)) for k in in_order(keys(outcomes)) if k[3] == preset && outcomes[k].verdict == "agrees"]
        for kind in ("head", "conc", "budget", "dry")
            above = sort!([(ours[kind], get(mf6, kind, 0.0), k) for (k, (ours, mf6)) in agree if get(ours, kind, 0.0) > 1.0e-3]; by = first, rev = true)
            isempty(above) && continue
            println(io, "  :$preset $kind, $(length(above)) above 1e-3: ", join(("$(k[1]) $(k[2]) $ours (mf6 $mf6)" for (ours, mf6, k) in first(above, 5)), ", "))
        end
        wide = [k for (k, (_, mf6)) in agree if any(kind -> 10 * get(mf6, kind, 0.0) >= 1, ("head", "conc", "budget"))]
        println(io, "  :$preset: the limit is 1 m or 100 % or more, so hardly a test, for $(length(wide)) of $(length(agree)): ", join(("$(k[1]) $(k[2])" for k in wide), ", "))
    end
    return nothing
end

parse_errors(t) = t == "-" ? Dict{String, Float64}() : Dict((p = split(x, '='); String(p[1]) => parse(Float64, p[2])) for x in split(t, ','))

"""
Print how the runs `new` differ from the runs `old` of the same models: bitwise equal, new failures, mended, newly wrong, and errors that are more than twice as large or
small (above 1e-9, for `:single` 1e-5). Returns whether nothing got worse in its verdict.
"""
function print_comparison(io, old, new)
    worse = false
    bad(v) = v in ("WRONG", "does not converge", "error", "time limit")
    judged(v) = v in ("agrees", "WRONG", "undetermined")
    for (family, preset) in unique((k[1], k[3]) for k in in_order(keys(new)))
        count_of, lines = Dict{String, Int}(), String[]
        add!(what, k, detail = "") = (count_of[what] = get(count_of, what, 0) + 1; isempty(detail) || push!(lines, "  $what: $(k[1]) $(k[2]) :$(k[3]) [$(new[k].description)] $detail"))
        for k in in_order(k for k in keys(new) if (k[1], k[3]) == (family, preset))
            haskey(old, k) || (add!("only in the new file", k); continue)
            a, b = old[k], new[k]
            a.model == b.model || (add!("another model or mf6 (not compared)", k, "$(a.model) $(b.model)"); continue)
            add!("compared", k)
            if a.verdict == "not supported" != b.verdict
                add!("supported now", k, bad(b.verdict) ? "$(b.verdict): $(b.ours) $(first(b.note, 200))" : "")
                continue
            end
            a.results == b.results != "0" && (add!("bitwise equal", k); continue)
            if a.verdict != b.verdict
                w = bad(b.verdict) && !bad(a.verdict)
                worse |= w
                add!(w ? "NEW FAILURE" : bad(a.verdict) && !bad(b.verdict) ? "mended" : "other verdict", k, "$(a.verdict) -> $(b.verdict): $(a.ours) -> $(b.ours) $(first(b.note, 200))")
            end
            judged(a.verdict) && judged(b.verdict) || continue
            ea, eb = parse_errors(a.ours), parse_errors(b.ours)
            above = preset == "single" ? 1.0e-5 : 1.0e-9
            further = [q for q in keys(eb) if q != "steps" && eb[q] > above && eb[q] > 2 * get(ea, q, 0.0)]
            closer = [q for q in keys(ea) if q != "steps" && ea[q] > above && ea[q] > 2 * get(eb, q, 0.0)]
            isempty(further) || add!("twice as far from mf6", k, "$(a.ours) -> $(b.ours) (mf6 $(b.mf6))")
            isempty(closer) || add!("twice as close to mf6", k)
        end
        println(io, "\n$family :$preset: ", join(("$n $what" for (what, n) in sort!(collect(count_of); by = first)), ", "))
        foreach(l -> println(io, l), lines)
    end
    return !worse
end
