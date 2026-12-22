# Head and budget files with the time order reversed, for backward particle tracking (T9.0).
#
#     julia --project=<repo> validation/reverse_flow_files.jl in.hds out.hds in.cbb out.cbb
#
# `ex-prt-mp7-p02` and `-p04` read `<flow>_bkwd.hds` / `.cbb`, which the example scripts
# make with FloPy (`HeadFile.reverse`, `CellBudgetFile.reverse`); the zip does not have
# them. As in FloPy: the time steps are written in reverse order, stress period and time
# step numbers count from the end, TOTIM and PERTIM add up the reversed step lengths, and
# the flows change sign (the whole array of an IMETH 1 record, the Q column of an IMETH 6
# list; auxiliary columns such as the specific discharge and the saturation are kept).
# Unlike FloPy the order of the records within a time step (and of the layers) is kept.

using ModflowGPU
const MO = ModflowGPU

"""
    reversed_times(steps) -> Vector

`steps` is a vector of `(kstp, kper, delt)` in time order, one per saved time step. The
result has, in the reversed order, `(index, kstp, kper, pertim, totim)`: `index` is the
position of the step in `steps`, the rest are its numbers and times after reversal. Every
time step of every period must be in `steps`.
"""
function reversed_times(steps)
    nper = maximum(s -> s[2], steps)
    nstp = zeros(Int, nper)
    for (kstp, kper, _) in steps
        nstp[kper] = max(nstp[kper], kstp)
    end
    [(s[1], s[2]) for s in steps] == [(k, p) for p in 1:nper for k in 1:nstp[p]] ||
        error("the file must hold every time step of every stress period, in time order")
    out = NamedTuple{(:index, :kstp, :kper, :pertim, :totim), Tuple{Int, Int, Int, Float64, Float64}}[]
    totim = pertim = 0.0
    last = 0
    for i in length(steps):-1:1
        kstp, kper, delt = steps[i]
        newkper = nper - kper + 1
        newkper == last || (pertim = 0.0)
        last = newkper
        pertim += delt
        totim += delt
        push!(out, (; index = i, kstp = nstp[kper] - kstp + 1, kper = newkper, pertim, totim))
    end
    return out
end

"""
    reverse_head_file(input, output) -> output

Write the head file `input` with the time steps in reverse order (the header of this file).
"""
function reverse_head_file(input, output)
    hf = MO.open_head_file(input)
    # step lengths from the times of the saved arrays
    totim = 0.0
    steps = Tuple{Int, Int, Float64}[]
    for s in hf.steps
        push!(steps, (Int(s.kstp), Int(s.kper), s.totim - totim))
        totim = s.totim
    end
    open(output, "w") do io
        for r in reversed_times(steps)
            s = hf.steps[r.index]
            layout = MO.OutputLayout(:dis, s.m1, s.m2, s.nlay)
            MO.write_head_record(
                io, layout, MO.read_head(hf, r.index);
                r.kstp, r.kper, r.pertim, r.totim, s.text,
            )
        end
    end
    return output
end

"""
    reverse_budget_file(input, output) -> output

Write the budget file `input` with the time steps in reverse order and the flows with the
opposite sign (the header of this file).
"""
function reverse_budget_file(input, output)
    bf = MO.open_budget_file(input)
    keys = MO.budget_kstpkper(bf)
    records = [findall(r -> (Int(r.kstp), Int(r.kper)) == k, bf.records) for k in keys]
    steps = [(k[1], k[2], bf.records[first(idx)].delt) for (k, idx) in zip(keys, records)]
    open(output, "w") do io
        for r in reversed_times(steps), i in records[r.index]
            rec = bf.records[i]
            data = MO.read_budget(bf, i)
            kw = (;
                r.kstp, r.kper, rec.delt, r.pertim, r.totim,
                dims = (rec.ndim1, rec.ndim2, -rec.ndim3),
            )
            if rec.imeth == 1
                MO.write_budget_array(io, rec.text, -data; kw...)
            else
                list = MO.BudgetList(data.id1, data.id2, -data.q, data.aux)
                MO.write_budget_list(
                    io, rec.text, list; kw..., rec.modelnam1, rec.paknam1,
                    rec.modelnam2, rec.paknam2, rec.auxtxt,
                )
            end
        end
    end
    return output
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 4 || error("usage: reverse_flow_files.jl in.hds out.hds in.cbb out.cbb")
    reverse_head_file(ARGS[1], ARGS[2])
    reverse_budget_file(ARGS[3], ARGS[4])
end
