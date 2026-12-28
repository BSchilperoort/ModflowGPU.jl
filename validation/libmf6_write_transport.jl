# Run an MF6 simulation through libmf6 with values that a coupled model reads and writes by address in every time step (T9.11), for the address tests of the
# transport model (test/unit/transport_test.jl).
#
# <simdir>/addresses.txt has a line `get <address>` or `set <address>` per address. After `prepare_time_step` a `set` address is read and gets 0.75 times its value plus 0.5;
# then every solution is solved with the calls of the XMI. Writes `<outdir>/values.jls`, a serialized (standard library)
# `Vector{Dict{String, Array}}` per time step: `before <address>` for the values read, and `<address>` for all addresses at the end of the step.
#
#   julia --project=reference/julia-env/mf6.8.2 validation/libmf6_write_transport.jl <simdir> <outdir>
#
# The simulation runs in <simdir>: pass a copy. One simulation per process.

using ModflowInterface
import ModflowInterface as MF
import BasicModelInterface as BMI
using Serialization

function main(simdir, outdir)
    ispath(outdir) && error("output directory exists: $outdir")
    mkpath(outdir)
    lines = map(l -> String.(split(l)), readlines(joinpath(simdir, "addresses.txt")))
    mf = ModflowModel(simdir)
    BMI.initialize(mf)
    value(a) = copy(BMI.get_value_ptr(mf, a))
    out = Dict{String, Array}[]
    while BMI.get_current_time(mf) < BMI.get_end_time(mf)
        d = Dict{String, Array}()
        MF.prepare_time_step(mf, 0.0)
        for (what, a) in lines
            what == "set" || continue
            d["before $a"] = value(a)
            p = BMI.get_value_ptr(mf, a)
            p .= 0.75 .* p .+ 0.5
        end
        for k in 1:MF.get_subcomponent_count(mf)
            MF.prepare_solve(mf, k)
            for _ in 1:only(BMI.get_value_ptr(mf, "SLN_$k/MXITER"))
                MF.solve(mf, k) && break
            end
            MF.finalize_solve(mf, k)
        end
        MF.finalize_time_step(mf)
        foreach(l -> d[l[2]] = value(l[2]), lines)
        push!(out, d)
    end
    BMI.finalize(mf)
    serialize(joinpath(outdir, "values.jls"), out)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: julia --project=<env> libmf6_write_transport.jl <simdir> <outdir>")
    main(ARGS[1], ARGS[2])
end
