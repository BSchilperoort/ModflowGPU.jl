# Dump the cell status libmf6 sets in a GWT model at the start of every time step (T9.2,
# tsp-fmi.f90 `set_active_status`), for test/unit/flow_field_test.jl.
#
# Runs the simulation through ModflowInterface.jl, solution by solution, and writes
# `<outdir>/status.jls`, a serialized (standard library) vector with one
# `Dict{String, Vector}` per time step for GWT model <model>: `c0`, `ibound0` before
# `prepare_solve` of its solution <isol> (which calls `fmi_ad`) and `c1`, `ibound1` after it,
# and `<var>` for every Int32 and Float64 array `<MODEL>/FMI/<var>` after it. The simulation
# runs in <simdir>: pass a copy.
#
#   julia --project=reference/julia-env/mf6.8.2 validation/libmf6_cell_status.jl <simdir>,<model>,<isol> <outdir>
#
# One simulation per process.

using ModflowInterface
import ModflowInterface as MF
import BasicModelInterface as BMI
using Serialization

function main(simdir, model, isol, outdir)
    ispath(outdir) && error("output directory exists: $outdir")
    mkpath(outdir)
    mf = ModflowModel(simdir)
    BMI.initialize(mf)
    val(a) = collect(vec(BMI.get_value_ptr(mf, a)))
    fmi = filter(BMI.get_input_var_names(mf)) do a
        startswith(a, "$model/FMI/") && count('/', a) == 2 && BMI.get_var_nbytes(mf, a) > 0 &&
            any(t -> startswith(BMI.get_var_type(mf, a), t), ("DOUBLE", "INTEGER"))
    end
    out = Dict{String, Vector}[]
    while BMI.get_current_time(mf) < BMI.get_end_time(mf)
        MF.prepare_time_step(mf, 0.0)
        for i in 1:2
            d = Dict{String, Vector}()
            i == isol && (d["c0"] = val("$model/X"); d["ibound0"] = val("$model/IBOUND"))
            MF.prepare_solve(mf, i)
            if i == isol
                d["c1"] = val("$model/X")
                d["ibound1"] = val("$model/IBOUND")
                for a in fmi
                    d[last(split(a, '/'))] = val(a)
                end
                push!(out, d)
            end
            for _ in 1:only(BMI.get_value_ptr(mf, "SLN_$i/MXITER"))
                MF.solve(mf, i) && break
            end
            MF.finalize_solve(mf, i)
        end
        MF.finalize_time_step(mf)
    end
    BMI.finalize(mf)
    serialize(joinpath(outdir, "status.jls"), out)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: julia --project=<env> libmf6_cell_status.jl <simdir>,<model>,<isol> <outdir>")
    simdir, model, isol = split(ARGS[1], ',')
    main(String(simdir), String(model), parse(Int, isol), ARGS[2])
end
