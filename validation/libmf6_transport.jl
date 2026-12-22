# Dump libmf6's memory of the transport models of an MF6 simulation (T9.1), for the value
# tests of the transport input (test/unit/transport_input_test.jl).
#
# Runs the simulation through ModflowInterface.jl and writes `<outdir>/memory.jls`, a
# serialized (standard library) `Vector{Dict{String, Vector}}`: every non-empty Int32 and
# Float64 variable of the GWT6 models of mfsim.nam, after initialisation (entry 1) and at the
# end of the simulation (entry 2). The simulation is copied to <outdir>/model.
#
#   julia --project=reference/julia-env/mf6.8.2 validation/libmf6_transport.jl <simdir> <outdir>
#
# One simulation per process.

using ModflowInterface
import BasicModelInterface as BMI
using Serialization

function gwt_models(simdir)
    names = String[]
    for l in eachline(joinpath(simdir, "mfsim.nam"))
        w = split(l)
        length(w) >= 3 && uppercase(w[1]) == "GWT6" && push!(names, uppercase(w[3]))
    end
    return names
end

function snapshot(mf, prefixes)
    d = Dict{String, Vector}()
    for a in BMI.get_input_var_names(mf)
        any(p -> startswith(a, p * "/"), prefixes) || continue
        t = BMI.get_var_type(mf, a)
        (startswith(t, "DOUBLE") || startswith(t, "INTEGER")) && BMI.get_var_nbytes(mf, a) > 0 || continue
        d[String(a)] = collect(vec(BMI.get_value_ptr(mf, a)))
    end
    return d
end

function main(simdir, outdir)
    ispath(outdir) && error("output directory exists: $outdir")
    mkpath(outdir)
    workdir = joinpath(outdir, "model")
    cp(simdir, workdir)
    prefixes = gwt_models(workdir)
    mf = ModflowModel(workdir)
    BMI.initialize(mf)
    out = [snapshot(mf, prefixes)]
    while BMI.get_current_time(mf) < BMI.get_end_time(mf)
        BMI.update(mf)
    end
    push!(out, snapshot(mf, prefixes))
    BMI.finalize(mf)
    serialize(joinpath(outdir, "memory.jls"), out)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("usage: julia --project=<env> libmf6_transport.jl <simdir> <outdir>")
    main(ARGS[1], ARGS[2])
end
