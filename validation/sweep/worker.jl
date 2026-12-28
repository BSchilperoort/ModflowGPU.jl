# A worker process of run.jl: takes lines `family seed presets` from stdin, answers with a line per outcome and then `done` with its memory in GB.
include("sweep.jl")

function serve(input, output, backend_name, cache, tmp, preconditioner, loop)
    backend = ModflowGPU.select_backend(backend_name)
    engine(args...; kw...) = Sweep.run_engine(args...; loop, kw...)
    Base.CoreLogging.disable_logging(Base.CoreLogging.Warn)
    println(output, "ready"); flush(output)
    for l in eachline(input)
        family, seed, presets = split(l)
        report(line) = (println(output, line); flush(output))
        try
            Base.invokelatest(Sweep.judge, String(family), parse(Int, seed); presets = Symbol.(split(presets, ',')), backend, cache, tmp, preconditioner, engine, report)
        catch e  # of the tool itself: the generator or the comparison
            showerror(stderr, e, catch_backtrace()); println(stderr)
            println(output, "failed\t$family\t$seed\t$(Sweep.one_line(e))")
        end
        GC.gc()
        backend_name == "rocm" && @eval AMDGPU.reclaim()
        memory = isfile("/proc/self/statm") ? parse(Int, split(read("/proc/self/statm", String))[2]) * 4096 / 2^30 : 0.0
        println(output, "done\t$memory"); flush(output)
    end
    return nothing
end

using ModflowGPU
let output = stdout, input = stdin
    redirect_stdout(stderr); redirect_stdin(devnull)
    if ARGS[1] != "cpu"
        package = Symbol(ModflowGPU.known_backend_package(ARGS[1]))
        @eval using $package
        @eval $package.allowscalar(false)
    end
    Base.invokelatest(serve, input, output, ARGS[1], ARGS[2], ARGS[3], Symbol(get(ARGS, 4, "auto")), Symbol(get(ARGS, 5, "run")))
    ccall(:_exit, Cvoid, (Cint,), 0)
end
