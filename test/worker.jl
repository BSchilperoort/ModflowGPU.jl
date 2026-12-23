# A worker process of the parallel driver (test/parallel.jl): test/runtests.jl includes this file
# when MFGPU_TEST_WORKER=1, after the package and the helpers are loaded. Reads one line per
# unit from stdin, `group \t models \t log file`, runs that group with its output in the log
# file, and answers on stdout with `done`, the numbers of passed, failed, erroneous and broken
# tests, the seconds and the resident memory in bytes. Ends when stdin closes.

"""
Let the CPU backend compile one variant of each kernel (T9.3a). KernelAbstractions 0.10
compiles a second one, without bounds checks, from the second launch with an incomplete
workgroup on; small tests spend more on that than they gain. `split_launch` is internal to
KernelAbstractions, so the method is replaced only if it is the one known here. Returns a
warning if it is not (then nothing is changed), else an empty string.
"""
function one_kernel_variant!()
    KA = KernelAbstractions
    known = try
        B = KA.POCL.POCLBackend
        args = Tuple{B, KA.NDLaunch, KA.KI.Kernel{B}}
        CPU === B && which(KA.split_launch, args).sig == Tuple{typeof(KA.split_launch), args.parameters...} &&
            Base.return_types(KA.split_launch, args) == [Bool]
    catch
        false
    end
    known || return "KernelAbstractions $(pkgversion(KA)) has no `split_launch` as test/worker.jl knows it: " *
        "the CPU backend compiles two variants of each kernel (slower; adapt `one_kernel_variant!`)"
    @eval KernelAbstractions.split_launch(::$(KA.POCL.POCLBackend), ::$(KA.NDLaunch), ::$(KA.KI.Kernel{KA.POCL.POCLBackend})) = false
    return ""
end

"Resident memory of this process in bytes (where /proc is missing: its peak)."
function resident_memory()
    isfile("/proc/self/statm") || return Int(Sys.maxrss())
    return parse(Int, split(read("/proc/self/statm", String))[2]) * Int(ccall(:getpagesize, Cint, ()))
end

"Free what the last unit left, on the host and on the device."
function free_memory()
    GC.gc()
    TEST_BACKEND_NAME == "rocm" && @eval AMDGPU.reclaim()
    return nothing
end

function serve_units(input, output)
    for line in eachline(input)
        group, models, log = split(line, '\t')
        ENV["MFGPU_TEST_MODELS"] = models
        t = time()
        counts = open(log, "w") do io
            redirect_stdio(; stdout = io, stderr = io) do
                @info "Test group $group" * (isempty(models) ? "" : ", models $models")
                c = try
                    test_counts(run_groups([String(group) => [String(models)]]))
                catch err
                    # Failures and errors in tests are printed and counted; anything else ends the worker.
                    err isa Test.TestSetException || rethrow()
                    (err.pass, err.fail, err.error, err.broken)
                end
                Libc.flush_cstdio()
                c
            end
        end
        seconds = time() - t
        free_memory()
        println(output, join(("done", counts..., seconds, resident_memory()), '\t'))
        flush(output)
    end
    return nothing
end

let input = stdin, output = stdout
    redirect_stdin(devnull)  # a test cannot take a line of the driver
    redirect_stdout(stderr)  # only answers go to the driver
    warning = get(ENV, "MFGPU_TEST_FAST_COMPILE", "0") == "1" ? one_kernel_variant!() : ""
    println(output, "ready\t", warning)
    flush(output)
    serve_units(input, output)
end
