# Random models against MF6 (T9.24): `julia --project=test validation/sweep/run.jl <command> ...`. Without a command it prints its help.
# This process only hands out the models: it does not load ModflowGPU. The workers are worker.jl.
include("draws.jl")
include("standard.jl")
include("tables.jl")

const HELP = """
Commands of validation/sweep/run.jl (options are `name=value`):

  run out=<file> cache=<folder> [options]     run models and write one line per model and preset to <file>, then print the table
      families=flow,transport,exchanges       default: all
      seeds=1:40 or seeds=3,7,12              default: the standard set of each family (standard.jl)
      presets=double,mixed,single  backend=cpu
      jobs=6                                  worker processes (this process comes on top of them)
      limit=300                               seconds for one model in all presets with its reference runs (300 more for the first of a worker, which compiles)
      memory=13                               GB that must be free before a worker starts: 3 for the worker, the rest is a reserve
      disk=6                                  GB that must stay free on the disks of cache and tmp
      tmp=<folder>                            for temporary files (default: the system's); what the sweep made there is removed
      engine=<worktree>                       the ModflowGPU of another checkout (it needs a Manifest.toml); models and comparison are those of this one
    Run again with the same file after a stop: the models in it are skipped.
  table <file> [<file> ...]                   the table of one or more files
  compare <old file> <new file>               two versions of the engine on the same models; the exit code is 1 if there are new failures
  keep <family> <seed> <folder>               write the input of one model to <folder>, to look at it (REFERENCE_DIR/mf6 is not run)

mf6 comes from REFERENCE_DIR (default: reference/ in this checkout). The folder of the cache must exist; it needs about 0.5 MB per model.
"""

gigabytes(x) = x / 2^30
seeds_of(text) = occursin(':', text) ? (r = parse.(Int, split(text, ':')); collect(r[1]:r[end])) : parse.(Int, split(text, ','))
project_of(checkout) = joinpath(checkout, "test")
const HERE = normpath(joinpath(@__DIR__, "..", ".."))

"The last commit of `checkout` that changed the engine, so that a commit that only changes the sweep or the docs is the same version."
function version(checkout)
    git(args) = String(readchomp(`git -C $checkout $args`))
    return git(`log -1 --format=%h --abbrev=10 -- src ext`) * (isempty(git(`status --porcelain -- src ext`)) ? "" : "-changed")
end

"A worker process and the pipe to it."
function start_worker(o, log)
    cmd = `$(Base.julia_cmd()) --project=$(project_of(o.engine)) --startup-file=no --threads=1 -O1 $(joinpath(@__DIR__, "worker.jl")) $(o.backend) $(o.cache) $(o.tmp)`
    cmd = addenv(cmd, "REFERENCE_DIR" => get(ENV, "REFERENCE_DIR", joinpath(HERE, "reference")), "TMPDIR" => o.tmp)
    return open(pipeline(cmd; stderr = log), "r+")
end

"""
Hand out `models` to `o.jobs` workers and call `keep(lines)` with the answers. A model that takes longer than the limit loses its worker, and so does
a worker that uses more than 5 GB.
"""
function hand_out(models, o, keep)
    queue, running, reason = Channel{Tuple{String, Int, String}}(Inf), Ref(0), Ref("")
    foreach(m -> put!(queue, m), models)
    close(queue)
    starting = ReentrantLock()  # one at a time, so that the next one sees the memory of the last
    function wait_for_memory()
        while gigabytes(Sys.free_memory()) < o.memory
            running[] == 0 && (reason[] = "only $(round(gigabytes(Sys.free_memory()); digits = 1)) GB of memory is free")
            isempty(reason[]) || return false
            sleep(5)
        end
        return true
    end
    function serve(n)
        worker, log = nothing, joinpath(o.tmp, "worker$n.log")
        stop!() = isnothing(worker) || (close(worker.in); timedwait(() -> !process_running(worker), 20) === :ok || kill(worker, Base.SIGKILL); worker = nothing; running[] -= 1)
        for (family, seed, presets) in queue
            isempty(reason[]) || break
            if any(d -> gigabytes(diskstat(d).available) < o.disk, (o.cache, o.tmp))
                reason[] = "less than $(o.disk) GB of disk is free"
                break
            end
            fresh = isnothing(worker)  # it compiles most of the engine with its first model
            if fresh
                ready = lock(starting) do
                    wait_for_memory() || return false
                    worker = start_worker(o, log)
                    running[] += 1
                    ok = readline(worker) == "ready"
                    ok || (reason[] = "a worker did not start: " * last(read(log, String), 1500))
                    return ok
                end
                ready || break
            end
            println(worker, "$family $seed $presets")
            lines, finished, slow = String[], false, Ref(false)
            timer = Timer(_ -> (slow[] = true; kill(worker, Base.SIGKILL)), o.limit + (fresh ? 300 : 0))
            memory = 0.0
            while !eof(worker)
                l = readline(worker)
                startswith(l, "done\t") && (finished = true; memory = parse(Float64, split(l, '\t')[2]); break)
                push!(lines, l)
            end
            close(timer)
            if finished
                keep(lines)
            else
                # The presets are not known apart: the whole model gets the verdict.
                what, why = slow[] ? ("time limit", "more than $(o.limit) s") : ("error", "the process ended: " * replace(last(read(log, String), 200), r"\s+" => " "))
                keep([join((family, seed, p, what, 0, 0, "-", "-", "-", "-", "0/0", "0/0", "", why), '\t') for p in split(presets, ',')])
                wait(worker)
                worker = nothing
                running[] -= 1
            end
            memory > 5 && stop!()
        end
        return stop!()
    end
    try
        @sync for n in 1:o.jobs
            @async serve(n)
        end
    catch e
        reason[] = sprint(showerror, e)
    end
    return reason[]
end

function sweep(options)
    get_option(name, default) = pop!(options, name, default)
    out, cache, engine = get_option("out", ""), get_option("cache", ""), abspath(get_option("engine", HERE))
    isempty(out) && error("run needs out=<file>")
    isdir(cache) || error("run needs cache=<folder>, a folder that exists")
    standard = Dict(STANDARD_SEEDS)
    families, seeds = String.(split(get_option("families", join(first.(STANDARD_SEEDS), ',')), ',')), get_option("seeds", "")
    presets = split(get_option("presets", "double,mixed,single"), ',')
    top = mktempdir(abspath(get_option("tmp", tempdir())); prefix = "sweep_")
    o = (;
        engine, cache = abspath(cache), tmp = top, backend = get_option("backend", "cpu"), jobs = parse(Int, get_option("jobs", "6")),
        limit = parse(Float64, get_option("limit", "300")), memory = parse(Float64, get_option("memory", "13")), disk = parse(Float64, get_option("disk", "6")),
    )
    isempty(options) || error("unknown option $(first(keys(options))); see the help")
    header = "# engine $(version(engine)) backend $(o.backend)"
    if isfile(out)
        readline(out) == header || error("$out is of another version of the engine or another backend: $(readline(out)), not $header")
    else
        write(out, header * "\n")
    end
    done = read_outcomes(out)
    # The families in turn, so that a sweep that is stopped has some of each.
    models = [(k, f, s, join((p for p in presets if !haskey(done, (f, s, String(p)))), ',')) for f in families for (k, s) in enumerate(isempty(seeds) ? standard[f] : seeds_of(seeds))]
    models = [m[2:4] for m in sort!(models; by = first, alg = MergeSort) if !isempty(m[4])]
    println("$header: $(length(models)) models, $(o.jobs) workers, results in $out")
    t, n, failed = time(), Ref(0), String[]
    reason = open(out, "a") do io
        filesize(out) > 0 && !endswith(read(out, String), "\n") && println(io)  # a line cut off by a stop
        hand_out(models, o, function (lines)
            n[] += 1
            for l in lines
                startswith(l, "failed\t") ? push!(failed, l) : println(io, l)
                f = split(l, '\t')
                f[4] in ("agrees", "mf6 fails too") || println("  ", first(join(f[[1, 2, 3, 4, 7, end]], ' '), 300))
            end
            flush(io)
            n[] % 20 == 0 && println("$(n[]) of $(length(models)) models, $(round(Int, time() - t)) s")
            flush(stdout)
        end)
    end
    rm(top; recursive = true, force = true)
    outcomes = filter(((k, _),) -> k[1] in families && k[3] in presets, read_outcomes(out))
    print_table(stdout, outcomes, VERDICTS)
    println("\n$(n[]) models in $(round((time() - t) / 60; digits = 1)) min with $(o.jobs) workers.")
    foreach(l -> println("The tool failed on ", l), failed)
    isempty(reason) || println("STOPPED EARLY: $reason. Run the same command again to go on.")
    return isempty(reason) && isempty(failed)
end

function main(args)
    isempty(args) && (print(HELP); return true)
    command, rest = args[1], args[2:end]
    if command == "run"
        return sweep(Dict{String, String}(String.(split(a, '='; limit = 2)) for a in rest))
    elseif command == "table"
        print_table(stdout, merge(read_outcomes.(rest)...), VERDICTS)
        return true
    elseif command == "compare"
        return print_comparison(stdout, read_outcomes(rest[1]), read_outcomes(rest[2]))
    elseif command == "keep"
        include(joinpath(@__DIR__, "sweep.jl"))
        S = getglobal(Main, :Sweep)
        println(Base.invokelatest(() -> S.FAMILIES[rest[1]](rest[3], S.Draws(rest[1], parse(Int, rest[2])))))
        return true
    end
    print(HELP)
    return false
end

main(ARGS) || exit(1)
