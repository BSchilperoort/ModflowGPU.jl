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
      preconditioner=auto                     another one: as if the user chose it for every solution
      loop=run                                `run_simulation`; `steps`: a loop over `do_time_step`, `solve`: a loop over `solve`, as in a coupled model
      jobs=6                                  worker processes (this process comes on top of them)
      limit=120                               seconds for one model in all presets with its reference runs (300 more for the first of a worker, which compiles)
      memory=13                               GB that must be free before a worker starts: 3 for the worker, the rest is a reserve
      disk=6                                  GB that must stay free on the disks of cache and tmp
      tmp=<folder>                            for temporary files (default: the system's); what the sweep made there (sweep_*) is removed, by the next sweep if it was killed
      engine=<worktree>                       the ModflowGPU of another checkout (it needs a Manifest.toml); models and comparison are those of this one
    Run again with the same file after a stop: the models in it are skipped.
  table <file> [<file> ...]                   the table of one or more files
  compare <old file> <new file>               two versions of the engine on the same models; the exit code is 1 if there are new failures
  keep <family> <seed> <folder>               write the input of one model to <folder> (needs `--project=test`)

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

"Remove what sweeps that were killed left in `tmp`: the name of a folder has the process that made it."
function remove_leftovers(tmp)
    for name in readdir(tmp)
        m = match(r"^sweep_(\d+)_", name)
        isnothing(m) || isdir("/proc/$(m[1])") || rm(joinpath(tmp, name); recursive = true, force = true)
    end
    return nothing
end

"A worker process and the pipe to it."
function start_worker(o, log)
    cmd = `$(Base.julia_cmd()) --project=$(project_of(o.engine)) --startup-file=no --threads=1 -O1 $(joinpath(@__DIR__, "worker.jl")) $(o.backend) $(o.cache) $(o.tmp) $(o.preconditioner) $(o.loop)`
    cmd = addenv(cmd, "REFERENCE_DIR" => get(ENV, "REFERENCE_DIR", joinpath(HERE, "reference")), "TMPDIR" => o.tmp)
    return open(pipeline(cmd; stderr = log), "r+")
end

"""
Hand out `models` to `o.jobs` workers and call `keep(line)` with every answer. A preset that takes a model over the limit, or in which the process ends, gets
that as its verdict; the other presets of the model are tried again by a new worker. A worker that uses more than 5 GB is replaced.
Returns why it stopped early, or an empty text.
"""
function hand_out(models, o, keep)
    queue, running, reason = copy(models), Ref(0), Ref("")
    starting = ReentrantLock()  # one at a time, so that the next one sees the memory of the last
    function start(log)
        while gigabytes(Sys.free_memory()) < o.memory
            running[] == 0 && (reason[] = "only $(round(gigabytes(Sys.free_memory()); digits = 1)) GB of memory is free")
            isempty(reason[]) || return nothing
            sleep(5)
        end
        worker = start_worker(o, log)
        running[] += 1
        readline(worker) == "ready" && return worker
        reason[] = "a worker did not start: " * last(read(log, String), 1500)
        return nothing
    end
    function finish(worker)
        close(worker.in)
        timedwait(() -> !process_running(worker), 20) === :ok || kill(worker, Base.SIGKILL)
        running[] -= 1
        return nothing
    end
    function serve(n)
        worker, log = nothing, joinpath(o.tmp, "worker$n.log")
        while !isempty(queue) && isempty(reason[])
            if any(d -> gigabytes(diskstat(d).available) < o.disk, (o.cache, o.tmp))
                reason[] = "less than $(o.disk) GB of disk is free"
                break
            end
            fresh = isnothing(worker)  # it compiles most of the engine with its first models
            fresh && (worker = lock(() -> start(log), starting))
            (isnothing(worker) || isempty(queue)) && break
            family, seed, presets = popfirst!(queue)
            println(worker, "$family $seed $(join(presets, ','))")
            left, slow, memory, model = copy(presets), Ref(false), nothing, ["", "0", ""]
            limit = Timer(_ -> (slow[] = true; kill(worker, Base.SIGKILL)), o.limit + (fresh ? 300 : 0))
            while isnothing(memory) && !eof(worker)
                l = readline(worker)
                if startswith(l, "done\t")
                    memory = parse(Float64, split(l, '\t')[2])
                elseif startswith(l, "model\t")
                    model = split(l, '\t')
                else
                    popfirst!(left); keep(l)
                end
            end
            close(limit)
            if isnothing(memory)  # the process ended
                what, why = slow[] ? ("time limit", "more than $(o.limit) s") : ("error", "the process ended: " * replace(last(read(log, String), 200), r"\s+" => " "))
                isempty(left) || keep(join((family, seed, popfirst!(left), what, model[2], 0, "-", "-", "-", "-", "0/0", "0/0", model[3], why), '\t'))
                isempty(left) || push!(queue, (family, seed, left))
                worker = finish(worker)
            elseif memory > 5
                worker = finish(worker)
            end
        end
        return isnothing(worker) || finish(worker)
    end
    @sync for n in 1:o.jobs
        @async serve(n)
    end
    return reason[]
end

function sweep(options)
    get_option(name, default) = pop!(options, name, default)
    out, cache, engine = get_option("out", ""), get_option("cache", ""), abspath(get_option("engine", HERE))
    isempty(out) && error("run needs out=<file>")
    isdir(cache) || error("run needs cache=<folder>, a folder that exists")
    families, seeds = String.(split(get_option("families", join(first.(STANDARD_SEEDS), ',')), ',')), get_option("seeds", "")
    presets = String.(split(get_option("presets", "double,mixed,single"), ','))
    tmp = abspath(get_option("tmp", tempdir()))
    isdir("/proc/self") && remove_leftovers(tmp)
    top = mktempdir(tmp; prefix = "sweep_$(getpid())_")
    o = (;
        engine, cache = abspath(cache), tmp = top, backend = get_option("backend", "cpu"), preconditioner = get_option("preconditioner", "auto"), loop = get_option("loop", "run"), jobs = parse(Int, get_option("jobs", "6")),
        limit = parse(Float64, get_option("limit", "120")), memory = parse(Float64, get_option("memory", "13")), disk = parse(Float64, get_option("disk", "6")),
    )
    o.loop in ("run", "steps", "solve") || error("loop=$(o.loop): use run, steps or solve")
    isempty(options) || error("unknown option $(first(keys(options))); see the help")
    header = "# engine $(version(engine)) backend $(o.backend)$(o.preconditioner == "auto" ? "" : " preconditioner $(o.preconditioner)")$(o.loop == "run" ? "" : " loop $(o.loop)")"
    if isfile(out)
        readline(out) == header || error("$out is of another version of the engine or another backend: $(readline(out)), not $header")
    else
        write(out, header * "\n")
    end
    done = read_outcomes(out)
    # The families in turn, so that a sweep that is stopped has some of each.
    models = [(k, f, s, [p for p in presets if !haskey(done, (f, s, p))]) for f in families for (k, s) in enumerate(isempty(seeds) ? standard_seeds(f) : seeds_of(seeds))]
    models = [m[2:4] for m in sort!(models; by = first, alg = MergeSort) if !isempty(m[4])]
    println("$header: $(length(models)) models, $(o.jobs) workers, results in $out")
    t, n, total, failed = time(), Ref(0), sum(m -> length(m[3]), models; init = 0), String[]
    reason = open(out, "a") do io
        filesize(out) > 0 && !endswith(read(out, String), "\n") && println(io)  # a line cut off by a stop
        hand_out(
            models, o, function (l)
                startswith(l, "failed\t") && return push!(failed, l)
                println(io, l); flush(io)
                f = split(l, '\t')
                f[4] in ("WRONG", "does not converge", "error", "time limit") && println("  ", first(join(f[[1, 2, 3, 4, 7, end]], ' '), 300))
                n[] += 1
                n[] % 50 == 0 && println("$(n[]) of $total runs, $(round(Int, time() - t)) s")
                return flush(stdout)
            end
        )
    end
    rm(top; recursive = true, force = true)
    outcomes = filter(((k, _),) -> k[1] in families && k[3] in presets, read_outcomes(out))
    print_table(stdout, outcomes, VERDICTS)
    println("\n$(n[]) runs in $(round((time() - t) / 60; digits = 1)) min with $(o.jobs) workers.")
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
        S = Base.invokelatest(getglobal, Main, :Sweep)
        println(Base.invokelatest(() -> S.FAMILIES[rest[1]](rest[3], S.Draws(rest[1], parse(Int, rest[2])))))
        return true
    end
    print(HELP)
    return false
end

main(ARGS) || exit(1)
