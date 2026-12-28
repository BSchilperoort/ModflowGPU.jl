# The tool for random models against mf6 (T9.24, validation/sweep): its random numbers, its verdicts and a few models. The sweep itself is not part of the tests.
isdefined(Main, :Sweep) || include(joinpath(@__DIR__, "..", "..", "validation", "sweep", "sweep.jl"))
isdefined(Main, :print_comparison) || include(joinpath(@__DIR__, "..", "..", "validation", "sweep", "tables.jl"))

# A reference and a run with the given errors: one cell whose head is 0 in the tight run.
function _sw_reference(own; changed = 0.0, float32 = 0.0, status = :ok, ats = false)
    e(x) = isnothing(x) ? nothing : Sweep.Errors(:head => x, :dry => 0.0)
    return Sweep.Reference(0, status, _sw_results(0.0), e(own), Dict{String, Union{Nothing, Sweep.Errors}}("RCM ordering" => e(changed), "closures x 0.5" => e(0.0)), e(float32), 0.0, ats)
end
_sw_results(head) = Sweep.Results(Dict("flow.hds" => [(1.0, [head, 1.0e30])]), Dict())
_sw_run(head) = Sweep.EngineRun(:converged, "", _sw_results(head), (1, 1), 0.0)
_sw_verdict(args...) = Sweep.verdict(args...)[1]

@testset "Random models: draws" begin
    d = Sweep.Draws("flow", 7)
    # Fixed: another value means other models for all seeds.
    @test Sweep.unit(d, "shape") == Sweep.unit(Sweep.Draws("flow", 7), "shape") == 0.7615279946656394
    @test Sweep.unit(d, "k", 12) == 0.8233114392492894
    @test allunique([Sweep.unit(Sweep.Draws(f, s), n, i) for f in ("flow", "transport") for s in 1:9 for n in ("a", "b") for i in 0:9])
    @test 0.45 < sum(i -> Sweep.unit(d, "mean", i), 1:10_000) / 10_000 < 0.55
    # An option that is added later.
    late(s) = Sweep.pick(Sweep.Draws("flow", s), "new option", ("none", "BUY"); from = 1001)
    @test all(s -> late(s) == "none", 1:1000) && any(s -> late(s) == "BUY", 1001:1020)
    # The changes of the reference runs.
    ims = "BEGIN options\n  COMPLEXITY MODERATE\nEND options\nBEGIN nonlinear\nEND nonlinear\nBEGIN linear\n  INNER_RCLOSE 0.5 STRICT\nEND linear\n"
    half = Sweep.scale_closures(ims, 0.5)
    @test occursin("OUTER_DVCLOSE 0.005\n", half) && occursin("INNER_DVCLOSE 0.005\n", half) && occursin("INNER_RCLOSE 0.25 STRICT\n", half) && !occursin("0.5 STRICT", half)
    @test Sweep.last_digits(3.7) == Sweep.last_digits(3.7) != 3.7 && isapprox(Sweep.last_digits(3.7), 3.7; rtol = 2.0e-14)
end

@testset "Random models: verdicts" begin
    @test _sw_verdict(_sw_reference(0.0), _sw_run(9.0e-4), :double) == "agrees"
    @test _sw_verdict(_sw_reference(0.0), _sw_run(2.0e-3), :mixed) == "WRONG"
    @test _sw_verdict(_sw_reference(3.0e-3), _sw_run(2.0e-2), :double) == "agrees"         # less than 10 times mf6's error
    @test _sw_verdict(_sw_reference(3.0e-3), _sw_run(4.0e-2), :double) == "WRONG"
    @test _sw_verdict(_sw_reference(3.0e-3; changed = 5.0e-2), _sw_run(4.0e-2), :double) == "undetermined"
    @test _sw_verdict(_sw_reference(3.0e-3; changed = 3.0e-2), _sw_run(4.0e-2), :double) == "WRONG"
    # mf6 changes its heads by as much, but not which cells are dry.
    dry_too = Sweep.EngineRun(:converged, "", Sweep.Results(Dict("flow.hds" => [(1.0, [4.0e-2, 0.0])]), Dict()), (1, 1), 0.0)
    @test _sw_verdict(_sw_reference(3.0e-3; changed = 5.0e-2), dry_too, :double) == "WRONG"
    # Rounding of the input counts for `:single` only.
    @test _sw_verdict(_sw_reference(0.0; float32 = 5.0e-3), _sw_run(4.0e-2), :single) == "agrees"
    @test _sw_verdict(_sw_reference(0.0; float32 = 5.0e-3), _sw_run(4.0e-2), :mixed) == "WRONG"
    @test _sw_verdict(_sw_reference(0.0), _sw_run(NaN), :double) == "WRONG"
    @test _sw_verdict(_sw_reference(0.0), _sw_run(-1.0e30), :double) == "WRONG"            # a dry cell
    # Another last step, or no file at all.
    late = Sweep.EngineRun(:converged, "", Sweep.Results(Dict("flow.hds" => [(0.5, [0.0, 1.0e30])]), Dict()), (1, 1), 0.0)
    nothing_written = Sweep.EngineRun(:converged, "", Sweep.Results(Dict(), Dict()), (1, 1), 0.0)
    @test _sw_verdict(_sw_reference(0.0), late, :double) == _sw_verdict(_sw_reference(0.0), nothing_written, :double) == "WRONG"
    # With ATS the steps can differ and the end counts; without it a step that only one of them has is wrong.
    more = Sweep.EngineRun(:converged, "", Sweep.Results(Dict("flow.hds" => [(0.5, [9.0, 1.0e30]), (1.0, [0.0, 1.0e30])]), Dict()), (1, 1), 0.0)
    @test _sw_verdict(_sw_reference(0.0; ats = true), more, :double) == "agrees"
    @test _sw_verdict(_sw_reference(0.0), more, :double) == "WRONG"
    budgets(times...; q = 1.0) = Sweep.Results(Dict(), Dict("flow.cbc" => [(t, Dict((0, 0, "CHD", "") => (1.0, 0.0), (0, 0, "WEL", "") => (0.0, q))) for t in times]))
    @test Sweep.errors(budgets(0.5, 1.0), budgets(1.0))[:steps] == Sweep.errors(budgets(1.0), budgets(0.5, 1.0))[:steps] == 1
    @test Sweep.errors(budgets(1.0), budgets(1.0; q = 0.9))[:budget] ≈ 0.1
    # The limits of `:single` are not tighter than those of `:double`; an infinite head is not a dry cell; no results at all are not an agreement.
    @test all(p -> _sw_verdict(_sw_reference(0.0), _sw_run(9.0e-4), p) == "agrees", (:double, :mixed, :single))
    @test Sweep.errors(_sw_results(0.0), Sweep.Results(Dict("flow.hds" => [(1.0, [0.0, Inf])]), Dict()))[:dry] == 1
    @test Sweep.errors(_sw_results(0.0), _sw_results(Inf))[:head] == Inf
    empty_results = Sweep.Results(Dict(), Dict())
    nothing_saved = Sweep.Reference(0, :ok, empty_results, Sweep.Errors(), Dict(), nothing, 0.0, false)
    @test _sw_verdict(nothing_saved, Sweep.EngineRun(:converged, "", empty_results, (1, 1), 0.0), :double) == "error"
    @test Sweep.all_finite(_sw_results(1.0)) && !Sweep.all_finite(_sw_results(NaN)) && !Sweep.all_finite(empty_results)
    # Times that differ by less than an ATS step are different steps.
    @test Sweep.common_steps([(100.0, 0), (100.01, 0), (200.0, 0)], [(100.01, 0), (200.0, 0)]) == [(2, 1), (3, 2)]
    ended(how, message = "") = Sweep.EngineRun(how, message, nothing, (0, 0), 0.0)
    @test _sw_verdict(_sw_reference(0.0), ended(:stopped, "try :mixed"), :single) == "does not converge"
    @test occursin("DOES NOT NAME", Sweep.verdict(_sw_reference(0.0), ended(:stopped, "failed"), :single)[3])
    @test occursin("RCM", Sweep.verdict(_sw_reference(0.0; changed = nothing), ended(:stopped), :double)[3])
    @test _sw_verdict(_sw_reference(0.0; status = :fails), ended(:stopped), :double) == "mf6 fails too"
    @test _sw_verdict(_sw_reference(0.0; status = :fails), _sw_run(0.0), :double) == "only mf6 fails"
    @test _sw_verdict(_sw_reference(0.0; status = :no_tight_run), _sw_run(0.0), :double) == "no tight run"
    @test _sw_verdict(_sw_reference(0.0), ended(:error, "x"), :double) == "error"
end

# The input of model `seed` with every call of the engine replaced by `engine`.
_sw_judge(family, seed, cache; presets = (:double,), engine = Sweep.run_engine) = Sweep.judge(family, seed; presets, backend = TEST_BACKEND, cache, engine)

if !isfile(Sweep.RUN_MF6)
    @info "Skipping the random models of the sweep tool: no mf6 ($(Sweep.RUN_MF6))"
else
    @testset "Random models against mf6" begin
        mktempdir() do cache
            others = mktempdir()  # the references of the models that the tests of the cache do not count
            # The models of the standard set stay the same (the generators of the tests use Julia's random numbers, so not checked with another Julia).
            mktempdir() do dir
                h(family, seed) = (d = joinpath(dir, "$family$seed"); Sweep.FAMILIES[family](d, Sweep.Draws(family, seed)); Sweep.model_hash(d))
                @test h("flow", 28) == 0x3d602c0c2fc739e1
                VERSION.minor == 12 && @test h("exchanges", 19) == 0xa12b5e7a7200588d
            end
            outcomes = [_sw_judge("flow", 28, cache; presets = (:double, :single)); _sw_judge("transport", 11, cache; presets = (:double, :single))]
            @test all(o -> o.verdict == "agrees", outcomes)
            @test all(o -> 0 < maximum(values(o.ours)) < 1, outcomes)
            @test sort(readdir(cache)) == ["flow-28.ref", "transport-11.ref"] && all(f -> filesize(f) < 2^20, readdir(cache; join = true))

            # T9.14: BUY6 from its first seed on, in three families.
            mktempdir() do dir
                has_buy(family, seed) = (d = joinpath(dir, "$family$seed"); Sweep.FAMILIES[family](d, Sweep.Draws(family, seed)); any(endswith(".buy"), readdir(d)))
                n = Sweep.BUY_SEEDS
                @test all(f -> count(s -> has_buy(f, s), n:(n + 9)) >= 5 && !any(s -> has_buy(f, s), (n - 5):(n - 1)), ("flow", "transport", "exchanges"))
            end

            # T9.25: nearly steady sections that were wrong without a message: with `:ilu0` after `:mc_ilu0` the concentrations were 1 to 3 times the largest one off.
            # Now they are closer to the tight run than mf6 is.
            for seed in (43, 87), o in _sw_judge("sections", seed, others; presets = (:double, :mixed))
                @test o.verdict == "agrees" && o.ours[:conc] < o.mf6[:conc]
            end
            # A step that is repeated, and after it one that fails in the same way with `:ilu0`: that is repeated with the default.
            o = only(_sw_judge("transport", 423, others))
            @test o.verdict == "agrees" && occursin("1 ilu0, 1 mc_ilu0", o.note)
            # T9.11: the same in a loop over `solve`.
            loop = only(_sw_judge("transport", 423, others; engine = (a...; kw...) -> Sweep.run_engine(a...; kw..., loop = :solve)))
            @test loop.results == o.results && loop.note == o.note

            # A second run takes the reference from the cache and gives the same results.
            before = mtime.(readdir(cache; join = true))
            again = only(_sw_judge("transport", 11, cache))
            @test again.results == outcomes[3].results && again.model == outcomes[3].model && mtime.(readdir(cache; join = true)) == before

            # The engine gives a wrong concentration in one cell in the last step.
            function wrong(dir, out, input; kw...)
                r = Sweep.run_engine(dir, out, input; kw...)
                c = last(r.results.fields["trans.ucn"][end])
                c[argmax(ifelse.(c .< 1.0e29, c, -Inf))] *= 1.4
                return r
            end
            o = only(_sw_judge("transport", 11, cache; engine = wrong))
            @test o.verdict == "WRONG" && occursin("conc", o.note) && o.results != again.results
            # The same error in a model where mf6 itself changes by more.
            @test only(_sw_judge("transport", 98, cache; engine = wrong)).verdict == "undetermined"
            # The engine gets too few outer iterations.
            function short(dir, out, input; kw...)
                foreach(f -> _edit(s -> Sweep.set_ims(s, ["OUTER_MAXIMUM" => 1]), joinpath(dir, f)), ("flow.ims", "trans.ims"))
                return Sweep.run_engine(dir, out, input; kw...)
            end
            o = only(_sw_judge("transport", 11, cache; engine = short))
            @test o.verdict == "does not converge" && occursin("ConvergenceError", o.note)

            # The output files: table and comparison.
            path = joinpath(cache, "a.txt")
            write(path, "# header\n" * join(Sweep.line.(outcomes) .* "\n") * "cut off\tby a st")
            a = read_outcomes(path)
            @test length(a) == 4
            table = sprint(print_table, a, VERDICTS)
            @test occursin("| transport | `:double` | 1 | 1 | 0 |", table) && occursin("Largest errors that pass", table)
            b = merge(a, Dict(("transport", 11, "double") => merge(a[("transport", 11, "double")], (; verdict = "WRONG", results = "1", ours = "conc=0.3"))))
            io = IOBuffer()
            @test print_comparison(io, a, a) && !print_comparison(io, a, b) && print_comparison(io, b, a)
            text = String(take!(io))
            @test occursin("1 bitwise equal", text) && occursin("NEW FAILURE: transport 11", text) && occursin("1 mended", text) && occursin("twice as far", text)
        end
    end
end
