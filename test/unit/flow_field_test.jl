# The flow field of a transport or particle model (T9.2; src/flow_field.jl, src/output/spdis.jl,
# src/transport/cell_status.jl):
#
# 1. Models of every kind of grid and formulation, with everything a flow field needs saved:
#    the GWF model in memory (`GwfFlows`), our own budget and head files and those of mf6
#    (run at test time) through FMI6 (`FmiFlows`) give the same `FlowField` in every step.
# 2. FMI6: the autotests fmi01-fmi04 (time-step rules, GWFGRID) and MF6's error messages.
# 3. The transport side: cell status against libmf6 on a GWF-GWT model that dries and rewets
#    and with chains of rewetted cells; `gwfsatold` and FLOW-CORRECTION against the GWT budget
#    file of mf6.
using ModflowGPU: FlowField, GwfFlows, FmiFlows, FmiSpec, PackageFlows, CellStatus, TimeStep, update_flow!, absolute_heads,
    build_connectivity, write_head_record
using Serialization: deserialize

const _FF_AUTOTESTS = joinpath(REFERENCE_DIR, "autotests")

# --- Fields on the host --------------------------------------------------------------------

_ff_package(p::PackageFlows) = begin
    # Files leave out records without a cell.
    nodes = Array(p.nodelist)[1:p.nbound]
    keep = findall(>(0), nodes)
    # The node -> record map holds the same records.
    ptr, rec = Array(p.nodeptr), Array(p.noderec)
    ok = all(n -> all(k -> nodes[rec[k]] == n, ptr[n]:(ptr[n + 1] - 1)), 1:(length(ptr) - 1)) && ptr[end] - 1 == length(keep)
    (; p.name, p.text, p.auxnames, nodes = nodes[keep], q = Float64.(Array(p.q))[keep], aux = Float64.(Array(p.aux))[:, keep], ok)
end

_ff_host(f::FlowField) = (;
    flowja = Float64.(Array(f.flowja)), sat = Float64.(Array(f.sat)), head = absolute_heads(f), spdis = Float64.(Array(f.spdis)),
    strgss = Float64.(Array(f.strgss)), strgsy = Float64.(Array(f.strgsy)), packages = map(_ff_package, f.packages), f.updated,
)

const _FF_QUANTITIES = (:flowja, :spdis, :sat, :head, :storage, :package)

# The largest difference per quantity: flows relative to the largest flow of the step, the
# specific discharge to its largest value, saturations and heads absolute.
function _ff_difference(a, b)
    dif(x, y) = maximum(abs.(x .- y); init = 0.0)
    big(x) = maximum(abs, x; init = 0.0)
    @test [(p.name, p.text, p.auxnames, p.nodes) for p in a.packages] == [(p.name, p.text, p.auxnames, p.nodes) for p in b.packages]
    @test all(p.ok for p in a.packages) && all(p.ok for p in b.packages)
    @test (a.head .== ModflowGPU.HDRY) == (b.head .== ModflowGPU.HDRY)
    @test length(a.strgss) == length(b.strgss) && length(a.strgsy) == length(b.strgsy)
    @test all(isapprox(p.aux, q.aux; rtol = 1.0e-6) for (p, q) in zip(a.packages, b.packages))
    qs = max(big(b.flowja), maximum(big(p.q) for p in b.packages; init = 0.0), 1.0e-300)
    return (;
        flowja = dif(a.flowja, b.flowja) / qs, spdis = dif(a.spdis, b.spdis) / max(big(b.spdis), 1.0e-300), sat = dif(a.sat, b.sat),
        head = dif(a.head, b.head), storage = max(dif(a.strgss, b.strgss), dif(a.strgsy, b.strgsy)) / qs,
        package = maximum(dif(p.q, q.q) for (p, q) in zip(a.packages, b.packages); init = 0.0) / qs,
    )
end
_ff_worst(ds) = NamedTuple(k => maximum(getfield(d, k) for d in ds) for k in _FF_QUANTITIES)
_ff_show(d) = join(("$k $(round(getfield(d, k); sigdigits = 2))" for k in _FF_QUANTITIES), ", ")

# --- Running -------------------------------------------------------------------------------

# Save everything a flow field needs in the input files of `dir`.
function _ff_save_all(dir)
    for f in readdir(dir; join = true)
        t = read(f, String)
        if endswith(f, ".npf")
            t = replace(t, r"(?mi)^\s*SAVE_\w+\s*\n" => "")
            occursin(r"BEGIN options"i, t) || (t = "BEGIN options\nEND options\n" * t)
            write(f, replace(t, r"BEGIN options"i => "BEGIN options\n  SAVE_FLOWS\n  SAVE_SPECIFIC_DISCHARGE\n  SAVE_SATURATION"))
        elseif endswith(f, ".oc")
            b = splitext(basename(f))[1]
            write(f, "BEGIN options\n  HEAD FILEOUT $b.hds\n  BUDGET FILEOUT $b.cbc\nEND options\nBEGIN period 1\n  SAVE HEAD ALL\n  SAVE BUDGET ALL\nEND period\n")
        elseif endswith(f, ".nam") && basename(f) != "mfsim.nam" && !occursin(r"^\s*SAVE_FLOWS"mi, t)
            write(f, occursin(r"BEGIN options"i, t) ? replace(t, r"BEGIN options"i => "BEGIN options\n  SAVE_FLOWS") : "BEGIN options\n  SAVE_FLOWS\nEND options\n" * t)
        end
    end
    return dir
end

# Run mf6 in `dir` when it is available.
function _ff_mf6(dir)
    isfile(RUN_MF6) || return dir
    out = read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir)); stderr = devnull), String)
    @test occursin("Normal termination", out)
    return dir
end

# Run the flow models of `dir`; per model the time steps and flow fields of the producer in
# memory, with the output files in `out`.
function _ff_run(dir, out, preset; kw...)
    s = initialize(dir; backend = TEST_BACKEND, precision = preset, outdir = out, kw...)
    flows = [GwfFlows(v) for v in s.views]
    host = [[] for _ in flows]
    steps = TimeStep[]
    while get_current_time(s) < get_end_time(s)
        ModflowGPU.update(s)
        push!(steps, s.steps[s.istep])
        for (h, p) in zip(host, flows)
            f = _ff_host(update_flow!(p))
            push!(h, f)
        end
        # The specific discharge of the device against the host version (Float64 arithmetic).
        for (h, v) in zip(host, s.views)
            ref = ModflowGPU.specific_discharge(v, ModflowGPU.model_flowja(v))
            @test preset === :single ? isapprox(h[end].spdis, ref; atol = 1.0e-5 * maximum(abs, ref)) : h[end].spdis == ref
        end
    end
    specs = [(; spec = ModflowGPU._vspec(v), conn = ModflowGPU._vconn(v)) for v in s.views]
    finalize_simulation(s)
    return specs, steps, host
end

# The flow fields of FMI6 files for the same time steps.
function _ff_files(spec, conn, dir, base, steps, T)
    fmi = FmiSpec(; files = ["GWFBUDGET" => "$base.cbc", "GWFHEAD" => "$base.hds"])
    p = FmiFlows(TEST_BACKEND, T, fmi, spec.dis, conn; simdir = dir)
    return [_ff_host(update_flow!(p, st, st === steps[end])) for st in steps]
end

# Tolerances per preset, of the two producers on our own flows and against mf6.
const _FF_TOL = Dict(
    Float64 => (; own = 1.0e-12, mf6 = (; flowja = 1.0e-6, spdis = 1.0e-6, sat = 1.0e-6, head = 1.0e-6, storage = 1.0e-6, package = 1.0e-6)),
    # flowja: 1.8e-4 on par_newton, whose heads are within 1.2e-4 m.
    Float32 => (; own = 1.0e-5, mf6 = (; flowja = 5.0e-4, spdis = 1.0e-3, sat = 1.0e-4, head = 1.0e-3, storage = 1.0e-4, package = 1.0e-4)),
)

function _ff_compare(name, dir; presets = name == "newton" ? SOLVER_TEST_PRESETS : TEST_PRESETS, kw...)
    for_each_precision(; presets) do p
        mktempdir() do out
            specs, steps, host = _ff_run(dir, out, p.preset; kw...)
            tol = _FF_TOL[p.T]
            for (m, h) in zip(specs, host)
                base = splitext(basename(m.spec.oc.file))[1]
                own = _ff_worst(map(_ff_difference, h, _ff_files(m.spec, m.conn, out, base, steps, p.T)))
                @test all(getfield(own, k) <= tol.own * (k === :head ? 100 : 1) for k in _FF_QUANTITIES)
                text = "FlowField $name/$(m.spec.name), :$(p.preset), $(length(steps)) step(s): memory vs own files: $(_ff_show(own))"
                if isfile(RUN_MF6)
                    ref = _ff_worst(map(_ff_difference, h, _ff_files(m.spec, m.conn, dir, base, steps, p.T)))
                    @test all(getfield(ref, k) <= getfield(tol.mf6, k) for k in _FF_QUANTITIES)
                    text *= "; vs mf6: $(_ff_show(ref))"
                end
                @info text
            end
        end
    end
    return nothing
end

# ANGLDEGX and vertices for test/models/disu_staggered (a row of four columns of 100 m, the
# second with two cells), which the specific discharge needs.
function _ff_disu_vertices(dir)
    f = joinpath(dir, "stg.disu")
    t = replace(read(f, String), "  NJA  17\n" => "  NJA  17\n  NVERT  10\n")
    t = replace(t, "END connectiondata" => "  angldegx\n    INTERNAL\n      0 0 0\n      0 180 0 0\n      0 180 0 0\n      0 180 180 0\n      0 180\nEND connectiondata")
    v = join("  $k $(100.0 * ((k - 1) % 5)) $(k <= 5 ? 100.0 : 0.0)\n" for k in 1:10)
    c = join("  $k $(100.0 * j - 50.0) 50.0 4 $j $(j + 1) $(j + 6) $(j + 5)\n" for (k, j) in enumerate((1, 2, 2, 3, 4)))
    write(f, t * "\nBEGIN vertices\n$(v)END vertices\n\nBEGIN cell2d\n$(c)END cell2d\n")
    return dir
end

@testset "FlowField: memory, own files, mf6" begin
    isfile(RUN_MF6) || @info "The flow fields are not compared with mf6: mf6 not found at $RUN_MF6 (set REFERENCE_DIR or MF6)"
    models = joinpath(@__DIR__, "..", "models")
    # DIS convertible with rewetting; DISU staggered; Newton with DRN AUXDEPTHNAME;
    # AUTO_FLOW_REDUCE; RIV, DRN, EVT and arrays; auxiliary values from time series and of
    # packages whose records change (READARRAYGRID); several models with exchanges: rewetting,
    # NEWTON, vertical, a mixed solution, DISU with XT3D on the exchange, ATS6 with a dry
    # cell that keeps its head (`keephead`).
    for name in ("wetdry", "disu_staggered", "newton", "afr", "coupling_rde", "ts_tas", "arraygrid", ("multimodel/" .* ("rewet_exchange", "par_newton", "vertical_exchange_cv", "rewet_exchange_mixed", "disu_xt3d_all", "exchange_keephead"))...)
        mktempdir() do tmp
            dir = joinpath(tmp, "m")
            cp(joinpath(models, name), dir)
            name == "disu_staggered" && _ff_disu_vertices(dir)
            _ff_compare(name, _ff_mf6(_ff_save_all(dir)))
        end
    end
    # The Newton model on DISV.
    mktempdir() do tmp
        dir = joinpath(tmp, "m")
        cp(joinpath(models, "newton"), dir)
        dis = only(load_simulation(dir).models).dis
        open(io -> _write_grid(io, _dis_as_disv(dis)), joinpath(dir, "nwt.dis"), "w")
        for f in ("nwt.chd", "nwt.drn", "nwt.rch", "nwt.wel")
            t = replace(read(joinpath(dir, f), String), r"(?m)^\s+(\d+) (\d+) (\d+) " => s -> (w = parse.(Int, split(s)); "  $(w[1]) $((w[2] - 1) * dis.ncol + w[3]) "))
            write(joinpath(dir, f), t)
        end
        nam = joinpath(dir, "nwt.nam")
        write(nam, replace(read(nam, String), "DIS6" => "DISV6"))
        _ff_compare("newton as DISV", _ff_mf6(_ff_save_all(dir)))
    end
end

@testset "GwfFlows: auxiliary values are copied only when they change" begin
    s = initialize(joinpath(@__DIR__, "..", "models", "newton"); backend = TEST_BACKEND, precision = :single, write_output = false)
    p = GwfFlows(only(s.views); spdis = false)
    ModflowGPU.update(s)
    k = only(findall(x -> x.name == "DRN", update_flow!(p).packages))
    aux = p.field.packages[k].aux
    values = Array(aux)
    fill!(aux, -7.0f0)
    ModflowGPU.update(s)
    update_flow!(p)
    @test all(==(-7.0f0), Array(aux)) && !any(==(-7.0f0), values)
    finalize_simulation(s)
end

# --- FMI6: the autotests and MF6's errors ----------------------------------------------------

_ff_error(f) =
try
    f()
    nothing
catch e
    e isa ModflowGPU.MF6InputError || rethrow()
    e.msg
end

# The flow fields FMI6 gives transport model `k` of the simulation in `dir`, for all its steps.
function _ff_fmi(dir, T; k = 1)
    sim = load_simulation(dir)
    t = sim.transport[k]
    p = FmiFlows(TEST_BACKEND, T, t.fmi, t.dis, build_connectivity(t.dis); simdir = dir)
    ModflowGPU.check_ssm_packages(t, p.field.packages)
    steps = ModflowGPU.time_steps(sim.tdis)
    return p, steps, [_ff_host(update_flow!(p, st, st === steps[end])) for st in steps]
end

@testset "FMI6: autotests fmi01-fmi04" begin
    if isdir(joinpath(_FF_AUTOTESTS, "fmi02")) && isdir(joinpath(_FF_AUTOTESTS, "fmi04"))
        # The flow models of fmi02 have MF6's default closures (flows within 1 % of the converged
        # ones): run them again with tight ones.
        tmp = mktempdir()
        tight = Dict{String, String}()
        for case in ("gwtfmi02_a", "gwtfmi02_b")
            isfile(RUN_MF6) || break
            tight[case] = joinpath(tmp, case)
            cp(joinpath(_FF_AUTOTESTS, "fmi02", case), tight[case])
            run(`chmod -R u+w $(tight[case])`)
            write(joinpath(tight[case], "gwf", "$case.ims"), "BEGIN nonlinear\n  OUTER_DVCLOSE 1.0e-10\n  OUTER_MAXIMUM 50\nEND nonlinear\nBEGIN linear\n  INNER_MAXIMUM 200\n  INNER_DVCLOSE 1.0e-11\n  INNER_RCLOSE 1.0e-11\nEND linear\n")
            _ff_mf6(joinpath(tight[case], "gwf"))
        end
        for_each_precision() do p
            # fmi01: a file without boundary packages, with a flow imbalance.
            dir = joinpath(_FF_AUTOTESTS, "fmi01", "fmi01a_fc")
            f, _, h = _ff_fmi(dir, p.T)
            @test only(h).flowja == p.T[0.01, 0.01, -0.01, 0.0, -0.01, 0.01, 0.01] && only(h).sat == ones(3) && only(h).head == ones(3)
            @test isempty(only(h).packages) && isempty(only(h).strgss)

            # fmi02: 3 + 3 flow steps for as many transport steps (a), 1 + 1 for 3 + 3 (b), and
            # two mismatches (c, d); fmi03: two transport models; fmi04: with GWFGRID.
            for (name, case, updated) in (
                    ("fmi02", "gwtfmi02_a", trues(6)), ("fmi02", "gwtfmi02_b", Bool[1, 0, 0, 1, 0, 0]),
                    ("fmi03", "gwtfmi03", nothing), ("fmi04", "gwtfmi04", nothing),
                )
                dir = joinpath(_FF_AUTOTESTS, name, case)
                name == "fmi02" && isfile(RUN_MF6) && (dir = tight[case])
                _, gsteps, host = mktempdir(out -> _ff_run(joinpath(dir, "gwf"), out, p.preset))
                for k in eachindex(load_simulation(joinpath(dir, "gwt")).transport)
                    f, steps, h = _ff_fmi(joinpath(dir, "gwt"), p.T; k)
                    isnothing(updated) || @test [x.updated for x in h] == updated
                    heads = !isnothing(f.heads)
                    ds = map(steps, h) do st, x
                        i = findlast(g -> g.kper == st.kper && g.kstp <= st.kstp, gsteps)
                        y = host[1][i]
                        _ff_difference(heads ? y : merge(y, (; head = zero(y.head))), x)
                    end
                    d = _ff_worst(ds)
                    tol = name != "fmi02" || isfile(RUN_MF6) ? _FF_TOL[p.T].mf6 : (; flowja = 0.01, spdis = 0.02, sat = 0.0, head = 0.0, storage = 0.0, package = 0.02)
                    @test all(getfield(d, q) <= getfield(tol, q) for q in _FF_QUANTITIES)
                    @info "FMI6 $case model $k vs the GWF model in memory, :$(p.preset): $(_ff_show(d))"
                end
            end
            for (name, case) in (("fmi02", "gwtfmi02_c"), ("fmi02", "gwtfmi02_d"), ("fmi04", "gwtfmi04idm"))
                dir = joinpath(_FF_AUTOTESTS, name, case, "gwt")
                @test _mv_port(_ff_error(() -> _ff_fmi(dir, p.T))) == _mv_mf6_error(read(joinpath(dir, "mfsim.lst"), String))
            end
        end
    else
        @info "Skipping the FMI6 autotests: $(_FF_AUTOTESTS)/fmi01-fmi04 not found"
    end
end

# The budget file `f` with only the records `keep`, the head file with only the steps `keep`.
_ff_filter_budget(f, keep) = (g = f * ".tmp"; bf = open_budget_file(f); ModflowGPU.write_budget_file(g, ModflowGPU.BudgetFile(f, filter(keep, bf.records))); mv(g, f; force = true))
function _ff_filter_heads(f, keep)
    hf = open_head_file(f)
    a = [(s, read_head(hf, i)) for (i, s) in enumerate(hf.steps) if keep(s)]
    open(f, "w") do io
        for (s, h) in a
            write_head_record(io, h; s.kstp, s.kper, s.pertim, s.totim)
        end
    end
    return nothing
end

@testset "FMI6: MF6's errors" begin
    src = joinpath(_FF_AUTOTESTS, "fmi02", "gwtfmi02_a")
    if isdir(src) && isfile(RUN_MF6)
        fmi(lines...) = d -> write(joinpath(d, "gwt", "gwtfmi02_a_gwt.fmi"), "BEGIN options\nEND options\nBEGIN packagedata\n" * join("  $l\n" for l in lines) * "END packagedata\n")
        bud, hds = "GWFBUDGET FILEIN ../gwf/gwtfmi02_a_gwf.bud", "GWFHEAD FILEIN ../gwf/gwtfmi02_a_gwf.hds"
        budfile(d) = joinpath(d, "gwf", "gwtfmi02_a_gwf.bud")
        hdsfile(d) = joinpath(d, "gwf", "gwtfmi02_a_gwf.hds")
        without(t) = d -> _ff_filter_budget(budfile(d), r -> strip(r.text) != t)
        ssm(t) = d -> (f = joinpath(d, "gwt", "gwtfmi02_a_gwt.ssm"); write(f, "BEGIN options\nEND options\nBEGIN sources\n$(t)END sources\n"))
        cases = [
            "missing file" => fmi("GWFBUDGET FILEIN nofile.bud", hds),
            "missing head file" => fmi(bud, "GWFHEAD FILEIN ../gwf/none.hds"),
            "mover" => fmi(bud, "GWFMOVER FILEIN ../gwf/gwtfmi02_a_gwf.bud"),
            "only heads" => fmi(hds),
            "no SPDIS" => without("DATA-SPDIS"),
            "no SAT" => without("DATA-SAT"),
            "no flows" => without("FLOW-JA-FACE"),
            "budget ends" => d -> _ff_filter_budget(budfile(d), r -> r.kper == 1 && r.kstp < 3),
            "budget step missing" => d -> _ff_filter_budget(budfile(d), r -> !(r.kper == 1 && r.kstp == 2)),
            "heads end" => d -> (fmi(bud, hds)(d); _ff_filter_heads(hdsfile(d), s -> s.kper == 1 && s.kstp < 3)),
            "head step missing" => d -> (fmi(bud, hds)(d); _ff_filter_heads(hdsfile(d), s -> !(s.kper == 1 && s.kstp == 2))),
            "head period missing" => d -> (fmi(bud, hds)(d); _ff_filter_heads(hdsfile(d), s -> s.kper == 2)),
            "no SSM" => d -> (f = joinpath(d, "gwt", "gwtfmi02_a_gwt.nam"); write(f, replace(read(f, String), r"(?mi)^\s*SSM6.*\n" => ""))),
            "SSM package" => ssm("  NOPACK AUX CONCENTRATION\n"),
            "SSM auxiliary" => ssm("  CHD-1 AUX NOAUX\n"),
        ]
        for (name, edit) in cases
            mktempdir() do tmp
                d = joinpath(tmp, "c")
                cp(src, d)
                run(`chmod -R u+w $d`)
                edit(d)
                out = read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir = joinpath(d, "gwt"))); stderr = devnull), String)
                theirs = _mv_mf6_error(out)
                ours = _ff_error(() -> _ff_fmi(joinpath(d, "gwt"), Float64))
                @testset "$name" begin
                    @test !isnothing(theirs) && !isnothing(ours) && _mv_port(first(split(ours, '\n'))) == theirs
                end
            end
        end
        # Flow types of advanced packages are not supported; PRT does not know them.
        dis = load_simulation(joinpath(src, "gwt")).transport[1].dis
        conn = build_connectivity(dis)
        spec = FmiSpec(; files = ["SFR-1" => "gwtfmi02_a_gwt.fmi"])
        @test_throws ModflowGPU.MF6UnsupportedError FmiFlows(TEST_BACKEND, Float64, spec, dis, conn; simdir = joinpath(src, "gwt"))
        @test _ff_error(() -> FmiFlows(TEST_BACKEND, Float64, spec, dis, conn; simdir = joinpath(src, "gwt"), component = :PRT)) == "UNKNOWN PRTFMI PACKAGEDATA: SFR-1"
        # A flow model on another grid.
        g = joinpath(_FF_AUTOTESTS, "fmi04", "gwtfmi04", "gwf", "gwtfmi04_gwf.dis.grb")
        other = _dis(; delr = [1.0, 1.0], delc = [1.0], top = ones(2, 1), botm = zeros(2, 1, 1))
        if isfile(g)
            n = read_grb(g)["NCELLS"]
            @test _ff_error(() -> FmiFlows(TEST_BACKEND, Float64, FmiSpec(; files = ["GWFGRID" => g]), other, build_connectivity(other))) ==
                "Error in GWTFMI: Models do not have the same discretization. GWF model has $n user nodes, this model has 2. Ensure discretization packages, including IDOMAIN, are identical."
        end
    else
        @info "Skipping MF6's FMI6 errors: mf6 or $src not found"
    end
end

# --- The transport side ----------------------------------------------------------------------

# `set_active_status` as in tsp-fmi.f90, cell by cell.
function _ff_status_reference!(c, ibound, sat, dryhead, flowja, ia, ja)
    wet = Int32.(sat .> 0)
    for n in eachindex(c)
        ibound[n] > 0 && dryhead[n] && (ibound[n] = 0; c[n] = -1.0e30)
    end
    for n in eachindex(c)
        (c[n] == -1.0e30 && !dryhead[n]) || continue
        cq = q = 0.0
        for ii in (ia[n] + 1):(ia[n + 1] - 1)
            (flowja[ii] > 0 && ibound[ja[ii]] != 0) || continue
            cq += c[ja[ii]] * flowja[ii]
            q += flowja[ii]
        end
        ibound[n] = 1
        c[n] = q > 0 ? cq / q : 0.0
    end
    return wet
end

_ff_dev(a) = ModflowGPU._device_copy(TEST_BACKEND, a)

@testset "Cell status: chains of rewetted cells" begin
    dis = _dis(; delr = ones(9), delc = ones(7), top = fill(10.0, 9, 7), botm = cat(fill(5.0, 9, 7), fill(0.0, 9, 7); dims = 3))
    conn = build_connectivity(dis)
    n, nja = Int(conn.nodes), Int(conn.nja)
    g = _Lcg(0x000000000000002a)
    rnd() = _next!(g, 1000) / 1000
    for_each_precision() do p
        most = 0
        for trial in 1:20
            ff = ModflowGPU.zero_flow_field(TEST_BACKEND, p.T, conn; spdis = false)
            q = zeros(nja)
            for i in 1:n, ii in (conn.ia[i] + 1):(conn.ia[i + 1] - 1)
                j = conn.ja[ii]
                i < j || continue
                # Trial 1: all flow to the next node, so that every cell waits for the last.
                q[ii] = trial == 1 ? -1.0 : rnd() - 0.5
                q[conn.isym[ii]] = -q[ii]
            end
            sat = [rnd() < 0.3 ? 0.0 : rnd() for _ in 1:n]
            wasdry = trial == 1 ? [k > 1 for k in 1:n] : [rnd() < 0.6 for _ in 1:n]
            isdry = trial == 1 ? falses(n) : [rnd() < 0.3 for _ in 1:n]
            c = Float64[wasdry[k] ? -1.0e30 : 1 + rnd() for k in 1:n]
            ib = Int32[wasdry[k] ? 0 : (rnd() < 0.1 && !isdry[k]) ? -1 : 1 for k in 1:n]
            cref, ibref = copy(c), copy(ib)
            wet = _ff_status_reference!(cref, ibref, sat, isdry, q, conn.ia, conn.ja)
            field = FlowField(_ff_dev(p.T.(q)), _ff_dev(p.T.(sat)), ff.head, ff.r, _ff_dev(Int32.(isdry)), ff.spdis, ff.strgss, ff.strgsy, ff.packages, true)
            st = CellStatus(TEST_BACKEND, p.T, n)
            copyto!(st.ibound, ib)
            dc = _ff_dev(p.T.(c))
            changed = ModflowGPU.set_active_status!(st, dc, field, _ff_dev(conn.ia), _ff_dev(conn.ja))
            ours = Float64.(Array(dc))
            @test Array(st.ibound) == ibref && Array(st.wet) == wet
            @test (ours .== Float64(p.T(-1.0e30))) == (cref .== -1.0e30)
            keep = cref .!= -1.0e30
            @test isapprox(ours[keep], cref[keep]; rtol = p.T === Float64 ? 1.0e-13 : 1.0e-5)
            ev = Array(st.event)
            @test changed == any(ev .!= 0) && ev == Int32[(ib[k] != 0 && ibref[k] == 0) ? 1 : (wasdry[k] && ibref[k] == 1) ? 2 : 0 for k in 1:n]
            most = max(most, count(==(2), ev))
        end
        @test most == n - 1
    end
end

# test/models/wetdry with a GWT model: IC by cell, MST with linear sorption, ADV, SSM without sources, the flow
# correction, everything saved.
function _ff_wetdry_transport(dir)
    cp(joinpath(@__DIR__, "..", "models", "wetdry"), dir)
    _ff_save_all(dir)
    for (f, t) in (
            "mfsim.nam" => """
                BEGIN timing
                  TDIS6  wd.tdis
                END timing
                BEGIN models
                  GWF6  wd.nam  wd
                  GWT6  t.nam  t
                END models
                BEGIN exchanges
                  GWF6-GWT6  t.gwfgwt  wd  t
                END exchanges
                BEGIN solutiongroup  1
                  IMS6  wd.ims  wd
                  IMS6  t.ims  t
                END solutiongroup  1
                """,
            "t.gwfgwt" => "BEGIN options\nEND options\n",
            "t.ims" => read(joinpath(dir, "wd.ims"), String),
            "t.nam" => "BEGIN options\n  SAVE_FLOWS\nEND options\nBEGIN packages\n  DIS6 wd.dis\n  IC6 t.ic\n  FMI6 t.fmi\n  MST6 t.mst\n  ADV6 t.adv\n  SSM6 t.ssm\n  OC6 t.oc\nEND packages\n",
            "t.ic" => "BEGIN griddata\n  strt LAYERED\n    INTERNAL\n      $(join(1.0:12.0, " "))\n    INTERNAL\n      $(join(24.0:-1.0:13.0, " "))\nEND griddata\n",
            "t.fmi" => "BEGIN options\n  SAVE_FLOWS\n  FLOW_IMBALANCE_CORRECTION\nEND options\n",
            "t.mst" => "BEGIN options\n  SAVE_FLOWS\n  SORPTION LINEAR\nEND options\nBEGIN griddata\n  porosity\n    CONSTANT 0.2\n  bulk_density\n    CONSTANT 2.0\n  distcoef\n    CONSTANT 0.1\nEND griddata\n",
            "t.adv" => "BEGIN options\nEND options\n",
            "t.ssm" => "BEGIN options\nEND options\nBEGIN sources\nEND sources\n",
            "t.oc" => "BEGIN options\n  CONCENTRATION FILEOUT t.ucn\n  BUDGET FILEOUT t.cbc\nEND options\nBEGIN period 1\n  SAVE CONCENTRATION ALL\n  SAVE BUDGET ALL\nEND period\n",
        )
        write(joinpath(dir, f), t)
    end
    return dir
end

@testset "Cell status, storage and flow correction against mf6" begin
    if isfile(RUN_MF6) && libmf6_available()
        mktempdir() do tmp
            dir = _ff_mf6(_ff_wetdry_transport(joinpath(tmp, "m")))
            cp(dir, joinpath(tmp, "lib"))
            run_libmf6_script("libmf6_cell_status.jl", joinpath(tmp, "lib") * ",T,2", joinpath(tmp, "out"))
            status = deserialize(joinpath(tmp, "out", "status.jls"))
            sim = load_simulation(dir)
            gwf, gwt = only(sim.models), only(sim.transport)
            conn = build_connectivity(gwt.dis)
            n = Int(conn.nodes)
            steps = ModflowGPU.time_steps(sim.tdis)
            bf, hf = open_budget_file(joinpath(dir, "t.cbc")), open_head_file(joinpath(dir, "t.ucn"))
            storage, correction = read_budget(bf; text = "STORAGE-SORBED"), read_budget(bf; text = "FLOW-CORRECTION")
            vcell = conn.area .* (conn.top .- conn.bot)
            @test length(status) == length(steps) == length(storage) == length(correction) == length(hf)
            for_each_precision() do p
                T = p.T
                p1 = FmiFlows(TEST_BACKEND, T, FmiSpec(; files = ["GWFBUDGET" => "wd.cbc", "GWFHEAD" => "wd.hds"]), gwt.dis, conn; simdir = dir)
                st = CellStatus(TEST_BACKEND, T, n)
                ia, ja = _ff_dev(conn.ia), _ff_dev(conn.ja)
                satold, rate = _ff_dev(zeros(T, n)), _ff_dev(zeros(T, n))
                events = Int32[]
                worst = zeros(3)
                for (k, s) in enumerate(status)
                    ff = update_flow!(p1, steps[k], k == length(steps))
                    # MF6's own arrays after `fmi_ad`.
                    host = _ff_host(ff)
                    @test isapprox(host.flowja, s["GWFFLOWJA"]; rtol = 1.0e-6) && isapprox(host.sat, s["GWFSAT"]; rtol = 1.0e-6)
                    c = _ff_dev(T.(s["c0"]))
                    ModflowGPU.set_active_status!(st, c, ff, ia, ja)
                    append!(events, Array(st.event))
                    @test Array(st.ibound) == s["ibound1"] && Array(st.wet) == s["IBDGWFSAT0"]
                    ours, theirs = Float64.(Array(c)), T.(s["c1"])
                    @test (ours .== T(-1.0e30)) == (theirs .== T(-1.0e30))
                    keep = theirs .!= T(-1.0e30)
                    worst[1] = max(worst[1], maximum(abs.(ours[keep] .- s["c1"][keep]); init = 0.0) / 24)
                    # `mst_cq_srb`, linear: vcell·rhob·Kd/delt·(satold·cold - sat·cnew); `cold` is 0 in a cell that was dry.
                    delt = steps[k].delt
                    ModflowGPU.saturation_old!(satold, ff, _ff_dev(T.(vcell)), delt)
                    cnew = vec(read_head(hf, k))
                    cold = ifelse.(s["ibound0"] .== 0, 0.0, s["c0"])
                    r = [s["ibound1"][i] > 0 ? vcell[i] * 0.2 / delt * (Float64(Array(satold)[i]) * cold[i] - host.sat[i] * cnew[i]) : 0.0 for i in 1:n]
                    big = maximum(vcell .* 0.2 ./ delt .* 24)
                    worst[2] = max(worst[2], maximum(abs.(r .- storage[k])) / big)
                    ModflowGPU.flow_correction!(rate, ff, _ff_dev(T.(cnew)), st.ibound, ia)
                    worst[3] = max(worst[3], maximum(abs.(Float64.(Array(rate)) .- correction[k])) / (24 * maximum(abs, host.flowja)))
                end
                @test count(==(1), events) > 0 && count(==(2), events) > 0
                @test all(worst .<= (T === Float64 ? 1.0e-12 : 1.0e-6))
                @info "GWT cell status vs mf6, :$(p.preset): $(count(==(1), events)) dried, $(count(==(2), events)) rewetted; concentration $(worst[1]), sorbed storage $(worst[2]), flow correction $(worst[3]) (relative)"
            end
        end
    else
        @info "Skipping the cell status against mf6: mf6 or libmf6 not found"
    end
    # The flow imbalance of fmi01 (0.01 in cells 1 and 3).
    dir = joinpath(_FF_AUTOTESTS, "fmi01", "fmi01a_fc")
    if isdir(dir)
        ref = only(read_budget(open_budget_file(joinpath(dir, "gwt_fmi01a_fc.cbc")); text = "FLOW-CORRECTION"))
        c = vec(read_head(open_head_file(joinpath(dir, "gwt_fmi01a_fc.ucn")), 1))
        for_each_precision() do p
            f, _, _ = _ff_fmi(dir, p.T)
            ia = _ff_dev(f.conn.ia)
            rate = ModflowGPU.flow_correction!(_ff_dev(zeros(p.T, 3)), f.field, _ff_dev(p.T.(c)), CellStatus(TEST_BACKEND, p.T, 3).ibound, ia)
            @test maximum(abs, ref) > 0.09 && isapprox(Float64.(Array(rate)), ref; rtol = p.T === Float64 ? 1.0e-14 : 1.0e-6)
        end
    end
end
