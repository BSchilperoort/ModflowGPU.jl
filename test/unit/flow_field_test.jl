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
using ModflowGPU: FlowField, GwfFlows, FmiFlows, FmiSpec, PackageFlows, CellStatus, TimeStep, BudgetList, update_flow!, absolute_heads,
    write_budget_array, write_budget_list, write_head_record, OutputLayout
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

function _ff_mf6(dir)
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

function _ff_compare(name, dir; presets = SOLVER_TEST_PRESETS, kw...)
    for_each_precision(; presets) do p
        mktempdir() do out
            specs, steps, host = _ff_run(dir, out, p.preset; kw...)
            tol = _FF_TOL[p.T]
            for (m, h) in zip(specs, host)
                base = splitext(basename(m.spec.oc.file))[1]
                own = _ff_worst(map(_ff_difference, h, _ff_files(m.spec, m.conn, out, base, steps, p.T)))
                @test all(getfield(own, k) <= tol.own * (k === :head ? 100 : 1) for k in _FF_QUANTITIES)
                ref = _ff_worst(map(_ff_difference, h, _ff_files(m.spec, m.conn, dir, base, steps, p.T)))
                @test all(getfield(ref, k) <= getfield(tol.mf6, k) for k in _FF_QUANTITIES)
                @info "FlowField $name/$(m.spec.name), :$(p.preset), $(length(steps)) step(s): memory vs own files: $(_ff_show(own)); vs mf6: $(_ff_show(ref))"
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
    if isfile(RUN_MF6)
        models = joinpath(@__DIR__, "..", "models")
        # DIS convertible with rewetting; DISU staggered; Newton with DRN AUXDEPTHNAME;
        # AUTO_FLOW_REDUCE; RIV, DRN, EVT and arrays; several models with exchanges: rewetting,
        # NEWTON, vertical, a mixed solution, DISU with XT3D on the exchange.
        for name in ("wetdry", "disu_staggered", "newton", "afr", "coupling_rde", ("multimodel/" .* ("rewet_exchange", "par_newton", "vertical_exchange_cv", "rewet_exchange_mixed", "disu_xt3d_all"))...)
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
    else
        @info "Skipping the flow fields against mf6: mf6 not found at $RUN_MF6 (set REFERENCE_DIR or MF6)"
    end
end
