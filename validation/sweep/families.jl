# The families of random models (T9.24). A family is a function `(dir, d::Draws) -> description` that writes the MF6 input of model `d.seed`
# to `dir`. How to add an option or a family: docs/dev/test_suite.md, "Random models against MF6".

"Sorption and decay, for `reaction_mst` and `immobile_ist` (test/dispersion_models.jl)."
draw_reactions(d) = pick(d, "sorption", ("", "", "LINEAR", "FREUNDLICH", "LANGMUIR")), pick(d, "decay", ("", "", "FIRST_ORDER_DECAY", "ZERO_ORDER_DECAY"))

add_option(text, line, block = "options") = replace(text, Regex("^(BEGIN $block.*)\$", "im") => SubstitutionString("\\1\n  $line"); count = 1)
change(f, dir, file) = _edit(f, joinpath(dir, file))

"Transport models: the small ones of the tests with every option (half of the seeds), large ones, and rows and cross sections."
function transport_family(dir, d)
    mod(d.seed, 4) in (1, 3) && return small_transport(dir, d)
    mod(d.seed, 4) == 2 && return "large " * flow_model(dir, d; transport = true)
    return long_transport(dir, d)
end

"`random_transport` (90 cells: cells that dry, all grids) with a flow model in memory or, for a third of the seeds, mf6's flow files."
function small_transport(dir, d)
    grid, flow = pick(d, "grid", (:dis, :disv, :disu)), pick(d, "flow", (:confined, :convertible, :newton))
    scheme = pick(d, "scheme", ("UPSTREAM", "CENTRAL", "TVD", "UTVD", "UPSTREAM", "CENTRAL", "TVD", "UTVD", nothing))
    sorption, decay = draw_reactions(d)
    nist, dispersion = pick(d, "immobile", (0, 0, 0, 1, 2)), pick(d, "dispersion", ("XT3D_OFF", "XT3D", "XT3D", "none"))
    strips, rewet = chance(d, "strips", 0.15), flow === :convertible && chance(d, "rewet", 0.5)
    files, ats = chance(d, "fmi", 1 / 3), chance(d, "ats", 0.2)
    buy = chance(d, "buy", 0.8; from = BUY_SEEDS)
    files &= !buy
    reactions = (; d.seed, sorption, decay, factor = pick(d, "rate", (0.1, 1.0)))
    ist = [immobile_ist(i; reactions..., volfrac = 0.8 / nist, empty = flow !== :newton) for i in 1:nist]
    random_transport(dir; d.seed, grid, flow, scheme, ist, strips, mst = sorption == decay == "" ? nothing : reaction_mst(; reactions...), xt3d = dispersion == "XT3D_OFF" ? "XT3D_OFF" : "")
    dispersion == "none" && change(s -> _drop_lines(s, r"^  DSP6"), dir, "trans.nam")
    if rewet
        change(s -> replace(add_option(s, "REWET WETFCT 0.3 IWETIT 2 IHDWET 0"), "END griddata" => "  wetdry\n    CONSTANT -0.5\nEND griddata"), dir, "flow.npf")
    end
    write(joinpath(dir, "flow.ims"), draw_ims(d, "flow"; newton = flow === :newton))
    write(joinpath(dir, "trans.ims"), draw_ims(d, "trans"; newton = true))
    chance(d, "short_steps", 0.5) && shorter_steps(dir)
    buy && add_buoyancy(dir, d, ["flow"], ["trans"], 50.0)
    if files  # the flow of mf6 with these settings
        input = readdir(dir)
        mf6_converges(dir) ? _flow_from_files!(dir, "flow", "trans.fmi") : (files = false)
        foreach(f -> f in input || files && f in ("flow.hds", "flow.cbc") || rm(joinpath(dir, f)), readdir(dir))
    elseif ats
        change(s -> add_option(s, "ATS6 FILEIN sim.ats"), dir, "sim.tdis")
        write(joinpath(dir, "sim.ats"), _rt_block("dimensions", ["  MAXATS 2"]) * _rt_block("perioddata", ["  2 7.0 0.01 80.0 1.7 5.0", "  3 3.0 0.01 90.0 1.5 5.0"]))
        isnothing(scheme) || chance(d, "percel", 0.5) && change(s -> add_option(s, "ATS_PERCEL 0.5"), dir, "trans.adv")
    end
    return "small $grid $flow$(strips ? " strips" : "")$(rewet ? " rewet" : "")$(files ? " fmi" : ats ? " ats" : "")$(buy ? " buy" : "") | $(something(scheme, "noadv")) $dispersion $sorption $decay$(nist > 0 ? " IST$nist" : "")"
end

"Time steps of 25 days instead of up to 150: the limiters of TVD and UTVD and the nonlinear reactions then converge more often, in mf6 too."
shorter_steps(dir) = change(s -> replace(s, r"^  300.0 \d+ 1.3"m => "  300.0 12 1.0", r"^  400.0 \d+ 1.3"m => "  400.0 16 1.0"), dir, "sim.tdis")

"Long rows, cross sections, groundwater age, and a DISU row numbered from right to left (test/dispersion_models.jl)."
function long_transport(dir, d)
    kind, n = pick(d, "kind", (:row, :section, :section, :age, :reversed)), pick(d, "columns", 200:1200)
    kind === :reversed && (n = pick(d, "reversed", 20:60))
    layers = kind in (:section, :age) ? pick(d, "layers", 2:6) : 1
    delr = logbetween(d, "delr", 1.0, 100.0)
    scheme = pick(d, "scheme", ("CENTRAL", "UPSTREAM", "TVD", "UTVD"))
    if kind === :reversed
        reversed_row_transport(dir; n, alh = logbetween(d, "alh", 1.0, 50.0))
    elseif kind === :age
        age_transport(dir; porosity = 0.2, n, layers, delr)
    else
        long_row_transport(dir; n, layers, delr)
    end
    change(s -> replace(s, r"SCHEME \w+" => "SCHEME $scheme"), dir, "trans.adv")
    if kind in (:row, :section)
        # Half of the seeds keep the 2 steps of 2e5 days and the dispersivity of 100 m of the tests: nearly steady, a hard matrix, but concentrations near 1 nearly
        # everywhere. In the others the front (0.75 m/d) goes through a part of the row.
        time, alh = round(n * delr / 0.75 * logbetween(d, "span", 0.1, 1.5); sigdigits = 3), round(delr * logbetween(d, "alh", 0.5, 50.0); sigdigits = 3)
        if chance(d, "front", 0.5)
            change(s -> replace(s, "4.0e5 2 1.0" => "$time $(pick(d, "steps", 4:10)) 1.2"), dir, "sim.tdis")
            change(s -> replace(s, "CONSTANT 100.0" => "CONSTANT $alh", "CONSTANT 10.0" => "CONSTANT $(alh / 10)"), dir, "trans.dsp")
        end
    end
    write_flow_output(dir)
    write(joinpath(dir, "flow.ims"), draw_ims(d, "flow"))
    write(joinpath(dir, "trans.ims"), draw_ims(d, "trans"; newton = true))
    return "$kind $(n)x$layers | $scheme"
end

"""
Nearly steady cross sections of 300 to 1000 columns and 3 to 12 layers with SIMPLE or loose closures for the transport model (T9.25): hard matrices, and corrections
that are small while the error is still large. The flow model has COMPLEX or tight closures: with loose ones mf6 has heads that are metres off, and nothing is left to compare. The kind of transport 120 and 184, in other sizes, with other dispersivities (a cell Péclet number of 0.01 to 100) and layers of different conductivity.
"""
function section_family(dir, d)
    n, layers = 300 + floor(Int, 701 * unit(d, "columns")), 3 + floor(Int, 10 * unit(d, "layers"))
    delr, scheme = logbetween(d, "delr", 1.0, 100.0), pick(d, "scheme", ("UPSTREAM", "UPSTREAM", "CENTRAL", "TVD", "UTVD"))
    long_row_transport(dir; n, layers, delr)
    change(s -> replace(s, "SCHEME CENTRAL" => "SCHEME $scheme"), dir, "trans.adv")
    # The dispersivity of the tests (100 m), or one that goes with the size of the cells.
    alh = chance(d, "wide", 0.5) ? 100.0 : round(delr * logbetween(d, "alh", 0.01, 100.0); sigdigits = 3)
    change(s -> replace(s, "CONSTANT 100.0" => "CONSTANT $alh", "CONSTANT 10.0" => "CONSTANT $(alh / 10)"), dir, "trans.dsp")
    layered = chance(d, "layered", 0.5)
    layered && change(s -> replace(s, "  k\n    CONSTANT 10.0" => "  k LAYERED\n" * join(("    CONSTANT $(logbetween(d, "k", 0.1, 100.0, l))" for l in 1:layers), "\n")), dir, "flow.npf")
    # The steps of the tests (2 of 2e5 days), or 5 pore volumes in 3 steps.
    chance(d, "long", 0.6) || change(s -> replace(s, "4.0e5 2 1.0" => "$(round(10 * n * delr; sigdigits = 3)) 3 1.0"), dir, "sim.tdis")
    write_flow_output(dir)
    write(joinpath(dir, "flow.ims"), draw_ims(d, "flow"; kinds = ("COMPLEX", "tight", "tight")))
    write(joinpath(dir, "trans.ims"), draw_ims(d, "trans"; newton = true, kinds = ("SIMPLE", "SIMPLE", "SIMPLE", "MODERATE", "COMPLEX", "explicit"), outer = (1.0e-4, 1.0e-2)))
    return "section $(n)x$layers$(layered ? " layered" : "") alh/delr=$(round(alh / delr; sigdigits = 2)) | $scheme"
end

"Let the flow model of `long_row_transport` write its heads and flows."
function write_flow_output(dir)
    change(s -> occursin("OC6", s) ? s : add_option(s, "OC6 flow.oc", "packages"), dir, "flow.nam")
    return write(joinpath(dir, "flow.oc"), "BEGIN options\n  HEAD FILEOUT flow.hds\n  BUDGET FILEOUT flow.cbc\nEND options\nBEGIN period 1\n  SAVE HEAD ALL\n  SAVE BUDGET ALL\nEND period\n")
end

# Two layouts of the T9.10 review next to those of the tests: models of one or two columns between two exchanges, and a chain of four.
function _gx_layout(r, layout::Val, grids, θ, refined)
    n = layout isa Val{:thin} ? 3 : 4
    rows, layers, x0 = reverse(180.0 .+ _gx_edges(r, 3, 180.0)), rand(r, 1:3), 0.0
    models = map(1:n) do m
        inner = 1 < m < n
        x = x0 .+ _gx_edges(r, inner ? rand(r, 1:2) : 3, inner ? 30.0 : 150.0)
        x0 = x[end]
        _gx_geometry(r, grids[m], x, rows, layers, (x, y) -> 30 + 0.004x + 0.003y, θ)
    end
    return models, [(m, m + 1, _gx_connections(models[m], models[m + 1], :right)) for m in 1:(n - 1)]
end

"Flow and transport models with exchanges: `random_transport_exchange` (test/transport_exchange_models.jl) with the options of the T9.10 sweeps."
function exchange_family(dir, d)
    layout = (GX_LAYOUTS..., Val(:thin), Val(:chain))[mod1(d.seed, 8)]
    kinds = (:dis, :disv, :disu)
    grids = chance(d, "mixed", 0.4) ? [pick(d, "grid$n", kinds) for n in 1:4] : fill(pick(d, "grid", kinds), 4)
    flow = pick(d, "flow", (:convertible, :newton, :confined))
    schemes = ("UPSTREAM", "CENTRAL", "TVD", "UTVD")
    exg_scheme, noadv = pick(d, "exg_scheme", (nothing, schemes...)), chance(d, "noadv", 0.1)
    exg_options = pick(d, "exg_options", (String[], ["  DSP_XT3D_OFF"], ["  DSP_XT3D_RHS"]))
    dispersion = pick(d, "dispersion", ((:none,), (:diffusion,), (:xt3d_off,), (:xt3d,), (:xt3d,), (:xt3d_off, :xt3d)))
    sorption, decay = draw_reactions(d)
    ats, nist = chance(d, "ats", 0.25), pick(d, "immobile", (0, 0, 1, 2))
    function model(n, ncells)
        ist = chance(d, "immobile$n", 0.7) ? nist : 0
        reactions = (; seed = d.seed + n, sorption, decay, n = ncells)
        reacts = !(sorption == decay == "") && (ist > 0 || chance(d, "reactions$n", 0.7))
        return (;
            scheme = noadv ? nothing : pick(d, "scheme$n", schemes), dsp = pick(d, "dispersion$n", dispersion), mst = reacts ? reaction_mst(; reactions...) : nothing,
            ist = [immobile_ist(i; reactions..., volfrac = 0.6 / ist, empty = flow !== :newton) for i in 1:ist], advoptions = ats && chance(d, "percel$n", 0.5) ? "  ATS_PERCEL 0.5\n" : "",
        )
    end
    flow_xt3d = flow === :confined && chance(d, "flow_xt3d", 0.35)
    buy = !flow_xt3d && chance(d, "buy", 0.8; from = BUY_SEEDS)
    random_transport_exchange(
        dir; d.seed, layout, grids, flow, exg_scheme, exg_options, ats, model, flow_xt3d, angrot = chance(d, "rotated", 0.5) ? 2pi * unit(d, "angle") : 0.0,
        low = flow === :convertible && :xt3d in dispersion ? 27.0 : 21.0,  # mf6 diverges where cells dry next to an exchange with XT3D
    )
    write(joinpath(dir, "flow.ims"), draw_ims(d, "flow"; newton = flow === :newton || flow_xt3d))
    write(joinpath(dir, "trans.ims"), draw_ims(d, "trans"; newton = true))
    chance(d, "short_steps", 0.5) && shorter_steps(dir)
    flows = filter(f -> isfile(joinpath(dir, "$f.nam")), ["flow$n" for n in 1:9])
    buy && add_buoyancy(dir, d, flows, replace.(flows, "flow" => "trans"), 50.0)
    name = layout isa Val ? string(typeof(layout).parameters[1]) : string(layout)
    return "$name $(join(unique(grids), "+")) $flow$(flow_xt3d ? " flowxt3d" : "")$(ats ? " ats" : "")$(buy ? " buy" : "") | $(noadv ? "noadv" : join(unique(pick(d, "scheme$n", schemes) for n in 1:4), "+")) exg=$(something(exg_scheme, "default")) $(join(dispersion, "+")) $sorption $decay$(nist > 0 ? " IST$nist" : "")"
end

"The families by name. Their standard seeds are in `STANDARD_SEEDS` (standard.jl)."
const FAMILIES = Dict{String, Function}("flow" => flow_model, "transport" => transport_family, "exchanges" => exchange_family, "sections" => section_family)
