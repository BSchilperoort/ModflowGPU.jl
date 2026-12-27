# Random models with GWT-GWT exchanges (T9.10): `random_transport_exchange` writes two or three GWF models and as many GWT models, each
# with its own grid (DIS, DISV or DISU), packages and options, side by side and/or on top of each other, with GWF-GWF and GWT-GWT
# exchanges between all that touch. The parts of the grids are those of `random_transport` (test/dispersion_models.jl).

# A model of the box `x` × `y` (edges in the direction of the columns, and of the rows from the back) below the surface `top(x, y)`.
function _gx_geometry(r, grid, x, y, nl, top, θ)
    nc, nr = length(x) - 1, length(y) - 1
    delr, delc = diff(x), -diff(y)
    thick = 3 .+ 5 .* rand(r, nc, nr, nl)
    z = zeros(nc, nr, nl + 1)
    for j in 1:nc, i in 1:nr
        z[j, i, 1] = top((x[j] + x[j + 1]) / 2, (y[i] + y[i + 1]) / 2)
        z[j, i, 2:end] = z[j, i, 1] .- cumsum(thick[j, i, :])
    end
    idomain = ones(Int, nc, nr, nl)
    for k in 1:nl, i in 1:nr, j in 2:(nc - 1)
        u = rand(r)
        u < 0.06 && (idomain[j, i, k] = 0)
        u > 0.95 && 1 < k < nl && grid !== :disu && (idomain[j, i, k] = -1)
    end
    inside(a, b) = 1 < a <= nc && 1 < b <= nr && grid === :disv
    corner = map(Iterators.product(1:(nc + 1), 1:(nr + 1))) do (a, b)
        px, py = (x[a], y[b]) .+ (inside(a, b) ? 6 .* (rand(r, 2) .- 0.5) : (0.0, 0.0))
        (cos(θ) * px - sin(θ) * py, sin(θ) * px + cos(θ) * py)
    end
    return (; grid, x, y, delr, delc, thick, z, idomain, θ, corner)
end

_gx_cell((; grid, thick), j, i, k) =
    grid === :dis ? "$k $i $j" : grid === :disv ? "$k $((i - 1) * size(thick, 1) + j)" : "$((k - 1) * size(thick, 1) * size(thick, 2) + (i - 1) * size(thick, 1) + j)"

_gx_overlap(a1, a2, b1, b2) = min(max(a1, a2), max(b1, b2)) - max(min(a1, a2), min(b1, b2))

# The EXGDATA rows (cellid1, cellid2, ihc, cl1, cl2, hwva, angldegx, cdist) between `a` and `b`, which lies `side` (:right, :front, :below) of `a`.
function _gx_connections(a, b, side)
    rows = Tuple{String, String, Int, Float64, Float64, Float64, Float64, Float64}[]
    (na, nb) = size(a.thick), size(b.thick)
    θ = rad2deg(a.θ)
    same = na[3] == nb[3]
    for ka in 1:na[3], ia in 1:na[2], ja in 1:na[1], kb in 1:nb[3], ib in 1:nb[2], jb in 1:nb[1]
        a.idomain[ja, ia, ka] == 1 && b.idomain[jb, ib, kb] == 1 || continue
        ox, oy = _gx_overlap(a.x[ja], a.x[ja + 1], b.x[jb], b.x[jb + 1]), _gx_overlap(a.y[ia], a.y[ia + 1], b.y[ib], b.y[ib + 1])
        oz = _gx_overlap(a.z[ja, ia, ka], a.z[ja, ia, ka + 1], b.z[jb, ib, kb], b.z[jb, ib, kb + 1])
        ids = _gx_cell(a, ja, ia, ka), _gx_cell(b, jb, ib, kb)
        if side === :below
            ka == na[3] && kb == 1 && ox > 1 && oy > 1 || continue
            d = a.thick[ja, ia, ka] / 2, b.thick[jb, ib, kb] / 2
            push!(rows, (ids..., 0, d..., ox * oy, 0.0, sum(d)))
            continue
        end
        (same ? ka == kb : oz > 0.05) || continue
        ihc = same ? 1 : 2
        if side === :right
            ja == na[1] && jb == 1 && oy > 1 || continue
            push!(rows, (ids..., ihc, a.delr[ja] / 2, b.delr[jb] / 2, oy, mod(θ, 360), (a.delr[ja] + b.delr[jb]) / 2))
        else
            ia == na[2] && ib == 1 && ox > 1 || continue
            push!(rows, (ids..., ihc, a.delc[ia] / 2, b.delc[ib] / 2, ox, mod(270 + θ, 360), (a.delc[ia] + b.delc[ib]) / 2))
        end
    end
    return rows
end

const GX_LAYOUTS = (:right, :below, :front, :row, :corner, :stack)

# Edges from 0 to `len` in `n` parts, or `edges` with some parts split.
_gx_edges(r, n, len) = (w = 0.5 .+ rand(r, n); [0.0; cumsum(w) ./ sum(w) .* len])
_gx_refine(r, edges) = sort!([edges; [(edges[i] + edges[i + 1]) / 2 for i in 1:(length(edges) - 1) if rand(r) < 0.5]])

# The geometries of the models and the exchanges `(a, b, rows)` of a layout.
function _gx_layout(r, layout, grids, θ, refined)
    x, y = _gx_edges(r, rand(r, 3:5), 200.0), _gx_edges(r, rand(r, 3:4), 180.0)
    other(e) = refined ? _gx_refine(r, e) : e
    down(e) = reverse(e)
    slope(x, y) = 30 + 0.004x + 0.003y + (refined ? 0.0 : 0.4 * sin(x + y))
    nl = rand(r, 1:3)
    nlb = rand(r) < 0.6 ? nl : rand(r, 1:3)
    geo(n, x, y, nl, top = slope) = _gx_geometry(r, grids[n], x, down(y), nl, top, θ)
    # The bottom of a model, for the one below it.
    function bottom(g)
        return function (x, y)
            j, i = clamp(searchsortedlast(g.x, x), 1, length(g.delr)), clamp(searchsortedlast(g.y, y; rev = true), 1, length(g.delc))
            return g.z[j, i, end]
        end
    end
    beside(x) = 200.0 .+ _gx_edges(r, rand(r, 2:4), 150.0)
    a = geo(1, x, 180.0 .+ y, nl)
    if layout === :right
        gs, links = [a, geo(2, beside(x), 180.0 .+ other(y), nlb)], [(1, 2, :right)]
    elseif layout === :front
        gs, links = [a, geo(2, other(x), y, nlb)], [(1, 2, :front)]
    elseif layout === :below
        gs, links = [a, geo(2, other(x), 180.0 .+ other(y), nlb, bottom(a))], [(1, 2, :below)]
    elseif layout === :row
        b = geo(2, beside(x), 180.0 .+ other(y), nlb)
        gs, links = [a, b, geo(3, b.x[end] .+ _gx_edges(r, 3, 120.0), 180.0 .+ y, nl)], [(1, 2, :right), (2, 3, :right)]
    elseif layout === :stack
        b = geo(2, other(x), 180.0 .+ other(y), 1, bottom(a))
        gs, links = [a, b, geo(3, x, 180.0 .+ y, 1, bottom(b))], [(1, 2, :below), (2, 3, :below)]
    else  # three models that touch each other
        yb = [y; 180.0 .+ y[2:end]]
        gs, links = [a, geo(2, beside(x), other(yb), nlb), geo(3, other(x), y, nl)], [(1, 2, :right), (1, 3, :front), (3, 2, :right)]
    end
    return gs, [(p, q, _gx_connections(gs[p], gs[q], side)) for (p, q, side) in links]
end

"""
    random_transport_exchange(dir; seed, layout, grids, flow = :convertible, exg_scheme, exg_options = String[], refined = isodd(seed), ats = false,
                              model = (n, ncells) -> (;)) -> dir

Write the models of `seed`: flow models `flow1`, ... and transport models `trans1`, ... with `grids` (`:dis`, `:disv`, `:disu`) in a
`layout` of `GX_LAYOUTS` (two models beside, below or in front of each other; three in a row, touching each other or on top of each
other), one solution for flow and one for transport. The rows of the exchanges are in random order and some exchanges go from the
second to the first model. `model(n, ncells)` gives the options of transport model `n`: `scheme` (`nothing`: no ADV6), `dsp`
(`:none`, `:diffusion`, `:xt3d_off`, `:xt3d`), `mst` and `ist` (texts of files, as for `random_transport`), `advoptions`. `exg_scheme`
is the ADV_SCHEME of the exchanges (or `nothing`), `exg_options` other lines of their OPTIONS, `angrot` the angle of the grids (rad), `low` the constant
heads of period 2 (cells dry at 21), `dvclose` the OUTER_DVCLOSE of transport; `flow_xt3d`:
the flow models and their exchanges have XT3D (MF6 then uses interface models for the flow too). All flows over the exchanges are observed (`exg<e>.csv`).
"""
function random_transport_exchange(
        dir; seed, layout = :right, grids = (:dis, :dis, :dis), flow = :convertible, exg_scheme = nothing, exg_options = String[], refined = isodd(seed),
        ats = false, angrot = 0.0, low = 21.0, dvclose = 1.0e-9, flow_xt3d = false, model = (n, ncells) -> (;),
    )
    mkpath(dir)
    r = MersenneTwister(seed)
    gs, links = _gx_layout(r, layout, grids, angrot, refined)
    none = "BEGIN options\nEND options\n"
    aux(maxbound) = "BEGIN options\n  AUXILIARY c\nEND options\n" * _rt_block("dimensions", ["  MAXBOUND $maxbound"])
    ims(options = "", dvclose = 1.0e-9) = "BEGIN nonlinear\n  OUTER_DVCLOSE $dvclose\n  OUTER_MAXIMUM 500\n$(options)END nonlinear\nBEGIN linear\n  INNER_MAXIMUM 500\n" *
        "  INNER_DVCLOSE $(dvclose / 10)\n  INNER_RCLOSE $(dvclose / 10)\n  LINEAR_ACCELERATION BICGSTAB\nEND linear\n"
    dbd = "  UNDER_RELAXATION DBD\n  UNDER_RELAXATION_THETA 0.9\n  UNDER_RELAXATION_KAPPA 0.0001\n  UNDER_RELAXATION_GAMMA 0.0\n  UNDER_RELAXATION_MOMENTUM 0.0\n"
    convertible = flow === :confined ? 0 : 1
    nm = length(gs)
    exchanges = ["  GWF6-GWT6 sim$n.gwfgwt flow$n trans$n" for n in 1:nm]
    files = Dict{String, String}(
        "sim.tdis" => (ats ? "BEGIN options\n  ATS6 FILEIN sim.ats\nEND options\n" : none) * _rt_block("dimensions", ["  NPER 3"]) *
            _rt_block("perioddata", ["  10.0 2 1.0", "  300.0 4 1.3", "  400.0 4 1.3"]),
        "flow.ims" => ims(flow === :newton ? dbd : ""), "trans.ims" => ims("", dvclose),
    )
    ats && (files["sim.ats"] = _rt_block("dimensions", ["  MAXATS 1"]) * _rt_block("perioddata", ["  2 40.0 1.0e-3 100.0 1.5 5.0"]))
    for (e, (p, q, rows)) in enumerate(links)
        data = shuffle(r, rows)
        if rand(r) < 0.4  # from the second to the first model
            p, q = q, p
            data = [(c2, c1, ihc, l2, l1, w, ihc == 0 ? 0.0 : mod(angle + 180, 360), d) for (c1, c2, ihc, l1, l2, w, angle, d) in data]
        end
        exg = _rt_block("dimensions", ["  NEXG $(length(data))"]) * _rt_block("exchangedata", ["  " * join(row, " ") for row in data])
        push!(exchanges, "  GWF6-GWF6 flow$e.gwfgwf flow$p flow$q", "  GWT6-GWT6 trans$e.gwtgwt trans$p trans$q")
        files["flow$e.gwfgwf"] = "BEGIN options\n  AUXILIARY ANGLDEGX CDIST\n  SAVE_FLOWS\n$(flow === :newton ? "  NEWTON\n" : "")$(flow_xt3d ? "  XT3D\n" : "")END options\n" * exg
        files["trans$e.gwtgwt"] = _rt_block(
            "options", [
                "  GWFMODELNAME1 flow$p"; "  GWFMODELNAME2 flow$q"; "  AUXILIARY ANGLDEGX CDIST"; "  SAVE_FLOWS"; "  OBS6 FILEIN trans$e.gwtgwt.obs"
                isnothing(exg_scheme) ? String[] : ["  ADV_SCHEME $exg_scheme"]; exg_options
            ],
        ) * exg
        files["trans$e.gwtgwt.obs"] = "BEGIN options\n  DIGITS 14\nEND options\n" * _rt_block("continuous FILEOUT exg$e.csv", ["  f$n FLOW-JA-FACE $n" for n in eachindex(data)])
    end
    for (n, g) in enumerate(gs)
        nc, nr, nl = size(g.thick)
        cell(j, i, k) = _gx_cell(g, j, i, k)
        field(a) = a .* (0.2 .+ rand(r, nc, nr, nl))
        o = merge((; scheme = nothing, dsp = :none, mst = nothing, ist = String[], advoptions = ""), model(n, nc * nr * nl))
        grid = g.grid
        dfile = "  $(uppercase(String(grid)))6 grid$n.$grid"
        active = [(j, i, k) for k in 1:nl for i in 1:nr for j in 1:nc if g.idomain[j, i, k] == 1]
        wells = shuffle(r, active)[1:2]
        recharged = layout in (:below, :stack) && n > 1 ? empty(active) : [(j, i, 1) for i in 1:nr for j in 1:nc if all(==(1), g.idomain[j, i, :])]
        # Constant heads: left in the first model, right in the last, in the lowest layer.
        side = n == 1 ? 1 : n == nm || layout === :corner ? nc : 0
        chd = side == 0 ? empty(active) : [(side, i, nl) for i in 1:nr if g.idomain[side, i, nl] == 1]
        head(j, i, p) = max((29.0, low, 29.0)[p] + (n == 1 ? 1.5 : -1.5) + 0.1 * i, g.z[j, i, nl + 1] + 0.5)
        origin = g.corner[1, end]
        text = _rt_grid(g, grid)
        grid === :dis && (text = replace(text, "BEGIN options\n" => "BEGIN options\n  XORIGIN $(origin[1])\n  YORIGIN $(origin[2])\n  ANGROT $(rad2deg(g.θ))\n"; count = 1))
        files["grid$n.$grid"] = text
        files["sim$n.gwfgwt"] = none
        files["flow$n.nam"] = "BEGIN options\n  SAVE_FLOWS\n$(flow === :newton ? "  NEWTON\n" : "")END options\n" * _rt_block(
            "packages", [
                dfile; "  NPF6 flow$n.npf"; "  IC6 flow$n.ic"; "  STO6 flow$n.sto"; isempty(chd) ? String[] : ["  CHD6 flow$n.chd chd-1"]; "  WEL6 flow$n.wel wel-1"
                isempty(recharged) ? String[] : ["  RCH6 flow$n.rch rch-1"]; "  OC6 flow$n.oc"
            ],
        )
        files["flow$n.npf"] = "BEGIN options\n  SAVE_SPECIFIC_DISCHARGE\n  SAVE_SATURATION\n$(flow_xt3d ? "  XT3D\n" : "")END options\nBEGIN griddata\n  icelltype\n    CONSTANT $convertible\n" *
            _rt_array("k", 2 .* exp.(1.2 .* randn(r, nc, nr, nl))) * _rt_array("k33", field(0.5)) * "END griddata\n"
        files["flow$n.ic"] = "BEGIN griddata\n  strt\n    CONSTANT 29.0\nEND griddata\n"
        files["flow$n.sto"] = none * "BEGIN griddata\n  iconvert\n    CONSTANT $convertible\n  ss\n    CONSTANT 1.0e-4\n  sy\n    CONSTANT 0.1\nEND griddata\n" *
            "BEGIN period 1\n  STEADY-STATE\nEND period\nBEGIN period 2\n  TRANSIENT\nEND period\n"
        isempty(chd) || (files["flow$n.chd"] = aux(length(chd)) * join(_rt_block("period $p", ["  $(cell(c...)) $(head(c[1], c[2], p)) $(5.0 + c[2])" for c in chd]) for p in 1:3))
        files["flow$n.wel"] = aux(2) * _rt_block("period 1", ["  $(cell(wells[1]...)) 6.0 50.0", "  $(cell(wells[2]...)) -4.0 0.0"]) * _rt_block("period 3", ["  $(cell(wells[1]...)) 12.0 80.0"])
        isempty(recharged) || (files["flow$n.rch"] = aux(length(recharged)) * _rt_block("period 1", ["  $(cell(c...)) $(1.0e-4 + 1.0e-3 * rand(r)) $(Float64(c[1]))" for c in recharged]))
        files["flow$n.oc"] = "BEGIN options\n  HEAD FILEOUT flow$n.hds\n  BUDGET FILEOUT flow$n.cbc\nEND options\nBEGIN period 1\n  SAVE HEAD ALL\n  SAVE BUDGET ALL\nEND period\n"
        files["trans$n.nam"] = "BEGIN options\n  SAVE_FLOWS\nEND options\n" * _rt_block(
            "packages", [
                dfile; "  IC6 trans$n.ic"; "  FMI6 trans$n.fmi"; "  MST6 trans$n.mst"; ["  IST6 trans$n.ist$i ist-$i" for i in eachindex(o.ist)]
                isnothing(o.scheme) ? String[] : ["  ADV6 trans$n.adv"]; o.dsp === :none ? String[] : ["  DSP6 trans$n.dsp"]
                "  SSM6 trans$n.ssm"; "  CNC6 trans$n.cnc cnc-1"; "  OC6 trans$n.oc"; "  OBS6 trans$n.obs"
            ],
        )
        files["trans$n.ic"] = "BEGIN griddata\n" * _rt_array("strt", field(10.0)) * "END griddata\n"
        files["trans$n.fmi"] = "BEGIN options\n  SAVE_FLOWS\n  FLOW_IMBALANCE_CORRECTION\nEND options\n"
        files["trans$n.mst"] = something(o.mst, none * "BEGIN griddata\n" * _rt_array("porosity", 0.1 .+ field(0.25)) * "END griddata\n")
        files["trans$n.adv"] = "BEGIN options\n  SCHEME $(o.scheme)\n$(o.advoptions)END options\n"
        coefficients = o.dsp === :diffusion ? ("diffc" => 1.0e-2,) : ("diffc" => 1.0e-2, "alh" => 20.0, "alv" => 3.0, "ath1" => 2.0, "ath2" => 0.7, "atv" => 0.05)
        files["trans$n.dsp"] = "BEGIN options\n$(o.dsp === :xt3d ? "" : "  XT3D_OFF\n")END options\nBEGIN griddata\n" * join(_rt_array(name, field(v)) for (name, v) in coefficients) * "END griddata\n"
        sources = [isempty(chd) ? String[] : ["chd-1"]; "wel-1"; isempty(recharged) ? String[] : ["rch-1"]]
        files["trans$n.ssm"] = none * _rt_block("sources", ["  $p AUX c" for p in sources])
        files["trans$n.cnc"] = none * _rt_block("dimensions", ["  MAXBOUND 1"]) * _rt_block("period 1", ["  $(cell(active[end]...)) 100.0"]) * _rt_block("period 3", ["  $(cell(active[end - 1]...)) 60.0"])
        files["trans$n.oc"] = "BEGIN options\n  CONCENTRATION FILEOUT trans$n.ucn\n  BUDGET FILEOUT trans$n.cbc\nEND options\n" *
            "BEGIN period 1\n  SAVE CONCENTRATION ALL\n  SAVE BUDGET ALL\n  PRINT BUDGET ALL\nEND period\n"
        files["trans$n.obs"] = "BEGIN options\n  DIGITS 14\nEND options\n" * _rt_block("continuous FILEOUT trans$n.obs.csv", ["  c CONCENTRATION $(cell(wells[1]...))"])
        foreach(((i, t),) -> files["trans$n.ist$i"] = replace(t, "trans." => "trans$n."), enumerate(o.ist))
        files["trans$n.mst"] = replace(files["trans$n.mst"], "FILEOUT trans." => "FILEOUT trans$n.")
    end
    files["mfsim.nam"] = none * "BEGIN timing\n  TDIS6 sim.tdis\nEND timing\n" *
        _rt_block("models", [["  GWF6 flow$n.nam flow$n" for n in 1:nm]; ["  GWT6 trans$n.nam trans$n" for n in 1:nm]]) * _rt_block("exchanges", exchanges) *
        "BEGIN solutiongroup 1\n  IMS6 flow.ims $(join(("flow$n" for n in 1:nm), " "))\n  IMS6 trans.ims $(join(("trans$n" for n in 1:nm), " "))\nEND solutiongroup 1\n"
    return write_files(dir, files)
end
