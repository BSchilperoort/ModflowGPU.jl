# Random models with dispersion (T9.5) on DIS, DISV and DISU grids: `random_transport` writes a GWF model and
# a GWT model with DSP6 for a seed. What they have that the autotests have not: dispersivities, conductivities and porosities
# that differ in every cell, a grid that is not along the axes (DISV and DISU), layers of uneven thickness,
# excluded and pass-through cells, staggered connections (DISU), cells that dry, and flows that change in every step.
using Random: MersenneTwister, shuffle

const _RT_NCOL, _RT_NROW, _RT_NLAY = 6, 5, 3

# A row per line, as mf6 reads the arrays of a structured grid.
_rt_array(name, v) = "  $name\n    INTERNAL\n" * join((join(p, " ") for p in Iterators.partition(vec(v), v isa AbstractVector ? _RT_NCOL : size(v, 1))), "\n") * "\n"
_rt_block(name, rows) = "BEGIN $name\n" * join(rows, "\n") * "\nEND $(first(split(name)))\n"

# The cells of the grid: sizes, elevations, IDOMAIN and the corners of the columns.
function _rt_geometry(r, grid)
    nc, nr, nl = _RT_NCOL, _RT_NROW, _RT_NLAY
    delr, delc = 20 .+ 60 .* rand(r, nc), 20 .+ 60 .* rand(r, nr)
    thick = 3 .+ 6 .* rand(r, nc, nr, nl)
    z = cat(30 .+ 3 .* rand(r, nc, nr, 1), thick; dims = 3)
    z = cat(z[:, :, 1:1], (z[:, :, 1:1] .- sum(thick[:, :, 1:k]; dims = 3) for k in 1:nl)...; dims = 3)
    idomain = ones(Int, nc, nr, nl)
    for k in 1:nl, i in 1:nr, j in 2:(nc - 1)
        x = rand(r)
        x < 0.08 && (idomain[j, i, k] = 0)
        x > 0.95 && k == 2 && grid !== :disu && (idomain[j, i, k] = -1)
    end
    θ, shift = grid === :dis ? 0.0 : 2pi * rand(r), grid === :disv ? 8.0 : 0.0
    x, y = [0.0; cumsum(delr)], sum(delc) .- [0.0; cumsum(delc)]
    # DISV: quadrangles, not rectangles.
    dx, dy = (shift .* (rand(r, nc + 1, nr + 1) .- 0.5) for _ in 1:2)
    corner = map(Iterators.product(1:(nc + 1), 1:(nr + 1))) do (a, b)
        px, py = x[a] + dx[a, b], y[b] + dy[a, b]
        (cos(θ) * px - sin(θ) * py, sin(θ) * px + cos(θ) * py)
    end
    return (; delr, delc, thick, z, idomain, θ, corner)
end

# VERTICES and CELL2D of `layers` layers.
function _rt_cell2d(g, layers)
    nc, nr = size(g.thick)[1:2]
    v(a, b) = (b - 1) * (nc + 1) + a
    vertices = ["  $(v(a, b)) $(join(g.corner[a, b], " "))" for b in 1:(nr + 1) for a in 1:(nc + 1)]
    cells = map(Iterators.product(1:nc, 1:nr, 1:layers)) do (j, i, k)
        ab = ((j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1))
        x, y = (sum(p -> g.corner[p...][d], ab) / 4 for d in 1:2)
        "  $((k - 1) * nr * nc + (i - 1) * nc + j) $x $y 4 $(join((v(p...) for p in ab), " "))"
    end
    return _rt_block("vertices", vertices) * _rt_block("cell2d", vec(cells))
end

# The connections of the DISU grid: every pair of cells of neighbouring columns that touch is staggered (IHC 2).
function _rt_connections(g)
    nc, nr, nl = size(g.thick)
    node(j, i, k) = (k - 1) * nr * nc + (i - 1) * nc + j
    deg(a) = mod(a + rad2deg(g.θ), 360)
    rows = map(Iterators.product(1:nc, 1:nr, 1:nl)) do (j, i, k)
        area, half = g.delr[j] * g.delc[i], 0.5 * g.thick[j, i, k]
        row = [(node(j, i, kk), 0, half, area, 0.0) for kk in (k - 1, k + 1) if 1 <= kk <= nl]
        for (dj, di, angle) in ((1, 0, 0.0), (-1, 0, 180.0), (0, 1, 270.0), (0, -1, 90.0)), kk in 1:nl
            jj, ii = j + dj, i + di
            1 <= jj <= nc && 1 <= ii <= nr || continue
            min(g.z[j, i, k], g.z[jj, ii, kk]) - max(g.z[j, i, k + 1], g.z[jj, ii, kk + 1]) > 0.05 || continue
            len, width = dj == 0 ? (g.delc[i], g.delr[j]) : (g.delr[j], g.delc[i])
            push!(row, (node(jj, ii, kk), 2, 0.5 * len, width, deg(angle)))
        end
        [(node(j, i, k), 1, 0.0, 0.0, 0.0); sort!(row)]
    end
    return vec(rows)
end

function _rt_grid(g, grid)
    nc, nr, nl = size(g.thick)
    top, botm, idomain = g.z[:, :, 1], g.z[:, :, 2:end], _rt_array("idomain", g.idomain)
    options = "BEGIN options\nEND options\n"
    nvert = "  NVERT $((nr + 1) * (nc + 1))"
    grid === :dis && return options * _rt_block("dimensions", ["  NLAY $nl", "  NROW $nr", "  NCOL $nc"]) *
        _rt_block("griddata", [_rt_array("delr", g.delr) * _rt_array("delc", g.delc) * _rt_array("top", top) * _rt_array("botm", botm) * idomain])
    grid === :disv && return options * _rt_block("dimensions", ["  NLAY $nl", "  NCPL $(nr * nc)", nvert]) *
        _rt_block("griddata", [_rt_array("top", top) * _rt_array("botm", botm) * idomain]) * _rt_cell2d(g, 1)
    con = _rt_connections(g)
    entries = reduce(vcat, con)
    names = ("ja", "ihc", "cl12", "hwva", "angldegx")
    return options * _rt_block("dimensions", ["  NODES $(nl * nr * nc)", "  NJA $(length(entries))", nvert]) *
        _rt_block("griddata", [_rt_array("top", g.z[:, :, 1:nl]) * _rt_array("bot", botm) * _rt_array("area", repeat(g.delr .* g.delc', 1, 1, nl)) * idomain]) *
        _rt_block("connectiondata", [_rt_array("iac", length.(con)) * join((_rt_array(name, getindex.(entries, d)) for (d, name) in enumerate(names)))]) *
        _rt_cell2d(g, nl)
end

"""
    random_transport(dir; seed, grid, flow = :convertible, scheme = "UPSTREAM", dsp = nothing, mst = nothing, ist = String[], xt3d = "XT3D_OFF", strips = false) -> dir

Write the model of `seed` on a `grid` (`:dis`, `:disv`, `:disu`) of 3 layers of 30 cells: a flow model `flow` (`flow`:
`:confined`, `:convertible` or `:newton`) with constant heads that fall by 9 m and rise again, wells and recharge, and
a transport model `trans` with ADV `scheme` (or `nothing`), DSP6 (`dsp`: the text of its file; default: random coefficients with
the option `xt3d`, which is empty for MF6's default XT3D), MST6 (`mst`: the text of its file; default: a random porosity), an IST6 package per text of `ist` (T9.9; `immobile_ist`), sources, a constant concentration that moves, and observations. `strips`:
only winding strips of one cell wide are active.
"""
function random_transport(dir; seed, grid, flow = :convertible, scheme = "UPSTREAM", dsp = nothing, mst = nothing, ist = String[], xt3d = "XT3D_OFF", strips = false)
    mkpath(dir)
    r = MersenneTwister(seed)
    nc, nr, nl = _RT_NCOL, _RT_NROW, _RT_NLAY
    g = _rt_geometry(r, grid)
    strips && (g.idomain .= [j in (1, nc) || isodd(i) || j == (i % 4 == 2 ? nc - 1 : 2) for j in 1:nc, i in 1:nr, k in 1:nl])
    cell(j, i, k) = grid === :dis ? "$k $i $j" : grid === :disv ? "$k $((i - 1) * nc + j)" : "$((k - 1) * nr * nc + (i - 1) * nc + j)"
    active = [(j, i, k) for k in 1:nl for i in 1:nr for j in 2:(nc - 1) if g.idomain[j, i, k] == 1]
    field(a) = a .* (0.2 .+ rand(r, nc, nr, nl))
    none = "BEGIN options\nEND options\n"
    aux(maxbound) = "BEGIN options\n  AUXILIARY c\nEND options\n" * _rt_block("dimensions", ["  MAXBOUND $maxbound"])
    head(j, i, p) = max((31.0, 22.0, 31.0)[p] + (j == 1 ? 1.5 : -1.0) + 0.1 * i, g.z[j, i, nl + 1] + 0.5)
    recharged = [(j, i, 1) for i in 1:nr for j in 2:(nc - 1) if all(==(1), g.idomain[j, i, :])]
    well = active[rand(r, eachindex(active))]
    k = 2 .* exp.(1.5 .* randn(r, nc, nr, nl))
    dfile = "  $(uppercase(String(grid)))6 grid.$grid"
    ims(options = "") = "BEGIN nonlinear\n  OUTER_DVCLOSE 1.0e-9\n  OUTER_MAXIMUM 500\n$(options)END nonlinear\nBEGIN linear\n  INNER_MAXIMUM 500\n" *
        "  INNER_DVCLOSE 1.0e-10\n  INNER_RCLOSE 1.0e-10\n  LINEAR_ACCELERATION BICGSTAB\nEND linear\n"
    dbd = "  UNDER_RELAXATION DBD\n  UNDER_RELAXATION_THETA 0.9\n  UNDER_RELAXATION_KAPPA 0.0001\n  UNDER_RELAXATION_GAMMA 0.0\n  UNDER_RELAXATION_MOMENTUM 0.0\n"
    # A connection of two active cells for the FLOW-JA-FACE observations.
    a = first((j, i, k) for (j, i, k) in shuffle(r, active) if j + 1 < nc && g.idomain[j + 1, i, k] == 1)
    b = a .+ (1, 0, 0)
    convertible = flow === :confined ? 0 : 1
    files = Dict(
        "grid.$grid" => _rt_grid(g, grid),
        "mfsim.nam" => none * "BEGIN timing\n  TDIS6 sim.tdis\nEND timing\nBEGIN models\n  GWF6 flow.nam flow\n  GWT6 trans.nam trans\nEND models\n" *
            "BEGIN exchanges\n  GWF6-GWT6 sim.gwfgwt flow trans\nEND exchanges\nBEGIN solutiongroup 1\n  IMS6 flow.ims flow\n  IMS6 trans.ims trans\nEND solutiongroup 1\n",
        "sim.tdis" => none * _rt_block("dimensions", ["  NPER 3"]) * _rt_block("perioddata", ["  10.0 2 1.0", "  300.0 5 1.3", "  400.0 5 1.3"]),
        "sim.gwfgwt" => none,
        "flow.ims" => ims(flow === :newton ? dbd : ""), "trans.ims" => ims(),
        "flow.nam" => "BEGIN options\n  SAVE_FLOWS\n$(flow === :newton ? "  NEWTON\n" : "")END options\n" * _rt_block(
            "packages", [dfile, "  NPF6 flow.npf", "  IC6 flow.ic", "  STO6 flow.sto", "  CHD6 flow.chd chd-1", "  WEL6 flow.wel wel-1", "  RCH6 flow.rch rch-1", "  OC6 flow.oc"],
        ),
        "flow.npf" => "BEGIN options\n  SAVE_SPECIFIC_DISCHARGE\n  SAVE_SATURATION\nEND options\nBEGIN griddata\n  icelltype\n    CONSTANT $convertible\n" *
            _rt_array("k", k) * _rt_array("k33", 0.1 .* k) * "END griddata\n",
        "flow.ic" => "BEGIN griddata\n  strt\n    CONSTANT 31.0\nEND griddata\n",
        "flow.sto" => none * "BEGIN griddata\n  iconvert\n    CONSTANT $convertible\n  ss\n    CONSTANT 1.0e-4\n  sy\n    CONSTANT 0.1\nEND griddata\n" *
            "BEGIN period 1\n  STEADY-STATE\nEND period\nBEGIN period 2\n  TRANSIENT\nEND period\n",
        "flow.chd" => aux(2nr) * join(_rt_block("period $p", ["  $(cell(j, i, nl)) $(head(j, i, p)) $(j == 1 ? 5.0 + i : 0.5)" for i in 1:nr for j in (1, nc)]) for p in 1:3),
        "flow.wel" => aux(2) * _rt_block("period 1", ["  $(cell(well...)) 8.0 50.0", "  $(cell(active[end]...)) -5.0 0.0"]) * _rt_block("period 3", ["  $(cell(well...)) 20.0 80.0"]),
        "flow.rch" => aux(length(recharged)) * _rt_block("period 1", ["  $(cell(c...)) $(1.0e-4 + 1.0e-3 * rand(r)) $(Float64(c[1]))" for c in recharged]),
        "flow.oc" => "BEGIN options\n  HEAD FILEOUT flow.hds\n  BUDGET FILEOUT flow.cbc\nEND options\nBEGIN period 1\n  SAVE HEAD ALL\n  SAVE BUDGET ALL\nEND period\n",
        "trans.nam" => "BEGIN options\n  SAVE_FLOWS\nEND options\n" * _rt_block(
            "packages", [
                dfile; "  IC6 trans.ic"; "  FMI6 trans.fmi"; "  MST6 trans.mst"; ["  IST6 trans.ist$i ist-$i" for i in eachindex(ist)]; isnothing(scheme) ? String[] : ["  ADV6 trans.adv"];
                "  DSP6 trans.dsp"; "  SSM6 trans.ssm"; "  CNC6 trans.cnc cnc-1"; "  OC6 trans.oc"; "  OBS6 trans.obs"
            ],
        ),
        "trans.ic" => "BEGIN griddata\n" * _rt_array("strt", field(10.0)) * "END griddata\n",
        "trans.fmi" => "BEGIN options\n  SAVE_FLOWS\n  FLOW_IMBALANCE_CORRECTION\nEND options\n",
        "trans.mst" => something(mst, none * "BEGIN griddata\n" * _rt_array("porosity", 0.1 .+ field(0.25)) * "END griddata\n"),
        "trans.adv" => "BEGIN options\n  SCHEME $scheme\nEND options\n",
        "trans.dsp" => something(
            dsp, "BEGIN options\n  $xt3d\nEND options\nBEGIN griddata\n" *
                join(_rt_array(name, field(v)) for (name, v) in ("diffc" => 1.0e-2, "alh" => 20.0, "alv" => 3.0, "ath1" => 2.0, "ath2" => 0.7, "atv" => 0.05)) * "END griddata\n",
        ),
        "trans.ssm" => none * _rt_block("sources", ["  $p AUX c" for p in ("chd-1", "wel-1", "rch-1")]),
        "trans.cnc" => none * _rt_block("dimensions", ["  MAXBOUND 1"]) * _rt_block("period 1", ["  $(cell(active[end - 3]...)) 100.0"]) *
            _rt_block("period 3", ["  $(cell(active[end - 4]...)) 60.0"]),
        "trans.oc" => "BEGIN options\n  CONCENTRATION FILEOUT trans.ucn\n  BUDGET FILEOUT trans.cbc\nEND options\n" *
            "BEGIN period 1\n  SAVE CONCENTRATION ALL\n  SAVE BUDGET ALL\n  PRINT BUDGET ALL\nEND period\n",
        "trans.obs" => "BEGIN options\n  DIGITS 14\nEND options\nBEGIN continuous FILEOUT trans.obs.csv\n  c CONCENTRATION $(cell(well...))\n" *
            "  ab FLOW-JA-FACE $(cell(a...)) $(cell(b...))\n  ba FLOW-JA-FACE $(cell(b...)) $(cell(a...))\nEND continuous\n",
    )
    foreach(((i, t),) -> files["trans.ist$i"] = t, enumerate(ist))
    return write_files(dir, files)
end

"""
    age_transport(dir; porosity, keywords...) -> dir

T9.8: the cross section of `long_row_transport` with groundwater age as the concentration (days): zero-order decay of -1 in every cell, all
water enters with age 0, no dispersion, UPSTREAM, and 20 time steps to a steady state.
"""
function age_transport(dir; porosity, kw...)
    long_row_transport(dir; kw...)
    _edit(s -> replace(s, "4.0e5 2 1.0" => "2.0e4 20 1.2"), joinpath(dir, "sim.tdis"))
    _edit(s -> _drop_lines(s, r"^  (CNC6|DSP6)"), joinpath(dir, "trans.nam"))
    _edit(s -> replace(s, "CENTRAL" => "UPSTREAM"), joinpath(dir, "trans.adv"))
    write(joinpath(dir, "trans.ssm"), "BEGIN options\nEND options\nBEGIN sources\nEND sources\n")
    write(
        joinpath(dir, "trans.mst"),
        "BEGIN options\n  ZERO_ORDER_DECAY\nEND options\nBEGIN griddata\n  porosity\n    CONSTANT $porosity\n  decay\n    CONSTANT -1.0\nEND griddata\n",
    )
    return dir
end

"""
    reaction_mst(; seed, sorption = "", decay = "", factor = 1.0, n = 90) -> String

T9.8: the text of an MST6 file for `n` cells with random parameters: `sorption` (`LINEAR`, `FREUNDLICH`, `LANGMUIR` or none), `decay` (`FIRST_ORDER_DECAY`,
`ZERO_ORDER_DECAY` or none), SAVE_FLOWS and SORBATE. The zero-order rates (times `factor`) take all mass from many cells and are production in
others; some cells have no sorption (DISTCOEF 0; not with FREUNDLICH, for which mf6 then stops with a floating-point exception). With
FREUNDLICH some exponents are above 1.
"""
function reaction_mst(; seed, sorption = "", decay = "", factor = 1.0, n = _RT_NCOL * _RT_NROW * _RT_NLAY)
    r = MersenneTwister(seed)
    field(lo, hi) = lo .+ (hi - lo) .* rand(r, n)
    zero_order = decay == "ZERO_ORDER_DECAY"
    rate(scale) = zero_order ? scale .* factor .* (rand(r, n) .- 0.3) : 0.02 .* scale .* factor .* rand(r, n)
    lines = ["  SAVE_FLOWS"]
    isempty(decay) || push!(lines, "  $decay")
    isempty(sorption) || append!(lines, ["  SORPTION $sorption", "  SORBATE FILEOUT trans.csrb"])
    arrays = _rt_array("porosity", field(0.1, 0.35))
    isempty(decay) || (arrays *= _rt_array("decay", rate(0.3)))
    if !isempty(sorption)
        kd = field(0.02, 0.4)
        sp2 = sorption == "FREUNDLICH" ? field(0.4, 0.95) : field(0.5, 5.0)
        sorption == "FREUNDLICH" && (sp2[1:9:n] .+= 1.2)
        sorption == "FREUNDLICH" || (kd[5:18:n] .= 0.0)
        arrays *= _rt_array("bulk_density", field(1.3, 1.9)) * _rt_array("distcoef", kd) * _rt_array("sp2", sp2)
        isempty(decay) || (arrays *= _rt_array("decay_sorbed", rate(0.05)))
    end
    return _rt_block("options", lines) * "BEGIN griddata\n" * arrays * "END griddata\n"
end

"""
    immobile_ist(i = 1; seed, sorption = "", decay = "", factor = 1.0, volfrac = 0.4, n = 90, empty = true) -> String

T9.9: the text of IST6 file number `i` for `n` cells with random parameters, options as for `reaction_mst`, all output files (`trans.ist<i>.*`) and at most `volfrac` of
the volume. Some cells have no exchange (ZETAIM 0), some with `empty` no immobile domain (VOLFRAC 0) but exchange (mf6 stops with 0/0 where such a cell is dry in a NEWTON model), some start without mass.
"""
function immobile_ist(i = 1; seed, sorption = "", decay = "", factor = 1.0, volfrac = 0.4, zeta = 1.0, empty = true, n = _RT_NCOL * _RT_NROW * _RT_NLAY)
    r = MersenneTwister(1000 * i + seed)
    field(lo, hi) = lo .+ (hi - lo) .* rand(r, n)
    some(v, x, first, step) = (v[first:step:n] .= x; v)
    zero_order = decay == "ZERO_ORDER_DECAY"
    rate(scale) = zero_order ? scale .* factor .* (rand(r, n) .- 0.3) : 0.02 .* scale .* factor .* rand(r, n)
    lines = ["  SAVE_FLOWS", "  CIM FILEOUT trans.ist$i.ucn", "  BUDGET FILEOUT trans.ist$i.bud", "  BUDGETCSV FILEOUT trans.ist$i.csv"]
    isempty(decay) || push!(lines, "  $decay")
    isempty(sorption) || append!(lines, ["  SORPTION $sorption", "  SORBATE FILEOUT trans.ist$i.csrb"])
    arrays = _rt_array("porosity", field(0.1, 0.5)) * _rt_array("volfrac", some(field(0.1 * volfrac, volfrac), empty ? 0.0 : 0.1 * volfrac, 4, 23)) *
        _rt_array("zetaim", some(zeta .* 10.0 .^ field(-4.0, -0.5), 0.0, 9, 23)) * _rt_array("cim", some(field(0.0, 12.0), 0.0, 2, 7))
    isempty(decay) || (arrays *= _rt_array("decay", rate(0.3)))
    if !isempty(sorption)
        kd = field(0.02, 0.4)
        sp2 = sorption == "FREUNDLICH" ? field(0.4, 0.95) : field(0.5, 5.0)
        sorption == "FREUNDLICH" && (sp2[1:9:n] .+= 1.2)
        sorption == "FREUNDLICH" || (kd[5:18:n] .= 0.0)
        arrays *= _rt_array("bulk_density", field(1.3, 1.9)) * _rt_array("distcoef", kd) * _rt_array("sp2", sp2)
    end
    isempty(decay) || (arrays *= _rt_array("decay_sorbed", rate(0.05)))  # mf6 wants it without sorption too
    return _rt_block("options", lines) * "BEGIN griddata\n" * arrays * "END griddata\n"
end

"""
    long_row_transport(dir; n = 1000, layers = 1, flow_limits = (100, 5000), delr = 10.0) -> dir

T9.18: a row of `n` cells (T9.20: a cross section of `layers` layers, 1 m thick in all) with nearly steady advection (CENTRAL) and dispersion, recharge of varying
concentration and ordinary limits for the solver: OUTER_MAXIMUM 10 and INNER_MAXIMUM 50 for transport, `flow_limits` for flow. The packages are those of `random_transport`.
"""
function long_row_transport(dir; n = 1000, layers = 1, flow_limits = (100, 5000), delr = 10.0)
    mkpath(dir)
    none = "BEGIN options\nEND options\n"
    aux(maxbound) = "BEGIN options\n  AUXILIARY c\nEND options\n" * _rt_block("dimensions", ["  MAXBOUND $maxbound"])
    ims(outer, inner, tol) = "BEGIN nonlinear\n  OUTER_DVCLOSE $(10 * tol)\n  OUTER_MAXIMUM $outer\nEND nonlinear\nBEGIN linear\n  INNER_MAXIMUM $inner\n" *
        "  INNER_DVCLOSE $tol\n  INNER_RCLOSE $tol\n  LINEAR_ACCELERATION BICGSTAB\nEND linear\n"
    constant(names...) = "BEGIN griddata\n" * join("  $name\n    CONSTANT $v\n" for (name, v) in names) * "END griddata\n"
    files = Dict(
        "grid.dis" => none * _rt_block("dimensions", ["  NLAY $layers", "  NROW 1", "  NCOL $n"]) *
            replace(constant("delr" => delr, "delc" => 1.0, "top" => 1.0), "END griddata\n" => "  botm LAYERED\n" * join("    CONSTANT $(1 - k / layers)\n" for k in 1:layers) * "END griddata\n"),
        "mfsim.nam" => none * "BEGIN timing\n  TDIS6 sim.tdis\nEND timing\nBEGIN models\n  GWF6 flow.nam flow\n  GWT6 trans.nam trans\nEND models\n" *
            "BEGIN exchanges\n  GWF6-GWT6 sim.gwfgwt flow trans\nEND exchanges\nBEGIN solutiongroup 1\n  IMS6 flow.ims flow\n  IMS6 trans.ims trans\nEND solutiongroup 1\n",
        "sim.tdis" => none * _rt_block("dimensions", ["  NPER 1"]) * _rt_block("perioddata", ["  4.0e5 2 1.0"]),
        "sim.gwfgwt" => none,
        "flow.ims" => ims(flow_limits..., 1.0e-9), "trans.ims" => ims(10, 50, 1.0e-7),
        "flow.nam" => "BEGIN options\n  SAVE_FLOWS\nEND options\n" * _rt_block(
            "packages", ["  DIS6 grid.dis", "  NPF6 flow.npf", "  IC6 flow.ic", "  STO6 flow.sto", "  CHD6 flow.chd chd-1", "  WEL6 flow.wel wel-1", "  RCH6 flow.rch rch-1"],
        ),
        "flow.npf" => "BEGIN options\n  SAVE_SPECIFIC_DISCHARGE\nEND options\n" * constant("icelltype" => 0, "k" => 10.0),
        "flow.ic" => constant("strt" => 10.0),
        "flow.sto" => none * constant("iconvert" => 0, "ss" => 1.0e-5, "sy" => 0.1) * "BEGIN period 1\n  STEADY-STATE\nEND period\n",
        "flow.chd" => aux(layers) * _rt_block("period 1", ["  $k 1 $n 10.0 0.0" for k in 1:layers]),
        "flow.wel" => aux(layers) * _rt_block("period 1", ["  $k 1 1 $(0.1 / layers) 1.0" for k in 1:layers]),
        "flow.rch" => aux(n) * _rt_block("period 1", ["  1 1 $j $(0.1 / n) $(1 + sin(j / 7))" for j in 1:n]),
        "trans.nam" => "BEGIN options\n  SAVE_FLOWS\nEND options\n" * _rt_block(
            "packages", ["  DIS6 grid.dis", "  IC6 trans.ic", "  MST6 trans.mst", "  ADV6 trans.adv", "  DSP6 trans.dsp", "  SSM6 trans.ssm", "  CNC6 trans.cnc cnc-1", "  OC6 trans.oc"],
        ),
        "trans.ic" => constant("strt" => 0.0),
        "trans.mst" => none * constant("porosity" => 0.2),
        "trans.adv" => "BEGIN options\n  SCHEME CENTRAL\nEND options\n",
        "trans.dsp" => "BEGIN options\n  XT3D_OFF\nEND options\n" * constant("alh" => 100.0, "ath1" => 10.0),
        "trans.ssm" => none * _rt_block("sources", ["  $p AUX c" for p in ("chd-1", "wel-1", "rch-1")]),
        "trans.cnc" => none * _rt_block("dimensions", ["  MAXBOUND $layers"]) * _rt_block("period 1", ["  $k 1 1 1.0" for k in 1:layers]),
        "trans.oc" => "BEGIN options\n  CONCENTRATION FILEOUT trans.ucn\n  BUDGET FILEOUT trans.cbc\nEND options\n" *
            "BEGIN period 1\n  SAVE CONCENTRATION ALL\n  SAVE BUDGET ALL\n  PRINT BUDGET ALL\nEND period\n",
    )
    return write_files(dir, files)
end

"""
    reversed_row_transport(dir; n = 40, xt3d = "", alh = 5.0) -> dir

T9.6: the row of `long_row_transport` as a DISU grid numbered from right to left, so that ANGLDEGX is 180 from every cell to the next: in every cell
the y-component of the specific discharge is one rounding error divided by another, in MODFLOW 6 too.
"""
function reversed_row_transport(dir; n = 40, xt3d = "", alh = 5.0)
    long_row_transport(dir; n)
    file(f) = joinpath(dir, f)
    _edit(s -> replace(s, "XT3D_OFF" => xt3d, "CONSTANT 100.0" => "CONSTANT $alh", "CONSTANT 10.0" => "CONSTANT $(0.1 * alh)"), file("trans.dsp"))
    rows = [[(i, 1, 0.0, 0.0, 0.0); i > 1 ? [(i - 1, 1, 5.0, 1.0, 0.0)] : []; i < n ? [(i + 1, 1, 5.0, 1.0, 180.0)] : []] for i in 1:n]
    entries = reduce(vcat, rows)
    x(i) = 10.0 * (n - i)  # the left side of cell i
    constants = join("  $name\n    CONSTANT $v\n" for (name, v) in ("top" => 1.0, "bot" => 0.0, "area" => 10.0))
    write(
        file("grid.disu"), "BEGIN options\nEND options\n" * _rt_block("dimensions", ["  NODES $n", "  NJA $(length(entries))", "  NVERT $(2n + 2)"]) *
            "BEGIN griddata\n$(constants)END griddata\n" *
            _rt_block("connectiondata", [_rt_array("iac", length.(rows)) * join(_rt_array(name, getindex.(entries, d)) for (d, name) in enumerate(("ja", "ihc", "cl12", "hwva", "angldegx")))]) *
            _rt_block("vertices", ["  $(2i - k) $(x(i - 1)) $k" for i in 1:(n + 1) for k in 1:-1:0]) *
            _rt_block("cell2d", ["  $i $(x(i) + 5.0) 0.5 4 $(2i + 1) $(2i - 1) $(2i) $(2i + 2)" for i in 1:n]),
    )
    foreach(f -> _edit(s -> replace(s, "DIS6 grid.dis" => "DISU6 grid.disu"), file(f)), ("flow.nam", "trans.nam"))
    renumber(t) = "  $(n + 1 - parse(Int, last(split(t)))) "
    foreach(f -> _edit(s -> replace(s, r"^ +1 1 \d+ "m => renumber), file(f)), ("flow.chd", "flow.wel", "flow.rch", "trans.cnc"))
    # What FMI6 needs, and closures as tight as those of `random_transport`.
    _edit(s -> replace(s, "SAVE_SPECIFIC_DISCHARGE" => "SAVE_SPECIFIC_DISCHARGE\n  SAVE_SATURATION"), file("flow.npf"))
    _edit(s -> replace(s, "  STO6 flow.sto" => "  STO6 flow.sto\n  OC6 flow.oc"), file("flow.nam"))
    write(file("flow.oc"), "BEGIN options\n  HEAD FILEOUT flow.hds\n  BUDGET FILEOUT flow.cbc\nEND options\nBEGIN period 1\n  SAVE HEAD ALL\n  SAVE BUDGET ALL\nEND period\n")
    _edit(s -> replace(s, "  IC6 trans.ic" => "  IC6 trans.ic\n  FMI6 trans.fmi"), file("trans.nam"))
    write(file("trans.fmi"), "BEGIN options\nEND options\n")
    _edit(s -> replace(s, "OUTER_DVCLOSE 1.0e-6" => "OUTER_DVCLOSE 1.0e-9", "1.0e-7" => "1.0e-10", "INNER_MAXIMUM 50" => "INNER_MAXIMUM 500", "OUTER_MAXIMUM 10" => "OUTER_MAXIMUM 100"), file("trans.ims"))
    return dir
end
