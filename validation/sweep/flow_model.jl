# The large random models of the sweep: a flow model of 200 to 7000 cells and, for the transport family, a transport model on it.
# The kinds are those of the sweeps of T9.20 to T9.23. The grids are written by `_rt_grid` (test/dispersion_models.jl).

const FLOW_SHAPES = (:plan, :plan, :section, :strip, :box, :disv, :disu)

"The size (columns, rows, layers) of a model of `shape`."
function flow_size(d, shape)
    n(name, a, b) = a + floor(Int, (b - a + 1) * unit(d, name))
    shape === :plan && return n("ncol", 20, 70), n("nrow", 20, 70), 1
    shape === :section && return n("ncol", 40, 200), 1, n("nlay", 4, 16)
    shape === :strip && return n("ncol", 60, 300), chance(d, "long_row", 1 / 3) ? 1 : n("nrow", 1, 8), 1
    shape === :box && return n("ncol", 10, 26), n("nrow", 10, 26), n("nlay", 2, 6)
    return n("ncol", 10, 26), n("nrow", 10, 26), n("nlay", 1, 4)
end

# The grid as `_rt_grid` takes it. The layers of DISU are flat: its faces have IHC 1 then (the staggered ones are in `small_transport`).
function flow_geometry(d, shape, (nc, nr, nl), dz, rough)
    θ = shape in (:disv, :disu) && chance(d, "rotated", 0.5) ? 2pi * unit(d, "angle") : 0.0
    w, l = logbetween(d, "delr", 5.0, 500.0), logbetween(d, "delc", 5.0, 500.0)
    growth = pick(d, "growth", (1.0, 1.0, 1.0, 1.03))
    delr, delc = [w * growth^(j - 1) for j in 1:nc], fill(l, nr)
    slope = pick(d, "slope", (0.0, 0.0, 0.3)) * dz
    base = shape === :disu ? zeros(nc, nr) : [slope * (1 - (j - 0.5) / nc) + (rough ? 0.2 * dz * unit(d, "base", (i - 1) * nc + j) : 0.0) for j in 1:nc, i in 1:nr]
    z = [base[j, i] + (nl + 1 - k) * dz for j in 1:nc, i in 1:nr, k in 1:(nl + 1)]
    holes = shape in (:plan, :box, :disv, :disu) ? pick(d, "holes", (0.0, 0.0, 0.04)) : 0.0
    idomain = [1 < j < nc && unit(d, "idomain", ((k - 1) * nr + i - 1) * nc + j) < holes ? 0 : 1 for j in 1:nc, i in 1:nr, k in 1:nl]
    x, y = [0.0; cumsum(delr)], sum(delc) .- [0.0; cumsum(delc)]
    shift(a, b) = shape === :disv && 1 < a <= nc && 1 < b <= nr ? 0.25 * w * (unit(d, "vertex", (b - 1) * (nc + 1) + a) - 0.5) : 0.0
    corner = [(cos(θ) * (x[a] + shift(a, b)) - sin(θ) * y[b], sin(θ) * (x[a] + shift(a, b)) + cos(θ) * y[b]) for a in 1:(nc + 1), b in 1:(nr + 1)]
    return (; delr, delc, thick = fill(dz, nc, nr, nl), z, idomain, θ, corner)
end

"The columns `cols` of the grid `g`."
columns(g, cols) = (; delr = g.delr[cols], g.delc, thick = g.thick[cols, :, :], z = g.z[cols, :, :], idomain = g.idomain[cols, :, :], g.θ, corner = g.corner[first(cols):(last(cols) + 1), :])

"The hydraulic conductivity of every cell: lognormal, smoothed for half of the models."
function conductivity(d, (nc, nr, nl), sigma)
    x = [normal(d, "k", ((k - 1) * nr + i - 1) * nc + j) for j in 1:nc, i in 1:nr, k in 1:nl]
    if chance(d, "smooth", 0.5)
        for _ in 1:3
            x = [(x[j, i, k] + x[max(j - 1, 1), i, k] + x[min(j + 1, nc), i, k] + x[j, max(i - 1, 1), k] + x[j, min(i + 1, nr), k]) / 5 for j in 1:nc, i in 1:nr, k in 1:nl]
        end
        x ./= sqrt(sum(abs2, x) / length(x))
    end
    return round.(logbetween(d, "kmean", 0.1, 100.0) .* exp.(sigma .* x); sigdigits = 6)
end

"""
    flow_model(dir, d; transport = false) -> description

Write model `d` to `dir`. Two extra kinds of model per shape and storage come from `special`: REWET, ATS, many periods; without transport also DEWATERED with PERCHED
and two models with an exchange; with transport MXITER. From seed `BUY_SEEDS` on most models have BUY6 (T9.14); in the flow family that adds a transport model.
"""
function flow_model(dir, d::Draws; transport = false)
    mkpath(dir)
    # The shape and the kind of cells follow from the seed, so that 21 seeds in a row have them all.
    shape, kind = FLOW_SHAPES[mod1(d.seed, 7)], (:confined, :convertible, :newton)[mod1(fld(d.seed, 7), 3)]
    special = pick(d, "special", transport ? (:none, :none, :rewet, :ats, :mxiter, :many) : (:none, :none, :rewet, :perched, :ats, :exchange, :many))
    special in (:rewet, :perched) && (kind = :convertible)
    buy = special !== :exchange && chance(d, "buy", 0.8; from = BUY_SEEDS)
    transport |= buy
    nc, nr, nl = flow_size(d, shape)
    special === :perched && (nl = max(nl, 3))
    dims = nc, nr, nl
    grid = shape in (:disv, :disu) ? shape : :dis
    dz, sigma = logbetween(d, "dz", 1.0, 20.0), pick(d, "sigma", (0.0, 0.7, 1.5, 2.3))
    g = flow_geometry(d, shape, dims, dz, sigma > 1)
    K = conductivity(d, dims, sigma)
    kmean = exp(sum(log, K) / length(K))
    L, W = sum(g.delr), sum(g.delc)
    bottom(j, i, k) = g.z[j, i, k + 1]
    # Heads: in the top layer for the unconfined kinds, or some layers lower, so that the layers above are dry.
    lower = kind !== :confined && nl > 2 && (special === :perched || chance(d, "lower", 0.4)) ? fld(nl, 2) : 0
    h1 = round((nl - lower) * dz - 0.1 * dz + (kind === :confined ? 5 * unit(d, "h1") : 0.0); sigdigits = 6)
    dh = kind === :confined ? logbetween(d, "dh", 0.1, 30.0) : between(d, "dh", 0.0, 0.6) * dz
    h2 = round(h1 - dh; sigdigits = 6)
    # Time: scaled to the travel time for transport, to the response time of the aquifer otherwise.
    transient = special in (:ats, :many) || chance(d, "transient", transport ? 0.8 : 0.6)
    steady_first = !transient || chance(d, "steady_first", 0.6)
    ss, sy = logbetween(d, "ss", 1.0e-6, 1.0e-4), between(d, "sy", 0.05, 0.25)
    travel, response = 0.2 * L^2 / (kmean * max(dh, 0.01)), (kind === :confined ? ss : sy / (nl * dz)) * L^2 / kmean
    span = transport ? travel * logbetween(d, "span", 0.1, 2.0) : response * logbetween(d, "span", 0.1, 5.0)
    np = special === :many ? pick(d, "periods", (4, 5, 6, 7)) : transient ? pick(d, "periods", (2, 3)) : 2
    steps = [transient || transport ? pick(d, "steps$p", (3, 4, 5, 6)) : 1 for p in 1:np]
    len = round(span / np; sigdigits = 3)
    # The parts of the model: one, or two halves with an exchange.
    parts = special === :exchange ? [1:fld(nc, 2), (fld(nc, 2) + 1):nc] : [1:nc]
    names = length(parts) == 1 ? ["flow"] : ["flow1", "flow2"]
    # Stress packages: per period the records (j, i, k, values, concentration).
    packages = flow_packages(d, g, dims, kind, special, (; h1, h2, dh, kmean, bottom, np, lower))
    icell = kind === :confined ? 0 : 1
    npf = special === :rewet ? "  REWET WETFCT $(pick(d, "wetfct", (0.5, 0.3, 1.0))) IWETIT $(pick(d, "iwetit", (1, 2))) IHDWET 0\n" :
        special === :perched ? "  VARIABLECV DEWATERED\n  PERCHED\n" : ""
    wetdry = special === :rewet ? "  wetdry\n    CONSTANT $(pick(d, "wetdry", (-1, 1)) * (0.02 * dz + 0.02))\n" : ""
    newton = kind === :newton ? "  NEWTON$(chance(d, "under_relaxation", 0.5) ? " UNDER_RELAXATION" : "")\n" : ""
    none, k33 = "BEGIN options\nEND options\n", pick(d, "k33", (1.0, 0.1, 0.01))
    files = Dict{String, String}(
        "sim.tdis" => (special === :ats ? "BEGIN options\n  ATS6 FILEIN sim.ats\nEND options\n" : none) * _rt_block("dimensions", ["  NPER $np"]) * _rt_block("perioddata", ["  $len $(steps[p]) 1.2" for p in 1:np]),
        "flow.ims" => draw_ims(d, "flow"; newton = kind === :newton || special === :perched),
    )
    # Later seeds: limits that our solver, which needs more iterations than mf6, meets more often (T9.25).
    if chance(d, "few_iterations", 0.5; from = transport ? 401 : 241)
        files["flow.ims"] = set_ims(files["flow.ims"], ["OUTER_MAXIMUM" => pick(d, "few_outer", (15, 25, 40)), "INNER_MAXIMUM" => pick(d, "few_inner", (20, 50, 100))])
    end
    special === :ats && (files["sim.ats"] = _rt_block("dimensions", ["  MAXATS 1"]) * _rt_block("perioddata", ["  $np $(len / 5) $(len / 1.0e4) $len 1.5 4.0"]))
    for (name, cols) in zip(names, parts)
        part = columns(g, cols)
        cell(j, i, k) = _gx_cell((; grid, part.thick), j - first(cols) + 1, i, k)
        text = _rt_grid(part, grid)
        shape === :disu && (text = replace(text, r"(?s)  ihc\n.*?(?=  cl12)" => s -> replace(s, " 2" => " 1", "\n2" => "\n1")))  # flat layers
        files["$name.$grid"] = text
        list = ["  $(uppercase(String(grid)))6 $name.$grid", "  IC6 $name.ic", "  NPF6 $name.npf", "  STO6 $name.sto", "  OC6 $name.oc"]
        for (ext, periods) in packages
            mine = [[r for r in records if r[1] in cols] for records in periods]
            all(isempty, mine) && continue
            push!(list, "  $(uppercase(ext))6 $name.$ext $ext-1")
            # BUY6: the density of the water in a GHB or river, and its elevation, as auxiliary variables of their own.
            own = buy && ext in ("ghb", "riv") ? pick(d, "buy_aux_$ext", ("", "", " DENSITY", " ELEVATION", " DENSITY ELEVATION")) : ""
            aux(j, i, k, c) = " $c" * (occursin("DENSITY", own) ? " $(1000 + 50 * c + 20 * unit(d, "density"))" : "") * (occursin("ELEVATION", own) ? " $(round(bottom(j, i, k) + 0.3 * dz; sigdigits = 7))" : "")
            files["$name.$ext"] = (transport ? "BEGIN options\n  AUXILIARY c$own\nEND options\n" : none) * _rt_block("dimensions", ["  MAXBOUND $(maximum(length, mine))"]) *
                join(_rt_block("period $p", ["  $(cell(j, i, k)) $values$(transport ? aux(j, i, k, c) : "")" for (j, i, k, values, c) in records]) for (p, records) in enumerate(mine) if !isempty(records))
        end
        files["$name.nam"] = "BEGIN options\n  SAVE_FLOWS\n$(newton)END options\n" * _rt_block("packages", list)
        files["$name.ic"] = "BEGIN griddata\n  strt\n    CONSTANT $h1\nEND griddata\n"
        files["$name.npf"] = "BEGIN options\n  SAVE_SPECIFIC_DISCHARGE\n  SAVE_SATURATION\n$(npf)END options\nBEGIN griddata\n  icelltype\n    CONSTANT $icell\n" *
            _rt_array("k", K[cols, :, :]) * _rt_array("k33", k33 .* K[cols, :, :]) * wetdry * "END griddata\n"
        files["$name.sto"] = none * "BEGIN griddata\n  iconvert\n    CONSTANT $icell\n  ss\n    CONSTANT $ss\n  sy\n    CONSTANT $sy\nEND griddata\n" *
            (steady_first ? "BEGIN period 1\n  STEADY-STATE\nEND period\n" : "") * (transient ? "BEGIN period $(1 + steady_first)\n  TRANSIENT\nEND period\n" : "")
        files["$name.oc"] = "BEGIN options\n  HEAD FILEOUT $name.hds\n  BUDGET FILEOUT $name.cbc\nEND options\nBEGIN period 1\n  SAVE HEAD ALL\n  SAVE BUDGET ALL\nEND period\n"
    end
    buy && add_buoyancy!(files, d, ["flow"], ["trans"], 1.0)
    exchanges = String[]
    if length(parts) == 2
        a, b = parts
        rows = ["  $(_gx_cell((; grid, thick = g.thick[a, :, :]), length(a), i, k)) $(_gx_cell((; grid, thick = g.thick[b, :, :]), 1, i, k)) 1 $(g.delr[last(a)] / 2) $(g.delr[first(b)] / 2) $(g.delc[i]) $(mod(rad2deg(g.θ), 360)) $((g.delr[last(a)] + g.delr[first(b)]) / 2)" for k in 1:nl for i in 1:nr if g.idomain[last(a), i, k] == g.idomain[first(b), i, k] == 1]
        files["flow.gwfgwf"] = "BEGIN options\n  AUXILIARY ANGLDEGX CDIST\n$(isempty(newton) ? "" : "  NEWTON\n")END options\n" * _rt_block("dimensions", ["  NEXG $(length(rows))"]) * _rt_block("exchangedata", rows)
        push!(exchanges, "  GWF6-GWF6 flow.gwfgwf flow1 flow2")
    end
    models, solutions = ["  GWF6 $n.nam $n" for n in names], ["  IMS6 flow.ims $(join(names, " "))"]
    special === :mxiter && pushfirst!(solutions, "  MXITER $(pick(d, "mxiter", (2, 3, 4)))")
    text = "$shape $kind$(special === :none ? "" : " $special")$(lower > 0 ? " lower" : "") $(join(dims, "x"))$(any(==(0), g.idomain) ? " holes" : "")$(buy ? " buy" : "") $(join(first.(packages), "+"))"
    if transport
        push!(models, "  GWT6 trans.nam trans"); push!(exchanges, "  GWF6-GWT6 sim.gwfgwt flow trans"); push!(solutions, "  IMS6 trans.ims trans")
        files["sim.gwfgwt"] = none
        text *= large_transport!(files, d, grid, length(K), L, span, first.(packages))
    end
    continues = special !== :ats && chance(d, "continue", 0.25)
    files["mfsim.nam"] = "BEGIN options\n$(continues ? "  CONTINUE\n" : "")END options\nBEGIN timing\n  TDIS6 sim.tdis\nEND timing\n" * _rt_block("models", models) *
        _rt_block("exchanges", exchanges) * _rt_block("solutiongroup 1", solutions)
    write_files(dir, files)
    return text
end

"The stress packages of the large models: `name => records per period`."
function flow_packages(d, g, (nc, nr, nl), kind, special, (; h1, h2, dh, kmean, bottom, np, lower))
    active(j, i, k) = g.idomain[j, i, k] == 1
    L, W, dz = sum(g.delr), sum(g.delc), g.thick[1]
    top = 1 + lower  # the first layer with water
    right = pick(d, "right", (:chd, :ghb, :none, :none))
    rows = chance(d, "one_row", 0.3) ? [pick(d, "chd_row", 1:nr)] : 1:nr
    chd = Any[(1, i, k, h1, 1.0) for k in top:nl for i in rows]
    right === :chd && append!(chd, (nc, i, k, max(h2, bottom(nc, i, k) + 0.01), 0.0) for k in top:nl for i in 1:nr)
    # The flow through the model, and recharge and wells as parts of it.
    Q = kmean * nl * dz * W * max(dh, 0.05 * dz) / L
    recharge = Q / (L * W) * unit(d, "recharge")
    rch = [[(j, i, 1, round(recharge * f; sigdigits = 3), 0.5) for i in 1:nr for j in 1:nc if active(j, i, 1)] for f in (1.0, 2 * unit(d, "recharge2"))]
    nw = pick(d, "wells", 1:4)
    wells = [(pick(d, "well_col$w", 2:(nc - 1)), pick(d, "well_row$w", 1:nr), pick(d, "well_lay$w", top:nl), 0.4 * Q / nw * unit(d, "well$w") * pick(d, "well_sign$w", (-1, -1, 1))) for w in 1:nw]
    factors = (1.0, pick(d, "well_factor", (0.0, 1.5)), 0.7, 1.3, 0.2, 1.5, 1.0)
    wel = [[(j, i, k, round(q * f; sigdigits = 3), 0.0) for (j, i, k, q) in wells if active(j, i, k)] for f in factors]
    out = Any["chd" => [chd], "wel" => wel[1:np], "rch" => rch]
    from = d.family == "flow" ? 131 : 201  # the first seeds of two options that were added later
    if right === :ghb
        # Large conductances: the heads of the cells follow the GHB to the last digits.
        conductance = logbetween(d, "ghb", 1.0, 1.0e4) * pick(d, "ghb_large", (1.0, 1.0, 1.0e4))
        # Later seeds: mostly as large as that of the aquifer: otherwise the results hardly depend on it.
        chance(d, "ghb_middle", 0.7; from) && (conductance = round(Q / (nr * (nl + 1 - top) * max(dh, 0.05 * dz)) * logbetween(d, "ghb", 0.1, 10.0); sigdigits = 3))
        push!(out, "ghb" => [[(nc, i, k, "$h2 $conductance", 0.0) for k in top:nl for i in 1:nr]])
    end
    if chance(d, "rivers", 0.3) || chance(d, "more_rivers", 0.4; from)
        # Later seeds: rivers whose bottom is above the head of the aquifer in every other row.
        losing(i) = isodd(i) && chance(d, "losing", 0.7; from)
        conductance = round(g.delr[1] * g.delc[1] * logbetween(d, "river_leakance", 1.0e-3, 1.0); sigdigits = 3)
        j = pick(d, "river_col", 2:(nc - 1))
        above(x, j, i, margin) = round(max(x, bottom(j, i, top) + margin); sigdigits = 7)
        stage_and_bottom(i) = losing(i) ? (h1 + 0.2 * dh + 0.2, h1 + 0.1 * dh + 0.1) : (h1 - 0.1 * dh, h1 - 0.5 * dh - 0.1)
        # The leakage of a losing river does not depend on the head: a part of the flow through the model.
        leakance(i) = losing(i) ? round(0.5 * Q / nr / (0.1 * dh + 0.1); sigdigits = 3) : conductance
        push!(out, "riv" => [[(j, i, top, "$(above(stage_and_bottom(i)[1], j, i, 0.02)) $(leakance(i)) $(above(stage_and_bottom(i)[2], j, i, 0.01))", 0.0) for i in 1:nr if active(j, i, top)]])
        drains = [(pick(d, "drain_col$i", 2:nc), i) for i in 1:nr]
        push!(out, "drn" => [[(j, i, top, "$(above(h1 - unit(d, "drain", i) * dh, j, i, 0.01)) $(conductance / 3)", 0.0) for (j, i) in drains if active(j, i, top)]])
    end
    return out
end

"Add the transport model of a large model to `files`; returns its description."
function large_transport!(files, d, grid, ncells, L, span, sources)
    scheme = pick(d, "scheme", ("UPSTREAM", "UPSTREAM", "CENTRAL", "TVD", "UTVD"))
    sorption, decay = draw_reactions(d)
    xt3d, nist = chance(d, "xt3d", 0.4), pick(d, "immobile", (0, 0, 0, 1))
    reactions = (; d.seed, sorption, decay, factor = 1 / span, n = ncells)
    along = round(L * logbetween(d, "alh", 0.01, 0.1); sigdigits = 3)
    list = ["  $(uppercase(String(grid)))6 flow.$grid", "  IC6 trans.ic", "  MST6 trans.mst", "  ADV6 trans.adv", "  DSP6 trans.dsp", "  SSM6 trans.ssm", "  OC6 trans.oc"]
    nist > 0 && push!(list, "  IST6 trans.ist1 ist-1")
    files["trans.nam"] = "BEGIN options\n  SAVE_FLOWS\nEND options\n" * _rt_block("packages", list)
    files["trans.ic"] = "BEGIN griddata\n  strt\n    CONSTANT 0.0\nEND griddata\n"
    files["trans.mst"] = reaction_mst(; reactions...)
    nist > 0 && (files["trans.ist1"] = immobile_ist(1; reactions..., zeta = 30 / span, empty = false))
    files["trans.adv"] = "BEGIN options\n  SCHEME $scheme\nEND options\n"
    files["trans.dsp"] = "BEGIN options\n$(xt3d ? "" : "  XT3D_OFF\n")END options\nBEGIN griddata\n  diffc\n    CONSTANT 1.0e-4\n  alh\n    CONSTANT $along\n  ath1\n    CONSTANT $(along / 10)\nEND griddata\n"
    files["trans.ssm"] = "BEGIN options\nEND options\n" * _rt_block("sources", ["  $s-1 AUX c" for s in sources])
    files["trans.oc"] = "BEGIN options\n  CONCENTRATION FILEOUT trans.ucn\n  BUDGET FILEOUT trans.cbc\nEND options\nBEGIN period 1\n  SAVE CONCENTRATION ALL\n  SAVE BUDGET ALL\nEND period\n"
    files["trans.ims"] = draw_ims(d, "trans"; newton = true)
    return " | $scheme$(xt3d ? " XT3D" : "") $sorption $decay$(nist > 0 ? " IST" : "")"
end

"The first seed with BUY6 in the families `flow`, `transport` and `exchanges` (T9.14); `sections` has none."
const BUY_SEEDS = 1001

"""
Give the flow models `flows` in `files` a BUY6 package with the concentrations of the transport models `trans` (T9.14). A concentration of `cmax`, about the largest one,
changes the density by 0.2 % to 20 %.
"""
function add_buoyancy!(files, d, flows, trans, cmax)
    options = ["  DENSEREF $(pick(d, "denseref", (1000.0, 1000.0, 998.2)))"]
    chance(d, "buy_rhs", 0.35) && push!(options, "  HHFORMULATION_RHS")
    drhodc, crhoref = round(1000 / cmax * logbetween(d, "contrast", 0.002, 0.2); sigdigits = 3), pick(d, "crhoref", (0.0, 0.0, 0.1)) * cmax
    for (flow, t) in zip(flows, trans)
        files["$flow.buy"] = _rt_block("options", options) * _rt_block("dimensions", ["  NRHOSPECIES 1"]) * _rt_block("packagedata", ["  1 $drhodc $crhoref $t c"])
        files["$flow.nam"] = add_option(files["$flow.nam"], "BUY6 $flow.buy", "packages")
    end
    return files
end

"The same for the files in `dir`."
function add_buoyancy(dir, d, flows, trans, cmax)
    files = add_buoyancy!(Dict("$f.nam" => read(joinpath(dir, "$f.nam"), String) for f in flows), d, flows, trans, cmax)
    return write_files(dir, files)
end
