# Specific discharge at the cell centres (T6.9; gwf-npf.f90 `calc_spdis`, `sav_spdis`,
# `set_edge_properties`; GwfConductanceUtils.f90 `thksatnm`; exg-gwfgwf.f90
# `gwf_gwf_set_flow_to_npf`). Host, Float64, from the FLOW-JA-FACE of the step (the model's
# `nja` values as written to the budget file) when NPF SAVE_SPECIFIC_DISCHARGE asks for the
# DATA-SPDIS budget record. Every cell is independent; the work is a loop over the
# connections, done only for steps whose budget is saved. T6.10: also on the device
# (`SpdisDevice`, `spdis_kernel!`), T9.2: for every grid, with convertible cells and for each
# model of a multi-model solution. The host version (Float64 arithmetic on the values of
# the device) still writes the DATA-SPDIS of `:single` models with convertible cells or
# exchanges (`_spdis_on_device`) and is the reference of the tests. DATA-SAT (`write_sat`).

# GwfConductanceUtils.f90 `thksatnm`: the saturated thickness of a horizontal connection.
function _thksatnm(ibn, ibm, ictn, ictm, upstream::Bool, ihc, hn, hm, satn, satm, topn, topm, botn, botm)
    (ibn == 0 || ibm == 0) && return 0.0
    if ictn == 0 && ictm == 0
        if ihc == 2
            thkn = max(min(topn, topm) - max(botn, botm), 0.0)
            thkm = thkn
        else
            thkn = topn - botn
            thkm = topm - botm
        end
        return 0.5 * (thkn + thkm)
    elseif upstream
        return hn > hm ? satn * (topn - botn) : satm * (topm - botm)
    end
    if ihc == 2
        thkn = staggered_thkfrac(topn, botn, satn, topm, botm)
        thkm = staggered_thkfrac(topm, botm, satm, topn, botn)
    else
        thkn = satn * (topn - botn)
        thkm = satm * (topm - botm)
    end
    return 0.5 * (thkn + thkm)
end

# An exchange connection seen from one of its cells `node` (`set_edge_properties`): the
# flow into it (vertical: positive upward) is `sgn` times entry `pos` of the solution's
# FLOW-JA-FACE; `hwva` the width (vertical: the area), `nx`, `ny` the normal and `dist` the
# distance from the cell centre. The face height comes from the cells `g1` (model 1) and `g2`
# (model 2), with their ICELLTYPE and the exchange's NEWTON (`thksatnm`).
struct _SpdisEdge
    node::Int
    ihc::Int
    sgn::Int
    pos::Int
    g1::Int
    g2::Int
    ict1::Int32
    ict2::Int32
    newton::Bool
    hwva::Float64
    nx::Float64
    ny::Float64
    dist::Float64
end

"""
    check_spdis(dis, conn, file)

The checks of `calc_spdis` for NPF SAVE_SPECIFIC_DISCHARGE: a DISU grid needs ANGLDEGX
("ANGLDEGX not provided in discretization file") and its vertices (`connection_vector`:
"Cannot calculate unit vector components for DISU grid if VERTEX data are not
specified"). Throws an `MF6InputError`.
"""
function check_spdis(dis::AbstractDisSpec, conn::Connectivity, file::AbstractString)
    dis isa DisuSpec || return nothing
    isnothing(dis.angldegx) && throw(MF6InputError(file, 0, "Error.  ANGLDEGX not provided in discretization file.  ANGLDEGX required for calculation of specific discharge."))
    isempty(conn.xc) && throw(MF6InputError(file, 0, "Cannot calculate unit vector components for DISU grid if VERTEX data are not specified"))
    return nothing
end

"""
    specific_discharge(m, flowja) -> Matrix{Float64}

The specific discharge `(3, nodes)` (qx, qy, qz per reduced node) of model `m` (a
`GwfModel` or a `ModelView` of a multi-model solution) for the FLOW-JA-FACE `flowja` of
the model (`model_flowja`), as gwf-npf.f90 `calc_spdis` computes it: per cell the face
velocities of its connections (flow over the saturated face area, `thksatnm`; vertical over
the cell area), weighted by the distances and normals (`nozee`), plus the connections of the
GWF-GWF exchanges of the model (`gwf_gwf_set_flow_to_npf`: ANGLDEGX and CDIST).
"""
function specific_discharge(m::Union{GwfModel, ModelView}, flowja::AbstractVector{Float64})
    conn = _vconn(m)
    spec = _vspec(m)
    mm = _vmodel(m)
    rng = _vrange(m)
    nodes = Int(conn.nodes)
    ib = mm.ibound_host[rng]
    ictu = _mf6_icelltype(spec.npf)
    ict = Int32[ictu[conn.nodeuser[n]] for n in 1:nodes]
    cv = mm.npf.cv
    sat = isnothing(cv) ? ones(nodes) : Float64.(Array(cv.sat))[rng]
    upstream = spec.newton
    h = upstream && !isnothing(cv) ? absolute_heads(m) : zeros(nodes)
    edges = m isa ModelView ? _spdis_edges(m) : _SpdisEdge[]
    eptr = _edge_lookup(edges, nodes)
    # Of the whole solution, for the edges.
    fx = isempty(edges) ? Float64[] : Float64.(Array(mm.flowja))
    satx = isempty(edges) || isnothing(cv) ? nothing : Float64.(Array(cv.sat))
    hx = isempty(edges) || isnothing(cv) ? nothing : mm.setup.r .+ _host_state(mm.h, mm.remainder)
    out = zeros(3, nodes)
    cells = _spdis_cells(spec.dis)
    nix, niy, di, vi = Float64[], Float64[], Float64[], Float64[]
    viz, diz = Float64[], Float64[]
    cx, cy, wix, wiy, bix, biy = (Float64[] for _ in 1:6)
    for n in 1:nodes
        empty!(nix); empty!(niy); empty!(di); empty!(vi); empty!(viz); empty!(diz)
        for ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
            mn = Int(conn.ja[ii])
            jj = Int(conn.jas[ii])
            ihc = Int(conn.ihc[jj])
            area = conn.hwva[jj]
            _, dltot = _xt3d_connection_vector(conn, n, mn, true, ihc, jj)
            cl1, cl2 = mn < n ? (conn.cl2[jj], conn.cl1[jj]) : (conn.cl1[jj], conn.cl2[jj])
            d = dltot * cl1 * (1.0 / (cl1 + cl2))
            if ihc == 0
                push!(diz, d)
                qz = n > mn ? -flowja[ii] : flowja[ii]
                push!(viz, qz / area)
            else
                dz = _thksatnm(ib[n], ib[mn], ict[n], ict[mn], upstream, ihc, h[n], h[mn], sat[n], sat[mn], conn.top[n], conn.top[mn], conn.bot[n], conn.bot[mn])
                area *= dz
                xn, yn, _ = _connection_normal(conn, n, mn, ihc, jj)
                push!(nix, -xn)
                push!(niy, -yn)
                push!(di, d)
                push!(vi, area > 0 ? flowja[ii] / area : 0.0)
            end
        end
        for k in eptr[n]:(eptr[n + 1] - 1)
            e = edges[k]
            q = e.sgn * fx[e.pos]
            if e.ihc == 0
                push!(viz, q / e.hwva)
                push!(diz, e.dist)
            else
                area = e.hwva * _edge_thickness(e, mm, satx, hx)
                push!(nix, -e.nx)
                push!(niy, -e.ny)
                push!(di, e.dist)
                push!(vi, area > 0 ? q / area : 0.0)
            end
        end
        nc, ncz = length(vi), length(viz)
        resize!(cx, nc + ncz); resize!(cy, nc)
        den = _spdis_coefficients!(cx, cy, 1:nc, (nc + 1):(nc + ncz), nix, niy, di, diz, wix, wiy, bix, biy)
        den = _spdis_as_mf6!(den, cx, cy, 1:nc, nix, niy, di, conn, spec.dis, cells, n)
        for ic in 1:nc
            out[1, n] += cx[ic] * vi[ic]
            out[2, n] += cy[ic] * vi[ic]
        end
        den != 0 && (out[1, n] /= den; out[2, n] /= den)
        for iz in 1:ncz
            out[3, n] += cx[nc + iz] * viz[iz]
        end
    end
    return out
end

# The weights of `calc_spdis` for one cell (DEM10 = 1e-10), which depend only on the
# geometry: `Σ cx·vi / den` and `Σ cy·vi / den` over the horizontal connections `hor` are its
# `vx` and `vy`, `Σ cx·viz` over the vertical connections `ver` its `vz`. `cx[hor] =
# bix − axy·biy`, `cy[hor] = biy − ayx·bix`, `cx[ver]` the vertical weights (1 for a single
# connection); returns `den = 1 − axy·ayx`. `wix`, `wiy`, `bix`, `biy` are scratch vectors.
function _spdis_coefficients!(cx, cy, hor, ver, nix, niy, di, diz, wix, wiy, bix, biy)
    ncz = length(diz)
    if ncz == 1
        cx[ver[1]] = 1.0
    elseif ncz > 1
        dsumz = sum(diz)
        dsumz = dsumz + 1.0e-10 * dsumz
        denom = ncz - 1.0
        for iz in 1:ncz
            w = dsumz > 0 ? 1.0 - diz[iz] / dsumz : 0.0
            cx[ver[iz]] = w / denom
        end
    end
    nc = length(di)
    resize!(wix, nc); resize!(wiy, nc); resize!(bix, nc); resize!(biy, nc)
    for ic in 1:nc
        wix[ic] = di[ic] * abs(nix[ic])
        wiy[ic] = di[ic] * abs(niy[ic])
    end
    dsumx = sum(wix; init = 0.0)
    dsumy = sum(wiy; init = 0.0)
    dsumx = dsumx + 1.0e-10 * dsumx
    dsumy = dsumy + 1.0e-10 * dsumy
    for ic in 1:nc
        wix[ic] = (dsumx - wix[ic]) * abs(nix[ic])
        wiy[ic] = (dsumy - wiy[ic]) * abs(niy[ic])
    end
    dsumx = 0.0
    dsumy = 0.0
    for ic in 1:nc
        bix[ic] = wix[ic] * sign1(nix[ic])
        biy[ic] = wiy[ic] * sign1(niy[ic])
        dsumx += wix[ic] * abs(nix[ic])
        dsumy += wiy[ic] * abs(niy[ic])
    end
    dsumx > 0 && (dsumx = 1.0 / dsumx)
    dsumy > 0 && (dsumy = 1.0 / dsumy)
    axy = 0.0
    ayx = 0.0
    for ic in 1:nc
        bix[ic] *= dsumx
        biy[ic] *= dsumy
        axy += bix[ic] * niy[ic]
        ayx += biy[ic] * nix[ic]
    end
    for ic in 1:nc
        cx[hor[ic]] = bix[ic] - axy * biy[ic]
        cy[hor[ic]] = biy[ic] - ayx * bix[ic]
    end
    return 1.0 - axy * ayx
end

# T9.6: MODFLOW 6's rounding in the cells where `1 − axy·ayx` is 0 but for rounding (one horizontal face, or faces whose normals are in line or
# in two opposite quadrants). The specific discharge there is the ratio of two rounding errors. With the operations as in the mf6 executable for
# Linux (ifort: `dltot·cl1/(cl1 + cl2)`, sums in two lanes) and correctly rounded `cos`, `sin` and `atan2` it is the same number
# (docs/dev/precision.md). Another build of mf6 may round otherwise.
const _SPDIS_SINGULAR = 1.0e-6

# A sum over odd and even entries, then the entry left over (loops vectorised with SSE2).
function _sum_two_lanes(f, n)
    a = b = 0.0
    for i in 1:2:(n - 1)
        a += f(i)
        b += f(i + 1)
    end
    s = a + b
    return isodd(n) ? s + f(n) : s
end

# The normal from cell `n` to `m` of connection `jj` with correctly rounded functions; `cells`: the closed vertex lists of DISV.
function _rounded_normal(conn::Connectivity, dis, cells, n, m, jj)
    a = conn.anglex[jj]
    if dis isa DisvSpec
        lo, hi = minmax(n, m)
        cell(i) = (Int(conn.nodeuser[i]) - 1) % Int(dis.ncpl) + 1
        iavert, javert = cells
        j1, j2 = cell(lo), cell(hi)
        v1, v2 = _shared_edge(javert, iavert[j1], iavert[j1 + 1] - 1, iavert[j2], iavert[j2 + 1] - 1)
        if v1 != 0 && v2 != 0
            v = dis.vertices
            a = Float64(atan(big(v[1, v2] - v[1, v1]), big(-(v[2, v2] - v[2, v1]))))
            a < 0.0 && (a = 2.0 * Float64(pi) + a)
        end
    end
    x, y = Float64(cos(big(a))), Float64(sin(big(a)))
    return m > n ? (x, y) : (-x, -y)
end

_spdis_cells(dis) = dis isa DisvSpec ? _cell_vertex_csr(dis.cell_vertices) : nothing

# For a cell `n` with the determinant `den` of `_spdis_coefficients!`: that, or in a singular cell the weights and determinant of
# `_spdis_singular!`. `nix`, `niy` and `di` of the model's connections are replaced (those of exchanges, after them, stay). A DIS grid
# has normals along the axes and no such cells. 128 bits are enough to round `cos`, `sin` and `atan2` correctly.
function _spdis_as_mf6!(den, cx, cy, hor, nix, niy, di, conn::Connectivity, dis, cells, n)
    (conn.grid === :dis || abs(den) >= _SPDIS_SINGULAR) && return den
    ic = 0
    setprecision(BigFloat, 128) do
        for ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
            m, jj = Int(conn.ja[ii]), Int(conn.jas[ii])
            ihc = Int(conn.ihc[jj])
            ihc == 0 && continue
            ic += 1
            _, dltot = _xt3d_connection_vector(conn, n, m, true, ihc, jj)
            cl1, cl2 = m < n ? (conn.cl2[jj], conn.cl1[jj]) : (conn.cl1[jj], conn.cl2[jj])
            di[ic] = dltot * cl1 / (cl1 + cl2)
            x, y = _rounded_normal(conn, dis, cells, n, m, jj)
            nix[ic], niy[ic] = -x, -y
        end
    end
    return _spdis_singular!(cx, cy, hor, nix, niy, di)
end

# `_spdis_coefficients!` for the horizontal connections of such a cell.
function _spdis_singular!(cx, cy, hor, nix, niy, di)
    nc = length(di)
    x, y = abs.(nix), abs.(niy)
    wix, wiy = di .* x, di .* y
    sx, sy = _sum_two_lanes(i -> wix[i], nc), _sum_two_lanes(i -> wiy[i], nc)
    sx, sy = sx + 1.0e-10 * sx, sy + 1.0e-10 * sy
    wix, wiy = (sx .- wix) .* x, (sy .- wiy) .* y
    sx, sy = _sum_two_lanes(i -> wix[i] * x[i], nc), _sum_two_lanes(i -> wiy[i] * y[i], nc)
    sx > 0 && (sx = 1.0 / sx)
    sy > 0 && (sy = 1.0 / sy)
    bix, biy = wix .* sign1.(nix) .* sx, wiy .* sign1.(niy) .* sy
    axy, ayx = _sum_two_lanes(i -> bix[i] * niy[i], nc), _sum_two_lanes(i -> biy[i] * nix[i], nc)
    for ic in 1:nc
        cx[hor[ic]] = bix[ic] - axy * biy[ic]
        cy[hor[ic]] = biy[ic] - ayx * bix[ic]
    end
    return 1.0 - axy * ayx
end

# Fortran `sign(1.0, x)`: +1 for x = +0.0, -1 for x = -0.0.
sign1(x::Float64) = signbit(x) ? -1.0 : 1.0

# The edges of each node in edge order (`prepare_edge_lookup`): `edges` sorted by node
# (stable) and the first edge of each node (`nodes + 1` entries).
function _edge_lookup(edges::Vector{_SpdisEdge}, nodes::Int)
    sort!(edges; by = e -> e.node, alg = Base.Sort.DEFAULT_STABLE)
    ptr = ones(Int, nodes + 1)
    p = 1
    for n in 1:nodes
        ptr[n] = p
        while p <= length(edges) && edges[p].node == n
            p += 1
        end
    end
    ptr[nodes + 1] = p
    return ptr
end

# The face height of a horizontal edge (`thksatnm`; T6.15): from the cells' IBOUND, saturations
# `sat` and heads `h` (of the solution; `nothing` without convertible cells).
function _edge_thickness(e::_SpdisEdge, mm::GwfModel, sat, h)
    c = mm.conn
    z = (c.top[e.g1], c.top[e.g2], c.bot[e.g1], c.bot[e.g2])
    isnothing(sat) && return _thksatnm(1, 1, e.ict1, e.ict2, false, e.ihc, 0.0, 0.0, 1.0, 1.0, z...)
    return _thksatnm(
        mm.ibound_host[e.g1], mm.ibound_host[e.g2], e.ict1, e.ict2, e.newton, e.ihc, h[e.g1], h[e.g2], sat[e.g1], sat[e.g2], z...,
    )
end

# The exchange connections of model `v` (exg-gwfgwf.f90 `gwf_gwf_set_flow_to_npf`), in
# exchange order: for each connection the edge of the model-1 cell, then that of the
# model-2 cell (a periodic exchange gives both to the same model).
function _spdis_edges(v::ModelView)
    sol = v.model.solution
    edges = _SpdisEdge[]
    for ex in sol.exchanges
        (ex.m1 == v.index || ex.m2 == v.index) || continue
        d = ex.spec.data
        ia = findfirst(==("ANGLDEGX"), uppercase.(d.auxnames))
        ic = findfirst(==("CDIST"), uppercase.(d.auxnames))
        p1, p2 = sol.models[ex.m1], sol.models[ex.m2]
        ictu1, ictu2 = _mf6_icelltype(p1.spec.npf), _mf6_icelltype(p2.spec.npf)
        for i in eachindex(ex.node1)
            n1, n2 = Int(ex.node1[i]), Int(ex.node2[i])
            ihc = Int(d.ihc[i])
            sgn = 1
            if ihc == 0
                nx = ny = 0.0
                p1.conn.bot[n1] < p2.conn.bot[n2] && (sgn = -1)
            else
                isnothing(ia) && throw(MF6InputError(ex.spec.file, 0, "error in gwf_gwf_cq"))
                a = d.auxvar[ia, i] * (pi / 180)
                nx, ny = cos(a), sin(a)
            end
            if ex.spec.xt3d || interface_buy(ex.spec, p1.spec)
                # T6.15: an exchange with an interface model (GwfGwfConnection.f90
                # `setNpfEdgeProps`): the distance between the cell centres in global
                # coordinates (`connection_vector` of the interface grid, `nozee` false), not
                # CDIST. Its cells are confined (`_check_solution_convertible`); with BUY6 (T9.14) convertible cells
                # count as full here, while MF6 uses their saturation.
                dltot = _interface_distance(p1, n1, p2, n2, ihc, 1.0, 1.0)
            else
                isnothing(ic) && throw(MF6InputError(ex.spec.file, 0, "error in gwf_gwf_cq"))
                dltot = d.auxvar[ic, i]
            end
            edge(n, s, nx, ny, cl) = _SpdisEdge(
                n, ihc, s, ex.pos[i], ex.g1[i], ex.g2[i], ictu1[p1.conn.nodeuser[n1]], ictu2[p2.conn.nodeuser[n2]],
                ex.spec.newton, d.hwva[i], nx, ny, dltot * cl / (d.cl1[i] + d.cl2[i]),
            )
            ex.m1 == v.index && push!(edges, edge(n1, sgn, nx, ny, d.cl1[i]))
            ex.m2 == v.index && push!(edges, edge(n2, ihc != 0 ? -sgn : sgn, -nx, -ny, d.cl2[i]))
        end
    end
    return edges
end

# T6.15: Disu.f90 `connection_vector` on an interface grid: the distance between cell `n1` of
# model part `p1` and `n2` of `p2`, centres in global coordinates, elevations at the middle
# of the saturated thickness (`satn`, `satm`) for a horizontal connection.
function _interface_distance(p1, n1, p2, n2, ihc, satn, satm)
    c1, c2 = p1.conn, p2.conn
    x1, y1 = _transform_xy(c1.xc[n1], c1.yc[n1], _grid_origin(p1.spec.dis)...)
    x2, y2 = _transform_xy(c2.xc[n2], c2.yc[n2], _grid_origin(p2.spec.dis)...)
    s1, s2 = ihc == 0 ? (1.0, 1.0) : (satn, satm)
    z1 = c1.bot[n1] + 0.5 * s1 * (c1.top[n1] - c1.bot[n1])
    z2 = c2.bot[n2] + 0.5 * s2 * (c2.top[n2] - c2.bot[n2])
    return sqrt((x2 - x1)^2 + (y2 - y1)^2 + (z2 - z1)^2)
end

"""
    write_spdis(io, layout, m, flowja; kw...)

The DATA-SPDIS record of the budget file (gwf-npf.f90 `sav_spdis`): a list with one entry
per reduced node (`id1 = id2` its user node, `q = 0`, auxiliary `qx`, `qy`, `qz`), source and
destination the model and its NPF package. T6.10: with `cache` (a `Ref`, `ModelOutput.spdis`)
and `_spdis_on_device`, computed on the device (`SpdisDevice`, `specific_discharge!`);
otherwise on the host (`specific_discharge`).
"""
function write_spdis(io::IO, layout::OutputLayout, m::Union{GwfModel, ModelView}, flowja::AbstractVector{Float64}; cache = nothing, kw...)
    spec = _vspec(m)
    conn = _vconn(m)
    sp = if !isnothing(cache) && _spdis_on_device(m)
        isnothing(cache[]) && (cache[] = SpdisDevice(m))
        Float64.(Array(specific_discharge!(cache[], m)))
    else
        specific_discharge(m, flowja)
    end
    nodeu = Int32.(conn.nodeuser)
    list = BudgetList(nodeu, copy(nodeu), zeros(Int(conn.nodes)), sp)
    name = uppercase(spec.name)
    npfname = uppercase(_npf_package_name(spec))
    aux = [lpad(s, 16) for s in ("qx", "qy", "qz")]
    write_budget_list(io, layout, "DATA-SPDIS", list; kw..., modelnam1 = name, paknam1 = npfname, modelnam2 = name, paknam2 = npfname, auxtxt = aux)
    return nothing
end

"""
    cell_saturation(m) -> Vector{Float64}

The saturation NPF holds for each reduced node of model `m` (a `GwfModel` or a
`ModelView`; gwf-npf.f90 `this%sat`, T6.10): for convertible cells the value of the last
formulation (`cf_default_flow`: `thksat` of the heads of the last outer iteration, 0 for
a dry cell; the smoothed saturation with Newton), for confined cells the initial
saturation (`npf_ar`: 1, or the THICKSTRT saturation of the starting head).
"""
function cell_saturation(m::Union{GwfModel, ModelView})
    mm = _vmodel(m)
    rng = _vrange(m)
    cv = mm.npf.cv
    return isnothing(cv) ? mm.setup.properties.sat0[rng] : Float64.(Array(cv.sat))[rng]
end

"""
    write_sat(io, layout, m; kw...)

The DATA-SAT record of the budget file (gwf-npf.f90 `sav_sat`, NPF SAVE_SATURATION; T6.10):
a list with one entry per reduced node (`id1 = id2` its user node, `q = 0`, auxiliary
`sat`, `cell_saturation`), source and destination the model and its NPF package.
"""
function write_sat(io::IO, layout::OutputLayout, m::Union{GwfModel, ModelView}; kw...)
    spec = _vspec(m)
    conn = _vconn(m)
    nodeu = Int32.(conn.nodeuser)
    list = BudgetList(nodeu, copy(nodeu), zeros(Int(conn.nodes)), permutedims(cell_saturation(m)))
    name = uppercase(spec.name)
    npfname = uppercase(_npf_package_name(spec))
    write_budget_list(io, layout, "DATA-SAT", list; kw..., modelnam1 = name, paknam1 = npfname, modelnam2 = name, paknam2 = npfname, auxtxt = [lpad("sat", 16)])
    return nothing
end

# The name of the model's NPF package (name file PACKAGES block; "NPF" by default).
function _npf_package_name(spec::GwfSpec)
    k = findfirst(p -> uppercase(p.ftype) == "NPF6", spec.packages)
    return (isnothing(k) || isempty(spec.packages[k].name)) ? "NPF" : spec.packages[k].name
end

# ---------------------------------------------------------------------------------------
# Device path (T6.10)
# ---------------------------------------------------------------------------------------

# Whether DATA-SPDIS is written from the device values: always in Float64. In `:single` only
# for a model alone in its solution without convertible cells (T6.10); the others keep the
# Float64 arithmetic of the host version in the budget file (T9.2: the file is unchanged),
# while a `FlowField` has the Float32 values of the device.
_spdis_on_device(m) = eltype(m) === Float64 || (m isa GwfModel && isnothing(m.npf.cv))

# The face of a connection (`thksatnm`), chosen once on the host (`_spdis_face`).
const _FACE_VERTICAL = Int8(0)   # the area is HWVA
const _FACE_CONSTANT = Int8(1)   # both cells confined: the area is constant
const _FACE_MEAN = Int8(2)       # mean of the two saturated thicknesses
const _FACE_STAGGERED = Int8(3)  # the same within the overlap of the cells (`ihc` 2)
const _FACE_UPSTREAM = Int8(4)   # NEWTON: the saturated thickness of the upstream cell

function _spdis_face(ihc, ictn, ictm, newton::Bool, cv)
    ihc == 0 && return _FACE_VERTICAL
    (isnothing(cv) || (ictn == 0 && ictm == 0)) && return _FACE_CONSTANT
    newton && return _FACE_UPSTREAM
    return ihc == 2 ? _FACE_STAGGERED : _FACE_MEAN
end

# HWVA, times the constant height of `_FACE_CONSTANT`.
_spdis_area(face, hwva, ihc, topn, topm, botn, botm) =
    face == _FACE_CONSTANT ? hwva * _thksatnm(1, 1, 0, 0, false, ihc, 0.0, 0.0, 1.0, 1.0, topn, topm, botn, botm) : hwva

"""
    SpdisDevice(m::Union{GwfModel, ModelView})

The data of `calc_spdis` for model `m` on its device, in the state precision `T`, built once
on the host in Float64 (`_spdis_coefficients!`; the weights depend only on the geometry):

- per CSR position of the rows of the model (`ii - base` for entry `ii` of the solution's
  CSR): `face` (`_FACE_*`), the weight `cx` (vertical: `cz`) and `cy` of the connection and
  `area` (HWVA; times the face height when that is constant);
- per node `den`, and the result `out` `(3, nodes)`;
- `edges` (T9.2; `nothing` without exchanges): the exchange connections by node
  (`ptr`), with `face`, `cx`, `cy`, `area` as above, `sgn`, `pos`, `g1`, `g2` of `_SpdisEdge`
  and `dr`;
- `z` (T9.2; `nothing` without convertible cells), the elevations and references that
  compare two cells, `dr[ii - base]` being added to those of the neighbour. In Float64 they
  are absolute, as in MF6 (`r`; `top` and `bot` for staggered connections; `dr` empty). In
  Float32 they are offsets from the reference of the cell (`dr` the difference of the two
  references, `r` empty). An empty array stands for zeros.

`off` is the first node of the model in the solution minus one. T9.6: the cells whose specific discharge is only rounding get that of
MF6 (`_spdis_as_mf6!`).
"""
struct SpdisDevice{F, V, M, E, Z}
    face::F
    cx::V
    cy::V
    area::V
    den::V
    out::M
    edges::E
    z::Z
    off::Int32
    base::Int32
end

function SpdisDevice(m::Union{GwfModel, ModelView})
    conn = _vconn(m)
    spec = _vspec(m)
    mm = _vmodel(m)
    cv = mm.npf.cv
    T = eltype(mm)
    absolute = T === Float64
    off = _voffset(m)
    base = Int(mm.conn.ia[off + 1]) - 1
    nodes = Int(conn.nodes)
    # The merged CSR has the exchange connections in the rows of the model.
    nja = Int(mm.conn.ia[off + nodes + 1]) - 1 - base
    position(ii) = m isa ModelView ? Int(m.part.jamap[ii]) - base : ii
    ictu = _mf6_icelltype(spec.npf)
    r = _vsetup(m).r
    face = zeros(Int8, nja)
    cx, cy, area, den = zeros(nja), zeros(nja), zeros(nja), zeros(nodes)
    dr = zeros(isnothing(cv) || absolute ? 0 : nja)
    edges = m isa ModelView ? _spdis_edges(m) : _SpdisEdge[]
    eptr = _edge_lookup(edges, nodes)
    ne = length(edges)
    # The weights of the edges after those of the rows (`nja + k` for edge `k`).
    resize!(cx, nja + ne)
    resize!(cy, nja + ne)
    fill!(view(cx, (nja + 1):(nja + ne)), 0.0)
    fill!(view(cy, (nja + 1):(nja + ne)), 0.0)
    nix, niy, di, diz = Float64[], Float64[], Float64[], Float64[]
    hor, ver = Int[], Int[]
    wix, wiy, bix, biy = Float64[], Float64[], Float64[], Float64[]
    cells = _spdis_cells(spec.dis)
    for n in 1:nodes
        empty!(nix); empty!(niy); empty!(di); empty!(diz); empty!(hor); empty!(ver)
        for ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
            mn = Int(conn.ja[ii])
            jj = Int(conn.jas[ii])
            ih = Int(conn.ihc[jj])
            p = position(ii)
            _, dltot = _xt3d_connection_vector(conn, n, mn, true, ih, jj)
            cl1, cl2 = mn < n ? (conn.cl2[jj], conn.cl1[jj]) : (conn.cl1[jj], conn.cl2[jj])
            d = dltot * cl1 * (1.0 / (cl1 + cl2))
            face[p] = _spdis_face(ih, ictu[conn.nodeuser[n]], ictu[conn.nodeuser[mn]], spec.newton, cv)
            area[p] = _spdis_area(face[p], conn.hwva[jj], ih, conn.top[n], conn.top[mn], conn.bot[n], conn.bot[mn])
            isempty(dr) || (dr[p] = r[mn] - r[n])
            if ih == 0
                push!(diz, d)
                push!(ver, p)
            else
                xn, yn, _ = _connection_normal(conn, n, mn, ih, jj)
                push!(nix, -xn)
                push!(niy, -yn)
                push!(di, d)
                push!(hor, p)
            end
        end
        for k in eptr[n]:(eptr[n + 1] - 1)
            e = edges[k]
            if e.ihc == 0
                push!(diz, e.dist)
                push!(ver, nja + k)
            else
                push!(nix, -e.nx)
                push!(niy, -e.ny)
                push!(di, e.dist)
                push!(hor, nja + k)
            end
        end
        dn = _spdis_coefficients!(cx, cy, hor, ver, nix, niy, di, diz, wix, wiy, bix, biy)
        den[n] = _spdis_as_mf6!(dn, cx, cy, hor, nix, niy, di, conn, spec.dis, cells, n)
    end
    backend = mm.backend
    dev(a) = _device_copy(backend, a)
    c = mm.conn
    de = nothing
    if ne > 0
        ef = [_spdis_face(e.ihc, e.ict1, e.ict2, e.newton, cv) for e in edges]
        ea = [_spdis_area(f, e.hwva, e.ihc, c.top[e.g1], c.top[e.g2], c.bot[e.g1], c.bot[e.g2]) for (f, e) in zip(ef, edges)]
        rx = mm.setup.r
        de = (;
            ptr = dev(Int32.(eptr)), face = dev(ef), cx = dev(T.(cx[(nja + 1):end])), cy = dev(T.(cy[(nja + 1):end])), area = dev(T.(ea)),
            sgn = dev(T[e.sgn for e in edges]), pos = dev(Int32[e.pos for e in edges]), g1 = dev(Int32[e.g1 for e in edges]),
            g2 = dev(Int32[e.g2 for e in edges]), dr = dev(T[absolute ? 0.0 : rx[e.g2] - rx[e.g1] for e in edges]),
        )
    end
    z = nothing
    if !isnothing(cv)
        staggered = any(==(_FACE_STAGGERED), face) || (ne > 0 && any(==(_FACE_STAGGERED), ef))
        none = dev(T[])
        z = (;
            r = absolute ? dev(T.(mm.setup.r)) : none, dr = dev(T.(dr)),
            top = !staggered ? none : absolute ? dev(T.(c.top)) : cv.topoff,
            bot = !staggered ? none : absolute ? dev(T.(c.bot)) : cv.botoff,
        )
    end
    resize!(cx, nja)
    resize!(cy, nja)
    return SpdisDevice(
        dev(face), dev(T.(cx)), dev(T.(cy)), dev(T.(area)), dev(T.(den)), KernelAbstractions.zeros(backend, T, 3, nodes), de, z,
        Int32(off), Int32(base),
    )
end

@inline _or_zero(a, i) = length(a) == 0 ? zero(eltype(a)) : @inbounds a[i]

# The area of face `f` between the cells `n` and `m` (`thksatnm` with convertible cells),
# `a` its HWVA or constant area; `dr` moves `m` to the frame of `n` (`SpdisDevice.z`).
@inline _face_area(f, a, ::Nothing, z, h, n, m, dr) = a
@inline function _face_area(f, a::T, cv, z, h, n, m, dr) where {T}
    f <= _FACE_CONSTANT && return a
    return @inbounds begin
        sn, sm = cv.sat[n], cv.sat[m]
        if f == _FACE_UPSTREAM
            up = h[n] + _or_zero(z.r, n) > h[m] + _or_zero(z.r, m) + dr
            a * (up ? sn * cv.thk[n] : sm * cv.thk[m])
        elseif f == _FACE_STAGGERED
            tn, bn, tm, bm = z.top[n], z.bot[n], z.top[m] + dr, z.bot[m] + dr
            a * (T(0.5) * (staggered_thkfrac(tn, bn, sn, tm, bm) + staggered_thkfrac(tm, bm, sm, tn, bn)))
        else
            a * (T(0.5) * (sn * cv.thk[n] + sm * cv.thk[m]))
        end
    end
end

@inline _face_dr(::Nothing, p, T) = zero(T)
@inline _face_dr(z, p, T) = _or_zero(z.dr, p)

# The velocities of the edges of node `n` added to `(vx, vy, vz)`.
@inline _spdis_edge_sum(::Nothing, n, v, flowja, ibound, cv, z, h) = v
@inline function _spdis_edge_sum(e, n, (vx, vy, vz), flowja, ibound, cv, z, h)
    T = typeof(vx)
    @inbounds for k in e.ptr[n]:(e.ptr[n + 1] - Int32(1))
        q = e.sgn[k] * flowja[e.pos[k]]
        g1, g2 = e.g1[k], e.g2[k]
        if e.face[k] == _FACE_VERTICAL
            vz += e.cx[k] * (q / e.area[k])
        else
            a = (ibound[g1] == Int32(0) || ibound[g2] == Int32(0)) ? zero(T) : _face_area(e.face[k], e.area[k], cv, z, h, g1, g2, e.dr[k])
            vi = a > zero(T) ? q / a : zero(T)
            vx += e.cx[k] * vi
            vy += e.cy[k] * vi
        end
    end
    return vx, vy, vz
end

# `calc_spdis` for node `n` of the model with the weights of `SpdisDevice`: the velocities of
# the connections (horizontal: flow over the saturated face area, 0 next to an inactive
# cell; vertical: flow, positive upward, over the cell area) weighted, in the precision of
# `out`: the connections of the model, then the exchanges (MF6's order).
@kernel function spdis_kernel!(
        out, @Const(ia), @Const(ja), exgentry, @Const(face), @Const(cx), @Const(cy), @Const(area), @Const(den), edges,
        off::Int32, base::Int32, @Const(flowja), @Const(ibound), @Const(h), cv, z,
    )
    i = @index(Global)
    T = eltype(out)
    @inbounds begin
        n = Int32(i) + off
        vx = zero(T)
        vy = zero(T)
        vz = zero(T)
        for ii in (ia[n] + Int32(1)):(ia[n + 1] - Int32(1))
            _is_exchange(exgentry, ii) && continue
            m = ja[ii]
            p = ii - base
            f = face[p]
            if f == _FACE_VERTICAL
                q = n > m ? -flowja[ii] : flowja[ii]
                vz += cx[p] * (q / area[p])
            else
                a = (ibound[n] == Int32(0) || ibound[m] == Int32(0)) ? zero(T) : _face_area(f, area[p], cv, z, h, n, m, _face_dr(z, p, T))
                vi = a > zero(T) ? flowja[ii] / a : zero(T)
                vx += cx[p] * vi
                vy += cy[p] * vi
            end
        end
        vx, vy, vz = _spdis_edge_sum(edges, i, (vx, vy, vz), flowja, ibound, cv, z, h)
        dn = den[i]
        if dn != zero(T)
            vx /= dn
            vy /= dn
        end
        out[1, i] = vx
        out[2, i] = vy
        out[3, i] = vz
    end
end

"""
    specific_discharge!(sd::SpdisDevice, m::Union{GwfModel, ModelView}) -> sd.out

`specific_discharge` on the device (T6.10; T9.2: any model): `spdis_kernel!`, one work item
per node of the model `sd` was built for, from the flows, IBOUND, heads and saturations of
the last `calc_flows!`. Returns the device array `(3, nodes)`.
"""
function specific_discharge!(sd::SpdisDevice, m::Union{GwfModel, ModelView})
    mm = _vmodel(m)
    spdis_kernel!(get_backend(mm.flowja), _WG)(
        sd.out, mm.csr.ia, mm.csr.ja, mm.exgentry, sd.face, sd.cx, sd.cy, sd.area, sd.den, sd.edges, sd.off, sd.base,
        mm.flowja, mm.ibound, mm.h, mm.npf.cv, sd.z; ndrange = Int(_vconn(m).nodes),
    )
    return sd.out
end
