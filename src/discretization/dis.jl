# Structured grid (DIS) → Connectivity (host only).
#
# Ports MF6 6.8.2:
# - Dis.f90 `source_dimensions` (NLAY/NROW/NCOL checks) and `grid_finalize`: active node
#   count, "no active nodes" and cell thickness checks, `nodereduced`/`nodeuser`,
#   `cellx`/`celly`, and the reduced `top`, `bot`, `area`, `xc`, `yc`. The top of a cell in
#   layer k > 1 is the bottom of layer k - 1 in the same column, whatever that cell's
#   IDOMAIN.
# - Connections.f90 `disconnections`: the CSR structure (rows in user node order; per row
#   the diagonal, then up, back (row i - 1), left, right, front (row i + 1), down) and the
#   symmetric arrays `ihc`, `cl1`, `cl2`, `hwva`, `anglex` (right, front and down
#   connections of each cell in user node order, which is the `jas` order). Vertical
#   connections skip pass-through cells (IDOMAIN < 0) and stop at excluded cells
#   (IDOMAIN = 0); `cl1`/`cl2` of a vertical connection are half the thickness of the two
#   connected cells, so the pass-through cells in between do not add to the distance.
#
# T7.2: with `DisSpec.spherical` (a ModflowGPU extension, `SphericalGeometry`) the cell
# areas, face widths and distances are those of a latitude-longitude grid on a sphere
# (`_SphereGeometry`), the values an MF6 DISU grid with the same cells would be given
# (AREA, CL12, HWVA; Disu.f90 / Connections.f90 `disuconnections` use them as read). The
# structure (`ia`, `ja`, `ihc`, `anglex`, `xc`, `yc` in degrees) is that of DIS. Without
# it (`_PlaneGeometry`) every value is computed as before, bit for bit.
#
# MF6 builds the rows with a `sparsematrix` and then `fillisym`/`filljas`; here the rows
# are built directly in two passes (count, fill), which gives the same arrays (the
# neighbours are added in increasing reduced node order) in O(nodes) time and without
# per-row allocations, for grids with 1e8 cells.

# Fortran `1PG24.15` (the number format of MF6's thickness error message).
function _fortran_1pg(x::Float64; w::Int = 24, d::Int = 15)
    a = abs(x)
    s = if a == 0
        @sprintf("%.*f", d - 1, x) * "    "
    else
        # G editing uses F when 0.1 <= |x| < 10^d after rounding to d significant digits.
        e = floor(Int, log10(parse(Float64, @sprintf("%.*E", d - 1, a)))) + 1
        # F editing: d significant digits; E editing with the 1P scale factor: d decimals.
        0 <= e <= d ? @sprintf("%#.*f", d - e, x) * "    " : @sprintf("%.*E", d, x)
    end
    return lpad(s, w)
end

"""
    check_dis_grid(dis::DisSpec)

MF6's setup-time checks of a DIS grid (Dis.f90 `source_dimensions`, `grid_finalize`):
NLAY, NROW, NCOL ≥ 1, at least one cell with IDOMAIN > 0, and a positive thickness for
every cell with IDOMAIN > 0. Throws an `MF6InputError` (for `dis.file`) with MF6's
messages, all thickness errors in one message. Array shapes that do not match the
dimensions, and a spherical geometry (T7.2) outside ±90° of latitude or wider than 360°
of longitude, are an `ArgumentError`.
"""
function check_dis_grid(dis::DisSpec)
    file = isempty(dis.file) ? "DIS" : dis.file
    errors = String[]
    for (name, v) in (("NLAY", dis.nlay), ("NROW", dis.nrow), ("NCOL", dis.ncol))
        v < 1 && push!(errors, "$name was not specified or was specified incorrectly.")
    end
    isempty(errors) || throw(MF6InputError(file, 0, join(errors, "\n")))
    ncol, nrow, nlay = Int(dis.ncol), Int(dis.nrow), Int(dis.nlay)
    size(dis.delr) == (ncol,) || throw(ArgumentError("DisSpec: size(delr) = $(size(dis.delr)), expected ($ncol,)"))
    size(dis.delc) == (nrow,) || throw(ArgumentError("DisSpec: size(delc) = $(size(dis.delc)), expected ($nrow,)"))
    size(dis.top) == (ncol, nrow) || throw(ArgumentError("DisSpec: size(top) = $(size(dis.top)), expected ($ncol, $nrow)"))
    for (name, a) in (("botm", dis.botm), ("idomain", dis.idomain))
        size(a) == (ncol, nrow, nlay) || throw(ArgumentError("DisSpec: size($name) = $(size(a)), expected ($ncol, $nrow, $nlay)"))
    end
    if !any(>(0), dis.idomain)
        throw(
            MF6InputError(
                file, 0,
                "Model does not have any active nodes. Ensure IDOMAIN array has some values greater than zero.",
            ),
        )
    end
    for k in 1:nlay, i in 1:nrow, j in 1:ncol
        dis.idomain[j, i, k] < 1 && continue
        top = k > 1 ? dis.botm[j, i, k - 1] : dis.top[j, i]
        bot = dis.botm[j, i, k]
        if top - bot <= 0.0
            push!(errors, "CELL ($k,$i,$j) THICKNESS <= 0. TOP, BOT: " * _fortran_1pg(top) * _fortran_1pg(bot))
        end
    end
    isempty(errors) || throw(MF6InputError(file, 0, join(errors, "\n")))
    isnothing(dis.spherical) || _spherical_edges(dis)
    return nothing
end

# Plane geometry of a DIS grid (Dis.f90 `grid_finalize`, Connections.f90
# `disconnections`): the cell area, and `(cl1, cl2, hwva)` of the connections to the right
# (column j + 1) and to the front (row i + 1) of cell (j, i).
struct _PlaneGeometry
    delr::Vector{Float64}
    delc::Vector{Float64}
end
@inline _cell_area(g::_PlaneGeometry, j, i) = g.delr[j] * g.delc[i]
@inline _right_face(g::_PlaneGeometry, j, i) = (0.5 * g.delr[j], 0.5 * g.delr[j + 1], g.delc[i])
@inline _front_face(g::_PlaneGeometry, j, i) = (0.5 * g.delc[i], 0.5 * g.delc[i + 1], g.delr[j])

# Spherical geometry (T7.2, `SphericalGeometry`): per column the width in radians, per row
# the cosine of the centre latitude, the height in radians, the cosine of the latitude of
# its edge with row i + 1 and `sin φn − sin φs` (as `2 sin(Δφ/2) cos φc`, without
# cancellation for small cells).
struct _SphereGeometry
    radius::Float64
    dlon::Vector{Float64}
    dlat::Vector{Float64}
    coscentre::Vector{Float64}
    cosedge::Vector{Float64}
    band::Vector{Float64}
end

# Latitudes of the row edges (`edge[i]`, `edge[i + 1]` bound row i), with the checks of the
# spherical geometry (`ArgumentError`): radius, latitudes within ±90° (rounding of the sum
# of DELC up to 1e-9° is clamped), at most 360° of longitude.
function _spherical_edges(dis::DisSpec)
    g = dis.spherical
    ctx = "DisSpec: spherical geometry"
    (isfinite(g.radius) && g.radius > 0) || throw(ArgumentError("$ctx: radius = $(g.radius) must be finite and greater than zero"))
    isfinite(g.latitude) || throw(ArgumentError("$ctx: latitude = $(g.latitude) is not finite"))
    nrow = Int(dis.nrow)
    edge = Vector{Float64}(undef, nrow + 1)
    edge[1] = g.latitude
    for i in 1:nrow
        edge[i + 1] = g.northward ? edge[i] + dis.delc[i] : edge[i] - dis.delc[i]
    end
    tol = 1.0e-9
    for (i, x) in enumerate(edge)
        abs(x) <= 90.0 + tol || throw(
            ArgumentError(
                "$ctx: the $(i == 1 ? "outer edge of row 1" : i > nrow ? "outer edge of row $nrow" : "edge of rows $(i - 1) and $i") lies at latitude $x; the rows must lie within -90 and 90 degrees (latitude = $(g.latitude), DELC in degrees)",
            ),
        )
        edge[i] = clamp(x, -90.0, 90.0)
    end
    span = sum(dis.delr)
    span <= 360.0 + tol || throw(ArgumentError("$ctx: the columns span $span degrees of longitude (sum of DELR); at most 360"))
    return edge
end

function _SphereGeometry(dis::DisSpec)
    edge = _spherical_edges(dis)
    nrow = Int(dis.nrow)
    coscentre = [cosd(0.5 * (edge[i] + edge[i + 1])) for i in 1:nrow]
    band = [2.0 * sind(0.5 * dis.delc[i]) * coscentre[i] for i in 1:nrow]
    cosedge = [cosd(edge[i + 1]) for i in 1:nrow]
    return _SphereGeometry(dis.spherical.radius, deg2rad.(dis.delr), deg2rad.(dis.delc), coscentre, cosedge, band)
end
@inline _cell_area(g::_SphereGeometry, j, i) = g.radius * g.radius * g.dlon[j] * g.band[i]
# East–west: the face is the meridian arc of the row; the distances are half the width of
# each cell along the parallel through the row's centre.
@inline function _right_face(g::_SphereGeometry, j, i)
    h = 0.5 * g.radius * g.coscentre[i]
    return (h * g.dlon[j], h * g.dlon[j + 1], g.radius * g.dlat[i])
end
# North–south: the face is the parallel arc of the shared edge; the distances are half the
# meridian arc of each row.
@inline _front_face(g::_SphereGeometry, j, i) =
    (0.5 * g.radius * g.dlat[i], 0.5 * g.radius * g.dlat[i + 1], g.radius * g.cosedge[i] * g.dlon[j])

# Reduced node of the first cell above (`step = -1`) or below (`step = 1`) cell (j, i, k)
# that is not a pass-through cell: > 0 for a connected cell, 0 for none (an excluded cell
# stops the search, as does the edge of the grid when only pass-through cells follow).
# Connections.f90 `disconnections`, "Up direction" / "Down direction".
@inline function _dis_vertical_neighbour(nr3::AbstractArray{Int32, 3}, j, i, k, step)
    nlay = size(nr3, 3)
    kk = k + step
    while 1 <= kk <= nlay
        mr = nr3[j, i, kk]
        mr >= 0 && return mr
        kk += step
    end
    return Int32(0)
end

"""
    build_connectivity(dis::DisSpec) -> Connectivity

The reduced nodes, cell geometry and connectivity of a structured grid, as MF6's
Dis.f90 `grid_finalize` and Connections.f90 `disconnections` build them, after the
grid checks of `check_dis_grid`. With `dis.spherical` (a [`SphericalGeometry`](@ref),
T7.2) the areas, face widths and distances are those of the sphere; the structure is the
same.
"""
function build_connectivity(dis::DisSpec)
    check_dis_grid(dis)
    geom = isnothing(dis.spherical) ? _PlaneGeometry(dis.delr, dis.delc) : _SphereGeometry(dis)
    return _dis_connectivity(dis, geom)
end

function _dis_connectivity(dis::DisSpec, geom::Union{_PlaneGeometry, _SphereGeometry})
    ncol, nrow, nlay = Int(dis.ncol), Int(dis.nrow), Int(dis.nlay)
    delr, delc = dis.delr, dis.delc
    nodereduced, nodeuser = reduced_numbering(vec(dis.idomain))
    nodes = length(nodeuser)
    nodesuser = length(nodereduced)
    nr3 = reshape(nodereduced, ncol, nrow, nlay)

    # Cell centres (Dis.f90 `grid_finalize`): row numbers increase in the -y direction.
    cellx = Vector{Float64}(undef, ncol)
    celly = Vector{Float64}(undef, nrow)
    cellx[1] = 0.5 * delr[1]
    for j in 2:ncol
        cellx[j] = cellx[j - 1] + 0.5 * delr[j - 1] + 0.5 * delr[j]
    end
    celly[nrow] = 0.5 * delc[nrow]
    for i in (nrow - 1):-1:1
        celly[i] = celly[i + 1] + 0.5 * delc[i + 1] + 0.5 * delc[i]
    end

    # Reduced cell arrays.
    top = Vector{Float64}(undef, nodes)
    bot = Vector{Float64}(undef, nodes)
    area = Vector{Float64}(undef, nodes)
    xc = Vector{Float64}(undef, nodes)
    yc = Vector{Float64}(undef, nodes)
    for k in 1:nlay, i in 1:nrow, j in 1:ncol
        nr = nr3[j, i, k]
        nr <= 0 && continue
        top[nr] = k > 1 ? dis.botm[j, i, k - 1] : dis.top[j, i]
        bot[nr] = dis.botm[j, i, k]
        area[nr] = _cell_area(geom, j, i)
        xc[nr] = cellx[j]
        yc[nr] = celly[i]
    end

    # Pass 1: entries per row (diagonal included) and the number of upper-triangle entries.
    ia = Vector{Int32}(undef, nodes + 1)
    ia[1] = 1
    njas = 0
    for k in 1:nlay, i in 1:nrow, j in 1:ncol
        nr = nr3[j, i, k]
        nr <= 0 && continue
        nlower = Int(k > 1 && _dis_vertical_neighbour(nr3, j, i, k, -1) > 0) +
            Int(i > 1 && nr3[j, i - 1, k] > 0) + Int(j > 1 && nr3[j - 1, i, k] > 0)
        nupper = Int(j < ncol && nr3[j + 1, i, k] > 0) + Int(i < nrow && nr3[j, i + 1, k] > 0) +
            Int(k < nlay && _dis_vertical_neighbour(nr3, j, i, k, 1) > 0)
        njas += nupper
        rowlen = ia[nr] + 1 + nlower + nupper
        rowlen <= typemax(Int32) || throw(ArgumentError("more than typemax(Int32) - 1 matrix entries"))
        ia[nr + 1] = rowlen
    end
    nja = Int(ia[nodes + 1]) - 1
    @assert nja == nodes + 2 * njas

    # Pass 2: `ja`, and the symmetric arrays in `jas` order (right, front, down per cell).
    ja = Vector{Int32}(undef, nja)
    jas = Vector{Int32}(undef, nja)
    ihc = Vector{Int32}(undef, njas)
    cl1 = Vector{Float64}(undef, njas)
    cl2 = Vector{Float64}(undef, njas)
    hwva = Vector{Float64}(undef, njas)
    anglex = Vector{Float64}(undef, njas)
    angle_front = 3.0 / 2.0 * Float64(pi)  # Connections.f90: DTHREE / DTWO * DPI
    isympos = Int32(0)
    for k in 1:nlay, i in 1:nrow, j in 1:ncol
        nr = nr3[j, i, k]
        nr <= 0 && continue
        ii = ia[nr]
        ja[ii] = nr
        jas[ii] = 0
        # Lower triangle: `jas` is filled below, from the transposed entry.
        for mr in (
                k > 1 ? _dis_vertical_neighbour(nr3, j, i, k, -1) : Int32(0),
                i > 1 ? nr3[j, i - 1, k] : Int32(0),
                j > 1 ? nr3[j - 1, i, k] : Int32(0),
            )
            mr > 0 || continue
            ii += Int32(1)
            ja[ii] = mr
        end
        # Upper triangle (Connections.f90 `disconnections`, "Fill symmetric
        # discretization arrays").
        if j < ncol && (mr = nr3[j + 1, i, k]) > 0  # right
            ii += Int32(1)
            isympos += Int32(1)
            ja[ii] = mr
            jas[ii] = isympos
            ihc[isympos] = 1
            cl1[isympos], cl2[isympos], hwva[isympos] = _right_face(geom, j, i)
            anglex[isympos] = 0.0
        end
        if i < nrow && (mr = nr3[j, i + 1, k]) > 0  # front
            ii += Int32(1)
            isympos += Int32(1)
            ja[ii] = mr
            jas[ii] = isympos
            ihc[isympos] = 1
            cl1[isympos], cl2[isympos], hwva[isympos] = _front_face(geom, j, i)
            anglex[isympos] = angle_front
        end
        if k < nlay && (mr = _dis_vertical_neighbour(nr3, j, i, k, 1)) > 0  # down
            ii += Int32(1)
            isympos += Int32(1)
            ja[ii] = mr
            jas[ii] = isympos
            ihc[isympos] = 0
            cl1[isympos] = 0.5 * (top[nr] - bot[nr])
            cl2[isympos] = 0.5 * (top[mr] - bot[mr])
            hwva[isympos] = _cell_area(geom, j, i)
            anglex[isympos] = 0.0
        end
        @assert ii == ia[nr + 1] - 1
    end

    # Transposed positions (Connections.f90 `fillisym`) and the lower half of `jas`
    # (`filljas`).
    isym = fill_isym!(Vector{Int32}(undef, nja), ia, ja)
    for n in 1:nodes, ii in (ia[n] + 1):(ia[n + 1] - 1)
        ja[ii] < n && (jas[ii] = jas[isym[ii]])
    end

    return Connectivity(
        Int32(nodes), Int32(nodesuser), Int32(nja), Int32(njas), nodeuser, nodereduced,
        ia, ja, isym, jas, ihc, cl1, cl2, hwva, anglex, top, bot, area, xc, yc, :dis,
    )
end
