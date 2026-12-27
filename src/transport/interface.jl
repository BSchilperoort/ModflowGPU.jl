# The interface models of GWT6-GWT6 exchanges (T9.10): the host part, in Float64.
#
# In MF6 6.8.2 the terms of a GWT-GWT exchange always come from interface models, also without XT3D (exg-gwtgwt.f90:
# `use_interface_model` is true). In serial each exchange has two (ConnectionBuilder.f90), one per side: the cells near the exchange, of the
# owner and of the models beyond it, as one DISU grid in global coordinates. Its ADV and DSP compute the connections of the exchange, and with
# TVD, UTVD or XT3D in the owner also those from the exchange cells of the owner to their neighbours in it; the owner leaves those out (its
# connection mask). Only the rows of the owner go into the matrix of the solution.
#
# Ports SpatialModelConnection.f90 (`addModelNeighbors`, `maskOwnerConnections`, `validateConnection`), GridConnection.f90
# (`extendConnection`, `addNeighbors`, `sortInterfaceGrid`, `makePrimaryConnections`, `connectNeighborCells`, `fillConnectionDataInternal`,
# `fillConnectionDataFromExchanges`, `createConnectionMask`, `getDiscretization`), GridSorting.f90 with qsort_inline.inc, and GwtGwtConnection.f90
# (`gwtgwtcon_df`, `setGridExtent`, `validateConnection`). These follow MF6 step by step: the grid has only the connections on the paths from
# the exchange, and TVD takes the first of equal inflows in the order of its rows.

"""
    TransportSide

One side of a GWT-GWT exchange as an interface model needs it (host): `spec`, `conn` and the `offset` of the nodes of the model in the solution.
"""
struct TransportSide
    spec::GwtSpec
    conn::Connectivity
    offset::Int32
end

"""
    InterfaceGrid

The grid of one interface model (GridConnection.f90): `exchange` and `side` (1: owned by model 1), `owner` (the model), its `cells` (nodes of the solution, in the
order of the interface model), `conn` (a DISU grid with the cell centres in global coordinates, empty without them), and `mask` per
entry of `conn.ja`: whether the interface model computes the connection.
"""
struct InterfaceGrid
    exchange::Int
    side::Int
    owner::Int
    cells::Vector{Int32}
    conn::Connectivity
    mask::Vector{Bool}
end

# `CellWithNbrsType`: a cell (node of the solution) and the neighbours found from it.
struct _CellTree
    cell::Int32
    neighbors::Vector{_CellTree}
end
_CellTree(cell) = _CellTree(cell, _CellTree[])

# An exchange with its connections by cell: per side the connections of a node of the solution, in order.
struct _HaloExchange
    ex::ExchangeSetup{TransportExchangeSpec}
    at1::Dict{Int32, Vector{Int32}}
    at2::Dict{Int32, Vector{Int32}}
end
function _HaloExchange(ex)
    at1, at2 = Dict{Int32, Vector{Int32}}(), Dict{Int32, Vector{Int32}}()
    for i in eachindex(ex.g1)
        push!(get!(Vector{Int32}, at1, ex.g1[i]), i)
        push!(get!(Vector{Int32}, at2, ex.g2[i]), i)
    end
    return _HaloExchange(ex, at1, at2)
end

# `addModelNeighbors` for the depths that occur (1 and 2): the exchange itself, then those of the owner, then those of the neighbour to other models.
function _halo_exchanges(exchanges, ie, owner, depth)
    out = [ie]
    depth < 2 && return out
    ex = exchanges[ie]
    neighbor = ex.m1 == owner ? ex.m2 : ex.m1
    for (model, mask) in ((owner, owner), (neighbor, neighbor))
        for (i, e) in enumerate(exchanges)
            other = e.m1 == model ? e.m2 : e.m2 == model ? e.m1 : 0
            (other == 0 || other == mask) && continue
            i in out || push!(out, i)
        end
    end
    return out
end

struct _GridBuilder
    sides::Vector{TransportSide}
    model::Vector{Int32}  # the model of each node of the solution
    halo::Vector{_HaloExchange}
    owner::Int
end

# `addNeighbors`. `interior`: from the exchange back into the owner.
function _add_neighbors!(b::_GridBuilder, t::_CellTree, depth::Int, mask::Int32, interior::Bool)
    depth < 2 && return t
    k = b.model[t.cell]
    s = b.sides[k]
    add(g) = g == mask || push!(t.neighbors, _CellTree(g))
    n = t.cell - s.offset
    for ii in (s.conn.ia[n] + 1):(s.conn.ia[n + 1] - 1)
        add(s.conn.ja[ii] + s.offset)
    end
    for h in b.halo  # `addRemoteNeighbors`
        h.ex.m1 == k && foreach(i -> add(h.ex.g2[i]), get(h.at1, t.cell, Int32[]))
        h.ex.m2 == k && foreach(i -> add(h.ex.g1[i]), get(h.at2, t.cell, Int32[]))
    end
    depth -= 1
    for nb in t.neighbors
        # As in MF6 the depth stays smaller for the neighbours after this one.
        interior && k == b.owner && b.model[nb.cell] != b.owner && (depth -= 1)
        _add_neighbors!(b, nb, depth, t.cell, interior)
    end
    return t
end

_visit(f, t::_CellTree) = (f(t.cell); foreach(nb -> _visit(f, nb), t.neighbors))

# `lessThan` of GridSorting.f90.
function _sorts_before(a, b)
    close(x, y) = x == y || abs(x - y) <= 10 * eps(Float64) * max(abs(x), abs(y))
    close(a[3], b[3]) || return a[3] > b[3]
    close(a[2], b[2]) || return a[2] > b[2]
    close(a[1], b[1]) || return a[1] < b[1]
    return false
end

# qsort_inline.inc: the order of cells at the same place depends on it.
function _grid_sort!(a::Vector{Int32}, xyz)
    threshold = 8
    n = length(a)
    less(i, j) = _sorts_before(xyz[a[i]], xyz[a[j]])
    swap(i, j) = (a[i], a[j]) = (a[j], a[i])
    if n > threshold
        low, high = 1, n
        stack = Tuple{Int, Int}[]
        while true
            mid = (low + high) ÷ 2
            less(mid, low) && swap(mid, low)
            if less(high, mid)
                swap(high, mid)
                less(mid, low) && swap(mid, low)
            end
            left, right = low + 1, high - 1
            while true
                while less(left, mid)
                    left += 1
                end
                while less(mid, right)
                    right -= 1
                end
                if left < right
                    swap(left, right)
                    mid = mid == left ? right : mid == right ? left : mid
                    left += 1
                    right -= 1
                else
                    if left == right
                        left += 1
                        right -= 1
                    end
                    break
                end
            end
            sr, sl = right - low, high - left
            if sr <= threshold
                if sl <= threshold
                    isempty(stack) && break
                    low, high = pop!(stack)
                else
                    low = left
                end
            elseif sl <= threshold
                high = right
            elseif sr > sl
                push!(stack, (low, right))
                low = left
            else
                push!(stack, (left, high))
                high = right
            end
        end
    end
    left = 1
    for right in 2:min(1 + threshold, n)
        less(right, left) && (left = right)
    end
    left == 1 || swap(left, 1)
    for right in 3:n
        left = right - 1
        less(right, left) || continue
        while less(right, left - 1)
            left -= 1
        end
        hold = a[right]
        copyto!(a, left + 1, a[left:(right - 1)])
        a[left] = hold
    end
    return a
end

_has_centres(s::TransportSide) = length(s.conn.xc) == s.conn.nodes

# `con%ianglex`: the grid has the angles of its connections.
_has_angles(dis::AbstractDisSpec) = !(dis isa DisuSpec) || !isnothing(dis.angldegx)

_high_order(scheme::Symbol) = scheme in (:tvd, :utvd)

"""
    interface_xt3d(ex::TransportExchangeSpec, owner::GwtSpec) -> Symbol

The XT3D of an interface model (`gwtgwtcon_df`): that of the DSP6 package of its owner. MF6 6.8.2 replaces the option of the exchange
(DSP_XT3D_OFF, DSP_XT3D_RHS) with it, so that has no effect on the results; it only counts in the checks of the input.
"""
interface_xt3d(ex::TransportExchangeSpec, owner::GwtSpec) = isnothing(owner.dsp) ? :none : owner.dsp.xt3d

# `setGridExtent`: the stencil depths into the owner and across the exchange.
function _stencil_depths(ex::TransportExchangeSpec, owner::GwtSpec)
    int = exg = 1
    if !isnothing(owner.adv) && _high_order(ex.adv_scheme)
        exg = 2
        _high_order(owner.adv.scheme) && (int = 2)
    end
    interface_xt3d(ex, owner) in (:none, :off) || (int = exg = 2)
    return int, exg
end

"""
    interface_grid(sides, model, exchanges, halo, ie, side) -> InterfaceGrid

The grid of the interface model on `side` (1 or 2) of exchange `ie` of `exchanges` (`ExchangeSetup`s), with the mask of `createConnectionMask`. `model`:
the model of each node of the solution; `halo`: an `_HaloExchange` per exchange.
"""
function interface_grid(sides::Vector{TransportSide}, model::Vector{Int32}, exchanges, halo::Vector{_HaloExchange}, ie::Integer, side::Integer)
    ex = exchanges[ie]
    owner = side == 1 ? ex.m1 : ex.m2
    int, exg = _stencil_depths(ex.spec, sides[owner].spec)
    near, far = side == 1 ? (ex.g1, ex.g2) : (ex.g2, ex.g1)
    b = _GridBuilder(sides, model, halo[_halo_exchanges(exchanges, ie, owner, exg)], owner)
    boundary = [_add_neighbors!(b, _CellTree(near[i]), max(2 * int - 1, exg), far[i], true) for i in eachindex(near)]
    connected = [_add_neighbors!(b, _CellTree(far[i]), exg, near[i], false) for i in eachindex(near)]
    # `registerInterfaceCells`, `sortInterfaceGrid`.
    index = Dict{Int32, Int32}()
    cells = Int32[]
    register(g) = haskey(index, g) || (push!(cells, g); index[g] = length(cells))
    foreach(t -> _visit(register, t), boundary)
    foreach(t -> _visit(register, t), connected)
    # `icondir`: every model around the interface needs them.
    centres = all(h -> _has_centres(sides[h.ex.m1]) && _has_centres(sides[h.ex.m2]), b.halo)
    xyz = map(cells) do g
        s = sides[model[g]]
        n = g - s.offset
        x, y = centres ? _transform_xy(s.conn.xc[n], s.conn.yc[n], _grid_origin(s.spec.dis)...) : (0.0, 0.0)
        (x, y, 0.5 * (s.conn.top[n] + s.conn.bot[n]))
    end
    order = _grid_sort!(collect(Int32, eachindex(cells)), xyz)
    cells = cells[order]
    foreach(i -> index[cells[i]] = i, eachindex(cells))
    # `makePrimaryConnections`, `connectNeighborCells`: the rows in this order, the diagonal first.
    rows = [Int32[i] for i in eachindex(cells)]
    connect(i, j) = (j in rows[i] || push!(rows[i], j); i in rows[j] || push!(rows[j], i))
    foreach(i -> connect(index[near[i]], index[far[i]]), eachindex(near))
    function connect_tree(t)
        for nb in t.neighbors
            connect(index[t.cell], index[nb.cell])
            connect_tree(nb)
        end
        return nothing
    end
    foreach(connect_tree, boundary)
    foreach(connect_tree, connected)
    conn = _interface_connectivity(b, cells, rows, index, centres ? order : nothing, xyz)
    mask = _interface_mask(b, conn, index, near, far, boundary, int)
    return InterfaceGrid(ie, side, owner, cells, conn, mask)
end

# `fillConnectionDataInternal`, `fillConnectionDataFromExchanges` and `getDiscretization`.
function _interface_connectivity(b::_GridBuilder, cells, rows, index, order, xyz)
    n = length(cells)
    ia = Int32.(cumsum([1; length.(rows)]))
    ja = reduce(vcat, rows)
    nja = length(ja)
    isym, jas = zeros(Int32, nja), zeros(Int32, nja)
    fill_isym!(isym, ia, ja)
    njas = Int(fill_jas!(jas, ia, ja, isym))
    ihc, cl1, cl2, hwva, anglex = zeros(Int32, njas), zeros(njas), zeros(njas), zeros(njas), fill(-999.0, njas)
    for i in 1:n, ii in (ia[i] + 1):(ia[i + 1] - 1)
        j = ja[ii]
        (j > i && b.model[cells[i]] == b.model[cells[j]]) || continue
        s = b.sides[b.model[cells[i]]]
        c, u, v = s.conn, cells[i] - s.offset, cells[j] - s.offset
        k = c.jas[getjaindex(c, u, v)]
        t = jas[ii]
        ihc[t], hwva[t] = c.ihc[k], c.hwva[k]
        cl1[t], cl2[t], anglex[t] = u < v ? (c.cl1[k], c.cl2[k], c.anglex[k]) : (c.cl2[k], c.cl1[k], mod(c.anglex[k] + pi, 2pi))
    end
    for h in b.halo
        d, ianglex = h.ex.spec.data, _exg_aux(h.ex.spec, "ANGLDEGX")
        for e in eachindex(h.ex.g1)
            i, j = get(index, h.ex.g1[e], 0), get(index, h.ex.g2[e], 0)
            (i == 0 || j == 0) && continue
            ii = _row_position(ia, ja, i, j)
            ii == 0 && continue
            t = jas[ii]
            ihc[t], hwva[t] = d.ihc[e], d.hwva[e]
            cl1[t], cl2[t] = i < j ? (d.cl1[e], d.cl2[e]) : (d.cl2[e], d.cl1[e])
            if ianglex > 0
                a = d.auxvar[ianglex, e]
                anglex[t] = (i < j ? a : mod(a + 180.0, 360.0)) * (pi / 180.0)
            end
        end
    end
    percell(f) = Float64[(s = b.sides[b.model[g]]; getfield(s.conn, f)[g - s.offset]) for g in cells]
    xc, yc = isnothing(order) ? (Float64[], Float64[]) : ([xyz[i][1] for i in order], [xyz[i][2] for i in order])
    nodes = collect(Int32, 1:n)
    return Connectivity(
        Int32(n), Int32(n), Int32(nja), Int32(njas), nodes, copy(nodes), ia, ja, isym, jas, ihc, cl1, cl2, hwva, anglex, percell(:top), percell(:bot),
        percell(:area), xc, yc, :disu,
    )
end

# The entry of column `j` in row `i`, or 0.
function _row_position(ia, ja, i, j)
    for ii in ia[i]:(ia[i + 1] - 1)
        ja[ii] == j && return Int(ii)
    end
    return 0
end

# `createConnectionMask`: level 1 for the connections of the exchange, one more for each step into the owner; those of a level up to the depth
# into the owner.
function _interface_mask(b::_GridBuilder, conn::Connectivity, index, near, far, boundary, int::Int)
    level = zeros(Int, conn.nja)
    function set(g, h, l)
        for (i, j) in ((index[g], index[h]), (index[h], index[g]))
            ii = _row_position(conn.ia, conn.ja, i, j)
            (level[ii] == 0 || l < level[ii]) && (level[ii] = l)
        end
        return nothing
    end
    foreach(i -> set(near[i], far[i], 1), eachindex(near))
    function internal(t, l)
        for nb in t.neighbors
            b.model[t.cell] == b.owner && b.model[nb.cell] == b.owner && set(t.cell, nb.cell, l)
            internal(nb, l + 1)
        end
        return nothing
    end
    foreach(t -> internal(t, 2), boundary)
    return Bool[0 < l <= int for l in level]
end

"""
    interface_grids(sides, exchanges) -> (grids, masks)

The interface models of the `exchanges` of a solution in MF6's order (per exchange that of model 1, then that of model 2), and per model the mask of its
connections (per entry of `ja`; `nothing` when it computes them all). As `maskOwnerConnections`: a connection of a model is computed by the first
interface model that has it, and otherwise by the model.
"""
function interface_grids(sides::Vector{TransportSide}, exchanges)
    model = reduce(vcat, (fill(Int32(k), Int(s.conn.nodes)) for (k, s) in enumerate(sides)))
    halo = _HaloExchange[_HaloExchange(ex) for ex in exchanges]
    grids = InterfaceGrid[]
    masks = Union{Nothing, Vector{Bool}}[nothing for _ in sides]
    for ie in eachindex(exchanges), side in (1, 2)
        g = interface_grid(sides, model, exchanges, halo, ie, side)
        s = sides[g.owner]
        for i in 1:Int(g.conn.nodes), ii in (g.conn.ia[i] + 1):(g.conn.ia[i + 1] - 1)
            (g.mask[ii] && model[g.cells[i]] == g.owner && model[g.cells[g.conn.ja[ii]]] == g.owner) || continue
            isnothing(masks[g.owner]) && (masks[g.owner] = fill(true, Int(s.conn.nja)))
            p = getjaindex(s.conn, g.cells[i] - s.offset, g.cells[g.conn.ja[ii]] - s.offset)
            masks[g.owner][p] ? (masks[g.owner][p] = false) : (g.mask[ii] = false)
        end
        push!(grids, g)
    end
    return grids, masks
end

"""
    check_transport_exchanges(sides, exchanges)

MF6's checks of the two models of each exchange when it makes the interface models (ConnectionBuilder.f90; SpatialModelConnection.f90 and
GwtGwtConnection.f90 `validateConnection`; `xt3d_ar`, DisuType `connection_vector`), as `MF6InputError`s.
"""
function check_transport_exchanges(sides::Vector{TransportSide}, exchanges)
    for ex in exchanges
        s, name = ex.spec, ex.name
        file = isempty(s.file) ? "GWT6-GWT6" : s.file
        fail(msg) = throw(MF6InputError(file, 0, msg))
        ex.m1 == ex.m2 && fail("Error (which should never happen): interface model does not support periodic boundary condition")
        a, b = sides[ex.m1], sides[ex.m2]
        errs = String[]
        s.dsp_xt3d === :off || for x in (a, b)
            _has_angles(x.spec.dis) || push!(errs, "XT3D configured on the exchange $name but the discretization in model $(x.spec.name) has no ANGLDEGX specified")
        end
        _throw_errors(file, errs)
        for (field, package) in ((:adv, "ADV"), (:dsp, "DSP"))
            isnothing(getfield(a.spec, field)) == isnothing(getfield(b.spec, field)) ||
                push!(errs, "Cannot connect GWT models in exchange $name because one model is configured with $package and the other one is not")
        end
        _throw_errors(file, errs)
        spherical(x) = x.spec.dis isa DisSpec && !isnothing(x.spec.dis.spherical)
        (spherical(a) || spherical(b)) && unsupported(file, "GWT6-GWT6 exchange $name with a spherical DIS grid")
    end
    return nothing
end
