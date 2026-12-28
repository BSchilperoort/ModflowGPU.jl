# Several transport models in one IMS solution, with or without GWT6-GWT6 exchanges (T9.10).
#
# The models of the solution share one matrix and one vector of concentrations, in MF6's order (NumericalSolution.f90 `sln_df`). Each stays a
# `TransportModel` (a part) with its own grid, packages, flows, budget and output, whose vectors are views into those of the solution. The terms of the
# exchanges come from the interface models (src/transport/interface.jl), as in MF6 (GwtGwtConnection.f90 `gwtgwtcon_ad`, `gwtgwtcon_fc`, `gwtgwtcon_cq`,
# `setFlowToExchange`; SpatialModelConnection.f90 `spatialcon_fc`; GwtInterfaceModel.f90). Here the interface models with the same options are one grid of
# separate pieces (`InterfaceGroup`), on which the kernels of a model run. An outer iteration:
#
# 1. the concentrations go to the interface grids, with what TVD and UTVD take from them;
# 2. `interface_rows_kernel!`: per cell of a model with connections in interface models the sums of its row (`RowStart`);
# 3. every part goes on from these sums over its own connections and terms (`formulate!`). The residual is then summed as in a single model, which Float32 needs;
# 4. when the flows changed: the off-diagonal entries of the interface models are added to the matrix.
#
# What MF6 does and may surprise: the flow of the exchange in the budgets is that of the interface model of model 1, at the concentrations of
# the last formulation, not of the last solve; it is not in FLOW-JA-FACE of the models (with its residual on the diagonal); and FLOW-JA-FACE between two
# cells next to the exchange is computed with the cells of the model alone, also where the interface model has the connection in the matrix.

"""
    SolutionPart

The place of a `TransportModel` in its `solution` (`TransportSetup`): its number `index`, the `offset` of its nodes, `sia` (the rows of its cells in the matrix), `sja`, `amat` (of the
whole matrix), `diag`, `rows` (`MatrixRows`) and `solution_ibound` (of all models).
"""
struct SolutionPart{VI, VJ, V, W, R, VB}
    solution::Any
    index::Int
    offset::Int
    sia::VI
    sja::VJ
    amat::V
    diag::W
    rows::R
    solution_ibound::VB
end
_matrix(m::TransportModel, p::SolutionPart) = (p.amat, p.diag, p.sia, p.sja, p.rows)

"""
    TransportSetup

The host setup of a solution of transport models: the `models` (`TransportSide`), the `exchanges` (`ExchangeSetup`, without `pos` and `condsat`) and their interface models `grids`.
"""
struct TransportSetup
    models::Vector{TransportSide}
    exchanges::Vector{ExchangeSetup{TransportExchangeSpec}}
    grids::Vector{InterfaceGrid}
    masks::Vector{Union{Nothing, Vector{Bool}}}
end

nmodels(s::TransportSetup) = length(s.models)

function transport_setup(sides::Vector{TransportSide}, exchanges::Vector{TransportExchangeSpec})
    byname = Dict(s.spec.name => k for (k, s) in enumerate(sides))
    exs = map(exchanges) do ex
        k1, k2 = byname[ex.model1], byname[ex.model2]
        n1, n2 = sides[k1].conn.nodereduced[ex.data.nodem1], sides[k2].conn.nodereduced[ex.data.nodem2]
        ExchangeSetup(ex, "GWT-GWT_$(ex.id)", ex.id, k1, k2, n1, n2, n1 .+ sides[k1].offset, n2 .+ sides[k2].offset, Int32[], Float64[])
    end
    exs = Vector{ExchangeSetup{TransportExchangeSpec}}(exs)
    check_transport_exchanges(sides, exs)
    grids, masks = interface_grids(sides, exs)
    foreach(g -> _check_interface(sides, exs[g.exchange], g), grids)
    return TransportSetup(sides, exs, grids, masks)
end

# MF6's errors of the packages of an interface model on a grid without cell centres.
function _check_interface(sides, ex, g::InterfaceGrid)
    isempty(g.conn.xc) || return nothing
    s, owner = ex.spec, sides[g.owner].spec
    file = isempty(s.file) ? "GWT6-GWT6" : s.file
    interface_xt3d(s, owner) in (:none, :off) || throw(
        MF6InputError(
            file, 0, "Vertices not specified for discretization package, but XT3D is active: GWTIM$(g.side)_$(ex.id)/XT3D. Vertices must be specified in discretization package in order to use XT3D.",
        ),
    )
    !isnothing(owner.adv) && s.adv_scheme === :utvd &&
        throw(MF6InputError(file, 0, "Cannot calculate unit vector components for DISU grid if VERTEX data are not specified"))
    return nothing
end

"""
    InterfaceGroup

Interface models with the same advection scheme and kind of dispersion, on the device: one grid `csr` of separate pieces with the nodes `cells` of the solution, the `mask` of
the connections they compute, `scheme` and `dsp` as in a `TransportModel`, the concentrations `c` of the last formulation, `ibound` (1 everywhere, as in MF6) and the flow
`field` (`sat`, `spdis`, `flowja`). `rptr`, `rows`: per cell of `RowStart` its nodes in the grid. `values`: the off-diagonal entries, on the structure `sia`, `sja`
(`csr`, or that of XT3D). `nodemaps`, `entrymaps` (per part) and `exchangemaps` (per exchange, with the sign): where the flow field comes from.
"""
struct InterfaceGroup{C, V, VI, M, VB, VV}
    conn::Connectivity
    csr::C
    cells::VI
    mask::VB
    scheme::Any
    dsp::Any
    c::V
    ibound::VI
    field::@NamedTuple{sat::V, spdis::M, flowja::V}
    wet::V
    rptr::VI
    rows::VI
    sia::VI
    sja::VI
    values::VV
    nodemaps::Vector{Tuple{Int, VI, VI}}
    entrymaps::Vector{Tuple{Int, VI, VI}}
    exchangemaps::Vector{Tuple{Int, VI, VI, V}}
    dry::Vector{Bool}
    remainder::Any
end

"""
    TransportSolution

The transport models of one IMS solution as one model for the outer iterations: the `parts` (`TransportModel`s), `setup` (`TransportSetup`), the matrix (`sys`, `scsr`; `conn` has its host
structure; `extended`: with the neighbours of neighbours of XT3D), the vectors `c`, `cold`, `res`, `δ` and `ibound` of all models, the interface models `groups`,
`start` (the values of `RowStart`), `added` (the entries of the matrix that get values of the interface models: `ptr`, `source`, `target`, `row`, `column`) and `flows`,
per GWT-GWT exchange the water flows of its GWF-GWF exchange. `unsolvable`: `_cannot_converge` (from `failed`, on the device). `outflows`: per exchange its group and the entries of the exchange in the interface model of model 1.
"""
mutable struct TransportSolution{T <: AbstractFloat, B <: Backend, C <: CsrStructure, L <: LinearSystem{T}, V <: AbstractVector{T}, VI, M} <: NumericalModel
    const parts::Vector{TransportModel}
    const setup::TransportSetup
    const backend::B
    const conn::@NamedTuple{nodes::Int, ia::Vector{Int32}, ja::Vector{Int32}}
    const scsr::C
    const extended::Bool
    const sys::L
    const c::V
    const cold::V
    const res::V
    const δ::V
    const ibound::VI
    const groups::Vector{InterfaceGroup}
    const values::V
    const start::M
    const added::@NamedTuple{ptr::VI, source::VI, target::VI, row::VI, column::VI}
    const flows::Vector{Any}
    const outflows::Vector{Tuple{Int, VI, VI}}
    const packages::Vector{BoundaryPackage}
    const failed::VI
    unsolvable::Bool
    kper::Int
    offdiag::Bool
    offdiag_id::Int
    const remainder::Any
end

Base.eltype(::TransportSolution{T}) where {T} = T
KernelAbstractions.get_backend(m::TransportSolution) = m.backend
Base.show(io::IO, m::TransportSolution{T}) where {T} =
    print(io, "TransportSolution{", T, "}(\"", join((p.spec.name for p in m.parts), "+"), "\", ", m.conn.nodes, " cells, ", length(m.setup.exchanges), " exchanges)")
model_views(m::TransportSolution) = Any[m.parts...]

_flow_saturation_constant(spec, ::Nothing) = isnothing(spec.fmi) || isempty(spec.fmi.files)
_flow_saturation_constant(spec, flow) = isnothing(_vmodel(flow).npf.cv)

"""
    TransportSolution(backend, T, specs::Vector{GwtSpec}, exchanges::Vector{TransportExchangeSpec}; flowmodels, exchangeflows, simdir = "")

`flowmodels`: per model the flow model of its GWF6-GWT6 exchange or `nothing` (see `TransportModel`); `exchangeflows`: per exchange the device vector of the water flows
into its cells of model 1 (`exchange_flow`).
"""
function TransportSolution(
        backend::Backend, ::Type{T}, specs::Vector{GwtSpec}, exchanges::Vector{TransportExchangeSpec};
        flowmodels = fill(nothing, length(specs)), exchangeflows = Any[], simdir::AbstractString = "",
    ) where {T <: AbstractFloat}
    conns = Connectivity[_transport_grid(s, f) for (s, f) in zip(specs, flowmodels)]
    offsets = cumsum([0; [Int(c.nodes) for c in conns]])
    n = offsets[end]
    sides = [TransportSide(s, c, Int32(o)) for (s, c, o) in zip(specs, conns, offsets)]
    setup = transport_setup(sides, exchanges)
    z(k) = KernelAbstractions.zeros(backend, T, k)
    c, cold, res, δ = z(n), z(n), z(n), z(n)
    ibound = KernelAbstractions.ones(backend, Int32, n)
    remainder = Remainder(backend, T, n)
    # XT3D without its other terms (`_dispersion`) only where that holds for the models and the interface models alike.
    lagged = any(s -> !isnothing(s.dsp) && s.dsp.xt3d === :lhs, specs) && all(_flow_saturation_constant(s, f) for (s, f) in zip(specs, flowmodels)) && all(_is_straight, conns) && all(g -> _is_straight(g.conn), setup.grids)
    parts = map(eachindex(specs)) do k
        rg = (offsets[k] + 1):offsets[k + 1]
        state = (; c = view(c, rg), cold = view(cold, rg), res = view(res, rg), δ = view(δ, rg), ibound = view(ibound, rg), lagged, remainder = isnothing(remainder) ? nothing : Remainder(view(remainder.low, rg), view(remainder.lowold, rg), view(remainder.rowsum, rg)))
        TransportModel(backend, T, specs[k]; flow = flowmodels[k], simdir, conn = conns[k], state)
    end
    parts = Vector{TransportModel}(parts)
    groups, group_of = _group_grids(setup, lagged)
    extended = any(p -> p.dsp isa Xt3dDispersion && !p.dsp.lagged, parts)
    ia, ja, own = _solution_matrix(parts, sides, setup, groups)
    dev(x) = _device_copy(backend, x)
    isym = zeros(Int32, length(ja))
    dia, dja = dev(ia), dev(ja)
    scsr = CsrStructure(n, length(ja), dia, dja, dev(Int32[]), dev(isym[1:0]), dev(ia[1:n]), dev(collect(Int32(1):Int32(n))))
    sys = LinearSystem(backend, T, scsr)
    index, touched = _touched_rows(setup, n)
    values = z(sum(g -> length(g.ja), groups; init = 0))
    start = KernelAbstractions.zeros(backend, T, 6, touched)
    dindex = dev(index)
    igroups = InterfaceGroup[]
    first = 0
    for g in groups
        push!(igroups, _interface_group(backend, T, setup, g, index, touched, view(values, (first + 1):(first + length(g.ja)))))
        first += length(g.ja)
    end
    for (k, p) in enumerate(parts)
        rg = (offsets[k] + 1):offsets[k + 1]
        mask = setup.masks[k]
        rows = MatrixRows(
            dev(own[rg]), Int32(offsets[k]), isnothing(mask) ? nothing : dev(mask),
            touched == 0 ? nothing : RowStart(view(dindex, rg), start),
        )
        p.part = SolutionPart(setup, k, offsets[k], view(dia, (offsets[k] + 1):(offsets[k + 1] + 1)), dja, sys.amat, view(sys.diag, rg), rows, ibound)
    end
    VI = typeof(ibound)
    return TransportSolution(
        parts, setup, backend, (; nodes = n, ia, ja), scsr, extended, sys, c, cold, res, δ, ibound, igroups, values, start,
        map(dev, _added_entries(setup, groups, ia, ja)), Vector{Any}(collect(Any, exchangeflows)),
        Tuple{Int, VI, VI}[_exchange_entries(setup, ie, groups, group_of, dev) for ie in eachindex(setup.exchanges)],
        BoundaryPackage[pkg for p in parts for pkg in p.packages], KernelAbstractions.zeros(backend, Int32, 1), false, 0, false, 0, remainder,
    )
end

# ---------------------------------------------------------------------------------------
# Host setup of the interface models
# ---------------------------------------------------------------------------------------

# The interface models with one scheme and kind of dispersion: their numbers in `setup.grids`, the first node of each less one, and the structure of their entries.
struct _GridGroup
    grids::Vector{Int}
    offsets::Vector{Int}
    conn::Connectivity
    kind::Any
    ia::Vector{Int32}
    ja::Vector{Int32}
end

function _group_grids(setup::TransportSetup, lagged::Bool)
    kinds = map(setup.grids) do g
        owner, ex = setup.models[g.owner].spec, setup.exchanges[g.exchange].spec
        scheme = isnothing(owner.adv) ? nothing : ex.adv_scheme
        dsp = owner.dsp
        # `idiffc`, `idisp` of the owner.
        (scheme, interface_xt3d(ex, owner), !isnothing(dsp) && !isnothing(dsp.diffc), !isnothing(dsp) && _mechanical(dsp))
    end
    groups = _GridGroup[]
    group_of = zeros(Int, length(kinds))
    for kind in unique(kinds)
        ids = findall(==(kind), kinds)
        grids = setup.grids[ids]
        offsets = cumsum([0; [Int(g.conn.nodes) for g in grids]])[1:(end - 1)]
        conn = _join_grids([g.conn for g in grids])
        if kind[2] === :lhs && !lagged
            ia, ja, _, _ = _xt3d_structure(conn)
        else
            ia, ja = conn.ia, conn.ja
        end
        push!(groups, _GridGroup(ids, offsets, conn, kind, ia, ja))
        group_of[ids] .= length(groups)
    end
    return groups, group_of
end

_mechanical(dsp::DspSpec) = any(!isnothing, (dsp.alh, dsp.alv, dsp.ath1, dsp.ath2))

# Grids side by side, without connections between them.
function _join_grids(cs::Vector{Connectivity})
    length(cs) == 1 && return cs[1]
    shifted(f, by) = reduce(vcat, ((o = sum(d -> Int(getfield(d, by)), cs[1:(k - 1)]; init = 0); Int32[x + o for x in getfield(c, f)]) for (k, c) in enumerate(cs)))
    cat(f) = reduce(vcat, (getfield(c, f) for c in cs))
    n, nja = sum(c -> Int(c.nodes), cs), sum(c -> Int(c.nja), cs)
    ia = Int32[1]
    for c in cs, i in 1:Int(c.nodes)
        push!(ia, ia[end] + c.ia[i + 1] - c.ia[i])
    end
    jas = shifted(:jas, :njas)
    foreach(i -> jas[ia[i]] = 0, 1:n)
    centres = all(c -> !isempty(c.xc), cs)
    nodes = collect(Int32, 1:n)
    return Connectivity(
        Int32(n), Int32(n), Int32(nja), Int32(sum(c -> Int(c.njas), cs)), nodes, copy(nodes), ia, shifted(:ja, :nodes), shifted(:isym, :nja), jas, cat(:ihc),
        cat(:cl1), cat(:cl2), cat(:hwva), cat(:anglex), cat(:top), cat(:bot), cat(:area), centres ? cat(:xc) : Float64[], centres ? cat(:yc) : Float64[], :disu,
    )
end

# Whether the interface model computes something in the row of its node `i`: then the row is one of its owner.
_computes_row(g::InterfaceGrid, setup, i) = _owned(g, setup, i) && any(ii -> g.mask[ii], (g.conn.ia[i] + 1):(g.conn.ia[i + 1] - 1))
_owned(g::InterfaceGrid, setup, i) = (s = setup.models[g.owner]; s.offset < g.cells[i] <= s.offset + s.conn.nodes)

# The number of each cell with terms from interface models (0: none), and how many there are.
function _touched_rows(setup::TransportSetup, n::Integer)
    index = zeros(Int32, n)
    for g in setup.grids, i in eachindex(g.cells)
        _computes_row(g, setup, i) && (index[g.cells[i]] = 1)
    end
    k = 0
    for i in eachindex(index)
        index[i] == 0 || (index[i] = k += 1)
    end
    return index, k
end

# The entries of the interface models that go into the matrix: (row, column, position in the values of all groups).
function _interface_entries(setup::TransportSetup, groups)
    out = Tuple{Int32, Int32, Int32}[]
    base = 0
    for gr in groups
        for (id, o) in zip(gr.grids, gr.offsets)
            g = setup.grids[id]
            direct = gr.ja === gr.conn.ja
            for i in eachindex(g.cells)
                _computes_row(g, setup, i) || continue
                for (l, ii) in enumerate((gr.ia[o + i] + 1):(gr.ia[o + i + 1] - 1))
                    direct && !g.mask[g.conn.ia[i] + l] && continue
                    push!(out, (g.cells[i], g.cells[gr.ja[ii] - o], Int32(base + ii)))
                end
            end
        end
        base += length(gr.ja)
    end
    return out
end

# The structure of the matrix: per row the diagonal, the columns of the models before, those of the model itself in the order of its own structure, and those of the models after it. `own`: the entry
# before the first one of the model itself.
function _solution_matrix(parts, sides, setup::TransportSetup, groups)
    n = sum(s -> Int(s.conn.nodes), sides)
    added = Dict{Int32, Vector{Int32}}()
    for (row, col, _) in _interface_entries(setup, groups)
        push!(get!(Vector{Int32}, added, row), col)
        push!(get!(Vector{Int32}, added, col), row)  # a symmetric structure, for the colouring
    end
    ia, own = Vector{Int32}(undef, n + 1), Vector{Int32}(undef, n)
    ja = Int32[]
    ia[1] = 1
    for (p, s) in zip(parts, sides)
        lo, hi = s.offset + Int32(1), s.offset + s.conn.nodes
        full = p.dsp isa Xt3dDispersion && !p.dsp.lagged
        sia, sja, _, _ = full ? _xt3d_structure(s.conn) : (s.conn.ia, s.conn.ja, nothing, nothing)
        sizehint!(ja, length(ja) + length(sja))
        for i in 1:Int(s.conn.nodes)
            row = s.offset + Int32(i)
            push!(ja, row)
            mine = view(sja, (sia[i] + 1):(sia[i + 1] - 1))
            extra = get(added, row, nothing)
            if isnothing(extra)
                own[row] = length(ja)
                for j in mine
                    push!(ja, j + s.offset)
                end
            else
                sort!(unique!(extra))
                append!(ja, (j for j in extra if j < lo))
                own[row] = length(ja)
                within = [j for j in extra if lo <= j <= hi]
                block = Int32[j + s.offset for j in mine]
                new = setdiff(within, block)
                isempty(new) || full || error("TransportSolution: new connections within model $(s.spec.name)")
                append!(ja, isempty(new) ? block : sort!(vcat(block, new)))
                append!(ja, (j for j in extra if j > hi))
            end
            ia[row + 1] = length(ja) + 1
        end
    end
    return ia, ja, own
end

# Per entry of the matrix with terms of interface models the values to add.
function _added_entries(setup::TransportSetup, groups, ia, ja)
    entries = [(Int32(_row_position(ia, ja, row, col)), row, col, src) for (row, col, src) in _interface_entries(setup, groups)]
    sort!(entries)
    ptr, target, row, column = Int32[], Int32[], Int32[], Int32[]
    for (i, e) in enumerate(entries)
        if i == 1 || e[1] != entries[i - 1][1]
            push!(ptr, i)
            push!(target, e[1])
            push!(row, e[2])
            push!(column, e[3])
        end
    end
    push!(ptr, length(entries) + 1)
    return (; ptr, source = Int32[e[4] for e in entries], target, row, column)
end

# The parameters of the dispersion on the grid of a group: those of the models of its cells, `source_griddata` having filled in the defaults.
function _interface_dispersion(backend, ::Type{T}, setup::TransportSetup, gr::_GridGroup, cells, model, lagged::Bool) where {T}
    _, xt3d, diffusive, mechanical = gr.kind
    xt3d === :none && return nothing
    function gather(field)
        out = zeros(length(cells))
        for k in unique(model)
            s = setup.models[k]
            a = _resolved(s.spec.dsp, field)
            isnothing(a) && unsupported(
                s.spec.dsp.file, "GWT model $(s.spec.name) without $(field === :diffc ? "DIFFC" : "dispersivities") next to a model with it in a GWT6-GWT6 exchange",
            )
            for i in eachindex(cells)
                model[i] == k && (out[i] = a[s.conn.nodeuser[cells[i] - s.offset]])
            end
        end
        return out
    end
    get(on, field) = on ? gather(field) : nothing
    porosity = zeros(length(cells))
    for k in unique(model)
        s = setup.models[k]
        theta = _mobile_spec(s.spec.mst, mobile_fraction(s.spec)).porosity
        for i in eachindex(cells)
            model[i] == k && (porosity[i] = theta[s.conn.nodeuser[cells[i] - s.offset]])
        end
    end
    dsp = DspSpec(;
        diffc = get(diffusive, :diffc), alh = get(mechanical, :alh), alv = get(mechanical, :alv), ath1 = get(mechanical, :ath1), ath2 = get(mechanical, :ath2),
        atv = get(mechanical, :atv), xt3d,
    )
    xt3d === :off && return Dispersion(backend, T, dsp, porosity, gr.conn)
    return Xt3dDispersion(backend, T, dsp, porosity, gr.conn; lagged = xt3d === :rhs || lagged)
end

function _resolved(dsp::DspSpec, field::Symbol)
    field === :diffc && return dsp.diffc
    _mechanical(dsp) || return nothing
    or(a, b) = isnothing(a) ? b : a
    field === :alh && return dsp.alh
    field === :alv && return or(dsp.alv, dsp.alh)
    field === :ath1 && return dsp.ath1
    ath2 = or(dsp.ath2, dsp.ath1)
    return field === :ath2 ? ath2 : or(dsp.atv, ath2)
end

function _interface_group(backend, ::Type{T}, setup::TransportSetup, gr::_GridGroup, index, touched::Integer, values) where {T}
    grids, conn = setup.grids[gr.grids], gr.conn
    dev(x) = _device_copy(backend, x)
    z(dims...) = KernelAbstractions.zeros(backend, T, dims...)
    n = Int(conn.nodes)
    cells = reduce(vcat, (g.cells for g in grids))
    model = [findlast(s -> s.offset < c, setup.models) for c in cells]
    scheme = isnothing(gr.kind[1]) ? nothing : advection_scheme(backend, T, AdvSpec(; scheme = gr.kind[1]), conn)
    direct = gr.ja === conn.ja
    dsp = _interface_dispersion(backend, T, setup, gr, cells, model, direct)
    # The rows per cell of `RowStart`.
    nodes = [Int32[] for _ in 1:touched]
    for (g, o) in zip(grids, gr.offsets), i in eachindex(g.cells)
        _computes_row(g, setup, i) && push!(nodes[index[g.cells[i]]], o + i)
    end
    csr = CsrStructure(backend, conn)
    VI = typeof(csr.ia)
    nodemaps, entrymaps = Tuple{Int, VI, VI}[], Tuple{Int, VI, VI}[]
    for k in unique(model)
        s = setup.models[k]
        to = findall(==(k), model)
        push!(nodemaps, (k, dev(Int32.(to)), dev(Int32[cells[i] - s.offset for i in to])))
        a, b = Int32[], Int32[]
        for i in to, ii in (conn.ia[i] + 1):(conn.ia[i + 1] - 1)
            j = conn.ja[ii]
            model[j] == k || continue
            push!(a, ii)
            push!(b, getjaindex(s.conn, cells[i] - s.offset, cells[j] - s.offset))
        end
        push!(entrymaps, (k, dev(a), dev(b)))
    end
    # `exchange_maps`: the flows of the GWF exchanges, the opposite in the rows of model 2.
    maps = Dict{Int, Tuple{Vector{Int32}, Vector{Int32}, Vector{T}}}()
    bypair = Dict{Tuple{Int32, Int32}, Vector{Tuple{Int, Int32, Int}}}()
    for (ie, ex) in enumerate(setup.exchanges), e in eachindex(ex.g1)
        push!(get!(Vector{Tuple{Int, Int32, Int}}, bypair, (ex.g1[e], ex.g2[e])), (ie, e, 1))
        push!(get!(Vector{Tuple{Int, Int32, Int}}, bypair, (ex.g2[e], ex.g1[e])), (ie, e, -1))
    end
    for i in 1:n, ii in (conn.ia[i] + 1):(conn.ia[i + 1] - 1)
        j = conn.ja[ii]
        model[j] == model[i] && continue
        ie, e, sgn = last(bypair[(cells[i], cells[j])])
        a, b, c = get!(() -> (Int32[], Int32[], T[]), maps, ie)
        push!(a, ii)
        push!(b, e)
        push!(c, sgn)
    end
    ones() = KernelAbstractions.ones(backend, Int32, n)
    return InterfaceGroup(
        conn, csr, dev(cells), dev(reduce(vcat, (g.mask for g in grids))), scheme, dsp, z(n), ones(), (; sat = z(n), spdis = z(3, isnothing(dsp) ? 0 : n), flowja = z(Int(conn.nja))),
        fill!(z(n), one(T)), dev(Int32.(cumsum([1; length.(nodes)]))), dev(reduce(vcat, nodes; init = Int32[])), direct ? csr.ia : dev(gr.ia), direct ? csr.ja : dev(gr.ja), values,
        nodemaps, entrymaps, Tuple{Int, VI, VI, typeof(z(0))}[(ie, dev(a), dev(b), dev(c)) for (ie, (a, b, c)) in sort!(collect(maps); by = Base.first)], zeros(Bool, n), Remainder(backend, T, n),
    )
end

# Of exchange `ie`: its group, and the nodes and entries of its connections in the interface model of model 1.
function _exchange_entries(setup::TransportSetup, ie::Integer, groups, group_of, dev)
    id = findfirst(g -> g.exchange == ie && g.side == 1, setup.grids)
    g, ex = setup.grids[id], setup.exchanges[ie]
    gr = groups[group_of[id]]
    l = findfirst(==(id), gr.grids)
    at = Dict(c => i for (i, c) in enumerate(g.cells))
    first = gr.conn.ia[gr.offsets[l] + 1] - 1
    nodes = Int32[at[c] for c in ex.g1]
    entries = Int32[_row_position(g.conn.ia, g.conn.ja, at[a], at[b]) for (a, b) in zip(ex.g1, ex.g2)]
    return group_of[id], dev(nodes .+ Int32(gr.offsets[l])), dev(entries .+ Int32(first))
end

# ---------------------------------------------------------------------------------------
# Periods and time steps
# ---------------------------------------------------------------------------------------

function apply_period!(m::TransportSolution, kper::Integer; window::Union{Nothing, NTuple{2, Float64}} = nothing)
    foreach(p -> apply_period!(p, kper; window), m.parts)
    m.kper = kper
    return m
end

advance_time_series!(m::TransportSolution, window::NTuple{2, Float64}) = (foreach(p -> advance_time_series!(p, window), m.parts); m)

"""
    start_timestep!(m::TransportSolution, step::TimeStep, last::Bool; retry = false) -> m

`start_timestep!` of every model, then of the interface models: their flows and dispersion (`gwtgwtcon_ad`), when a flow changed.
"""
function start_timestep!(m::TransportSolution, step::TimeStep, last::Bool; retry::Bool = false)
    foreach(p -> start_timestep!(p, step, last; retry), m.parts)
    if !m.offdiag || any(p -> !p.offdiag, m.parts)
        m.offdiag = false
        m.unsolvable = false
        foreach(g -> _update_interface!(m, g), m.groups)
    end
    return m
end

@kernel function interface_nodes_kernel!(sat, spdis, @Const(to), @Const(from), @Const(msat), mspdis)
    i = @index(Global)
    @inbounds begin
        t, f = to[i], from[i]
        sat[t] = msat[f]
        if mspdis !== nothing
            spdis[1, t], spdis[2, t], spdis[3, t] = mspdis[1, f], mspdis[2, f], mspdis[3, f]
        end
    end
end
@kernel function interface_flows_kernel!(flowja, @Const(to), @Const(from), @Const(q), sgn)
    i = @index(Global)
    @inbounds flowja[to[i]] = sgn === nothing ? q[from[i]] : sgn[i] * q[from[i]]
end
@kernel function interface_concentrations_kernel!(out, @Const(cells), @Const(c))
    i = @index(Global)
    @inbounds out[i] = c[cells[i]]
end
# The interface models of MF6 also count the dry cells in XT3D, with their concentration of -1e30. A weight of rounding size (up to 1e-16 of the
# largest; those of a real gradient were 1e-13 and more in random models) is zero here: whether it is exactly zero depends on the rounding of each program. With a weight that is more than rounding MF6 gets concentrations of 1e20 and more and
# cannot converge: `failed[1]` becomes 1 (`_cannot_converge`). Not for a cell that dried in a time step that ATS repeats, which keeps its old concentration.
@kernel function dry_weights_kernel!(cross, diag, failed, @Const(coef), @Const(ptr), @Const(ia), @Const(ja), @Const(jas), @Const(cells), @Const(ibound), @Const(c), lagged::Bool, mask)
    n = @index(Global)
    T = eltype(cross)
    @inbounds begin
        k = ia[n + 1] - ia[n] - Int32(1)
        dry = false
        for il in Int32(1):k
            dry |= ibound[cells[ja[ia[n] + il]]] == Int32(0)
        end
        for il0 in Int32(1):(dry ? k : Int32(0))
            p = ptr[n] + (il0 - Int32(1)) * k - Int32(1)
            ii = ia[n] + il0
            size = abs(coef[jas[ii]])  # 0 next to a dry cell
            for il in Int32(1):k
                il == il0 || (size += abs(cross[p + il]))
            end
            for il in Int32(1):k
                (il == il0 || ibound[cells[ja[ia[n] + il]]] != Int32(0)) && continue
                x = cross[p + il]
                if abs(x) > T(16) * eps(T) * size
                    _computes(mask, ii) && c[cells[ja[ia[n] + il]]] == DHDRY(T) && (failed[1] = Int32(1))
                    continue
                end
                cross[p + il] = zero(T)
                lagged || !_computes(mask, ii) || (diag[n] += x)
            end
        end
    end
end

function _update_interface!(m::TransportSolution, g::InterfaceGroup)
    b, f = m.backend, g.field
    for (k, to, from) in g.nodemaps
        x = m.parts[k].field
        interface_nodes_kernel!(b, _WG)(f.sat, f.spdis, to, from, x.sat, isnothing(g.dsp) ? nothing : x.spdis; ndrange = length(to))
    end
    for (k, to, from) in g.entrymaps
        isempty(to) || interface_flows_kernel!(b, _WG)(f.flowja, to, from, m.parts[k].field.flowja, nothing; ndrange = length(to))
    end
    for (ie, to, from, sgn) in g.exchangemaps
        interface_flows_kernel!(b, _WG)(f.flowja, to, from, m.flows[ie], sgn; ndrange = length(to))
    end
    second_upstream!(g.scheme, g.csr, f.flowja, g.ibound)
    _interface_coefficients!(m, g, g.dsp)
    return g
end
_interface_coefficients!(m, g::InterfaceGroup, ::Nothing) = nothing
_interface_coefficients!(m, g::InterfaceGroup, dsp::Dispersion) = dispersion_coefficients!(dsp, g.field, g.csr)
# IBOUND and `ibdgwfsat0` of an interface model are always 1: XT3D counts the dry cells.
function _interface_coefficients!(m, g::InterfaceGroup, dsp::Xt3dDispersion)
    csr = g.csr
    dispersion_coefficients!(dsp, g.field, csr; wet = g.wet, mask = g.mask)
    fill!(m.failed, Int32(0))
    dry_weights_kernel!(m.backend, _WG)(
        dsp.cross, dsp.diag, m.failed, dsp.coef, dsp.ptr, csr.ia, csr.ja, csr.jas, g.cells, m.ibound, m.c, dsp.lagged, g.mask; ndrange = Int(csr.nodes),
    )
    m.unsolvable |= Array(m.failed)[1] != 0
    return nothing
end

_update_dry!(scheme, conn, c, last) = nothing

# ---------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------

@kernel function interface_rows_kernel!(start, values, @Const(rptr), @Const(rows), @Const(ia), @Const(ja), @Const(jas), @Const(flowja), scheme, disp, @Const(c), @Const(ibound), @Const(mask), eqnsclfac, offdiag::Bool, remainder)
    k = @index(Global)
    @inbounds begin
        sums = (start[1, k], start[2, k], start[3, k], start[4, k], start[5, k], start[6, k])
        for i in rptr[k]:(rptr[k + 1] - Int32(1))
            sums = _add_connections!(values, sums, ia, ja, jas, flowja, scheme, disp, c, ibound, eqnsclfac, false, offdiag, nothing, mask, rows[i], remainder)
        end
        start[1, k], start[2, k], start[3, k], start[4, k], start[5, k], start[6, k] = sums
    end
end

@kernel function interface_matrix_kernel!(amat, @Const(ptr), @Const(source), @Const(target), @Const(row), @Const(column), @Const(values), @Const(ibound), symmetric::Bool)
    k = @index(Global)
    @inbounds if ibound[row[k]] > Int32(0)
        a = amat[target[k]]
        for i in ptr[k]:(ptr[k + 1] - Int32(1))
            a += values[source[i]]
        end
        amat[target[k]] = symmetric && ibound[column[k]] <= Int32(0) ? zero(a) : a
    end
end

"""
    formulate!(m::TransportSolution; symmetric = false, scale = nothing) -> m

The matrix and the residual of all models with the terms of the exchanges (header of this file); the keywords are those of `formulate!(::TransportModel)`.
"""
function formulate!(m::TransportSolution{T}; symmetric::Bool = false, terms::Bool = false, scale = nothing, jac::Bool = false) where {T}
    b = m.backend
    # The entries of all models at once: those of the interface models are added to them.
    offdiag = !m.offdiag || any(p -> !p.offdiag, m.parts)
    if offdiag
        m.offdiag_id = Threads.atomic_add!(_OFFDIAG_IDS, 1) + 1
        fill!(m.sys.amat, zero(T))
        foreach(p -> p.offdiag = false, m.parts)
    end
    isempty(m.start) || fill!(m.start, zero(T))
    for g in m.groups
        csr, f = g.csr, g.field
        interface_concentrations_kernel!(b, _WG)(g.c, g.cells, m.c; ndrange = length(g.c))
        isnothing(g.remainder) || interface_concentrations_kernel!(b, _WG)(g.remainder.low, g.cells, m.remainder.low; ndrange = length(g.c))
        offdiag && T !== Float64 && _update_dry!(g.scheme, g.conn, g.c, g.dry)
        set_field!(g.scheme, csr, g.c, g.remainder)
        xt3d, x = g.dsp isa Xt3dDispersion, _coef(g.dsp, csr)
        scale_flow = T(first(m.parts).eqnsclfac)
        offdiag && xt3d && xt3d_matrix_kernel!(b, _WG)(
            g.values, g.sia, g.sja, csr.jas, f.flowja, g.scheme, x, g.ibound, scale_flow, g.dsp.lagged, nothing, Int32(0), g.mask; ndrange = Int(csr.nodes),
        )
        interface_rows_kernel!(b, _WG)(
            m.start, g.values, g.rptr, g.rows, csr.ia, csr.ja, csr.jas, f.flowja, g.scheme, x, g.c, g.ibound, g.mask, scale_flow, offdiag && !xt3d, g.remainder; ndrange = size(m.start, 2),
        )
    end
    for p in m.parts
        formulate!(p; symmetric, scale = isnothing(scale) ? nothing : view(scale, _solution_range(p)))
    end
    a = m.added
    offdiag && !isempty(a.target) && interface_matrix_kernel!(b, _WG)(
        m.sys.amat, a.ptr, a.source, a.target, a.row, a.column, m.values, m.ibound, symmetric; ndrange = length(a.target),
    )
    _add_remainder!(m, symmetric)
    m.offdiag = true
    return m
end

# What the outer iterations ask of a model.
_matrix_csr(m::TransportSolution) = m.scsr
_matrix_colors(m::TransportSolution) = m.extended ? greedy_colors(m.conn.ia, m.conn.ja) :
    solution_colors((; models = m.setup.models, exchanges = m.setup.exchanges, conn = m.conn))
auto_preconditioner(m::TransportSolution) = !m.extended && !isnothing(chain_order(m.conn.ia, m.conn.ja)) ? :tridiagonal : :auto
takeover(::TransportSolution, first::Symbol, kind::Symbol) = _transport_takeover(first, kind)
timestep_start(::TransportSolution, ::PicardSolver) = nothing
restart_timestep!(m::TransportSolution, ps::PicardSolver, start) = (foreach(p -> restart_timestep!(p, ps, start), m.parts); m)
function _backtracking!(state::OuterState, ps::PicardSolver, m::TransportSolution, it::Integer, scale)
    invoke(_backtracking!, Tuple{OuterState, PicardSolver, NumericalModel, Integer, Any}, state, ps, m, it, scale)
    it > 1 && any(p -> _limits_decay(p.reactions), m.parts) && formulate!(m; symmetric = ps.settings.symmetric, scale)
    return nothing
end
_dependent(m::TransportSolution) = m.c
_remainder(m::TransportSolution) = m.remainder
_ibound(m::TransportSolution) = m.ibound
_newton(::TransportSolution) = false
_drains(::TransportSolution) = false
_newton_ur(::TransportSolution) = false
_wets(::TransportSolution) = false
_scale_changes(::TransportSolution) = true
_cannot_converge(m::TransportSolution) = m.unsolvable
_limits_flux(m::TransportSolution) = any(_limits_flux, m.parts) || any(g -> g.scheme isa HighOrderScheme, m.groups)
_lags(m::TransportSolution) = _limits_flux(m) || any(_lags, m.parts)
_formulation_state(m::TransportSolution) = Tuple(v for p in m.parts for v in _formulation_state(p))
_closure_scale(m::TransportSolution) = minimum(_closure_scale, m.parts)
_wide_matrix(m::TransportSolution{T}) where {T} = T === Float64 && m.extended
_dxmax_function(::TransportSolution) = _dxmax_wet_term
ptc_period(::TransportSolution) = false

# ---------------------------------------------------------------------------------------
# Flows and budget
# ---------------------------------------------------------------------------------------

calc_flows!(m::TransportSolution) = (foreach(calc_flows!, m.parts); m)

@kernel function interface_exchange_kernel!(out, @Const(nodes), @Const(entries), @Const(ja), @Const(jas), @Const(flowja), scheme, disp, @Const(c), eqnsclfac, remainder)
    i = @index(Global)
    T = eltype(out)
    @inbounds begin
        n, ii = nodes[i], entries[i]
        out[i] = _connection_flux(jas, flowja, scheme, disp, c, eqnsclfac, n, ja[ii], ii, true, remainder)
    end
end

function ExchangeFlows(m::TransportSolution{T}) where {T}
    lengths = [length(ex.g1) for ex in m.setup.exchanges]
    ends = cumsum(lengths)
    n = sum(lengths; init = 0)
    return ExchangeFlows(_device_copy(m.backend, Int32[]), KernelAbstractions.zeros(m.backend, T, n), zeros(n), UnitRange{Int}[(e - l + 1):e for (e, l) in zip(ends, lengths)])
end

"""
    exchange_flows!(x::ExchangeFlows, m::TransportSolution) -> x

The mass flow of every connection of the GWT-GWT exchanges into its cell of model 1 (`setFlowToExchange`: `adv_cq` and `dsp_cq` of the interface model of model 1),
from the concentrations of the last `formulate!`, as in MF6.
"""
function exchange_flows!(x::ExchangeFlows, m::TransportSolution{T}) where {T}
    isempty(x.host) && return x
    for (ie, (k, nodes, entries)) in enumerate(m.outflows)
        g = m.groups[k]
        isempty(nodes) || interface_exchange_kernel!(m.backend, _WG)(
            view(x.vals, x.ranges[ie]), nodes, entries, g.csr.ja, g.csr.jas, g.field.flowja, g.scheme, _coef(g.dsp, g.csr), g.c, T(first(m.parts).eqnsclfac), g.remainder; ndrange = length(nodes),
        )
    end
    x.host .= Float64.(Array(x.vals))
    return x
end

_exchange_setups(m::TransportModel) = isnothing(m.part) ? ExchangeSetup{TransportExchangeSpec}[] : m.part.solution.exchanges

# The exchange rows of a model (exg-gwtgwt.f90 `gwt_gwt_bd`): (exchange, side). There is none for the flows into cells of constant concentration.
_transport_exchange_rows(m::TransportModel) = [(ie, side) for (ie, ex) in enumerate(_exchange_setups(m)) for side in (1, 2) if (side == 1 ? ex.m1 : ex.m2) == m.part.index]

function model_budget!(acc::BudgetAccumulator, m::TransportModel, step::TimeStep, x::ExchangeFlows)
    b = model_budget!(acc, m, step)
    rows = _transport_exchange_rows(m)
    first = length(acc.names) - length(rows)
    for (i, (ie, side)) in enumerate(rows)
        rin, rout = _exchange_rates(exchange_simvals(x, ie), side)
        k = first + i
        acc.cum_in[k] += rin * step.delt
        acc.cum_out[k] += rout * step.delt
        push!(b.terms, BudgetTerm(acc.names[k], acc.packages[k], rin, rout, acc.cum_in[k], acc.cum_out[k]))
    end
    return b
end

dependent_values(m::TransportSolution) = reduce(vcat, (dependent_values(p) for p in m.parts))
