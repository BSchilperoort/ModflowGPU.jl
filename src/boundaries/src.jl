# SRC: mass sources of a GWT model (gwt-src.f90). As WEL in a flow model: `rhs = -smassrate`, with
# the multiplier (`src_cf`, `mass_mult`), nothing in a cell that is dry or has a constant
# concentration. HIGHEST_SATURATED: src/transport/model.jl.

bound_columns(::BoundaryKind{:SRC}) = ("smassrate",)

@inline formulate_record(::BoundaryKind{:SRC}, i, n, bound, h, area) = (zero(eltype(bound)), -bound[1, i])

@kernel function highest_saturated_kernel!(nodelist, @Const(top), @Const(below), @Const(sat))
    i = @index(Global)
    @inbounds begin
        n = top[i]
        # `highest_saturated`: the first cell with water below a cell without, else the bottom cell.
        while n > Int32(0) && !(sat[n] > zero(eltype(sat))) && below[n] > Int32(0)
            n = below[n]
        end
        nodelist[i] = n
    end
end

"""
    HighestSaturated(pkg::BoundaryPackage{:SRC})

The state of an SRC package with HIGHEST_SATURATED: `below`, the cell under each cell (0 for a
bottom cell), and `top`, the cells given in PERIOD block `iblock` (`nodesontop`).
"""
mutable struct HighestSaturated{V <: AbstractVector{Int32}}
    const below::V
    const top::V
    iblock::Int
end

function HighestSaturated(pkg::BoundaryPackage{:SRC})
    conn, backend = pkg.conn, get_backend(pkg.nodelist)
    below = zeros(Int32, Int(conn.nodes))
    for n in eachindex(below), ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
        m = conn.ja[ii]
        # The first such connection of the row. No `break`: it would end both loops.
        if below[n] == 0 && conn.ihc[conn.jas[ii]] == 0 && m > n
            below[n] = m
        end
    end
    return HighestSaturated(_device_copy(backend, below), KernelAbstractions.zeros(backend, Int32, length(pkg.nodelist)), 0)
end

"""
    move_to_highest_saturated!(st::HighestSaturated, pkg::BoundaryPackage{:SRC}, sat) -> Bool

`src_cf` with HIGHEST_SATURATED: a source given in a cell without water (`sat` is 0) goes to the
highest cell with water below it (DiscretizationBase.f90 `highest_saturated`), else to the bottom cell. Call it when the
saturations or the period data changed. Returns whether a record changed cell.
"""
function move_to_highest_saturated!(st::HighestSaturated, pkg::BoundaryPackage{:SRC}, sat)
    n = pkg.nbound
    if st.iblock != pkg.iblock
        copyto!(st.top, pkg.nodelist_host)
        st.iblock = pkg.iblock
    end
    n == 0 && return false
    highest_saturated_kernel!(get_backend(sat), _WG)(pkg.nodelist, st.top, st.below, sat; ndrange = n)
    nodes = Array(pkg.nodelist)
    view(nodes, 1:n) == view(pkg.nodelist_host, 1:n) && return false
    copyto!(pkg.nodelist_host, 1, nodes, 1, n)
    pkg.moved = true  # the next PERIOD block starts from its own cells (`_apply_period!`)
    _upload_structure!(pkg)
    return true
end
