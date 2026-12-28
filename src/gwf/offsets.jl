# Reference heads and per-connection reference differences (PLAN.md section 3.7, rule 1).
#
# The device stores heads as offsets `h'_n = h_n − r_n` from a per-cell reference `r_n`
# (STRT for confined cells, `clamp(STRT_n, bot_n, top_n)` for convertible cells),
# computed here on the host in Float64. Connection
# terms then read `C_nm·(h'_m − h'_n + Δr_nm)` with `Δr_nm = r_m − r_n`.
#
# Storage convention (PLAN.md T2.2, like `cl1`/`cl2` in src/discretization/connectivity.jl):
# `Δr` is stored once per symmetric connection (`njas`) and indexed through `jas`;
# `Δr[jas]` is `r[m] − r[n]` with `n < m`. Gather rule for off-diagonal entry `ii` of row
# `n` (neighbour `m = ja[ii]`): `+Δr[jas[ii]]` when `m > n`, `−Δr[jas[ii]]` otherwise
# (`reference_difference`).

"""
    REFERENCE_FALLBACK_MIN_DISTANCE

Smallest distance (m) that STRT of a confined cell may lie outside the model's elevation
range before `reference_heads` falls back to the clamp (PLAN.md section 3.7, rule 1); see
`reference_heads`.
"""
const REFERENCE_FALLBACK_MIN_DISTANCE = 1000.0

"""
    reference_heads(conn::Connectivity, strt; icelltype = nothing, atbottom = nothing, headrange = nothing) -> Vector{Float64}

Per reduced node, the reference head `r_n` (PLAN.md section 3.7, rule 1) in Float64.
`strt` is the IC6 starting head by user node (`IcSpec.strt`), `icelltype` the NPF
ICELLTYPE by reduced node (`NpfProperties.icelltype`; `nothing` treats every cell as
convertible).

- Convertible cells (ICELLTYPE ≠ 0): `r_n = clamp(STRT_n, bot_n, top_n)`; T9.15: `bot_n` for
  the cells with `atbottom[n]` (`bottom_reference`).
- Confined cells (ICELLTYPE 0): `r_n = STRT_n`, so the offsets stay as small as the head
  changes during the run (the clamp gave offsets up to 10600 m on ex-gwf-toth). Fallback
  to the clamp when STRT is implausible: not finite, or more than
  `D = max(zmax − zmin, REFERENCE_FALLBACK_MIN_DISTANCE)` above the highest cell top
  `zmax` or below the lowest cell bottom `zmin` of the model. Such values are sentinels
  (1e30, −999 in a model at 2000 m), not heads; the clamp keeps their offsets bounded by
  the distance to the cell and the result does not depend on `r`. The number of cells that
  fall back is logged. T9.14: `headrange = (lo, hi)` (`density_head_range`) also clamps `r_n` to that range.
"""
function reference_heads(conn::Connectivity, strt::AbstractVector{<:Real}; icelltype::Union{Nothing, AbstractVector{<:Integer}} = nothing, atbottom = nothing, headrange = nothing)
    length(strt) == conn.nodesuser ||
        throw(ArgumentError("reference_heads: length(strt) = $(length(strt)), expected $(conn.nodesuser) user nodes"))
    isnothing(icelltype) || length(icelltype) == conn.nodes ||
        throw(ArgumentError("reference_heads: length(icelltype) = $(length(icelltype)), expected $(conn.nodes) reduced nodes"))
    r = Vector{Float64}(undef, conn.nodes)
    conn.nodes == 0 && return r
    zmax = maximum(conn.top)
    zmin = minimum(conn.bot)
    d = max(zmax - zmin, REFERENCE_FALLBACK_MIN_DISTANCE)
    nfallback = 0
    for n in 1:conn.nodes
        s = Float64(strt[conn.nodeuser[n]])
        c = clamp(s, conn.bot[n], conn.top[n])
        if isnothing(icelltype) || icelltype[n] != 0
            r[n] = !isnothing(atbottom) && atbottom[n] ? conn.bot[n] : c
        elseif isfinite(s) && zmin - d <= s <= zmax + d
            r[n] = isnothing(headrange) ? s : clamp(s, headrange...)
        else
            r[n] = isnan(s) ? conn.bot[n] : c
            nfallback += 1
        end
    end
    nfallback > 0 && @info "reference_heads: STRT of $nfallback confined cell(s) is more than $d m outside the model's elevation range [$zmin, $zmax]; using clamp(STRT, bot, top) as their reference head"
    return r
end

"""
    constant_heads(model::GwfSpec) -> Vector{Tuple{Int, Float64}}

The user nodes and heads of the CHD records of the first stress period that has any, for `constant_references!`.
"""
function constant_heads(model)
    out = Tuple{Int, Float64}[]
    for b in model.boundaries
        boundary_kind(b) === :CHD || continue
        p = isempty(b.periods.data) ? nothing : first(b.periods.data)
        p isa PeriodList && append!(out, zip(p.nodeu, view(p.bound, 1, :)))
    end
    return out
end

"""
    constant_references!(r, conn::Connectivity, constant) -> r

For Float32 heads (T9.22): the constant head as the reference of its cell. The rounding of the offsets of two neighbours with the same constant head is then not a head difference,
which a large conductance makes a flow between them.
"""
function constant_references!(r::Vector{Float64}, conn::Connectivity, constant)
    isempty(constant) && return r
    zmin, zmax = extrema(r)
    d = max(zmax - zmin, REFERENCE_FALLBACK_MIN_DISTANCE)
    for (nu, h) in constant
        n = 0 < nu <= conn.nodesuser ? conn.nodereduced[nu] : 0
        n > 0 && zmin - d <= h <= zmax + d && (r[n] = h)
    end
    return r
end

"""
    round_references!(r, conn::Connectivity) -> r

For Float32 heads (T9.22): round the reference heads such that their differences over the connections are exact in Float32, 24 bits of the largest one. Which value `r` has
does not matter, but a rounding error of a difference is a flow of the conductance times that error, up to the size of the budget (flow model 129 of the sweep).
"""
function round_references!(r::Vector{Float64}, conn::Connectivity)
    largest = maximum(abs, reference_differences(conn, r); init = 0.0)
    (0.0 < largest < Inf) || return r
    q = 2.0^(exponent(largest) - 22)
    return map!(x -> round(x / q) * q, r, r)
end

"""
    density_head_range(models) -> Union{Nothing, Tuple{Float64, Float64}}

T9.14: the range of the boundary heads (CHD, GHB, RIV stage, DRN elevation) of the models of one solution with BUY6 whose
first stress period is steady state; `nothing` for other models, or without such boundaries. The density flow hangs on head
differences of millimetres, and a steady first step moves the heads into this range whatever STRT is. With STRT = 35 m and heads
near 1 m (ex-gwt-henry-a) the Float32 offsets from STRT had lost those differences: concentrations 1.6e-2 off, 2e-6 with this
range. Models without BUY6 keep STRT.
"""
function density_head_range(models)
    any(m -> !isnothing(m.buy), models) || return nothing
    any(m -> is_transient(m.sto, 1), models) && return nothing
    lo, hi = Inf, -Inf
    for m in models, b in m.boundaries
        boundary_kind(b) in (:CHD, :GHB, :RIV, :DRN) || continue
        for p in b.periods.data
            for i in axes(p.bound, 2)
                v = p.bound[1, i]
                isfinite(v) && ((lo, hi) = (min(lo, v), max(hi, v)))
            end
            for t in p.ts
                (t.aux || t.col != 1 || !haskey(b.timeseries, t.name)) && continue
                lo, hi = min(lo, minimum(b.timeseries[t.name].values)), max(hi, maximum(b.timeseries[t.name].values))
            end
        end
    end
    return lo <= hi ? (lo, hi) : nothing
end

"""
    reference_differences(conn::Connectivity, r) -> Vector{Float64}

Per symmetric connection (`njas`), `Δr[jas] = r[m] − r[n]` with `n < m`, in Float64. Use
`reference_difference` to read it from a CSR row.
"""
function reference_differences(conn::Connectivity, r::AbstractVector{Float64})
    length(r) == conn.nodes || throw(ArgumentError("reference_differences: length(r) = $(length(r)), expected $(conn.nodes)"))
    Δr = Vector{Float64}(undef, conn.njas)
    for n in 1:conn.nodes, ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
        m = conn.ja[ii]
        m > n && (Δr[conn.jas[ii]] = r[m] - r[n])
    end
    return Δr
end

"""
    reference_difference(Δr, conn::Connectivity, n, ii) -> eltype(Δr)

`r[m] − r[n]` for off-diagonal entry `ii` of row `n` (`m = ja[ii]`), gathered from the
per-symmetric-connection array `Δr`: `+Δr[jas[ii]]` when `m > n`, `−Δr[jas[ii]]`
otherwise.
"""
@inline function reference_difference(Δr::AbstractVector, conn::Connectivity, n::Integer, ii::Integer)
    d = Δr[conn.jas[ii]]
    return conn.ja[ii] > n ? d : -d
end

"""
    to_offsets(r, values) -> Vector{Float64}
    to_offsets(r, values, nodes) -> Vector{Float64}

Head-like values as offsets from the cell references (PLAN.md section 3.7, rule 1), in
Float64; cast to the engine precision `T` only afterwards (`T.(to_offsets(r, v))`), so
each value is rounded once.

- `to_offsets(r, values)`: one value per reduced node, `values[n] − r[n]` (top, bottom,
  initial and old heads).
- `to_offsets(r, values, nodes)`: one value per record with reduced node `nodes[i]`,
  `values[i] − r[nodes[i]]` (boundary heads, stages, elevations). Records without a node
  (`nodes[i] <= 0`) keep their value.
"""
function to_offsets(r::AbstractVector{Float64}, values::AbstractVector{<:Real})
    length(values) == length(r) || throw(ArgumentError("to_offsets: length(values) = $(length(values)), expected $(length(r))"))
    return Float64[Float64(values[n]) - r[n] for n in eachindex(r, values)]
end

function to_offsets(r::AbstractVector{Float64}, values::AbstractVector{<:Real}, nodes::AbstractVector{<:Integer})
    length(values) == length(nodes) || throw(ArgumentError("to_offsets: $(length(values)) values for $(length(nodes)) nodes"))
    return Float64[nodes[i] > 0 ? Float64(values[i]) - r[nodes[i]] : Float64(values[i]) for i in eachindex(values, nodes)]
end
