# CHD: constant heads (gwf-chd.f90, MF6 >= 6.4; see docs/dev/mf6_notes.md).
#
# A CHD cell keeps its row in the system but is not an unknown: `chd_rp` sets its IBOUND
# to a negative value, `chd_ad` sets its head, `chd_fc` adds nothing, and the solution
# replaces its row by `h_n = head` (`sln_ls`); active neighbours see it as a fixed head.
# Its flow comes from the connection flows after the solve (`calc_chd_rate`).

"The packages that fix the dependent variable of their cells: CHD, and CNC of GWT (cnc.jl)."
const ConstantPackage = Union{BoundaryPackage{:CHD}, BoundaryPackage{:CNC}}

bound_columns(::BoundaryKind{:CHD}) = ("head",)
head_columns(::BoundaryKind{:CHD}) = (1,)

# chd_fc adds nothing (and CHD cells have IBOUND < 0, so this is never reached).
@inline formulate_record(::BoundaryKind{:CHD}, i, n, bound, h, area) = (zero(eltype(bound)), zero(eltype(bound)))

@kernel function chd_heads_kernel!(h, @Const(nodelist), @Const(bound))
    i = @index(Global)
    @inbounds begin
        n = nodelist[i]
        n > 0 && (h[n] = bound[1, i])
    end
end

"""
    apply_chd_heads!(h, pkg::ConstantPackage) -> h

Set the offset head of every constant-head cell to its CHD head (`chd_ad`: `xnew = xold
= head`; call it for the old heads too); CNC: the concentration (`cnc_ad`).
"""
function apply_chd_heads!(h, pkg::ConstantPackage)
    pkg.nbound == 0 && return h
    chd_heads_kernel!(get_backend(h), _WG)(h, pkg.nodelist, pkg.bound; ndrange = pkg.nbound)
    return h
end

# T6.6: `exg` (a Bool per CSR entry, or `nothing`) marks the exchange connections of a
# multi-model solution, which MF6's model FLOW-JA-FACE does not hold (the exchange reports
# the flow into a constant-head cell as FLOW-JA-FACE-CHD).
@inline _is_exchange(::Nothing, ipos) = false
@inline _is_exchange(exg, ipos) = @inbounds exg[ipos]

@kernel function chd_rate_kernel!(simvals, ratein, rateout, flowja, @Const(nodelist), @Const(ia), @Const(ja), @Const(ibound), exg)
    i = @index(Global)
    T = eltype(simvals)
    @inbounds begin
        n = nodelist[i]
        rate = zero(T)
        qin = zero(T)
        qout = zero(T)
        if n > 0
            for ipos in (ia[n] + Int32(1)):(ia[n + 1] - Int32(1))
                _is_exchange(exg, ipos) && continue
                q = flowja[ipos]
                rate -= q
                # chin/chout only over connections to active cells.
                if ibound[ja[ipos]] > 0
                    if q < zero(T)
                        qin -= q
                    else
                        qout += q
                    end
                end
            end
            flowja[ia[n]] += rate
        end
        simvals[i] = rate
        ratein[i] = qin
        rateout[i] = qout
    end
end

"""
    calc_chd_rate!(pkg::ConstantPackage, flowja, ia, ja, ibound; exg = nothing) -> pkg

The CHD flows (CNC: mass rates) after all connection flows are in `flowja` (`calc_chd_rate`,
`cnc_cq`): per record,
`simvals = −Σ flowja` over the cell's connections (the net flow from the boundary into
the model), `ratein` and `rateout` its split over the connections to active cells (the
listing's CHD in/out), and the rate is added to `flowja` at the diagonal `ia[n]`. `ia`,
`ja` are MF6's CSR arrays (diagonal first), `ibound` as from `boundary_ibound`. Each CHD
cell is in one record only, so the diagonal update needs no atomics. `exg` (T6.6): the
exchange entries of a multi-model solution (a Bool per entry), left out of the sums.
"""
function calc_chd_rate!(pkg::ConstantPackage, flowja, ia, ja, ibound; exg = nothing)
    pkg.nbound == 0 && return pkg
    chd_rate_kernel!(get_backend(flowja), _WG)(pkg.simvals, pkg.ratein, pkg.rateout, flowja, pkg.nodelist, ia, ja, ibound, exg; ndrange = pkg.nbound)
    return pkg
end
