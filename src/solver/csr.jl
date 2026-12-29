# Assembly of the GWF system in MF6's CSR layout and the flux-form residual (PLAN.md
# sections 3.3 and 3.7).
#
# Ports, for confined models (ICELLTYPE 0, no XT3D):
# - `npf_fc` / `fc_default_flow` (gwf-npf.f90) with `hcond` / `vcond`
#   (GwfConductanceUtils.f90): off-diagonal `a_nm = condsat_nm` when neither cell has
#   `ibound == 0`, diagonal `−Σ_m a_nm`;
# - `bnd_fc` (BoundaryPackage.f90) and `sto_fc` (gwf-sto.f90): the boundary and storage
#   terms, added by the packages' `add_to_system!` into the per-node vectors `bdiag` and
#   `brhs` of a `LinearSystem` (`add_terms!`);
# - the row adjustments of `sln_ls` (NumericalSolution.f90): an active row whose diagonal
#   is below 1e-15 in magnitude gets diagonal −1 and `rhs −= x`; a row with `ibound <= 0`
#   (constant head; no-flow cells are not in the reduced system) becomes an identity row
#   with `rhs = x`; with a symmetric solver (IMS CG) the entries of active rows in
#   constant-head columns are moved to the right-hand side (`rhs −= a_nm·x_m`, `a_nm = 0`).
#   See docs/dev/mf6_notes.md (constant heads).
#
# Heads are offsets `h' = h − r` from the per-cell references `r` (section 3.7, rule 1).
# The matrix is MF6's `A`; the right-hand side is `b' = b − A·r`: for an active row
# `b'_n = brhs_n − Σ_m a_nm·Δr_nm` (the boundary and storage terms are already formulated
# with offsets), for a constant-head row `b'_n = h'_n`.
#
# The residual (rule 2) is never computed as `b' − A·h'`. Per active row,
#
#     res_n = brhs_n − bdiag_n·h'_n − Σ_m a_nm·(h'_m − h'_n + Δr_nm),
#
# which equals `(b − A·h)_n` in exact arithmetic, with the row sum accumulated with
# compensated (Neumaier) summation in `T`, so it also works on backends without Float64.

"""
    CsrStructure{VI}

Device view of the CSR structure of a `Connectivity` (PLAN.md section 3.3; MF6 layout,
diagonal first in each row): `nodes`, `nja`, and the `Int32` vectors `ia` `(nodes + 1)`,
`ja`, `jas`, `isym` `(nja)`, `idiag = ia[1:nodes]` (diagonal positions, for
`add_to_system!` into a matrix), `inode = 1:nodes` (for `add_to_system!` into a vector
of per-node diagonal terms) and `irow` `(nja)`, the row of each entry (T4.5: kernels with
one work item per entry, whose writes are coalesced, unlike those of a work item per row).
Moved to a device with `Adapt`.
"""
struct CsrStructure{VI <: AbstractVector{Int32}}
    nodes::Int32
    nja::Int32
    ia::VI
    ja::VI
    jas::VI
    isym::VI
    idiag::VI
    inode::VI
    irow::VI
end

Adapt.@adapt_structure CsrStructure

# Without `irow`: computed from `ia` (on the host).
function CsrStructure(nodes, nja, ia::VI, ja::VI, jas::VI, isym::VI, idiag::VI, inode::VI) where {VI}
    iah = Array(ia)
    irow = Vector{Int32}(undef, Int(nja))
    for n in 1:Int(nodes), ii in iah[n]:(iah[n + 1] - 1)
        irow[ii] = n
    end
    dirow = similar(ia, Int(nja))
    copyto!(dirow, irow)
    return CsrStructure{VI}(Int32(nodes), Int32(nja), ia, ja, jas, isym, idiag, inode, dirow)
end

"""
    CsrStructure(backend, conn::Connectivity) -> CsrStructure

Copy the CSR structure of `conn` to `backend`.
"""
function CsrStructure(backend::Backend, conn::Connectivity)
    dev(x) = _device_copy(backend, x)
    return CsrStructure(
        conn.nodes, conn.nja, dev(conn.ia), dev(conn.ja), dev(conn.jas), dev(conn.isym),
        dev(conn.ia[1:conn.nodes]), dev(collect(Int32(1):conn.nodes)),
    )
end

KernelAbstractions.get_backend(csr::CsrStructure) = get_backend(csr.ia)

"""
    LinearSystem{T}

The assembled system of one model on a device, in the engine precision `T`:

- `amat` `(nja)`: MF6's matrix in CSR order (negative diagonal);
- `rhs` `(nodes)`: the right-hand side `b' = b − A·r` for offset heads;
- `bdiag`, `brhs` `(nodes)`: the sums of the boundary and storage terms of each node
  (`hcof` and `rhs` of `bnd_fc`, `−rho` and `−rho·hold` of `sto_fc`), filled by
  `add_terms!` after `reset_terms!`, and used by both `assemble!` and `flux_residual!`;
- `diag` `(nodes)` (T4.7): a contiguous copy of the diagonal of `amat`, written by
  `assemble!` and `formulate_system!` (the solver setup reads it instead of the strided
  `amat[ia[n]]`).
"""
struct LinearSystem{T <: AbstractFloat, VT <: AbstractVector{T}}
    amat::VT
    rhs::VT
    bdiag::VT
    brhs::VT
    diag::VT
end

Adapt.@adapt_structure LinearSystem

"""
    LinearSystem(backend, T, csr::CsrStructure) -> LinearSystem{T}

A zeroed system for the structure `csr` on `backend`.
"""
function LinearSystem(backend::Backend, ::Type{T}, csr::CsrStructure) where {T <: AbstractFloat}
    z(n) = KernelAbstractions.zeros(backend, T, n)
    return LinearSystem{T, typeof(z(0))}(z(csr.nja), z(csr.nodes), z(csr.nodes), z(csr.nodes), z(csr.nodes))
end

Base.eltype(::LinearSystem{T}) where {T} = T

"""
    reset_terms!(sys::LinearSystem) -> sys

Zero the boundary and storage terms `bdiag` and `brhs` (start of a formulation).
"""
function reset_terms!(sys::LinearSystem)
    fill!(sys.bdiag, zero(eltype(sys)))
    fill!(sys.brhs, zero(eltype(sys)))
    return sys
end

"""
    add_terms!(sys, csr, pkg::BoundaryPackage) -> sys
    add_terms!(sys, csr, sto::StoragePackage, hold, ibound) -> sys

Add the terms of a boundary package (after `formulate!`) or of the storage package to
`sys.bdiag` and `sys.brhs` (`add_to_system!` with `idiag = csr.inode`).
"""
function add_terms!(sys::LinearSystem, csr::CsrStructure, pkg::BoundaryPackage)
    add_to_system!(sys.bdiag, sys.brhs, csr.inode, pkg)
    return sys
end

function add_terms!(sys::LinearSystem, csr::CsrStructure, sto::StoragePackage, hold, ibound; h = hold)
    add_to_system!(sys.bdiag, sys.brhs, csr.inode, sto, hold, ibound; h)
    return sys
end

# Off-diagonal coefficient of entry `ii` (row `n`, column `m`): `condsat`, zero when either
# cell is inactive (`hcond`/`vcond` with ibound 0), and the reference difference r_m − r_n.
@inline function _connection(condsat, Δr, jas, ibound, n, m, ii)
    j = jas[ii]
    c = (ibound[n] != 0 && ibound[m] != 0) ? condsat[j] : zero(eltype(condsat))
    dr = m > n ? Δr[j] : -Δr[j]
    return c, dr
end

@kernel function assemble_kernel!(
        amat, rhs, diag, @Const(ia), @Const(ja), @Const(jas), @Const(condsat), @Const(Δr), @Const(bdiag), @Const(brhs),
        @Const(h), @Const(ibound), symmetric::Bool, tiny,
    )
    n = @index(Global)
    T = eltype(amat)
    @inbounds begin
        id = ia[n]
        i2 = ia[n + 1] - Int32(1)
        if ibound[n] > 0
            d = zero(T)
            s = brhs[n]
            for ii in (id + Int32(1)):i2
                m = ja[ii]
                a, dd, sb, _, _, _ = connection_terms(condsat, Δr, jas, ibound, h, n, m, ii)
                d -= dd
                s += sb
                if symmetric && ibound[m] < 0
                    # sln_ls, symmetric matrix: constant-head column to the right-hand side.
                    s -= a * h[m]
                    amat[ii] = zero(T)
                else
                    amat[ii] = a
                end
            end
            d += bdiag[n]
            # sln_ls: small diagonal of an active cell (DEM15).
            if abs(d) < tiny
                d = -one(T)
                s -= h[n]
            end
            amat[id] = d
            diag[n] = d
            rhs[n] = s
        else
            # sln_ls: Dirichlet (constant-head) row.
            amat[id] = one(T)
            diag[n] = one(T)
            for ii in (id + Int32(1)):i2
                amat[ii] = zero(T)
            end
            rhs[n] = h[n]
        end
    end
end

"""
    assemble!(sys::LinearSystem, csr::CsrStructure, npf::NpfModel, h, ibound; symmetric = false) -> sys

Assemble MF6's matrix `sys.amat` and the offset right-hand side `sys.rhs = b − A·r` (see
the header of src/solver/csr.jl) from the saturated conductances and reference
differences of `npf` (device arrays), the boundary and storage terms in `sys.bdiag` and
`sys.brhs`, the offset heads `h` (with the constant heads applied) and `ibound`, one work
item per row (`npf_fc`, `sln_ls`). `symmetric = true` (IMS `LINEAR_ACCELERATION CG`)
moves the constant-head columns of active rows to the right-hand side, as `sln_ls` does
for a symmetric solver.
"""
function assemble!(sys::LinearSystem, csr::CsrStructure, npf, h, ibound; symmetric::Bool = false)
    backend = get_backend(sys.amat)
    assemble_kernel!(backend, _WG)(
        sys.amat, sys.rhs, sys.diag, csr.ia, csr.ja, csr.jas, _cond_arg(npf), npf.Δr, sys.bdiag, sys.brhs, h, ibound, symmetric,
        eltype(sys)(1.0e-15); ndrange = csr.nodes,
    )
    return sys
end

# Neumaier's compensated sum: add `x` to the sum `s` with compensation `c`.
@inline function _sum_add(s::T, c::T, x::T) where {T}
    t = s + x
    c += abs(s) >= abs(x) ? (s - t) + x : (x - t) + s
    return t, c
end

@kernel function flux_residual_kernel!(
        res, scale, bound, @Const(ia), @Const(ja), @Const(jas), @Const(condsat), @Const(Δr), @Const(bdiag),
        @Const(brhs), @Const(h), @Const(ibound),
    )
    n = @index(Global)
    T = eltype(res)
    @inbounds begin
        s = zero(T)
        c = zero(T)
        sc = zero(T)
        rb = zero(T)
        if ibound[n] > 0
            hn = h[n]
            for ii in (ia[n] + Int32(1)):(ia[n + 1] - Int32(1))
                m = ja[ii]
                _, _, _, q, cnm, dr = connection_terms(condsat, Δr, jas, ibound, h, n, m, ii)
                s, c = _sum_add(s, c, -q)
                sc += abs(q)
                rb += cnm * (abs(h[m]) + abs(hn) + abs(dr))
            end
            tb = bdiag[n] * hn
            s, c = _sum_add(s, c, -tb)
            s, c = _sum_add(s, c, brhs[n])
            sc += abs(tb) + abs(brhs[n])
            rb += abs(tb) + abs(brhs[n])
        end
        res[n] = s + c
        scale === nothing || (scale[n] = sc)
        bound === nothing || (bound[n] = rb)
    end
end

"""
    flux_residual!(res, sys::LinearSystem, csr::CsrStructure, npf::NpfModel, h, ibound;
                   scale = nothing, bound = nothing) -> res

The flux-form residual (PLAN.md section 3.7, rule 2) of every row, `res_n = (b − A·h)_n`
computed as `brhs_n − bdiag_n·h'_n − Σ_m a_nm·(h'_m − h'_n + Δr_nm)` with compensated
summation in `T` (see the header of src/solver/csr.jl); zero for rows with
`ibound <= 0`. With `scale` (a vector of length `nodes`) it also stores `Σ |terms|` per
row (the denominator of the universal residual test, PLAN.md section 4), and with `bound`
the magnitude sum `Σ a_nm·(|h'_m| + |h'_n| + |Δr_nm|) + |bdiag_n·h'_n| + |brhs_n|`, which
times `eps(T)` bounds the effect of rounding the heads to `T`.
"""
function flux_residual!(res, sys::LinearSystem, csr::CsrStructure, npf, h, ibound; scale = nothing, bound = nothing)
    backend = get_backend(res)
    flux_residual_kernel!(backend, _WG)(
        res, scale, bound, csr.ia, csr.ja, csr.jas, _cond_arg(npf), npf.Δr, sys.bdiag, sys.brhs, h, ibound;
        ndrange = csr.nodes,
    )
    return res
end

# --- Fused formulation (T4.5): boundary and storage terms, assembly and residual in one pass
#
# One work item per row does what `reset_terms!`, `add_terms!` (every package, then
# storage), `assemble!` and `flux_residual!` do in sequence, with the same operations in the
# same order (bitwise the same results), so the row's connections are read once. The
# off-diagonal entries of `amat` depend only on `condsat`, `ibound` and `symmetric`; with
# `offdiag = false` they are not written (the caller knows they are unchanged), which halves
# the bytes moved: the row-parallel writes of `amat` cost as much as the rest of the kernel.

# bdiag/brhs of node n: the records of each package (`boundary_add_kernel!`), in package
# order, unrolled over the tuple. A package is `(hcof, rhs, nodeptr, noderec)` (formulated
# before) or, T4.7, `(kind, bound, area, hcof, rhs, nodeptr, noderec)`: its records are
# formulated here (`formulate_record`, as `boundary_formulate_kernel!`: zeros unless
# `ibound[n] > 0`) and `hcof`, `rhs` stored for the flows.
# T6.2: `j` accumulates the Newton–Raphson diagonal terms of the packages and storage
# (`newton_record`, `storage_jacobian`; zero without the Newton formulation), which change
# the matrix but not the residual.
@inline _add_package_terms(n, d, s, j, ::Tuple{}, h, ibound) = (d, s, j)
@inline function _add_package_terms(n, d, s, j, pkgs::Tuple, h, ibound)
    d, s, j = _package_terms(n, d, s, j, pkgs[1], h, ibound)
    return _add_package_terms(n, d, s, j, Base.tail(pkgs), h, ibound)
end

@inline function _package_terms(n, d, s, j, pkg::NTuple{4, Any}, h, ibound)
    hcof, rhs, nodeptr, noderec = pkg
    @inbounds for k in nodeptr[n]:(nodeptr[n + 1] - Int32(1))
        i = noderec[k]
        d += hcof[i]
        s += rhs[i]
    end
    return d, s, j
end

@inline function _package_terms(n, d, s, j, pkg::NTuple{7, Any}, h, ibound)
    kind, bound, area, hcof, rhs, nodeptr, noderec = pkg
    Th = eltype(hcof)
    @inbounds begin
        active = ibound[n] > 0
        for k in nodeptr[n]:(nodeptr[n + 1] - Int32(1))
            i = noderec[k]
            hc, r = zero(Th), zero(Th)
            if active
                hr = formulate_record(kind, i, n, bound, h, area)
                hc, r = convert(Th, hr[1]), convert(Th, hr[2])
                j += convert(Th, newton_record(kind, i, n, bound, h, area))
            end
            hcof[i] = hc
            rhs[i] = r
            d += hc
            s += r
        end
    end
    return d, s, j
end

# Storage (`storage_add_kernel!`): `nothing` in a steady-state period, `(rho, hold)` for
# confined storage, `(rho, hold, conv)` with convertible cells (T6.1, `storage_terms`;
# T6.2: the Newton formulation, with the Jacobian when `jac`).
@inline _add_storage_terms(n, d, s, j, ::Nothing, ibound, h, jac) = (d, s, j)
@inline function _add_storage_terms(n, d, s, j, sto::NTuple{2, Any}, ibound, h, jac)
    rho, hold = sto
    @inbounds if ibound[n] > 0
        r = rho[n]
        d = d - r
        s = s - r * hold[n]
    end
    return d, s, j
end
@inline function _add_storage_terms(n, d, s, j, sto::NTuple{3, Any}, ibound, h, jac)
    rho, hold, conv = sto
    @inbounds if ibound[n] > 0
        a1, r1, a2, r2 = storage_terms(rho, hold, conv, h, n, jac)
        d = d + a1 + a2
        s = s + r1 + r2
        jac && (j += storage_jacobian(rho, conv, h, n))
    end
    return d, s, j
end

# T6.12: `(rho, hold, conv, old)` in a time step that integrates TVS6 changes (`conv` may be
# `nothing`; `storage_terms` with the `StorageChange`).
@inline function _add_storage_terms(n, d, s, j, sto::NTuple{4, Any}, ibound, h, jac)
    rho, hold, conv, old = sto
    @inbounds if ibound[n] > 0
        a1, r1, a2, r2 = storage_terms(rho, hold, conv, h, n, jac, old)
        d = d + a1 + a2
        s = s + r1 + r2
        jac && (j += storage_jacobian(rho, conv, h, n))
    end
    return d, s, j
end

# --- Float32: what the rounding of the heads leaves (T9.22)

"""
    Remainder{V}

What the rounding to `Float32` left of the heads (or concentrations) of a model: the state is `x + low`, and at the start of the time step `old + lowold`, with `x` and `old`
the vectors of the model; `rowsum` has the sum of the entries of every row of the matrix (`FluxMatrix`). A correction of the outer iterations is far smaller than the head it changes, and the flow of a cell with a large conductance (a boundary, storage) is that
conductance times a difference far below the resolution of the head. `low` is 0 in cells that are not active. In Float64 a model has `nothing` instead, and nothing changes.

    Remainder(backend, T, n) -> Remainder or nothing
"""
struct Remainder{V <: AbstractVector}
    low::V
    lowold::V
    rowsum::V
end
Adapt.@adapt_structure Remainder

Remainder(backend::Backend, ::Type{T}, n::Integer) where {T} = nothing
Remainder(backend::Backend, ::Type{Float32}, n::Integer) = Remainder((KernelAbstractions.zeros(backend, Float32, n) for _ in 1:3)...)
_rowsum(::Nothing) = nothing
_rowsum(r::Remainder) = r.rowsum
# The state on the host in Float64, of the cells `rg`; `_set_state!` is the reverse (the BMI).
_host_state(x, ::Nothing, rg = Colon()) = Float64.(Array(view(x, rg)))
_host_state(x, r::Remainder, rg = Colon()) = Float64.(Array(view(x, rg))) .+ Array(view(r.low, rg))
# The same for the state at the start of the time step.
_host_old_state(x, ::Nothing, rg = Colon()) = Float64.(Array(view(x, rg)))
_host_old_state(x, r::Remainder, rg = Colon()) = Float64.(Array(view(x, rg))) .+ Array(view(r.lowold, rg))
function _set_state!(x, r, v)
    _copy_values!(x, eltype(x).(v))
    r === nothing || _copy_values!(r.low, Float32[abs(y) < 1.0e20 ? y - Float32(y) : 0.0 for y in v])  # not HDRY
    return x
end
# To the device; `dest` can be the part of a model in the arrays of its solution.
_copy_values!(dest::AbstractVector, x::Vector) = copyto!(dest, x)
_copy_values!(dest::SubArray, x::Vector) = copyto!(parent(dest), first(only(parentindices(dest))), x, 1, length(x))
_part(::Nothing, rg) = nothing
_part(r::Remainder, rg) = Remainder(view(r.low, rg), view(r.lowold, rg), view(r.rowsum, rg))

"""
    FluxMatrix(values, rowsum)

The matrix `values` with the sum of each row, computed before it was rounded into the diagonal (T9.22, Float32). A row of the product with `x` is then
`Σ a_nm·(x_m − x_n) + rowsum_n·x_n`. Of a cell without boundary or storage the sum is 0, but its diagonal in Float32 is off by `eps·|a_nn|`: a sink that in a nearly steady model
(long sections, groundwater age) is as large as the recharge, and no inner solve can find the heads then.
"""
struct FluxMatrix{V <: AbstractVector, W <: AbstractVector}
    values::V
    rowsum::W
end
Adapt.@adapt_structure FluxMatrix
Base.@propagate_inbounds Base.getindex(a::FluxMatrix, i) = a.values[i]
Base.eltype(a::FluxMatrix) = eltype(a.values)
_flux_matrix(amat, ::Nothing) = amat
_flux_matrix(amat, r::Remainder) = FluxMatrix(amat, r.rowsum)
_entries(amat) = amat
_entries(a::FluxMatrix) = a.values
_row_sums(amat) = nothing
_row_sums(a::FluxMatrix) = a.rowsum

# `x + y` and what its rounding leaves (Knuth).
@inline function _two_sum(x, y)
    s = x + y
    b = s - x
    return s, (x - (s - b)) + (y - b)
end

# `x − y + dr`, the difference of two heads from their offsets. In Float32 as if rounded once: the offsets can be large, and their difference is multiplied with the conductance.
@inline _head_difference(x, y, dr) = x - y + dr
@inline function _head_difference(x::Float32, y::Float32, dr::Float32)
    s, e = _two_sum(x, -y)
    t, f = _two_sum(s, dr)
    return t + (e + f)
end

# `r` less what the rounding of the flow `q = c·(x − y + dr)` left, in Float32. Where flows are large, that is more than what the outer iterations are to solve (the synthetic coupling model: corrections of
# 5e-6 m in every one). A flow with another formula (PERCHED, BUY6) keeps its rounding.
@inline _less_rounding(r, q, c, x, y, dr) = r
@inline _sum_rounding(s, c) = zero(s)
@inline _sum_rounding(s::Float32, c::Float32) = _two_sum(s, c)[2]
@inline function _less_rounding(r::Float32, q::Float32, c::Float32, x::Float32, y::Float32, dr::Float32)
    s, e = _two_sum(x, -y)
    t, f = _two_sum(s, dr)
    d, g = _two_sum(t, e + f)
    return c * d == q ? r - (fma(c, d, -q) + c * g) : r
end

# The storage of a row: how fast the rate changes with the head at the start of the step (`_storage_slopes`).
@inline _old_storage_slope(n, ::Nothing) = false
@inline function _old_storage_slope(n, sto::Tuple)
    rho, hold = sto[1], sto[2]
    conv = length(sto) > 2 ? sto[3] : nothing
    old = length(sto) > 3 ? sto[4] : nothing
    a, b = old === nothing ? _storage_slopes(rho, _rho2(conv), conv, hold, n) : _storage_slopes(old.rhoold, old.rho2old, conv, hold, n)
    return a + b
end

@kernel function remainder_residual_kernel!(res, @Const(amat), @Const(ia), @Const(ja), @Const(low), @Const(lowold), @Const(rowsum), @Const(ibound), sto)
    n = @index(Global)
    @inbounds if ibound[n] > Int32(0)
        s = _old_storage_slope(n, sto) * lowold[n]
        s += rowsum[n] * low[n]
        for ii in (ia[n] + Int32(1)):(ia[n + 1] - Int32(1))
            s += amat[ii] * (low[ja[ii]] - low[n])
        end
        res[n] -= s
    end
end

# The residual of `x + low` from that of `x`: `res − A·low`, and the storage of `lowold`.
remainder_residual!(res, ::Nothing, amat, csr, ibound, sto) = res
function remainder_residual!(res, r::Remainder, amat, csr, ibound, sto)
    remainder_residual_kernel!(get_backend(res), _WG)(res, amat, csr.ia, csr.ja, r.low, r.lowold, r.rowsum, ibound, sto; ndrange = length(res))
    return res
end

@kernel function start_remainder_kernel!(low, lowold, @Const(ibound), retry::Bool)
    n = @index(Global)
    @inbounds begin
        ibound[n] > Int32(0) || (low[n] = lowold[n] = zero(eltype(low)))
        retry ? (low[n] = lowold[n]) : (lowold[n] = low[n])
    end
end

# At the start of a time step, or (`retry`) of another try of it.
start_remainder!(::Nothing, ibound; retry::Bool = false) = nothing
function start_remainder!(r::Remainder, ibound; retry::Bool = false)
    start_remainder_kernel!(get_backend(r.low), _WG)(r.low, r.lowold, ibound, retry; ndrange = length(r.low))
    return nothing
end

# The boundary and storage terms of a row in the residual. In Float32 record by record, as the budget has them (`boundary_simvals_kernel!`, `storage_rates`): the sums `bd` and `br` lose the
# small ones next to a large conductance.
@inline function _add_cell_terms(rs, rc, sc, n, hn, bd, br, pkgs, sto, h)
    tb = bd * hn
    rs, rc = _sum_add(rs, rc, -tb)
    rs, rc = _sum_add(rs, rc, br)
    return rs, rc, sc + (abs(tb) + abs(br))
end
@inline function _add_cell_terms(rs::Float32, rc, sc, n, hn, bd, br, pkgs, sto, h)
    rs, rc, sc = _add_package_flows(rs, rc, sc, n, hn, pkgs)
    sto === nothing && return rs, rc, sc
    q, qy = storage_rates(sto[1], sto[2], length(sto) > 2 ? sto[3] : nothing, h, n, length(sto) > 3 ? sto[4] : nothing)
    rs, rc = _sum_add(rs, rc, -q)
    rs, rc = _sum_add(rs, rc, -qy)
    return rs, rc, sc + abs(q) + abs(qy)
end

@inline _add_package_flows(rs, rc, sc, n, hn, ::Tuple{}) = (rs, rc, sc)
@inline function _add_package_flows(rs, rc, sc, n, hn, pkgs::Tuple)
    hcof, rhs, nodeptr, noderec = pkgs[1][(end - 3):end]
    @inbounds for k in nodeptr[n]:(nodeptr[n + 1] - Int32(1))
        i = noderec[k]
        p = hcof[i] * hn
        q, e = _two_sum(p, -rhs[i])
        rs, rc = _sum_add(rs, rc, -q)
        rc -= e + fma(hcof[i], hn, -p)
        sc += abs(q)
    end
    return _add_package_flows(rs, rc, sc, n, hn, Base.tail(pkgs))
end

@kernel function formulate_kernel!(
        amat, rhs, diag, bdiag, brhs, res, scale, @Const(ia), @Const(ja), @Const(jas), @Const(condsat), @Const(Δr),
        @Const(h), @Const(ibound), pkgs, sto, symmetric::Bool, offdiag::Bool, terms::Bool, tiny, jac::Bool, rowsum,
    )
    n = @index(Global)
    T = eltype(amat)
    @inbounds begin
        bd, br, jd = _add_package_terms(n, zero(T), zero(T), zero(T), pkgs, h, ibound)
        bd, br, jd = _add_storage_terms(n, bd, br, jd, sto, ibound, h, jac)
        if terms
            bdiag[n] = bd
            brhs[n] = br
        end
        id = ia[n]
        i2 = ia[n + 1] - Int32(1)
        # residual (flux_residual_kernel!)
        rs = zero(T)
        rc = zero(T)
        sc = zero(T)
        if ibound[n] > 0
            d = zero(T)
            e = zero(T)
            s = br
            hn = h[n]
            for ii in (id + Int32(1)):i2
                m = ja[ii]
                a, dd, sb, q, c, dr = connection_terms(condsat, Δr, jas, ibound, h, n, m, ii, jac)
                d -= dd
                s += sb
                rs, rc = _sum_add(rs, rc, -q)
                rc = _less_rounding(rc, q, c, h[m], hn, dr)
                sc += abs(q)
                if symmetric && ibound[m] < 0
                    s -= a * h[m]
                    e -= dd
                    offdiag && (amat[ii] = zero(T))
                else
                    e += a - dd
                    offdiag && (amat[ii] = a)
                end
            end
            d += bd
            if jac
                # Newton–Raphson diagonal terms (T6.2): `J` on the diagonal, `J·h'` on the
                # right-hand side (`sto_fn`, `wel_fn`, `drn_fn`).
                d += jd
                s += jd * hn
                e += jd
            end
            e += bd
            if abs(d) < tiny
                d = e = -one(T)
                s -= hn
            end
            rowsum === nothing || (rowsum[n] = e)
            amat[id] = d
            diag[n] = d
            terms && (rhs[n] = s)
            rs, rc, sc = _add_cell_terms(rs, rc, sc, n, hn, bd, br, pkgs, sto, h)
        else
            amat[id] = one(T)
            diag[n] = one(T)
            rowsum === nothing || (rowsum[n] = one(T))
            if offdiag
                for ii in (id + Int32(1)):i2
                    amat[ii] = zero(T)
                end
            end
            terms && (rhs[n] = h[n])
        end
        res[n] = rs + rc
        scale === nothing || (scale[n] = sc)
    end
end

"""
    formulate_system!(sys, res, csr, npf, h, ibound, packages, storage; symmetric = false,
                      offdiag = true, terms = true, scale = nothing, jac = false, rowsum = nothing) -> sys

`reset_terms!`, `add_terms!` of the boundary packages and storage, `assemble!` and
`flux_residual!` in one kernel (T4.5), with bitwise the same results. `packages`: a tuple
of `(hcof, rhs, nodeptr, noderec)` per boundary package with records (after its
`formulate!`), in package order, or (T4.7) of `(BoundaryKind{K}(), bound, area, hcof, rhs,
nodeptr, noderec)`, whose records are formulated in the same kernel (as `formulate!` of the
package would, also storing `hcof` and `rhs`; records without a cell are not written); `storage`: `(rho, hold)` in a transient period (`(rho, hold, conv)` with convertible
storage, T6.1), otherwise `nothing`. `offdiag = false` skips writing the off-diagonal entries of `sys.amat`; valid
only when they were written by an earlier call with the same `ibound` and `symmetric` (they
depend on nothing else). `sys.diag` is always written; `terms = false` (T4.7, the solver's
path: nothing there reads them) skips writing `sys.rhs`, `sys.bdiag` and `sys.brhs`.
`jac = true` (T6.2, the Newton formulation) adds the Newton–Raphson terms to the matrix
and the right-hand side (`npf_fn`, `sto_fn`, `bnd_fn`; the residual is the same); `bdiag`
and `brhs` keep the terms without them. `rowsum`: see `FluxMatrix`.
"""
function formulate_system!(
        sys::LinearSystem, res, csr::CsrStructure, npf, h, ibound, packages::Tuple, storage;
        symmetric::Bool = false, offdiag::Bool = true, terms::Bool = true, scale = nothing, jac::Bool = false, rowsum = nothing,
    )
    backend = get_backend(sys.amat)
    formulate_kernel!(backend, _WG)(
        sys.amat, sys.rhs, sys.diag, sys.bdiag, sys.brhs, res, scale, csr.ia, csr.ja, csr.jas, _cond_arg(npf), npf.Δr, h, ibound,
        packages, storage, symmetric, offdiag, terms, eltype(sys)(1.0e-15), jac, rowsum; ndrange = csr.nodes,
    )
    return sys
end

@kernel function spmv_kernel!(y, @Const(amat), @Const(ia), @Const(ja), @Const(x))
    n = @index(Global)
    T = eltype(y)
    @inbounds begin
        s = zero(T)
        for ii in ia[n]:(ia[n + 1] - Int32(1))
            s += T(amat[ii]) * T(x[ja[ii]])
        end
        y[n] = s
    end
end

"""
    spmv!(y, amat, csr::CsrStructure, x) -> y

`y = A·x` for the matrix `amat` in the CSR layout of `csr` (SPARSKIT `amux`, used by
ImsLinearBase.f90), one work item per row, accumulated in `eltype(y)`.
"""
function spmv!(y, amat, csr::CsrStructure, x)
    spmv_kernel!(get_backend(y), _WG)(y, amat, csr.ia, csr.ja, x; ndrange = csr.nodes)
    return y
end
