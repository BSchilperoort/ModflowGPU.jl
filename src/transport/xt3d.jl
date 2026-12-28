# T9.6: dispersion with XT3D, MF6's default in DSP6 (gwt-dsp.f90 `dsp_ad`, `dsp_fc`, `dsp_cq`; Xt3dInterface.f90 `xt3d_fcpc`,
# `xt3d_load`, `xt3d_areas`, `xt3d_fc`, `xt3d_rhs`, `xt3d_flowja`; Xt3dAlgorithm.f90 `qconds`, `abhats`, `getrot`, `tranvc`,
# `abwts`). The dispersion tensors, and with a water table also the directions between the cells, change with the
# flows, so everything is computed in kernels; the XT3D of flow models (src/gwf/xt3d.jl) computes its coefficients on the host.
#
# The mass flow into `n` from `m > n` is
#
#     chat01·(c_m − c_n) + Σ_i chati0_i·(c_i − c_n) − Σ_j chat1j_j·(c_j − c_m)
#
# over the other neighbours `i` of `n` and `j` of `m`. `chat01` is `coef` per symmetric connection. The others are in `cross`: a
# block of `k × k` for a cell with `k` neighbours, row `il0` for its connection `il0` and column `il` for the neighbour `il`. The diagonal of
# the block, which has no term, keeps `ahat`, what the cell alone would give for `chat01`.
#
# `abhats` in this form: the flow normal to the face is `vnᵀ·D·∇c`, and `∇c` is estimated from the differences with all
# neighbours: `∇c = (c_m − c_n)/dl·g0 + Σ_i (c_i − c_n)/L_i·g_i`. The vectors `g` depend on the geometry alone and are computed in the type
# `_geometry_type(T)`; `D·vn` and its products with them are in `T`.

"""
    DoubleSingle

A number as the sum of two `Float32` (48 bits). The geometry of XT3D needs it in Float32: MF6 tells directions apart
that differ by 1e-10, and a slope of 1e-9 between the cell centres already changes the weights of the neighbours (`abwts`).
"""
struct DoubleSingle
    hi::Float32
    lo::Float32
end

DoubleSingle(x::Float32) = DoubleSingle(x, 0.0f0)
DoubleSingle(x::Float64) = (hi = Float32(x); DoubleSingle(hi, isfinite(hi) ? Float32(x - Float64(hi)) : 0.0f0))
Base.Float32(x::DoubleSingle) = x.hi
Base.Float64(x::DoubleSingle) = Float64(x.hi) + Float64(x.lo)
Base.zero(::Type{DoubleSingle}) = DoubleSingle(0.0f0)
Base.one(::Type{DoubleSingle}) = DoubleSingle(1.0f0)

@inline _quick_sum(a::Float32, b::Float32) = (s = a + b; DoubleSingle(s, b - (s - a)))
@inline function _two_sum(a::Float32, b::Float32)
    s = a + b
    t = s - a
    return s, (a - (s - t)) + (b - t)
end
@inline function Base.:+(a::DoubleSingle, b::DoubleSingle)
    s, e = _two_sum(a.hi, b.hi)
    t, f = _two_sum(a.lo, b.lo)
    x = _quick_sum(s, e + t)
    return _quick_sum(x.hi, x.lo + f)
end
@inline Base.:-(a::DoubleSingle) = DoubleSingle(-a.hi, -a.lo)
@inline Base.:-(a::DoubleSingle, b::DoubleSingle) = a + (-b)
@inline function Base.:*(a::DoubleSingle, b::DoubleSingle)
    p = a.hi * b.hi
    return _quick_sum(p, fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi))
end
@inline function Base.:/(a::DoubleSingle, b::DoubleSingle)
    q1 = a.hi / b.hi
    r = a - b * DoubleSingle(q1)
    q2 = r.hi / b.hi
    r -= b * DoubleSingle(q2)
    return _quick_sum(q1, q2) + DoubleSingle(r.hi / b.hi)
end
@inline function Base.sqrt(a::DoubleSingle)
    a.hi > 0.0f0 || return zero(DoubleSingle)
    s = sqrt(a.hi)
    r = a - DoubleSingle(s) * DoubleSingle(s)
    return _quick_sum(s, r.hi / (2.0f0 * s))
end
@inline Base.abs(a::DoubleSingle) = a.hi < 0.0f0 ? -a : a
@inline Base.:<(a::DoubleSingle, b::DoubleSingle) = a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo)
@inline Base.isless(a::DoubleSingle, b::DoubleSingle) = a < b

_geometry_type(::Type{Float64}) = Float64
_geometry_type(::Type{Float32}) = DoubleSingle

"""
    Xt3dGeometry

What `xt3d_load` and `xt3d_areas` take from the grid, on the device. Per symmetric connection (lower-numbered cell first):
`face`, `normal` and `sill` as in `Dispersion`, `width` (HWVA), `cl1`, `cl2`. Per cell, in the type `_geometry_type(T)`: `bot`, `thk`, and for
DISV and DISU the centres `xc`, `yc`. `disu`: a vertical connection follows the cell centres too.
"""
struct Xt3dGeometry{F, V, M, W}
    face::F
    normal::M
    sill::M
    width::V
    cl1::V
    cl2::V
    bot::W
    thk::W
    xc::W
    yc::W
    disu::Bool
end
Adapt.@adapt_structure Xt3dGeometry

function Xt3dGeometry(backend::Backend, ::Type{T}, conn::Connectivity) where {T}
    G = _geometry_type(T)
    dev(a) = _device_copy(backend, a)
    face, normal, sill = _dispersion_faces(conn)
    centre(x) = dev(conn.grid === :dis ? G[] : G.(x))
    return Xt3dGeometry(
        dev(face), dev(T.(normal)), dev(T.(sill)), dev(T.(conn.hwva)), dev(T.(conn.cl1)), dev(T.(conn.cl2)),
        dev(G.(conn.bot)), dev(G.(conn.top .- conn.bot)), centre(conn.xc), centre(conn.yc), conn.grid === :disu,
    )
end

"""
    Xt3dDispersion

DSP6 with XT3D: the `tensor` of the cells, the `geometry`, and the coefficients (header of this file): `coef` `(njas)`, `cross` with
the first entry of the block of each cell in `ptr`, and `diag` `(nodes)`, the part of the matrix diagonal. `lagged`: the matrix has the terms of
`coef` only and the structure of the grid (XT3D_RHS; also where all `cross` are zero, `_is_straight`).
"""
struct Xt3dDispersion{D <: DispersionTensor, X <: Xt3dGeometry, V, VI}
    tensor::D
    geometry::X
    coef::V
    cross::V
    ptr::VI
    diag::V
    lagged::Bool
end
Adapt.@adapt_structure Xt3dDispersion

function Xt3dDispersion(backend::Backend, ::Type{T}, dsp::DspSpec, porosity::Vector{Float64}, conn::Connectivity; lagged::Bool) where {T}
    n = Int(conn.nodes)
    ptr = Vector{Int32}(undef, n)
    next = 1
    for i in 1:n
        ptr[i] = next
        next += Int(conn.ia[i + 1] - conn.ia[i] - 1)^2
    end
    z(k) = KernelAbstractions.zeros(backend, T, k)
    return Xt3dDispersion(
        DispersionTensor(backend, T, dsp, porosity, conn), Xt3dGeometry(backend, T, conn), z(Int(conn.njas)), z(next - 1), _device_copy(backend, ptr), z(n), lagged,
    )
end

"""
    check_xt3d_dispersion(spec::AbstractTransportSpec, flowdis)

MF6's errors of `xt3d_ar` for a DISU grid without vertices or ANGLDEGX; `flowdis`: the grid of the flow model.
"""
function check_xt3d_dispersion(spec::AbstractTransportSpec, flowdis)
    dis = spec.dis
    # T7.2: as for flow models (`check_xt3d`).
    any(d -> d isa DisSpec && !isnothing(d.spherical), (dis, flowdis)) && unsupported(spec.dsp.file, "DSP6 package with XT3D on a DIS grid with spherical geometry (use XT3D_OFF)")
    dis isa DisuSpec || return nothing
    path = uppercase(spec.name) * "/XT3D"
    dis.nvert > 0 || throw(
        MF6InputError(
            dis.file, 0, "Vertices not specified for discretization package, but XT3D is active: $path. Vertices must be specified in discretization package in order to use XT3D.",
        ),
    )
    isnothing(dis.angldegx) && throw(
        MF6InputError(
            dis.file, 0, "ANGLDEGX is not specified in the DIS package, but XT3D is active: $path. ANGLDEGX must be provided in discretization package in order to use XT3D.",
        ),
    )
    return nothing
end

# Whether no cell has two neighbours in different directions (`getrot`: `iml0 = 0` everywhere) at full saturation: a straight row or column.
function _is_straight(conn::Connectivity)
    all(n -> conn.ia[n + 1] - conn.ia[n] <= 3, 1:Int(conn.nodes)) || return false
    vector(n, ii) = first(_xt3d_connection_vector(conn, n, conn.ja[ii], false, conn.ihc[conn.jas[ii]], conn.jas[ii]))
    return all(1:Int(conn.nodes)) do n
        i = conn.ia[n]
        conn.ia[n + 1] - i < 3 || abs(sum(vector(n, i + 1) .* vector(n, i + 2))) >= 1.0 - 1.0e-10
    end
end

# Whether the model computes the connection of entry `ii` of `ja` (MF6's `con%mask`): `mask` is `nothing` when it computes them all. An interface model
# computes the others (T9.10).
@inline _computes(::Nothing, ii) = true
@inline _computes(mask, ii) = @inbounds mask[ii]

# The entry of the matrix for entry `ii` of row `n` of a grid, whose row starts at `id`: the same one for a model alone in its solution.
@inline _entry(::Nothing, n, id, ii) = ii
@inline _entry(own, n, id, ii) = @inbounds own[n] + ii - id

# ---------------------------------------------------------------------------------------
# Coefficients
# ---------------------------------------------------------------------------------------

@inline _dot3(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
@inline _add3(a, b) = (a[1] + b[1], a[2] + b[2], a[3] + b[3])
@inline _plus3(a, x, b, y) = (a[1] * x + b[1] * y, a[2] * x + b[2] * y, a[3] * x + b[3] * y)

# `connection_vector` (Dis.f90, Disv.f90, Disu.f90) from `n` to `m`, connection `j`, and `dl` and `dln` of `xt3d_load`: the unit vector and
# the lengths of the parts in `n` and in `m`.
@inline function _xt3d_link(g::Xt3dGeometry, sat, n, m, j)
    G = eltype(g.bot)
    T = eltype(g.width)
    @inbounds begin
        f = g.face[j]
        half, up = T(0.5), m < n
        vertical = f == _DISP_VERTICAL
        # The part of the cell under water counts for horizontal connections only.
        zn = g.bot[n] + G(vertical ? half : half * sat[n]) * g.thk[n]
        zm = g.bot[m] + G(vertical ? half : half * sat[m]) * g.thk[m]
        dz = zm - zn
        a, b = G(g.cl1[j]), G(g.cl2[j])
        if vertical && !g.disu
            v, len = (zero(G), zero(G), up ? one(G) : -one(G)), abs(dz)
        else
            if f == _DISP_X || f == _DISP_Y  # DIS: rows go down in y
                ds = a + b
                dx = f == _DISP_X ? (up ? -ds : ds) : zero(G)
                dy = f == _DISP_Y ? (up ? ds : -ds) : zero(G)
            else
                dx, dy = g.xc[m] - g.xc[n], g.yc[m] - g.yc[n]
            end
            len = sqrt(dx * dx + dy * dy + dz * dz)
            v = (dx / len, dy / len, dz / len)
        end
        cn, cm = up ? (b, a) : (a, b)
        oosum = one(G) / (a + b)
    end
    return v, len * cn * oosum, len * cm * oosum
end

# `connection_normal`, from `n` to `m`.
@inline function _xt3d_normal(g::Xt3dGeometry, n, m, j)
    T = eltype(g.width)
    z, o = zero(T), one(T)
    @inbounds f = g.face[j]
    s = m < n ? -o : o
    f == _DISP_VERTICAL && return (z, z, -s)
    f == _DISP_X && return (s, z, z)
    f == _DISP_Y && return (z, -s, z)
    return @inbounds (s * g.normal[1, j], s * g.normal[2, j], z)
end

# `xt3d_areas` (not Newton) as seen from `n`.
@inline function _xt3d_area(g::Xt3dGeometry, sat, n, m, j)
    T = eltype(g.width)
    @inbounds begin
        f = g.face[j]
        f == _DISP_VERTICAL && return g.width[j]
        t = sat[n] * T(g.thk[n])
        if f == _DISP_STAGGERED
            i = n < m ? 1 : 3
            t = max(min(t, g.sill[i + 1, j]) - g.sill[i, j], zero(T))
        end
        return g.width[j] * t
    end
end

# `D·v` for the dispersion tensor of cell `n` (`xt3d_fillrmatck`).
@inline function _tensor_times(d, dir, n, v)
    @inbounds begin
        c1, s1, c2, s2 = dir[1, n], dir[2, n], dir[3, n], dir[4, n]
        h = c1 * v[1] + s1 * v[2]
        a = d[1, n] * (h * c2 + v[3] * s2)
        b = d[2, n] * (c1 * v[2] - s1 * v[1])
        c = d[3, n] * (v[3] * c2 - h * s2)
    end
    hh = a * c2 - c * s2
    return hh * c1 - b * s1, hh * s1 + b * c1, a * s2 + c * c2
end

# `dl4wt` of `abwts`: the distance between the middle of a connection of length `len` and the face at `dl`; `a`: the cosine of the angle.
@inline function _xt3d_distance(len, dl, a)
    G = typeof(len)
    dlm = G(0.5f0) * len
    e = dlm - dl
    f = one(G) - a
    return sqrt(e * e + G(2.0f0) * dlm * dl * (f < zero(G) ? zero(G) : f))
end

@inline _positive(x) = !(x < zero(typeof(x)))

# The other neighbours of `n` with water, in the coordinates of connection `il0` (`tranvc`): `(a1, a2, a3)`, the length, and the
# distance for the weights, after whether it counts.
@inline function _xt3d_neighbour(g, sat, wet, ia, ja, jas, n, il, il0, e1, e2, e3, dl)
    z = zero(typeof(dl))
    @inbounds begin
        ii = ia[n] + il
        m = ja[ii]
        (il != il0 && wet[m] > zero(eltype(wet))) || return false, (z, z, z), z, z
        v, l1, l2 = _xt3d_link(g, sat, n, m, jas[ii])
    end
    a = _dot3(v, e1)
    len = l1 + l2
    return true, (a, _dot3(v, e2), _dot3(v, e3)), len, _xt3d_distance(len, dl, a)
end

# `ahat` and `bhat` of `abhats` for connection `il0` of cell `n`, in row `il0` of its block (from `p + 1`), `k` neighbours.
@inline function _xt3d_side!(cross, p, k, g::Xt3dGeometry, sat, wet, d, dir, ia, ja, jas, n, il0)
    T, G = eltype(cross), eltype(g.bot)
    z, tiny = zero(G), G(T(1.0e-10))
    @inbounds begin
        ii0 = ia[n] + il0
        m, j = ja[ii0], jas[ii0]
        e1, dl, _ = _xt3d_link(g, sat, n, m, j)
        area = _xt3d_area(g, sat, n, m, j)
        q = _tensor_times(d, dir, n, _xt3d_normal(g, n, m, j))
        # `getrot`: the neighbour whose direction differs most from `e1`.
        most, vmax, cmp = one(G) - tiny, e1, z
        other = false
        allhc = g.face[j] != _DISP_VERTICAL
        for il in Int32(1):k
            cross[p + il] = zero(T)
            il == il0 && continue
            ii = ia[n] + il
            wet[ja[ii]] > zero(T) || continue
            allhc &= g.face[jas[ii]] != _DISP_VERTICAL
            v, _, _ = _xt3d_link(g, sat, n, ja[ii], jas[ii])
            a = _dot3(v, e1)
            if abs(a) < most
                most, vmax, cmp, other = abs(a), v, a, true
            end
        end
        if !other
            cross[p + il0] = _dot3(q, map(T, e1)) / T(dl) * area
            return nothing
        end
        f = one(G) / sqrt(one(G) - cmp * cmp)
        e2 = ((vmax[1] - cmp * e1[1]) * f, (vmax[2] - cmp * e1[2]) * f, (vmax[3] - cmp * e1[3]) * f)
        e3 = (e1[2] * e2[3] - e1[3] * e2[2], e1[3] * e2[1] - e1[1] * e2[3], e1[1] * e2[2] - e1[2] * e2[1])
        # `abwts` for both perpendicular directions.
        s2, s3, most2, most3 = z, z, z, z
        for il in Int32(1):k
            counts, a, _, dist = _xt3d_neighbour(g, sat, wet, ia, ja, jas, n, il, il0, e1, e2, e3, dl)
            counts || continue
            a2, a3 = abs(a[2]), abs(a[3])
            most2 < a2 && (most2 = a2)
            most3 < a3 && (most3 = a3)
            s2 += a2 * dist
            s3 += a3 * dist
        end
        third = !allhc && tiny < most3
        s2 += tiny * s2
        s3 += tiny * s3
        t2, t3, acd, aed, ace, ade = z, z, z, z, z, z
        for il in Int32(1):k
            counts, a, _, dist = _xt3d_neighbour(g, sat, wet, ia, ja, jas, n, il, il0, e1, e2, e3, dl)
            counts || continue
            w2, w3 = _xt3d_weights(a, dist, s2, s3)
            t2 += w2 * a[2]
            t3 += w3 * a[3]
            acd += w2 * a[1]
            aed += w2 * a[3]
            ace += w3 * a[1]
            ade += w3 * a[2]
        end
        # The attenuation: `most2` cannot be that small after `getrot`, nor `most3` with `third`.
        f2, f3 = one(G) / t2, third ? one(G) / t3 : z
        third || (ace = ade = z)
        acd, aed, ace, ade = acd * f2, aed * f2, ace * f3, ade * f3
        oodet = one(G) / (one(G) - ade * aed)
        alphad, alphae = (acd - ace * aed) * oodet, (ace - acd * ade) * oodet
        g0 = map(T, _add3(e1, _plus3(e2, -alphad, e3, -alphae)))
        cross[p + il0] = _dot3(q, g0) / T(dl) * area
        for il in Int32(1):k
            counts, a, len, dist = _xt3d_neighbour(g, sat, wet, ia, ja, jas, n, il, il0, e1, e2, e3, dl)
            counts || continue
            w2, w3 = _xt3d_weights(a, dist, s2, s3)
            b2, b3 = w2 * f2, third ? w3 * f3 : z
            betad, betae = (b2 - b3 * aed) * oodet, (b3 - b2 * ade) * oodet
            gi = map(T, _plus3(e2, betad, e3, betae))
            cross[p + il] = _dot3(q, gi) / T(len) * area
        end
    end
    return nothing
end

# The weights `bd` and `be` of `abwts` before they are normalised.
@inline function _xt3d_weights(a, dist, s2, s3)
    a2, a3 = abs(a[2]), abs(a[3])
    w2, w3 = (s2 - a2 * dist) * a2, (s3 - a3 * dist) * a3
    return _positive(a[2]) ? w2 : -w2, _positive(a[3]) ? w3 : -w3
end

@kernel function xt3d_side_kernel!(cross, @Const(ptr), @Const(ia), @Const(ja), @Const(jas), g, @Const(sat), @Const(wet), @Const(d), @Const(dir))
    i = @index(Global)
    T = eltype(cross)
    @inbounds begin
        n = Int32(i)
        k = ia[n + 1] - ia[n] - Int32(1)
        p = ptr[n] - Int32(1)
        for il0 in Int32(1):k
            if wet[n] > zero(T) && wet[ja[ia[n] + il0]] > zero(T)
                _xt3d_side!(cross, p, k, g, sat, wet, d, dir, ia, ja, jas, n, il0)
            else
                for il in Int32(1):k
                    cross[p + il] = zero(T)
                end
            end
            p += k
        end
    end
end

# `qconds`: the weights of the two sides, and the coefficients. `diag` is without the connections that `mask` leaves out (`_computes`).
@kernel function xt3d_weight_kernel!(coef, cross, diag, @Const(ptr), @Const(ia), @Const(ja), @Const(jas), @Const(isym), g, @Const(sat), lagged::Bool, mask)
    i = @index(Global)
    T = eltype(coef)
    @inbounds begin
        n = Int32(i)
        k = ia[n + 1] - ia[n] - Int32(1)
        p = ptr[n] - Int32(1)
        s = zero(T)
        for il0 in Int32(1):k
            ii = ia[n] + il0
            m, j = ja[ii], jas[ii]
            km = ia[m + 1] - ia[m] - Int32(1)
            il1 = isym[ii] - ia[m]
            mine, other = cross[p + il0], cross[ptr[m] + (il1 - Int32(1)) * (km + Int32(1))]
            lower = n < m
            c, w = zero(T), zero(T)
            if (lower ? _xt3d_area(g, sat, n, m, j) : _xt3d_area(g, sat, m, n, j)) != zero(T)
                denom = mine + other
                if abs(denom) > T(2.220446049250313e-16)  # DPREC
                    w = other / denom
                    c = mine * w
                else
                    # `wght1 = 1`: the side of the higher-numbered cell alone.
                    w = lower ? zero(T) : one(T)
                    c = lower ? other : mine
                end
            end
            on = _computes(mask, ii)
            on && (s += c)
            for il in Int32(1):k
                il == il0 && continue
                x = cross[p + il] * w
                cross[p + il] = x
                lagged || !on || (s += x)
            end
            lower && (coef[j] = c)
            p += k
        end
        diag[n] = -s
    end
end

"""
    dispersion_coefficients!(dsp::Xt3dDispersion, field, csr; wet = field.sat, mask = nothing) -> dsp

The ellipses and the XT3D coefficients (`calcdispellipse`, `xt3d_fcpc`) for the flows of `field`; `csr` is the connectivity on the device. `wet`: the cells that
count, above 0 (every cell of an interface model, whose IBOUND is always 1 in MF6); `mask`: the connections in the matrix (`_computes`).
"""
function dispersion_coefficients!(dsp::Xt3dDispersion, field, csr; wet = field.sat, mask = nothing)
    backend, n = get_backend(dsp.coef), Int(csr.nodes)
    t = dispersion_ellipse!(dsp.tensor, wet, field.spdis)
    xt3d_side_kernel!(backend, _WG)(dsp.cross, dsp.ptr, csr.ia, csr.ja, csr.jas, dsp.geometry, field.sat, wet, t.d, t.dir; ndrange = n)
    xt3d_weight_kernel!(backend, _WG)(dsp.coef, dsp.cross, dsp.diag, dsp.ptr, csr.ia, csr.ja, csr.jas, csr.isym, dsp.geometry, field.sat, dsp.lagged, mask; ndrange = n)
    return dsp
end

# ---------------------------------------------------------------------------------------
# Flows and matrix
# ---------------------------------------------------------------------------------------

"The coefficients of an `Xt3dDispersion` with the connectivity, for the kernels of model.jl."
struct Xt3dFlux{V, VI}
    coef::V
    cross::V
    ptr::VI
    diag::V
    ia::VI
    ja::VI
    isym::VI
end
Adapt.@adapt_structure Xt3dFlux

_coef(d::Xt3dDispersion, csr) = Xt3dFlux(d.coef, d.cross, d.ptr, d.diag, csr.ia, csr.ja, csr.isym)

# The first entry less one of the row of connection `ii` in the block of its cell `n`, and the length of the row.
@inline function _xt3d_row(x::Xt3dFlux, n, ii)
    @inbounds k = x.ia[n + 1] - x.ia[n] - Int32(1)
    return @inbounds(x.ptr[n] + (ii - x.ia[n] - Int32(1)) * k - Int32(1)), k
end

"""
    dispersion_flux(disp, jas, n, m, ii, c) -> (q, size)

The dispersive mass flow into `n` from `m` over entry `ii` of row `n` (`dsp_cq`), exactly minus that into `m`, and the sum of the magnitudes of its
terms: `disp` is DISPCOEF or an `Xt3dFlux`.
"""
@inline function dispersion_flux(disp, jas, n, m, ii, c)
    s, r, size = _dispersion_sums(disp, jas, n, m, ii, c)
    return s + r, size
end

# The same with the flow as a compensated sum `s + r`.
@inline function _dispersion_sums(disp::AbstractVector, jas, n, m, ii, c)
    @inbounds begin
        g = disp[jas[ii]]
        s, r = _add_product(zero(g), zero(g), g, c[m], c[n])
        return s, r, _pair_size(g, c[m], c[n])
    end
end
@inline function _dispersion_sums(x::Xt3dFlux, jas, n, m, ii, c)
    T = eltype(c)
    @inbounds begin
        i, jj = Int32(n), Int32(ii)
        a, b, ia, ib = i < m ? (i, m, jj, x.isym[jj]) : (m, i, x.isym[jj], jj)
        ca, cb = c[a], c[b]
        g = x.coef[jas[ii]]
        s, r = _add_product(zero(T), zero(T), g, cb, ca)
        sc = _pair_size(abs(g), ca, cb)
        for (cell, entry, ccell, sgn) in ((a, ia, ca, one(T)), (b, ib, cb, -one(T)))
            p, k = _xt3d_row(x, cell, entry)
            for il in Int32(1):k
                i0 = x.ia[cell] + il
                i0 == entry && continue
                g = x.cross[p + il]
                g == zero(T) && continue  # also a dry cell, with the concentration 1e30
                ci = c[x.ja[i0]]
                s, r = _add_product(s, r, sgn * g, ci, ccell)
                sc += _pair_size(abs(g), ci, ccell)
            end
        end
    end
    return n < m ? (s, r, sc) : (-s, -r, sc)
end

# What the matrix diagonal gets besides the sum over the connections.
@inline _dispersion_diagonal(disp, d, n) = d
@inline _dispersion_diagonal(x::Xt3dFlux, d, n) = @inbounds d + x.diag[n]

# The position of column `m` in row `n` of a structure with increasing columns after the diagonal.
@inline function _sorted_position(ia, ja, n, m)
    @inbounds begin
        lo, hi = ia[n] + Int32(1), ia[n + 1] - Int32(1)
        while lo < hi
            mid = (lo + hi) >> 1
            ja[mid] < m ? (lo = mid + Int32(1)) : (hi = mid)
        end
    end
    return lo
end

# The off-diagonal entries of the matrix with advection and XT3D (`xt3d_amatpc_nbrs`, `xt3d_amatpcx_nbrnbrs`) on the structure `sia`, `sja`, in
# which column `m` of the model is `m + off`. `own`, `mask`: `_entry`, `_computes`.
@kernel function xt3d_matrix_kernel!(amat, @Const(sia), @Const(sja), @Const(jas), @Const(flowja), scheme, x, @Const(ibound), eqnsclfac, lagged::Bool, own, off::Int32, mask)
    i = @index(Global)
    T = eltype(amat)
    @inbounds begin
        n = Int32(i)
        for ii in (sia[n] + Int32(1)):(sia[n + 1] - Int32(1))
            amat[ii] = zero(T)
        end
        if ibound[n] > Int32(0)
            k = x.ia[n + 1] - x.ia[n] - Int32(1)
            for il in Int32(1):k
                ii = x.ia[n] + il
                m = x.ja[ii]
                on = _computes(mask, ii)
                a = on ? x.coef[jas[ii]] : zero(T)
                if on && ibound[m] != Int32(0) && scheme !== nothing
                    q = flowja[ii] * eqnsclfac
                    a += q * face_weight(scheme, jas, n, m, ii, q)
                end
                if lagged
                    amat[_entry(own, n, x.ia[n], ii)] = a
                    continue
                end
                for other in Int32(1):k  # neighbour `m` in the flows over the other faces of `n`
                    (other == il || !_computes(mask, x.ia[n] + other)) && continue
                    a += x.cross[x.ptr[n] + (other - Int32(1)) * k + il - Int32(1)]
                end
                p, km = _xt3d_row(x, m, x.isym[ii])
                for l in Int32(1):(on ? km : Int32(0))
                    i0 = x.ia[m] + l
                    i0 == x.isym[ii] && continue
                    g = x.cross[p + l]
                    a += g
                    amat[_sorted_position(sia, sja, n, x.ja[i0] + off)] -= g
                end
                amat[_sorted_position(sia, sja, n, m + off)] += a
            end
        end
    end
end
