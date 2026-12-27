# T9.5: dispersion without XT3D (gwt-dsp.f90 with XT3D_OFF): the dispersion ellipse of each cell
# (`calcdispellipse`) and the conductance of each connection (`calcdispcoef`), both computed on the
# device when the flows change; with XT3D: xt3d.jl. The flux `dispcoef·(c_m − c_n)` (`dsp_fc`, `dsp_cq`) is a term of
# `transport_formulate_kernel!` and `transport_flowja_kernel!` (model.jl).

"""
    DispersionTensor

The dispersion tensor of every cell (gwt-dsp.f90 `calcdispellipse`), on the device in the state
precision `T`; what dispersion with and without XT3D share.

- input: `alh`, `alv`, `ath1`, `ath2`, `atv` with MF6's defaults (`source_griddata`; empty without
  mechanical dispersion) and `dstar`, DIFFC times the mobile porosity (empty without DIFFC). An array
  that MF6 points to another one is the same array here;
- result of `dispersion_ellipse!`: `d` `(3, nodes)`, MF6's D11, D22, D33, the coefficients along the
  axes of the ellipse, and `dir` `(4, nodes)`, `cos` and `sin` of ANGLE1 (azimuth of the flow) and
  `cos` and `sin` of ANGLE2 (its inclination). ANGLE3 is 0. Zeros in cells without water (`ibdgwfsat0`).
"""
struct DispersionTensor{V, M}
    alh::V
    alv::V
    ath1::V
    ath2::V
    atv::V
    dstar::V
    d::M
    dir::M
end
Adapt.@adapt_structure DispersionTensor

function DispersionTensor(backend::Backend, ::Type{T}, dsp::DspSpec, porosity::Vector{Float64}, conn::Connectivity) where {T}
    n = Int(conn.nodes)
    none = _device_copy(backend, T[])
    dev(a) = _device_copy(backend, T.(a[conn.nodeuser]))
    # `idisp` counts ALH, ALV, ATH1 and ATH2, and the loader checks that ALH and ATH1 are then there.
    active = any(!isnothing, (dsp.alh, dsp.alv, dsp.ath1, dsp.ath2))
    or(a, default) = isnothing(a) || !active ? default : dev(a)
    alh, ath1 = or(dsp.alh, none), or(dsp.ath1, none)
    alv, ath2 = or(dsp.alv, alh), or(dsp.ath2, ath1)
    atv = or(dsp.atv, ath2)
    dstar = isnothing(dsp.diffc) ? none : _device_copy(backend, T.(dsp.diffc[conn.nodeuser] .* porosity[conn.nodeuser]))
    z(k) = KernelAbstractions.zeros(backend, T, k, n)
    return DispersionTensor(alh, alv, ath1, ath2, atv, dstar, z(3), z(4))
end

@kernel function dispersion_ellipse_kernel!(d, dir, @Const(alh), @Const(alv), @Const(ath1), @Const(ath2), @Const(atv), @Const(dstar), @Const(wet), @Const(spdis))
    n = @index(Global)
    T = eltype(d)
    @inbounds begin
        z, o = zero(T), one(T)
        d11, d22, d33 = z, z, z
        c1, s1, c2, s2 = o, z, o, z
        if wet[n] > z
            d11 = d22 = d33 = _or_zero(dstar, n)
            qx, qy, qz = spdis[1, n], spdis[2, n], spdis[3, n]
            # Scaled: the squares of a flow of 1e-20 (m/s) are not in the range of Float32.
            big = max(abs(qx), abs(qy), abs(qz))
            if big > z && length(alh) > 0
                qx, qy, qz = qx / big, qy / big, qz / big
                qh2 = qx * qx + qy * qy
                u = sqrt(qh2 + qz * qz)
                q = u * big
                zz = (qz / u)^2
                hh = qh2 / (u * u)  # MF6: 1 − (qz/q)²
                d11 += (alh[n] * hh + alv[n] * zz) * q
                d22 += (ath1[n] * hh + atv[n] * zz) * q
                d33 += (ath2[n] * hh + atv[n] * zz) * q
                # MF6 stores the angles asin(qz/q) and atan2(qy, qx) and takes their cos and sin again.
                qh = sqrt(qh2)
                if qh > z
                    c1, s1 = qx / qh, qy / qh
                end
                c2, s2 = qh / u, qz / u
            end
        end
        d[1, n], d[2, n], d[3, n] = d11, d22, d33
        dir[1, n], dir[2, n], dir[3, n], dir[4, n] = c1, s1, c2, s2
    end
end

"""
    dispersion_ellipse!(t::DispersionTensor, sat, spdis) -> t

gwt-dsp.f90 `calcdispellipse`: the ellipses for the saturations `sat` (0: no water, no dispersion) and the specific discharge
`spdis` `(3, nodes)` of a `FlowField`.
"""
function dispersion_ellipse!(t::DispersionTensor, sat, spdis)
    dispersion_ellipse_kernel!(get_backend(t.d), _WG)(t.d, t.dir, t.alh, t.alv, t.ath1, t.ath2, t.atv, t.dstar, sat, spdis; ndrange = length(sat))
    return t
end

"""
    dispersion_normal(d, dir, n, x, y, z) -> D

The dispersion coefficient of cell `n` in the direction of the unit vector `(x, y, z)`, from `d` and `dir`
of its `DispersionTensor` (HGeoUtil.f90 `hyeff` with `iavgmeth = 1`, `D = Σ ve_i²·D_ii`, and ANGLE3 = 0).
"""
@inline function dispersion_normal(d, dir, n, x, y, z)
    @inbounds begin
        c1, s1, c2, s2 = dir[1, n], dir[2, n], dir[3, n], dir[4, n]
        h = c1 * x + s1 * y
        v1 = h * c2 + z * s2
        v2 = c1 * y - s1 * x
        v3 = z * c2 - h * s2
        return v1 * v1 * d[1, n] + v2 * v2 * d[2, n] + v3 * v3 * d[3, n]
    end
end

const _DISP_VERTICAL = Int8(0)   # `ihc` 0
const _DISP_X = Int8(1)          # a face normal to x (DIS)
const _DISP_Y = Int8(2)          # a face normal to y (DIS)
const _DISP_NORMAL = Int8(3)     # a horizontal connection with the normal `normal`
const _DISP_STAGGERED = Int8(4)  # `ihc` 2, with a normal and the overlap of the two cells

"""
    Dispersion

DSP6 with XT3D_OFF: the `tensor` of the cells and `coef` `(njas)`, MF6's DISPCOEF per symmetric
connection, 0 where a cell has no water. The geometry, made on the host in Float64: `thk`
`(nodes)`, and per symmetric connection (lower-numbered cell `n`, higher `m`)

- `face`: `_DISP_*`;
- `wn`, `wm`: the face width over the distance from the cell centre to the face (HWVA/CL1, HWVA/CL2);
  for a vertical connection both the area over half the thickness of the cell;
- `normal` `(2, njas)`: cos and sin of ANGLDEGX (DISV and DISU; empty for DIS);
- `sill` `(4, njas)`: of a staggered connection the bottom and top of the overlap above the bottom of `n`,
  then above that of `m` (empty without).
"""
struct Dispersion{D <: DispersionTensor, V, F, M}
    tensor::D
    coef::V
    thk::V
    face::F
    wn::V
    wm::V
    normal::M
    sill::M
end
Adapt.@adapt_structure Dispersion

# `face`, `normal` and `sill` of the connections of a grid (`Dispersion`), on the host.
function _dispersion_faces(conn::Connectivity)
    ns = Int(conn.njas)
    face = zeros(Int8, ns)
    normal = zeros(2, conn.grid === :dis ? 0 : ns)
    sill = zeros(4, any(==(2), conn.ihc) ? ns : 0)
    for n in 1:Int(conn.nodes), ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
        m = Int(conn.ja[ii])
        m > n || continue
        j = conn.jas[ii]
        ihc = conn.ihc[j]
        ihc == 0 && continue
        x, y, _ = _connection_normal(conn, n, m, ihc, j)
        if conn.grid === :dis
            face[j] = y == 0 ? _DISP_X : _DISP_Y
        else
            face[j] = ihc == 2 ? _DISP_STAGGERED : _DISP_NORMAL
            normal[1, j], normal[2, j] = x, y
        end
        if ihc == 2
            b, t = max(conn.bot[n], conn.bot[m]), min(conn.top[n], conn.top[m])
            sill[:, j] .= (b - conn.bot[n], t - conn.bot[n], b - conn.bot[m], t - conn.bot[m])
        end
    end
    return face, normal, sill
end

function Dispersion(backend::Backend, ::Type{T}, dsp::DspSpec, porosity::Vector{Float64}, conn::Connectivity) where {T}
    ns = Int(conn.njas)
    face, normal, sill = _dispersion_faces(conn)
    wn, wm = zeros(ns), zeros(ns)
    over(a, l) = l > 0 ? a / l : 0.0
    for n in 1:Int(conn.nodes), ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
        m = Int(conn.ja[ii])
        m > n || continue
        j = conn.jas[ii]
        vertical = conn.ihc[j] == 0
        wn[j] = over(conn.hwva[j], vertical ? 0.5 * (conn.top[n] - conn.bot[n]) : conn.cl1[j])
        wm[j] = over(conn.hwva[j], vertical ? 0.5 * (conn.top[m] - conn.bot[m]) : conn.cl2[j])
    end
    dev(a) = _device_copy(backend, a)
    return Dispersion(
        DispersionTensor(backend, T, dsp, porosity, conn), KernelAbstractions.zeros(backend, T, ns), dev(T.(conn.top .- conn.bot)), dev(face),
        dev(T.(wn)), dev(T.(wm)), dev(T.(normal)), dev(T.(sill)),
    )
end

@kernel function dispersion_coef_kernel!(coef, @Const(ia), @Const(ja), @Const(jas), @Const(face), @Const(wn), @Const(wm), @Const(normal), @Const(sill), @Const(thk), @Const(sat), @Const(d), @Const(dir))
    i = @index(Global)
    T = eltype(coef)
    @inbounds begin
        n = Int32(i)
        z, o = zero(T), one(T)
        satn = sat[n]
        for ii in (ia[n] + Int32(1)):(ia[n + 1] - Int32(1))
            m = ja[ii]
            m > n || continue
            j = jas[ii]
            satm = sat[m]
            c = z
            if satn > z && satm > z
                f = face[j]
                if f == _DISP_VERTICAL
                    # No dispersion through the top of a cell that is not full. The half thickness is that of the water.
                    if satm >= o
                        cn = dispersion_normal(d, dir, n, z, z, o) * wn[j] / satn
                        cm = dispersion_normal(d, dir, m, z, z, o) * wm[j] / satm
                        c = _dispersion_mean(cn, cm)
                    end
                else
                    # The sign of the normal does not matter.
                    x, y = f == _DISP_X ? (o, z) : f == _DISP_Y ? (z, o) : (normal[1, j], normal[2, j])
                    tn, tm = satn * thk[n], satm * thk[m]
                    if f == _DISP_STAGGERED  # `staggered_thkfrac`
                        tn = max(min(tn, sill[2, j]) - sill[1, j], z)
                        tm = max(min(tm, sill[4, j]) - sill[3, j], z)
                    end
                    cn = dispersion_normal(d, dir, n, x, y, z) * tn * wn[j]
                    cm = dispersion_normal(d, dir, m, x, y, z) * tm * wm[j]
                    c = _dispersion_mean(cn, cm)
                end
            end
            coef[j] = c
        end
    end
end

# `cn·cm/(cn + cm)`, without the product, which leaves the range of Float32 for small coefficients.
@inline _dispersion_mean(cn::T, cm::T) where {T} = cn + cm > zero(T) ? cn * (cm / (cn + cm)) : zero(T)

"""
    dispersion_coefficients!(dsp::Dispersion, field, csr) -> dsp

The ellipses and conductances (`calcdispellipse`, `calcdispcoef`) for the flows of `field` (a `FlowField`, or its `sat` and `spdis` on the grid of
interface models); `csr` is the
connectivity on the device.
"""
function dispersion_coefficients!(dsp::Dispersion, field, csr)
    t = dispersion_ellipse!(dsp.tensor, field.sat, field.spdis)
    dispersion_coef_kernel!(get_backend(dsp.coef), _WG)(
        dsp.coef, csr.ia, csr.ja, csr.jas, dsp.face, dsp.wn, dsp.wm, dsp.normal, dsp.sill, dsp.thk, field.sat, t.d, t.dir; ndrange = Int(csr.nodes),
    )
    return dsp
end
