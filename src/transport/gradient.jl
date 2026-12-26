# T9.7: the least-squares gradient of the UTVD scheme (Gradient/LeastSquaresGradient.f90). The
# reconstruction matrix of a cell depends on the grid only: it is made once on the host in Float64, with
# MF6's own singular value decomposition (SVD.f90, PseudoInverse.f90), ported step by step. It must be this
# algorithm and not LAPACK's: next to a dry cell, whose concentration is 1e30, the gradient takes the
# rounding errors of the matrix times 1e30, and MF6's limiter follows their signs.

# Buffers for a cell with up to `k` neighbours: `S` (k, 3), `U` (k, k), `V` (3, 3; MF6's `Vt`), a reflection `H`.
struct _SvdWork
    S::Matrix{Float64}
    U::Matrix{Float64}
    V::Matrix{Float64}
    H::Matrix{Float64}
    x::Vector{Float64}
    row::Vector{Float64}
end
_SvdWork(k::Integer) = (j = max(k, 3); _SvdWork(zeros(j, 3), zeros(j, j), zeros(3, 3), zeros(j, j), zeros(j), zeros(j)))

# The rounding errors of the MF6 executable (Intel Fortran, SSE2) are matched as well: the order of long sums below,
# and what the compiler makes of `norm2` and of a division by it.

# Σ x[i]² over `i in lo:hi`: from 8 numbers at an even address on four sums of two numbers at a time.
function _sum_squares(x, lo, hi)
    s = 0.0
    @inbounds begin
        if hi - lo >= (iseven(lo) ? 8 : 7)
            iseven(lo) && (s += x[lo] * x[lo]; lo += 1)
            t = (s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            while hi - lo + 1 >= 8
                t = ntuple(k -> t[k] + x[lo + k - 1] * x[lo + k - 1], Val(8))
                lo += 8
            end
            s = ((t[1] + t[3]) + (t[5] + t[7])) + ((t[2] + t[4]) + (t[6] + t[8]))
        end
        for i in lo:hi
            s += x[i] * x[i]
        end
    end
    return s
end

# `house_holder_matrix` of `x[1:k]` in `H[1:k, 1:k]`; false for the unit matrix. Overwrites `x`.
function _householder!(H, x, k)
    y2 = _sum_squares(x, 2, k)
    sqrt(y2) < 100 * _DPREC && return false
    xnorm = sqrt(_sum_squares(x, 1, k))
    x[1] = x[1] > 0 ? -y2 / (x[1] + xnorm) : x[1] - xnorm
    vnorm = sqrt(_sum_squares(x, 1, k))
    r = 1.0 / vnorm
    @inbounds for i in 1:k
        x[i] = i == k && isodd(k) ? x[i] / vnorm : x[i] * r
    end
    @inbounds for j in 1:k, i in 1:k
        H[i, j] = (i == j ? 1.0 : 0.0) - 2.0 * (x[i] * x[j])
    end
    return true
end

# A[o .+ (1:k), 1:nc] = H·A[o .+ (1:k), 1:nc] and A[1:nr, o .+ (1:k)] = A[1:nr, o .+ (1:k)]·H (H is symmetric).
function _reflect_rows!(A, H, o, k, nc, row)
    @inbounds for j in 1:nc
        for i in 1:k
            s = 0.0
            for l in 1:k
                s += H[i, l] * A[o + l, j]
            end
            row[i] = s
        end
        for i in 1:k
            A[o + i, j] = row[i]
        end
    end
    return A
end
function _reflect_columns!(A, H, o, k, nr, row)
    @inbounds for i in 1:nr
        for j in 1:k
            s = 0.0
            for l in 1:k
                s += A[i, o + l] * H[l, j]
            end
            row[j] = s
        end
        for j in 1:k
            A[i, o + j] = row[j]
        end
    end
    return A
end

# `bidiagonal_decomposition` of `w.S[1:m, 1:3]`.
function _bidiagonalize!(w::_SvdWork, m)
    S, U, V, H, x, row = w.S, w.U, w.V, w.H, w.x, w.row
    fill!(V, 0.0)
    fill!(U, 0.0)
    foreach(i -> V[i, i] = 1.0, 1:3)
    foreach(i -> U[i, i] = 1.0, 1:m)
    for i in 1:min(m, 3)
        k = m - i + 1
        foreach(l -> x[l] = S[i + l - 1, i], 1:k)
        if _householder!(H, x, k)
            _reflect_rows!(S, H, i - 1, k, 3, row)
            _reflect_columns!(U, H, i - 1, k, m, row)
        end
        i < 3 || continue
        k = 3 - i
        foreach(l -> x[l] = S[i, i + l], 1:k)
        if _householder!(H, x, k)
            _reflect_columns!(S, H, i, k, m, row)
            _reflect_rows!(V, H, i, k, 3, row)
        end
    end
    return w
end

# `givens_rotation`: (c, s) of [c s; -s c].
function _givens(a, b)
    abs(b) < _DPREC && return 1.0, 0.0
    d = 1.0 / hypot(a, b)
    return abs(a) * d, copysign(d, a) * b
end

# Columns i and j of A[r, :] times Gᵀ, and G times rows i and j of A[:, r]. (i, j) swapped and s negated: G instead of Gᵀ.
function _rotate_columns!(A, r, i, j, c, s)
    @inbounds for l in r
        x, y = A[l, i], A[l, j]
        A[l, i] = x * c + y * s
        A[l, j] = x * -s + y * c
    end
    return A
end
function _rotate_rows!(A, r, i, j, c, s)
    @inbounds for l in r
        x, y = A[i, l], A[j, l]
        A[i, l] = c * x + s * y
        A[j, l] = -s * x + c * y
    end
    return A
end

# `compute_shift` of the block p:q.
function _shift(S, p, q)
    dn, dm, fm = S[q, q], S[q - 1, q - 1], S[q - 1, q]
    fmmin = q - p + 1 > 2 ? S[q - 2, q - 1] : 0.0
    t11 = dm * dm + fmmin * fmmin
    t12 = dm * fm
    t22 = fm * fm + dn * dn
    mean = (t11 + t22) / 2.0
    d = mean * mean - (t11 * t22 - t12 * t12)
    abs(d) < 1.0e-6 && (d = 0.0)
    d < 0 && return NaN
    mu1, mu2 = mean - sqrt(d), mean + sqrt(d)
    return abs(t22 - mu1) < abs(t22 - mu2) ? mu1 : mu2
end

# `bidiagonal_qr_decomposition` of the block p:q.
function _qr_step!(w::_SvdWork, p, q, m)
    S, U, V = w.S, w.U, w.V
    for i in p:(q - 1)
        j = i + 1
        a, b = i == p ? (S[p, p] * S[p, p] - _shift(S, p, q), S[p, p] * S[p, p + 1]) : (S[i - 1, i], S[i - 1, j])
        c, s = _givens(a, b)
        _rotate_columns!(S, p:q, i, j, c, s)
        _rotate_rows!(V, 1:3, i, j, c, s)
        c, s = _givens(S[i, i], S[j, i])
        _rotate_rows!(S, p:q, i, j, c, s)
        _rotate_columns!(U, 1:m, i, j, c, s)
    end
    return w
end

# `handle_zero_diagonal` of the block p:q; whether it changed anything.
function _zero_diagonal!(w::_SvdWork, p, q, m)
    S, U, V = w.S, w.U, w.V
    z = p
    while !(abs(S[z, z]) < _DPREC)
        z += 1
    end
    changed = false
    for i in (z == q ? ((z - 1):-1:p) : ((z + 1):1:q))
        if z == q
            c, s = _givens(S[i, i], S[i, z])
            _rotate_columns!(S, p:q, i, z, c, s)
            _rotate_rows!(V, 1:3, i, z, c, s)
        else
            c, s = _givens(S[i, i], S[z, i])
            _rotate_rows!(S, p:q, z, i, c, -s)
            _rotate_columns!(U, 1:m, z, i, c, -s)
        end
        changed |= s != 0.0
    end
    return changed
end

# `SVD` of `w.S[1:m, 1:3]`: `w.U`, `w.S` and `w.V`.
function _svd!(w::_SvdWork, m)
    S, V = w.S, w.V
    _bidiagonalize!(w, m)
    k = min(m, 3)
    if m < 3  # `make_matrix_square`
        for i in m:-1:1
            c, s = _givens(S[i, i], S[i, m + 1])
            _rotate_columns!(S, 1:m, i, m + 1, c, s)
            _rotate_rows!(V, 1:3, i, m + 1, c, s)
        end
    end
    for _ in 1:100
        p, q = 1, k  # `find_nonzero_superdiagonal`
        for j in k:-1:2
            abs(S[j - 1, j]) > _DPREC && (q = j; break)
        end
        for j in (q - 1):-1:2
            abs(S[j - 1, j]) < _DPREC && (p = j; break)
        end
        if any(i -> abs(S[i, i]) < _DPREC, p:q)
            # MF6 goes on to 100 iterations when nothing changes any more.
            _zero_diagonal!(w, p, q, m) || break
        else
            _qr_step!(w, p, q, m)
            for j in p:(q - 1)  # `clean_superdiagonal`
                abs(S[j, j + 1]) <= _DPREC * (abs(S[j, j]) + abs(S[j + 1, j + 1])) && (S[j, j + 1] = 0.0)
            end
            maximum(j -> abs(S[j, j + 1]), 1:(k - 1); init = 0.0) < _DPREC && break
        end
    end
    return w
end

# `pinv` of `w.S[1:m, 1:3]` into the columns `o + 1:o + m` of `B`: Vᵀ·(Σ⁺ᵀ·Uᵀ), with what the iterations left
# beside the diagonal of Σ, as MF6 does.
function _pinv!(B, o, w::_SvdWork, m)
    _svd!(w, m)
    S, U, V = w.S, w.U, w.V
    for i in 1:min(m, 3)
        S[i, i] = abs(S[i, i]) < _DPREC ? 0.0 : 1.0 / S[i, i]
    end
    @inbounds for j in 1:m
        t = ntuple(Val(3)) do i
            s = 0.0
            for l in 1:m
                s += S[l, i] * U[j, l]
            end
            s
        end
        for i in 1:3
            B[i, o + j] = V[1, i] * t[1] + V[2, i] * t[2] + V[3, i] * t[3]
        end
    end
    return B
end

"""
    connection_vectors(conn::Connectivity) -> Matrix{Float64}

Per symmetric connection the vector `(3, njas)` from the centre of its lower-numbered to that of its
higher-numbered cell, saturated (DisUtils.f90 `node_distance`). Host, Float64.
"""
function connection_vectors(conn::Connectivity)
    d = zeros(3, conn.njas)
    for n in 1:conn.nodes, ii in (conn.ia[n] + 1):(conn.ia[n + 1] - 1)
        m = conn.ja[ii]
        m > n || continue
        j = conn.jas[ii]
        v, len = _xt3d_connection_vector(conn, n, m, false, conn.ihc[j], j)
        d[1, j], d[2, j], d[3, j] = v[1] * len, v[2] * len, v[3] * len
    end
    return d
end

"""
    gradient_weights(conn::Connectivity, d) -> Matrix{Float64}

The weights `(3, nja)` of the least-squares gradient of a cell `n`, `∇c = Σ_ii R[:, ii]·(c[ja[ii]] − c[n])`, from the
connection vectors `d` (LeastSquaresGradient.f90 `create_gradient_reconstruction_matrix`); 0 on the diagonal.
Host, Float64.
"""
function gradient_weights(conn::Connectivity, d::Matrix{Float64})
    R = zeros(3, conn.nja)
    n = Int(conn.nodes)
    kmax = maximum(i -> Int(conn.ia[i + 1] - conn.ia[i]) - 1, 1:n; init = 0)
    Threads.@threads for cells in _chunks(n)
        w = _SvdWork(kmax)
        for i in cells
            _cell_gradient_weights!(R, Int(conn.ia[i]), w, conn, d, i)
        end
    end
    return R
end

# Those of cell `n`, in the columns of `R` after `ro`.
function _cell_gradient_weights!(R, ro, w::_SvdWork, conn::Connectivity, d, n)
    o = Int(conn.ia[n])
    m = Int(conn.ia[n + 1]) - 1 - o
    m > 0 || return R
    @inbounds for k in 1:m
        jj = conn.ja[o + k]
        j = conn.jas[o + k]
        s = jj > n ? 1.0 : -1.0
        x, y, z = s * d[1, j], s * d[2, j], s * d[3, j]
        len = sqrt(x * x + y * y + z * z)
        w.S[k, 1], w.S[k, 2], w.S[k, 3] = x / len, y / len, z / len
    end
    _pinv!(R, ro, w, m)
    @inbounds for k in 1:m
        j = conn.jas[o + k]
        r = 1.0 / sqrt(d[1, j]^2 + d[2, j]^2 + d[3, j]^2)
        for i in 1:3
            R[i, ro + k] *= r
        end
    end
    return R
end

"""
    scaled_gradient_weights(conn::Connectivity, d) -> (R, e)

The gradient of `gradient_weights` in the singular directions of each cell, for Float32: weights `R` `(3, nja)` of at most 1 and, instead of `d`,
the vectors `e` `(6, njas)` in those directions, of the lower- (rows 1:3) and the higher-numbered cell; `Σ_a (R·Δc)[a]·e[a]` is `∇c·d`. Where the neighbours
of a cell lie in one plane but for rounding (a rotated DISU grid), the weights of `gradient_weights` are 1e13 and `d` is 1e-15 in that direction. Host, Float64.
"""
function scaled_gradient_weights(conn::Connectivity, d::Matrix{Float64})
    R, e = zeros(3, conn.nja), zeros(6, conn.njas)
    n = Int(conn.nodes)
    kmax = maximum(i -> Int(conn.ia[i + 1] - conn.ia[i]) - 1, 1:n; init = 0)
    Threads.@threads for cells in _chunks(n)
        w, x = _SvdWork(kmax), zeros(3, kmax)
        for i in cells
            o = Int(conn.ia[i])
            m = Int(conn.ia[i + 1]) - 1 - o
            _cell_gradient_weights!(x, 0, w, conn, d, i)
            for a in 1:(m > 0 ? 3 : 0)
                for k in 1:m
                    R[a, o + k] = sum(l -> w.S[l, a] * w.U[k, l], 1:m) / LinearAlgebra.norm(view(d, :, conn.jas[o + k]))
                end
                s = maximum(abs, view(R, a, (o + 1):(o + m)))
                s == 0.0 && continue
                for k in 1:m
                    R[a, o + k] /= s
                    j = conn.jas[o + k]
                    e[(i < conn.ja[o + k] ? 0 : 3) + a, j] = s * (w.V[a, 1] * d[1, j] + w.V[a, 2] * d[2, j] + w.V[a, 3] * d[3, j])
                end
            end
        end
    end
    return R, e
end

"""
    dry_gradients!(gdry, conn::Connectivity, d, dry) -> gdry

What the dry neighbours (`dry`, a `Bool` per cell; concentration −1e30) of a cell `n` add to `∇c·d` over each of its
connections: `gdry[1, j]` for the lower-numbered cell of connection `j`, `gdry[2, j]` for the other one; 0 without dry neighbours.

Where the weights of the dry neighbours cancel, their rounding times 1e30 remains, and in MF6 its sign decides which
limit the virtual concentration of UTVD takes. Float32 rounds otherwise, so this part is computed as MF6 does: Float64, on the host.
NaN where terms of more than 1e19 cancel to exactly 0: in MF6 the other neighbours are then lost in the rounding, and `∇c·d` is 0.
"""
function dry_gradients!(gdry::Matrix{Float64}, conn::Connectivity, d::Matrix{Float64}, dry::AbstractVector{Bool})
    fill!(gdry, 0.0)
    n = Int(conn.nodes)
    kmax = maximum(i -> Int(conn.ia[i + 1] - conn.ia[i]) - 1, 1:n; init = 0)
    Threads.@threads for cells in _chunks(n)
        w, R = _SvdWork(kmax), zeros(3, kmax)
        for i in cells
            nb = (conn.ia[i] + 1):(conn.ia[i + 1] - 1)
            (dry[i] || !any(ii -> dry[conn.ja[ii]], nb)) && continue
            _cell_gradient_weights!(R, 0, w, conn, d, i)
            gx, gy, gz = 0.0, 0.0, 0.0
            for (k, ii) in enumerate(nb)
                dry[conn.ja[ii]] || continue
                gx += R[1, k] * HDRY
                gy += R[2, k] * HDRY
                gz += R[3, k] * HDRY
            end
            for ii in nb
                j = conn.jas[ii]
                tx, ty, tz = gx * d[1, j], gy * d[2, j], gz * d[3, j]
                g = tx + ty + tz
                lost = g == 0.0 && max(abs(tx), abs(ty), abs(tz)) > 1.0e19
                gdry[i < conn.ja[ii] ? 1 : 2, j] = lost ? NaN : clamp(g, -1.0e35, 1.0e35)  # finite in Float32
            end
        end
    end
    return gdry
end
