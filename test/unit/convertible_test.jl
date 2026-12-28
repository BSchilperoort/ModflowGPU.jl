# Convertible cells (T6.1): saturation functions, conductances and storage terms against
# hand-computed values (both precisions), THICKSTRT, the cell-bottom checks of riv_ck /
# drn_ck / ghb_ck, IBOUND at a period change, the RCH/EVT move to the highest active cell,
# and the confined fast path. Wetting and drying against mf6: test/models/wetdry (groups
# run and assembly).
using ModflowGPU: thksat, storage_saturation, storage_terms, connection_terms, ConvertibleNpf, ConvertibleStorage,
    DisSpec, NpfSpec, IcSpec, build_connectivity, npf_setup, npf_properties, calc_condsat, check_records,
    BoundaryKind, boundary_ibound, MF6InputError, load_simulation, GwfModel

@testset "Convertible: saturation (sgwf_npf_thksat, sQuadraticSaturation)" begin
    for_each_precision() do p
        T = p.T
        # top 10, bottom 0, reference 5: top' = 5, bot' = −5, thk = 10.
        tp, bt, th = T(5), T(-5), T(10)
        @test thksat(T(0), tp, bt, th) === T(0.5)
        @test thksat(T(5), tp, bt, th) === one(T)
        @test thksat(T(7), tp, bt, th) === one(T)
        @test thksat(T(-6), tp, bt, th) ≈ T(-0.1)       # not clamped below (the cell dries)
        @test storage_saturation(T(-6), tp, bt, th) === zero(T)
        @test storage_saturation(T(-2.5), tp, bt, th) === T(0.25)
        @test storage_saturation(T(6), tp, bt, th) === one(T)
    end
end

# A ConvertibleNpf of two cells and one connection (host arrays).
function _cv2(
        T; icelltype = Int32[1, 1], topoff, botoff, sat, condsat, hyl, hyh, cl1 = 50.0, cl2 = 50.0, hwva, ihcx,
        ivarcv = false, idewatcv = false, iperched = false, newton = false, ihighcellsat = false,
    )
    v(x...) = T[x...]
    thk = T.(topoff .- botoff)
    return ConvertibleNpf(
        icelltype, T.(topoff), T.(botoff), thk, T.(sat), v(condsat), v(0.0), v(hyl), v(hyh), v(cl1), v(cl2), v(hwva), Int32[ihcx],
        ivarcv, idewatcv, iperched, Int32(0), newton, ihighcellsat,
    )
end

@testset "Convertible: conductances (hcond, vcond, PERCHED)" begin
    jas = Int32[1, 1]
    ib = Int32[1, 1]
    Δr = [0.0]
    for_each_precision() do p
        T = p.T
        dr = T.(Δr)
        # Horizontal, harmonic: K 2 and 4, thickness 10, saturations 0.5 and 1, cl 50,
        # width 100: t1 = 10, t2 = 40, C = 100·10·40/(10·50 + 40·50) = 16.
        cv = _cv2(T; topoff = [5.0, 5.0], botoff = [-5.0, -5.0], sat = [0.5, 1.0], condsat = 99.0, hyl = 2.0, hyh = 4.0, hwva = 100.0, ihcx = 1)
        h = T[0, 1]
        a, dd, sb, q, c, _ = connection_terms(cv, dr, jas, ib, h, 1, 2, 1)
        @test c ≈ T(16) && a == c && dd == c && q ≈ T(16)
        a2, _, _, q2, c2, _ = connection_terms(cv, dr, jas, ib, h, 2, 1, 1)
        @test c2 == c && q2 == -q
        # Both confined: condsat.
        cvc = _cv2(T; icelltype = Int32[0, 0], topoff = [5.0, 5.0], botoff = [-5.0, -5.0], sat = [0.5, 1.0], condsat = 99.0, hyl = 2.0, hyh = 4.0, hwva = 100.0, ihcx = 1)
        @test connection_terms(cvc, dr, jas, ib, h, 1, 2, 1)[5] == T(99)
        # An inactive (dry) cell: no flow.
        @test connection_terms(cv, dr, jas, Int32[1, 0], h, 1, 2, 1)[5] == zero(T)
        # Vertical, VARIABLECV: upper cell 1 (bottom higher, ihcx 0 + 4) half saturated,
        # lower cell full; K33 1 and 2, thickness 10, area 1000.
        # Without DEWATERED the lower cell's saturation is used as 1: bovk = 0.5·10/2/1 + 1·10/2/2 = 5.
        cvv = _cv2(T; topoff = [5.0, 5.0], botoff = [-5.0, -5.0], sat = [0.5, 1.0], condsat = 7.0, hyl = 1.0, hyh = 2.0, hwva = 1000.0, ihcx = 4, ivarcv = true)
        @test connection_terms(cvv, dr, jas, ib, T[0, 0], 1, 2, 1)[5] ≈ T(200)
        # Both heads at or above the tops: condsat.
        @test connection_terms(cvv, dr, jas, ib, T[5, 5], 1, 2, 1)[5] == T(7)
        # DEWATERED with a partly saturated lower cell: its saturation becomes 0, bovk = 2.5.
        cvd = _cv2(T; topoff = [5.0, 5.0], botoff = [-5.0, -5.0], sat = [0.5, 0.8], condsat = 7.0, hyl = 1.0, hyh = 2.0, hwva = 1000.0, ihcx = 4, ivarcv = true, idewatcv = true)
        @test connection_terms(cvd, dr, jas, ib, T[0, 0], 1, 2, 1)[5] ≈ T(400)
        # T6.2 (from T6.1): DEWATERED with the upper cell at its bottom. Without the guard
        # `hwva/denom` overflowed to Inf and the flows became NaN
        # (reference/issues/T6.1-perched-dewatered-nan, VARIABLECV DEWATERED PERCHED).
        upper(s) = _cv2(T; topoff = [5.0, 5.0], botoff = [-5.0, -5.0], sat = [Float64(s), 0.8], condsat = 7.0, hyl = 1.0, hyh = 2.0, hwva = 1000.0, ihcx = 4, ivarcv = true, idewatcv = true)
        for s in (floatmin(T), nextfloat(zero(T)))
            tz = connection_terms(upper(s), dr, jas, ib, T[-5, 0], 1, 2, 1)
            @test all(isfinite, tz) && tz[5] == zero(T)
        end
        # T9.15: the conductance is that of the saturation down to one spacing of MF6's heads
        # (2e-16 of the thickness), also in Float32.
        for s in (2 * eps(T), T(1.8e-16), 2 * sqrt(floatmin(T)))
            @test connection_terms(upper(s), dr, jas, ib, T[-5, 0], 1, 2, 1)[5] ≈ T(1000) / (s * T(5))
        end
        # PERCHED: lower cell below its top: flow C·(h_1 − bot_1) from cell 1, not A·h.
        cvp = _cv2(T; topoff = [5.0, 5.0], botoff = [-5.0, -5.0], sat = [1.0, 0.8], condsat = 7.0, hyl = 1.0, hyh = 2.0, hwva = 1000.0, ihcx = 4, iperched = true)
        hp = T[2, 3]
        a1, dd1, sb1, q1, c1, _ = connection_terms(cvp, dr, jas, ib, hp, 1, 2, 1)
        @test (a1, dd1, sb1, q1) == (zero(T), T(7), T(35), T(-49))  # q into 1 = 7·(−5 − 2)
        a2, dd2, sb2, q2, _, _ = connection_terms(cvp, dr, jas, ib, hp, 2, 1, 1)
        @test (a2, dd2, sb2, q2) == (T(7), zero(T), T(-35), T(49))
    end
end

# T9.15: a head just above the bottom is a multiple of the spacing of MF6's absolute Float64
# heads there; below half of it the head is the bottom and the cell dries (`sgwf_npf_wetdry`).
@testset "Convertible: heads just above the bottom as MF6's" begin
    for_each_precision() do p
        T = p.T
        dev(x) = copyto!(KernelAbstractions.allocate(TEST_BACKEND, eltype(x), length(x)), x)
        u = eps(10.0)
        @test ModflowGPU.bottom_spacing(T, 20.0, 10.0) == T(u) == ModflowGPU.bottom_spacing(T, 0.0, -10.0)
        # Just above a negative power of 2 the spacing is half of `eps`.
        @test ModflowGPU.bottom_spacing(T, 0.0, -16.0) == T(eps(16.0) / 2)
        # A bottom at 0: heads resolve any height, but the conductance must stay finite.
        @test ModflowGPU.bottom_spacing(T, 10.0, 0.0) ≈ 40 * sqrt(floatmin(T))
        # Offsets from the bottom (10 m): below, 0.4 and 0.6 spacings, 5.3 spacings, far above; an
        # inactive, a confined and a constant-head cell.
        d = T.([-1.0e-3, 0.4u, 0.6u, 5.3u, 1.0e-3, 0.4u, 0.4u, 5.3u])
        dry = T.([0.0, 0.0, u, 5u, 1.0e-3, 0.4u, 0.4u, 5u])
        ib = Int32[1, 1, 1, 1, 1, 0, 1, -1]
        ict, bot, top, sp = dev(Int32[1, 1, 1, 1, 1, 1, 0, 1]), dev(zeros(T, 8)), dev(fill(T(10), 8)), dev(fill(T(u), 8))
        h, ibound, count = dev(d), dev(ib), dev(zeros(Int32, 3))
        ModflowGPU.npf_dry_kernel!(TEST_BACKEND, 64)(h, ibound, count, ict, top, bot, sp; ndrange = 8)
        @test Array(h) == dry && Array(ibound) == Int32[0, 0, 1, 1, 1, 0, 1, -1] && Array(count) == Int32[0, 1, 0]
        # Before the flows: rounded, not dried; constant heads stay as they are given.
        h = dev(d)
        ModflowGPU.npf_round_kernel!(TEST_BACKEND, 64)(h, dev(ib), ict, bot, sp; ndrange = 8)
        @test Array(h) == T[d[1], 0, T(u), 5 * T(u), d[5], d[6], d[7], d[8]]
        # 0.4 spacings below the bottom, as the last solve of a step may leave it: no flow.
        h = dev(-d)
        ModflowGPU.npf_round_kernel!(TEST_BACKEND, 64)(h, dev(ib), ict, bot, sp; ndrange = 8)
        @test Array(h)[1:4] == T[-d[1], 0, -T(u), -5 * T(u)]
    end
end

# T9.15: the next head of a draining cell has the last digits of MF6, for the heights of mf6's own
# iterations (libmf6, test/models/wetdry with recharge 0.006 + 0.0002i on cell 1, bottom 10 m, in the steady-state
# period): with exact arithmetic (`e`) they are one spacing off.
@testset "Convertible: the row of a draining cell with MF6's rounding" begin
    T = Float64
    dev(x) = copyto!(KernelAbstractions.allocate(TEST_BACKEND, eltype(x), length(x)), x)
    u = eps(10.0)
    ia, ja, jas = Int32[1, 3, 5], Int32[1, 2, 2, 1], Int32[0, 1, 0, 1]
    r = [10.0, 0.0]
    # Residuals with recharge q on cell 1 (a record for each value); cell 2 (bottom 0) at head h2, a constant head for ib2 = −1.
    function rows(d, q; h2 = 8.0, ib2 = -1)
        cv = _cv2(T; topoff = [10.0, 10.0], botoff = [0.0, 0.0], sat = [d / 10, h2 / 10], condsat = 1.0, hyl = 0.5, hyh = 0.5, hwva = 1.0e4, ihcx = 4, ivarcv = true, idewatcv = true, iperched = true)
        cond = connection_terms(cv, [-10.0], jas, Int32[1, ib2], [d, h2], 1, 2, 2)[5]
        k = length(q)
        pkg = (dev(zeros(k)), dev([-x for x in q]), dev(Int32[1, k + 1, k + 1]), dev(Int32.(1:k)))
        res = dev([NaN, NaN])
        ModflowGPU.npf_drained_row_kernel!(TEST_BACKEND, 64)(
            res, dev(ia), dev(ja), dev(jas), ModflowGPU.Adapt.adapt(TEST_BACKEND, cv), dev([-10.0]), dev([d, h2]), dev(Int32[1, ib2]),
            (pkg,), nothing, dev(Int32[1, 1]), dev([u, 4 * sqrt(floatmin(T)) * 10]), dev(r); ndrange = 2,
        )
        return Array(res), cond
    end
    mf6 = [
        (4, 20792, 140), (11, 477, 3), (17, 1141, 10), (23, 2440, 25), (27, 44, 0), (31, 483357, 5898),
        (39, 12714, 176), (45, 320, 6), (54, 722, 13), (60, 1184, 22), (69, 2340, 47), (78, 201576, 4355),
    ]
    for (i, k, next) in mf6
        rate = 0.006 + 0.0002i  # as in the runs: the last digit decides ties
        res, c = rows(k * u, rate * 1.0e4)
        @test round((k * u - res[1] / c) / u) == next
        @test isnan(res[2])  # a constant head
        e = round(rate * 1.0e4 / c / u)
        @test abs(e - next) == 1
    end
    # The row of an active cell below: `C·bot` and `C·h` of the upper cell with MF6's rounding.
    res, c = rows(30u, 100.0; ib2 = 1)
    @test res[2] == c * 10.0 - c * (10.0 + 30u)
    @test res[2] != -c * 30u
    # Records are added one by one (`bnd_fc`): next to C·bot, whose spacing is 256 here, two of 100 vanish.
    c = rows(30u, 0.0)[2]
    @test eps(c * 10.0) == 256
    @test rows(30u, [100.0, 100.0])[1][1] == rows(30u, 0.0)[1][1]
    @test rows(30u, 200.0)[1][1] == rows(30u, 0.0)[1][1] - 256
    # A cell well above its bottom keeps the residual of the offsets.
    @test all(isnan, rows(1.0e-3, 100.0; ib2 = 1)[1])
end

@testset "Convertible: storage terms (SsTerms, SyTerms)" begin
    for_each_precision() do p
        T = p.T
        # rho1 = 2, rho2 = 10; top' 5, bot' −5, thk 10; hold' 0 (sn 0.5), h' −2.5 (sn 0.25).
        cs(iconf) = ConvertibleStorage(Int32[1], T[5], T[-5], T[10], T[10], iconf, false)
        rho, hold, h = T[2], T[0], T[-2.5]
        a1, r1, a2, r2 = storage_terms(rho, hold, cs(false), h, 1)
        # SsTerms: aterm = −2·0.25; zold = −2.5, znew = −3.75; rhs = −2·0.5·2.5 − 2·0.25·(−3.75).
        @test a1 ≈ T(-0.5) && r1 ≈ T(-0.625)
        # SyTerms (0 < sn < 1): aterm = −rho2, rhs = −rho2·thk·snold − rho2·bot' = 0.
        @test a2 == T(-10)
        @test abs(r2) <= 100 * eps(T)
        # Rates: SY = rho2·thk·(snold − snnew) = 25 = aterm·h − rhs.
        @test a2 * h[1] - r2 ≈ T(25)
        # SS_CONFINED_ONLY: neither saturation is 1, so no SS term.
        @test storage_terms(rho, hold, cs(true), h, 1)[1:2] == (zero(T), zero(T))
        # Both full: the confined terms.
        b1, s1, b2, s2 = storage_terms(rho, T[6], cs(false), T[7], 1)
        @test b1 == T(-2) && b2 == zero(T) && s2 == zero(T)
        @test b1 * T(7) - s1 ≈ T(2) * (T(6) - T(7))
        # ICONVERT 0: −rho, −rho·hold.
        c0 = ConvertibleStorage(Int32[0], T[5], T[-5], T[10], T[10], false, false)
        @test storage_terms(rho, hold, c0, h, 1) == (T(-2), -T(2) * T(0), zero(T), zero(T))
    end
end

@testset "Convertible: THICKSTRT (preprocess_input, calc_condsat)" begin
    dis = DisSpec(;
        nlay = Int32(1), nrow = Int32(1), ncol = Int32(2), delr = [100.0, 100.0], delc = [100.0],
        top = fill(10.0, 2, 1), botm = zeros(2, 1, 1), idomain = ones(Int32, 2, 1, 1),
    )
    c = build_connectivity(dis)
    npf(ict; kw...) = NpfSpec(; icelltype = Int32.(ict), k = [2.0, 2.0], file = "x.npf", kw...)
    full = npf_setup(npf([1, 1]), IcSpec(; strt = [5.0, 5.0]), dis, c)
    thick = npf_setup(npf([-1, -1]; thickstrt = true), IcSpec(; strt = [5.0, 5.0]), dis, c)
    @test thick.properties.icelltype == [0, 0] && thick.properties.thickstart == [true, true]
    @test thick.properties.sat0 == [0.5, 0.5]
    @test thick.condsat[1] ≈ 0.5 * full.condsat[1]
    # Without THICKSTRT a negative ICELLTYPE is convertible.
    @test npf_setup(npf([-1, 0]), IcSpec(; strt = [5.0, 5.0]), dis, c).properties.icelltype == [1, 0]
    # T6.9 review: the ICELLTYPE of the binary grid file and DATA-SPDIS is the processed one.
    @test ModflowGPU._mf6_icelltype(npf([-1, 0])) == [1, 0]
    @test ModflowGPU._mf6_icelltype(npf([-1, 1]; thickstrt = true)) == [0, 1]
    # T9.22: with STRT at or below the bottom the cell starts dry (`wd(0, hnew)` comes before the check); with NEWTON it is an error.
    dry = npf_setup(npf([-1, -1]; thickstrt = true), IcSpec(; strt = [-1.0, 5.0]), dis, c).properties
    @test dry.drystart == [true, false] && dry.sat0 == [1.0, 0.5] && dry.icelltype == [0, 0]
    @test_throws MF6InputError npf_setup(npf([-1, -1]; thickstrt = true), IcSpec(; strt = [-1.0, 5.0]), dis, c; newton = true)
end

# A host stand-in for a package in `check_records`.
_ckpkg(icelltype) = (; nodelist_host = Int32[1, 2], icelltype = Int32.(icelltype), conn = (; bot = [0.0, 0.0]), spec = (; file = "x", name = "p"))

@testset "Convertible: riv_ck, drn_ck, ghb_ck cell-bottom and conductance checks" begin
    conv, conf = _ckpkg([1, 1]), _ckpkg([0, 0])
    # RIV: stage, cond, rbot.
    riv = [1.0 1.0; 10.0 10.0; -1.0 0.5]
    @test_throws r"RIVER BOTTOM \(-1.0\) IS LESS THAN CELL BOTTOM" check_records(BoundaryKind{:RIV}(), conv, riv, 2)
    @test isnothing(check_records(BoundaryKind{:RIV}(), conf, riv, 2))
    @test_throws r"CONDUCTANCE \(-1.0\) IS LESS THAN ZERO" check_records(BoundaryKind{:RIV}(), conf, [1.0; -1.0; 0.5;;], 1)
    # GHB: bhead, cond.
    @test_throws r"GHB BOUNDARY \(2\) HEAD \(-2.0\) IS LESS THAN CELL BOTTOM" check_records(BoundaryKind{:GHB}(), conv, [1.0 -2.0; 1.0 1.0], 2)
    @test isnothing(check_records(BoundaryKind{:GHB}(), conf, [1.0 -2.0; 1.0 1.0], 2))
    # DRN: elev, cond, ddrn (scaled conductance bottom = min(elev, elev + ddrn)).
    @test_throws r"SCALED-CONDUCTANCE DRN BOUNDARY \(1\) BOTTOM ELEVATION \(-1.0\)" check_records(BoundaryKind{:DRN}(), conv, [1.0; 1.0; -2.0;;], 1)
    @test isnothing(check_records(BoundaryKind{:DRN}(), conv, [1.0; 1.0; 2.0;;], 1))
end

@testset "Convertible: IBOUND at a period change (chd_rp) and the fast path" begin
    # boundary_ibound with the IBOUND in force: dry cells stay dry, old CHD cells active.
    dis1 = DisSpec(;
        nlay = Int32(1), nrow = Int32(1), ncol = Int32(4), delr = fill(100.0, 4), delc = [100.0],
        top = fill(10.0, 4, 1), botm = zeros(4, 1, 1), idomain = ones(Int32, 4, 1, 1),
    )
    @test boundary_ibound(build_connectivity(dis1), [], Int32[0, -1, 1, 0]) == Int32[0, 1, 1, 0]
    dir = joinpath(REFERENCE_DIR, "runs", "ex-gwf-twri01", "tight")
    if !isdir(dir)
        @info "Skipping the convertible GwfModel checks: $dir not found"
    else
        sim = load_simulation(dir)
        for_each_precision() do p
            m = GwfModel(TEST_BACKEND, p.T, only(sim.models), 1)
            @test !isnothing(m.npf.cv) && !isnothing(m.wd)
            # Head-dependent conductances: the off-diagonals are rewritten at every
            # formulation, with a new id (the preconditioner then takes the full setup).
            ModflowGPU.apply_period!(m, 1)
            ModflowGPU.start_timestep!(m, 1.0)
            ModflowGPU.formulate!(m)
            id1 = m.offdiag_id
            ModflowGPU.formulate!(m)
            @test m.offdiag_id > id1
        end
    end
    # A dry cell that gets a constant head takes its recharge back from the cell below (`rch_cf`), also when no cell
    # dries or rewets in that period.
    mktempdir() do tmp
        dir = cp(joinpath(@__DIR__, "..", "models", "wetdry"), joinpath(tmp, "m"))
        chd = read(joinpath(dir, "wd.chd"), String)
        write(joinpath(dir, "wd.chd"), replace(chd, r"BEGIN period  3.*"s => "BEGIN period  2\n  1 1 1  15.0\nEND period  2\n"))
        m = GwfModel(TEST_BACKEND, Float64, only(load_simulation(dir).models), 3)
        rch = only(p for p in m.packages if ModflowGPU.boundary_kind(p) === :RCH)
        ModflowGPU.apply_period!(m, 1)
        m.ibound_host[1] = 0
        copyto!(m.ibound, m.ibound_host)
        ModflowGPU._ibound_changed!(m)
        @test Array(rch.nodelist)[1:2] == [13, 2]
        ModflowGPU.apply_period!(m, 2)
        @test m.ibound_host[1] == -1
        @test Array(rch.nodelist)[1:2] == [1, 2]
    end
    # A confined model keeps the constant-conductance path (no ConvertibleNpf, no WetDry).
    mc = joinpath(@__DIR__, "..", "models", "coupling_rde")
    m = GwfModel(TEST_BACKEND, Float64, only(load_simulation(mc).models), 3)
    @test isnothing(m.npf.cv) && isnothing(m.wd)
    ModflowGPU.apply_period!(m, 1)
    ModflowGPU.start_timestep!(m, 1.0)
    ModflowGPU.formulate!(m)
    id1 = m.offdiag_id
    ModflowGPU.formulate!(m)
    @test m.offdiag_id == id1
end

# T6.10: DATA-SAT (NPF SAVE_SATURATION; gwf-npf.f90 `sav_sat`) against mf6 6.8.2: the
# wetting/drying and Newton test models with SAVE_SATURATION added (dry cells: 0; the
# smoothed Newton saturation), and two THICKSTRT models built here (confined cells with
# the saturation of STRT: one with only such cells, `cv === nothing`, one mixed). T9.22: with a cell that starts dry.
const _SAT_MF6 = get(ENV, "MF6", joinpath(REFERENCE_DIR, "mf6.8.2_linux", "bin", "mf6"))

function _thickstrt_model(ict; strt = [6.0, 5.5, 5.0, 4.0])
    dis = ModflowGPU.build_dis(; delr = 100.0, delc = 100.0, top = 10.0, botm = zeros(4, 1, 1))
    chd = ModflowGPU.build_boundary(:CHD, dis; periods = [1 => (; cells = [(1, 1, 1), (1, 1, 4)], values = [6.0, 4.0])])
    oc = ModflowGPU.build_oc(; head_file = "t.hds", budget_file = "t.cbc", periods = [1 => ["SAVE HEAD ALL", "SAVE BUDGET ALL"]])
    npf = ModflowGPU.build_npf(dis; k = 2.0, icelltype = ict, thickstrt = true, save_saturation = true, save_flows = true)
    m = ModflowGPU.build_model("t"; dis, npf, ic = ModflowGPU.build_ic(dis; strt), oc, boundaries = [chd])
    ims = ModflowGPU.build_ims(; outer_dvclose = 1.0e-9, inner_dvclose = 1.0e-10, inner_rclose = 1.0e-8, linear_acceleration = :bicgstab)
    return ModflowGPU.build_simulation(m; tdis = ModflowGPU.build_tdis(; perlen = 1.0), ims)
end

@testset "DATA-SAT (T6.10, sav_sat) vs mf6" begin
    if !isfile(_SAT_MF6)
        @info "Skipping the DATA-SAT test: mf6 not found at $_SAT_MF6"
    else
        cases = Any[
            ("wetdry", joinpath(@__DIR__, "..", "models", "wetdry"), "wd.npf", "wd.cbc"),
            ("newton", joinpath(@__DIR__, "..", "models", "newton"), "nwt.npf", "nwt.cbc"),
            ("thickstrt", _thickstrt_model(-1), "", "t.cbc"),
            ("thickstrt-mixed", _thickstrt_model([-1, 1, 1, -1]), "", "t.cbc"),
            ("thickstrt-dry", _thickstrt_model(-1; strt = [6.0, 5.5, -1.0, 4.0]), "", "t.cbc"),
            ("thickstrt-mixed-dry", _thickstrt_model([-1, 1, -1, -1]; strt = [6.0, 5.5, 0.0, 4.0]), "", "t.cbc"),
        ]
        for (name, src, npffile, cbc) in cases
            mktempdir() do dir
                ref = joinpath(dir, "mf6")
                if src isa String
                    cp(src, ref)
                    f = joinpath(ref, npffile)
                    write(f, replace(read(f, String), "BEGIN options\n" => "BEGIN options\n  SAVE_SATURATION\n"; count = 1))
                else
                    ModflowGPU.write_simulation(ref, src)
                end
                out = read(pipeline(Cmd(`$_SAT_MF6`; dir = ref); stderr = devnull), String)
                @test occursin("Normal termination", out)
                b = ModflowGPU.open_budget_file(joinpath(ref, cbc))
                ib = ModflowGPU.find_budget_records(b; text = "DATA-SAT")
                @test !isempty(ib)
                spec = ModflowGPU.load_simulation(ref)
                @test only(spec.models).npf.save_saturation
                for_each_precision() do p
                    ours = joinpath(dir, "ours-$(p.preset)")
                    mkpath(ours)
                    ModflowGPU.run(spec; backend = TEST_BACKEND, precision = p.preset, outdir = ours)
                    a = ModflowGPU.open_budget_file(joinpath(ours, cbc))
                    ia = ModflowGPU.find_budget_records(a; text = "DATA-SAT")
                    @test length(ia) == length(ib)
                    # DATA-SAT follows DATA-SPDIS or FLOW-JA-FACE, as in MF6.
                    @test [strip(r.text) for r in a.records] == [strip(r.text) for r in b.records]
                    worst = 0.0
                    for (i, j) in zip(ia, ib)
                        ra, rb = a.records[i], b.records[j]
                        @test (ra.kstp, ra.kper, ra.imeth, ra.auxtxt) == (rb.kstp, rb.kper, rb.imeth, rb.auxtxt)
                        @test (ra.modelnam1, ra.paknam1, ra.modelnam2, ra.paknam2) == (rb.modelnam1, rb.paknam1, rb.modelnam2, rb.paknam2)
                        qa, qb = ModflowGPU.read_budget(a, i), ModflowGPU.read_budget(b, j)
                        @test qa.id1 == qb.id1 && qa.id2 == qb.id2 && qa.q == qb.q
                        worst = max(worst, maximum(abs.(qa.aux .- qb.aux)))
                    end
                    @test worst < (p.T === Float64 ? 1.0e-8 : 1.0e-5)
                    if startswith(name, "thickstrt")
                        heads(d) = ModflowGPU.read_head(ModflowGPU.open_head_file(joinpath(d, "t.hds")), 1)
                        @test isapprox(heads(ours), heads(ref); atol = p.T === Float64 ? 1.0e-8 : 1.0e-4, norm = x -> maximum(abs, x))
                    end
                    @info "DATA-SAT $name vs mf6, :$(p.preset): max |Δsat| = $(round(worst; sigdigits = 3))"
                end
            end
        end
    end
end
