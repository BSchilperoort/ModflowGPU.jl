# Spherical geometry (T7.2, a ModflowGPU extension: `SphericalGeometry`, `build_dis(...;
# spherical)`): the geometry of the sphere (areas, face widths and distances against the
# formulas, the area of the globe, row order, the plane limit), the checks, the DISU
# description of a spherical grid (test/grids.jl `_dis_as_disu`: the same connectivity),
# RCH and EVT on the true areas, and runs in every precision preset: bitwise the same as the
# DISU description with Jacobi, and parity against mf6 6.8.2 running that DISU grid (written
# and run at test time; skipped without mf6). Geometry is host Float64 (no precision loop).
using ModflowGPU: DisSpec, DisuSpec, SphericalGeometry, EARTH_RADIUS, Connectivity, build_connectivity, build_dis,
    build_npf, build_ic, build_sto, build_boundary, build_model, build_tdis, build_ims, build_simulation, build_oc,
    oc_record, write_simulation, load_simulation, MF6UnsupportedError

# The test model's grid: 8 columns of 2–4° by 6 rows of 6–10° from 75°N to 27°N, two
# layers, a sloping top and an excluded cell in each layer.
function _spherical_dis(; northward = false, nogrb = false)
    ncol, nrow, nlay = 8, 6, 2
    delr = [2.0, 3.0, 2.0, 4.0, 3.0, 2.0, 3.0, 2.0]
    delc = [6.0, 8.0, 10.0, 8.0, 6.0, 10.0]
    top = [100.0 + 2.0 * j - 1.5 * i for j in 1:ncol, i in 1:nrow]
    botm = cat(top .- 50.0, fill(-100.0, ncol, nrow); dims = 3)
    idomain = ones(Int32, ncol, nrow, nlay)
    idomain[8, 1, 1] = 0
    idomain[3, 4, 2] = 0
    lat = northward ? 27.0 : 75.0
    return build_dis(; delr, delc, top, botm, idomain, nogrb, spherical = SphericalGeometry(; latitude = lat, northward), length_units = :meters)
end

# A model with every stress package of the coupling (CHD, WEL, GHB, RCH, RIV, DRN, EVT),
# STO steady state then transient, on grid `d` (the spherical DIS, or its DISU description).
function _spherical_model(d; spdis = true)
    dd = d isa DisSpec ? d : _spherical_dis()
    sz = (8, 6, 2)
    v(a) = d isa DisSpec ? a : vec(a)
    lin(j, i, k) = (k - 1) * 48 + (i - 1) * 8 + j
    k = [10.0 + ((3 * j + 5 * i + 7 * kk) % 11) * 4.0 for j in 1:sz[1], i in 1:sz[2], kk in 1:sz[3]]
    top = vec(dd.top)
    rch = [lin(j, i, 1) for i in 1:6 for j in 1:8 if (j, i) != (8, 1)]
    evt = rch[10:20]
    bnd = [
        build_boundary(:CHD, d; periods = [1 => (; cells = [lin(1, 1, 1), lin(1, 2, 1), lin(1, 3, 2)], values = [95.0, 96.5, 94.25])], save_flows = true),
        build_boundary(:WEL, d; periods = [1 => (; cells = [lin(4, 3, 2), lin(6, 5, 2)], values = [-2.0e4, -1.0e4]), 2 => (; cells = [lin(4, 3, 2)], values = [-3.0e4])], save_flows = true),
        build_boundary(:GHB, d; periods = [1 => (; cells = [lin(8, 6, 1), lin(7, 6, 2)], values = [97.0 5.0e3; 99.0 2.0e3])], save_flows = true),
        build_boundary(:RCH, d; periods = [1 => (; cells = rch, values = [2.0e-7 + 1.0e-8 * (c % 7) for c in rch]), 2 => (; cells = rch, values = fill(3.0e-7, length(rch)))], save_flows = true),
        build_boundary(:RIV, d; periods = [1 => (; cells = [lin(3, 2, 1), lin(4, 2, 1), lin(5, 5, 1)], values = [99.0 3.0e3 92.0; 99.5 3.0e3 92.0; 101.0 4.0e3 95.0])], save_flows = true),
        build_boundary(:DRN, d; periods = [1 => (; cells = [lin(2, 6, 1), lin(6, 2, 1)], values = [top[lin(2, 6, 1)] - 5.0 2.0e3; top[lin(6, 2, 1)] - 3.0 2.5e3])], save_flows = true),
        build_boundary(:EVT, d; periods = [1 => (; cells = evt, values = [top[evt] fill(4.0e-7, length(evt)) fill(20.0, length(evt))])], save_flows = true),
    ]
    return build_model(
        "sph"; dis = d, npf = build_npf(d; k = v(k), k33 = v(1.0e-6 .* k), save_flows = true, save_specific_discharge = spdis),
        ic = build_ic(d; strt = v(fill(100.0, sz))), sto = build_sto(d; ss = v(fill(1.0e-5, sz)), periods = [1 => :steady_state, 2 => :transient], save_flows = true),
        oc = build_oc(; head_file = "sph.hds", budget_file = "sph.cbc", periods = [1 => [oc_record(:save, "HEAD"), oc_record(:save, "BUDGET"), oc_record(:print, "BUDGET")]]),
        boundaries = bnd,
    )
end

# An independent MF6 DISU grid of the cells of the spherical DIS grid `dis` (T7.2 review):
# the connections and their geometry written out cell by cell from the formulas of a
# latitude–longitude grid (area R²Δλ(sin φn − sin φs), CL12 and HWVA per face), not from
# `build_connectivity`, in MF6's DISU order (the cell, then its neighbours by increasing
# node number). The vertices and cell centres (degrees) and IDOMAIN are those of
# `_dis_as_disu`, which carry no spherical geometry.
function _sphere_disu(dis::DisSpec)
    g = dis.spherical
    R = g.radius
    ncol, nrow, nlay = Int(dis.ncol), Int(dis.nrow), Int(dis.nlay)
    edge = g.latitude .+ (g.northward ? 1.0 : -1.0) .* [0.0; cumsum(dis.delc)]  # row i: edge[i] to edge[i + 1]
    φc(i) = 0.5 * (edge[i] + edge[i + 1])
    Δλ(j) = deg2rad(dis.delr[j])
    Δφ(i) = deg2rad(dis.delc[i])
    area(j, i) = R^2 * Δλ(j) * abs(sind(edge[i]) - sind(edge[i + 1]))
    node(j, i, k) = (k - 1) * nrow * ncol + (i - 1) * ncol + j
    tops = cat(dis.top, dis.botm[:, :, 1:(end - 1)]; dims = 3)
    iac, ja, ihc, cl12, hwva, ang = Int32[], Int32[], Int32[], Float64[], Float64[], Float64[]
    conn!(m, h, c, w, a) = (push!(ja, m); push!(ihc, h); push!(cl12, c); push!(hwva, w); push!(ang, a))
    for k in 1:nlay, i in 1:nrow, j in 1:ncol
        n0 = length(ja)
        half = 0.5 * (tops[j, i, k] - dis.botm[j, i, k])
        conn!(node(j, i, k), 0, 0.0, 0.0, 0.0)
        k > 1 && conn!(node(j, i, k - 1), 0, half, area(j, i), 180.0)                         # up
        i > 1 && conn!(node(j, i - 1, k), 1, 0.5 * R * Δφ(i), R * cosd(edge[i]) * Δλ(j), 90.0)  # back
        j > 1 && conn!(node(j - 1, i, k), 1, 0.5 * R * cosd(φc(i)) * Δλ(j), R * Δφ(i), 180.0)   # left
        j < ncol && conn!(node(j + 1, i, k), 1, 0.5 * R * cosd(φc(i)) * Δλ(j), R * Δφ(i), 0.0)  # right
        i < nrow && conn!(node(j, i + 1, k), 1, 0.5 * R * Δφ(i), R * cosd(edge[i + 1]) * Δλ(j), 270.0)  # front
        k < nlay && conn!(node(j, i, k + 1), 0, half, area(j, i), 0.0)                         # down
        push!(iac, length(ja) - n0)
    end
    d = _dis_as_disu(dis; vertices = true)
    return DisuSpec(;
        nodes = d.nodes, nja = Int32(length(ja)), nvert = d.nvert, top = vec(tops), bot = vec(dis.botm),
        area = [area(j, i) for j in 1:ncol, i in 1:nrow, _ in 1:nlay][:], idomain = d.idomain, iac, ja, ihc, cl12, hwva,
        angldegx = ang, vertices = d.vertices, cell_center = d.cell_center, cell_vertices = d.cell_vertices, file = "test.disu",
    )
end

const _SPH_TDIS = build_tdis(; perlen = [1.0, 3650.0], nstp = [1, 4], tsmult = [1.0, 1.5])
const _SPH_IMS = build_ims(; print_option = :summary, outer_dvclose = 1.0e-9, inner_dvclose = 1.0e-10, inner_rclose = 1.0e-6, linear_acceleration = :bicgstab, inner_maximum = 500, outer_maximum = 100)
_spherical_sim(d; kw...) = build_simulation([_spherical_model(d; kw...)]; tdis = _SPH_TDIS, ims = _SPH_IMS)

@testset "Spherical geometry" begin
    R = EARTH_RADIUS
    @testset "geometry of the sphere" begin
        # The globe in 5° cells: the areas add up to 4πR², each row's to its zone.
        g = build_dis(; delr = 5.0, delc = 5.0, top = 0.0, botm = fill(-10.0, 72, 36, 1), spherical = SphericalGeometry(; latitude = 90.0))
        c = build_connectivity(g)
        @test c.grid === :dis && c.nodes == 72 * 36
        @test isapprox(sum(c.area), 4pi * R^2; rtol = 1.0e-14)
        a = reshape(c.area, 72, 36)
        zone(φn, φs) = R^2 * deg2rad(5.0) * (sind(φn) - sind(φs))
        @test all(isapprox(a[j, i], zone(95.0 - 5i, 90.0 - 5i); rtol = 1.0e-12) for j in 1:72, i in 1:36)
        @test a[:, 1:18] == a[:, 36:-1:19]  # symmetric about the equator

        # One cell's connections on the test grid (row 2: 69°N to 61°N, column 3: 2°).
        d = _spherical_dis()
        c = build_connectivity(d)
        nr(j, i, k) = c.nodereduced[(k - 1) * 48 + (i - 1) * 8 + j]
        n = nr(3, 2, 1)
        φc = 65.0
        @test c.area[n] ≈ R^2 * deg2rad(2.0) * (sind(69.0) - sind(61.0)) rtol = 1.0e-13
        jj(n, m) = c.jas[ModflowGPU.getjaindex(c, n, m)]
        e = jj(n, nr(4, 2, 1))  # right: column 4 is 4° wide
        @test c.ihc[e] == 1
        @test c.cl1[e] ≈ 0.5 * R * cosd(φc) * deg2rad(2.0) rtol = 1.0e-14
        @test c.cl2[e] ≈ 0.5 * R * cosd(φc) * deg2rad(4.0) rtol = 1.0e-14
        @test c.hwva[e] ≈ R * deg2rad(8.0) rtol = 1.0e-14
        f = jj(n, nr(3, 3, 1))  # front: row 3 (61°N to 51°N), shared edge at 61°N
        @test c.cl1[f] ≈ 0.5 * R * deg2rad(8.0) rtol = 1.0e-14
        @test c.cl2[f] ≈ 0.5 * R * deg2rad(10.0) rtol = 1.0e-14
        @test c.hwva[f] ≈ R * cosd(61.0) * deg2rad(2.0) rtol = 1.0e-14
        b = jj(nr(3, 1, 1), n)  # back connection of the cell: edge at 69°N
        @test c.hwva[b] ≈ R * cosd(69.0) * deg2rad(2.0) rtol = 1.0e-14
        v = jj(n, nr(3, 2, 2))  # down: the cell area, half thicknesses
        @test c.ihc[v] == 0 && c.hwva[v] == c.area[n]
        @test c.cl1[v] == 0.5 * (c.top[n] - c.bot[n])
        # Cell centres stay in degrees (as DIS computes them from DELR/DELC).
        @test c.xc[n] == 2.0 + 3.0 + 1.0 && c.yc[n] == 48.0 - 6.0 - 4.0

        # Rows in increasing latitude (`northward`): the same cells mirrored.
        cn = build_connectivity(_spherical_dis(; northward = true))
        @test cn.nodes == c.nodes
        # Row i of the northward grid lies where row 7 - i of the southward grid would with
        # the DELC reversed; compare with a southward grid of reversed rows instead.
        dr = _spherical_dis(; northward = true)
        ds = build_dis(;
            delr = dr.delr, delc = reverse(dr.delc), top = dr.top[:, end:-1:1], botm = dr.botm[:, end:-1:1, :],
            idomain = dr.idomain[:, end:-1:1, :], spherical = SphericalGeometry(; latitude = 27.0 + sum(dr.delc)),
        )
        cs = build_connectivity(ds)
        flip(x) = vec(reshape(x[1:96], 8, 6, 2)[:, end:-1:1, :])
        full(cc) = (out = zeros(96); out[cc.nodeuser] = cc.area; out)
        @test isapprox(flip(full(cn)), full(cs); rtol = 1.0e-14)

        # Small cells at the equator: the plane geometry of DELR · πR/180.
        s = 1.0e-3
        de = build_dis(; delr = s, delc = s, top = 0.0, botm = fill(-1.0, 3, 2, 1), spherical = SphericalGeometry(; latitude = s))
        ce = build_connectivity(de)
        cp = build_connectivity(build_dis(; delr = s * pi * R / 180, delc = s * pi * R / 180, top = 0.0, botm = fill(-1.0, 3, 2, 1)))
        @test _rel_close(ce.area, cp.area; rtol = 1.0e-9) && _rel_close(ce.hwva, cp.hwva; rtol = 1.0e-9)
        @test _rel_close(ce.cl1, cp.cl1; rtol = 1.0e-9) && _rel_close(ce.cl2, cp.cl2; rtol = 1.0e-9)
        # A radius in other length units.
        dk = build_dis(; delr = 1.0, delc = 1.0, top = 0.0, botm = fill(-1.0, 2, 2, 1), spherical = SphericalGeometry(; latitude = 1.0, radius = 6371.0))
        @test isapprox(sum(build_connectivity(dk).area), 4 * 6371.0^2 * deg2rad(1.0) * sind(1.0); rtol = 1.0e-13)
    end

    @testset "checks" begin
        botm = fill(-10.0, 4, 3, 1)
        err(f) = (
            try
                f()
                nothing
            catch e
                e
            end
        )
        e = err(() -> build_dis(; delr = 1.0, delc = 31.0, top = 0.0, botm, spherical = SphericalGeometry(; latitude = 0.0)))
        @test e isa ArgumentError && occursin("outer edge of row 3 lies at latitude -93.0", e.msg)
        e = err(() -> build_dis(; delr = 1.0, delc = 1.0, top = 0.0, botm, spherical = SphericalGeometry(; latitude = 89.5, northward = true)))
        @test e isa ArgumentError && occursin("edge of rows 1 and 2 lies at latitude 90.5", e.msg)
        e = err(() -> build_dis(; delr = 91.0, delc = 1.0, top = 0.0, botm, spherical = SphericalGeometry(; latitude = 0.0)))
        @test e isa ArgumentError && occursin("span 364.0 degrees of longitude", e.msg)
        e = err(() -> build_dis(; delr = 1.0, delc = 1.0, top = 0.0, botm, spherical = SphericalGeometry(; latitude = 0.0, radius = 0.0)))
        @test e isa ArgumentError && occursin("radius = 0.0", e.msg)
        # The sum of DELC may round past the pole.
        @test build_dis(; delr = 1.0, delc = 60.0, top = 0.0, botm, spherical = SphericalGeometry(; latitude = 90.0)) isa DisSpec
        @test sum(build_connectivity(build_dis(; delr = 90.0, delc = 60.0, top = 0.0, botm, spherical = SphericalGeometry(; latitude = 90.0))).area) ≈ 4pi * R^2 rtol = 1.0e-14
        # The default: MF6's plane geometry, also for loaded input.
        @test isnothing(build_dis(; delr = 1.0, delc = 1.0, top = 0.0, botm).spherical)
        @test isnothing(only(load_simulation(joinpath(@__DIR__, "..", "models", "ts_tas")).models).dis.spherical)
        # XT3D (plane connection vectors) and MF6 files (no spherical DIS) are rejected.
        d = _spherical_dis()
        x = build_model("x"; dis = d, npf = build_npf(d; k = 1.0, xt3d = true), ic = build_ic(d; strt = 100.0), boundaries = [build_boundary(:CHD, d; periods = [1 => (; cells = [1], values = [100.0])])])
        @test_throws MF6UnsupportedError ModflowGPU.run(build_simulation([x]; tdis = build_tdis(; perlen = 1.0), ims = _SPH_IMS); backend = TEST_BACKEND, write_output = false)
        e = err(() -> mktempdir(dir -> write_simulation(dir, _spherical_sim(d))))
        @test e isa ArgumentError && occursin("model SPH has a spherical DIS grid", e.msg)
    end

    @testset "DISU description: the same connectivity" begin
        d = _spherical_dis()
        c = build_connectivity(d)
        u = build_connectivity(_dis_as_disu(d; vertices = true))
        @test u.grid === :disu
        @test all(getfield(c, f) == getfield(u, f) for f in (:nodes, :nodesuser, :nja, :njas, :nodeuser, :nodereduced, :ia, :ja, :isym, :jas, :ihc, :cl1, :cl2, :hwva, :top, :bot, :area))
        @test _rel_close(c.anglex, u.anglex) && _rel_close(c.xc, u.xc) && _rel_close(c.yc, u.yc)
        # The DISU grid written out from the formulas (`_sphere_disu`, independent of the
        # port) is the same grid, for rows southward and northward.
        for nw in (false, true)
            dn = _spherical_dis(; northward = nw)
            a, b = _dis_as_disu(dn; vertices = true), _sphere_disu(dn)
            @test (a.nodes, a.nja, a.iac, a.ja, a.ihc, a.idomain) == (b.nodes, b.nja, b.iac, b.ja, b.ihc, b.idomain)
            @test a.top == b.top && a.bot == b.bot
            @test _rel_close(a.area, b.area; rtol = 1.0e-13)
            @test _rel_close(a.cl12, b.cl12; rtol = 1.0e-13) && _rel_close(a.hwva, b.hwva; rtol = 1.0e-13)
            @test a.angldegx == b.angldegx
        end
    end

    @testset "RCH and EVT on the true cell areas" begin
        # Recharge and the maximum ET rate are per unit area; their flows are rate × area of
        # the sphere (no area-factor scaling of the rates).
        d = _spherical_dis()
        c = build_connectivity(d)
        sim = _spherical_sim(d; spdis = false)
        for_each_precision() do p
            r = ModflowGPU.run(sim; backend = TEST_BACKEND, precision = p.preset, write_output = false, preconditioner = :jacobi)
            @test r.converged
            b = first(r.budgets)  # the steady-state period
            rch = only(t for t in b.terms if t.name == "RCH")
            spec = only(x for x in only(sim.models).boundaries if x isa ModflowGPU.BoundarySpec{:RCH})
            pl = spec.periods.data[1]
            # (without the CHD cells 1 and 9 of layer 1, whose recharge MF6 does not count)
            expected = sum(pl.bound[1, i] * c.area[c.nodereduced[pl.nodeu[i]]] for i in eachindex(pl.nodeu) if !(pl.nodeu[i] in (1, 9)))
            @test rch.rate_in ≈ expected rtol = (p.T === Float64 ? 1.0e-12 : 1.0e-6)
            @test rch.rate_out == 0
        end
        # EVT at its maximum rate (heads held above the ET surface by GHB in every cell) and
        # RCH on a 1° grid from 80°N to 74°N: flows Σ rate × area of the sphere.
        g = build_dis(; delr = 1.0, delc = 1.0, top = 0.0, botm = fill(-10.0, 4, 6, 1), spherical = SphericalGeometry(; latitude = 80.0))
        cg = build_connectivity(g)
        rate = [1.0e-6 * (1 + n % 3) for n in 1:24]
        m = build_model(
            "g"; dis = g, npf = build_npf(g; k = 1.0), ic = build_ic(g; strt = 5.0), boundaries = [
                build_boundary(:GHB, g; periods = [1 => (; cells = collect(1:24), values = [fill(5.0, 24) fill(1.0e9, 24)])]),
                build_boundary(:RCH, g; periods = [1 => (; cells = collect(1:24), values = 2 .* rate)]),
                build_boundary(:EVT, g; periods = [1 => (; cells = collect(1:24), values = [zeros(24) rate fill(1.0, 24)])]),
            ],
        )
        for_each_precision() do p
            r = ModflowGPU.run(build_simulation([m]; tdis = build_tdis(; perlen = 1.0), ims = _SPH_IMS); backend = TEST_BACKEND, precision = p.preset, write_output = false)
            @test r.converged
            b = only(r.budgets)
            t(name) = only(x for x in b.terms if x.name == name)
            tol = p.T === Float64 ? 1.0e-12 : 1.0e-6
            @test t("RCH").rate_in ≈ sum(2 .* rate .* cg.area) rtol = tol
            @test t("EVT").rate_out ≈ sum(rate .* cg.area) rtol = tol
            @test t("EVT").rate_in == 0
        end
        # The stepping API gives the true areas.
        sg = ModflowGPU.initialize(build_simulation([m]; tdis = build_tdis(; perlen = 1.0), ims = _SPH_IMS); backend = TEST_BACKEND, write_output = false)
        @test ModflowGPU.get_value(sg, "G/DIS/AREA") == cg.area
        ModflowGPU.finalize(sg)
    end

    @testset "runs: the DISU description, bitwise (Jacobi)" begin
        d = _spherical_dis()
        u = _dis_as_disu(d)
        for_each_precision() do p
            jrun(g) = ModflowGPU.run(_spherical_sim(g; spdis = false); backend = TEST_BACKEND, precision = p.preset, write_output = false, preconditioner = :jacobi)
            r0, r = jrun(d), jrun(u)
            @test r0.converged && r.converged && r.heads == r0.heads
            @test [[(t.name, t.rate_in, t.rate_out) for t in b.terms] for b in r.budgets] ==
                [[(t.name, t.rate_in, t.rate_out) for t in b.terms] for b in r0.budgets]
            # True geometry matters: the plane grid of the same DELR · DELC in metres differs.
            dp = build_dis(; delr = d.delr .* (pi * EARTH_RADIUS / 180), delc = d.delc .* (pi * EARTH_RADIUS / 180), top = d.top, botm = d.botm, idomain = d.idomain)
            rp = jrun(dp)
            @info "Spherical vs plane grid of the same degrees, :$(p.preset): max |Δh| = $(round(maximum(abs.(rp.heads .- r0.heads)); sigdigits = 3)) m"
            @test maximum(abs.(rp.heads .- r0.heads)) > 1.0
        end
    end

    @testset "parity with mf6 on the DISU description" begin
        if !isfile(RUN_MF6)
            @info "Skipping the spherical geometry parity test: mf6 not found at $RUN_MF6 (set REFERENCE_DIR or MF6)"
        else
            mktempdir() do tmp
                dir = joinpath(tmp, "spherical")
                # mf6 runs the DISU grid written out from the formulas (`_sphere_disu`).
                u = DisuSpec(; (f => getfield(_sphere_disu(_spherical_dis()), f) for f in fieldnames(DisuSpec))..., nogrb = true)
                usim = _spherical_sim(u)
                write_simulation(dir, usim)
                @test only(load_simulation(dir).models).dis isa DisuSpec
                out = read(Cmd(`$RUN_MF6`; dir), String)
                @test occursin("Normal termination", out)
                _run_parity("spherical DIS vs mf6 DISU", dir; engine = _spherical_sim(_spherical_dis()))
            end
        end
    end
end
