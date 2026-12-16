# Writes the multi-model test models of T6.15 into test/models/multimodel/<case>/ (run with
# mf6 at test time, group multimodel). Modelled on the MF6 autotests (flopy is not installed,
# so the files are written here). The autotests set DEV_INTERFACEMODEL_ON on the exchanges,
# a developer option that mf6 6.8.2 (a release build) rejects; without it a serial MF6 run
# couples the models through the classical exchange (exg-gwfgwf.f90 `condcalc`,
# `gwf_gwf_fn`, `rewet`), and through the interface model only for XT3D on the exchange.
#
# - ifmod_newton: test_gwf_ifmod_newton.py. A 3 × 1 × 15 convertible DIS reference model and
#   the same grid split into a left (10 columns) and a right (5 columns) model joined by a
#   GWF6-GWF6 exchange, all NEWTON and in one solution (IMS COMPLEXITY COMPLEX); the models
#   start almost dry (STRT −40), CHD on the outer columns, a second period lowers the left
#   CHD so that part of the top layer drains. The exchange has no NEWTON: its connections
#   take the standard conductance between the Newton models.
# - par_newton: test_par_gwf_newton.py run serially (its models are those of ifmod_newton),
#   here with NEWTON on the exchange (upstream conductance and Newton terms, `gwf_gwf_fn`).
# - ifmod_rewet: test_gwf_ifmod_rewet.py. As ifmod_newton without NEWTON, with REWET
#   (WETFCT 1, IWETIT 1, IHDWET 1, WETDRY −0.001), IMS CG; in the second period a cell next
#   to the exchange dries on one side and stays wet on the other.
# - ifmod_rewet_h: ifmod_rewet with WETDRY 0.5 (horizontal rewetting too) and IHDWET 0.
# - rewet_exchange: a wet left model (1 × 1 × 10, CHD) and a dry right one (1 × 1 × 5, GHB):
#   the right model's first cell is rewetted across the exchange (`rewet`), then the rest of
#   its row by its own neighbours.
# - ifmod_mult_exg: test_gwf_ifmod_mult_exg.py. A confined parent DIS 1 × 6 × 8 (10 m) with
#   a 4 × 4 hole (IDOMAIN 0) refined 4 × 4 by a child DIS 1 × 16 × 16, connected by two
#   exchanges: the northern half with XT3D (MF6's interface model), the southern half
#   without (PRINT_FLOWS on both).
# - disu_noverts_{no,left,right,all}: test_par_gwf_disu_noverts.py run serially. Two 1 × 1 × 5
#   DIS grids written as DISU (as flopy's `get_disu_kwargs`), with or without VERTICES and
#   CELL2D in the left and the right model, CHD 1 and 10 at the outer cells, one exchange.
# - disu_xt3d_all: disu_noverts_all with XT3D on the exchange (both grids with vertices; MF6
#   rejects XT3D on the exchange when a DISU model has none).
# - two_solutions: two IMS solutions in one solution group (MXITER 1), no exchange between
#   them: solution 1 a confined left–right pair with an exchange (CG), solution 2 a
#   convertible NEWTON model with WEL and RCH (BICGSTAB, other closures); a steady-state
#   period, then a transient one of 3 steps.
# - two_solutions_mxiter: the same with MXITER 2 in the solution group (the group's Picard
#   loop, SolutionGroup.f90 `sgp_ca`).
#
# - exchange_keephead (T6.21): a NEWTON model (left, 1 × 1 × 10) and a model without NEWTON
#   (right, its first cell with a higher bottom), an exchange with NEWTON, STO6 and ATS6: the
#   first 2000-day try of period 2 fails (OUTER_MAXIMUM 6) with the right model's first cell
#   dried in it (no REWET: it cannot rewet), which then keeps the head of the start of the
#   step (`keephead`); exg-gwfgwf.f90 `gwf_gwf_fn` uses that head, not HDRY.
# - ptc_zero_first, ptc_zero_last (T6.20): two NEWTON models in one solution without an
#   exchange, steady state: `flat` (3 × 3, STRT 0 and a CHD of 0: its residual is exactly
#   zero) and `drain` (5 × 5, K 0.01, CHD 5 on column 1, a well of 1 m³/d: max |res|/V is
#   5e-6, below 1/(10·delt) = 0.1). MF6 calls `gwf_ptc` per model in the solution's order
#   (`sln_calc_ptc`): with `flat` first its zero-residual fallback sets the PTC factor to
#   0.1, with `drain` first the factor is drain's 5e-6.
#
#   julia test/models/multimodel/generate.jl
const ROOT = @__DIR__

function write_case(case, files::Vector{Pair{String, String}})
    dir = joinpath(ROOT, case)
    rm(dir; force = true, recursive = true)
    mkpath(dir)
    for (f, t) in files
        write(joinpath(dir, f), t)
    end
    return dir
end

fmt(x::Real) = x == round(x) && abs(x) < 1.0e15 ? string(round(Int, x)) * ".0" : string(Float64(x))

function mfsim(comment, tdis, models, exchanges, groups)
    io = IOBuffer()
    println(io, "# ", comment)
    println(io, "BEGIN options\nEND options\n")
    println(io, "BEGIN timing\n  TDIS6  $tdis\nEND timing\n")
    println(io, "BEGIN models")
    for (nam, name) in models
        println(io, "  gwf6  $nam  $name")
    end
    println(io, "END models\n")
    println(io, "BEGIN exchanges")
    for (f, m1, m2) in exchanges
        println(io, "  GWF6-GWF6  $f  $m1  $m2")
    end
    println(io, "END exchanges\n")
    for (ig, (mxiter, sols)) in enumerate(groups)
        println(io, "BEGIN solutiongroup  $ig")
        mxiter > 1 && println(io, "  MXITER  $mxiter")
        for (ims, names) in sols
            println(io, "  ims6  $ims  ", join(names, "  "))
        end
        println(io, "END solutiongroup  $ig")
    end
    return String(take!(io))
end

function tdis(periods)
    io = IOBuffer()
    println(io, "BEGIN options\n  TIME_UNITS  days\nEND options\n")
    println(io, "BEGIN dimensions\n  NPER  $(length(periods))\nEND dimensions\n")
    println(io, "BEGIN perioddata")
    for (perlen, nstp, tsmult) in periods
        println(io, "  $(fmt(perlen))  $nstp  $(fmt(tsmult))")
    end
    println(io, "END perioddata")
    return String(take!(io))
end

function namfile(name, packages; newton = false)
    io = IOBuffer()
    println(io, "BEGIN options")
    newton && println(io, "  NEWTON")
    println(io, "END options\n")
    println(io, "BEGIN packages")
    for (ftype, f, pname) in packages
        println(io, "  $ftype  $f  $pname")
    end
    println(io, "END packages")
    return String(take!(io))
end

function arr(name, v)
    v isa Integer && return "  $name\n    CONSTANT  $v\n"
    v isa Real && return "  $name\n    CONSTANT  $(fmt(v))\n"
    eltype(v) <: Integer && return "  $name\n    INTERNAL  FACTOR  1\n      " * join(string.(v), "  ") * "\n"
    return "  $name\n    INTERNAL  FACTOR  1.0\n      " * join(fmt.(v), "  ") * "\n"
end

function disfile(; nlay, nrow, ncol, delr, delc, top, botm, xorigin = 0.0, yorigin = 0.0, idomain = nothing)
    io = IOBuffer()
    println(io, "BEGIN options\n  LENGTH_UNITS  meters")
    xorigin != 0.0 && println(io, "  XORIGIN  $(fmt(xorigin))")
    yorigin != 0.0 && println(io, "  YORIGIN  $(fmt(yorigin))")
    println(io, "END options\n")
    println(io, "BEGIN dimensions\n  NLAY  $nlay\n  NROW  $nrow\n  NCOL  $ncol\nEND dimensions\n")
    println(io, "BEGIN griddata")
    print(io, arr("delr", delr), arr("delc", delc), arr("top", top))
    println(io, "  botm  LAYERED")
    for b in botm
        println(io, "    CONSTANT  $(fmt(b))")
    end
    if !isnothing(idomain)
        println(io, "  idomain")
        println(io, "    INTERNAL  FACTOR  1")
        for row in eachrow(idomain)
            println(io, "      ", join(row, "  "))
        end
    end
    println(io, "END griddata")
    return String(take!(io))
end

npffile(; icelltype, k, extra_options = String[], extra_griddata = "") =
    "BEGIN options\n  SAVE_FLOWS\n  SAVE_SPECIFIC_DISCHARGE\n" * join("  " .* extra_options .* "\n") * "END options\n\n" *
    "BEGIN griddata\n" * arr("icelltype", icelltype) * arr("k", k) * extra_griddata * "END griddata\n"

icfile(strt) = "BEGIN griddata\n" * arr("strt", strt) * "END griddata\n"

ocfile(name) = """
BEGIN options
  BUDGET  FILEOUT  $name.cbc
  HEAD  FILEOUT  $name.hds
END options

BEGIN period  1
  SAVE  HEAD  ALL
  SAVE  BUDGET  ALL
  PRINT  BUDGET  ALL
END period  1
"""

# Stress periods of a list package: `periods[k] = records` (each a vector of strings).
function listfile(periods; options = String[])
    io = IOBuffer()
    println(io, "BEGIN options")
    foreach(o -> println(io, "  ", o), options)
    println(io, "END options\n")
    println(io, "BEGIN dimensions\n  MAXBOUND  $(maximum(length, values(periods)))\nEND dimensions\n")
    for k in sort!(collect(keys(periods)))
        println(io, "BEGIN period  $k")
        foreach(r -> println(io, "  ", r), periods[k])
        println(io, "END period  $k\n")
    end
    return String(take!(io))
end

function exgfile(rows; options = String[], aux = ["ANGLDEGX", "CDIST"])
    io = IOBuffer()
    println(io, "BEGIN options")
    isempty(aux) || println(io, "  AUXILIARY  ", join(aux, "  "))
    foreach(o -> println(io, "  ", o), options)
    println(io, "END options\n")
    println(io, "BEGIN dimensions\n  NEXG  $(length(rows))\nEND dimensions\n")
    println(io, "BEGIN exchangedata")
    foreach(r -> println(io, "  ", r), rows)
    println(io, "END exchangedata")
    return String(take!(io))
end

function imsfile(; options = String[], nonlinear = String[], linear = String[])
    io = IOBuffer()
    println(io, "BEGIN options")
    foreach(o -> println(io, "  ", o), options)
    println(io, "END options\n")
    println(io, "BEGIN nonlinear")
    foreach(o -> println(io, "  ", o), nonlinear)
    println(io, "END nonlinear\n")
    println(io, "BEGIN linear")
    foreach(o -> println(io, "  ", o), linear)
    println(io, "END linear")
    return String(take!(io))
end

# --- ifmod_newton, par_newton, ifmod_rewet (test_gwf_ifmod_newton.py, _rewet.py)

const IF_NLAY = 3
const IF_NCOL = 15
const IF_NLEFT = 10
const IF_NRIGHT = 5
const IF_DELR = 15.0 * 500.0 / IF_NCOL
const IF_DELC = 10.0 * 500.0
const IF_TOPS = [150.0, 50.0, 0.0, -50.0]
const IF_HLEFT = [150.0, 20.0]
const IF_HRIGHT = 60.0

# T6.19: `newton_right` (the right model's NEWTON, default `newton`) and `strt_right`.
# `sto` (T6.19): STO6 in every model (ICONVERT 1, a steady-state then a transient period),
# with SS_CONFINED_ONLY in the right model.
function ifmod_case(case; newton, rewet, exg_newton, wetdry = -0.001, ihdwet = 1, newton_right = newton, strt_right = -40.0, comment = "", sto = false)
    files = Pair{String, String}[]
    function chdrecords(cols_heads)
        d = Dict{Int, Vector{String}}()
        for kper in 1:2
            recs = String[]
            for (col, hs) in cols_heads
                h = hs[kper]
                for l in 1:IF_NLAY
                    h > IF_TOPS[l + 1] && push!(recs, "$l  1  $col  $(fmt(h))")
                end
            end
            d[kper] = recs
        end
        return d
    end
    npfopts = rewet ? ["REWET  WETFCT  1.0  IWETIT  1  IHDWET  $ihdwet"] : String[]
    npfgrid = rewet ? arr("wetdry", wetdry) : ""
    for (name, ncol, xorigin, chds) in (
            ("refmodel", IF_NCOL, -25 * IF_DELR, [(1, IF_HLEFT), (IF_NCOL, [IF_HRIGHT, IF_HRIGHT])]),
            ("leftmodel", IF_NLEFT, 0.0, [(1, IF_HLEFT)]),
            ("rightmodel", IF_NRIGHT, IF_NLEFT * IF_DELR, [(IF_NRIGHT, [IF_HRIGHT, IF_HRIGHT])]),
        )
        right = name == "rightmodel"
        pk = [("DIS6", "$name.dis", "dis"), ("IC6", "$name.ic", "ic"), ("NPF6", "$name.npf", "npf"), ("CHD6", "$name.chd", "chd_0"), ("OC6", "$name.oc", "oc")]
        if sto
            insert!(pk, 4, ("STO6", "$name.sto", "sto"))
            push!(
                files, "$name.sto" => "BEGIN options\n  SAVE_FLOWS\n" * (right ? "  SS_CONFINED_ONLY\n" : "") * "END options\n\nBEGIN griddata\n" *
                    arr("iconvert", 1) * arr("ss", 1.0e-5) * arr("sy", 0.1) * "END griddata\n\nBEGIN period  1\n  STEADY-STATE\nEND period  1\n\nBEGIN period  2\n  TRANSIENT\nEND period  2\n",
            )
        end
        push!(files, "$name.nam" => namfile(name, pk; newton = right ? newton_right : newton))
        push!(files, "$name.dis" => disfile(; nlay = IF_NLAY, nrow = 1, ncol, delr = IF_DELR, delc = IF_DELC, top = IF_TOPS[1], botm = IF_TOPS[2:end], xorigin))
        push!(files, "$name.ic" => icfile(right ? strt_right : -40.0))
        push!(files, "$name.npf" => npffile(; icelltype = 1, k = 10.0, extra_options = npfopts, extra_griddata = npfgrid))
        push!(files, "$name.chd" => listfile(chdrecords(chds)))
        push!(files, "$name.oc" => ocfile(name))
    end
    opts = String["SAVE_FLOWS"]
    exg_newton && push!(opts, "NEWTON")
    rows = ["$l  1  $IF_NLEFT  $l  1  1  1  $(fmt(IF_DELR / 2))  $(fmt(IF_DELR / 2))  $(fmt(IF_DELC))  0.0  $(fmt(IF_DELR))" for l in 1:IF_NLAY]
    push!(files, "$case.gwfgwf" => exgfile(rows; options = opts))
    push!(files, "$case.tdis" => tdis(sto ? [(1.0, 1, 1.0), (10.0, 4, 1.2)] : [(1.0, 1, 1.0), (1.0, 1, 1.0)]))
    ims = newton ? imsfile(; options = ["PRINT_OPTION  SUMMARY", "COMPLEXITY  COMPLEX"], nonlinear = ["OUTER_DVCLOSE  1.0e-9"], linear = ["INNER_DVCLOSE  1.0e-9"]) :
        imsfile(;
            options = ["PRINT_OPTION  SUMMARY"], nonlinear = ["OUTER_DVCLOSE  1.0e-9", "OUTER_MAXIMUM  100", "UNDER_RELAXATION  NONE"],
            linear = ["INNER_MAXIMUM  300", "INNER_DVCLOSE  1.0e-9", "INNER_RCLOSE  1.0e-3", "LINEAR_ACCELERATION  CG", "SCALING_METHOD  NONE", "REORDERING_METHOD  NONE", "RELAXATION_FACTOR  0.97"],
        )
    push!(files, "$case.ims" => ims)
    names = ["refmodel", "leftmodel", "rightmodel"]
    src = rewet ? "test_gwf_ifmod_rewet.py" : case == "par_newton" ? "test_par_gwf_newton.py (serial, classical exchange with NEWTON)" : "test_gwf_ifmod_newton.py"
    head = isempty(comment) ? "MF6 autotest $src (T6.15)." : comment
    push!(files, "mfsim.nam" => mfsim(head, "$case.tdis", [("$n.nam", n) for n in names], [("$case.gwfgwf", "leftmodel", "rightmodel")], [(1, [("$case.ims", names)])]))
    return write_case(case, files)
end

# --- ifmod_mult_exg (test_gwf_ifmod_mult_exg.py)

function mult_exg_case()
    case = "ifmod_mult_exg"
    files = Pair{String, String}[]
    nrow, ncol, delr, rft = 6, 8, 10.0, 4
    idomain = ones(Int, nrow, ncol)
    idomain[2:5, 3:6] .= 0
    push!(files, "parent.nam" => namfile("parent", [("DIS6", "parent.dis", "dis"), ("IC6", "parent.ic", "ic"), ("NPF6", "parent.npf", "npf"), ("CHD6", "parent.chd", "chd_0"), ("OC6", "parent.oc", "oc")]))
    push!(files, "parent.dis" => disfile(; nlay = 1, nrow, ncol, delr, delc = 10.0, top = 0.0, botm = [-5.0], idomain))
    push!(files, "parent.ic" => icfile(135.0))
    push!(files, "parent.npf" => npffile(; icelltype = 0, k = 10.0))
    push!(files, "parent.chd" => listfile(Dict(1 => [["1  $r  1  120.0" for r in 1:nrow]; ["1  $r  $ncol  190.0" for r in 1:nrow]])))
    push!(files, "parent.oc" => ocfile("parent"))
    nc = rft * 4
    push!(files, "child.nam" => namfile("child", [("DIS6", "child.dis", "dis"), ("IC6", "child.ic", "ic"), ("NPF6", "child.npf", "npf"), ("OC6", "child.oc", "oc")]))
    push!(files, "child.dis" => disfile(; nlay = 1, nrow = nc, ncol = nc, delr = delr / rft, delc = 10.0 / rft, top = 0.0, botm = [-5.0], xorigin = 2 * delr, yorigin = 10.0))
    push!(files, "child.ic" => icfile(135.0))
    push!(files, "child.npf" => npffile(; icelltype = 0, k = 10.0))
    push!(files, "child.oc" => ocfile("child"))
    # Lgr.get_exchange_data: per parent cell next to the hole (row-major), its child
    # neighbours: (parent cell, child cell, ihc 1, cl1 5, cl2 1.25, hwva 2.5, angldegx, cdist).
    rows = Tuple{Int, String}[]
    for pr in 1:nrow, pc in 1:ncol
        idomain[pr, pc] == 1 || continue
        for (dr, dc, ang) in ((1, 0, 270.0), (-1, 0, 90.0), (0, 1, 0.0), (0, -1, 180.0))
            qr, qc = pr + dr, pc + dc
            (1 <= qr <= nrow && 1 <= qc <= ncol && idomain[qr, qc] == 0) || continue
            for i in 1:rft
                cr = dr == 1 ? 1 : dr == -1 ? nc : (qr - 2) * rft + i
                cc = dc == 1 ? 1 : dc == -1 ? nc : (qc - 3) * rft + i
                push!(rows, (pr, "1  $pr  $pc  1  $cr  $cc  1  5.0  1.25  2.5  $(fmt(ang))  6.25"))
            end
        end
    end
    north = [r for (pr, r) in rows if pr <= 3]
    south = [r for (pr, r) in rows if pr > 3]
    push!(files, "north_xt3d.gwfgwf" => exgfile(north; options = ["XT3D", "PRINT_FLOWS", "SAVE_FLOWS"]))
    push!(files, "south_noxt3d.gwfgwf" => exgfile(south; options = ["PRINT_FLOWS", "SAVE_FLOWS"]))
    push!(files, "$case.tdis" => tdis([(1.0, 1, 1.0)]))
    push!(
        files, "$case.ims" => imsfile(;
            options = ["PRINT_OPTION  SUMMARY"], nonlinear = ["OUTER_DVCLOSE  1.0e-11", "OUTER_MAXIMUM  100", "UNDER_RELAXATION  DBD"],
            linear = ["INNER_MAXIMUM  300", "INNER_DVCLOSE  1.0e-11", "INNER_RCLOSE  1.0e-3", "LINEAR_ACCELERATION  BICGSTAB", "RELAXATION_FACTOR  0.97"],
        ),
    )
    push!(files, "mfsim.nam" => mfsim("MF6 autotest test_gwf_ifmod_mult_exg.py (T6.15).", "$case.tdis", [("parent.nam", "parent"), ("child.nam", "child")], [("north_xt3d.gwfgwf", "parent", "child"), ("south_noxt3d.gwfgwf", "parent", "child")], [(1, [("$case.ims", ["parent", "child"])])]))
    return write_case(case, files)
end

# --- disu_noverts (test_par_gwf_disu_noverts.py, serial)

# flopy's get_disu_kwargs for a 1 × 1 × 5 DIS grid (delr = delc = 100, top 0, bottom −100):
# IAC, JA, IHC, CL12, HWVA, ANGLDEGX, and with `vertices` the VERTICES and CELL2D blocks.
function disu_noverts_file(vertices::Bool; xorigin = 0.0)
    ncol, d = 5, 100.0
    io = IOBuffer()
    println(io, "BEGIN options\n  LENGTH_UNITS  meters")
    xorigin != 0.0 && println(io, "  XORIGIN  $(fmt(xorigin))")
    println(io, "END options\n")
    println(io, "BEGIN dimensions\n  NODES  $ncol\n  NJA  $(ncol + 2 * (ncol - 1))")
    vertices && println(io, "  NVERT  $(2 * (ncol + 1))")
    println(io, "END dimensions\n")
    println(io, "BEGIN griddata")
    print(io, arr("top", 0.0), arr("bot", -100.0), arr("area", d * d))
    println(io, "END griddata\n")
    iac, ja, ihc, cl12, hwva, ang = Int[], Int[], Int[], Float64[], Float64[], Float64[]
    for n in 1:ncol
        nb = [m for m in (n - 1, n + 1) if 1 <= m <= ncol]
        push!(iac, 1 + length(nb))
        append!(ja, [n; nb])
        append!(ihc, [1; fill(1, length(nb))])
        append!(cl12, [0.0; fill(d / 2, length(nb))])
        append!(hwva, [d * d; fill(d, length(nb))])
        append!(ang, [0.0; [m < n ? 180.0 : 0.0 for m in nb]])
    end
    println(io, "BEGIN connectiondata")
    for (name, v) in (("iac", iac), ("ja", ja), ("ihc", ihc), ("cl12", cl12), ("hwva", hwva), ("angldegx", ang))
        println(io, "  $name\n    INTERNAL  FACTOR  ", eltype(v) <: Integer ? "1" : "1.0", "\n      ", join(eltype(v) <: Integer ? string.(v) : fmt.(v), "  "))
    end
    println(io, "END connectiondata")
    if vertices
        println(io, "\nBEGIN vertices")
        iv = 0
        for y in (d, 0.0), c in 0:ncol
            iv += 1
            println(io, "  $iv  $(fmt(c * d))  $(fmt(y))")
        end
        println(io, "END vertices\n\nBEGIN cell2d")
        for n in 1:ncol
            println(io, "  $n  $(fmt((n - 0.5) * d))  $(fmt(d / 2))  4  $n  $(n + 1)  $(ncol + 2 + n)  $(ncol + 1 + n)")
        end
        println(io, "END cell2d")
    end
    return String(take!(io))
end

function disu_noverts_case(case, vleft, vright; xt3d = false)
    files = Pair{String, String}[]
    for (name, v, xo, node, h) in (("leftmodel", vleft, 0.0, 1, 1.0), ("rightmodel", vright, 500.0, 5, 10.0))
        push!(files, "$name.nam" => namfile(name, [("DISU6", "$name.disu", "disu"), ("IC6", "$name.ic", "ic"), ("NPF6", "$name.npf", "npf"), ("CHD6", "$name.chd", "chd_0"), ("OC6", "$name.oc", "oc")]))
        push!(files, "$name.disu" => disu_noverts_file(v; xorigin = xo))
        push!(files, "$name.ic" => icfile(0.0))
        push!(files, "$name.npf" => "BEGIN options\n  SAVE_FLOWS\nEND options\n\nBEGIN griddata\n" * arr("icelltype", 0) * arr("k", 1.0) * "END griddata\n")
        push!(files, "$name.chd" => listfile(Dict(1 => ["$node  $(fmt(h))"])))
        push!(files, "$name.oc" => ocfile(name))
    end
    push!(files, "$case.gwfgwf" => exgfile(["5  1  1  50.0  50.0  100.0  0.0  100.0"]; options = xt3d ? ["PRINT_INPUT", "SAVE_FLOWS", "XT3D"] : ["PRINT_INPUT", "SAVE_FLOWS"]))
    push!(files, "$case.tdis" => tdis([(1.0, 1, 1.0)]))
    push!(
        files, "$case.ims" => imsfile(;
            options = ["PRINT_OPTION  ALL"], nonlinear = ["OUTER_DVCLOSE  1.0e-8", "OUTER_MAXIMUM  100"],
            linear = ["INNER_MAXIMUM  300", "INNER_DVCLOSE  1.0e-8", "INNER_RCLOSE  1.0e-3", "LINEAR_ACCELERATION  BICGSTAB", "RELAXATION_FACTOR  0.97"],
        ),
    )
    push!(files, "mfsim.nam" => mfsim("MF6 autotest test_par_gwf_disu_noverts.py run serially (T6.15).", "$case.tdis", [("leftmodel.nam", "leftmodel"), ("rightmodel.nam", "rightmodel")], [("$case.gwfgwf", "leftmodel", "rightmodel")], [(1, [("$case.ims", ["leftmodel", "rightmodel"])])]))
    return write_case(case, files)
end

# --- rewet_exchange: rewetting across the exchange (exg-gwfgwf.f90 `rewet`)

# T6.19 (`rewet_exchange_mixed`): `options` per model (NPF options besides SAVE_FLOWS),
# `icelltype` per model, and the exchange's `exg_options`.
const _REWET = ["REWET  WETFCT  1.0  IWETIT  1  IHDWET  0"]
function rewet_exchange_case(
        case = "rewet_exchange"; options = (left = _REWET, right = _REWET), icelltype = (left = 1, right = 1), exg_options = String[],
        comment = "Rewetting across a GWF-GWF exchange (T6.15).",
    )
    files = Pair{String, String}[]
    for (name, ncol, xo, strt, bnd) in (("left", 10, 0.0, 5.0, ("CHD6", "chd", Dict(1 => ["1  1  1  8.0"]))), ("right", 5, 1000.0, -1.0, ("GHB6", "ghb", Dict(1 => ["1  1  5  3.0  50.0"]))))
        ftype, ext, recs = bnd
        push!(files, "$name.nam" => namfile(name, [("DIS6", "$name.dis", "dis"), ("IC6", "$name.ic", "ic"), ("NPF6", "$name.npf", "npf"), (ftype, "$name.$ext", "$(ext)_0"), ("OC6", "$name.oc", "oc")]))
        push!(files, "$name.dis" => disfile(; nlay = 1, nrow = 1, ncol, delr = 100.0, delc = 100.0, top = 10.0, botm = [0.0], xorigin = xo))
        push!(files, "$name.ic" => icfile(strt))
        push!(files, "$name.npf" => npffile(; icelltype = icelltype[Symbol(name)], k = 5.0, extra_options = options[Symbol(name)], extra_griddata = arr("wetdry", 0.1)))
        push!(files, "$name.$ext" => listfile(recs))
        push!(files, "$name.oc" => ocfile(name))
    end
    push!(files, "$case.gwfgwf" => exgfile(["1  1  10  1  1  1  1  50.0  50.0  100.0  0.0  100.0"]; options = ["SAVE_FLOWS"; exg_options]))
    push!(files, "$case.tdis" => tdis([(1.0, 1, 1.0)]))
    push!(
        files, "$case.ims" => imsfile(;
            options = ["PRINT_OPTION  SUMMARY"], nonlinear = ["OUTER_DVCLOSE  1.0e-9", "OUTER_MAXIMUM  200", "UNDER_RELAXATION  NONE"],
            linear = ["INNER_MAXIMUM  300", "INNER_DVCLOSE  1.0e-10", "INNER_RCLOSE  1.0e-8", "LINEAR_ACCELERATION  CG"],
        ),
    )
    push!(files, "mfsim.nam" => mfsim(comment, "$case.tdis", [("left.nam", "left"), ("right.nam", "right")], [("$case.gwfgwf", "left", "right")], [(1, [("$case.ims", ["left", "right"])])]))
    return write_case(case, files)
end

# --- vertical_exchange (T6.19): two convertible models stacked, joined by vertical exchange
# connections (exg-gwfgwf.f90 `condcalc` → `vcond` with the exchange's VARIABLECV and
# DEWATERED; no PERCHED on the exchange).

function vertical_case(case; upper_options, lower_options = String[], exg_options, comment)
    files = Pair{String, String}[]
    ncol = 6
    # The upper model: recharge on layer 1, which is perched over layer 2 (heads below its
    # top, fed by a CHD in its first cell); the lower model drained by a CHD (layer 1
    # partly saturated under the exchange).
    for (name, top, botm, k, pk) in (
            ("upper", 20.0, [10.0, 0.0], 50.0, [("CHD6", "upper.chd", "chd_0"), ("RCH6", "upper.rch", "rch_0")]),
            ("lower", 0.0, [-10.0, -20.0], 5.0, [("CHD6", "lower.chd", "chd_0")]),
        )
        pkgs = [("DIS6", "$name.dis", "dis"), ("IC6", "$name.ic", "ic"), ("NPF6", "$name.npf", "npf"), pk..., ("OC6", "$name.oc", "oc")]
        push!(files, "$name.nam" => namfile(name, pkgs))
        push!(files, "$name.dis" => disfile(; nlay = 2, nrow = 1, ncol, delr = 100.0, delc = 100.0, top, botm))
        push!(files, "$name.ic" => icfile(name == "upper" ? 12.0 : -2.0))
        opts = name == "upper" ? upper_options : lower_options
        push!(files, "$name.npf" => npffile(; icelltype = 1, k, extra_options = opts, extra_griddata = arr("k33", 0.001)))
        push!(files, "$name.oc" => ocfile(name))
    end
    push!(files, "upper.rch" => listfile(Dict(1 => ["1  1  $c  $(c <= 3 ? "4.0e-4" : "1.0e-4")" for c in 1:ncol])))
    push!(files, "upper.chd" => listfile(Dict(1 => ["2  1  1  8.0"])))
    push!(files, "lower.chd" => listfile(Dict(1 => ["2  1  $ncol  -6.0"])))
    rows = ["2  1  $c  1  1  $c  0  5.0  5.0  10000.0  0.0  10.0" for c in 1:ncol]
    push!(files, "$case.gwfgwf" => exgfile(rows; options = ["SAVE_FLOWS"; exg_options]))
    push!(files, "$case.tdis" => tdis([(1.0, 1, 1.0)]))
    push!(
        files, "$case.ims" => imsfile(;
            options = ["PRINT_OPTION  SUMMARY"], nonlinear = ["OUTER_DVCLOSE  1.0e-9", "OUTER_MAXIMUM  200", "UNDER_RELAXATION  NONE"],
            linear = ["INNER_MAXIMUM  300", "INNER_DVCLOSE  1.0e-10", "INNER_RCLOSE  1.0e-8", "LINEAR_ACCELERATION  BICGSTAB"],
        ),
    )
    push!(files, "mfsim.nam" => mfsim(comment, "$case.tdis", [("upper.nam", "upper"), ("lower.nam", "lower")], [("$case.gwfgwf", "upper", "lower")], [(1, [("$case.ims", ["upper", "lower"])])]))
    return write_case(case, files)
end

# --- two_solutions

function two_solutions_case(case; mxiter)
    files = Pair{String, String}[]
    sto(iconvert) = "BEGIN options\n  SAVE_FLOWS\nEND options\n\nBEGIN griddata\n" * arr("iconvert", iconvert) * arr("ss", 1.0e-5) * arr("sy", 0.15) *
        "END griddata\n\nBEGIN period  1\n  STEADY-STATE\nEND period  1\n\nBEGIN period  2\n  TRANSIENT\nEND period  2\n"
    # Solution 1: a confined left–right pair (2 layers, 4 × 5 each), exchange along x.
    for (name, xo, col, h) in (("left", 0.0, 1, 10.0), ("right", 500.0, 5, 2.0))
        push!(files, "$name.nam" => namfile(name, [("DIS6", "$name.dis", "dis"), ("IC6", "$name.ic", "ic"), ("NPF6", "$name.npf", "npf"), ("STO6", "$name.sto", "sto"), ("CHD6", "$name.chd", "chd_0"), ("WEL6", "$name.wel", "wel_0"), ("OC6", "$name.oc", "oc")]))
        push!(files, "$name.dis" => disfile(; nlay = 2, nrow = 4, ncol = 5, delr = 100.0, delc = 100.0, top = 0.0, botm = [-20.0, -50.0], xorigin = xo))
        push!(files, "$name.ic" => icfile(5.0))
        push!(files, "$name.npf" => npffile(; icelltype = 0, k = name == "left" ? 5.0 : 12.0))
        push!(files, "$name.sto" => sto(0))
        push!(files, "$name.chd" => listfile(Dict(1 => ["1  $r  $col  $(fmt(h))" for r in 1:4])))
        push!(files, "$name.wel" => listfile(Dict(2 => ["2  2  3  $(name == "left" ? "-300.0" : "-150.0")"])))
        push!(files, "$name.oc" => ocfile(name))
    end
    rows = ["$l  $r  5  $l  $r  1  1  50.0  50.0  100.0  0.0  100.0" for l in 1:2 for r in 1:4]
    push!(files, "pair.gwfgwf" => exgfile(rows; options = ["SAVE_FLOWS", "PRINT_FLOWS"]))
    # Solution 2: a convertible NEWTON model (3 × 6 × 6), drained by a well and a GHB.
    name = "conv"
    push!(files, "$name.nam" => namfile(name, [("DIS6", "$name.dis", "dis"), ("IC6", "$name.ic", "ic"), ("NPF6", "$name.npf", "npf"), ("STO6", "$name.sto", "sto"), ("GHB6", "$name.ghb", "ghb_0"), ("RCH6", "$name.rch", "rch_0"), ("WEL6", "$name.wel", "wel_0"), ("OC6", "$name.oc", "oc")]; newton = true))
    push!(files, "$name.dis" => disfile(; nlay = 3, nrow = 6, ncol = 6, delr = 50.0, delc = 50.0, top = 30.0, botm = [20.0, 10.0, 0.0]))
    push!(files, "$name.ic" => icfile(25.0))
    push!(files, "$name.npf" => npffile(; icelltype = 1, k = 4.0))
    push!(files, "$name.sto" => sto(1))
    push!(files, "$name.ghb" => listfile(Dict(1 => ["$l  $r  6  18.0  50.0" for l in 2:3 for r in 1:6])))
    push!(files, "$name.rch" => listfile(Dict(1 => ["1  $r  $c  0.002" for r in 1:6 for c in 1:3])))
    push!(files, "$name.wel" => listfile(Dict(2 => ["2  3  2  -60.0"])))
    push!(files, "$name.oc" => ocfile(name))
    push!(files, "$case.tdis" => tdis([(1.0, 1, 1.0), (30.0, 3, 1.5)]))
    push!(
        files, "pair.ims" => imsfile(;
            options = ["PRINT_OPTION  SUMMARY"], nonlinear = ["OUTER_DVCLOSE  1.0e-9", "OUTER_MAXIMUM  50"],
            linear = ["INNER_MAXIMUM  200", "INNER_DVCLOSE  1.0e-10", "INNER_RCLOSE  1.0e-6", "LINEAR_ACCELERATION  CG"],
        ),
    )
    push!(
        files, "conv.ims" => imsfile(;
            options = ["PRINT_OPTION  SUMMARY", "COMPLEXITY  MODERATE"], nonlinear = ["OUTER_DVCLOSE  1.0e-9", "OUTER_MAXIMUM  200", "UNDER_RELAXATION  DBD"],
            linear = ["INNER_MAXIMUM  300", "INNER_DVCLOSE  1.0e-10", "INNER_RCLOSE  1.0e-9", "LINEAR_ACCELERATION  BICGSTAB"],
        ),
    )
    comment = "Two IMS solutions in one solution group$(mxiter > 1 ? " with MXITER $mxiter" : "") (T6.15)."
    push!(files, "mfsim.nam" => mfsim(comment, "$case.tdis", [("left.nam", "left"), ("right.nam", "right"), ("conv.nam", "conv")], [("pair.gwfgwf", "left", "right")], [(mxiter, [("pair.ims", ["left", "right"]), ("conv.ims", ["conv"])])]))
    return write_case(case, files)
end

# --- exchange_keephead (T6.21)

# The steady heads of period 1 (mf6 6.8.2, 12 digits) as starting heads: period 1 converges in
# one outer iteration, so OUTER_MAXIMUM can be set for period 2.
const KH_STRT = (
    left = [8.0, 8.04911784804, 8.09793956899, 8.14647044467, 8.19471560194, 8.24268001893, 8.29036853106, 8.33778583663, 8.38493650228, 8.43182496803],
    right = [8.54074908403, 8.64142761273, 8.68705863111, 8.73245120352, 8.77760902946, 8.82253571373, 8.8672347698, 8.91170962302, 8.9559636137, 9.0],
)

function exchange_keephead_case(case = "exchange_keephead")
    files = Pair{String, String}[]
    for (name, newton) in (("left", true), ("right", false))
        pk = [("DIS6", "$name.dis", "dis"), ("IC6", "$name.ic", "ic"), ("NPF6", "$name.npf", "npf"), ("STO6", "$name.sto", "sto"), ("CHD6", "$name.chd", "chd_0"), ("DRN6", "$name.drn", "drn_0"), ("OC6", "$name.oc", "oc")]
        push!(files, "$name.nam" => namfile(name, pk; newton))
        # The right model's first cell (next to the exchange) is the only one with its bottom
        # at 6 m: it dries in the failed 2000-day try.
        bot = name == "right" ? [6.0; zeros(9)] : zeros(10)
        dis = disfile(; nlay = 1, nrow = 1, ncol = 10, delr = 100.0, delc = 100.0, top = 10.0, botm = [0.0], xorigin = name == "right" ? 1000.0 : 0.0)
        push!(files, "$name.dis" => replace(dis, "  botm  LAYERED\n    CONSTANT  0.0\n" => arr("botm", bot)))
        push!(files, "$name.ic" => icfile(getproperty(KH_STRT, Symbol(name))))
        push!(files, "$name.npf" => npffile(; icelltype = 1, k = 500.0))
        push!(
            files, "$name.sto" => "BEGIN options\n  SAVE_FLOWS\nEND options\n\nBEGIN griddata\n" * arr("iconvert", 1) * arr("ss", 1.0e-5) * arr("sy", 0.1) *
                "END griddata\n\nBEGIN period  1\n  STEADY-STATE\nEND period  1\n\nBEGIN period  2\n  TRANSIENT\nEND period  2\n",
        )
        # Left: CHD 8 at column 1, raised to 8.8 in period 3 (its heads then rise above the
        # kept head of the right model's first cell: that cell is upstream in `gwf_gwf_fn` in
        # period 2, the left one in period 3); a drain at column 9, weaker in period 3.
        # Right: CHD 9 at column 10, lowered to 8 in period 2; a drain at column 2 from period 2.
        chd = name == "left" ? Dict(1 => ["1  1  1  8.0"], 3 => ["1  1  1  8.8"]) : Dict(1 => ["1  1  10  9.0"], 2 => ["1  1  10  8.0"])
        drn = name == "left" ? Dict(2 => ["1  1  9  2.0  200.0"], 3 => ["1  1  9  2.0  10.0"]) : Dict(2 => ["1  1  2  2.0  300.0"])
        push!(files, "$name.chd" => listfile(chd))
        push!(files, "$name.drn" => listfile(drn))
        push!(files, "$name.oc" => ocfile(name))
    end
    push!(files, "$case.gwfgwf" => exgfile(["1  1  10  1  1  1  1  50.0  50.0  100.0  0.0  100.0"]; options = ["SAVE_FLOWS", "NEWTON"]))
    td = tdis([(1.0, 1, 1.0), (2200.0, 1, 1.0), (200.0, 10, 1.0)])
    push!(files, "$case.tdis" => replace(td, "TIME_UNITS  days\n" => "TIME_UNITS  days\n  ATS6  FILEIN  $case.ats\n"))
    # Period 2: the 2000-day try fails (OUTER_MAXIMUM 6), the right model's first cell dried in
    # it and cannot rewet (no REWET); the retry of 20 days and the later steps converge.
    push!(files, "$case.ats" => "BEGIN dimensions\n  MAXATS  1\nEND dimensions\n\nBEGIN perioddata\n  2  2000.0  1.0e-3  2200.0  1.0  100.0\nEND perioddata\n")
    push!(
        files, "$case.ims" => imsfile(;
            options = ["PRINT_OPTION  SUMMARY", "COMPLEXITY  SIMPLE"], nonlinear = ["OUTER_DVCLOSE  5.0e-6", "OUTER_MAXIMUM  6"],
            linear = ["INNER_DVCLOSE  1.0e-8", "INNER_RCLOSE  1.0e-6", "LINEAR_ACCELERATION  BICGSTAB"],
        ),
    )
    comment = "A NEWTON model and a model without NEWTON, exchange NEWTON, ATS6: a cell next to the exchange dries in a failed try and keeps its head (T6.21)."
    push!(files, "mfsim.nam" => mfsim(comment, "$case.tdis", [("left.nam", "left"), ("right.nam", "right")], [("$case.gwfgwf", "left", "right")], [(1, [("$case.ims", ["left", "right"])])]))
    return write_case(case, files)
end

# --- ptc_zero_first, ptc_zero_last

function ptc_zero_case(case; zero_first::Bool)
    files = Pair{String, String}[]
    for (name, n, k, strt) in (("flat", 3, 1.0, 0.0), ("drain", 5, 0.01, 5.0))
        pk = [("DIS6", "$name.dis", "dis"), ("IC6", "$name.ic", "ic"), ("NPF6", "$name.npf", "npf"), ("CHD6", "$name.chd", "chd_0")]
        name == "drain" && push!(pk, ("WEL6", "$name.wel", "wel_0"))
        push!(pk, ("OC6", "$name.oc", "oc"))
        push!(files, "$name.nam" => namfile(name, pk; newton = true))
        push!(files, "$name.dis" => disfile(; nlay = 1, nrow = n, ncol = n, delr = 100.0, delc = 100.0, top = 10.0, botm = [-10.0], xorigin = name == "flat" ? 0.0 : 1000.0))
        push!(files, "$name.ic" => icfile(strt))
        push!(files, "$name.npf" => npffile(; icelltype = 1, k))
        push!(files, "$name.chd" => listfile(Dict(1 => name == "flat" ? ["1  1  1  0.0"] : ["1  $r  1  5.0" for r in 1:n])))
        name == "drain" && push!(files, "$name.wel" => listfile(Dict(1 => ["1  3  4  -1.0"])))
        push!(files, "$name.oc" => ocfile(name))
    end
    push!(files, "$case.tdis" => tdis([(1.0, 1, 1.0)]))
    push!(
        files, "$case.ims" => imsfile(;
            options = ["PRINT_OPTION  SUMMARY"], nonlinear = ["OUTER_DVCLOSE  1.0e-9", "OUTER_MAXIMUM  200", "UNDER_RELAXATION  NONE"],
            linear = ["INNER_MAXIMUM  300", "INNER_DVCLOSE  1.0e-10", "INNER_RCLOSE  1.0e-10", "LINEAR_ACCELERATION  BICGSTAB"],
        ),
    )
    order = zero_first ? ["flat", "drain"] : ["drain", "flat"]
    comment = "Two NEWTON models without an exchange, $(order[1]) first: the PTC zero-residual fallback per model (T6.20)."
    push!(files, "mfsim.nam" => mfsim(comment, "$case.tdis", [("$o.nam", o) for o in order], Tuple{String, String, String}[], [(1, [("$case.ims", order)])]))
    return write_case(case, files)
end

ifmod_case("ifmod_newton"; newton = true, rewet = false, exg_newton = false)
ifmod_case("par_newton"; newton = true, rewet = false, exg_newton = true)
ifmod_case("ifmod_rewet"; newton = false, rewet = true, exg_newton = false)
ifmod_case("ifmod_rewet_h"; newton = false, rewet = true, exg_newton = false, wetdry = 0.5, ihdwet = 0)
mult_exg_case()
rewet_exchange_case()
for (case, vl, vr) in (("disu_noverts_no", false, false), ("disu_noverts_left", true, false), ("disu_noverts_right", false, true), ("disu_noverts_all", true, true))
    disu_noverts_case(case, vl, vr)
end
disu_noverts_case("disu_xt3d_all", true, true; xt3d = true)
two_solutions_case("two_solutions"; mxiter = 1)
two_solutions_case("two_solutions_mxiter"; mxiter = 2)
# T6.19: models of one solution with different options.
ifmod_case(
    "ifmod_newton_mixed"; newton = true, rewet = false, exg_newton = false, newton_right = false, strt_right = 70.0,
    comment = "test_gwf_ifmod_newton.py with a right model without NEWTON (T6.19).",
)
ifmod_case(
    "par_newton_mixed"; newton = true, rewet = false, exg_newton = true, newton_right = false, strt_right = 70.0,
    comment = "test_par_gwf_newton.py (serial, exchange NEWTON) with a right model without NEWTON (T6.19).",
)
rewet_exchange_case(
    "rewet_exchange_mixed"; options = (left = ["ALTERNATIVE_CELL_AVERAGING  LOGARITHMIC", "THICKSTRT", "REWET  WETFCT  1.0  IWETIT  3  IHDWET  0"], right = ["REWET  WETFCT  0.5  IWETIT  1  IHDWET  1"]),
    icelltype = (left = [-1, -1, 1, 1, 1, 1, 1, 1, 1, 1], right = 1), exg_options = ["CELL_AVERAGING  AMT-LMK"],
    comment = "rewet_exchange with other cell averaging, THICKSTRT and REWET parameters per model and on the exchange (T6.19).",
)
ifmod_case(
    "ifmod_newton_mixed_sto"; newton = true, rewet = false, exg_newton = true, newton_right = false, strt_right = 70.0, sto = true,
    comment = "par_newton_mixed with STO6 (a transient period; SS_CONFINED_ONLY in the right model) (T6.19).",
)
vertical_case(
    "vertical_exchange"; upper_options = ["PERCHED"], exg_options = ["VARIABLECV  DEWATERED"],
    comment = "Stacked models: PERCHED in the upper one, VARIABLECV DEWATERED on the exchange only (T6.19).",
)
vertical_case(
    "vertical_exchange_cv"; upper_options = ["VARIABLECV", "PERCHED"], lower_options = ["VARIABLECV  DEWATERED"], exg_options = ["VARIABLECV"],
    comment = "Stacked models: VARIABLECV and PERCHED per model, VARIABLECV on the exchange (T6.19).",
)
# T6.20: the PTC zero-residual fallback per NEWTON model, in model order.
ptc_zero_case("ptc_zero_first"; zero_first = true)
ptc_zero_case("ptc_zero_last"; zero_first = false)
# T6.21: the exchange Newton term next to a cell kept at its head by a failed ATS try.
exchange_keephead_case()
