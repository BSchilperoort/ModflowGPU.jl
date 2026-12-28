# The models with BUY6 of T9.14 (unit/buy_test.jl, unit/builder_test.jl, gpu/kernel_hygiene_workload.jl).

const _BY_NC, _BY_NL = 12, 6

"""
The files of a vertical section of 12 columns and 6 layers of 2 m with the bottom at `z0`, a flow model `flow` and the transport models `salt` and `other`:
fresh water from the left (CHD6), salt water in GHB6 on the right, a gaining and a losing river, drains, and a well. `cells`: `:confined`, `:convertible` or
`:newton`; `buy`, `npf`: more OPTIONS; `barrier`: HFB6; `aux`: the auxiliary variables of GHB6 and RIV6 after the two concentrations; `mxiter`; `ats`; `nper`: the number of periods; `uneven`: how unequal the columns are, so that
`cl1` and `cl2` differ; `cuts`: the columns after which
the model is cut into models with exchanges (`flow1`, `salt1`, ...); `closed`: no boundary and no storage (`:well`: only the well, which nothing balances).
"""
function _by_files(;
        z0 = 0.0, cells = :confined, buy = "", npf = "", barrier = false, aux = " DENSITY ELEVATION", mxiter = 1, ats = false, cuts = Int[], exchange = "", ims = "", fresh = 10.5, nper = 3, uneven = 1.0, closed = false,
    )
    width(j) = 10.0 + uneven * (-2.0, 4.0, 0.0)[mod1(j, 3)]
    nl, parts = _BY_NL, [a:b for (a, b) in zip([1; cuts .+ 1], [cuts; _BY_NC])]
    names(x) = length(parts) == 1 ? [x] : ["$x$i" for i in eachindex(parts)]
    flow, salt, other = names("flow"), names("salt"), names("other")
    none, period = "BEGIN options\nEND options\n", (p, rows) -> _rt_block("period $p", rows)
    options(lines...) = _rt_block("options", ["  $l" for l in lines if !isempty(l)])
    solver = "BEGIN nonlinear\n  OUTER_DVCLOSE 1.0e-10\n  OUTER_MAXIMUM 500\n$(cells === :newton ? "" : ims)END nonlinear\nBEGIN linear\n  INNER_MAXIMUM 500\n  INNER_DVCLOSE 1.0e-11\n  INNER_RCLOSE 1.0e-10\n  LINEAR_ACCELERATION BICGSTAB\nEND linear\n"
    convertible = cells === :confined ? 0 : 1
    files = Dict{String, String}(
        "sim.tdis" => (ats ? options("ATS6 FILEIN sim.ats") : none) * _rt_block("dimensions", ["  NPER $nper"]) * _rt_block("perioddata", ["  1.0 1 1.0", "  400.0 4 1.3", "  600.0 4 1.0"][1:nper]),
        "sim.ats" => _rt_block("dimensions", ["  MAXATS 1"]) * _rt_block("perioddata", ["  2 150.0 1.0 200.0 2.0 5.0"]),
        "none.exg" => none, "flow.ims" => solver, "salt.ims" => solver, "other.ims" => solver,  # mf6 cannot read one IMS file for two solutions
    )
    # Two rows for the cut models: MF6 divides rounding by rounding for the specific discharge across a single row at an interface model (`qy` of 1e13).
    nrow = isempty(cuts) ? 1 : 2
    exchanges = String[]
    for (i, cols) in enumerate(parts)
        cell(j, k) = "$k 1 $(j - first(cols) + 1)"
        rows(f, columns, layers) = [f(j, k) for k in layers for j in columns if j in cols]
        # The records of a stress package in the three periods (none for the other models).
        extra(density, j, k) = (occursin("DENSITY", aux) ? " $density" : "") * (occursin("ELEVATION", aux) ? " $(z0 + 2 * (nl - k) + 0.4)" : "")
        packages = [
            ("chd", "salt other", [rows((j, k) -> "  $(cell(j, k)) $(z0 + fresh) 0.5 2.0", 1, 2:nl)]),
            ("ghb", "salt other$aux", [rows((j, k) -> "  $(cell(j, k)) $(z0 + 10.0) 8.0 $c 10.0$(extra(d, j, k))", _BY_NC, 2:nl) for (c, d) in ((35.0, 1026.0), (20.0, 1012.0))]),
            (
                "riv", "salt other$aux", [
                    rows((j, k) -> "  $(cell(j, k)) $(z0 + s) 0.6 $(z0 + b) 5.0 20.0$(extra(1004.0, j, k))", j:j, 2:2) for (j, s, b) in ((4, 10.3, 9.0), (5, 11.4, 10.9))
                ],
            ),
            ("drn", "salt depth mult", [rows((j, k) -> "  $(cell(j, k)) $(z0 + 9.9) 0.5 0.0 $(0.2 * (j - 6)) 1.5", 7:8, 2:2)]),
            ("wel", "salt other", [rows((j, k) -> "  $(cell(j, k)) $q $c 5.0", 10, 4:4) for (q, c) in ((-0.3, 0.0), (0.4, 50.0))]),
        ]
        list, sources = String[], String[]
        for (ext, names_, records) in (closed === :well ? packages[end:end] : closed ? empty(packages) : packages)
            records = ext == "riv" ? [reduce(vcat, records)] : records
            all(isempty, records) && continue
            push!(list, "  $(uppercase(ext))6 $(flow[i]).$ext $ext-1")
            push!(sources, ext)
            extras = ext == "drn" ? ("AUXMULTNAME mult", "AUXDEPTHNAME depth") : ("", "")
            files["$(flow[i]).$ext"] = options("AUXILIARY $names_", extras...) * _rt_block("dimensions", ["  MAXBOUND $(maximum(length, records))"]) * join(period(2p - 1, r) for (p, r) in enumerate(records) if 2p - 1 <= nper)
        end
        array(name, f) = "  $name LAYERED\n" * join("    INTERNAL\n" * "      $(join((f(j, k) for j in cols), " "))\n"^nrow for k in 1:nl)
        files["$(flow[i]).dis"] = none * _rt_block("dimensions", ["  NLAY $nl", "  NROW $nrow", "  NCOL $(length(cols))"]) *
            "BEGIN griddata\n  delr\n    INTERNAL\n      $(join((width(j) for j in cols), " "))\n  delc\n    CONSTANT 1.0\n  top\n    CONSTANT $(z0 + 2nl)\n  botm LAYERED\n" * join("    CONSTANT $(z0 + 2 * (nl - k))\n" for k in 1:nl) * "END griddata\n"
        barrier && push!(list, "  HFB6 flow.hfb")
        files["flow.hfb"] = none * _rt_block("dimensions", ["  MAXHFB 5"]) * period(1, ["  $k 1 8 $k 1 9 0.01" for k in 1:3]) * period(2, [["  $k 1 9 $k 1 8 0.02" for k in 2:5]; "  4 1 3 4 1 4 0.05"])
        files["$(flow[i]).nam"] = options("SAVE_FLOWS", cells === :newton ? "NEWTON" : "") * _rt_block(
            "packages", ["  $(uppercase(e))6 $(flow[i]).$e" for e in ("dis", "npf", "ic", "sto", "oc", "buy") if e != "sto" || closed === false] ∪ list,
        )
        files["$(flow[i]).npf"] = options("SAVE_SPECIFIC_DISCHARGE", "SAVE_SATURATION", npf) * "BEGIN griddata\n  icelltype\n    CONSTANT $convertible\n" *
            array("k", (j, k) -> 5 + (3j + 5k) % 7) * array("k33", (j, k) -> 0.5 + 0.1 * ((j + k) % 4)) * (nrow == 1 ? "" : array("k22", (j, k) -> 0.01)) * "END griddata\n"
        files["$(flow[i]).ic"] = "BEGIN griddata\n  strt\n    CONSTANT $(z0 + 10.2)\nEND griddata\n"
        files["$(flow[i]).sto"] = none * "BEGIN griddata\n  iconvert\n    CONSTANT $convertible\n  ss\n    CONSTANT 1.0e-4\n  sy\n    CONSTANT 0.15\nEND griddata\n" * period(1, ["  STEADY-STATE"]) * period(2, ["  TRANSIENT"])
        files["$(flow[i]).oc"] = options("HEAD FILEOUT $(flow[i]).hds", "BUDGET FILEOUT $(flow[i]).cbc") * period(1, ["  SAVE HEAD ALL", "  SAVE BUDGET ALL", "  PRINT BUDGET ALL"])
        files["$(flow[i]).buy"] = options("DENSEREF 998.0", "DENSITY FILEOUT $(flow[i]).density", split(buy, '\n')...) * _rt_block("dimensions", ["  NRHOSPECIES 2"]) *
            _rt_block("packagedata", ["  2 -0.4 5.0 $(other[i]) other", "  1 0.8 0.0 $(salt[i]) salt"])
        for (t, name, c0) in ((salt[i], "salt", (j, k) -> j > 8 ? 30.0 : 1.0 + k), (other[i], "other", (j, k) -> 5.0 + j))
            files["$t.nam"] = options("SAVE_FLOWS") * _rt_block("packages", ["  DIS6 $(flow[i]).dis"; ["  $(uppercase(e))6 $t.$e" for e in ("ic", "mst", "adv", "dsp", "ssm", "oc") if e != "ssm" || closed !== true]])
            files["$t.ic"] = "BEGIN griddata\n" * array("strt", c0) * "END griddata\n"
            files["$t.mst"] = none * "BEGIN griddata\n  porosity\n    CONSTANT 0.2\nEND griddata\n"
            files["$t.adv"] = options("SCHEME UPSTREAM")
            files["$t.dsp"] = options("XT3D_OFF") * "BEGIN griddata\n  diffc\n    CONSTANT 1.0e-3\n  alh\n    CONSTANT 2.0\n  ath1\n    CONSTANT 0.2\nEND griddata\n"
            files["$t.ssm"] = none * _rt_block("sources", ["  $s-1 AUX $name" for s in sources if s != "drn"])
            files["$t.oc"] = options("CONCENTRATION FILEOUT $t.ucn") * period(1, ["  SAVE CONCENTRATION ALL"])
            pushfirst!(exchanges, "  GWF6-GWT6 none.exg $(flow[i]) $t")  # before the GWT6-GWT6 exchanges, or mf6 does not converge
        end
        i == length(parts) && continue
        data = options("AUXILIARY ANGLDEGX CDIST", exchange) * _rt_block("dimensions", ["  NEXG $(nl * nrow)"]) * _rt_block("exchangedata", ["  $k $q $(length(cols)) $k $q 1 1 $(width(last(cols)) / 2) $(width(last(cols) + 1) / 2) 1.0 0.0 $((width(last(cols)) + width(last(cols) + 1)) / 2)" for k in 1:nl for q in 1:nrow])
        files["flow$i.gwfgwf"] = data
        push!(exchanges, "  GWF6-GWF6 flow$i.gwfgwf flow$i flow$(i + 1)")
        for t in (salt, other)
            files["$(t[i]).gwtgwt"] = replace(data, "AUXILIARY" => "DSP_XT3D_OFF\n  GWFMODELNAME1 flow$i\n  GWFMODELNAME2 flow$(i + 1)\n  AUXILIARY", exchange => "")
            push!(exchanges, "  GWT6-GWT6 $(t[i]).gwtgwt $(t[i]) $(t[i + 1])")
        end
    end
    files["mfsim.nam"] = none * "BEGIN timing\n  TDIS6 sim.tdis\nEND timing\n" *
        _rt_block("models", [["  GWF6 $f.nam $f" for f in flow]; ["  GWT6 $t.nam $t" for t in [salt; other]]]) * _rt_block("exchanges", exchanges) *
        _rt_block("solutiongroup 1", ["  MXITER $mxiter", "  IMS6 flow.ims $(join(flow, " "))", "  IMS6 salt.ims $(join(salt, " "))", "  IMS6 other.ims $(join(other, " "))"])
    return files
end
