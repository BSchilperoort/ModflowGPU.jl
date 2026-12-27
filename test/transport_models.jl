# A small GWF6 + GWT6 simulation with every package of the phase 9 cards (T9.1), as MF6
# input files: DIS 1×3×5 with one inactive cell; flow with CHD (AUX), WEL (TS6, AUX), RCHA;
# transport with FMI, MST and IST (sorption, decay), ADV, DSP, SSM (AUX, SPC6 list with
# TS6, SPC6 array), CNC, SRC, OC, OBS. `test/unit/transport_input_test.jl` edits it.
const _TRANSPORT_DIS = """
BEGIN options
  LENGTH_UNITS meters
END options
BEGIN dimensions
  NLAY 1
  NROW 3
  NCOL 5
END dimensions
BEGIN griddata
  delr
    CONSTANT 10.0
  delc
    CONSTANT 10.0
  top
    CONSTANT 10.0
  botm
    CONSTANT 0.0
  idomain
    INTERNAL
    1 1 1 1 0
    1 1 1 1 1
    1 1 1 1 1
END griddata
"""

const _TRANSPORT_IMS = """
BEGIN options
  PRINT_OPTION SUMMARY
END options
BEGIN nonlinear
  OUTER_DVCLOSE 1.0e-8
  OUTER_MAXIMUM 100
END nonlinear
BEGIN linear
  INNER_MAXIMUM 200
  INNER_DVCLOSE 1.0e-9
  INNER_RCLOSE 1.0e-9
  LINEAR_ACCELERATION BICGSTAB
END linear
"""

const TRANSPORT_SIM = Dict(
    "mfsim.nam" => """
        BEGIN options
        END options
        BEGIN timing
          TDIS6  sim.tdis
        END timing
        BEGIN models
          GWF6  flow.nam  flow
          GWT6  trans.nam  trans
        END models
        BEGIN exchanges
          GWF6-GWT6  sim.gwfgwt  flow  trans
        END exchanges
        BEGIN solutiongroup  1
          IMS6  flow.ims  flow
          IMS6  trans.ims  trans
        END solutiongroup  1
        """,
    "sim.gwfgwt" => "BEGIN options\nEND options\n",
    "sim.tdis" => """
        BEGIN options
          TIME_UNITS  days
        END options
        BEGIN dimensions
          NPER  3
        END dimensions
        BEGIN perioddata
          1.0  1  1.0
          5.0  5  1.0
          5.0  5  1.0
        END perioddata
        """,
    "flow.ims" => _TRANSPORT_IMS,
    "trans.ims" => _TRANSPORT_IMS,
    "flow.nam" => """
        BEGIN options
          SAVE_FLOWS
        END options
        BEGIN packages
          DIS6  flow.dis
          NPF6  flow.npf
          IC6  flow.ic
          CHD6  flow.chd  chd-1
          WEL6  flow.wel  wel-1
          RCH6  flow.rcha  rch-1
          OC6  flow.oc
        END packages
        """,
    "flow.dis" => _TRANSPORT_DIS,
    "flow.npf" => """
        BEGIN options
          SAVE_SPECIFIC_DISCHARGE
          SAVE_SATURATION
        END options
        BEGIN griddata
          icelltype
            CONSTANT 0
          k
            CONSTANT 5.0
        END griddata
        """,
    "flow.ic" => "BEGIN griddata\n  strt\n    CONSTANT 10.0\nEND griddata\n",
    "flow.oc" => """
        BEGIN options
          HEAD FILEOUT flow.hds
          BUDGET FILEOUT flow.cbc
        END options
        BEGIN period 1
          SAVE HEAD ALL
          SAVE BUDGET ALL
        END period
        """,
    "flow.chd" => """
        BEGIN options
          AUXILIARY CONCENTRATION other
        END options
        BEGIN dimensions
          MAXBOUND 2
        END dimensions
        BEGIN period 1
          1 1 1 11.0 35.0 1.0
          1 3 5 10.0 0.0 2.0
        END period
        """,
    "flow.wel" => """
        BEGIN dimensions
          MAXBOUND 2
        END dimensions
        BEGIN period 1
          1 2 2 1.0
          1 2 4 -0.5
        END period
        BEGIN period 2
          1 2 2 2.0
        END period
        """,
    "flow.rcha" => """
        BEGIN options
          READASARRAYS
        END options
        BEGIN period 1
          recharge
            CONSTANT 1.0e-3
        END period
        """,
    "trans.nam" => """
        BEGIN options
          PRINT_INPUT
          SAVE_FLOWS
        END options
        BEGIN packages
          DIS6  trans.dis
          IC6  trans.ic
          FMI6  trans.fmi
          MST6  trans.mst
          ADV6  trans.adv
          DSP6  trans.dsp
          SSM6  trans.ssm
          IST6  trans.ist
          SRC6  trans.src  src-1
          CNC6  trans.cnc
          OC6  trans.oc
          OBS6  trans.obs
        END packages
        """,
    "trans.dis" => _TRANSPORT_DIS,
    "trans.ic" => "BEGIN griddata\n  strt\n    CONSTANT 0.5\nEND griddata\n",
    "trans.fmi" => """
        BEGIN options
          SAVE_FLOWS
          FLOW_IMBALANCE_CORRECTION
        END options
        """,
    "trans.mst" => """
        BEGIN options
          SAVE_FLOWS
          FIRST_ORDER_DECAY
          SORPTION FREUNDLICH
          SORBATE FILEOUT trans.mst.sorbate
        END options
        BEGIN griddata
          porosity
            INTERNAL
            0.10 0.11 0.12 0.13 0.14
            0.15 0.16 0.17 0.18 0.19
            0.20 0.21 0.22 0.23 0.24
          decay
            CONSTANT 0.01
          decay_sorbed
            CONSTANT 0.02
          bulk_density
            CONSTANT 1.6
          distcoef
            CONSTANT 0.1
          sp2
            CONSTANT 0.7
        END griddata
        """,
    "trans.adv" => "BEGIN options\n  SCHEME TVD\n  ATS_PERCEL 0.5\nEND options\n",
    "trans.dsp" => """
        BEGIN options
          XT3D_OFF
        END options
        BEGIN griddata
          diffc
            CONSTANT 1.0e-4
          alh
            CONSTANT 1.0
          ath1
            CONSTANT 0.1
        END griddata
        """,
    "trans.ssm" => """
        BEGIN options
          PRINT_FLOWS
          SAVE_FLOWS
        END options
        BEGIN sources
          chd-1  AUX  concentration
        END sources
        BEGIN fileinput
          wel-1  SPC6  FILEIN  trans.wel.spc  MIXED
          rch-1  SPC6  FILEIN  trans.rch.spc
        END fileinput
        """,
    "trans.wel.spc" => """
        BEGIN options
          PRINT_INPUT
          TS6 FILEIN trans.wel.spc.ts
        END options
        BEGIN dimensions
          MAXBOUND 3
        END dimensions
        BEGIN period 1
          1 CONCENTRATION 7.0
          2 CONCENTRATION 8.0
        END period
        BEGIN period 2
          1 CONCENTRATION wellconc
        END period
        """,
    "trans.wel.spc.ts" => """
        BEGIN attributes
          NAME wellconc
          METHOD linear
        END attributes
        BEGIN timeseries
          0.0  1.0
          20.0  21.0
        END timeseries
        """,
    "trans.rch.spc" => """
        BEGIN options
          READASARRAYS
          PRINT_INPUT
        END options
        BEGIN period 2
          concentration
            INTERNAL
            1.0 2.0 3.0 4.0 5.0
            6.0 7.0 8.0 9.0 10.0
            11.0 12.0 13.0 14.0 15.0
        END period
        """,
    "trans.ist" => """
        BEGIN options
          SAVE_FLOWS
          BUDGET FILEOUT trans.ist.bud
          BUDGETCSV FILEOUT trans.ist.csv
          SORPTION FREUNDLICH
          FIRST_ORDER_DECAY
          CIM FILEOUT trans.ist.cim
          CIM PRINT_FORMAT COLUMNS 5 WIDTH 12 DIGITS 4 GENERAL
          SORBATE FILEOUT trans.ist.sorbate
        END options
        BEGIN griddata
          porosity
            CONSTANT 0.3
          volfrac
            CONSTANT 0.25
          zetaim
            CONSTANT 0.05
          cim
            CONSTANT 0.6
          decay
            CONSTANT 0.03
          decay_sorbed
            CONSTANT 0.04
          bulk_density
            CONSTANT 1.7
          distcoef
            CONSTANT 0.2
          sp2
            CONSTANT 0.8
        END griddata
        """,
    "trans.cnc" => """
        BEGIN options
          AUXILIARY mult
          AUXMULTNAME mult
          BOUNDNAMES
          OBS6 FILEIN trans.cnc.obs
        END options
        BEGIN dimensions
          MAXBOUND 1
        END dimensions
        BEGIN period 1
          1 3 1 2.0 1.5 inlet
        END period
        """,
    "trans.cnc.obs" => "BEGIN continuous FILEOUT trans.cnc.obs.csv\n  cnc1 CNC inlet\nEND continuous\n",
    "trans.src" => """
        BEGIN options
          HIGHEST_SATURATED
        END options
        BEGIN dimensions
          MAXBOUND 1
        END dimensions
        BEGIN period 2
          1 1 2 0.25
        END period
        """,
    "trans.oc" => """
        BEGIN options
          BUDGET FILEOUT trans.cbc
          CONCENTRATION FILEOUT trans.ucn
          CONCENTRATION PRINT_FORMAT COLUMNS 5 WIDTH 12 DIGITS 4 GENERAL
        END options
        BEGIN period 1
          SAVE CONCENTRATION ALL
          SAVE BUDGET LAST
          PRINT CONCENTRATION LAST
        END period
        """,
    "trans.obs" => """
        BEGIN continuous FILEOUT trans.obs.csv
          c1 CONCENTRATION 1 2 2
          f1 FLOW-JA-FACE 1 2 2 1 2 3
        END continuous
        """,
)

"Write the simulation `files` (name => text) to `dir`."
write_files(dir, files) = (foreach(p -> write(joinpath(dir, first(p)), last(p)), files); dir)

"""
`TRANSPORT_SIM` with only what the engine runs since T9.3: storage and CENTRAL advection
without IST, DSP, SRC, OBS6 and SPC6 (those of T9.4: `source_transport_files`); AUX and AUXMIXED sources, a constant concentration from a
time series, convertible storage in the flow model, and three adjacent layers. `edits`: file => text.
"""
function core_transport_files(edits...)
    files = copy(TRANSPORT_SIM)
    drop(name, pattern) = (files[name] = join(filter(l -> !occursin(pattern, l), split(files[name], '\n')), '\n'))
    drop("trans.nam", r"DSP6|IST6|SRC6|OBS6")
    foreach(f -> delete!(files, f), ("trans.dsp", "trans.ist", "trans.src", "trans.obs", "trans.wel.spc", "trans.wel.spc.ts", "trans.rch.spc", "trans.cnc.obs"))
    grid = replace(
        _TRANSPORT_DIS, "NLAY 1" => "NLAY 3", "botm\n    CONSTANT 0.0" => "botm LAYERED\n    CONSTANT 6.0\n    CONSTANT 2.0\n    CONSTANT -4.0",
        "idomain\n" => "idomain LAYERED\n    CONSTANT 1\n    CONSTANT 1\n",
    )
    files["flow.dis"] = files["trans.dis"] = grid
    files["flow.nam"] = replace(files["flow.nam"], "  IC6 " => "  STO6  flow.sto\n  IC6 ")
    files["flow.sto"] = "BEGIN options\n  SAVE_FLOWS\nEND options\nBEGIN griddata\n  iconvert\n    CONSTANT 1\n  ss\n    CONSTANT 1.0e-4\n  sy\n    CONSTANT 0.1\nEND griddata\n" *
        "BEGIN period 1\n  STEADY-STATE\nEND period\nBEGIN period 2\n  TRANSIENT\nEND period\n"
    files["flow.npf"] = replace(files["flow.npf"], "CONSTANT 0" => "CONSTANT 1")
    files["flow.wel"] = """
    BEGIN options
      AUXILIARY cwell
    END options
    BEGIN dimensions
      MAXBOUND 3
    END dimensions
    BEGIN period 1
      1 2 2 1.0 40.0
      2 2 4 -0.5 1000.0
      3 2 3 -0.7 0.0
    END period
    BEGIN period 3
      1 2 2 2.0 10.0
      3 2 3 -4.0 1.5
    END period
    """
    files["flow.chd"] = replace(files["flow.chd"], "1 1 1 11.0" => "1 1 1 9.6", "1 3 5 10.0" => "1 3 5 9.0")
    files["trans.mst"] = "BEGIN options\n  SAVE_FLOWS\nEND options\nBEGIN griddata\n  porosity\n    CONSTANT 0.2\nEND griddata\n"
    files["trans.adv"] = "BEGIN options\n  SCHEME CENTRAL\nEND options\n"
    files["trans.ssm"] = "BEGIN options\n  SAVE_FLOWS\nEND options\nBEGIN sources\n  chd-1  AUX  concentration\n  wel-1  AUXMIXED  cwell\nEND sources\n"
    files["trans.cnc"] = """
    BEGIN options
      AUXILIARY mult
      AUXMULTNAME mult
      TS6 FILEIN trans.cnc.ts
    END options
    BEGIN dimensions
      MAXBOUND 2
    END dimensions
    BEGIN period 1
      1 3 1 2.0 1.5
    END period
    BEGIN period 2
      1 3 1 inlet 1.0
      3 1 4 0.0 1.0
    END period
    """
    files["trans.cnc.ts"] = "BEGIN attributes\n  NAME inlet\n  METHOD linear\nEND attributes\nBEGIN timeseries\n  0.0 1.0\n  20.0 9.0\nEND timeseries\n"
    files["trans.oc"] = "BEGIN options\n  BUDGET FILEOUT trans.cbc\n  BUDGETCSV FILEOUT trans.bud.csv\n  CONCENTRATION FILEOUT trans.ucn\nEND options\n" *
        "BEGIN period 1\n  SAVE CONCENTRATION ALL\n  SAVE BUDGET ALL\n  PRINT BUDGET ALL\nEND period\n"
    return merge!(files, Dict(edits...))
end

"""
`core_transport_files` with the parts of T9.4: SRC6 (HIGHEST_SATURATED, a time series, two records in a
cell), SPC6 in list (time series, MIXED) and array form (time-array series), the observations of the
model, SRC6 and CNC6, and DEPENDENT_VARIABLE_SCALING; the last PERIOD block of the SRC6 and list SPC6
files comes after the one of period NPER.
"""
function source_transport_files(edits...)
    f = core_transport_files()
    f["trans.nam"] = replace(f["trans.nam"], "  SAVE_FLOWS" => "  DEPENDENT_VARIABLE_SCALING\n  SAVE_FLOWS", "  OC6" => "  SRC6 trans.src src-1\n  OBS6 trans.obs\n  OC6")
    series(name, a, b) = "BEGIN attributes\n  NAME $name\n  METHOD linear\nEND attributes\nBEGIN timeseries\n  0.0 $a\n  20.0 $b\nEND timeseries\n"
    f["trans.src"] = """
    BEGIN options
      HIGHEST_SATURATED
      BOUNDNAMES
      TS6 FILEIN trans.src.ts
      OBS6 FILEIN trans.src.obs
    END options
    BEGIN dimensions
      MAXBOUND 3
    END dimensions
    BEGIN period 1
      1 1 2 0.25 spill
    END period
    BEGIN period 3
      1 1 2 0.5 spill
      1 1 2 load spill
      2 3 4 -0.01 pit
    END period
    BEGIN period 2
      1 1 2 1000.0 spill
    END period
    """
    f["trans.src.ts"] = series("load", 1.0, 3.0)
    f["trans.src.obs"] = "BEGIN continuous FILEOUT trans.src.obs.csv\n  s1 SRC spill\n  s2 SRC 2 3 4\nEND continuous\n"
    f["trans.ssm"] = "BEGIN options\n  SAVE_FLOWS\nEND options\nBEGIN sources\n  chd-1  AUX  concentration\nEND sources\n" *
        "BEGIN fileinput\n  wel-1  SPC6  FILEIN  trans.wel.spc  MIXED\n  rch-1  SPC6  FILEIN  trans.rch.spc\nEND fileinput\n"
    f["trans.wel.spc"] = """
    BEGIN options
      TS6 FILEIN trans.wel.spc.ts
    END options
    BEGIN dimensions
      MAXBOUND 4
    END dimensions
    BEGIN period 1
      1 CONCENTRATION 7.0
      2 CONCENTRATION 1000.0
    END period
    BEGIN period 2
      1 CONCENTRATION wellconc
      3 CONCENTRATION 0.4
      3 TEMPERATURE 20.0
    END period
    BEGIN period 3
      2 CONCENTRATION wellconc
      1 CONCENTRATION 3.0
    END period
    BEGIN period 2
      1 CONCENTRATION 1000.0
    END period
    """
    f["trans.wel.spc.ts"] = series("wellconc", 1.0, 21.0)
    f["trans.rch.spc"] = """
    BEGIN options
      READASARRAYS
      TAS6 FILEIN trans.rch.spc.tas
    END options
    BEGIN period 1
      concentration TIMEARRAYSERIES rain
    END period
    BEGIN period 3
      concentration
        CONSTANT 2.0
    END period
    """
    f["trans.rch.spc.tas"] = """
    BEGIN attributes
      NAME rain
      METHOD linear
    END attributes
    BEGIN time 0.0
      CONSTANT 1.0
    END time
    BEGIN time 20.0
      INTERNAL
      1.0 2.0 3.0 4.0 5.0
      6.0 7.0 8.0 9.0 10.0
      11.0 12.0 13.0 14.0 15.0
    END time
    """
    f["trans.cnc"] = replace(f["trans.cnc"], "  TS6" => "  BOUNDNAMES\n  OBS6 FILEIN trans.cnc.obs\n  TS6", "2.0 1.5\n" => "2.0 1.5 inlet\n", "inlet 1.0\n" => "inlet 1.0 inlet\n", "0.0 1.0\n" => "0.0 1.0 outlet\n")
    f["trans.cnc.obs"] = "BEGIN continuous FILEOUT trans.cnc.obs.csv\n  cnc1 CNC inlet\n  cnc2 CNC 3 1 4\nEND continuous\n"
    f["trans.obs"] = "BEGIN options\n  DIGITS 10\nEND options\nBEGIN continuous FILEOUT trans.obs.csv\n  c1 CONCENTRATION 1 2 2\n  c2 CONCENTRATION 1 3 1\n  f1 FLOW-JA-FACE 1 2 2 1 2 3\n  f2 FLOW-JA-FACE 2 2 2 1 2 2\nEND continuous\n"
    return merge!(f, Dict(edits...))
end

# Save everything a flow field needs in the input files of `dir`.
function save_all_flows(dir)
    for f in readdir(dir; join = true)
        t = read(f, String)
        if endswith(f, ".npf")
            t = replace(t, r"(?mi)^\s*SAVE_\w+\s*\n" => "")
            occursin(r"BEGIN options"i, t) || (t = "BEGIN options\nEND options\n" * t)
            write(f, replace(t, r"BEGIN options"i => "BEGIN options\n  SAVE_FLOWS\n  SAVE_SPECIFIC_DISCHARGE\n  SAVE_SATURATION"))
        elseif endswith(f, ".oc")
            b = splitext(basename(f))[1]
            write(f, "BEGIN options\n  HEAD FILEOUT $b.hds\n  BUDGET FILEOUT $b.cbc\nEND options\nBEGIN period 1\n  SAVE HEAD ALL\n  SAVE BUDGET ALL\nEND period\n")
        elseif endswith(f, ".nam") && basename(f) != "mfsim.nam" && !occursin(r"^\s*SAVE_FLOWS"mi, t)
            write(f, occursin(r"BEGIN options"i, t) ? replace(t, r"BEGIN options"i => "BEGIN options\n  SAVE_FLOWS") : "BEGIN options\n  SAVE_FLOWS\nEND options\n" * t)
        end
    end
    return dir
end

# test/models/wetdry with a GWT model (`add_transport!`).
function wetdry_transport(dir; kw...)
    cp(joinpath(@__DIR__, "models", "wetdry"), dir)
    return add_transport!(dir, "wd", "wd.tdis"; strt = [1.0:12.0, 24.0:-1.0:13.0], ims = "wd.ims", kw...)
end

# Add a GWT model `t` to the simulation of the one flow model `flow` in `dir`, a DIS grid: IC `strt` (a
# list of values per layer), MST (with linear sorption for `sorption`, or the text `mst`), IST with the text `ist` (T9.9), ADV, SSM without sources, the flow
# correction, and everything saved, also of the flow model. `ims`: the IMS file to copy, or
# `nothing` for that of TRANSPORT_SIM.
function add_transport!(dir, flow, tdis; strt, ims = nothing, sorption = true, scheme = "UPSTREAM", mst = nothing, ist = nothing)
    save_all_flows(dir)
    for (f, t) in (
            "mfsim.nam" => """
                BEGIN timing
                  TDIS6  $tdis
                END timing
                BEGIN models
                  GWF6  $flow.nam  $flow
                  GWT6  t.nam  t
                END models
                BEGIN exchanges
                  GWF6-GWT6  t.gwfgwt  $flow  t
                END exchanges
                BEGIN solutiongroup  1
                  IMS6  $flow.ims  $flow
                  IMS6  t.ims  t
                END solutiongroup  1
                """,
            "t.gwfgwt" => "BEGIN options\nEND options\n",
            "t.ims" => isnothing(ims) ? _TRANSPORT_IMS : read(joinpath(dir, ims), String),
            "t.nam" => "BEGIN options\n  SAVE_FLOWS\nEND options\nBEGIN packages\n  DIS6 $flow.dis\n  IC6 t.ic\n  FMI6 t.fmi\n  MST6 t.mst\n$(isnothing(ist) ? "" : "  IST6 t.ist\n")  ADV6 t.adv\n  SSM6 t.ssm\n  OC6 t.oc\nEND packages\n",
            "t.ic" => "BEGIN griddata\n  strt LAYERED\n$(join(("    INTERNAL\n      $(join(x, " "))\n" for x in strt)))END griddata\n",
            "t.fmi" => "BEGIN options\n  SAVE_FLOWS\n  FLOW_IMBALANCE_CORRECTION\nEND options\n",
            "t.mst" => !isnothing(mst) ? mst : "BEGIN options\n  SAVE_FLOWS\n$(sorption ? "  SORPTION LINEAR\n" : "")END options\nBEGIN griddata\n  porosity\n    CONSTANT 0.2\n" *
                (sorption ? "  bulk_density\n    CONSTANT 2.0\n  distcoef\n    CONSTANT 0.1\n" : "") * "END griddata\n",
            "t.ist" => something(ist, ""),
            "t.adv" => "BEGIN options\n  SCHEME $scheme\nEND options\n",
            "t.ssm" => "BEGIN options\nEND options\nBEGIN sources\nEND sources\n",
            "t.oc" => "BEGIN options\n  CONCENTRATION FILEOUT t.ucn\n  BUDGET FILEOUT t.cbc\nEND options\nBEGIN period 1\n  SAVE CONCENTRATION ALL\n  SAVE BUDGET ALL\nEND period\n",
        )
        write(joinpath(dir, f), t)
    end
    return dir
end

"`files` (default `TRANSPORT_SIM`) with the replacements `file => (old => new)`; `old` must occur."
function transport_files(edits...; files = TRANSPORT_SIM)
    out = copy(files)
    for (file, (old, new)) in edits
        @test occursin(old, out[file])
        out[file] = replace(out[file], old => new; count = 1)
    end
    return out
end

# mf6 in `dir`: its output, also of a failed run.
_run_mf6_output(dir) = read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir)); stderr = devnull), String)

# Two flow and two transport models side by side (the grids of TRANSPORT_SIM), each pair
# joined by an exchange of its rightmost and leftmost columns (rows 2 and 3).
function gwtgwt_files()
    f = copy(TRANSPORT_SIM)
    f["mfsim.nam"] = """
    BEGIN options
    END options
    BEGIN timing
      TDIS6  sim.tdis
    END timing
    BEGIN models
      GWF6  flow.nam  flow
      GWF6  flow2.nam  flow2
      GWT6  trans.nam  trans
      GWT6  trans2.nam  trans2
    END models
    BEGIN exchanges
      GWF6-GWT6  sim.gwfgwt  flow  trans
      GWF6-GWF6  sim.gwfgwf  flow  flow2
      GWF6-GWT6  sim.gwfgwt  flow2  trans2
      GWT6-GWT6  sim.gwtgwt  trans  trans2
    END exchanges
    BEGIN solutiongroup  1
      IMS6  flow.ims  flow  flow2
      IMS6  trans.ims  trans  trans2
    END solutiongroup  1
    """
    for (file, text) in TRANSPORT_SIM
        base, rest = split(file, '.'; limit = 2)
        base in ("flow", "trans") && rest != "ims" && (f["$(base)2.$rest"] = replace(text, "flow." => "flow2.", "trans." => "trans2."))
    end
    data = "BEGIN dimensions\n  NEXG 2\nEND dimensions\nBEGIN exchangedata\n  1 2 5  1 2 1  1 5.0 5.0 10.0  0.0 10.0 mid\n  1 3 5  1 3 1  1 5.0 5.0 10.0  0.0 10.0\nEND exchangedata\n"
    f["sim.gwfgwf"] = "BEGIN options\n  AUXILIARY ANGLDEGX CDIST\n  BOUNDNAMES\nEND options\n" * data
    f["sim.gwtgwt"] = """
        BEGIN options
          GWFMODELNAME1 flow
          GWFMODELNAME2 flow2
          AUXILIARY ANGLDEGX CDIST
          BOUNDNAMES
          PRINT_FLOWS
          SAVE_FLOWS
          ADV_SCHEME UTVD
          OBS6 FILEIN sim.gwtgwt.obs
        END options
        """ * data
    f["sim.gwtgwt.obs"] = "BEGIN continuous FILEOUT sim.gwtgwt.obs.csv\n  x1 FLOW-JA-FACE 2\n  x2 FLOW-JA-FACE mid\nEND continuous\n"
    return f
end
