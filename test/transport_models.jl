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
