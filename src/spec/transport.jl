# Host-side description of transport models (T9.1): the GWT6 packages, models and exchanges
# (plain structs, no device arrays; rules in the header of src/spec/grid.jl). A transport
# model reuses the specs that do not depend on the model type: the grids (`DisSpec`, ...),
# `IcSpec`, `OcSpec`, `ObsSpec`, and `BoundarySpec` for CNC6 and SRC6. `AdvSpec`, `SsmSpec`
# (with `SpcSpec`) and `FmiSpec` are what MF6 shares between GWT and GWE models (the tsp-*
# modules); T10.1 adds the GWE packages (EST, CND) and model next to the GWT ones.

"""
    AdvSpec

Advection (ADV6; tsp-adv.f90): `scheme` (`:upstream` (default), `:central`, `:tvd`,
`:utvd`) and `ats_percel` (ATS_PERCEL, the fraction of a cell a parcel may move in one ATS
step; `NaN` when not given or 0, which MF6 treats as not given).
"""
Base.@kwdef struct AdvSpec
    scheme::Symbol = :upstream
    ats_percel::Float64 = NaN
    file::String = ""
end

"""
    DspSpec

Dispersion (DSP6; gwt-dsp.f90): `xt3d` (`:lhs` (default), `:off` with XT3D_OFF, `:rhs` with
XT3D_RHS, which wins when both are given) and the arrays by user node, `nothing` when not
given: `diffc` (none: no diffusion), `alh`, `alv` (MF6 uses ALH), `ath1`, `ath2` (ATH1),
`atv` (ATH2). Mechanical dispersion is active when one of ALH, ALV, ATH1, ATH2 is given
(ALH and ATH1 are then both there); ATV alone has no effect.
"""
Base.@kwdef struct DspSpec
    xt3d::Symbol = :lhs
    diffc::Union{Nothing, Vector{Float64}} = nothing
    alh::Union{Nothing, Vector{Float64}} = nothing
    alv::Union{Nothing, Vector{Float64}} = nothing
    ath1::Union{Nothing, Vector{Float64}} = nothing
    ath2::Union{Nothing, Vector{Float64}} = nothing
    atv::Union{Nothing, Vector{Float64}} = nothing
    file::String = ""
end

"""
    MstSpec

Mobile storage and transfer (MST6; gwt-mst.f90): `sorption` (`:none`, `:linear`,
`:freundlich`, `:langmuir`), `decay_order` (0 none, 1 FIRST_ORDER_DECAY, 2
ZERO_ORDER_DECAY, which wins when both are given; MF6's `idcy`), `save_flows`,
`sorbate_file` (SORBATE FILEOUT), and the arrays by user node: `porosity`, and `decay`,
`decay_sorbed`, `bulk_density`, `distcoef`, `sp2` (`nothing` when not given; those the
options need are there). Arrays given without the option that uses them are kept (MF6 only
warns).
"""
Base.@kwdef struct MstSpec
    save_flows::Bool = false
    sorption::Symbol = :none
    decay_order::Int32 = 0
    sorbate_file::String = ""
    porosity::Vector{Float64}
    decay::Union{Nothing, Vector{Float64}} = nothing
    decay_sorbed::Union{Nothing, Vector{Float64}} = nothing
    bulk_density::Union{Nothing, Vector{Float64}} = nothing
    distcoef::Union{Nothing, Vector{Float64}} = nothing
    sp2::Union{Nothing, Vector{Float64}} = nothing
    file::String = ""
end

"""
    IstSpec

One immobile domain (IST6; gwt-ist.f90; a model may have several): `name`, the options of
[`MstSpec`](@ref ModflowGPU.MstSpec) (`sorption` and `decay_order` equal those of the MST
package, which MF6 requires), the output files `budget_file`, `budgetcsv_file`, `cim_file`,
`sorbate_file`, `cim_print_format`, and the arrays by user node: `porosity`, `volfrac`,
`zetaim`, `cim` (`nothing`: zero) and the sorption and decay arrays.
"""
Base.@kwdef struct IstSpec
    name::String = "IST-1"
    save_flows::Bool = false
    sorption::Symbol = :none
    decay_order::Int32 = 0
    budget_file::String = ""
    budgetcsv_file::String = ""
    cim_file::String = ""
    cim_print_format::Union{Nothing, PrintFormat} = nothing
    sorbate_file::String = ""
    porosity::Vector{Float64}
    volfrac::Vector{Float64}
    zetaim::Vector{Float64}
    cim::Union{Nothing, Vector{Float64}} = nothing
    decay::Union{Nothing, Vector{Float64}} = nothing
    decay_sorbed::Union{Nothing, Vector{Float64}} = nothing
    bulk_density::Union{Nothing, Vector{Float64}} = nothing
    distcoef::Union{Nothing, Vector{Float64}} = nothing
    sp2::Union{Nothing, Vector{Float64}} = nothing
    file::String = ""
end

"""
    SpcPeriod(bndno, var, value, ts)

The records of one PERIOD block of a list SPC6 file, in input order: the number `bndno` of
the boundary in its flow package, the setting `var` (`:CONCENTRATION` or `:TEMPERATURE`;
MF6 accepts both and uses that of the model type), the `value` (`NaN` for a time series)
and the time-series name `ts` (`Symbol("")` for a number).
"""
struct SpcPeriod
    bndno::Vector{Int32}
    var::Vector{Symbol}
    value::Vector{Float64}
    ts::Vector{Symbol}
end

"""
    SpcSpec

Stress package concentrations or temperatures (SPC6; TspSpc.f90), for one flow package.

- List input: `periods::StressPeriods{SpcPeriod}` and `maxbound`. MF6 keeps one array
  over BNDNO = 1..MAXBOUND, zero at the start; a block changes only the boundaries it names,
  the others keep their value (or time series) from earlier blocks.
- `readasarrays`: `periods::StressPeriods{ArrayPeriod}`, the state after each block
  (`values["concentration"]`, one value per cell column; `layer` and `auxvar` are unused),
  for flow packages with READASARRAYS.
- `print_input`, `ts_files` and `tas_files` (FILEIN names) with their series `timeseries`,
  `timearrayseries`, as in `BoundarySpec`.
"""
Base.@kwdef struct SpcSpec
    readasarrays::Bool = false
    maxbound::Int32 = 0
    print_input::Bool = false
    ts_files::Vector{String} = String[]
    tas_files::Vector{String} = String[]
    timeseries::Dict{Symbol, TimeSeries} = Dict{Symbol, TimeSeries}()
    timearrayseries::Dict{Symbol, TimeArraySeries} = Dict{Symbol, TimeArraySeries}()
    periods::Union{StressPeriods{SpcPeriod}, StressPeriods{ArrayPeriod}}
    file::String = ""
end

"""
    SsmSource

The source of one flow package `package` in SSM6: `srctype` is `:aux` (auxiliary variable
`auxname` of the flow package), `:auxmixed` (for a sink the smaller of it and the cell
concentration), `:spc6` or `:spc6mixed` (the SPC6 file `spc`). MF6's `isrctype` 1 to 4.
"""
Base.@kwdef struct SsmSource
    package::String
    srctype::Symbol
    auxname::String = ""
    spc::Union{Nothing, SpcSpec} = nothing
end

"""
    SsmSpec

Source and sink mixing (SSM6; tsp-ssm.f90): `print_flows`, `save_flows` and `sources`, the
SOURCES records followed by the FILEINPUT records. A flow package without a record has
sources of concentration zero and sinks of the cell concentration. With a GWF6-GWT6 exchange
the names are checked against the flow model; with FMI6 files that needs the budget file
(`check_ssm_packages`).
"""
Base.@kwdef struct SsmSpec
    print_flows::Bool = false
    save_flows::Bool = false
    sources::Vector{SsmSource} = SsmSource[]
    file::String = ""
end

"""
    FmiSpec

Flow model interface (FMI6; tsp-fmi.f90, FlowModelInterface.f90): `save_flows`,
`flow_imbalance_correction` and the PACKAGEDATA `files` as `flowtype => file name` in input
order: `"GWFHEAD"`, `"GWFBUDGET"`, `"GWFMOVER"`, `"GWFGRID"`, or the name of an advanced flow
package. MF6 ignores the files of a model with a GWF6-GWT6 exchange. The files are the output
of another simulation: they are not opened by the loader but when the model is set up.
"""
Base.@kwdef struct FmiSpec
    save_flows::Bool = false
    flow_imbalance_correction::Bool = false
    files::Vector{Pair{String, String}} = Pair{String, String}[]
    file::String = ""
end

"""
    AbstractTransportSpec

A transport model of a simulation: `GwtSpec` (T10.1 adds the GWE model).
"""
abstract type AbstractTransportSpec end

"""
    GwtSpec

One GWT6 model.

- `name` (upper case), `file`, `packages` and the name file options `list_file`,
  `print_input`, `print_flows`, `save_flows` as in `GwfSpec`;
  `dependent_variable_scaling` (DEPENDENT_VARIABLE_SCALING).
- `dis`, `ic` (`strt` is the starting concentration), `mst`, and, `nothing` when not given,
  `fmi`, `adv`, `dsp`, `ssm`, `oc` (`head_file` and `head_print_format` are those of
  CONCENTRATION; records of type `"CONCENTRATION"` and `"BUDGET"`).
- `boundaries`: the CNC6 packages, then the SRC6 packages (MF6's order), as `BoundarySpec`
  of kind `:CNC` (column `conc`) and `:SRC` (column `smassrate`).
- `ist`: the IST6 packages. MF6's package list has them after CNC and SRC.
- `obs_files`, `obs`: the model's OBS6 file (`CONCENTRATION`, `FLOW-JA-FACE`).

Without an exchange with a GWF6 model and without `fmi` the flows are zero.
"""
Base.@kwdef struct GwtSpec <: AbstractTransportSpec
    name::String
    list_file::String = ""
    print_input::Bool = false
    print_flows::Bool = false
    save_flows::Bool = false
    dependent_variable_scaling::Bool = false
    packages::Vector{PackageEntry} = PackageEntry[]
    dis::AbstractDisSpec
    ic::IcSpec
    mst::MstSpec
    fmi::Union{Nothing, FmiSpec} = nothing
    adv::Union{Nothing, AdvSpec} = nothing
    dsp::Union{Nothing, DspSpec} = nothing
    ssm::Union{Nothing, SsmSpec} = nothing
    oc::Union{Nothing, OcSpec} = nothing
    boundaries::Vector{BoundarySpec} = BoundarySpec[]
    ist::Vector{IstSpec} = IstSpec[]
    obs_files::Vector{String} = String[]
    obs::Union{Nothing, ObsSpec} = nothing
    file::String = ""
end

Base.show(io::IO, m::GwtSpec) = print(
    io, "GwtSpec(\"", m.name, "\", ", nameof(typeof(m.dis)), ", boundaries: ",
    join((b.name for b in m.boundaries), ", "), ")",
)

"""
    FlowTransportExchangeSpec

A GWF6-GWT6 exchange: the flows of model `flow` drive transport model `transport`
(exg-gwfgwt.f90; the file has no input). `id` is its number among all exchanges of
`mfsim.nam` (MF6 names it `GWF-GWT_<id>`).
"""
Base.@kwdef struct FlowTransportExchangeSpec
    exgtype::String = "GWF6-GWT6"
    flow::String
    transport::String
    id::Int
end

"""
    TransportExchangeSpec

A GWT6-GWT6 exchange between the transport models `model1` and `model2` (exg-gwtgwt.f90),
number `id` of `mfsim.nam` (`GWT-GWT_<id>`).

- `flowmodel1`, `flowmodel2` (GWFMODELNAME1, GWFMODELNAME2): the GWF models whose
  GWF6-GWF6 exchange (with the same EXCHANGEDATA) gives the flows.
- `adv_scheme` (as `AdvSpec.scheme`), `dsp_xt3d` (as `DspSpec.xt3d`).
- `auxnames`, `boundnames`, `print_input`, `print_flows`, `save_flows`, `obs_files`, `obs`
  (owner `:GWTGWT`), `data`, `file` as in `ExchangeSpec`.
"""
Base.@kwdef struct TransportExchangeSpec
    exgtype::String = "GWT6-GWT6"
    model1::String
    model2::String
    id::Int
    flowmodel1::String
    flowmodel2::String
    adv_scheme::Symbol = :upstream
    dsp_xt3d::Symbol = :lhs
    auxnames::Vector{String} = String[]
    boundnames::Bool = false
    print_input::Bool = false
    print_flows::Bool = false
    save_flows::Bool = false
    obs_files::Vector{String} = String[]
    obs::Union{Nothing, ObsSpec} = nothing
    data::ExchangeData
    file::String = ""
end
