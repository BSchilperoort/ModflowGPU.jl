# What the engine supports: the central tables the loader checks input against (host
# only). Later cards extend these tables when they implement a feature.
#
# Two levels:
# 1. Out of scope (PLAN.md section 1) or not read yet: models other than GWF6 and GWT6,
#    exchanges other than those between them, EMS6 solutions, and the packages in
#    `UNSUPPORTED_PACKAGES` and `UNSUPPORTED_TRANSPORT_PACKAGES`. They are
#    always an error ("unsupported: SFR6 package 'SFR-1' in model 'GWF'"), also with
#    `strict = false`: there is no spec for them.
# 2. In scope but not implemented yet. `load_simulation(simdir; strict = true)` rejects
#    everything outside `SUPPORTED_OPTIONS`, `SUPPORTED_VALUES` and `SUPPORTED_FEATURES`
#    with an `MF6UnsupportedError` ("unsupported: <thing>"), so that no option is
#    silently ignored. With `strict = false` the loader reads all in-scope input
#    (Tiers 0-7) into the spec without these checks; tests and later cards use it to
#    prove the parser covers the higher tiers.
#
# "Supported" means what the Phase 2-3 cards implement (Milestone A: Tier 0-2 examples
# and the coupling feature set of PLAN.md section 1.1). A few options only change what is
# printed to the listing file (PRINT_INPUT, PRINT_FLOWS, PRINT_OPTION, HEAD PRINT_FORMAT,
# MEMORY_PRINT_OPTION, ...): they are accepted and recorded in the spec, and T2.8
# decides how much of that printing it reproduces. Output files are accepted and
# owned by later cards: DIS GRB6 and OC HEAD/BUDGET FILEOUT by T2.8, OBS6 files by T6.7
# (read and written since T6.7: src/input/obs.jl, src/output/obs.jl).
# GWT models (T9.1): the tables have every option the specs hold (src/spec/transport.jl), so
# that strict loading reads them. What the engine does not run yet it rejects when a run
# starts (`simulation_solutions`, T9.3). Not in the tables (rejected): the NETCDF options, as
# for GWF.
# Time series (T6.3): TS6 files and list values given as time-series names (`TsRef`, in
# any column whose DFN entry allows a time series, auxiliary variables included), TAS6
# files (RCHA, EVTA: `TAS6 FILEIN`) and TIMEARRAYSERIES arrays are the `:timeseries`
# feature, supported since T6.3.

"""
    MF6UnsupportedError(file, msg)

Input that ModflowGPU does not support (yet), thrown by [`load_simulation`](@ref) (and
so by [`run_simulation`](@ref) and [`initialize`](@ref)) before anything runs. `msg`
starts with `"unsupported: "` and names the package, option or feature; `file` is the
input file (or `""`). Nothing unsupported is silently ignored.

# Example
```jldoctest
julia> e = MF6UnsupportedError("model.npf", "unsupported: NPF option XT3D");

julia> sprint(showerror, e)
"MF6UnsupportedError: unsupported: NPF option XT3D (model.npf)"
```
"""
struct MF6UnsupportedError <: Exception
    file::String
    msg::String
end

function Base.showerror(io::IO, e::MF6UnsupportedError)
    print(io, "MF6UnsupportedError: ", e.msg)
    return isempty(e.file) || print(io, " (", e.file, ")")
end

unsupported(file::AbstractString, what::AbstractString) =
    throw(MF6UnsupportedError(String(file), "unsupported: " * what))

"""
    UNSUPPORTED_PACKAGES

GWF package file types that are out of scope (PLAN.md section 1: SFR, LAK, MAW, UZF, MVR,
CSUB, VSC, API): always an error. HFB6 is supported since T6.11, GNC6 since T6.13, BUY6 since T9.14.
"""
const UNSUPPORTED_PACKAGES = ("SFR6", "LAK6", "MAW6", "UZF6", "MVR6", "CSUB6", "VSC6", "API6")

"""
    UNSUPPORTED_TRANSPORT_PACKAGES

GWT package file types that are always an error (T9.1): the advanced transport packages and
the mover SFT, LKT, MWT, UZT, MVT (T12.9) and API.
"""
const UNSUPPORTED_TRANSPORT_PACKAGES = ("SFT6", "LKT6", "MWT6", "UZT6", "MVT6", "API6")

"""
    UNSUPPORTED_MODELS

Model types that are out of scope or not read yet (GWE6: T10.1): always an error.
"""
const UNSUPPORTED_MODELS = ("GWE6", "PRT6", "CHF6", "OLF6")

# Options every list stress package shares (gwf-chd, -wel, -drn, -riv, -ghb, -rch, -evt).
const _STRESS_OPTIONS = ["AUXILIARY", "AUX", "AUXMULTNAME", "BOUNDNAMES", "PRINT_INPUT", "PRINT_FLOWS", "SAVE_FLOWS", "TS6", "OBS6"]
const _DIS_OPTIONS = ["LENGTH_UNITS", "NOGRB", "GRB6", "XORIGIN", "YORIGIN", "ANGROT", "CRS", "EXPORT_ARRAY_ASCII"]
# Options of the READARRAYGRID variants (gwf-chdg, -welg, -drng, -rivg, -ghbg; T6.18).
const _GRID_OPTIONS = ["READARRAYGRID", "AUXILIARY", "AUX", "AUXMULTNAME", "PRINT_INPUT", "PRINT_FLOWS", "SAVE_FLOWS", "OBS6"]

"""
    SUPPORTED_OPTIONS

The option tags (first word of a line, upper case) accepted with `strict = true`, per
DFN name (`"gwf-npf"`) and block. Anything else in that block is
"unsupported: <ftype> option <TAG>". Extend this table when a card implements an option.
"""
const SUPPORTED_OPTIONS = Dict{Tuple{String, String}, Vector{String}}(
    ("sim-nam", "OPTIONS") => ["CONTINUE", "NOCHECK", "MEMORY_PRINT_OPTION", "PROFILE_OPTION", "MAXERRORS", "PRINT_INPUT"],
    ("sim-tdis", "OPTIONS") => ["TIME_UNITS", "START_DATE_TIME", "ATS6"],  # T6.16: ATS6
    ("gwf-nam", "OPTIONS") => ["LIST", "PRINT_INPUT", "PRINT_FLOWS", "SAVE_FLOWS", "NEWTON"],  # T6.2: NEWTON [UNDER_RELAXATION]
    ("gwf-dis", "OPTIONS") => _DIS_OPTIONS,
    # T6.4: vertex and unstructured grids.
    ("gwf-disv", "OPTIONS") => _DIS_OPTIONS,
    ("gwf-disu", "OPTIONS") => [_DIS_OPTIONS; "VERTICAL_OFFSET_TOLERANCE"],
    # T2.2: harmonic, LOGARITHMIC, AMT-LMK, AMT-HMK, K22/K33/ANGLE*; T2.8: specific discharge.
    ("gwf-npf", "OPTIONS") => [
        "SAVE_FLOWS", "PRINT_FLOWS", "ALTERNATIVE_CELL_AVERAGING", "SAVE_SPECIFIC_DISCHARGE", "K22OVERK", "K33OVERK",
        "THICKSTRT", "VARIABLECV", "DEWATERED", "PERCHED", "REWET", "WETFCT", "IWETIT", "IHDWET",  # T6.1
        "HIGHEST_CELL_SATURATION",  # T6.2
        "XT3D", "RHS",  # T6.5
        "SAVE_SATURATION",  # T6.10
        "TVK6",  # T6.12
        "EXPORT_ARRAY_ASCII",  # T9.3, also of the other packages with GRIDDATA
    ],
    ("gwf-sto", "OPTIONS") => ["SAVE_FLOWS", "STORAGECOEFFICIENT", "SS_CONFINED_ONLY", "TVS6", "EXPORT_ARRAY_ASCII"],  # T6.12: TVS6
    # T6.12: time-varying K and storage (PRINT_INPUT is accepted; the settings are not printed).
    ("utl-tvk", "OPTIONS") => ["PRINT_INPUT", "TS6"],
    ("utl-tvs", "OPTIONS") => ["DISABLE_STORAGE_CHANGE_INTEGRATION", "PRINT_INPUT", "TS6"],
    ("gwf-ic", "OPTIONS") => ["EXPORT_ARRAY_ASCII"],
    ("gwf-hfb", "OPTIONS") => ["PRINT_INPUT"],  # T6.11
    ("gwf-buy", "OPTIONS") => ["HHFORMULATION_RHS", "DENSEREF", "DENSITY", "DEV_EFH_FORMULATION"],  # T9.14
    ("gwf-oc", "OPTIONS") => ["BUDGET", "HEAD", "BUDGETCSV"],  # T6.17: BUDGETCSV
    ("gwf-chd", "OPTIONS") => _STRESS_OPTIONS,
    ("gwf-wel", "OPTIONS") => [_STRESS_OPTIONS; "AUTO_FLOW_REDUCE"; "FLOW_REDUCTION_LENGTH"; "AUTO_FLOW_REDUCE_AUXNAME"; "AUTO_FLOW_REDUCE_CSV"],  # T6.1; T6.17: CSV
    ("gwf-ghb", "OPTIONS") => _STRESS_OPTIONS,
    ("gwf-riv", "OPTIONS") => _STRESS_OPTIONS,
    ("gwf-drn", "OPTIONS") => [_STRESS_OPTIONS; "AUXDEPTHNAME"],  # T2.4: DRN smoothing
    ("gwf-rch", "OPTIONS") => [_STRESS_OPTIONS; "FIXED_CELL"],
    ("gwf-rcha", "OPTIONS") => [_STRESS_OPTIONS; "FIXED_CELL"; "READASARRAYS"; "TAS6"],  # T6.3: TAS6
    ("gwf-evt", "OPTIONS") => [_STRESS_OPTIONS; "FIXED_CELL"; "SURF_RATE_SPECIFIED"],
    ("gwf-evta", "OPTIONS") => [_STRESS_OPTIONS; "FIXED_CELL"; "READASARRAYS"; "TAS6"],  # T6.3: TAS6
    # T6.18: READARRAYGRID variants (no BOUNDNAMES or TS6 in their DFNs).
    ("gwf-chdg", "OPTIONS") => _GRID_OPTIONS,
    ("gwf-welg", "OPTIONS") => [_GRID_OPTIONS; "AUTO_FLOW_REDUCE"; "FLOW_REDUCTION_LENGTH"; "AUTO_FLOW_REDUCE_CSV"],  # T6.17: CSV
    ("gwf-ghbg", "OPTIONS") => _GRID_OPTIONS,
    ("gwf-rivg", "OPTIONS") => _GRID_OPTIONS,
    ("gwf-drng", "OPTIONS") => [_GRID_OPTIONS; "AUXDEPTHNAME"],
    # T6.6: GWF-GWF exchanges (MVR6 is rejected by the loader; VARIABLECV, DEWATERED and
    # NEWTON change nothing between confined cells, the only ones supported with exchanges).
    ("exg-gwfgwf", "OPTIONS") => [
        "AUXILIARY", "AUX", "BOUNDNAMES", "PRINT_INPUT", "PRINT_FLOWS", "SAVE_FLOWS", "CELL_AVERAGING", "VARIABLECV", "NEWTON",
        "XT3D", "OBS6", "DEV_INTERFACEMODEL_ON", "GNC6",  # T6.13: GNC6
    ],
    # T9.1: GWT models and their exchanges (MVT6 is rejected by the loader).
    ("gwt-nam", "OPTIONS") => ["LIST", "PRINT_INPUT", "PRINT_FLOWS", "SAVE_FLOWS", "DEPENDENT_VARIABLE_SCALING"],
    ("gwt-dis", "OPTIONS") => _DIS_OPTIONS,
    ("gwt-disv", "OPTIONS") => _DIS_OPTIONS,
    ("gwt-disu", "OPTIONS") => [_DIS_OPTIONS; "VERTICAL_OFFSET_TOLERANCE"],
    ("gwt-ic", "OPTIONS") => ["EXPORT_ARRAY_ASCII"],
    ("gwt-oc", "OPTIONS") => ["BUDGET", "CONCENTRATION", "BUDGETCSV"],
    ("gwt-adv", "OPTIONS") => ["SCHEME", "ATS_PERCEL"],
    ("gwt-dsp", "OPTIONS") => ["XT3D_OFF", "XT3D_RHS", "EXPORT_ARRAY_ASCII"],
    ("gwt-mst", "OPTIONS") => ["SAVE_FLOWS", "FIRST_ORDER_DECAY", "ZERO_ORDER_DECAY", "SORPTION", "SORBATE", "EXPORT_ARRAY_ASCII"],
    ("gwt-ist", "OPTIONS") => [
        "SAVE_FLOWS", "BUDGET", "BUDGETCSV", "SORPTION", "FIRST_ORDER_DECAY", "ZERO_ORDER_DECAY", "CIM", "SORBATE",
        "EXPORT_ARRAY_ASCII",
    ],
    ("gwt-ssm", "OPTIONS") => ["PRINT_FLOWS", "SAVE_FLOWS"],
    ("gwt-fmi", "OPTIONS") => ["SAVE_FLOWS", "FLOW_IMBALANCE_CORRECTION"],
    ("gwt-cnc", "OPTIONS") => _STRESS_OPTIONS,
    ("gwt-src", "OPTIONS") => [_STRESS_OPTIONS; "HIGHEST_SATURATED"],
    ("utl-spc", "OPTIONS") => ["PRINT_INPUT", "TS6"],
    ("utl-spca", "OPTIONS") => ["READASARRAYS", "PRINT_INPUT", "TAS6"],
    ("exg-gwtgwt", "OPTIONS") => [
        "GWFMODELNAME1", "GWFMODELNAME2", "AUXILIARY", "AUX", "BOUNDNAMES", "PRINT_INPUT", "PRINT_FLOWS", "SAVE_FLOWS",
        "ADV_SCHEME", "DSP_XT3D_OFF", "DSP_XT3D_RHS", "OBS6",
    ],
    ("sln-ims", "OPTIONS") => ["PRINT_OPTION", "COMPLEXITY", "NO_PTC", "CSV_OUTER_OUTPUT", "CSV_INNER_OUTPUT", "ATS_OUTER_MAXIMUM_FRACTION"],  # T6.2: NO_PTC; T6.17: CSV; T6.16: ATS
    ("sln-ims", "NONLINEAR") => [
        "OUTER_DVCLOSE", "OUTER_MAXIMUM", "UNDER_RELAXATION", "UNDER_RELAXATION_GAMMA",
        "UNDER_RELAXATION_THETA", "UNDER_RELAXATION_KAPPA", "UNDER_RELAXATION_MOMENTUM", "LINEAR_SOLVER",
        # Backtracking (also implied by COMPLEXITY COMPLEX, backtracking_number = 20):
        # applied since T6.2a (src/solver/backtracking.jl).
        "BACKTRACKING_NUMBER", "BACKTRACKING_TOLERANCE", "BACKTRACKING_REDUCTION_FACTOR",
        "BACKTRACKING_RESIDUAL_LIMIT",
    ],
    ("sln-ims", "LINEAR") => [
        "INNER_MAXIMUM", "INNER_DVCLOSE", "INNER_RCLOSE", "LINEAR_ACCELERATION", "RELAXATION_FACTOR",
        "PRECONDITIONER_LEVELS", "PRECONDITIONER_DROP_TOLERANCE", "NUMBER_ORTHOGONALIZATIONS",
        "SCALING_METHOD", "REORDERING_METHOD", "RED_BLACK_ORDERING",
    ],
)

"""
    SUPPORTED_VALUES

Values accepted with `strict = true` for options whose value selects a method, per
`(DFN name, TAG)`. Other values are "unsupported: <ftype> <TAG> <value>".
"""
const SUPPORTED_VALUES = Dict{Tuple{String, String}, Vector{String}}(
    ("sln-ims", "UNDER_RELAXATION") => ["NONE", "SIMPLE", "COOLEY", "DBD"],  # T2.8
    ("sln-ims", "SCALING_METHOD") => ["NONE", "DIAGONAL", "L2NORM"],         # T2.7; L2NORM T6.18
    ("sln-ims", "REORDERING_METHOD") => ["NONE", "RCM", "MD"],                # RCM, MD: no effect (Info), T6.18
    ("sln-ims", "LINEAR_SOLVER") => ["DEFAULT", "LINEAR"],
)

"""
    SUPPORTED_FEATURES

Model features beyond options accepted with `strict = true` (names as in the `requires`
field of `validation/examples.toml`). Supported: `:disv`, `:disu` (DISV6 / DISU6 grids,
T6.4), `:convertible` (NPF ICELLTYPE /= 0 in an active cell) and `:convertible_storage`
(STO ICONVERT /= 0 with a transient period), T6.1. Features not in the set are rejected:

- `:newton`: NEWTON in the model name file (supported since T6.2);
- `:multi_model`: more than one model (supported since T6.6; T6.15: in several solutions too);
- `:exchange`: GWF6-GWF6 exchanges (supported since T6.6);
- `:multi_solution`: more than one solution (supported since T6.15, without exchanges between
  the solutions);
- `:timeseries`: list values given as TS6 time-series names, or TIMEARRAYSERIES arrays
  (supported since T6.3);

HPC6 files are options and are rejected through `SUPPORTED_OPTIONS`; TVK6 and TVS6 are
supported since T6.12, ATS6 (`ATS6 FILEIN ...` in TDIS) since T6.16.
"""
const SUPPORTED_FEATURES = Set{Symbol}([:timeseries, :disv, :disu, :convertible, :convertible_storage, :newton, :multi_model, :exchange, :multi_solution])

"""
    check_options(o::OptionSet, dfn_name, ftype, ctx)

With strict loading: throw "unsupported: <ftype> option <TAG> (<context>)" for the first
tag of `o` that is not in `SUPPORTED_OPTIONS[(dfn_name, o.block)]`. T6.22: `FILEIN` and
`FILEOUT` alone on a line (keywords of a file record that `read_options` accepts, as MF6
does) have no effect and are supported wherever the block has them.
"""
# Record members that may start a line alone (LoadMf6File.f90 `parse_record_tag` loads the
# tag by itself): `FILEIN`/`FILEOUT` (T6.22) have no effect; OC `PRINT_FORMAT` and
# `FORMAT` none either (OutputControl.f90 `source_options` sets a print format only with
# COLUMNS, WIDTH, DIGITS and FORMAT); name file `UNDER_RELAXATION` acts only with NEWTON
# (gwf.f90 `gwf_nur`), also on another line (T6.23).
const _MEMBERS_ALONE = ("FILEIN", "FILEOUT", "PRINT_FORMAT", "FORMAT", "UNDER_RELAXATION")

function check_options(o::OptionSet, dfn_name::AbstractString, ftype::AbstractString, ctx::AbstractString)
    isempty(o.tags) && return nothing
    ok = get(SUPPORTED_OPTIONS, (String(dfn_name), o.block), String[])
    for t in o.tags
        t in _MEMBERS_ALONE && continue
        t in ok || unsupported(o.file, "$ftype option $t ($ctx)")
    end
    return nothing
end

"""
    check_value(file, dfn_name, ftype, tag, value, ctx)

With strict loading: throw "unsupported: <ftype> <TAG> <value>" when `value` is not in
`SUPPORTED_VALUES[(dfn_name, tag)]` (no entry: any value is supported).
"""
function check_value(file, dfn_name::AbstractString, ftype::AbstractString, tag::AbstractString, value::AbstractString, ctx::AbstractString)
    ok = get(SUPPORTED_VALUES, (String(dfn_name), String(tag)), nothing)
    (isnothing(ok) || uppercase(value) in ok) && return nothing
    return unsupported(file, "$ftype $tag $(uppercase(value)) ($ctx)")
end

"""
    check_feature(file, feature::Symbol, what)

With strict loading: throw "unsupported: <what>" when `feature` is not in
`SUPPORTED_FEATURES`.
"""
function check_feature(file, feature::Symbol, what::AbstractString)
    feature in SUPPORTED_FEATURES && return nothing
    return unsupported(file, what)
end
