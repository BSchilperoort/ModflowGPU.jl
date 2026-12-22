# Observation input (OBS6 files) on the host (T6.7).
#
# Ports src/Utilities/Observation/:
# - Obs.f90 `read_obs_options` (OPTIONS: DIGITS, PRINT_INPUT), `read_obs_blocks`
#   (`CONTINUOUS FILEOUT fname [BINARY]` blocks, one output file each; a file named twice
#   is an error), `define_fmts`;
# - Observe.f90 `ConstructObservation` (name and type: the first two words in upper case,
#   the name cut to LENOBSNAME = 40 characters; the rest of the line is the ID string);
# - the ID processors: gwf-obs.f90 `gwf_process_head_drawdown_obs_id` (one cellid),
#   `gwf_process_intercell_obs_id` (two cellids; the connection is checked when the model
#   is built), Obs.f90 `DefaultObsIdProcessor` (package observations: a cellid, or a
#   boundary name when the first word is not an integer); DiscretizationBase.f90
#   `noder_from_string`, Dis.f90 `nodeu_from_string` (cells outside the grid or the active
#   domain are errors).
# The observation types each owner supports (`*_df_obs`) are `OBS_TYPES`.

"""
    OBSNODATA

The value MF6 writes for a package observation that matches no boundary in the time step
(`DNODATA`, 3.0e30), e.g. a cell without a record of the package, or `TO-MVR` without a
mover.
"""
const OBSNODATA = 3.0e30

# ConstantsModule: LENOBSNAME, LENBOUNDNAME.
const LENOBSNAME = 40

"""
    ObsEntry

One observation of an OBS6 file (Observe.f90 `ObserveType`): `name` and `type` in upper
case (`"H1"`, `"HEAD"`), `idstring` (the ID string as written, for messages), `cells`
(user nodes: one cell, two for `FLOW-JA-FACE`, none for a boundary name), `boundname`
(upper case; `""` for a cellid), and the `file` and `line` it was read from.
"""
struct ObsEntry
    name::String
    type::String
    idstring::String
    cells::Vector{Int}
    boundname::String
    file::String
    line::Int
end

"""
    ObsOutputSpec

One `CONTINUOUS FILEOUT` block: the output `file` (as written, relative to the simulation
directory), `binary` (BINARY keyword) and its `observations` (`ObsEntry`) in input order,
which is the column order of the output.
"""
struct ObsOutputSpec
    file::String
    binary::Bool
    observations::Vector{ObsEntry}
end

"""
    ObsSpec

An OBS6 file (model or package observations): `file`, `digits` (DIGITS; 0 = MF6's
default, all digits of the value), `print_input` and the `outputs` (`ObsOutputSpec`, one
per CONTINUOUS block, in file order).
"""
struct ObsSpec
    file::String
    digits::Int
    print_input::Bool
    outputs::Vector{ObsOutputSpec}
end

Base.show(io::IO, o::ObsSpec) = print(
    io, "ObsSpec(\"", o.file, "\", ", sum(x -> length(x.observations), o.outputs; init = 0), " observation(s) in ",
    length(o.outputs), " file(s))",
)

"""
    OBS_TYPES

The observation types of each owner (`*_df_obs`): `:GWF` for the model (gwf-obs.f90
`gwf_obs_df`: `HEAD`, `DRAWDOWN`, `FLOW-JA-FACE`), `:GWT` for a GWT model, and the stress packages by kind
(`chd_df_obs`, `wel_df_obs`, ...). `TO-MVR` is accepted and gives `OBSNODATA`, since
MVR is not supported; `WEL-REDUCTION` gives it without AUTO_FLOW_REDUCE.
"""
const OBS_TYPES = Dict{Symbol, Vector{String}}(
    :GWF => ["HEAD", "DRAWDOWN", "FLOW-JA-FACE"],
    :CHD => ["CHD"],
    :WEL => ["WEL", "TO-MVR", "WEL-REDUCTION"],
    :DRN => ["DRN", "TO-MVR"],
    :RIV => ["RIV", "TO-MVR"],
    :GHB => ["GHB", "TO-MVR"],
    :RCH => ["RCH"],
    :EVT => ["EVT"],
    # T6.6: GWF-GWF exchanges (exg-gwfgwf.f90 `gwf_gwf_df_obs`).
    :GWFGWF => ["FLOW-JA-FACE"],
    # T9.1: GWT models (tsp-obs.f90 `tsp_obs_df`), CNC, SRC (`cnc_df_obs`, `src_df_obs`) and
    # GWT-GWT exchanges (exg-gwtgwt.f90 `gwt_gwt_df_obs`).
    :GWT => ["CONCENTRATION", "FLOW-JA-FACE"],
    :CNC => ["CNC"],
    :SRC => ["SRC", "TO-MVR"],
    :GWTGWT => ["FLOW-JA-FACE"],
)

# The owners whose ID strings are those of a model, and of an exchange.
const _OBS_MODELS = (:GWF, :GWT)
const _OBS_EXCHANGES = (:GWFGWF, :GWTGWT)

# exg-gwfgwf.f90 `gwf_gwf_process_obsID`: `read(string, '(i10)', iostat=istat)`, an
# optional sign and digits in the first 10 characters (T6.20).
_obs_i10(t::AbstractString) = (v = _parse_digits(first(t, 10)); (isnothing(v) || abs(v) > typemax(Int32)) ? nothing : v)

# Dis.f90 (Disv.f90, Disu.f90) `nodeu_from_string` (urword ncode 2) for the cellid at word
# `i` of `words`: the user node, or MF6's error. T6.21: a word missing at the end of the ID
# string is 0 (URWORD's legacy rule), which MF6 then reports as outside of the grid, with
# the ID string (`idstring`, `_obs_idstring`). A
# cell outside the active domain: DiscretizationBase.f90 `noder_from_string`, or, for a
# package observation (`pkg`, a cellid or a boundary name), `DefaultObsIdProcessor`'s
# "Error reading data from ID string".
function _obs_cellid(words, i, g::GridDims, idom, l::InputLine, idstring::AbstractString; pkg::Bool = false)
    nd = length(g.mshape)
    c = zeros(Int, nd)
    for d in 1:nd
        t = i + d - 1 <= length(words) ? words[i + d - 1] : nothing
        isnothing(t) && continue
        v = parse_int(t)
        isnothing(v) && input_error(l, _conversion_error(t, "an integer"))
        c[d] = v
    end
    msg = _nodeu_error(g, c, idstring)
    isnothing(msg) || throw(MF6InputError(l.file, l.line, msg))
    n = user_node(g, c)
    pkg && idom[n] <= 0 && input_error(l, "Error reading data from ID string")
    idom[n] > 0 || input_error(l, "Cell is outside active grid domain: $(_shape_string(c))")
    return n
end

# Observe.f90 `ConstructObservation`: the ID string is the line after the type word
# (`defLine(istop + 1:len_trim(defLine))`, here without the blanks around it); when nothing
# follows the type, `istart = istop` makes it the last character of the line, the last
# letter of the type in upper case (T6.21: so `H1 HEAD` reads the cellid "D", and a
# package observation `Q1 WEL` the boundary name "L").
function _obs_idstring(l::InputLine, typeword::SubString{String})
    s = typeword.string
    stop = typeword.offset + ncodeunits(typeword)
    e = l.text.offset + ncodeunits(l.text)
    rest = strip(==(' '), SubString(s, nextind(s, stop), e))
    isempty(rest) || return String(rest)
    return uppercase(string(last(typeword)))
end

# The messages of `nodeu_from_string` for cellid `c` (nothing when it is in the grid).
function _nodeu_error(g::GridDims, c, idstring)
    s = g.mshape
    parts = String[]
    if length(s) == 3
        (1 <= c[1] <= s[1]) || push!(parts, "Layer number in list ($(c[1])) is outside of the grid.")
        (1 <= c[2] <= s[2]) || push!(parts, "Row number in list ($(c[2])) is outside of the grid.")
        (1 <= c[3] <= s[3]) || push!(parts, "Column number in list ($(c[3])) is outside of the grid.")
    elseif length(s) == 2
        (1 <= c[1] <= s[1]) || push!(parts, "Layer number in list ($(c[1])) is outside of the grid.")
        (1 <= c[2] <= s[2]) || push!(parts, "Cell2d number in list ($(c[2])) is outside of the grid.")
    end
    valid = all(d -> 1 <= c[d] <= s[d], eachindex(s))
    valid && return nothing
    # GeomUtil.f90 `get_node`: -1 for indices outside the grid; DISU the node itself.
    nodeu = length(s) == 1 ? c[1] : -1
    push!(parts, "Node number in list ($nodeu) is outside of the grid. Cell number cannot be determined in line '$(strip(==(' '), idstring))'.")
    return join(parts, " ")
end

"""
    read_obs_file(path, owner, dis; simdir = dirname(path), file = path) -> ObsSpec

Read the OBS6 file `path` of `owner` (`:GWF` or `:GWT` for the model, `:GWFGWF` or
`:GWTGWT` for an exchange (T6.6: `cells` holds the exchange number), else the package kind, e.g. `:GHB`) on
the grid of `dis` (Obs.f90 `obs_ar`): the OPTIONS block (DIGITS, PRINT_INPUT),
then CONTINUOUS blocks, one output file each. Each observation's type must be one of
`OBS_TYPES[owner]` and its ID string a cellid of an active cell (two for
`FLOW-JA-FACE`); package observations may name a boundary instead (BOUNDNAMES). Errors
are `MF6InputError`s with MF6's messages where it has one. `file` is the name kept in
the spec (the loader passes it as written in the input).
"""
function read_obs_file(
        path::AbstractString, owner::Symbol, dis::AbstractDisSpec; simdir::AbstractString = dirname(path),
        file::AbstractString = path,
    )
    f = read_input_file(path; ftype = "OBS6", simdir)
    digits = 0
    print_input = false
    ob = find_block(f, "OPTIONS")
    seen_digits = false
    if !isnothing(ob)
        for l in ob.lines
            k = keyword(l, 1)
            if k == "DIGITS"
                seen_digits && input_error(l, "Error in OBS input: DIGITS has already been defined")
                seen_digits = true
                d = get_int(l, 2; name = "DIGITS", block = ob.name, caps = true)
                d < 0 && input_error(l, "Error in OBS input: Invalid value for DIGITS option")
                digits = d == 0 ? 0 : clamp(d, 2, 16)
            elseif k == "PRINT_INPUT"
                print_input = true
            else
                input_error(l, "Error in OBS input: Unrecognized option: $k")
            end
        end
    end
    g = grid_dims(dis)
    idom = idomain_user(dis)
    types = OBS_TYPES[owner]
    outputs = ObsOutputSpec[]
    for b in f.blocks
        b.name == "CONTINUOUS" || continue
        # Obs.f90 read_obs_blocks (FILEOUT checked by the block parser).
        fname = String(b.suffix[2])
        any(o -> o.file == fname, outputs) && input_error(b, "OBS outfile \"$fname\" is provided more than once.")
        binary = length(b.suffix) >= 3 && uppercase(b.suffix[3]) == "BINARY"
        _check_fileout(simdir, fname; binary, at = b.header)  # T6.22: opened here (openfile)
        entries = ObsEntry[]
        for l in b.lines
            words = tokens(l)
            length(words) < 2 && input_error(l, "Error reading observation: name and type expected")
            name = uppercase(words[1])
            name = first(name, LENOBSNAME)
            type = uppercase(words[2])
            type in types || input_error(l, "Observation type not found: $type")
            idstring = _obs_idstring(l, words[2])
            idw = collect(eachtoken(idstring))
            cells = Int[]
            boundname = ""
            if owner in _OBS_MODELS
                push!(cells, _obs_cellid(idw, 1, g, idom, l, idstring))
                type == "FLOW-JA-FACE" && push!(cells, _obs_cellid(idw, 1 + length(g.mshape), g, idom, l, idstring))
            elseif owner in _OBS_EXCHANGES && !isnothing(_obs_i10(idw[1]))
                # T6.6, exg-gwfgwf.f90 `gwf_gwf_process_obsID`: the exchange number (checked
                # against NEXG by the loader, `gwf_gwf_rp_obs`), or a boundary name. T6.20:
                # MF6 reads it with the format `(i10)`, not list-directed: digits only.
                push!(cells, _obs_i10(idw[1]))
            elseif owner in _OBS_EXCHANGES || (isnothing(parse_int(idw[1])) && !is_null_value(idw[1]))
                # DefaultObsIdProcessor: not an integer, a boundary name (upper case); the
                # same for an exchange ID that is not an `(i10)` integer. T6.24: a null value
                # (`3*`) reads as an integer (`iostat` 0): a cellid, whose index MF6 leaves
                # undefined (`_obs_cellid`: `null_value_error`'s message).
                boundname = first(uppercase(idw[1]), LENOBSNAME)
            else
                push!(cells, _obs_cellid(idw, 1, g, idom, l, idstring; pkg = true))
            end
            push!(entries, ObsEntry(name, type, idstring, cells, boundname, l.file, l.line))
        end
        push!(outputs, ObsOutputSpec(fname, binary, entries))
    end
    return ObsSpec(String(file), digits, print_input, outputs)
end
