# Keyword blocks (OPTIONS, DIMENSIONS, TIMING) of MF6 input files read through the DFN
# schema (host only).
#
# Ports how MF6's input data model reads a block of tagged values
# (LoadMf6File.f90 `parse_block`, `parse_record_tag`, `load_tag`, `load_keyword_type`,
# `load_string_type`, `load_io_tag`, `load_auxvar_names`, `load_integer_type`,
# `load_double_type`; DefinitionSelect.f90 `get_param_definition_type`,
# `split_record_dfn_tag2`):
# - Each line starts with a tag, the upper-case name of a DFN variable of the block; an
#   unknown tag is an error ('Input file tag not found: "X" in block "OPTIONS".').
# - KEYWORD: present means true. STRING: the next word, in upper case unless the DFN says
#   preserve_case; `AUXILIARY` (shape `naux`) takes all words after it (`urdaux`, `AUX` is
#   an alias). INTEGER / DOUBLE: the next word as a Fortran number. A DFN `valid` list is
#   checked ("Unrecognized input value for X option.").
# - A tag that is the first member of a DFN record (`REWET WETFCT 1.0 IWETIT 1 IHDWET 0`,
#   `TS6 FILEIN name`, `INNER_RCLOSE 1e-6 STRICT`, `HEAD PRINT_FORMAT COLUMNS 10 ...`)
#   reads the record's other members in order: a keyword member must be the next word, a
#   tagged value member is its tag then the value, an untagged one the value alone, and a
#   nested record (OC `formatrecord`) its own members. Members may be missing at the end
#   of the line (T6.21: `parse_record_tag` stops at a tag that is not there), but a tag
#   without its number is `ReadScalarError`. When several records start with the same tag (OC `HEAD FILEOUT`
#   and `HEAD PRINT_FORMAT`), the second word selects the record. A FILEIN name may be
#   given more than once (several TS6 files); the names are collected in order. T6.22: a
#   FILEIN or FILEOUT name missing at the end of the line is '' (`load_io_tag`), which
#   the reader then cannot open (MF6's `openfile` error); a keyword alone on a line is
#   just that keyword (`FILEIN`, `FILEOUT`: no effect), as in `parse_record_tag`. T6.23:
#   also a record member that is a value (OC `FORMAT` alone is ''); a member followed by
#   a word that is no tag of the block is 'Input file tag not found', and so is a nested
#   record without its first tag (`HEAD PRINT_FORMAT`).
# - A value given twice keeps the first (T6.22 review: each `load_*_type` adds a new entry
#   to the memory store with `mem_allocate`, and `mem_setptr` finds the first; mf6 6.8.2
#   writes `HEAD FILEOUT a.hds` of `a.hds` then `b.hds`, and reads `NROW 1` of `NROW 1`
#   then `NROW 3`). The second value is still read (a bad number is an error).
# - Words after the values a tag needs are ignored (trailing comments).
#
# The result is an `OptionSet`: the values by DFN variable name, plus the tags in input
# order for the support checks of the loader (`check_options`, src/input/supported.jl).

"""
    OptionSet

The values of one keyword block (`read_options`): `values` maps DFN variable names
(lower case) to `true` (keywords), a `String`, `Int`, `Float64`, a `Vector{String}`
(AUXILIARY names; FILEIN names); `lines` maps the tag of each line (upper case, as
written: `"TS6"`, `"XT3D"`) to its line, in input order (`tags`). `file` and `block`
name where it was read.
"""
struct OptionSet
    file::String
    block::String
    values::Dict{String, Any}
    tags::Vector{String}
    lines::Vector{InputLine}
end

OptionSet(file::AbstractString, block::AbstractString) =
    OptionSet(String(file), String(block), Dict{String, Any}(), String[], InputLine[])

Base.show(io::IO, o::OptionSet) = print(io, "OptionSet(", o.block, ": ", join(o.tags, ", "), ")")

"""
    option(o::OptionSet, name, default)

The value of DFN variable `name` (lower case), or `default` when it was not given.
"""
option(o::OptionSet, name::AbstractString, default) = get(o.values, name, default)

"""
    has_option(o::OptionSet, name) -> Bool

Whether DFN variable `name` (lower case) was given.
"""
has_option(o::OptionSet, name::AbstractString) = haskey(o.values, name)

"""
    option_line(o::OptionSet, tag) -> Union{InputLine, Nothing}

The first line whose first word is `tag` (upper case), the one whose value is used, or
`nothing`; with `last = true` the last such line.
"""
function option_line(o::OptionSet, tag::AbstractString; last::Bool = false)
    i = last ? findlast(==(tag), o.tags) : findfirst(==(tag), o.tags)
    return isnothing(i) ? nothing : o.lines[i]
end

# T9.1: options with their own message for a value that is not `valid` (tsp-adv.f90,
# gwt-mst.f90 and gwt-ist.f90 `source_options`).
const _VALUE_MESSAGES = Dict(
    "scheme" => "Unknown scheme, must be \"UPSTREAM\", \"CENTRAL\", \"TVD\" or \"UTVD\"",
    "sorption" => "Unknown sorption type was specified. Sorption must be specified as LINEAR, FREUNDLICH, or LANGMUIR.",
)

# T6.21: a number missing at the end of the line is MF6's `ReadScalarError` (`load_tag`
# reads it with GetInteger/GetDouble; the keywords are upper case in MF6's line).
function _dfn_value(l::InputLine, v::DfnVariable, i::Int, block::AbstractString)
    if v.type === :integer
        return get_int(l, i; name = uppercase(v.name), block, caps = true)
    elseif v.type === :double
        return get_double(l, i; name = uppercase(v.name), block, caps = true)
    elseif v.type === :string
        # T6.21: a missing word is '' (`GetString`); what that gives is up to the reader
        # (an unset TDIS6, a value not in `valid`).
        t = something(token(l, i), "")
        s = v.preserve_case ? String(t) : uppercase(t)
        if !isempty(v.valid) && !(lowercase(s) in v.valid)
            input_error(l, get(_VALUE_MESSAGES, v.name, "Unrecognized input value for $(uppercase(v.name)) option."))
        end
        return s
    end
    throw(ArgumentError("variable $(v.name) of type $(v.type) is not a scalar"))
end

# Whether the second member of record `r` is a keyword or a tagged value (its tag is the
# second word, `split_record_dfn_tag2`), not an untagged value (IMS `NO_PTC ALL`).
function _second_is_tag(db::DfnBlock, r::DfnVariable)
    length(r.members) >= 2 || return false
    m = dfn_variable(db, r.members[2])
    return !isnothing(m) && (m.type === :keyword || m.type === :record || m.tagged)
end

_record_error(l::InputLine, block, tag) =
    input_error(l, "\"$block\" block input record that includes keyword \"$tag\" is not properly formed.")

# T6.22 review: a value given twice keeps the first (the memory store, header).
_set_first!(vals, name, x) = (haskey(vals, name) || (vals[name] = x); nothing)

function _set_value!(vals, v::DfnVariable, x, filein::Bool)
    if filein
        push!(get!(() -> String[], vals, v.name)::Vector{String}, x)
    else
        _set_first!(vals, v.name, x)
    end
    return nothing
end

# Read the members `names` of a record from word `p` of `l`; returns the next word index.
# T6.21, LoadMf6File.f90 `parse_record_tag`: the record ends where the line ends (a tag
# that is not there, `tag == ''`, ends the loop without an error, also for members that are
# not optional); a tag without its number is `ReadScalarError` (`load_tag`). A nested record (OC `formatrecord`) is read the
# same way.
function _read_members!(vals, db::DfnBlock, names, l::InputLine, p::Int, tag)
    filein = false
    io = false
    for m in names
        mv = dfn_variable(db, m)
        isnothing(mv) && throw(ArgumentError("record member $m is not a variable of block $(db.name)"))
        w = keyword(l, p)
        if mv.type === :keyword
            if w == uppercase(m)
                m == "filein" && (filein = true)
                m in ("filein", "fileout") && (io = true)
                m in ("filein", "fileout") || (vals[m] = true)
                p += 1
            elseif mv.optional
                continue
            elseif isempty(w)
                break
            else
                input_error(l, "Expecting record input tag \"$(uppercase(m))\" but instead found \"$w\".")
            end
        elseif mv.type === :record
            # T6.23, `parse_record_tag`: a nested record (OC `formatrecord`) starts with a
            # tag of the block; none at the end of the line is 'Input file tag not found:
            # ""' (`HEAD PRINT_FORMAT` alone).
            isnothing(dfn_variable(db, lowercase(w))) && input_error(l, "Input file tag not found: \"$w\" in block \"$(db.name)\".")
            p = _read_members!(vals, db, mv.members, l, p, tag)
        else
            if mv.tagged
                if w != uppercase(m)
                    isempty(w) && break
                    input_error(l, "Expecting record input tag \"$(uppercase(m))\" but instead found \"$w\".")
                end
                p += 1
            elseif isnothing(token(l, p)) && (mv.optional || mv.type === :string)
                # An untagged member at the end of the line. T6.22, LoadMf6File.f90
                # `parse_io_tag`/`load_io_tag`: a FILEIN or FILEOUT name is '' (GetString),
                # which the reader then tries to open (`openfile`).
                if !io
                    mv.optional && break
                    _record_error(l, db.name, tag)
                end
            end
            _set_value!(vals, mv, _dfn_value(l, mv, p, db.name), filein)
            p += 1
        end
    end
    return p
end

"""
    read_options(b::Union{InputBlock, Nothing}, dfn::DfnDefinition; file = "") -> OptionSet

Read a block of tagged values (OPTIONS, DIMENSIONS, TIMING, ...) of a file with
definition `dfn` the way MF6's input data model does (rules in the header of
`options.jl`). `b = nothing` (an absent optional block) gives an empty set.
"""
function read_options(b::Union{InputBlock, Nothing}, dfn::DfnDefinition; file::AbstractString = "")
    isnothing(b) && return OptionSet(file, "")
    o = OptionSet(isempty(file) ? b.header.file : file, b.name)
    db = dfn_block(dfn, b.name)
    isnothing(db) && input_error(b, "block $(b.name) is not part of a $(dfn.name) file")
    for l in b.lines
        tag = keyword(l, 1)
        name = tag == "AUX" ? "auxiliary" : lowercase(tag)
        v = dfn_variable(db, name)
        isnothing(v) && input_error(l, "Input file tag not found: \"$tag\" in block \"$(b.name)\".")
        push!(o.tags, tag)
        push!(o.lines, l)
        if v.in_record
            # parse_record_tag: the records whose first member is this tag; the second
            # word selects one when there are several.
            recs = filter(r -> r.type === :record && !r.in_record && !isempty(r.members) && r.members[1] == v.name, db.variables)
            w2 = keyword(l, 2)
            # T6.21, LoadMf6File.f90 `parse_record_tag`: without a second word the line is
            # the tag alone (`load_tag`): a keyword (OC `HEAD`, `TS6`; T6.22: also a member
            # keyword such as `FILEIN` or `FILEOUT`, which starts no record; T6.23: OC
            # `PRINT_FORMAT`, name file `UNDER_RELAXATION`), or a value (T6.23: OC `FORMAT`
            # is '', `COLUMNS` without its number `ReadScalarError`).
            if isempty(w2)
                if v.type === :keyword
                    o.values[v.name] = true
                else
                    _set_first!(o.values, v.name, _dfn_value(l, v, 2, b.name))
                end
                continue
            end
            # T6.23: a member that starts no record looks up its second word as a tag of
            # the block (`get_param_definition_type`: OC `FORMAT GENERAL`, `COLUMNS 10`).
            if isempty(recs) && isnothing(dfn_variable(db, lowercase(w2)))
                input_error(l, "Input file tag not found: \"$w2\" in block \"$(b.name)\".")
            end
            if v.type === :keyword && !isempty(recs) && all(r -> _second_is_tag(db, r), recs)
                # A second word that is not the tag of a record's second member
                # (`split_record_dfn_tag2`) is looked up as a tag of the block ('Input file
                # tag not found').
                if !any(r -> r.members[2] == lowercase(w2), recs) && isnothing(dfn_variable(db, lowercase(w2)))
                    input_error(l, "Input file tag not found: \"$w2\" in block \"$(b.name)\".")
                end
            end
            if length(recs) > 1
                recs = filter(r -> length(r.members) >= 2 && r.members[2] == lowercase(w2), recs)
            end
            isempty(recs) && _record_error(l, b.name, tag)
            r = recs[1]
            if v.type === :keyword
                o.values[v.name] = true
                p = 2
            else
                # a value as the first member: INNER_RCLOSE 1e-6 STRICT (T6.21: without
                # the value, `ReadScalarError`)
                _set_first!(o.values, v.name, _dfn_value(l, v, 2, b.name))
                p = 3
            end
            _read_members!(o.values, db, r.members[2:end], l, p, tag)
        elseif v.type === :keyword
            o.values[v.name] = true
        elseif v.type === :string && v.shape == "(naux)"
            haskey(o.values, v.name) && input_error(l, "auxiliary variables already specified; auxiliary variables must be specified on one line in the options block")
            names = String[]
            for t in Iterators.drop(eachtoken(l), 1)
                ncodeunits(t) <= LENAUXNAME || input_error(l, "auxiliary variable name \"$t\" is longer than $LENAUXNAME characters")
                push!(names, uppercase(t))
            end
            o.values[v.name] = names
        elseif v.type in (:integer, :double, :string)
            _set_first!(o.values, v.name, _dfn_value(l, v, 2, b.name))
        else
            input_error(l, "$tag of type $(v.type) cannot be read in block $(b.name)")
        end
    end
    return o
end

"""
    read_options(f::InputFile, block) -> OptionSet

Read the keyword block `block` (`"OPTIONS"`, `"DIMENSIONS"`) of `f` (read with its DFN
definition); empty when the block is absent.
"""
function read_options(f::InputFile, block::AbstractString)
    isnothing(f.dfn) && throw(ArgumentError("read_options: $(f.path) was read without a DFN definition"))
    return read_options(find_block(f, block), f.dfn; file = f.path)
end
