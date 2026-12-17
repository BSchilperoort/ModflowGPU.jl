# Tokenizer for MF6 text input (host only).
#
# Ports the line and word rules of MF6:
# - `u9rdcom` and `get_line` (src/Utilities/InputOutput.f90): a line is a comment when,
#   after leading blanks, commas and tabs, it starts with `#`, `!` or `//`; blank lines
#   are skipped. Comment characters later in a line are NOT special: MF6 splits them into
#   words like any other text, and the readers ignore the words after the values they
#   need ("Comments can also be placed at the end of some input lines, after the
#   required information", mf6io.pdf, "Block and Keyword Input").
# - `URWORD` (src/Utilities/InputOutput.f90): words are separated by blanks, commas and
#   tabs; a word starting with `'` or `"` ends at the next quote of the same kind (it may
#   hold blanks and commas, and the other kind of quote) and the quotes are removed; a
#   missing closing quote extends the word to the end of the line. Case is preserved in
#   the tokens; keywords are compared in upper case (`keyword`).
# - Numbers are read like Fortran list-directed `read(word, *)`, which URWORD uses for
#   `ncode` 2 and 3 (`parse_int`, `parse_double`), as mf6 6.8.2's Intel Fortran runtime
#   reads them (T6.20: an integer may be written as a real, which is truncated).
#
# Memory: a file is read into one `String`; each `InputLine` is a view of it (`text`),
# and its words are found on demand (`eachtoken`, no allocation) instead of being
# stored, so large array blocks cost little more than the file itself.

"""
    ModflowGPU.MF6InputError(file, line, msg)

An error in an MF6 input file, thrown by [`load_simulation`](@ref) (and so by
[`run_simulation`](@ref) and [`initialize`](@ref)) with MF6's message where MF6 has one.
`showerror` prints `file:line: msg` (`line = 0` when the error is not about a particular
line).

# Example
```jldoctest
julia> sprint(showerror, ModflowGPU.MF6InputError("model.dis", 12, "NLAY must be > 0"))
"MF6InputError: model.dis:12: NLAY must be > 0"
```
"""
struct MF6InputError <: Exception
    file::String
    line::Int
    msg::String
end

function Base.showerror(io::IO, e::MF6InputError)
    print(io, "MF6InputError: ", e.file)
    e.line > 0 && print(io, ":", e.line)
    return print(io, ": ", e.msg)
end

"""
    InputLine

One non-comment line of an MF6 input file: the line as read (`text`, a view of the file
contents without the line terminator), the file it was read from and its line number
(1-based). The words are not stored: `eachtoken(l)` iterates over them without
allocating, `tokens(l)` collects them, and `l[i]`, `length(l)`, `keyword(l, i)` find
them by scanning the line.
"""
struct InputLine
    text::SubString{String}
    file::String
    line::Int
end

InputLine(text::AbstractString, file::AbstractString, line::Integer) =
    InputLine(SubString(String(text)), String(file), Int(line))

Base.show(io::IO, l::InputLine) = print(io, "InputLine(", l.file, ":", l.line, ", ", repr(String(l.text)), ")")

"""
    input_error(l::InputLine, msg)

Throw an `MF6InputError` for line `l`, quoting the line.
"""
input_error(l::InputLine, msg::AbstractString) =
    throw(MF6InputError(l.file, l.line, string(msg, " (line: \"", strip(l.text), "\")")))

# ---------------------------------------------------------------------------------------
# Opening files (T6.22): InputOutput.f90 `openfile`
# ---------------------------------------------------------------------------------------

"""
    openfile_iostat(path, fname; status = "OLD") -> Int

The IOSTAT number with which mf6 6.8.2's Fortran `OPEN` (Intel runtime, Linux) fails to
open the file named `fname` in the input (`path` once resolved against the simulation
directory), or 0 when it opens. `status` is `"OLD"` (input files) or `"REPLACE"`
(output files). Checked with mf6 6.8.2: 43 for a blank name; OLD: 29 when there is no
such file, 9 when it may not be read (a directory opens, reading it fails); REPLACE: 29
when its directory does not exist, 30 when it is a directory, 9 when it may not be
written.
"""
function openfile_iostat(path::AbstractString, fname::AbstractString; status::AbstractString = "OLD")
    isempty(strip(fname)) && return 43
    if status == "OLD"
        ispath(path) || return 29
        return isdir(path) || isreadable(path) ? 0 : 9
    end
    isdir(path) && return 30
    d = dirname(abspath(path))
    isdir(d) || return 29
    return iswritable(d) && (!ispath(path) || iswritable(path)) ? 0 : 9
end

"""
    openfile_error(fname, iostat; status = "OLD", binary = false, at = nothing)

Throw MF6's error for a file its Fortran `OPEN` could not open (InputOutput.f90
`openfile`) as an `MF6InputError`: 'Could not open "fname". Specified file status OLD.
Specified file format FORMATTED. Specified file access SEQUENTIAL. Specified file action
READ. IOSTAT error number 29. STOP EXECUTION in subroutine openfile().' `fname` is the
name as given in the input, `iostat` from `openfile_iostat`,
`status` `"OLD"` (input, action READ) or `"REPLACE"` (output, action READWRITE), and
`binary` gives MF6's UNFORMATTED STREAM files (OpenSpec.f90 `FORM`, `ACCESS`). MF6's
message also names the Fortran unit ('on unit 1004'), an internal number that ModflowGPU
leaves out (differences.md, "Input errors"). `at` is where the file is named: an
`InputLine` (quoted as with `input_error`), the path of a file, or `nothing` (the file
itself).
"""
@noinline function openfile_error(
        fname::AbstractString, iostat::Integer; status::AbstractString = "OLD", binary::Bool = false, at = nothing,
    )
    form, access = binary ? ("UNFORMATTED", "STREAM") : ("FORMATTED", "SEQUENTIAL")
    action = status == "OLD" ? "READ" : "READWRITE"
    msg = "Could not open \"$(rstrip(fname))\". Specified file status $status. Specified file format $form. " *
        "Specified file access $access. Specified file action $action. IOSTAT error number $iostat. " *
        "STOP EXECUTION in subroutine openfile()."
    at isa InputLine && input_error(at, msg)
    throw(MF6InputError(isnothing(at) ? String(fname) : String(at), 0, msg))
end

"""
    check_openfile(path, fname; status = "OLD", binary = false, at = nothing)

T6.22: open the file named `fname` (resolved to `path`) as MF6's `openfile` would, and
throw its error (`openfile_error`) when that fails; returns `nothing` otherwise. The one
check made wherever ModflowGPU opens a file MF6 opens with `openfile` (input files,
OPEN/CLOSE files, FILEIN and FILEOUT names); keywords as in `openfile_error`.
"""
function check_openfile(
        path::AbstractString, fname::AbstractString; status::AbstractString = "OLD", binary::Bool = false, at = nothing,
    )
    iostat = openfile_iostat(path, fname; status)
    iostat == 0 || openfile_error(fname, iostat; status, binary, at)
    return nothing
end

# URWORD separators: blank, comma, tab.
@inline _is_separator(c::UInt8) = c == UInt8(' ') || c == UInt8(',') || c == UInt8('\t')
@inline _is_separator(c::Char) = c == ' ' || c == ',' || c == '\t'

"""
    EachToken

Iterator over the words of a line (`eachtoken`); yields `SubString{String}`s of the
underlying string.
"""
struct EachToken
    s::String
    first::Int  # first byte of the line
    last::Int   # last byte of the line
end

"""
    eachtoken(l::InputLine)
    eachtoken(text::AbstractString)

Iterate over the words of a line with MF6's `URWORD` rules (see the file header),
without allocating. Quoted words are returned without their quotes; an empty quoted word
(`''`) gives an empty token.
"""
eachtoken(l::InputLine) = eachtoken(l.text)
eachtoken(s::SubString{String}) = EachToken(s.string, s.offset + 1, s.offset + s.ncodeunits)
eachtoken(s::String) = EachToken(s, 1, ncodeunits(s))
eachtoken(s::AbstractString) = eachtoken(String(s))

Base.IteratorSize(::Type{EachToken}) = Base.SizeUnknown()
Base.eltype(::Type{EachToken}) = SubString{String}

# Bytes are compared as ASCII: separators and quotes are ASCII, and UTF-8 continuation
# bytes never equal an ASCII byte, so every word starts and ends on a character boundary.
@inline function Base.iterate(it::EachToken, i::Int = it.first)
    s = it.s
    n = it.last
    while i <= n && _is_separator(codeunit(s, i))
        i += 1
    end
    i > n && return nothing
    c = codeunit(s, i)
    if c == UInt8('\'') || c == UInt8('"')
        start = i + 1
        j = start
        while j <= n && codeunit(s, j) != c
            j += 1
        end
        # [start, j) is the word; a missing closing quote ends it at the line end.
        tok = j > start ? SubString(s, start, prevind(s, j)) : SubString(s, 1, 0)
        return tok, j + 1
    end
    j = i
    while j <= n && !_is_separator(codeunit(s, j))
        j += 1
    end
    return SubString(s, i, prevind(s, j)), j
end

"""
    tokenize_line(text) -> Vector{SubString{String}}

The words of one line (`collect(eachtoken(text))`). Comment characters are only special
at the start of a line (`is_comment_line`), so `tokenize_line("a # b")` returns
`["a", "#", "b"]`, as MF6 reads it.
"""
tokenize_line(text::AbstractString) = collect(eachtoken(text))

"""
    tokens(l::InputLine) -> Vector{SubString{String}}

The words of `l`, collected (allocates; use `eachtoken` to avoid that).
"""
tokens(l::InputLine) = collect(eachtoken(l))

"""
    ntokens(l::InputLine) -> Int

The number of words of `l` (scans the line).
"""
ntokens(l::InputLine) = count(_ -> true, eachtoken(l))

Base.length(l::InputLine) = ntokens(l)
Base.iterate(l::InputLine, s...) = iterate(eachtoken(l), s...)
Base.IteratorSize(::Type{InputLine}) = Base.SizeUnknown()
Base.eltype(::Type{InputLine}) = SubString{String}

"""
    token(l::InputLine, i) -> Union{SubString{String}, Nothing}

Word `i` of `l`, or `nothing` when the line has fewer words (scans the line).
"""
function token(l::InputLine, i::Integer)
    k = 0
    for t in eachtoken(l)
        k += 1
        k == i && return t
    end
    return nothing
end

function Base.getindex(l::InputLine, i::Integer)
    t = token(l, i)
    isnothing(t) && throw(BoundsError(l, i))
    return t
end

"""
    is_comment_line(text) -> Bool

Whether MF6 skips `text`: blank, or (after leading blanks, commas and tabs) starting with
`#`, `!` or `//` (`u9rdcom`).
"""
function is_comment_line(text::AbstractString)
    i = findfirst(!_is_separator, text)
    isnothing(i) && return true
    c = text[i]
    c == '#' && return true
    c == '!' && return true
    return c == '/' && startswith(SubString(text, i), "//")
end

# Byte version of is_comment_line on buf[a:b].
function _is_comment_bytes(buf::String, a::Int, b::Int)
    i = a
    while i <= b && _is_separator(codeunit(buf, i))
        i += 1
    end
    i > b && return true
    c = codeunit(buf, i)
    (c == UInt8('#') || c == UInt8('!')) && return true
    return c == UInt8('/') && i < b && codeunit(buf, i + 1) == UInt8('/')
end

"""
    read_input_lines(path) -> Vector{InputLine}

Read the non-comment lines of a text file (`u9rdcom`). The file is read into one string
and the lines are views of it. A trailing carriage return (CRLF files) is removed;
another carriage return in a line is an error, as in MF6's `get_line`. T6.22: a file
that cannot be opened is MF6's `openfile` error (`check_openfile`, named `fname`, at
`at`); a directory opens but cannot be read (`u9rdcom`'s message, without the unit).
"""
function read_input_lines(path::AbstractString; fname::AbstractString = path, at = nothing)
    check_openfile(path, fname; at)
    isdir(path) && throw(MF6InputError(String(path), 0, "u9rdcom: Could not read from unit:"))
    file = String(path)
    buf = read(file, String)
    n = ncodeunits(buf)
    lines = InputLine[]
    sizehint!(lines, count(==(UInt8('\n')), codeunits(buf)) + 1)
    i = 1
    lineno = 0
    while i <= n
        lineno += 1
        j = i
        cr = 0
        while j <= n && codeunit(buf, j) != UInt8('\n')
            codeunit(buf, j) == UInt8('\r') && (cr = j)
            j += 1
        end
        stop = j - 1
        if cr == stop && stop >= i
            stop -= 1
            cr = 0
            for k in i:stop
                codeunit(buf, k) == UInt8('\r') && (cr = k)
            end
        end
        cr > 0 && throw(MF6InputError(file, lineno, "isolated carriage return in line"))
        if !_is_comment_bytes(buf, i, stop)
            push!(lines, InputLine(SubString(buf, i, thisind(buf, stop)), file, lineno))
        end
        i = j + 1
    end
    return lines
end

"""
    keyword(l::InputLine, i) -> String

Word `i` of `l` in upper case (MF6 compares keywords in upper case, `URWORD` with
`ncode = 1`); `""` when the line has fewer words.
"""
function keyword(l::InputLine, i::Integer)
    t = token(l, i)
    return isnothing(t) ? "" : uppercase(t)
end

# Fortran list-directed reals: an exponent letter d/D/q/Q is the same as e/E, and an
# exponent may be written without a letter (`1.5+3`, `2.0-4`).
const _FORTRAN_EXPONENT = r"^([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d+)$"

# Julia accepts 0x/0b/0o prefixes (and hexadecimal floats); Fortran does not.
function _has_radix_prefix(s::AbstractString)
    i = firstindex(s)
    i <= lastindex(s) && s[i] in ('+', '-') && (i = nextind(s, i))
    i < lastindex(s) || return false
    return s[i] == '0' && s[nextind(s, i)] in ('x', 'X', 'b', 'B', 'o', 'O')
end

"""
    parse_double(s) -> Union{Float64, Nothing}

Parse a real number like Fortran's list-directed `read(s, *) r` (as `URWORD` with
`ncode = 3`) in mf6 6.8.2's runtime (Intel Fortran): also `1.0d0`, `1.0D-3`, `1.5+3`, an
exponent letter without digits (`1e`, `1.0d`: the exponent is 0), repeat counts (`2*1.5`
and `3*4*1.5` are 1.5; each count a 32-bit integer) and a slash that ends the read (`1.5/`); not `0x10`, not `1.0e+`. A value below
the smallest subnormal is 0, one above `floatmax` is not a number (as in MF6). Returns
`nothing` when `s` is not a number.
"""
function parse_double(s::AbstractString)
    _has_radix_prefix(s) && return nothing
    v = tryparse(Float64, s)
    isnothing(v) || return v
    return _list_real(strip(s))
end

# Intel Fortran list-directed real (checked with mf6 6.8.2, T6.20): mantissa, then an
# exponent letter d/D/e/E/q/Q with an optional exponent (a sign needs digits), or a signed
# exponent without a letter.
const _LIST_REAL = r"^([+-]?(?:\d+\.?\d*|\.\d+))(?:[eEdDqQ]([+-]?\d+)?|([+-]\d+))?$"

# The value of the word `s` in a list-directed read: the text before a slash (which ends
# the read) without its repeat counts (`r*`; T6.23 review: also several, `r*m*c`, each an
# optionally signed integer, as mf6 6.8.2 reads a word of a list record); `nothing` for a
# null value (`r*`, `/`), which leaves MF6's variable undefined.
function _list_value(s::AbstractString)
    i = findfirst('/', s)
    t = isnothing(i) ? s : SubString(s, firstindex(s), prevind(s, i))
    while true
        k = findfirst('*', t)
        isnothing(k) && break
        r = SubString(t, firstindex(t), prevind(t, k))
        c = isempty(r) || _has_radix_prefix(r) ? nothing : tryparse(Int, r)
        # A count beyond a 32-bit integer is an error (mf6 6.8.2).
        (!isnothing(c) && typemin(Int32) <= c <= typemax(Int32)) || return nothing
        t = SubString(t, nextind(t, k))
    end
    return isempty(t) ? nothing : t
end

"""
    is_null_value(s) -> Bool

T6.24: whether the word `s` is a null value of a Fortran list-directed read (mf6 6.8.2's
Intel runtime, as URWORD and `read(word, *)` read it): repeat counts without a value
(`3*`, `2*3*`; each count a 32-bit integer) or nothing before a slash (`/`, `3*/`). The
read succeeds and leaves the variable as it was: MF6 keeps the previous value where the
variable has one, and its value is undefined elsewhere (`null_value_error`).
"""
function is_null_value(s::AbstractString)
    i = findfirst('/', s)
    t = isnothing(i) ? s : SubString(s, firstindex(s), prevind(s, i))
    while true
        k = findfirst('*', t)
        isnothing(k) && return isempty(t)
        r = SubString(t, firstindex(t), prevind(t, k))
        c = isempty(r) || _has_radix_prefix(r) ? nothing : tryparse(Int, r)
        (!isnothing(c) && typemin(Int32) <= c <= typemax(Int32)) || return false
        t = SubString(t, nextind(t, k))
    end
    return
end

"""
    null_value_error(l::InputLine, t, what)

T6.24: a null value (`is_null_value`) where MF6's variable has no previous value: MF6
reads it without an error and goes on with an undefined value (whatever is in memory).
ModflowGPU stops with this error (docs: compatibility/differences.md, "Input errors").
"""
@noinline null_value_error(l::InputLine, t, what) = input_error(l, _null_message(t, what))

function _list_real(s::AbstractString)
    t = _list_value(s)
    isnothing(t) && return nothing
    _has_radix_prefix(t) && return nothing
    if t != s
        v = tryparse(Float64, t)
        isnothing(v) || return v
    end
    m = match(_LIST_REAL, t)
    isnothing(m) && return nothing
    x = string(m[1], "e", something(m[2], m[3], "0"))
    v = tryparse(Float64, x)
    isnothing(v) || return v
    # Out of the Float64 range: underflow gives 0 (a subnormal), overflow is an error.
    b = parse(BigFloat, x)
    return abs(b) > floatmax(Float64) ? nothing : Float64(b)
end

"""
    parse_int(s) -> Union{Int, Nothing}

Parse an integer like Fortran's list-directed `read(s, *) n` (as `URWORD` with
`ncode = 2`) in mf6 6.8.2's runtime (Intel Fortran, T6.20): an optional sign and digits,
or a real number (`parse_double`: `5.0`, `1e2`, `2*3.7`), truncated toward zero (`5.0` is
5, `2.7` is 2, `-0.4` is 0); in the range of a 32-bit integer (MF6's I4B); not `0x10`,
`Inf` or `NaN`. Returns `nothing` when `s` is not an integer. MF6 tells a cellid from a
boundary name in an observation the same way (`nodeu_from_cellid`: `read(..., iostat)`).
"""
function parse_int(s::AbstractString)
    v = _parse_digits(s)
    isnothing(v) || return typemin(Int32) <= v <= typemax(Int32) ? v : nothing
    d = parse_double(s)
    (isnothing(d) || !isfinite(d)) && return nothing
    d = trunc(d)
    return typemin(Int32) <= d <= typemax(Int32) ? Int(d) : nothing
end

# An optional sign and digits only (a repeat count, an integer of READARRAY data: arrays.jl).
_parse_digits(s::AbstractString) = _has_radix_prefix(s) ? nothing : tryparse(Int, s)

"""
    get_double(l::InputLine, i; name = "value", block = nothing, caps = false) -> Float64

Word `i` of `l` as a real number; an `MF6InputError` when it is not a number (URWORD's
message) or missing: with `block` (the name of the block `l` is in) MF6's message
(`BlockParser%GetDouble`, `ReadScalarError`, see `scalar_error`), else one naming `name`.
"""
function get_double(l::InputLine, i::Integer; name::AbstractString = "value", block = nothing, caps::Bool = false)
    t = token(l, i)
    if isnothing(t)
        isnothing(block) || scalar_error(l, block, "DOUBLE PRECISION"; caps)
        input_error(l, "missing $name (double precision)")
    end
    return _double_or_error(l, t, name)
end

function _double_or_error(l::InputLine, t::AbstractString, name::AbstractString)
    v = parse_double(t)
    isnothing(v) && input_error(l, _conversion_error(t, "a real number"))
    return v
end

"""
    get_int(l::InputLine, i; name = "value", block = nothing, caps = false) -> Int

Word `i` of `l` as an integer; an `MF6InputError` when it is not an integer (URWORD's
message) or missing: with `block` MF6's message (`BlockParser%GetInteger`,
`ReadScalarError`, see `scalar_error`), else one naming `name`.
"""
function get_int(l::InputLine, i::Integer; name::AbstractString = "value", block = nothing, caps::Bool = false)
    t = token(l, i)
    if isnothing(t)
        isnothing(block) || scalar_error(l, block, "INTEGER"; caps)
        input_error(l, "missing $name (integer)")
    end
    v = parse_int(t)
    isnothing(v) && input_error(l, _conversion_error(t, "an integer"))
    return v
end

"""
    scalar_error(l::InputLine, block, vartype; caps = false)

T6.21: a number missing at the end of line `l` of block `block`. URWORD returns 0 there
(its legacy rule), and BlockParser.f90 `GetInteger`/`GetDouble` then stop with
`ReadScalarError`: "Error in block BLOCK. Could not read variable of type INTEGER (or
DOUBLE PRECISION) from the following line: 'LINE'.", which this throws as an
`MF6InputError`. LINE is `trim(adjustl(line))` (leading and trailing blanks removed, not
tabs); MF6 has converted the words it read as keywords to upper case in the line itself
(URWORD with `ncode` 1), which `caps = true` reproduces for lines of keywords and numbers
(options, dimensions, block headers, array control records).
"""
@noinline function scalar_error(l::InputLine, block::AbstractString, vartype::AbstractString; caps::Bool = false)
    text = strip(==(' '), l.text)
    caps && (text = uppercase(text))
    throw(MF6InputError(l.file, l.line, "Error in block $(uppercase(block)). Could not read variable of type $vartype from the following line: '$text'."))
end

# InputOutput.f90 `URWORD`: MF6's message for a word it cannot convert (`fmtmsgout3`, without
# the file unit; the line follows, as MF6's next error line).
# T6.24: a null value (`is_null_value`) is no conversion error in MF6 (the read succeeds and
# leaves the variable undefined where it has no value before): ModflowGPU's message.
_conversion_error(t::AbstractString, what::AbstractString) =
    is_null_value(t) ? _null_message(t, "the value") : "Error converting \"$t\" to $what in following line:"
_null_message(t, what) = "Null value \"$t\" for $what: MF6 leaves $what undefined here (a repeat count without a value or a slash)"

"""
    each_double(l::InputLine; first = 1, name = "value")

Iterate over the words of `l` from word `first` on as real numbers (`parse_double`),
without allocating; a word that is not a number throws an `MF6InputError` naming `name`.
For numbers on a list or keyword line (URWORD rules). Not for READARRAY data: array
values follow Fortran list-directed rules (repeat counts `3*1.0`, values spanning lines,
rows starting on new lines), which `list_read!` in `arrays.jl` implements.
"""
each_double(l::InputLine; first::Integer = 1, name::AbstractString = "value") =
    EachDouble(l, Int(first), String(name))

struct EachDouble
    line::InputLine
    first::Int
    name::String
end

Base.IteratorSize(::Type{EachDouble}) = Base.SizeUnknown()
Base.eltype(::Type{EachDouble}) = Float64

@inline function Base.iterate(it::EachDouble)
    toks = eachtoken(it.line)
    st = iterate(toks)
    for _ in 2:it.first
        isnothing(st) && return nothing
        st = iterate(toks, st[2])
    end
    isnothing(st) && return nothing
    return _double_or_error(it.line, st[1], it.name), st[2]
end

@inline function Base.iterate(it::EachDouble, i::Int)
    st = iterate(eachtoken(it.line), i)
    isnothing(st) && return nothing
    return _double_or_error(it.line, st[1], it.name), st[2]
end
