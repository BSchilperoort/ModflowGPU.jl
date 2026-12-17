# MF6 input tokenizer (T1.1): comment lines, URWORD word rules, numbers.
using ModflowGPU: MF6InputError, InputLine, is_comment_line, tokenize_line, read_input_lines,
    keyword, parse_double, parse_int, get_double, get_int, input_error, eachtoken, tokens, ntokens,
    token, each_double

# Helpers to check that iterating over words and numbers does not allocate.
function token_bytes(l)
    n = 0
    for t in ModflowGPU.eachtoken(l)
        n += ncodeunits(t)
    end
    return n
end
function allocations(f, x)
    f(x)
    return @allocated f(x)
end
function sum_doubles(l)
    s = 0.0
    for v in ModflowGPU.each_double(l)
        s += v
    end
    return s
end

@testset "Tokenizer" begin
    @testset "comment lines (u9rdcom)" begin
        for c in ("# x", "! x", "// x", "   # x", "\t! x", ",, # x", " , // x", "#", "", "   ", ",,", "\t")
            @test is_comment_line(c)
        end
        for c in ("a # b", "x", "/x", "/ /", "  BEGIN options", "1.0 ! c")
            @test !is_comment_line(c)
        end
    end

    @testset "words (URWORD)" begin
        @test tokenize_line("a b,c\td") == ["a", "b", "c", "d"]
        @test tokenize_line(",, a ,, b,") == ["a", "b"]
        @test tokenize_line("  \t ") == String[]
        # Case is preserved; keywords are compared in upper case.
        @test tokenize_line("BEGIN Options MyFile.TXT") == ["BEGIN", "Options", "MyFile.TXT"]
        # Quoted words keep blanks, commas and the other kind of quote; quotes are removed.
        @test tokenize_line("'my file.txt' x") == ["my file.txt", "x"]
        @test tokenize_line("\"a, b\" c") == ["a, b", "c"]
        @test tokenize_line("'WORD\"S' \"WORD'S\"") == ["WORD\"S", "WORD'S"]
        # A missing closing quote extends the word to the end of the line.
        @test tokenize_line("x 'abc def") == ["x", "abc def"]
        # After the closing quote the next word starts.
        @test tokenize_line("'ab'cd") == ["ab", "cd"]
        # A quote inside a word is an ordinary character.
        @test tokenize_line("ab'cd e") == ["ab'cd", "e"]
        @test tokenize_line("'' x") == ["", "x"]
        # Comment characters after the start of a line are ordinary words, as in MF6.
        @test tokenize_line("1 2 3 -1.0 # a comment") == ["1", "2", "3", "-1.0", "#", "a", "comment"]
        @test tokenize_line("välue ü") == ["välue", "ü"]
        @test eltype(tokenize_line("a")) == SubString{String}

        # Lazy tokens: views of the line, found without allocating.
        l = InputLine("  BEGIN period 1 'a b' ", "f", 3)
        @test collect(eachtoken(l)) == ["BEGIN", "period", "1", "a b"]
        @test tokens(l) == ["BEGIN", "period", "1", "a b"]
        @test ntokens(l) == 4 && length(l) == 4
        @test l[4] == "a b" && token(l, 2) == "period" && isnothing(token(l, 5))
        @test_throws BoundsError l[5]
        @test all(t -> t.string === l.text.string, eachtoken(l))
        @test token_bytes(l) == 15
        @test allocations(token_bytes, l) == 0
        d = InputLine("1.0 2d0 3", "f", 1)
        @test collect(each_double(d)) == [1.0, 2.0, 3.0]
        @test collect(each_double(d; first = 2)) == [2.0, 3.0]
        @test_throws MF6InputError collect(each_double(InputLine("1.0 x", "f", 1)))
        @test sum_doubles(d) == 6.0
        @test allocations(sum_doubles, InputLine("1.0 2.5e1 -3", "f", 1)) == 0  # plain numbers: fast path
    end

    @testset "numbers (list-directed read)" begin
        @test parse_double("1.0") == 1.0
        @test parse_double("  -2.5 ") == -2.5
        @test parse_double("1.0d0") == 1.0
        @test parse_double("1.5D-3") == 1.5e-3
        @test parse_double("2.5E+2") == 250.0
        @test parse_double("1.5+3") == 1500.0
        @test parse_double("-2.0-1") == -0.2
        @test parse_double(".5") == 0.5
        @test parse_double("5.") == 5.0
        @test parse_double("+3") == 3.0
        @test parse_double("7") == 7.0
        @test isnothing(parse_double("abc"))
        @test isnothing(parse_double("1.0x"))
        @test isnothing(parse_double(""))
        @test parse_int("5") == 5
        @test parse_int("+5") == 5
        @test parse_int("-12") == -12
        @test isnothing(parse_int("x"))
        # T6.20: mf6 6.8.2's runtime (Intel Fortran) reads a real as an integer, truncated
        # toward zero, with the list-directed forms; each value checked with mf6 6.8.2 (a
        # WEL cellid).
        for (t, v) in (
                "5.0" => 5, "3.7" => 3, "-0.4" => 0, "-3.7" => -3, "1e3" => 1000, "3.5d0" => 3, "3.5+0" => 3,
                ".35e1" => 3, "3." => 3, "3e" => 3, "3.0d" => 3, "3q0" => 3, "30.0-1" => 3, "3.0-1" => 0, "2*3" => 3,
                "0*3" => 3, "2*3.7" => 3, "3/" => 3, "0003" => 3, "2147483647" => 2147483647, "2147483647.9" => 2147483647,
                "-2147483648" => -2147483648, "1.5e9" => 1500000000,
            )
            @test parse_int(t) === v
        end
        # Not integers in MF6 (a conversion error; `2.5e9` and `Inf` stop mf6 with a
        # floating-point exception); null values (`3*`) leave MF6's variable undefined.
        for t in ("T", "3_4", "3abc", "e3", "--3", "3.0.0", "3.0e+", "3.0+", "3e0x", "3h", "2147483648", "-2147483649", "2.5e9", "Inf", "NaN", "3*", "/", "*3")
            @test isnothing(parse_int(t))
        end
        # Reals in the same forms (mf6 6.8.2, a WEL rate).
        @test parse_double("-1e") == -1.0 && parse_double("-1.0d") == -1.0 && parse_double("-1.0q") == -1.0
        @test parse_double("2*-0.1") == -0.1 && parse_double("-0.1/") == -0.1 && parse_double("1e-400") == 0.0
        @test isnothing(parse_double("-1.0e+")) && isnothing(parse_double("-1e400")) && isnothing(parse_double("-1_8"))
        @test isnothing(parse_double("-1.0e0.5")) && isnothing(parse_double("2*0x10")) && isnothing(parse_double("2*"))
        # Fortran has no radix prefixes or hexadecimal floats.
        for h in ("0x10", "-0x10", "0b1", "0o7", "0x1p3", "+0X1")
            @test isnothing(parse_int(h))
            @test isnothing(parse_double(h))
        end
        @test parse_int("0") == 0 && parse_double("0") == 0.0 && parse_double("-0.5") == -0.5
        # T6.24: null values (the read succeeds and leaves the variable as it was).
        for t in ("3*", "2*3*", "/", "3*/", "0*", "-1*", "/5")
            @test ModflowGPU.is_null_value(t)
        end
        for t in ("3*5", "1.5/", "*", "*5", "3**", "x*", "99999999999*", "abc", "0x1*")
            @test !ModflowGPU.is_null_value(t)
        end
    end

    @testset "lines and errors" begin
        mktempdir() do dir
            path = write_input(
                dir, "a.txt",
                "# header\r\n\r\nBEGIN options\r\n  ! comment\r\n  SAVE_FLOWS\r\n  a  'b c'  # trailing\r\nEND options\r\n",
            )
            lines = read_input_lines(path)
            @test [l.line for l in lines] == [3, 5, 6, 7]
            @test all(l -> l.file == path, lines)
            @test lines[1].text == "BEGIN options"  # carriage return removed
            @test tokens(lines[3]) == ["a", "b c", "#", "trailing"]
            @test length(lines[3]) == 4
            @test lines[3][2] == "b c"
            @test collect(lines[2]) == ["SAVE_FLOWS"]
            @test keyword(lines[1], 2) == "OPTIONS"
            @test keyword(lines[1], 3) == ""

            l = InputLine("x 12 3.5 abc 4.0", path, 9)
            @test get_int(l, 2) == 12
            @test get_double(l, 3) == 3.5
            @test get_double(l, 2) == 12.0
            @test get_int(l, 5) == 4                        # T6.20: a real, truncated (mf6 6.8.2)
            @test_throws MF6InputError get_int(l, 4)       # abc is not an integer
            @test_throws MF6InputError get_double(l, 4)
            @test_throws MF6InputError get_int(l, 6)       # missing
            # T6.21: with the block, BlockParser.f90 `ReadScalarError` (mf6 6.8.2's message;
            # `caps`: the keywords in upper case, as MF6 has them in its line; blanks, not
            # tabs, stripped at the ends).
            k = InputLine("  nrow\t", path, 3)
            e = try
                get_int(k, 2; block = "dimensions", caps = true)
            catch err
                err
            end
            @test e isa MF6InputError && e.line == 3 && e.msg == "Error in block DIMENSIONS. Could not read variable of type INTEGER from the following line: 'NROW\t'."
            e = try
                get_double(InputLine(" 1  3  1 ", path, 4), 4; block = "PERIOD")
            catch err
                err
            end
            @test e.msg == "Error in block PERIOD. Could not read variable of type DOUBLE PRECISION from the following line: '1  3  1'."
            err = try
                get_int(l, 4; name = "NLAY")
            catch e
                e
            end
            @test err isa MF6InputError
            @test err.file == path && err.line == 9
            msg = sprint(showerror, err)
            @test occursin("$path:9:", msg)
            # InputOutput.f90 URWORD's message, then the line (T6.20 review).
            @test occursin("Error converting \"abc\" to an integer in following line: (line: \"x 12 3.5 abc 4.0\")", msg)
            @test occursin("Error converting \"abc\" to a real number in following line:", input_error_of(() -> get_double(l, 4)).msg)
            @test_throws MF6InputError input_error(l, "bad")

            bad = write_input(dir, "cr.txt", "BEGIN options\nA\rB\nEND options\n")
            err = try
                read_input_lines(bad)
            catch e
                e
            end
            @test err isa MF6InputError && err.line == 2
            @test_throws MF6InputError read_input_lines(joinpath(dir, "missing.txt"))
            @test sprint(showerror, MF6InputError("f.txt", 0, "m")) == "MF6InputError: f.txt: m"
        end
    end
end

# T6.22: InputOutput.f90 `openfile`: the IOSTAT numbers of mf6 6.8.2's Fortran runtime and
# MF6's message without the unit number (the cases against mf6 itself are in
# input_lists_test.jl).
@testset "openfile errors" begin
    mktempdir() do dir
        f = joinpath(dir, "a.txt")
        write(f, "x\n")
        mkdir(joinpath(dir, "sub"))
        iostat = ModflowGPU.openfile_iostat
        @test iostat(f, "a.txt") == 0
        @test iostat(joinpath(dir, "b.txt"), "b.txt") == 29
        @test iostat(dir, "") == 43 && iostat(dir, "  ") == 43
        @test iostat(joinpath(dir, "sub"), "sub") == 0  # opens; reading it fails (u9rdcom)
        @test iostat(joinpath(dir, "new.hds"), "new.hds"; status = "REPLACE") == 0
        @test iostat(joinpath(dir, "no", "x.hds"), "no/x.hds"; status = "REPLACE") == 29
        @test iostat(joinpath(dir, "sub"), "sub"; status = "REPLACE") == 30
        @test iostat(dir, ""; status = "REPLACE") == 43
        e = input_error_of(() -> ModflowGPU.check_openfile(joinpath(dir, "b.txt"), "b.txt"))
        @test e.file == "b.txt" && e.line == 0
        @test e.msg == "Could not open \"b.txt\". Specified file status OLD. Specified file format FORMATTED. Specified file access SEQUENTIAL. Specified file action READ. IOSTAT error number 29. STOP EXECUTION in subroutine openfile()."
        l = InputLine("  OPEN/CLOSE  b.bin  (BINARY)", "m.dis", 7)
        e = input_error_of(() -> ModflowGPU.openfile_error("b.bin", 9; binary = true, at = l))
        @test e.file == "m.dis" && e.line == 7 && endswith(e.msg, "(line: \"OPEN/CLOSE  b.bin  (BINARY)\")")
        @test occursin("format UNFORMATTED. Specified file access STREAM. Specified file action READ. IOSTAT error number 9.", e.msg)
        e = input_error_of(() -> ModflowGPU.openfile_error("", 43; status = "REPLACE", at = "m.oc"))
        @test e.file == "m.oc" && occursin("status REPLACE. Specified file format FORMATTED. Specified file access SEQUENTIAL. Specified file action READWRITE.", e.msg)
        @test input_error_of(() -> read_input_lines(joinpath(dir, "sub"))).msg == "u9rdcom: Could not read from unit:"
    end
end
