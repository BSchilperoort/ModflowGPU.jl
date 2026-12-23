# MF6 list and period input (T1.3).
using ModflowGPU: MF6InputError, read_input_file, find_blocks, dis_dims, disv_dims, disu_dims,
    grid_dims, write_binary_array, DNODATA, ncelldim, user_node, cellid, valid_cellid,
    ListSchema, list_schema, list_column, package_options, PackageOptions, PeriodList, TsRef,
    nbound, read_list_block, read_list_periods, write_binary_list, StressPeriods,
    period_block, period_data, ArrayPeriod, array_nodes, read_array_periods, read_sto_periods,
    OcRecord, read_oc_periods, read_records, read_tdis_perioddata, read_period_data,
    ExchangeData, read_exchange_data, find_block, keyword

# T9.3c. A GPU backend runs only the test sets of this file that run a model on the device
# (`_IL_HOST` is false there), unless `MFGPU_TEST_GROUPS` names the group or the run is a milestone
# run. On the CPU backend the run parity cases run in `:double` only, unless it is a milestone run:
# the input is read the same way in every preset, and the `run` group tests the presets.
const _IL_HOST = host_tests_selected("input_lists")
const _IL_PRESETS = TEST_BACKEND isa CPU && !milestone_run() ? (:double,) : SOLVER_TEST_PRESETS

"Write package `name` (DFN `dfn`) with `text` into `dir` and read it."
pkg(dir, name, dfn, text) = read_input_file(write_input(dir, name, text); dfn, simdir = dir)

"OPTIONS + DIMENSIONS header of a list package."
header(maxbound; options = "", dims = "") =
    "BEGIN OPTIONS\n$options\nEND OPTIONS\nBEGIN DIMENSIONS\n  MAXBOUND $maxbound\n$dims\nEND DIMENSIONS\n"

"Read the list periods of a package file."
lists(dir, name, dfn, text, g) = read_list_periods(pkg(dir, name, dfn, text), g; simdir = dir)

_IL_HOST && @testset "List and period input" begin
    G = dis_dims(3, 4, 5)  # nlay 3, nrow 4, ncol 5

    @testset "cellids and user nodes" begin
        @test ncelldim(G) == 3 && ncelldim(disv_dims(2, 7)) == 2 && ncelldim(disu_dims(9)) == 1
        @test user_node(G, (1, 1, 1)) == 1
        @test user_node(G, (2, 3, 4)) == 20 + 10 + 4
        @test all(cellid(G, user_node(G, (k, i, j))) == (k, i, j) for k in 1:3, i in 1:4, j in 1:5)
        V = disv_dims(2, 7)
        @test user_node(V, (2, 3)) == 10 && cellid(V, 10) == (2, 3)
        U = disu_dims(9)
        @test user_node(U, (4,)) == 4 && cellid(U, 4) == (4,)
        @test valid_cellid(G, (3, 4, 5)) && !valid_cellid(G, (0, 1, 1)) && !valid_cellid(G, (1, 5, 1)) && !valid_cellid(G, (1, 1, 6))
        @test !valid_cellid(V, (2, 8)) && !valid_cellid(U, (10,))
    end

    @testset "cellid forms" begin
        mktempdir() do dir
            # DIS: lay row col
            s, sp = lists(dir, "a.chd", "gwf-chd", header(2) * "BEGIN PERIOD 1\n 1 1 1 10.0\n 3,4,5 , 20.5  # comment\nEND PERIOD\n", G)
            p = sp.data[1]
            @test s.columns[1].kind === :cellid && s.columns[1].width == 3
            @test p.nodeu == Int32[1, 60] && p.bound == [10.0 20.5]
            @test cellid(G, p.nodeu[2]) == (3, 4, 5)
            # DISV: lay cell2d
            V = disv_dims(2, 7)
            s, sp = lists(dir, "v.chd", "gwf-chd", header(2) * "BEGIN PERIOD 1\n 1 7 1.0\n 2 1 2.0\nEND PERIOD\n", V)
            @test s.columns[1].width == 2 && sp.data[1].nodeu == Int32[7, 8] && sp.data[1].bound == [1.0 2.0]
            # DISU: node
            U = disu_dims(9)
            s, sp = lists(dir, "u.wel", "gwf-wel", header(1) * "BEGIN PERIOD 1\n 9 -3.5\nEND PERIOD\n", U)
            @test s.columns[1].width == 1 && sp.data[1].nodeu == Int32[9] && sp.data[1].bound == fill(-3.5, 1, 1)
            # The cellid is checked against the grid shape (check_cellid).
            for (g, rec, msg) in (
                    (G, "1 5 1", "(1,5,1)"), (G, "0 1 1", "(0,1,1)"), (G, "1 1 6", "(1,1,6)"),
                    (V, "1 8", "(1,8)"), (U, "10", "(10)"),
                )
                f = pkg(dir, "bad.chd", "gwf-chd", header(2) * "BEGIN PERIOD 1\n $(join(fill("1", ncelldim(g)), " ")) 1.0\n $rec 2.0\nEND PERIOD\n")
                e = input_error_of(() -> read_list_periods(f, g))
                @test e.line == 10 && occursin("List entry 2 contains cellid $msg but this cellid is invalid for model with shape", e.msg)
            end
            # A cellid must be integers; T6.20: a real is truncated toward zero (mf6 6.8.2).
            f = pkg(dir, "bad.chd", "gwf-chd", header(1) * "BEGIN PERIOD 1\n 1 1x 1 2.0\nEND PERIOD\n")
            @test occursin("Error converting \"1x\" to an integer in following line:", input_error_of(() -> read_list_periods(f, G)).msg)
            f = pkg(dir, "real.chd", "gwf-chd", header(1) * "BEGIN PERIOD 1.0\n 1.0 2.9 3e0 2.0\nEND PERIOD\n")
            @test read_list_periods(f, G)[2].data[1].nodeu == Int32[user_node(G, (1, 2, 3))]
        end
    end

    @testset "aux, boundnames and missing values" begin
        mktempdir() do dir
            text = header(4; options = "  AUXILIARY conc mult\n  BOUNDNAMES") * """
                BEGIN PERIOD 1
                  1 1 1 10.0 5.0 0.1 0.2 river_a
                  1 1 2 11.0 6.0 0.3 0.4 'two words'
                  1 1 3 12.0 7.0 0.5 0.6
                  1 1 4 13.0 8.0 0.7 0.8 abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz
                END PERIOD
                """
            s, sp = lists(dir, "a.ghb", "gwf-ghb", text, G)
            @test s.auxnames == ["CONC", "MULT"] && s.boundnames && !s.ts_active && s.nbound_rows == 2
            @test [c.name for c in s.columns] == ["cellid", "bhead", "cond", "aux", "boundname"]
            @test list_column(s, "COND").first == 2 && list_column(s, "aux").width == 2 && isnothing(list_column(s, "x"))
            p = sp.data[1]
            @test nbound(p) == 4
            @test p.bound == [10.0 11.0 12.0 13.0; 5.0 6.0 7.0 8.0]
            @test p.auxvar == [0.1 0.3 0.5 0.7; 0.2 0.4 0.6 0.8]
            @test p.boundname[1:3] == ["RIVER_A", "TWO WORDS", ""]
            @test p.boundname[4] == "ABCDEFGHIJKLMNOPQRSTUVWXYZABCDEFGHIJKLMN"  # LENBOUNDNAME = 40
            @test isempty(p.ts)
            # Without BOUNDNAMES the name is a trailing word and ignored.
            s, sp = lists(dir, "b.ghb", "gwf-ghb", header(1) * "BEGIN PERIOD 1\n 1 1 1 10.0 5.0 name\nEND PERIOD\n", G)
            @test isempty(sp.data[1].boundname) && sp.data[1].bound == reshape([10.0, 5.0], 2, 1)
            # A missing value (an aux column too) is an error: T6.21, MF6's ReadScalarError.
            scalar(type, line) = "Error in block PERIOD. Could not read variable of type $type from the following line: '$line'."
            f = pkg(dir, "c.ghb", "gwf-ghb", header(1; options = "AUXILIARY c") * "BEGIN PERIOD 1\n 1 1 1 10.0 5.0\nEND PERIOD\n")
            e = input_error_of(() -> read_list_periods(f, G))
            @test e.line == 9 && e.msg == scalar("DOUBLE PRECISION", "1 1 1 10.0 5.0")
            f = pkg(dir, "d.riv", "gwf-riv", header(1) * "BEGIN PERIOD 1\n 1 1 1 10.0 5.0\nEND PERIOD\n")
            @test input_error_of(() -> read_list_periods(f, G)).msg == scalar("DOUBLE PRECISION", "1 1 1 10.0 5.0")
            f = pkg(dir, "e.riv", "gwf-riv", header(1) * "BEGIN PERIOD 1\n 1 1\nEND PERIOD\n")
            @test input_error_of(() -> read_list_periods(f, G)).msg == scalar("INTEGER", "1 1")
            # More records than MAXBOUND.
            f = pkg(dir, "f.wel", "gwf-wel", header(1) * "BEGIN PERIOD 1\n 1 1 1 1.0\n 1 1 2 1.0\nEND PERIOD\n")
            e = input_error_of(() -> read_list_periods(f, G))
            @test e.line == 10 && occursin("line count exceeds input dimension. Expected rows=1", e.msg)
            # MAXBOUND must be positive; AUXILIARY on one line only.
            f = pkg(dir, "g.wel", "gwf-wel", "BEGIN DIMENSIONS\n MAXBOUND 0\nEND DIMENSIONS\nBEGIN PERIOD 1\nEND PERIOD\n")
            @test occursin("MAXBOUND must be an integer greater than zero", input_error_of(() -> read_list_periods(f, G)).msg)
            f = pkg(dir, "h.wel", "gwf-wel", header(1; options = " AUXILIARY a\n AUXILIARY b"))
            @test occursin("auxiliary variables already specified", input_error_of(() -> package_options(f)).msg)
        end
    end

    @testset "EVT segments and the optional last column" begin
        mktempdir() do dir
            s, sp = lists(dir, "a.evt", "gwf-evt", header(1; dims = "NSEG 3") * "BEGIN PERIOD 1\n 1 1 1 50 4e-4 10 0.2 0.5 0.3 0.1\nEND PERIOD\n", G)
            @test [c.name => c.width for c in s.columns] == ["cellid" => 3, "surface" => 1, "rate" => 1, "depth" => 1, "pxdp" => 2, "petm" => 2]
            @test list_column(s, "petm").first == 6
            @test vec(sp.data[1].bound) == [50, 4.0e-4, 10, 0.2, 0.5, 0.3, 0.1]
            # NSEG 1: no pxdp/petm; SURF_RATE_SPECIFIED: petm0 (optional, last: TryGetDouble).
            # T6.24: a null value keeps the row's value of the block before (0 at first);
            # a word that is not a number is URWORD's error (mf6 6.8.2), also a comment.
            text = header(3; options = "SURF_RATE_SPECIFIED", dims = "NSEG 1") *
                "BEGIN PERIOD 1\n 1 1 1 50 4e-4 10 0.7\n 1 1 2 50 4e-4 10\n 1 1 3 50 4e-4 10 3*\nEND PERIOD\n" *
                "BEGIN PERIOD 2\n 1 1 1 50 4e-4 10 2*\n 1 1 2 50 4e-4 10 /\nEND PERIOD\n"
            s, sp = lists(dir, "b.evt", "gwf-evt", text, G)
            @test [c.name for c in s.columns] == ["cellid", "surface", "rate", "depth", "petm0"] && s.columns[end].optional_last
            @test sp.data[1].bound[4, :] == [0.7, DNODATA, 0.0] && sp.data[2].bound[4, :] == [0.7, DNODATA]
            text = header(1; options = "SURF_RATE_SPECIFIED", dims = "NSEG 1") * "BEGIN PERIOD 1\n 1 1 1 50 4e-4 10 # no petm0\nEND PERIOD\n"
            @test startswith(input_error_of(() -> lists(dir, "b2.evt", "gwf-evt", text, G)).msg, "Error converting \"#\" to a real number in following line:")
            # The optional column is not last with BOUNDNAMES: then it is required.
            text = header(1; options = "SURF_RATE_SPECIFIED\nBOUNDNAMES", dims = "NSEG 1") * "BEGIN PERIOD 1\n 1 1 1 50 4e-4 10\nEND PERIOD\n"
            scalar(line) = "Error in block PERIOD. Could not read variable of type DOUBLE PRECISION from the following line: '$line'."
            @test input_error_of(() -> lists(dir, "c.evt", "gwf-evt", text, G)).msg == scalar("1 1 1 50 4e-4 10")
            # Vector columns (petm(nseg-1)) are never "optional last": GetDouble or, with
            # TS6, read_token. A series name in the last petm is a reference, a missing
            # value an error (with and without TS6: T6.21, MF6's messages, the empty word of
            # `read_value_or_time_series` with TS6).
            ts = "BEGIN OPTIONS\n TS6 FILEIN e.ts\nEND OPTIONS\nBEGIN DIMENSIONS\n MAXBOUND 1\n NSEG 3\nEND DIMENSIONS\n"
            s, sp = lists(dir, "d.evt", "gwf-evt", ts * "BEGIN PERIOD 1\n 1 1 1 50 4e-4 10 0.2 0.5 0.3 petmseries\nEND PERIOD\n", G)
            @test !any(c -> c.optional_last, s.columns)
            @test sp.data[1].ts == [TsRef(1, 7, false, :PETMSERIES)] && isnan(sp.data[1].bound[7, 1]) && sp.data[1].bound[6, 1] == 0.3
            text = "BEGIN PERIOD 1\n 1 1 1 50 4e-4 10 0.2 0.5 0.3\nEND PERIOD\n"
            nots = "Error in list input. Expected numeric value or time-series name, but found ''."
            @test startswith(input_error_of(() -> lists(dir, "e.evt", "gwf-evt", ts * text, G)).msg, nots)
            @test input_error_of(() -> lists(dir, "f.evt", "gwf-evt", header(1; dims = "NSEG 3") * text, G)).msg == scalar("1 1 1 50 4e-4 10 0.2 0.5 0.3")
            # petm0 with TS6 active: the time-series branch comes first, so it is required
            # and may be a series name.
            ts0 = "BEGIN OPTIONS\n TS6 FILEIN e.ts\n SURF_RATE_SPECIFIED\nEND OPTIONS\nBEGIN DIMENSIONS\n MAXBOUND 1\n NSEG 1\nEND DIMENSIONS\n"
            s, sp = lists(dir, "g.evt", "gwf-evt", ts0 * "BEGIN PERIOD 1\n 1 1 1 50 4e-4 10 p0series\nEND PERIOD\n", G)
            @test !s.columns[end].optional_last && sp.data[1].ts == [TsRef(1, 4, false, :P0SERIES)]
            @test startswith(input_error_of(() -> lists(dir, "h.evt", "gwf-evt", ts0 * "BEGIN PERIOD 1\n 1 1 1 50 4e-4 10\nEND PERIOD\n", G)).msg, nots)
        end
    end

    @testset "time-series names" begin
        mktempdir() do dir
            ts = "BEGIN OPTIONS\n TS6 FILEIN x.ts\n AUXILIARY m\n BOUNDNAMES\nEND OPTIONS\n"
            text = ts * "BEGIN DIMENSIONS\n MAXBOUND 3\nEND DIMENSIONS\nBEGIN PERIOD 1\n 1 1 1 tides 2.0 well_a\n 1 1 2 -5.0 mult_ts\n 1 1 3 1.0d0 0.5\nEND PERIOD\n"
            s, sp = lists(dir, "a.wel", "gwf-wel", text, G)
            p = sp.data[1]
            @test s.ts_active
            @test p.ts == [TsRef(1, 1, false, :TIDES), TsRef(2, 1, true, :MULT_TS)]
            @test isnan(p.bound[1, 1]) && p.bound[1, 2:3] == [-5.0, 1.0] && isnan(p.auxvar[1, 2]) && p.auxvar[1, [1, 3]] == [2.0, 0.5]
            @test p.boundname == ["WELL_A", "", ""]
            # Without TS6 a name is an error; a cellid is never a time series.
            f = pkg(dir, "b.wel", "gwf-wel", header(1) * "BEGIN PERIOD 1\n 1 1 1 tides\nEND PERIOD\n")
            e = input_error_of(() -> read_list_periods(f, G))
            @test occursin("Error converting \"tides\" to a real number in following line:", e.msg)
            f = pkg(dir, "c.wel", "gwf-wel", ts * "BEGIN DIMENSIONS\n MAXBOUND 1\nEND DIMENSIONS\nBEGIN PERIOD 1\n lay 1 1 1.0 2.0\nEND PERIOD\n")
            @test occursin("Error converting \"lay\" to an integer", input_error_of(() -> read_list_periods(f, G)).msg)
            # EVT surface/rate/depth may be time series.
            s, sp = lists(dir, "d.evt", "gwf-evt", "BEGIN OPTIONS\n TS6 FILEIN e.ts\nEND OPTIONS\n" * "BEGIN DIMENSIONS\n MAXBOUND 1\n NSEG 1\nEND DIMENSIONS\nBEGIN PERIOD 1\n 1 1 1 surf rate 10\nEND PERIOD\n", G)
            @test sp.data[1].ts == [TsRef(1, 1, false, :SURF), TsRef(1, 2, false, :RATE)]
        end
    end

    @testset "OPEN/CLOSE lists" begin
        mktempdir() do dir
            # Text: a whole-block include (block parser); lines after it in the package
            # file belong to the block too.
            write_input(dir, "sub/list1.txt", "# list\n 1 1 1 1.0\n 1 1 2 2.0\n")
            s, sp = lists(dir, "a.chd", "gwf-chd", header(5) * "BEGIN PERIOD 1\n OPEN/CLOSE sub/list1.txt\n 1 1 3 3.0\nEND PERIOD\n", G)
            @test sp.data[1].nodeu == Int32[1, 2, 3] && sp.data[1].bound == [1.0 2.0 3.0]
            # Binary: cellid Int32, doubles and aux Float64, MAXBOUND records at most.
            o = PackageOptions(; auxnames = ["A"], maxbound = 3)
            sch = list_schema(ModflowGPU.dfn_definition("gwf-riv"), G, o)
            cid = Int32[1 2 3 3; 1 2 4 4; 1 3 5 1]
            bnd = [1.0 2 3 4; 10 20 30 40; 0.5 1.5 2.5 3.5]
            aux = [7.0 8 9 10]
            write_binary_list(joinpath(dir, "riv.bin"), sch, cid, bnd, aux)
            @test filesize(joinpath(dir, "riv.bin")) == 4 * (3 * 4 + 4 * 8)
            text = header(3; options = "AUXILIARY a") * "BEGIN PERIOD 2\n OPEN/CLOSE riv.bin (binary)\nEND PERIOD\n"
            s, sp = lists(dir, "b.riv", "gwf-riv", text, G)
            p = sp.data[1]
            @test nbound(p) == 3  # MAXBOUND
            @test p.nodeu == Int32[user_node(G, cid[:, i]) for i in 1:3]
            @test p.bound == bnd[:, 1:3] && p.auxvar == aux[:, 1:3]
            # An incomplete last record is dropped (read_from_binary, end of file).
            write(joinpath(dir, "short.bin"), read(joinpath(dir, "riv.bin"))[1:(44 + 20)])
            s, sp = lists(dir, "c.riv", "gwf-riv", header(4; options = "AUXILIARY a") * "BEGIN PERIOD 1\n OPEN/CLOSE short.bin (BINARY)\nEND PERIOD\n", G)
            @test nbound(sp.data[1]) == 1
            # Not with BOUNDNAMES; only line of the block; a cellid outside the grid.
            f = pkg(dir, "d.riv", "gwf-riv", header(3; options = "AUXILIARY a\nBOUNDNAMES") * "BEGIN PERIOD 1\n OPEN/CLOSE riv.bin (BINARY)\nEND PERIOD\n")
            @test occursin("BOUNDNAME", input_error_of(() -> read_list_periods(f, G; simdir = dir)).msg)
            f = pkg(dir, "e.riv", "gwf-riv", header(3; options = "AUXILIARY a") * "BEGIN PERIOD 1\n OPEN/CLOSE riv.bin (BINARY)\n 1 1 1 1 1 1 1\nEND PERIOD\n")
            @test occursin("END PERIOD", input_error_of(() -> read_list_periods(f, G; simdir = dir)).msg)
            f = pkg(dir, "f.riv", "gwf-riv", header(3; options = "AUXILIARY a") * "BEGIN PERIOD 1\n OPEN/CLOSE riv.bin (BINARY)\nEND PERIOD\n")
            @test occursin("List entry 2 contains cellid (2,2,3)", input_error_of(() -> read_list_periods(f, dis_dims(3, 1, 5); simdir = dir)).msg)
            f = pkg(dir, "g.riv", "gwf-riv", header(3) * "BEGIN PERIOD 1\n OPEN/CLOSE missing.bin (BINARY)\nEND PERIOD\n")
            @test occursin("does not exist", input_error_of(() -> read_list_periods(f, G; simdir = dir)).msg)
            # SFAC is not supported by MF6's list reader.
            write_input(dir, "l.txt", "1 1 1 1.0\n")
            f = pkg(dir, "h.wel", "gwf-wel", header(3) * "BEGIN PERIOD 1\n OPEN/CLOSE l.txt SFAC 2.0\nEND PERIOD\n")
            @test occursin("SFAC", input_error_of(() -> read_list_periods(f, G; simdir = dir)).msg)
        end
    end

    @testset "period persistence" begin
        mktempdir() do dir
            text = header(2) * """
                BEGIN PERIOD 2
                  1 1 1 -1.0
                  1 1 2 -2.0
                END PERIOD
                BEGIN PERIOD 4
                END PERIOD
                BEGIN PERIOD 6
                  2 1 1 -6.0
                END PERIOD
                """
            s, sp = lists(dir, "a.wel", "gwf-wel", text, G)
            @test sp.iper == [2, 4, 6]
            @test period_block(sp, 1) == 0 && isnothing(period_data(sp, 1))
            @test period_data(sp, 2) === period_data(sp, 3) === sp.data[1]
            @test period_data(sp, 3).bound == [-1.0 -2.0]
            @test nbound(period_data(sp, 4)) == 0 && nbound(period_data(sp, 5)) == 0  # an empty block clears
            @test period_data(sp, 6).bound == fill(-6.0, 1, 1) && period_data(sp, 100) === sp.data[3]
            # Period numbers must increase (checked by the block reader).
            f = write_input(dir, "b.wel", header(1) * "BEGIN PERIOD 3\nEND PERIOD\nBEGIN PERIOD 3\nEND PERIOD\n")
            @test occursin("not increasing", input_error_of(() -> read_input_file(f; dfn = "gwf-wel")).msg)
        end
    end

    @testset "READASARRAYS" begin
        mktempdir() do dir
            G2 = dis_dims(2, 2, 3)  # ncpl 6
            text = """
            BEGIN OPTIONS
              READASARRAYS
              AUXILIARY mult
            END OPTIONS
            BEGIN PERIOD 1
              RECHARGE LAYERED
                INTERNAL FACTOR 1e-3
                1 2 3
                4 5 6
            END PERIOD
            BEGIN PERIOD 3
              irch
                INTERNAL
                1 2 1 2 2 1
              mult
                CONSTANT 0.5
            END PERIOD
            BEGIN PERIOD 4
              recharge
                CONSTANT 0.0
            END PERIOD
            """
            f = pkg(dir, "a.rch", "gwf-rch", text)
            @test f.dfn.name == "gwf-rcha"  # variant from OPTIONS
            sp = read_array_periods(f, G2)
            @test sp.iper == [1, 3, 4]
            a1, a3, a4 = sp.data
            @test a1.values["recharge"] ≈ (1:6) .* 1.0e-3 && a1.layer == ones(Int32, 6) && a1.auxvar == zeros(1, 6)
            @test a1.given == ["recharge"] && isempty(a1.tas)
            @test array_nodes(a1, G2) == Int32.(1:6)
            # Arrays not given keep their values; IRCH applies from its block.
            @test a3.values["recharge"] === a1.values["recharge"] && a3.layer == Int32[1, 2, 1, 2, 2, 1]
            @test a3.auxvar == fill(0.5, 1, 6) && a1.auxvar == zeros(1, 6) && a3.given == ["irch", "MULT"]
            @test array_nodes(a3, G2) == Int32[1, 8, 3, 10, 11, 6]
            @test a4.values["recharge"] == zeros(6) && a4.layer === a3.layer && a4.auxvar === a3.auxvar
            @test period_data(sp, 2) === a1 && period_data(sp, 10) === a4
            @test read_period_data(f, G2) isa StressPeriods{ArrayPeriod}
            # DISV: NCPL values.
            sp = read_array_periods(pkg(dir, "v.rch", "gwf-rch", "BEGIN OPTIONS\n READASARRAYS\nEND OPTIONS\nBEGIN PERIOD 1\n RECHARGE\n  INTERNAL\n  1 2 3 4\nEND PERIOD\n"), disv_dims(3, 4))
            @test sp.data[1].values["recharge"] == [1.0, 2, 3, 4]
            # EVTA arrays.
            text = "BEGIN OPTIONS\n READASARRAYS\nEND OPTIONS\nBEGIN PERIOD 1\n SURFACE\n  CONSTANT 10\n RATE\n  CONSTANT 1e-3\n DEPTH\n  CONSTANT 2\n IEVT\n  CONSTANT 2\nEND PERIOD\n"
            f = pkg(dir, "a.evt", "gwf-evt", text)
            @test f.dfn.name == "gwf-evta"
            e = read_array_periods(f, G2).data[1]
            @test e.values["surface"] == fill(10.0, 6) && e.values["rate"] == fill(1.0e-3, 6) && e.values["depth"] == fill(2.0, 6) && e.layer == fill(Int32(2), 6)
            # TIMEARRAYSERIES: a reference, NaN values (needs TAS6).
            text = "BEGIN OPTIONS\n READASARRAYS\n TAS6 FILEIN r.tas\n AUXILIARY m\nEND OPTIONS\nBEGIN PERIOD 1\n RECHARGE TIMEARRAYSERIES rchts\n m TIMEARRAYSERIES mts\nEND PERIOD\n"
            a = read_array_periods(pkg(dir, "t.rch", "gwf-rch", text), G2).data[1]
            @test a.tas == Dict("recharge" => :RCHTS, "M" => :MTS) && all(isnan, a.values["recharge"]) && all(isnan, a.auxvar)
            text = "BEGIN OPTIONS\n READASARRAYS\nEND OPTIONS\nBEGIN PERIOD 1\n RECHARGE TIMEARRAYSERIES rchts\nEND PERIOD\n"
            @test occursin("TAS6", input_error_of(() -> read_array_periods(pkg(dir, "u.rch", "gwf-rch", text), G2)).msg)
            # Errors: layer outside the grid, unknown name, missing control record, DISU.
            text = "BEGIN OPTIONS\n READASARRAYS\nEND OPTIONS\nBEGIN PERIOD 1\n IRCH\n  CONSTANT 3\nEND PERIOD\n"
            @test occursin("Invalid layer number: 3", input_error_of(() -> read_array_periods(pkg(dir, "w.rch", "gwf-rch", text), G2)).msg)
            text = "BEGIN OPTIONS\n READASARRAYS\nEND OPTIONS\nBEGIN PERIOD 1\n RATE\n  CONSTANT 3\nEND PERIOD\n"
            @test occursin("\"RATE\" is not a PERIOD array", input_error_of(() -> read_array_periods(pkg(dir, "x.rch", "gwf-rch", text), G2)).msg)
            text = "BEGIN OPTIONS\n READASARRAYS\nEND OPTIONS\nBEGIN PERIOD 1\n RECHARGE\nEND PERIOD\n"
            @test occursin("missing control record", input_error_of(() -> read_array_periods(pkg(dir, "y.rch", "gwf-rch", text), G2)).msg)
            text = "BEGIN OPTIONS\n READASARRAYS\nEND OPTIONS\nBEGIN PERIOD 1\n RECHARGE\n  INTERNAL\n  1 2 3\nEND PERIOD\n"
            @test input_error_of(() -> read_array_periods(pkg(dir, "z.rch", "gwf-rch", text), G2)) isa MF6InputError
            @test occursin("not compatible", input_error_of(() -> read_array_periods(pkg(dir, "z.rch", "gwf-rch", text), disu_dims(6))).msg)
        end
    end

    @testset "STO, OC and TDIS" begin
        mktempdir() do dir
            gd = "BEGIN GRIDDATA\n ICONVERT\n  CONSTANT 0\nEND GRIDDATA\n"
            f = pkg(dir, "a.sto", "gwf-sto", gd * "BEGIN PERIOD 1\n STEADY-STATE\nEND PERIOD\nBEGIN PERIOD 2\nEND PERIOD\nBEGIN PERIOD 3\n transient\nEND PERIOD\n")
            sp = read_sto_periods(f)
            @test sp.iper == [1, 3] && sp.data == [:steady_state, :transient] && period_data(sp, 2) === :steady_state
            f = pkg(dir, "b.sto", "gwf-sto", gd * "BEGIN PERIOD 1\n STEADY-STATE\n TRANSIENT\nEND PERIOD\n")
            @test occursin("END PERIOD", input_error_of(() -> read_sto_periods(f)).msg)
            f = pkg(dir, "c.sto", "gwf-sto", gd * "BEGIN PERIOD 1\n STEADY\nEND PERIOD\n")
            @test occursin("STEADY-STATE or TRANSIENT", input_error_of(() -> read_sto_periods(f)).msg)

            text = "BEGIN PERIOD 1\n SAVE HEAD ALL\n print budget last\n SAVE BUDGET FREQUENCY 5\n PRINT HEAD STEPS 1 3 x\n SAVE HEAD FIRST\nEND PERIOD\nBEGIN PERIOD 3\nEND PERIOD\n"
            sp = read_oc_periods(pkg(dir, "a.oc", "gwf-oc", text))
            @test sp.iper == [1, 3]
            @test sp.data[1] == [
                OcRecord(:save, "HEAD", :all, Int[]), OcRecord(:print, "BUDGET", :last, Int[]),
                OcRecord(:save, "BUDGET", :frequency, [5]), OcRecord(:print, "HEAD", :steps, [1, 3]),
                OcRecord(:save, "HEAD", :first, Int[]),
            ]
            @test isempty(period_data(sp, 4))  # an empty block turns output off
            @test occursin("PRINT or SAVE", input_error_of(() -> read_oc_periods(pkg(dir, "b.oc", "gwf-oc", "BEGIN PERIOD 1\n WRITE HEAD ALL\nEND PERIOD\n"))).msg)
            @test occursin("ALL, STEPS", input_error_of(() -> read_oc_periods(pkg(dir, "c.oc", "gwf-oc", "BEGIN PERIOD 1\n SAVE HEAD\nEND PERIOD\n"))).msg)

            tdis = "BEGIN DIMENSIONS\n NPER 2\nEND DIMENSIONS\nBEGIN PERIODDATA\n 1.0 1 1.0\n 10.0d0 5 1.2 # comment\nEND PERIODDATA\n"
            t = read_tdis_perioddata(pkg(dir, "a.tdis", "sim-tdis", tdis))
            @test t.perlen == [1.0, 10.0] && t.nstp == [1, 5] && t.tsmult == [1.0, 1.2]
            bad = replace(tdis, "NPER 2" => "NPER 3")
            @test occursin("expected 3", input_error_of(() -> read_tdis_perioddata(pkg(dir, "b.tdis", "sim-tdis", bad))).msg)
            bad = replace(tdis, "NPER 2" => "NPER 1")
            @test occursin("Expected rows=1", input_error_of(() -> read_tdis_perioddata(pkg(dir, "c.tdis", "sim-tdis", bad))).msg)
            bad = replace(tdis, " 1.0 1 1.0" => " 1.0 1x 1.0")
            @test occursin("Error converting \"1x\" to an integer", input_error_of(() -> read_tdis_perioddata(pkg(dir, "d.tdis", "sim-tdis", bad))).msg)
            # T6.20: NSTP 2.7 is 2 (mf6 6.8.2 truncates a real).
            @test read_tdis_perioddata(pkg(dir, "e.tdis", "sim-tdis", replace(tdis, " 1.0 1 1.0" => " 1.0 2.7 1.0"))).nstp == [2, 5]
            # READARRAYGRID (T6.18): the list data of the list form; an empty block, no records.
            f = pkg(dir, "a.chdg", "gwf-chd", "BEGIN OPTIONS\n READARRAYGRID\nEND OPTIONS\nBEGIN PERIOD 1\nEND PERIOD\n")
            s, sp = read_period_data(f, G)
            @test s.package == "gwf-chd" && sp.iper == [1] && isempty(sp.data[1].nodeu)
        end
    end
end

_IL_HOST && @testset "GWF-GWF exchange data" begin
    mktempdir() do dir
        g1 = dis_dims(1, 3, 4)
        g2 = disv_dims(2, 5)
        text = """
        BEGIN OPTIONS
          AUXILIARY angldegx cdist
          BOUNDNAMES
        END OPTIONS
        BEGIN DIMENSIONS
          NEXG 3
        END DIMENSIONS
        BEGIN EXCHANGEDATA
          1 2 3  2 5  1  10.0 5.0 2.5  90.0 15.0 west
          1 3 4  1 1  0  1d0 2.0 3.0  0.0 3.0
          1 1 1  2 1  1  1.0 2.0 3.0  180 4.0 'b c'  # comment
        END EXCHANGEDATA
        """
        f = pkg(dir, "a.gwfgwf", "exg-gwfgwf", text)
        e = read_exchange_data(f, g1, g2)
        @test e.nodem1 == Int32[user_node(g1, (1, 2, 3)), 12, 1] && e.nodem2 == Int32[10, 1, 6]
        @test e.ihc == Int32[1, 0, 1] && e.cl1 == [10.0, 1.0, 1.0] && e.cl2 == [5.0, 2.0, 2.0] && e.hwva == [2.5, 3.0, 3.0]
        @test e.auxnames == ["ANGLDEGX", "CDIST"] && e.auxvar == [90.0 0.0 180.0; 15.0 3.0 4.0]
        @test e.boundname == ["WEST", "", "B C"]
        # Without aux and boundnames, trailing words are ignored.
        plain = "BEGIN DIMENSIONS\n NEXG 1\nEND DIMENSIONS\nBEGIN EXCHANGEDATA\n 1 1 1  1 1  1  1.0 2.0 3.0 extra\nEND EXCHANGEDATA\n"
        e = read_exchange_data(pkg(dir, "b.gwfgwf", "exg-gwfgwf", plain), g1, g2)
        @test size(e.auxvar) == (0, 1) && isempty(e.boundname) && e.hwva == [3.0]
        # Errors: record count, cellid outside its model, non-integer IHC, missing value.
        @test occursin("expected NEXG = 2", input_error_of(() -> read_exchange_data(pkg(dir, "c.gwfgwf", "exg-gwfgwf", replace(plain, "NEXG 1" => "NEXG 2")), g1, g2)).msg)
        two = replace(plain, " 1 1 1  1 1  1  1.0 2.0 3.0 extra\n" => " 1 1 1  1 1  1  1.0 2.0 3.0\n 1 1 2  1 2  1  1.0 2.0 3.0\n")
        @test occursin("Expected rows=1", input_error_of(() -> read_exchange_data(pkg(dir, "d.gwfgwf", "exg-gwfgwf", two), g1, g2)).msg)
        bad = replace(plain, "1 1 1  1 1  1" => "1 1 1  3 1  1")
        err = input_error_of(() -> read_exchange_data(pkg(dir, "e.gwfgwf", "exg-gwfgwf", bad), g1, g2))
        @test occursin("List entry 1 contains cellidm2 (3,1) but this cellid is invalid for model with shape (2,5)", err.msg)
        bad = replace(plain, "1 1 1  1 1  1" => "1 4 1  1 1  1")
        @test occursin("cellidm1 (1,4,1)", input_error_of(() -> read_exchange_data(pkg(dir, "f.gwfgwf", "exg-gwfgwf", bad), g1, g2)).msg)
        bad = replace(plain, "1  1.0 2.0 3.0" => "1x  1.0 2.0 3.0")
        @test occursin("Error converting \"1x\" to an integer", input_error_of(() -> read_exchange_data(pkg(dir, "g.gwfgwf", "exg-gwfgwf", bad), g1, g2)).msg)
        # T6.20: IHC 1.5 is 1 (mf6 6.8.2).
        @test read_exchange_data(pkg(dir, "g2.gwfgwf", "exg-gwfgwf", replace(plain, "1  1.0 2.0 3.0" => "1.5  1.0 2.0 3.0")), g1, g2).ihc[1] == 1
        bad = replace(plain, "1.0 2.0 3.0 extra" => "1.0 2.0")
        @test startswith(input_error_of(() -> read_exchange_data(pkg(dir, "h.gwfgwf", "exg-gwfgwf", bad), g1, g2)).msg, "Error in block EXCHANGEDATA. Could not read variable of type DOUBLE PRECISION")
        # The static record reader refuses cellid columns.
        f = pkg(dir, "b.gwfgwf", "exg-gwfgwf", plain)
        @test_throws "unsupported: cellid columns" read_records(find_block(f, "EXCHANGEDATA"), f.dfn)
    end
end

# Done-when test of T1.3: hand-checked values of the period data of advtidal, twri01 and
# fhb (read from the files in reference/mf6examples), and every PERIOD block of every
# in-scope example's GWF packages reads without error.
_IL_HOST && @testset "MF6 example period data" begin
    exdir = joinpath(REFERENCE_DIR, "mf6examples")
    if !isdir(exdir)
        @info "Skipping the MF6 example period-data tests: $exdir not found (validation/fetch_reference.sh)"
    else
        rd(ex, file, ftype) = read_input_file(joinpath(exdir, ex, file); ftype, simdir = joinpath(exdir, ex))
        dims(ex, file) = grid_dims(rd(ex, file, "DIS6"))

        @testset "advtidal" begin
            ex = "ex-gwf-advtidal"
            g = dims(ex, "$ex.dis")
            @test g.mshape == [3, 15, 10]
            s, sp = read_period_data(rd(ex, "$ex.ghb", "GHB6"), g)
            p = period_data(sp, 4)  # block 1 applies to all 4 periods
            @test sp.iper == [1] && p === sp.data[1] && nbound(p) == 30
            @test cellid(g, p.nodeu[1]) == (2, 1, 10) && p.nodeu[1] == 160 && p.bound[2, 1] == 15.0 && p.boundname[1] == "ESTUARY-L2"
            @test cellid(g, p.nodeu[16]) == (3, 1, 10) && p.bound[2, 16] == 1500.0 && p.boundname[16] == "ESTUARY-L3"
            @test length(p.ts) == 30 && all(t -> t.name === :TIDES && t.col == 1 && !t.aux, p.ts) && all(isnan, p.bound[1, :])

            s, sp = read_period_data(rd(ex, "$ex.wel", "WEL6"), g)
            @test sp.iper == [2, 3, 4] && isnothing(period_data(sp, 1))
            p = period_data(sp, 2)
            @test nbound(p) == 3 && p.nodeu[1:2] == Int32[user_node(g, (1, 12, 3)), user_node(g, (3, 5, 8))]
            @test p.bound[1, 1] == -50.0 && p.boundname == ["", "WELL_1", "WELL_2"]
            @test p.ts == [TsRef(2, 1, false, :WELL_1_RATE), TsRef(3, 1, false, :WELL_2_RATE)]
            p = period_data(sp, 3)
            @test nbound(p) == 2 && p.boundname == ["WELL_2", "WELL_1"]
            p = period_data(sp, 4)
            @test nbound(p) == 5 && cellid(g, p.nodeu[5]) == (1, 14, 6) && p.bound[1, 3:5] == [-10.0, -20.0, -40.0]

            s, sp = read_period_data(rd(ex, "$ex.riv", "RIV6"), g)
            p = sp.data[1]
            @test nbound(p) == 20 && cellid(g, p.nodeu[6]) == (1, 6, 6) && p.bound[2:3, 6] == [1006.0, 35.4]
            @test p.boundname[6] == "RIV1_C6" && p.boundname[1] == "" && p.ts[6] == TsRef(6, 1, false, :RIVER_STAGE_1)
            @test p.ts[11].name === :RIVER_STAGE_2 && p.boundname[11] == "RIV2_UPPER"

            s, sp = read_period_data(rd(ex, "$ex.rch1", "RCH6"), g)
            p = sp.data[1]
            @test s.auxnames == ["MULTIPLIER"] && nbound(p) == 84 && cellid(g, p.nodeu[3]) == (1, 1, 3)
            @test p.auxvar[1, 3] == 0.5 && p.ts[3] == TsRef(3, 1, false, :RCH_1)
            s, sp = read_period_data(rd(ex, "$ex.rch3", "RCH6"), g)
            @test sp.data[1].auxvar[1, 1:3] == [0.5, 0.5, 1.0] && sp.data[1].ts[1].name === :RCH_3

            s, sp = read_period_data(rd(ex, "$ex.evt", "EVT6"), g)
            p = sp.data[1]
            @test nbound(p) == 150 && cellid(g, p.nodeu[150]) == (1, 15, 10)
            @test p.bound[:, 150] == [50.0, 4.0e-4, 10.0, 0.2, 0.5, 0.3, 0.1]

            sp = read_period_data(rd(ex, "$ex.sto", "STO6"), g)
            @test [period_data(sp, k) for k in 1:4] == [:steady_state, :transient, :transient, :transient]
            sp = read_period_data(rd(ex, "$ex.oc", "OC6"), g)
            @test period_data(sp, 4) == [OcRecord(:save, "HEAD", :all, Int[]), OcRecord(:save, "BUDGET", :all, Int[])]
            t = read_tdis_perioddata(rd(ex, "$ex.tdis", "TDIS6"))
            @test t.perlen == [1.0, 10.0, 10.0, 10.0] && t.nstp == [1, 120, 120, 120] && t.tsmult == ones(4)
        end

        @testset "twri01" begin
            ex = "ex-gwf-twri01"
            g = dims(ex, "$ex.dis")
            @test g.mshape == [5, 15, 15]
            sp = read_period_data(rd(ex, "$ex.rcha", "RCH6"), g)
            a = period_data(sp, 1)
            @test a.values["recharge"] == fill(3.0e-8, 225) && a.layer == ones(Int32, 225) && array_nodes(a, g) == Int32.(1:225)
            s, sp = read_period_data(rd(ex, "$ex.chd", "CHD6"), g)
            p = sp.data[1]
            @test nbound(p) == 30 && cellid(g, p.nodeu[16]) == (3, 1, 1) && p.nodeu[16] == 451 && all(==(0.0), p.bound)
            s, sp = read_period_data(rd(ex, "$ex.drn", "DRN6"), g)
            p = sp.data[1]
            @test nbound(p) == 9 && p.nodeu[4] == user_node(g, (1, 8, 5)) == 110 && p.bound[:, 4] == [20.0, 1.0] && p.bound[:, 9] == [100.0, 1.0]
            s, sp = read_period_data(rd(ex, "$ex.wel", "WEL6"), g)
            p = sp.data[1]
            @test nbound(p) == 15 && p.nodeu[1:2] == Int32[971, 501] && all(==(-5.0), p.bound)
            @test read_tdis_perioddata(rd(ex, "$ex.tdis", "TDIS6")).perlen == [86400.0]
        end

        @testset "fhb" begin
            ex = "ex-gwf-fhb"
            g = dims(ex, "$ex.dis")
            @test g.mshape == [1, 3, 10]
            s, sp = read_period_data(rd(ex, "$ex.chd", "CHD6"), g)
            p = period_data(sp, 3)
            @test s.ts_active && p.nodeu == Int32[10, 20, 30] && p.ts == [TsRef(i, 1, false, :CHDHEAD) for i in 1:3]
            s, sp = read_period_data(rd(ex, "$ex.wel", "WEL6"), g)
            @test sp.data[1].nodeu == Int32[11] && sp.data[1].ts == [TsRef(1, 1, false, :FLOWRATE)]
            sp = read_period_data(rd(ex, "$ex.sto", "STO6"), g)
            @test sp.iper == [1] && period_data(sp, 3) === :transient
            t = read_tdis_perioddata(rd(ex, "$ex.tdis", "TDIS6"))
            @test t.perlen == [400.0, 200.0, 400.0] && t.nstp == [10, 4, 6]
        end

        @testset "all in-scope examples" begin
            npkg = 0
            nblock = 0
            for (name, simdir) in in_scope_examples(; tiers = 0:7)
                @testset "$name" begin
                    for (model, files) in model_package_files(simdir)
                        g = grid_dims(only(filter(f -> f.dfn.subcomponent in ("DIS", "DISV", "DISU"), files)))
                        for f in files
                            blocks = find_blocks(f, "PERIOD")
                            isempty(blocks) && continue
                            r = read_period_data(f, g; simdir)
                            sp = r isa Tuple ? r[2] : r
                            @test sp isa StressPeriods
                            npkg += 1
                            nblock += length(blocks)
                        end
                    end
                end
            end
            @test npkg > 100
            @info "MF6 examples: period data of $npkg packages, $nblock PERIOD blocks"
        end

        @testset "GWF-GWF exchanges" begin
            # Every GWF6-GWF6 exchange of the in-scope examples (Tier 7), read with the
            # grids of its two models (mfsim.nam EXCHANGES: type, file, model 1, model 2).
            exchanges = Dict{String, ExchangeData}()
            for (name, simdir) in in_scope_examples(; tiers = 0:7)
                sim = read_input_file(joinpath(simdir, "mfsim.nam"); ftype = "SIM", component = "SIM", simdir)
                blk = find_block(sim, "EXCHANGES")
                isnothing(blk) && continue
                grids = Dict(
                    lowercase(m) => grid_dims(only(filter(f -> f.dfn.subcomponent in ("DIS", "DISV", "DISU"), files)))
                        for (m, files) in model_package_files(simdir)
                )
                for l in blk.lines
                    keyword(l, 1) == "GWF6-GWF6" || continue
                    f = read_input_file(joinpath(simdir, l[2]); ftype = "GWF6-GWF6", component = "EXG", simdir)
                    e = read_exchange_data(f, grids[lowercase(l[3])], grids[lowercase(l[4])])
                    @test length(e.nodem1) == length(e.nodem2) == length(e.ihc) > 0
                    exchanges[name] = e
                end
            end
            @test issubset(
                ["ex-gwf-u1gwfgwf-s1", "ex-gwf-u1gwfgwf-s2", "ex-gwf-u1gwfgwf-s3", "ex-gwf-u1gwfgwf-s4", "ex-gwf-lgrv-lgr", "ex-gwf-spbc"],
                keys(exchanges),
            )
            # Hand-checked rows. u1gwfgwf-s1: outer 1×7×7 → inner 1×9×9, aux and boundnames.
            e = exchanges["ex-gwf-u1gwfgwf-s1"]
            @test length(e.ihc) == 36 && e.auxnames == ["ANGLDEGX", "CDIST"]
            @test (e.nodem1[1], e.nodem2[1], e.ihc[1]) == (16, 1, 1) && (e.cl1[1], e.cl2[1], e.hwva[1]) == (50.0, 16.66666667, 33.33333333)
            @test e.auxvar[:, 1] == [0.0, 74.53559925] && e.boundname[1] == "LEFT"
            @test (e.nodem1[10], e.nodem2[10]) == (38, 73) && e.auxvar[1, 10] == 90.0 && e.boundname[10] == "BOTTOM"
            # spbc: a model (190×1×100) exchanging with itself: column 1 to column 100.
            e = exchanges["ex-gwf-spbc"]
            @test length(e.ihc) == 190 && (e.nodem1[10], e.nodem2[10]) == (901, 1000)
            @test (e.cl1[10], e.cl2[10], e.hwva[10]) == (0.03, 0.03, 1.0) && e.auxvar[:, 10] == [90.0, 0.06] && isempty(e.boundname)
            # lgrv-lgr: parent 9×61×49 → child 25×90×78.
            e = exchanges["ex-gwf-lgrv-lgr"]
            @test length(e.ihc) == 8400 && (e.nodem1[2], e.nodem2[2]) == (18 * 49 + 16, 1)
            @test (e.cl1[2], e.cl2[2], e.hwva[2]) == (37.5, 12.5, 35.0) && e.auxvar[:, 2] == [270.0, 61.03277808]
        end
    end
end

# T6.20: integers written as reals outside arrays (dimensions, option values, block
# headers, list records, observation cellids; test/models/int_reals): mf6 6.8.2 reads them
# truncated toward zero (NROW 3.9 is 3, NSTP 2.9 is 2, PERIOD 2.5 is period 2, cellid
# (1, 3, 4.5) is (1, 3, 4)); a boundary name in an observation stays a name.
@testset "Integers written as reals: run parity against mf6" begin
    src = joinpath(@__DIR__, "..", "models", "int_reals")
    sim = load_simulation(src)
    @test (sim.models[1].dis.nrow, sim.models[1].dis.ncol) == (3, 5)
    @test sim.tdis.nstp == [1, 2]
    if !isfile(RUN_MF6)
        @info "Skipping int_reals: mf6 not found at $RUN_MF6"
    else
        mktempdir() do tmp
            dir = joinpath(tmp, "int_reals")
            cp(src, dir)
            chmod(dir, 0o755; recursive = true)
            @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir), String))
            _run_parity("int_reals", dir; presets = _IL_PRESETS)
        end
    end
end

# T6.21: a value missing at the end of a line. URWORD returns 0 there; what mf6 6.8.2 then
# does depends on the reader. BlockParser `GetInteger`/`GetDouble` (options, dimensions,
# list records, block headers, array control records, GNC, ATS, time series) stop with
# `ReadScalarError`; Dis.f90 `nodeu_from_string` (observation cellids) takes the 0 and
# reports the cell as outside of the grid; other readers have their own message. Each case
# edits one line of a test model; `msg` is mf6 6.8.2's first error (checked against mf6
# itself when it is available) and must equal the port's message (blanks normalized: MF6
# wraps its error report).
const _MV_MODELS = joinpath(@__DIR__, "..", "models")
const _MV_CASES = [
    # options and dimensions with a value (keywords in upper case in MF6's line)
    ("dims NROW", "missing_values", "mv.dis", "NROW  3", "nrow", "Error in block DIMENSIONS. Could not read variable of type INTEGER from the following line: 'NROW'."),
    ("ims OUTER_DVCLOSE", "missing_values", "mv.ims", "OUTER_DVCLOSE  1.0e-9", "OUTER_DVCLOSE", "Error in block NONLINEAR. Could not read variable of type DOUBLE PRECISION from the following line: 'OUTER_DVCLOSE'."),
    ("record value", "missing_values", "mv.npf", "REWET  WETFCT  1.0  IWETIT  1", "REWET  WETFCT", "Error in block OPTIONS. Could not read variable of type DOUBLE PRECISION from the following line: 'REWET  WETFCT'."),
    ("record first value", "missing_values", "mv.ims", "INNER_RCLOSE  1.0e-6", "INNER_RCLOSE", "Error in block LINEAR. Could not read variable of type DOUBLE PRECISION from the following line: 'INNER_RCLOSE'."),
    ("nested record", "missing_values", "mv.oc", "  HEAD  FILEOUT  mv.hds\n", "  HEAD  FILEOUT  mv.hds\n  HEAD  PRINT_FORMAT  COLUMNS  10  WIDTH\n", "Error in block OPTIONS. Could not read variable of type INTEGER from the following line: 'HEAD  PRINT_FORMAT  COLUMNS  10  WIDTH'."),
    ("obs DIGITS", "missing_values", "mv.obs", "DIGITS  10", "DIGITS", "Error in block OPTIONS. Could not read variable of type INTEGER from the following line: 'DIGITS'."),
    ("ats MAXATS", "multimodel/exchange_keephead", "exchange_keephead.ats", "  MAXATS  1", "  MAXATS", "Error in block DIMENSIONS. Could not read variable of type INTEGER from the following line: 'MAXATS'."),
    ("ts SFAC", "ts_tas", "tsm.ghb.ts", "  SFAC  2.0", "  SFAC", "Error reading numeric value from: \"\""),
    ("ts SFACS", "ts_tas", "tsm.chd.ts", "  SFACS  1.0  0.5", "  SFACS  1.0", "Error in block ATTRIBUTES. Could not read variable of type DOUBLE PRECISION from the following line: 'SFACS  1.0'."),
    ("tas SFAC", "ts_tas", "tsm.evt.tas", "  METHOD  stepwise\n", "  METHOD  stepwise\n  SFAC\n", "Error reading numeric SFAC value from \"\""),
    # list records (the line as written)
    ("list double", "missing_values", "mv.chd", "  1  3  1  10.0", "  1  3  1", "Error in block PERIOD. Could not read variable of type DOUBLE PRECISION from the following line: '1  3  1'."),
    ("list cellid", "missing_values", "mv.chd", "  1  3  1  10.0", "  1  3", "Error in block PERIOD. Could not read variable of type INTEGER from the following line: '1  3'."),
    ("list with boundnames", "missing_values", "mv.wel", "  1  3  4  -20.0  well_b", "  1  3  4", "Error in block PERIOD. Could not read variable of type DOUBLE PRECISION from the following line: '1  3  4'."),
    ("list time series", "ts_tas", "tsm.chd", "  1 2 1 1.5", "  1 2 1", "Error in list input. Expected numeric value or time-series name, but found ''."),
    ("tdis perioddata", "missing_values", "mv.tdis", "  10.0  2  1.0", "  10.0", "Error in block PERIODDATA. Could not read variable of type INTEGER from the following line: '10.0'."),
    ("exchangedata", "multimodel/exchange_keephead", "exchange_keephead.gwfgwf", "  1  1  10  1  1  1  1  50.0  50.0  100.0  0.0  100.0", "  1  1  10  1  1  1  1  50.0  50.0  100.0  0.0", "Error in block EXCHANGEDATA. Could not read variable of type DOUBLE PRECISION from the following line: '1  1  10  1  1  1  1  50.0  50.0  100.0  0.0'."),
    ("ats perioddata", "multimodel/exchange_keephead", "exchange_keephead.ats", "  2  2000.0  1.0e-3  2200.0  1.0  100.0", "  2  2000.0  1.0e-3  2200.0  1.0", "Error in block PERIODDATA. Could not read variable of type DOUBLE PRECISION from the following line: '2  2000.0  1.0e-3  2200.0  1.0'."),
    ("gncdata", "gnc/gnc_disv", "gnc_disv.gnc", "  1  10  1  15  1  9  0.3333333333333333", "  1  10  1  15  1", "Error in block GNCDATA. Could not read variable of type INTEGER from the following line: '1  10  1  15  1'."),
    ("disv vertices", "gnc/gnc_disv", "gnc_disv.disv", "  2  90.0  630.0", "  2  90.0", "Error in block VERTICES. Could not read variable of type DOUBLE PRECISION from the following line: '2  90.0'."),
    ("hfb", "hfb_conv", "hfbc.hfb", "  1  1  6  1  1  7  1.0e-3", "  1  1  6  1  1  7", "Error in block PERIOD. Could not read variable of type DOUBLE PRECISION from the following line: '1  1  6  1  1  7'."),
    ("tvk value", "tv/tvk01", "gwf_tvk01.npf.tvk", "  1  1  2  K  1.0", "  1  1  2  k", "Error in block PERIOD. Could not read variable of type DOUBLE PRECISION from the following line: '1  1  2  k'."),
    ("tvk setting", "tv/tvk01", "gwf_tvk01.npf.tvk", "  1  1  2  K  1.0", "  1  1  2", "Unrecognized keystring keyword \"\" in PERIOD block."),
    ("ts values", "ts_tas", "tsm.chd.ts", "   250.0   3.0   4.0", "   250.0   3.0", "Error in block TIMESERIES. Could not read variable of type DOUBLE PRECISION from the following line: '250.0   3.0'."),
    # block headers
    ("period header", "missing_values", "mv.chd", "BEGIN period  1", "begin period", "Error in block PERIOD. Could not read variable of type INTEGER from the following line: 'BEGIN PERIOD'."),
    ("solutiongroup header", "missing_values", "mfsim.nam", "BEGIN solutiongroup  1", "BEGIN solutiongroup", "Error in block SOLUTIONGROUP. Could not read variable of type INTEGER from the following line: 'BEGIN SOLUTIONGROUP'."),
    ("tas time header", "ts_tas", "tsm.evt.tas", "BEGIN time 120.0", "BEGIN time", "Error in block TIME. Could not read variable of type DOUBLE PRECISION from the following line: 'BEGIN TIME'."),
    # array control records
    ("array CONSTANT", "missing_values", "mv.dis", "  delr\n    CONSTANT  100.0", "  delr\n    CONSTANT", "Error in block GRIDDATA. Could not read variable of type DOUBLE PRECISION from the following line: 'CONSTANT'."),
    ("array CONSTANT int", "missing_values", "mv.npf", "  icelltype\n    CONSTANT  0", "  icelltype\n    constant", "Error in block GRIDDATA. Could not read variable of type INTEGER from the following line: 'CONSTANT'."),
    ("array FACTOR", "multimodel/exchange_keephead", "right.dis", "    INTERNAL  FACTOR  1.0\n", "    INTERNAL  FACTOR\n", "Error in block GRIDDATA. Could not read variable of type DOUBLE PRECISION from the following line: 'INTERNAL  FACTOR'."),
    ("array IPRN", "multimodel/exchange_keephead", "right.dis", "    INTERNAL  FACTOR  1.0\n", "    INTERNAL  FACTOR  1.0  IPRN\n", "Error in block GRIDDATA. Could not read variable of type INTEGER from the following line: 'INTERNAL  FACTOR  1.0  IPRN'."),
    # observation cellids (nodeu_from_string: the missing index is 0)
    ("obs cellid", "missing_values", "mv.obs", "  h1  HEAD  1  2  3", "  h1  HEAD  1  2", "Column number in list (0) is outside of the grid. Node number in list (-1) is outside of the grid. Cell number cannot be determined in line '1  2'."),
    ("obs FLOW-JA-FACE", "missing_values", "mv.obs", "  h1  HEAD  1  2  3", "  h1  FLOW-JA-FACE  1  2  3  1  2", "Column number in list (0) is outside of the grid. Node number in list (-1) is outside of the grid. Cell number cannot be determined in line '1  2  3  1  2'."),
    ("package obs cellid", "missing_values", "mv.wel.obs", "  qb  WEL  1  3  4", "  qb  WEL  1  3", "Column number in list (0) is outside of the grid. Node number in list (-1) is outside of the grid. Cell number cannot be determined in line '1  3'."),
    ("obs outside", "missing_values", "mv.obs", "  h1  HEAD  1  2  3", "  h1  HEAD  2  4  9", "Layer number in list (2) is outside of the grid. Row number in list (4) is outside of the grid. Column number in list (9) is outside of the grid. Node number in list (-1) is outside of the grid. Cell number cannot be determined in line '2  4  9'."),
    # T6.21 review: missing strings ('' from GetString) and what the readers then do
    ("record second word", "ts_tas", "tsm.ghb", "TS6  FILEIN  tsm.ghb.ts", "TS6  X", "Input file tag not found: \"X\" in block \"OPTIONS\"."),
    ("string option", "missing_values", "mv.npf", "BEGIN options", "BEGIN options\n  ALTERNATIVE_CELL_AVERAGING", "Unrecognized input value for ALTERNATIVE_CELL_AVERAGING option."),
    ("TDIS6", "missing_values", "mfsim.nam", "  TDIS6  mv.tdis", "  TDIS6", "TIMING block variable TDIS6 is unset in simulation control input."),
    ("package file name", "missing_values", "mv.nam", "  DIS6  mv.dis  dis", "  DIS6", "File unspecified, cannot load model or package type \"DIS6\"."),
    ("ts METHOD", "ts_tas", "tsm.ghb.ts", "  METHOD  linear", "  METHOD", "Unknown interpolation method: \"\""),
    ("ts NAME", "ts_tas", "tsm.ghb.ts", "  NAME  gcond", "  NAME", "Error: NAME attribute not provided before METHOD in file: tsm.ghb.ts"),
    ("ts NAMES", "ts_tas", "tsm.chd.ts", "  NAMES  chd_a  chd_b", "  NAMES", "Error: NAME attribute not provided before METHODS in file: tsm.chd.ts"),
    ("tas METHOD", "ts_tas", "tsm.evt.tas", "  METHOD  stepwise", "  METHOD", "Unknown interpolation method: \"\""),
    ("oc SAVE", "missing_values", "mv.oc", "  SAVE  HEAD  ALL", "  SAVE", "Input OC period block rtype not found:  \"\"."),
    ("oc HEAD", "missing_values", "mv.oc", "  HEAD  FILEOUT  mv.hds", "  HEAD", " REQUESTING TO SAVE HEAD BUT HEAD SAVE FILE NOT SPECIFIED. HEAD SAVE FILE MUST BE SPECIFIED IN OUTPUT CONTROL OPTIONS."),
    ("oc no BUDGET file", "missing_values", "mv.oc", "  BUDGET  FILEOUT  mv.cbc\n", "", " REQUESTING TO SAVE BUDGET BUT BUDGET SAVE FILE NOT SPECIFIED. BUDGET SAVE FILE MUST BE SPECIFIED IN OUTPUT CONTROL OPTIONS."),
    # no ID string: Observe.f90 takes the last letter of the type as the ID string
    ("obs no ID", "missing_values", "mv.obs", "  h1  HEAD  1  2  3", "  h1  head", "Error converting \"D\" to an integer in following line:"),
]

_IL_HOST && @testset "Values missing at the end of a line: MF6's messages" begin
    for (name, model, file, old, new, msg) in _MV_CASES
        mktempdir() do tmp
            dir = joinpath(tmp, "m")
            cp(joinpath(_MV_MODELS, model), dir)
            chmod(dir, 0o755; recursive = true)
            p = joinpath(dir, file)
            t = read(p, String)
            @test occursin(old, t)
            write(p, replace(t, old => new; count = 1))
            e = input_error_of(() -> load_simulation(dir))
            @testset "$name" begin
                @test e isa MF6InputError
                @test _mv_port(e.msg) == _mv_norm(msg)
                if isfile(RUN_MF6)
                    out = read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir)); stderr = devnull), String)
                    @test _mv_mf6_error(out) == _mv_norm(msg)
                end
            end
        end
    end
    isfile(RUN_MF6) || @info "mf6 not found at $RUN_MF6: the missing-value messages are checked against the recorded ones only"
end

# T6.21: missing values that mf6 6.8.2 accepts (test/models/missing_values): MXITER without
# a value keeps the default 1 (`read(fname, *, iostat)`), OC FREQUENCY without one is 0 (no
# step) and STEPS none (TimeStepSelect.f90, urword without errors), an NPF REWET record
# ends at the end of the line (IHDWET 0), TS6 without FILEIN is just the keyword, and a
# package observation without an ID string has the boundary name "L" (Observe.f90: the
# last letter of the type).
@testset "Values missing at the end of a line that MF6 accepts: run parity against mf6" begin
    src = joinpath(_MV_MODELS, "missing_values")
    sim = load_simulation(src)
    @test only(sim.solution_groups).mxiter == 1
    oc = ModflowGPU.period_data(sim.models[1].oc.periods, 1)
    @test any(r -> r.setting === :frequency && r.steps == [0], oc) && any(r -> r.setting === :steps && isempty(r.steps), oc)
    @test sim.models[1].npf.rewet && sim.models[1].npf.ihdwet == 0
    wel = only(b for b in sim.models[1].boundaries if b isa ModflowGPU.BoundarySpec{:WEL})
    qd = only(filter(e -> e.name == "QD", only(wel.obs.outputs).observations))
    @test qd.boundname == "L" && isempty(qd.cells)
    if !isfile(RUN_MF6)
        @info "Skipping missing_values: mf6 not found at $RUN_MF6"
    else
        mktempdir() do tmp
            dir = joinpath(tmp, "missing_values")
            cp(src, dir)
            chmod(dir, 0o755; recursive = true)
            @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir), String))
            _run_parity("missing_values", dir; presets = _IL_PRESETS)
        end
    end
end

# T6.22: files MF6 cannot open. InputOutput.f90 `openfile` stops with 'Could not open "X"
# on unit N. Specified file status OLD. ...'; ModflowGPU gives the same message without
# MF6's internal unit number (" on unit N", also u9rdcom's "from unit: N"). One case per
# kind of place: missing input files (name files, package files, OPEN/CLOSE in arrays and
# lists, FILEIN), blank FILEIN/FILEOUT names (MF6 opens "", or 'File unspecified' where it
# loads through `open_mf6file`), output files in a directory that does not exist, and
# files that may not be read or written. `msg` is mf6 6.8.2's first error (checked against
# mf6 itself when it is available); `pre` changes the directory first; `init` cases fail
# when the output is opened (`initialize`), the others at load.
function _of(f, iostat; status = "OLD", binary = false)
    form, access = binary ? ("UNFORMATTED", "STREAM") : ("FORMATTED", "SEQUENTIAL")
    return "Could not open \"$f\". Specified file status $status. Specified file format $form. Specified file access $access. " *
        "Specified file action $(status == "OLD" ? "READ" : "READWRITE"). IOSTAT error number $iostat. STOP EXECUTION in subroutine openfile()."
end
_of_out(f, iostat; binary = false) = _of(f, iostat; status = "REPLACE", binary)
const _OF_CHD = "  1  1  1  10.0\n  1  2  1  10.0\n  1  3  1  10.0"
_of_sub(dir) = mkdir(joinpath(dir, "sub"))
_of_noread(f) = dir -> chmod(joinpath(dir, f), 0o000)
const _OF_CASES = [
    # missing input files (IOSTAT 29)
    (name = "model name file", model = "missing_values", file = "mfsim.nam", old = "gwf6  mv.nam", new = "gwf6  nofile.nam", msg = _of("nofile.nam", 29)),
    (name = "exchange file", model = "multimodel/exchange_keephead", file = "mfsim.nam", old = "exchange_keephead.gwfgwf", new = "nofile.gwfgwf", msg = _of("nofile.gwfgwf", 29)),
    (name = "solution file", model = "missing_values", file = "mfsim.nam", old = "ims6  mv.ims", new = "ims6  nofile.ims", msg = _of("nofile.ims", 29)),
    (name = "TDIS6 file", model = "missing_values", file = "mfsim.nam", old = "TDIS6  mv.tdis", new = "TDIS6  nofile.tdis", msg = "Simulation TIMING input file \"nofile.tdis\" does not exist."),
    (name = "package file", model = "missing_values", file = "mv.nam", old = "DIS6  mv.dis", new = "DIS6  nofile.dis", msg = _of("nofile.dis", 29)),
    (name = "boundary package file", model = "missing_values", file = "mv.nam", old = "CHD6  mv.chd", new = "CHD6  nofile.chd", msg = _of("nofile.chd", 29)),
    (name = "OBS6 package file", model = "missing_values", file = "mv.nam", old = "OBS6  mv.obs", new = "OBS6  nofile.obs", msg = _of("nofile.obs", 29)),
    (name = "array OPEN/CLOSE", model = "missing_values", file = "mv.dis", old = "delr\n    CONSTANT  100.0", new = "delr\n    OPEN/CLOSE  nofile.txt", msg = _of("nofile.txt", 29)),
    (name = "binary array OPEN/CLOSE", model = "missing_values", file = "mv.dis", old = "delr\n    CONSTANT  100.0", new = "delr\n    OPEN/CLOSE  nofile.bin  (BINARY)", msg = _of("nofile.bin", 29; binary = true)),
    (name = "READARRAYGRID OPEN/CLOSE", model = "arraygrid", file = "ag.rivg", old = "OPEN/CLOSE  ag_stage.txt", new = "OPEN/CLOSE  nofile.txt", msg = _of("nofile.txt", 29)),
    (name = "TAS6 array OPEN/CLOSE", model = "ts_tas", file = "tsm.evt.tas", old = "BEGIN time 0.0\n  CONSTANT  2.0e-4", new = "BEGIN time 0.0\n  OPEN/CLOSE  nofile.txt", msg = _of("nofile.txt", 29)),
    (name = "list OPEN/CLOSE", model = "missing_values", file = "mv.chd", old = _OF_CHD, new = "  OPEN/CLOSE  nofile.txt", msg = _of("nofile.txt", 29)),
    (name = "binary list OPEN/CLOSE", model = "missing_values", file = "mv.chd", old = _OF_CHD, new = "  OPEN/CLOSE  nofile.bin  (BINARY)", msg = "Specified OPEN/CLOSE file nofile.bin does not exist"),
    (name = "TS6 FILEIN", model = "ts_tas", file = "tsm.ghb", old = "TS6  FILEIN  tsm.ghb.ts", new = "TS6  FILEIN  nofile.ts", msg = _of("nofile.ts", 29)),
    (name = "TAS6 FILEIN", model = "ts_tas", file = "tsm.evta", old = "TAS6  FILEIN  tsm.evt.tas", new = "TAS6  FILEIN  nofile.tas", msg = _of("nofile.tas", 29)),
    (name = "OBS6 FILEIN", model = "missing_values", file = "mv.wel", old = "OBS6  FILEIN  mv.wel.obs", new = "OBS6  FILEIN  nofile.obs", msg = _of("nofile.obs", 29)),
    (name = "ATS6 FILEIN", model = "multimodel/exchange_keephead", file = "exchange_keephead.tdis", old = "ATS6  FILEIN  exchange_keephead.ats", new = "ATS6  FILEIN  nofile.ats", msg = _of("nofile.ats", 29)),
    (name = "exchange GNC6 FILEIN", model = "gnc/gnc_lgr", file = "gnclgr.gwfgwf", old = "GNC6  FILEIN  gnclgr.gnc", new = "GNC6  FILEIN  nofile.gnc", msg = _of("nofile.gnc", 29)),
    (name = "TVK6 FILEIN", model = "tv/tvk01", file = "gwf_tvk01.npf", old = "TVK6  FILEIN  gwf_tvk01.npf.tvk", new = "TVK6  FILEIN  nofile.tvk", msg = _of("nofile.tvk", 29)),
    (name = "mfsim.nam", model = "missing_values", file = "mfsim.nam", old = "", new = "", pre = dir -> rm(joinpath(dir, "mfsim.nam")), msg = "mf6: mfsim.nam is not present in working directory."),
    # blank names: '' or a FILEIN/FILEOUT at the end of the line (IOSTAT 43)
    (name = "model ''", model = "missing_values", file = "mfsim.nam", old = "gwf6  mv.nam", new = "gwf6  ''", msg = "File unspecified, cannot load model or package type \"GWF6\"."),
    (name = "exchange ''", model = "multimodel/exchange_keephead", file = "mfsim.nam", old = "exchange_keephead.gwfgwf", new = "''", msg = "File unspecified, cannot load model or package type \"GWF6-GWF6\"."),
    (name = "solution ''", model = "missing_values", file = "mfsim.nam", old = "ims6  mv.ims", new = "ims6  ''", msg = _of("", 43)),
    (name = "model record without file", model = "missing_values", file = "mfsim.nam", old = "gwf6  mv.nam  mv", new = "gwf6", msg = "File unspecified, cannot load model or package type \"GWF6\"."),
    (name = "model record without name", model = "missing_values", file = "mfsim.nam", old = "gwf6  mv.nam  mv", new = "gwf6  mv.nam", msg = "Invalid model name: MV"),
    (name = "solution record without file", model = "missing_values", file = "mfsim.nam", old = "ims6  mv.ims  mv", new = "ims6", msg = _of("", 43)),
    (name = "exchange record without file", model = "multimodel/exchange_keephead", file = "mfsim.nam", old = "GWF6-GWF6  exchange_keephead.gwfgwf  left  right", new = "GWF6-GWF6", msg = "Exchange has invalid (unrecognized) model name(s):"),
    (name = "exchange with an unknown model", model = "multimodel/exchange_keephead", file = "mfsim.nam", old = "exchange_keephead.gwfgwf  left  right", new = "exchange_keephead.gwfgwf  left  nomodel", msg = "Exchange has invalid (unrecognized) model name(s): NOMODEL"),
    (name = "package ''", model = "missing_values", file = "mv.nam", old = "OC6  mv.oc", new = "OC6  ''", msg = "File unspecified, cannot load model or package type \"OC6\"."),
    (name = "boundary package ''", model = "missing_values", file = "mv.nam", old = "CHD6  mv.chd", new = "CHD6  ''", msg = _of("", 43)),
    (name = "array OPEN/CLOSE without name", model = "missing_values", file = "mv.dis", old = "delr\n    CONSTANT  100.0", new = "delr\n    OPEN/CLOSE", msg = _of("", 43)),
    (name = "list OPEN/CLOSE without name", model = "missing_values", file = "mv.chd", old = _OF_CHD, new = "  OPEN/CLOSE", msg = _of("", 43)),
    (name = "TS6 FILEIN without name", model = "ts_tas", file = "tsm.ghb", old = "TS6  FILEIN  tsm.ghb.ts", new = "TS6  FILEIN", msg = _of("", 43)),
    (name = "TAS6 FILEIN without name", model = "ts_tas", file = "tsm.evta", old = "TAS6  FILEIN  tsm.evt.tas", new = "TAS6  FILEIN", msg = _of("", 43)),
    (name = "OBS6 FILEIN without name", model = "missing_values", file = "mv.wel", old = "OBS6  FILEIN  mv.wel.obs", new = "OBS6  FILEIN", msg = _of("", 43)),
    (name = "OBS6 FILEIN ''", model = "missing_values", file = "mv.wel", old = "OBS6  FILEIN  mv.wel.obs", new = "OBS6  FILEIN  ''", msg = _of("", 43)),
    (name = "ATS6 FILEIN without name", model = "multimodel/exchange_keephead", file = "exchange_keephead.tdis", old = "ATS6  FILEIN  exchange_keephead.ats", new = "ATS6  FILEIN", msg = _of("", 43)),
    (name = "exchange GNC6 FILEIN without name", model = "gnc/gnc_lgr", file = "gnclgr.gwfgwf", old = "GNC6  FILEIN  gnclgr.gnc", new = "GNC6  FILEIN", msg = _of("", 43)),
    (name = "exchange OBS6 FILEIN without name", model = "multimodel/exchange_keephead", file = "exchange_keephead.gwfgwf", old = "BEGIN options", new = "BEGIN options\n  OBS6  FILEIN", msg = _of("", 43)),
    (name = "TVK6 FILEIN without name", model = "tv/tvk01", file = "gwf_tvk01.npf", old = "TVK6  FILEIN  gwf_tvk01.npf.tvk", new = "TVK6  FILEIN", msg = "File unspecified, cannot load model or package type \"TVK6\"."),
    (name = "HEAD FILEOUT without name", model = "missing_values", file = "mv.oc", old = "HEAD  FILEOUT  mv.hds", new = "HEAD  FILEOUT", msg = _of_out("", 43; binary = true)),
    (name = "BUDGETCSV FILEOUT without name", model = "missing_values", file = "mv.oc", old = "BEGIN options", new = "BEGIN options\n  BUDGETCSV  FILEOUT", msg = _of_out("", 43)),
    (name = "GRB6 FILEOUT without name", model = "missing_values", file = "mv.dis", old = "LENGTH_UNITS  meters", new = "LENGTH_UNITS  meters\n  GRB6  FILEOUT", msg = _of_out("", 43; binary = true)),
    (name = "CSV_OUTER_OUTPUT FILEOUT without name", model = "missing_values", file = "mv.ims", old = "PRINT_OPTION  SUMMARY", new = "PRINT_OPTION  SUMMARY\n  CSV_OUTER_OUTPUT  FILEOUT", msg = _of_out("", 43)),
    (name = "AUTO_FLOW_REDUCE_CSV FILEOUT without name", model = "afr", file = "afr.wel", old = "BEGIN options", new = "BEGIN options\n  AUTO_FLOW_REDUCE_CSV  FILEOUT", msg = _of_out("", 43)),
    (name = "LIST without name", model = "missing_values", file = "mv.nam", old = "SAVE_FLOWS", new = "SAVE_FLOWS\n  LIST", msg = _of_out("", 43)),
    (name = "OBS CONTINUOUS FILEOUT without name", model = "missing_values", file = "mv.obs", old = "FILEOUT  mv.obs.csv", new = "FILEOUT", msg = "Error reading OBS input file, likely due to bad block or missing file name."),
    # output files in a directory that does not exist (29) or that are a directory (30)
    (name = "HEAD FILEOUT directory", model = "missing_values", file = "mv.oc", old = "HEAD  FILEOUT  mv.hds", new = "HEAD  FILEOUT  nodir/mv.hds", msg = _of_out("nodir/mv.hds", 29; binary = true)),
    (name = "LIST directory", model = "missing_values", file = "mv.nam", old = "SAVE_FLOWS", new = "SAVE_FLOWS\n  LIST  nodir/mv.lst", msg = _of_out("nodir/mv.lst", 29)),
    (name = "GRB6 FILEOUT directory", model = "missing_values", file = "mv.dis", old = "LENGTH_UNITS  meters", new = "LENGTH_UNITS  meters\n  GRB6  FILEOUT  nodir/mv.grb", msg = _of_out("nodir/mv.grb", 29; binary = true)),
    (name = "CSV_INNER_OUTPUT FILEOUT directory", model = "missing_values", file = "mv.ims", old = "PRINT_OPTION  SUMMARY", new = "PRINT_OPTION  SUMMARY\n  CSV_INNER_OUTPUT  FILEOUT  nodir/x.csv", msg = _of_out("nodir/x.csv", 29)),
    (name = "OBS CONTINUOUS FILEOUT directory", model = "missing_values", file = "mv.obs", old = "FILEOUT  mv.obs.csv", new = "FILEOUT  nodir/mv.obs.csv", msg = _of_out("nodir/mv.obs.csv", 29)),
    (name = "HEAD FILEOUT is a directory", model = "missing_values", file = "mv.oc", old = "HEAD  FILEOUT  mv.hds", new = "HEAD  FILEOUT  sub", pre = _of_sub, msg = _of_out("sub", 30; binary = true)),
    # a directory named as an input file
    (name = "package file is a directory", model = "missing_values", file = "mv.nam", old = "DIS6  mv.dis", new = "DIS6  sub", pre = _of_sub, msg = "u9rdcom: Could not read from unit:"),
    (name = "list OPEN/CLOSE directory", model = "missing_values", file = "mv.chd", old = _OF_CHD, new = "  OPEN/CLOSE  sub", pre = _of_sub, msg = "u9rdcom: Could not read from unit:"),
    (name = "TDIS6 directory", model = "missing_values", file = "mfsim.nam", old = "TDIS6  mv.tdis", new = "TDIS6  sub", pre = _of_sub, msg = "Simulation TIMING input file \"sub\" does not exist."),
    (name = "binary list OPEN/CLOSE directory", model = "missing_values", file = "mv.chd", old = _OF_CHD, new = "  OPEN/CLOSE  sub  (BINARY)", pre = _of_sub, msg = "Specified OPEN/CLOSE file sub does not exist"),
    # files that may not be read or written (9)
    (name = "package file not readable", model = "missing_values", file = "mv.dis", old = "", new = "", pre = _of_noread("mv.dis"), msg = _of("mv.dis", 9), perm = true),
    (name = "binary list file not readable", model = "missing_values", file = "mv.chd", old = _OF_CHD, new = "  OPEN/CLOSE  b.bin  (BINARY)", pre = dir -> (touch(joinpath(dir, "b.bin")); chmod(joinpath(dir, "b.bin"), 0o000)), msg = _of("b.bin", 9; binary = true), perm = true),
    (name = "HEAD FILEOUT not writable", model = "missing_values", file = "mv.oc", old = "HEAD  FILEOUT  mv.hds", new = "HEAD  FILEOUT  ro/mv.hds", pre = dir -> (mkdir(joinpath(dir, "ro")); chmod(joinpath(dir, "ro"), 0o555)), msg = _of_out("ro/mv.hds", 9; binary = true), perm = true, init = true),
]

# mf6's first error without its unit numbers.
_of_mf6_error(out) = (e = _mv_mf6_error(out); isnothing(e) ? e : replace(e, r" on unit \d+\." => ".", r"from unit: \d+" => "from unit:"))

_IL_HOST && @testset "Files MF6 cannot open: MF6's openfile messages" begin
    root = Sys.isunix() && ccall(:geteuid, Cuint, ()) == 0
    for c in _OF_CASES
        get(c, :perm, false) && root && continue  # root reads and writes everything
        mktempdir() do tmp
            dir = joinpath(tmp, "m")
            cp(joinpath(_MV_MODELS, c.model), dir)
            chmod(dir, 0o755; recursive = true)
            if !isempty(c.old)
                p = joinpath(dir, c.file)
                t = read(p, String)
                @test occursin(c.old, t)
                write(p, replace(t, c.old => c.new; count = 1))
            end
            haskey(c, :pre) && c.pre(dir)
            @testset "$(c.name)" begin
                if get(c, :init, false)
                    sim = load_simulation(dir)
                    e = input_error_of(() -> ModflowGPU.finalize(ModflowGPU.initialize(sim; outdir = dir)))
                else
                    e = input_error_of(() -> load_simulation(dir))
                end
                @test e isa MF6InputError
                @test _mv_port(e.msg) == _mv_norm(c.msg)
                if isfile(RUN_MF6)
                    out = read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir)); stderr = devnull), String)
                    @test _of_mf6_error(out) == _mv_norm(c.msg)
                end
            end
        end
    end
    isfile(RUN_MF6) || @info "mf6 not found at $RUN_MF6: the file-open messages are checked against the recorded ones only"
end

# T6.22: `FILEIN` or `FILEOUT` alone on an options line is the keyword alone (LoadMf6File.f90
# `parse_record_tag`; no effect) where the block has it; mf6 6.8.2 runs these. In OC
# OPTIONS (no FILEIN variable) it is 'Input file tag not found'.
_IL_HOST && @testset "FILEIN and FILEOUT alone on a line" begin
    for (model, file, old, new) in (
            ("missing_values", "mv.wel", "OBS6  FILEIN  mv.wel.obs", "OBS6  FILEIN  mv.wel.obs\n  FILEIN"),
            ("missing_values", "mv.npf", "SAVE_FLOWS", "SAVE_FLOWS\n  FILEIN"),
            ("missing_values", "mv.oc", "BEGIN options", "BEGIN options\n  FILEOUT"),
            ("missing_values", "mfsim.nam", "BEGIN options", "BEGIN options\n  FILEIN"),
            ("ts_tas", "tsm.ghb", "TS6  FILEIN  tsm.ghb.ts", "TS6  FILEIN  tsm.ghb.ts\n  FILEIN"),
        )
        mktempdir() do tmp
            dir = joinpath(tmp, "m")
            cp(joinpath(_MV_MODELS, model), dir)
            chmod(dir, 0o755; recursive = true)
            p = joinpath(dir, file)
            t = read(p, String)
            write(p, replace(t, old => new; count = 1))
            @testset "$file $(strip(last(split(new, '\n'))))" begin
                @test load_simulation(dir) isa ModflowGPU.SimulationSpec
                isfile(RUN_MF6) && @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir), String))
            end
        end
    end
    mktempdir() do tmp
        dir = joinpath(tmp, "m")
        cp(joinpath(_MV_MODELS, "missing_values"), dir)
        chmod(dir, 0o755; recursive = true)
        p = joinpath(dir, "mv.oc")
        write(p, replace(read(p, String), "BEGIN options" => "BEGIN options\n  FILEIN"; count = 1))
        msg = "Input file tag not found: \"FILEIN\" in block \"OPTIONS\"."
        @test _mv_port(input_error_of(() -> load_simulation(dir)).msg) == msg
        isfile(RUN_MF6) && @test _of_mf6_error(read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir)); stderr = devnull), String)) == msg
    end
end

# T6.22 review: a value given twice in a block read by MF6's input data model keeps the
# first (each `load_*_type` adds a memory-store entry; `mem_setptr` finds the first).
# mf6 6.8.2 writes `a.hds`, `a.lst`, ... and never opens the second name; `NROW 1` of two
# NROW lines gives its out-of-grid error. `file`: the file the port uses (nothing: an
# error, `msg`), checked to be the one mf6 writes.
_IL_HOST && @testset "A value given twice keeps the first" begin
    for c in (
            (file = "mv.oc", old = "HEAD  FILEOUT  mv.hds", new = "HEAD  FILEOUT  a.hds\n  HEAD  FILEOUT  b.hds", get = s -> s.models[1].oc.head_file, out = "a.hds", other = "b.hds"),
            (file = "mv.oc", old = "HEAD  FILEOUT  mv.hds", new = "HEAD  FILEOUT  a.hds\n  HEAD  FILEOUT  nodir/b.hds", get = s -> s.models[1].oc.head_file, out = "a.hds", other = "nodir"),
            (file = "mv.oc", old = "BEGIN options", new = "BEGIN options\n  BUDGETCSV  FILEOUT  a.csv\n  BUDGETCSV  FILEOUT  b.csv", get = s -> s.models[1].oc.budgetcsv_file, out = "a.csv", other = "b.csv"),
            (file = "mv.nam", old = "SAVE_FLOWS", new = "SAVE_FLOWS\n  LIST  a.lst\n  LIST  b.lst", get = s -> s.models[1].list_file, out = "a.lst", other = "b.lst"),
            (file = "mv.dis", old = "LENGTH_UNITS  meters", new = "LENGTH_UNITS  meters\n  GRB6  FILEOUT  a.grb\n  GRB6  FILEOUT  b.grb", get = s -> s.models[1].dis.grb_file, out = "a.grb", other = "b.grb"),
            (file = "mv.oc", old = "HEAD  FILEOUT  mv.hds", new = "HEAD  FILEOUT  nodir/a.hds\n  HEAD  FILEOUT  b.hds", msg = _of_out("nodir/a.hds", 29; binary = true)),
            (file = "mv.dis", old = "NROW  3", new = "NROW  1\n  NROW  3", msg = "Row number in list (2) is outside of the grid. Node number in list (-1) is outside of the grid. Cell number cannot be determined in line '1  2  3'."),
        )
        mktempdir() do tmp
            dir = joinpath(tmp, "m")
            cp(joinpath(_MV_MODELS, "missing_values"), dir)
            chmod(dir, 0o755; recursive = true)
            p = joinpath(dir, c.file)
            t = read(p, String)
            @test occursin(c.old, t)
            write(p, replace(t, c.old => c.new; count = 1))
            @testset "$(replace(c.new, '\n' => " / "))" begin
                if haskey(c, :msg)
                    @test _mv_port(input_error_of(() -> load_simulation(dir)).msg) == _mv_norm(c.msg)
                    isfile(RUN_MF6) && @test _of_mf6_error(read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir)); stderr = devnull), String)) == _mv_norm(c.msg)
                else
                    @test c.get(load_simulation(dir)) == c.out
                    if isfile(RUN_MF6)
                        @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir), String))
                        @test isfile(joinpath(dir, c.out)) && !ispath(joinpath(dir, c.other))
                    end
                end
            end
        end
    end
end

# T6.23: array read errors. MF6's readers (ArrayReaderBase.f90, Double1dReader.f90 ...
# `read_ascii`) stop with 'Error reading data for array X.  <iomsg>', Intel Fortran's
# message ("list-directed I/O syntax error", "input conversion error", "end-of-file during
# read", "error during read") naming the unit and the file as opened (the simulation
# directory, then the name as given); ArrayReaders.f90 (TAS6 arrays, binary headers) as
# "Error reading data for array 'X'. <iomsg>". The unit number is left out (T6.22). `msg`
# is mf6 6.8.2's first error with `{D}` for the simulation directory (checked against mf6
# itself when it is available); `pre` changes the directory first.
_ar(name, kind, f) = "Error reading data for array $name.  $kind, file {D}/$f"
_ar_legacy(name, kind, f) = "Error reading data for array '$name'. $kind, file {D}/$f"
const _AR_STRT = "  strt\n    CONSTANT  10.0"
const _AR_ROWS = "  10 10 10 10 10\n  10 10 10 10 10\n  10 10 10 10 10"
const _AR_CASES = [
    (name = "bad value", file = "mv.ic", old = _AR_STRT, new = "  strt\n    INTERNAL\n  10 10 abc 10 10\n  10 10 10 10 10\n  10 10 10 10 10", msg = _ar("STRT", "list-directed I/O syntax error", "mv.ic")),
    (name = "real out of range", file = "mv.ic", old = _AR_STRT, new = "  strt\n    INTERNAL\n  10 1e999 10 10 10\n  10 10 10 10 10\n  10 10 10 10 10", msg = _ar("STRT", "input conversion error", "mv.ic")),
    (name = "logical word", file = "mv.npf", old = "  icelltype\n    CONSTANT  0", new = "  icelltype\n    INTERNAL\n  0 0 T 0 0 0 0 0 0 0 0 0 0 0 0", msg = _ar("ICELLTYPE", "input conversion error", "mv.npf")),
    (name = "integer out of range", file = "mv.npf", old = "  icelltype\n    CONSTANT  0", new = "  icelltype\n    INTERNAL\n  0 0 99999999999 0 0 0 0 0 0 0 0 0 0 0 0", msg = _ar("ICELLTYPE", "input conversion error", "mv.npf")),
    (name = "bad repeat", file = "mv.ic", old = _AR_STRT, new = "  strt\n    INTERNAL\n  10 3**5 10 10 10\n  10 10 10 10 10\n  10 10 10 10 10", msg = _ar("STRT", "list-directed I/O syntax error", "mv.ic")),
    (name = "too few values (END)", file = "mv.ic", old = _AR_STRT, new = "  strt\n    INTERNAL\n  10 10 10 10 10\n  10 10 10 10 10", msg = _ar("STRT", "list-directed I/O syntax error", "mv.ic")),
    (name = "comment line in the data", file = "mv.ic", old = _AR_STRT, new = "  strt\n    INTERNAL\n  10 10 10 10 10\n# a comment\n  10 10 10 10 10\n  10 10 10 10 10", msg = _ar("STRT", "list-directed I/O syntax error", "mv.ic")),
    (name = "comment line after the control record", file = "mv.ic", old = _AR_STRT, new = "  strt\n    INTERNAL\n  ! a comment\n" * _AR_ROWS, msg = _ar("STRT", "list-directed I/O syntax error", "mv.ic")),
    (name = "DIS TOP, last row", file = "mv.dis", old = "  top\n    CONSTANT  0.0", new = "  top\n    INTERNAL\n  0 0 0 0 0\n  0 0 0 0 0\n  0 0 x 0 0", msg = _ar("TOP", "list-directed I/O syntax error", "mv.dis")),
    (name = "LAYERED K", file = "mv.npf", old = "  k\n    CONSTANT  10.0", new = "  k LAYERED\n    INTERNAL\n  1 1 1 1 1\n  1 1 1 1 1\n  1 1 1 1 x", msg = _ar("K", "list-directed I/O syntax error", "mv.npf")),
    (name = "OPEN/CLOSE end of file", file = "mv.ic", old = _AR_STRT, new = "  strt\n    OPEN/CLOSE  s.txt", pre = dir -> write(joinpath(dir, "s.txt"), "10 10 10\n"), msg = _ar("STRT", "end-of-file during read", "s.txt")),
    (name = "OPEN/CLOSE empty", file = "mv.ic", old = _AR_STRT, new = "  strt\n    OPEN/CLOSE  s.txt", pre = dir -> touch(joinpath(dir, "s.txt")), msg = _ar("STRT", "end-of-file during read", "s.txt")),
    (name = "OPEN/CLOSE bad value", file = "mv.ic", old = _AR_STRT, new = "  strt\n    OPEN/CLOSE  s.txt", pre = dir -> write(joinpath(dir, "s.txt"), "10 10\n# 10\n"), msg = _ar("STRT", "list-directed I/O syntax error", "s.txt")),
    (name = "OPEN/CLOSE name as given", file = "mv.ic", old = _AR_STRT, new = "  strt\n    OPEN/CLOSE  ./sub/../s.txt", pre = dir -> (mkdir(joinpath(dir, "sub")); write(joinpath(dir, "s.txt"), "10\n")), msg = _ar("STRT", "end-of-file during read", "./sub/../s.txt")),
    (name = "OPEN/CLOSE a folder", file = "mv.ic", old = _AR_STRT, new = "  strt\n    OPEN/CLOSE  s.txt", pre = dir -> mkdir(joinpath(dir, "s.txt")), msg = _ar("STRT", "error during read", "s.txt")),
    (name = "binary folder", file = "mv.ic", old = _AR_STRT, new = "  strt\n    OPEN/CLOSE  s.bin  (BINARY)", pre = dir -> mkdir(joinpath(dir, "s.bin")), msg = _ar_legacy("STRT", "error during read", "s.bin")),
    (name = "binary shorter than its header", file = "mv.ic", old = _AR_STRT, new = "  strt\n    OPEN/CLOSE  s.bin  (BINARY)", pre = dir -> write(joinpath(dir, "s.bin"), zeros(UInt8, 30)), msg = _ar_legacy("STRT", "end-of-file during read", "s.bin")),
    (name = "binary size", file = "mv.ic", old = _AR_STRT, new = "  strt\n    OPEN/CLOSE  s.bin  (BINARY)", pre = dir -> write(joinpath(dir, "s.bin"), zeros(UInt8, 100)), msg = "Unexpected file size for binary input array STRT. Expected=172/Found=100 bytes."),
    (name = "control record", file = "mv.ic", old = _AR_STRT, new = "  strt\n    BOGUS", msg = "Error reading control record for STRT.   Use CONSTANT, INTERNAL, or OPEN/CLOSE."),
    (name = "period array (READASARRAYS)", model = "ts_tas", file = "tsm.rcha", old = "  IRCH\n    CONSTANT  1", new = "  IRCH\n    INTERNAL\n  " * join(fill("1", 49), " ") * " x", msg = _ar("IRCH", "list-directed I/O syntax error", "tsm.rcha")),
    (name = "TAS6 array, a row", model = "ts_tas", file = "tsm.rch.tas", old = "0.16 0.17 0.18", new = "0.16 abc 0.18", msg = _ar_legacy("RCHTAS", "list-directed I/O syntax error", "tsm.rch.tas")),
    (name = "TAS6 array, too few rows", model = "ts_tas", file = "tsm.rch.tas", old = "    0.26 0.27 0.28 0.29 0.30 0.31 0.32 0.33 0.34 0.35\n", new = "", msg = _ar_legacy("RCHTAS", "list-directed I/O syntax error", "tsm.rch.tas")),
    # T6.23 review: control records. A number that is not one is URWORD's message (IDM and
    # TAS6 arrays); TAS6 arrays follow ArrayReaders.f90 `read_control_dbl`/`read_control_2`
    # (options after FACTOR, '(BINARY)' only with OPEN/CLOSE), binary TAS6 files
    # `check_binary_size` (no file size check), the block end `terminateblock`.
    (name = "CONSTANT not a number", file = "mv.ic", old = _AR_STRT, new = "  strt\n    CONSTANT  abc", msg = "Error converting \"abc\" to a real number in following line:"),
    (name = "integer FACTOR not a number", file = "mv.npf", old = "  icelltype\n    CONSTANT  0", new = "  icelltype\n    INTERNAL  FACTOR  x\n  " * join(fill("0", 15), " "), msg = "Error converting \"x\" to an integer in following line:"),
    (name = "TAS6 CONSTANT not a number", model = "ts_tas", file = "tsm.rch.tas", old = "  CONSTANT  0.1", new = "  CONSTANT  abc", msg = "Error converting \"abc\" to a real number in following line:"),
    (name = "TAS6 IPRN not a number", model = "ts_tas", file = "tsm.rch.tas", old = "  INTERNAL\n    0.06", new = "  INTERNAL  IPRN  x\n    0.06", msg = "Error converting \"x\" to an integer in following line:"),
    (name = "TAS6 option not known", model = "ts_tas", file = "tsm.rch.tas", old = "  INTERNAL\n    0.06", new = "  INTERNAL  bogus\n    0.06", msg = "Invalid option found in array-control record: \"BOGUS\""),
    (name = "TAS6 (BINARY) with INTERNAL", model = "ts_tas", file = "tsm.rch.tas", old = "  INTERNAL\n    0.06", new = "  INTERNAL  (BINARY)\n    0.06", msg = "\"(BINARY)\" option for array input is valid only if OPEN/CLOSE is also specified."),
    (name = "TAS6 FACTOR after (BINARY)", model = "ts_tas", file = "tsm.rch.tas", old = "  CONSTANT  0.05", new = "  OPEN/CLOSE  r.bin  (BINARY)  FACTOR  2.0", pre = dir -> write_binary_array(joinpath(dir, "r.bin"), fill(0.2, 50); m1 = 10, m2 = 5), msg = "Invalid option found in array-control record: \"FACTOR\""),
    (name = "TAS6 binary header too large", model = "ts_tas", file = "tsm.rch.tas", old = "  CONSTANT  0.05", new = "  OPEN/CLOSE  r.bin  (BINARY)", pre = dir -> write_binary_array(joinpath(dir, "r.bin"), fill(0.2, 50); m1 = 10, m2 = 6), msg = "The size of the data array calculated from the binary header (60) will exceed the remainder of the RCHTAS data array (50) array by 10 elements. This is usually caused by incorrect assignment of (m1,m2,m3) in the binary header. See the mf6io.pdf document for information on assigning (m1,m2,m3)."),
    (name = "TAS6 binary too short", model = "ts_tas", file = "tsm.rch.tas", old = "  CONSTANT  0.05", new = "  OPEN/CLOSE  r.bin  (BINARY)", pre = dir -> write_binary_array(joinpath(dir, "r.bin"), fill(0.2, 40); m1 = 10, m2 = 5), msg = _ar_legacy("RCHTAS", "end-of-file during read", "r.bin")),
    (name = "TAS6 line after the array", model = "ts_tas", file = "tsm.rch.tas", old = "  CONSTANT  0.05", new = "  CONSTANT  0.05\n  1 2 3", msg = "LOOKING FOR 'END TIME'.  FOUND: '1 2 3'."),
]

# mf6's first error without unit numbers (also Intel's ", unit N,"), `{D}` for `dir`.
_ar_mf6_error(out, dir) = (e = _of_mf6_error(out); isnothing(e) ? e : replace(replace(e, r", unit \d+," => ","), realpath(dir) => "{D}"))

_IL_HOST && @testset "Array read errors: MF6's messages" begin
    for c in _AR_CASES
        mktempdir() do tmp
            dir = joinpath(tmp, "m")
            cp(joinpath(_MV_MODELS, get(c, :model, "missing_values")), dir)
            chmod(dir, 0o755; recursive = true)
            p = joinpath(dir, c.file)
            t = read(p, String)
            @test occursin(c.old, t)
            write(p, replace(t, c.old => c.new; count = 1))
            haskey(c, :pre) && c.pre(dir)
            @testset "$(c.name)" begin
                e = input_error_of(() -> load_simulation(dir))
                @test e isa MF6InputError
                @test replace(_mv_port(e.msg), realpath(dir) => "{D}") == _mv_norm(c.msg)
                if isfile(RUN_MF6)
                    out = read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir)); stderr = devnull), String)
                    @test _ar_mf6_error(out, dir) == _mv_norm(c.msg)
                end
            end
        end
    end
    isfile(RUN_MF6) || @info "mf6 not found at $RUN_MF6: the array read messages are checked against the recorded ones only"
end

# T6.24: files named with `./` or `..` (a package in the name file, a TS6/TAS6 FILEIN).
# MF6 opens the name as given in the simulation directory (the system resolves `..`, so
# `./nosub/../x` needs `nosub`) and its messages show that spelling: Intel's iomsg
# (`{D}/./sub/../x`) and TimeSeries.f90/TimeArraySeries.f90's `dataFile` (also a plain
# name, not the absolute path). `edits`: (file, old, new); `msg` is mf6 6.8.2's first
# error (checked against mf6 itself when it is available).
const _PS_SUB = dir -> mkdir(joinpath(dir, "sub"))
const _PS_IC = ("mv.nam", "IC6  mv.ic  ic", "IC6  ./sub/../mv.ic  ic")
const _PS_TS = ("tsm.ghb", "TS6  FILEIN  tsm.ghb.ts", "TS6  FILEIN  ./sub/../tsm.ghb.ts")
const _PS_TAS = ("tsm.rcha", "TAS6  FILEIN  tsm.rch.tas", "TAS6  FILEIN  ./sub/../tsm.rch.tas")
const _PS_CASES = [
    (name = "package file, array read error", edits = [_PS_IC, ("mv.ic", _AR_STRT, "  strt\n    INTERNAL\n  10 10 abc 10 10\n  10 10 10 10 10\n  10 10 10 10 10")], msg = _ar("STRT", "list-directed I/O syntax error", "./sub/../mv.ic")),
    (name = "package file through a missing folder", edits = [("mv.nam", "IC6  mv.ic  ic", "IC6  ./nosub/../mv.ic  ic")], pre = identity, msg = _of("./nosub/../mv.ic", 29)),
    (name = "TAS6 array read error", model = "ts_tas", edits = [_PS_TAS, ("tsm.rch.tas", "0.16 0.17 0.18", "0.16 abc 0.18")], msg = _ar_legacy("RCHTAS", "list-directed I/O syntax error", "./sub/../tsm.rch.tas")),
    (name = "TAS6 without NAME", model = "ts_tas", edits = [_PS_TAS, ("tsm.rch.tas", "  NAME  rchtas\n", "")], msg = "Name not specified for time array series in file: ./sub/../tsm.rch.tas"),
    (name = "TAS6 without METHOD", model = "ts_tas", edits = [_PS_TAS, ("tsm.rch.tas", "  METHOD  linear\n", "")], msg = "Interpolation method not specified for time array series in file: ./sub/../tsm.rch.tas"),
    (name = "TAS6 without NAME, plain name", model = "ts_tas", edits = [("tsm.rch.tas", "  NAME  rchtas\n", "")], pre = identity, msg = "Name not specified for time array series in file: tsm.rch.tas"),
    (name = "TS6 METHOD before NAME", model = "ts_tas", edits = [_PS_TS, ("tsm.ghb.ts", "  NAME  gcond\n  METHOD  linear", "  METHOD  linear\n  NAME  gcond")], msg = "Error: NAME attribute not provided before METHOD in file: ./sub/../tsm.ghb.ts"),
    (name = "TS6 SFAC before NAME", model = "ts_tas", edits = [_PS_TS, ("tsm.ghb.ts", "  NAME  gcond\n  METHOD  linear\n  SFAC  2.0", "  SFAC  2.0\n  NAME  gcond\n  METHOD  linear")], msg = "NAME attribute not provided before SFAC in file: ./sub/../tsm.ghb.ts"),
    (name = "TS6 without data", model = "ts_tas", edits = [_PS_TS, ("tsm.ghb.ts", "     0.0  100.0\n   500.0  300.0\n  1000.0   50.0\n", "")], msg = "Error: No time-series data contained in file: ./sub/../tsm.ghb.ts"),
    (name = "TS6 without data, plain name", model = "ts_tas", edits = [("tsm.ghb.ts", "     0.0  100.0\n   500.0  300.0\n  1000.0   50.0\n", "")], pre = identity, msg = "Error: No time-series data contained in file: tsm.ghb.ts"),
]

@testset "Files named with ./ or ..: MF6's spelling in messages" begin
    _IL_HOST && for c in _PS_CASES
        mktempdir() do tmp
            dir = joinpath(tmp, "m")
            cp(joinpath(_MV_MODELS, get(c, :model, "missing_values")), dir)
            chmod(dir, 0o755; recursive = true)
            for (f, old, new) in c.edits
                p = joinpath(dir, f)
                t = read(p, String)
                @test occursin(old, t)
                write(p, replace(t, old => new; count = 1))
            end
            get(c, :pre, _PS_SUB)(dir)
            @testset "$(c.name)" begin
                e = input_error_of(() -> load_simulation(dir))
                @test e isa MF6InputError
                @test replace(_mv_port(e.msg), realpath(dir) => "{D}") == _mv_norm(c.msg)
                if isfile(RUN_MF6)
                    out = read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir)); stderr = devnull), String)
                    @test _ar_mf6_error(out, dir) == _mv_norm(c.msg)
                end
            end
        end
    end
    isfile(RUN_MF6) || @info "mf6 not found at $RUN_MF6: the messages are checked against the recorded ones only"
    # Names with `./` and `..` that MF6 runs: run parity (`_IL_PRESETS`).
    mktempdir() do tmp
        dir = joinpath(tmp, "dot_names")
        cp(joinpath(_MV_MODELS, "missing_values"), dir)
        chmod(dir, 0o755; recursive = true)
        mkdir(joinpath(dir, "sub"))
        p = joinpath(dir, "mv.nam")
        t = read(p, String)
        for (old, new) in ("IC6  mv.ic  ic" => "IC6  ./sub/../mv.ic  ic", "DIS6  mv.dis  dis" => "DIS6  ./mv.dis  dis")
            @test occursin(old, t)
            t = replace(t, old => new)
        end
        write(p, t)
        @test load_simulation(dir).models[1].ic.strt == load_simulation(joinpath(_MV_MODELS, "missing_values")).models[1].ic.strt
        if !isfile(RUN_MF6)
            @info "Skipping dot_names: mf6 not found at $RUN_MF6"
        else
            @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir), String))
            _run_parity("dot_names", dir; presets = _IL_PRESETS)
        end
    end
end

# T6.24: IDM binary arrays (ArrayRead/Double1dReader.f90 ... `read_binary`), checked with
# mf6 6.8.2: one header per control record (a LAYERED array: one per layer), whose M1, M2
# and M3 are not used (no `check_binary_size`, unlike ArrayReaders.f90 for TAS6), then
# `check_binary_filesize`: the file is exactly the header and the array (a file with a
# header per layer for a whole array, or a whole array for a layer, is MF6's error). `bin`:
# file => [(values, header M1, M2)...] written one after the other.
function _bin_model(tmp, model, edits, bin)
    dir = joinpath(tmp, "m")
    cp(joinpath(_MV_MODELS, model), dir)
    chmod(dir, 0o755; recursive = true)
    for (f, old, new) in edits
        p = joinpath(dir, f)
        t = read(p, String)
        @test occursin(old, t)
        write(p, replace(t, old => new; count = 1))
    end
    for (f, parts) in bin
        open(joinpath(dir, f), "w") do io
            for (v, m1, m2) in parts
                b = tempname(tmp)
                write_binary_array(b, v; m1, m2)
                write(io, read(b))
            end
        end
    end
    return dir
end
const _BIN_STRT = ("hfbc.ic", "  strt\n    CONSTANT  14.0", "  strt\n    OPEN/CLOSE  s.bin  (BINARY)")
const _BIN_STRT_L = ("hfbc.ic", "  strt\n    CONSTANT  14.0", "  strt  LAYERED\n    OPEN/CLOSE  s.bin  (BINARY)\n    OPEN/CLOSE  s.bin  (BINARY)")
const _BIN_CASES = [
    (name = "a header per layer, whole array", edits = [_BIN_STRT], bin = ["s.bin" => [(fill(14.0, 120), 12, 10), (fill(14.0, 120), 12, 10)]], msg = "Unexpected file size for binary input array STRT. Expected=1972/Found=2024 bytes."),
    (name = "LAYERED, two headers in a layer's file", edits = [_BIN_STRT_L], bin = ["s.bin" => [(fill(14.0, 120), 12, 10), (fill(14.0, 120), 12, 10)]], msg = "Unexpected file size for binary input array STRT. Expected=1012/Found=2024 bytes."),
    (name = "LAYERED, the whole array for a layer", edits = [_BIN_STRT_L], bin = ["s.bin" => [(fill(14.0, 240), 12, 20)]], msg = "Unexpected file size for binary input array STRT. Expected=1012/Found=1972 bytes."),
    (name = "integer array of reals", edits = [("hfbc.npf", "  icelltype  LAYERED\n    CONSTANT  1", "  icelltype  LAYERED\n    OPEN/CLOSE  i.bin  (BINARY)")], bin = ["i.bin" => [(fill(1.0, 120), 12, 10)]], msg = "Unexpected file size for binary input array ICELLTYPE. Expected=532/Found=1012 bytes."),
    (name = "period array (READASARRAYS)", model = "ts_tas", edits = [("tsm.rcha", "  IRCH\n    CONSTANT  1", "  IRCH\n    OPEN/CLOSE  i.bin  (BINARY)")], bin = ["i.bin" => [(fill(Int32(1), 40), 10, 4)]], msg = "Unexpected file size for binary input array IRCH. Expected=252/Found=212 bytes."),
]

@testset "IDM binary arrays: as MF6" begin
    _IL_HOST && for c in _BIN_CASES
        mktempdir() do tmp
            dir = _bin_model(tmp, get(c, :model, "hfb_conv"), c.edits, c.bin)
            @testset "$(c.name)" begin
                e = input_error_of(() -> load_simulation(dir))
                @test e isa MF6InputError
                @test _mv_port(e.msg) == _mv_norm(c.msg)
                isfile(RUN_MF6) && @test _of_mf6_error(read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir)); stderr = devnull), String)) == _mv_norm(c.msg)
            end
        end
    end
    isfile(RUN_MF6) || @info "mf6 not found at $RUN_MF6: the binary array messages are checked against the recorded ones only"
    # Headers whose M1*M2 is not the size of the array, LAYERED arrays with a file per
    # layer, integer and 2-D (DIS TOP) arrays, FACTOR: mf6 6.8.2 runs them (run parity).
    mktempdir() do tmp
        rows = "      19.9  19.6  19.3  19.0  18.7  18.4  18.1  17.8  17.5  17.2  16.9  16.6\n      19.7  19.4  19.1  18.8  18.5  18.2  17.9  17.6  17.3  17.0  16.7  16.4\n"
        edits = [
            ("hfbc.ic", "  strt\n    CONSTANT  14.0", "  strt\n    OPEN/CLOSE  s.bin  (BINARY)"),
            ("hfbc.npf", "  icelltype  LAYERED\n    CONSTANT  1\n    CONSTANT  0", "  icelltype  LAYERED\n    OPEN/CLOSE  i1.bin  (BINARY)\n    OPEN/CLOSE  i2.bin  (BINARY)"),
            ("hfbc.dis", "  top\n    INTERNAL  FACTOR  1.0\n" * rows^5, "  top\n    OPEN/CLOSE  t.bin  (BINARY)  FACTOR  2.0\n"),
        ]
        strt = [fill(14.0, 120); fill(13.5, 120)]
        bin = ["s.bin" => [(strt, 1, 1)], "i1.bin" => [(fill(Int32(1), 120), 12, 10)], "i2.bin" => [(fill(Int32(0), 120), 3, 3)], "t.bin" => [(fill(10.0, 120), 5, 5)]]
        dir = _bin_model(tmp, "hfb_conv", edits, bin)
        m = load_simulation(dir).models[1]
        @test vec(m.ic.strt) == strt && all(==(20.0), m.dis.top) && vec(m.npf.icelltype) == [fill(1, 120); fill(0, 120)]
        if !isfile(RUN_MF6)
            @info "Skipping binary_arrays: mf6 not found at $RUN_MF6"
        else
            @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir), String))
            _run_parity("binary_arrays", dir; presets = _IL_PRESETS)
        end
    end
    # READARRAYGRID (CHDG HEAD LAYERED): one file per layer, header M1*M2 1; as INTERNAL.
    _IL_HOST && mktempdir() do tmp
        rows = "      10.0  3.0e30  3.0e30  3.0e30  3.0e30\n"^4
        dir = _bin_model(tmp, "arraygrid", [("ag.chdg", "  head  LAYERED\n    INTERNAL\n" * rows, "  head  LAYERED\n    OPEN/CLOSE  h.bin  (BINARY)\n")], ["h.bin" => [(repeat([10.0, 3.0e30, 3.0e30, 3.0e30, 3.0e30], 4), 1, 1)]])
        chd(d) = only(b for b in load_simulation(d).models[1].boundaries if b isa ModflowGPU.BoundarySpec{:CHD}).periods
        ref = joinpath(_MV_MODELS, "arraygrid")
        @test chd(dir).iper == chd(ref).iper && all(((a, b),) -> a.nodeu == b.nodeu && a.bound == b.bound, zip(chd(dir).data, chd(ref).data))
        if isfile(RUN_MF6)
            @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir), String))
            mktempdir() do tmp2
                r = joinpath(tmp2, "ref")
                cp(ref, r)
                chmod(r, 0o755; recursive = true)
                @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir = r), String))
                @test read(joinpath(dir, "ag.hds")) == read(joinpath(r, "ag.hds"))
            end
        end
    end
end

# T6.24: null values (`3*`, `2*3*`, `/`: repeat counts without a value, or nothing before
# a slash). A list-directed read of a null succeeds and leaves the variable as it was.
# Where the variable has a value before, mf6 6.8.2 keeps it (checked here: the same specs,
# the same mf6 output as the value written out, run parity): EVT PETM0 as the optional
# last column (TryGetDouble into the struct array: the row's value of the block read
# before, 0 at first), TAS6 SFAC (1, or the SFAC before), TS6 SFAC after an earlier SFAC
# or SFACS (`sfaclocal`), MXITER after an earlier MXITER (one local for all groups), OC
# STEPS after a step (`ival`: the step again), TAS6 FACTOR and IPRN (1 and -1, set first).
# Elsewhere (BlockParser GetInteger/GetDouble results, `read_token`, locals not set
# before) MF6 goes on with an undefined value; ModflowGPU stops with its own message.
_nv_msg(t, what = "the value") = "Null value \"$t\" for $what: MF6 leaves $what undefined here (a repeat count without a value or a slash)"
const _NV_WEL = "  1  2  5  -20.0  well_a\nEND period  1"
const _NV_ERRORS = [
    (name = "list value (GetDouble)", file = "mv.wel", old = _NV_WEL, new = "  1  2  5  3*  well_a\nEND period  1", msg = _nv_msg("3*")),
    (name = "list cellid (GetInteger)", file = "mv.wel", old = _NV_WEL, new = "  1  2*  5  -20.0  well_a\nEND period  1", msg = _nv_msg("2*")),
    (name = "time-series column (read_token)", model = "ts_tas", file = "tsm.ghb", old = "  1 1 10 5.0 gcond", new = "  1 1 10 3* gcond", msg = _nv_msg("3*")),
    (name = "first MXITER", file = "mfsim.nam", old = "  MXITER\n", new = "  MXITER  3*\n", msg = _nv_msg("3*", "MXITER")),
    (name = "OC FREQUENCY", file = "mv.oc", old = "  SAVE  HEAD  ALL", new = "  SAVE  HEAD  FREQUENCY  3*", msg = _nv_msg("3*", "FREQUENCY")),
    (name = "OC STEPS, first step", file = "mv.oc", old = "  SAVE  HEAD  ALL", new = "  SAVE  HEAD  STEPS  /  2", msg = _nv_msg("/", "STEPS")),
    (name = "first TS6 SFAC", model = "ts_tas", file = "tsm.ghb.ts", old = "  SFAC  2.0", new = "  SFAC  3*", msg = _nv_msg("3*", "SFAC")),
    (name = "TAS6 CONSTANT", model = "ts_tas", file = "tsm.rch.tas", old = "  CONSTANT  0.1", new = "  CONSTANT  3*", msg = _nv_msg("3*")),
    (name = "array CONSTANT", file = "mv.ic", old = _AR_STRT, new = "  strt\n    CONSTANT  3*", msg = _nv_msg("3*")),
    (name = "array FACTOR", file = "mv.ic", old = _AR_STRT, new = "  strt\n    INTERNAL  FACTOR  /\n" * _AR_ROWS, msg = _nv_msg("/")),
    (name = "dimension", file = "mv.dis", old = "NROW  3", new = "NROW  2*", msg = _nv_msg("2*")),
    (name = "observation cellid", file = "mv.obs", old = "  h1  HEAD  1  2  3", new = "  h1  HEAD  1  3*  3", msg = _nv_msg("3*")),
    (name = "package observation ID", file = "mv.wel.obs", old = "  qb  WEL  1  3  4", new = "  qb  WEL  3*  3  4", msg = _nv_msg("3*")),
    (name = "TVK value", model = "tv/tvk01", file = "gwf_tvk01.npf.tvk", old = "  1  1  2  K  1.0", new = "  1  1  2  K  3*", msg = _nv_msg("3*", "K")),
    (name = "ATS period data", model = "multimodel/exchange_keephead", file = "exchange_keephead.ats", old = "  2  2000.0  1.0e-3", new = "  2  2000.0  3*", msg = _nv_msg("3*")),
]

@testset "Null values: MF6's previous value, or an error where it is undefined" begin
    _IL_HOST && for c in _NV_ERRORS
        mktempdir() do tmp
            dir = joinpath(tmp, "m")
            cp(joinpath(_MV_MODELS, get(c, :model, "missing_values")), dir)
            chmod(dir, 0o755; recursive = true)
            p = joinpath(dir, c.file)
            t = read(p, String)
            @test occursin(c.old, t)
            write(p, replace(t, c.old => c.new; count = 1))
            @testset "$(c.name)" begin
                @test _mv_port(input_error_of(() -> load_simulation(dir)).msg) == _mv_norm(c.msg)
            end
        end
    end
    # Defined previous values: each variant has the spec and the mf6 output of its
    # reference (the values written out); run parity of the variants.
    function nv_model(tmp, name, model, edits)
        dir = joinpath(tmp, name)
        cp(joinpath(_MV_MODELS, model), dir)
        chmod(dir, 0o755; recursive = true)
        for (f, old, new) in edits
            p = joinpath(dir, f)
            t = read(p, String)
            @test occursin(old, t)
            write(p, replace(t, old => new; count = 1))
        end
        return dir
    end
    tas400 = "  INTERNAL\n    0.06"
    ts_cases = (
        variant = [
            ("tsm.rch.tas", "  SFAC  1.0e-3", "  SFAC  1.0e-3\n  SFAC  3*"), ("tsm.rch.tas", tas400, "  INTERNAL  FACTOR  3*  IPRN  /\n    0.06"),
            ("tsm.evt.tas", "  METHOD  stepwise", "  METHOD  stepwise\n  SFAC  2*3*"),
            ("tsm.ghb.ts", "  SFAC  2.0", "  SFAC  2.0\n  SFAC  3*"), ("tsm.chd.ts", "  SFACS  1.0  0.5", "  SFACS  1.0  0.5\n  SFAC  2*"),
            ("mfsim.nam", "  ims6  tsm.ims  tsm", "  MXITER  1\n  MXITER  3*\n  ims6  tsm.ims  tsm"),
            ("tsm.oc", "  SAVE  HEAD  ALL", "  SAVE  HEAD  STEPS  1  3*  3  /  5"),
        ],
        ref = [("tsm.chd.ts", "  SFACS  1.0  0.5", "  SFAC  0.5"), ("tsm.oc", "  SAVE  HEAD  ALL", "  SAVE  HEAD  STEPS  1  1  3  3  5")],
        outs = ("tsm.hds", "tsm.cbc"),
    )
    # EVT PETM0 (SURF_RATE_SPECIFIED, the last column): cell (1, 1, 2) with its surface
    # below the head, so that PETM0 acts; period 3 keeps the 0.9 of period 1.
    evt1 = "  1 1 2  22.6603  0.0022  3.0  0.25 0.6  0.65 0.3  0.9"
    evt3 = "  1 1 2  22.6603  0.0022  3.0  0.25 0.6  0.65 0.3  1.0"
    low = "  1 1 2  -50.0  0.0022  3.0  0.25 0.6  0.65 0.3  "
    evt_cases = (
        variant = [("rde.evt", evt1, low * "0.9"), ("rde.evt", evt3, low * "3*")],
        ref = [("rde.evt", evt1, low * "0.9"), ("rde.evt", evt3, low * "0.9")],
        outs = ("rde.hds", "rde.cbc"),
    )
    mf6 = isfile(RUN_MF6)
    for (name, model, c) in (("null_values", "ts_tas", ts_cases), ("null_petm0", "coupling_rde", evt_cases))
        mktempdir() do tmp
            a = nv_model(tmp, name, model, c.variant)
            b = nv_model(tmp, name * "_ref", model, c.ref)
            @testset "$name" begin
                @test isnothing(ModflowGPU.spec_difference(load_simulation(a), load_simulation(b); ignore = (:simdir, :file)))
                if mf6
                    for d in (a, b)
                        @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir = d), String))
                    end
                    @test all(o -> read(joinpath(a, o)) == read(joinpath(b, o)), c.outs)
                    _run_parity(name, a; presets = _IL_PRESETS)
                end
            end
        end
    end
    # The first PETM0 read as a null is 0 (StructArray: DZERO at allocation).
    _IL_HOST && mktempdir() do tmp
        a = nv_model(tmp, "a", "coupling_rde", [("rde.evt", evt1, low * "2*")])
        b = nv_model(tmp, "b", "coupling_rde", [("rde.evt", evt1, low * "0.0")])
        @test isnothing(ModflowGPU.spec_difference(load_simulation(a), load_simulation(b); ignore = (:simdir, :file)))
        if mf6
            foreach(d -> @test(occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir = d), String))), (a, b))
            @test read(joinpath(a, "rde.cbc")) == read(joinpath(b, "rde.cbc"))
        end
    end
    # T6.24 review: IPRN null in an IDM control record: MF6's `iprn` is undefined but not
    # used (ArrayReaderBase.f90), so mf6 6.8.2 runs with the output of no IPRN.
    _IL_HOST && mktempdir() do tmp
        for v in ("3*", "/", "2*3*")
            a = nv_model(tmp, "iprn$(length(v))", "missing_values", [("mv.ic", _AR_STRT, "  strt\n    INTERNAL  FACTOR  1.0  IPRN  $v\n" * _AR_ROWS)])
            b = nv_model(tmp, "iprn_ref$(length(v))", "missing_values", [("mv.ic", _AR_STRT, "  strt\n    INTERNAL  FACTOR  1.0\n" * _AR_ROWS)])
            @test isnothing(ModflowGPU.spec_difference(load_simulation(a), load_simulation(b); ignore = (:simdir, :file)))
            if mf6
                foreach(d -> @test(occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir = d), String))), (a, b))
                @test read(joinpath(a, "mv.hds")) == read(joinpath(b, "mv.hds")) && read(joinpath(a, "mv.cbc")) == read(joinpath(b, "mv.cbc"))
            end
        end
    end
    # MXITER after an earlier MXITER: that value (here MF6's error for MXITER 5).
    _IL_HOST && mktempdir() do tmp
        a = nv_model(tmp, "a", "ts_tas", [("mfsim.nam", "  ims6  tsm.ims  tsm", "  MXITER  5\n  MXITER  3*\n  ims6  tsm.ims  tsm")])
        msg = "MXITER is set to 5 but there is only one solution in SOLUTION GROUP 1. Set MXITER to 1 in simulation control file."
        @test startswith(input_error_of(() -> load_simulation(a)).msg, msg)  # the port adds the block
        mf6 && @test _of_mf6_error(read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir = a)); stderr = devnull), String)) == _mv_norm(msg)
    end
    mf6 || @info "mf6 not found at $RUN_MF6: the null values that MF6 keeps are checked against the port's specs only"
end

# T6.23: repeat counts as mf6 6.8.2's runtime reads them, which MF6 runs: a count of zero
# or below fills the rest of the read, `r*m*c` is m-1 copies of c, `r*m*k*c` k-2 (STRT
# of a transient period, run parity).
@testset "Array repeat counts: run parity against mf6" begin
    mktempdir() do tmp
        dir = joinpath(tmp, "repeat_counts")
        cp(joinpath(_MV_MODELS, "missing_values"), dir)
        chmod(dir, 0o755; recursive = true)
        p = joinpath(dir, "mv.ic")
        write(p, replace(read(p, String), _AR_STRT => "  strt\n    INTERNAL\n  10.0 3*4*11.0 2*10.5 1*9*5*10.25 0*9.5 99.0"; count = 1))
        sim = load_simulation(dir)
        @test sim.models[1].ic.strt == [10.0; fill(11.0, 3); 10.5; 10.5; fill(10.25, 3); fill(9.5, 6)]
        if !isfile(RUN_MF6)
            @info "Skipping repeat_counts: mf6 not found at $RUN_MF6"
        else
            @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir), String))
            _run_parity("repeat_counts", dir; presets = _IL_PRESETS)
        end
    end
end

# T6.23 review: TAS6 control records that mf6 6.8.2 runs, read as ArrayReaders.f90 does:
# FACTOR only right after INTERNAL or the file name (after IPRN it is not read), FACTOR 0
# or without a value is 1, CONSTANT without a value is 0, a third option is not read, and a
# binary file may be longer than the array or have a smaller M1*M2. `same`: the arrays of
# TIME 400 and 1000 are those of `ref` (also checked with mf6's heads).
const _TAS_ROWS = "    0.06 0.07 0.08 0.09 0.10 0.11 0.12 0.13 0.14 0.15\n    0.11 0.12 0.13 0.14 0.15 0.16 0.17 0.18 0.19 0.20"
const _TAS_CASES = [
    (name = "IPRN, then FACTOR", t400 = "  INTERNAL  IPRN  1  FACTOR  2.0", ref = "  INTERNAL"),
    (name = "FACTOR 0", t400 = "  INTERNAL  FACTOR  0.0", ref = "  INTERNAL"),
    (name = "FACTOR without a value", t400 = "  INTERNAL  FACTOR", ref = "  INTERNAL"),
    (name = "IPRN without a value", t400 = "  INTERNAL  IPRN", ref = "  INTERNAL"),
    (name = "a third option", t400 = "  INTERNAL  FACTOR  2.0  IPRN  1  BOGUS", ref = "  INTERNAL  FACTOR  2.0"),
    (name = "CONSTANT without a value", t1000 = "  CONSTANT", ref1000 = "  CONSTANT  0.0"),
    (name = "binary longer than the array", t1000 = "  OPEN/CLOSE  r.bin  (BINARY)  IPRN  0", ref1000 = "  CONSTANT  0.2", bin = (50, 5, 16)),
    (name = "binary header M1*M2 smaller", t1000 = "  OPEN/CLOSE  r.bin  FACTOR  2.0  (BINARY)", ref1000 = "  CONSTANT  0.4", bin = (50, 4, 0)),
]

_IL_HOST && @testset "TAS6 control records: as ArrayReaders.f90" begin
    function tas_model(tmp, name, t400, t1000, bin)
        dir = joinpath(tmp, name)
        cp(joinpath(_MV_MODELS, "ts_tas"), dir)
        chmod(dir, 0o755; recursive = true)
        p = joinpath(dir, "tsm.rch.tas")
        t = read(p, String)
        @test occursin("  INTERNAL\n" * _TAS_ROWS, t) && occursin("  CONSTANT  0.05", t)
        t = replace(t, "  INTERNAL\n" * _TAS_ROWS => t400 * "\n" * _TAS_ROWS; count = 1)
        write(p, replace(t, "  CONSTANT  0.05" => t1000; count = 1))
        if !isnothing(bin)
            # 0.2 everywhere, M1 = 10, M2 = bin[2], bin[3] bytes after the values
            write_binary_array(joinpath(dir, "r.bin"), fill(0.2, bin[1]); m1 = 10, m2 = bin[2])
            bin[3] > 0 && open(io -> write(io, zeros(UInt8, bin[3])), joinpath(dir, "r.bin"), "a")
        end
        return dir
    end
    tas(dir) = ModflowGPU.read_time_array_series_file(joinpath(dir, "tsm.rch.tas"), 50; simdir = dir, rowlen = 10).arrays
    mf6 = isfile(RUN_MF6)
    for c in _TAS_CASES
        mktempdir() do tmp
            bin = get(c, :bin, nothing)
            a = tas_model(tmp, "a", get(c, :t400, "  INTERNAL"), get(c, :t1000, "  CONSTANT  0.05"), bin)
            b = tas_model(tmp, "b", get(c, :ref, "  INTERNAL"), get(c, :ref1000, "  CONSTANT  0.05"), nothing)
            @testset "$(c.name)" begin
                @test tas(a) == tas(b)
                if mf6
                    for d in (a, b)
                        @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir = d), String))
                    end
                    @test read(joinpath(a, "tsm.hds")) == read(joinpath(b, "tsm.hds"))
                end
            end
        end
    end
    mf6 || @info "mf6 not found at $RUN_MF6: the TAS6 control records are not checked against mf6"
end

# T6.23 review: a word of a list record with several repeat counts is read as mf6 6.8.2
# (URWORD's list-directed read): the value after the last `*`, each count an integer of 32
# bits (`3*4*-20.0` is -20.0, `-1*5` is 5; `3*4.5*-20.0`, `99999999999*5` are errors).
_IL_HOST && @testset "Repeat counts in a word" begin
    for (w, v) in (("3*4*5", 5.0), ("-1*5", 5.0), ("+3*5", 5.0), ("1*2*3", 3.0), ("2*3*4*-20.0", -20.0), ("0*5", 5.0), ("2147483647*5", 5.0))
        @test ModflowGPU.parse_double(w) == v
        @test ModflowGPU.parse_int(w) == Int(v)
    end
    for w in ("3*4.5*6", "99999999999*5", "3*99999999999*5", "3*", "*5", "3**5", "x*5", "2*3*x")
        @test isnothing(ModflowGPU.parse_double(w))
    end
    mktempdir() do tmp
        dir = joinpath(tmp, "m")
        cp(joinpath(_MV_MODELS, "missing_values"), dir)
        chmod(dir, 0o755; recursive = true)
        p = joinpath(dir, "mv.wel")
        t = read(p, String)
        @test occursin("  1  2  5  -20.0  well_a\nEND period  1", t)
        mf6 = isfile(RUN_MF6)
        ref = nothing
        for (cell, q) in (("5", "-20.0"), ("1*2*5", "3*4*-20.0"), ("-1*5", "2*3*4*-20.0"))
            write(p, replace(t, "  1  2  5  -20.0  well_a\nEND period  1" => "  1  2  $cell  $q  well_a\nEND period  1"; count = 1))
            w = only(b for b in load_simulation(dir).models[1].boundaries if b isa ModflowGPU.BoundarySpec{:WEL})
            pd = period_data(w.periods, 1)
            @test pd.nodeu == [10] && pd.bound[1, 1] == -20.0
            if mf6
                @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir), String))
                h = read(joinpath(dir, "mv.hds"))
                isnothing(ref) ? (ref = h) : @test h == ref
            end
        end
        for (cell, q, msg) in (("5", "3*4.5*-20.0", "Error converting \"3*4.5*-20.0\" to a real number in following line:"), ("5", "99999999999*-20.0", "Error converting \"99999999999*-20.0\" to a real number in following line:"))
            write(p, replace(t, "  1  2  5  -20.0  well_a\nEND period  1" => "  1  2  $cell  $q  well_a\nEND period  1"; count = 1))
            @test _mv_port(input_error_of(() -> load_simulation(dir)).msg) == _mv_norm(msg)
            mf6 && @test _of_mf6_error(read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir)); stderr = devnull), String)) == _mv_norm(msg)
        end
    end
end

# T6.23: record members alone on a line (LoadMf6File.f90 `parse_record_tag` with no second
# word: `load_tag` of the tag by itself). mf6 6.8.2 runs OC `PRINT_FORMAT` and `FORMAT`
# alone (no effect: OutputControl.f90 sets a print format only with COLUMNS, WIDTH, DIGITS
# and FORMAT, also not for `HEAD PRINT_FORMAT COLUMNS 10`) and name-file
# `UNDER_RELAXATION` alone (it acts with NEWTON only, also on another line): run parity.
# A member with a second word that is no tag of the block, a nested record without its
# tag and a number member alone are MF6's errors (`msg`, checked against mf6).
const _RK_CASES = [
    (file = "mv.oc", new = "COLUMNS  10", msg = "Input file tag not found: \"10\" in block \"OPTIONS\"."),
    (file = "mv.oc", new = "FORMAT  GENERAL", msg = "Input file tag not found: \"GENERAL\" in block \"OPTIONS\"."),
    (file = "mv.oc", new = "PRINT_FORMAT  X", msg = "Input file tag not found: \"X\" in block \"OPTIONS\"."),
    (file = "mv.oc", new = "HEAD  PRINT_FORMAT", msg = "Input file tag not found: \"\" in block \"OPTIONS\"."),
    (file = "mv.oc", new = "COLUMNS", msg = "Error in block OPTIONS. Could not read variable of type INTEGER from the following line: 'COLUMNS'."),
    (file = "mv.nam", new = "UNDER_RELAXATION  X", msg = "Input file tag not found: \"X\" in block \"OPTIONS\"."),
]

@testset "Record members alone on a line" begin
    for c in _RK_CASES
        mktempdir() do tmp
            dir = joinpath(tmp, "m")
            cp(joinpath(_MV_MODELS, "missing_values"), dir)
            chmod(dir, 0o755; recursive = true)
            p = joinpath(dir, c.file)
            write(p, replace(read(p, String), "BEGIN options" => "BEGIN options\n  $(c.new)"; count = 1))
            @testset "$(c.file) $(c.new)" begin
                @test _mv_port(input_error_of(() -> load_simulation(dir)).msg) == _mv_norm(c.msg)
                isfile(RUN_MF6) && @test _of_mf6_error(read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir)); stderr = devnull), String)) == _mv_norm(c.msg)
            end
        end
    end
    mktempdir() do tmp
        dir = joinpath(tmp, "members_alone")
        cp(joinpath(_MV_MODELS, "missing_values"), dir)
        chmod(dir, 0o755; recursive = true)
        for (f, new) in (("mv.oc", "PRINT_FORMAT\n  FORMAT\n  HEAD  PRINT_FORMAT  COLUMNS  10"), ("mv.nam", "UNDER_RELAXATION"))
            p = joinpath(dir, f)
            write(p, replace(read(p, String), "BEGIN options" => "BEGIN options\n  $new"; count = 1))
        end
        sim = load_simulation(dir)
        m = sim.models[1]
        @test isnothing(m.oc.head_print_format) && !m.newton && m.newton_under_relaxation
        if !isfile(RUN_MF6)
            @info "Skipping members_alone: mf6 not found at $RUN_MF6"
        else
            @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir), String))
            _run_parity("members_alone", dir; presets = _IL_PRESETS)
        end
    end
    # NEWTON and UNDER_RELAXATION on two lines: Newton under-relaxation, as NEWTON
    # UNDER_RELAXATION (test/models/newton).
    mktempdir() do tmp
        dir = joinpath(tmp, "newton_ur_lines")
        cp(joinpath(_MV_MODELS, "newton"), dir)
        chmod(dir, 0o755; recursive = true)
        p = joinpath(dir, "nwt.nam")
        t = read(p, String)
        @test occursin("NEWTON  UNDER_RELAXATION", t)
        write(p, replace(t, "NEWTON  UNDER_RELAXATION" => "UNDER_RELAXATION\n  NEWTON"))
        m = load_simulation(dir).models[1]
        @test m.newton && m.newton_under_relaxation
        if !isfile(RUN_MF6)
            @info "Skipping newton_ur_lines: mf6 not found at $RUN_MF6"
        else
            @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir), String))
            _run_parity("newton_ur_lines", dir; backtracking = true, presets = _IL_PRESETS)  # as test/models/newton
        end
    end
end

# T6.23: IMS CSV_OUTER_OUTPUT / CSV_INNER_OUTPUT given twice. NumericalSolution.f90
# `sln_read_options` opens each file as it reads the line (REPLACE): mf6 6.8.2 writes the
# last of each kind and leaves the earlier ones empty. The port does the same.
@testset "IMS CSV output given twice" begin
    mktempdir() do tmp
        dir = joinpath(tmp, "csv_twice")
        cp(joinpath(_MV_MODELS, "missing_values"), dir)
        chmod(dir, 0o755; recursive = true)
        p = joinpath(dir, "mv.ims")
        lines = "  PRINT_OPTION  SUMMARY\n  CSV_OUTER_OUTPUT  FILEOUT  a.csv\n  CSV_OUTER_OUTPUT  FILEOUT  b.csv\n" *
            "  CSV_INNER_OUTPUT  FILEOUT  c.csv\n  CSV_INNER_OUTPUT  FILEOUT  d.csv"
        write(p, replace(read(p, String), "  PRINT_OPTION  SUMMARY" => lines; count = 1))
        ims = only(only(load_simulation(dir).solution_groups).solutions)
        @test ims.csv_outer_output == "b.csv" && ims.csv_inner_output == "d.csv" && ims.csv_replaced == ["a.csv", "c.csv"]
        mf6 = isfile(RUN_MF6)
        mf6 && @test occursin("Normal termination", read(Cmd(`$RUN_MF6`; dir), String))
        for_each_precision() do pr
            mktempdir() do ours
                r = run_simulation(dir; backend = TEST_BACKEND, precision = pr.preset, outdir = ours)
                @test r.converged
                @test sort(basename.(r.csv_files)) == ["a.csv", "b.csv", "c.csv", "d.csv"]
                @test filesize(joinpath(ours, "a.csv")) == 0 && filesize(joinpath(ours, "c.csv")) == 0
                @test filesize(joinpath(ours, "b.csv")) > 0 && filesize(joinpath(ours, "d.csv")) > 0
                if mf6
                    @test filesize(joinpath(dir, "a.csv")) == 0 && filesize(joinpath(dir, "c.csv")) == 0
                    @test readline(joinpath(ours, "b.csv")) == readline(joinpath(dir, "b.csv"))
                    @test readline(joinpath(ours, "d.csv")) == readline(joinpath(dir, "d.csv"))
                    @test countlines(joinpath(ours, "b.csv")) == countlines(joinpath(dir, "b.csv"))
                end
            end
        end
        mf6 || @info "mf6 not found at $RUN_MF6: the CSV files are not compared with mf6's"
    end
end
