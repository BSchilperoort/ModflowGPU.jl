# Transport input (T9.1): GWT6 models, GWF6-GWT6 and GWT6-GWT6 exchanges, FMI6, SPC6 →
# `SimulationSpec`. The values are compared with libmf6's memory and the listing of mf6, the
# error messages with those of mf6 on the same input; the inventory (validation/examples.toml,
# autotests.toml) loads. Tests that need `reference/` skip with a message without it.
using ModflowGPU: load_simulation, SimulationSpec, GwtSpec, DisuSpec, MF6InputError, MF6UnsupportedError, SsmSource,
    SpcPeriod, ArrayPeriod, PrintFormat, OcRecord, boundary_kind, period_data, nper, idomain_user, model_spec, gwf_exchange_ids,
    write_simulation, run_simulation, initialize, SUPPORTED_OPTIONS, simulation_solutions
using Serialization: deserialize
using TOML: TOML

include("../transport_models.jl")

"`TRANSPORT_SIM` with the replacements `file => (old => new)`; `old` must occur."
function transport_files(edits...; files = TRANSPORT_SIM)
    out = copy(files)
    for (file, (old, new)) in edits
        @test occursin(old, out[file])
        out[file] = replace(out[file], old => new; count = 1)
    end
    return out
end
load_files(files; strict = true) = mktempdir(d -> load_simulation(write_files(d, files); strict))

# mf6 in `dir`: its output.
_run_mf6_output(dir) = read(pipeline(ignorestatus(Cmd(`$RUN_MF6`; dir)); stderr = devnull), String)

"libmf6's memory of the GWT models of `simdir`: after initialisation, and at the end."
function libmf6_transport(simdir)
    return mktempdir() do tmp
        run_libmf6_script("libmf6_transport.jl", simdir, joinpath(tmp, "out"))
        deserialize(joinpath(tmp, "out", "memory.jls"))
    end
end

"""
Compare the arrays and flags of transport model `m` of `s` with libmf6's memory `mem`
(`libmf6_transport`): a testset per package. Returns the number of arrays compared.
"""
function compare_transport_memory(s::SimulationSpec, m::GwtSpec, mem)
    init, final = mem
    act = findall(>(0), vec(idomain_user(m.dis)))
    v(name) = init["$(m.name)/$name"]
    flag(name) = Int(only(v(name)))
    n = Ref(0)
    function same(name, a)
        n[] += 1
        ok = v(name) == a[act]
        ok || @info "differs from libmf6" model = m.name name
        return @test ok
    end
    given(name, a, default = nothing) = isnothing(a) ? (isnothing(default) || same(name, default)) : same(name, a)
    @testset "IC, ADV, FMI" begin
        same("IC/STRT", m.ic.strt)
        if !isnothing(m.adv)
            @test flag("ADV/IADVWT") == findfirst(==(m.adv.scheme), (:upstream, :central, :tvd, :utvd)) - 1
            percel = only(v("ADV/ATS_PERCEL"))
            @test isnan(m.adv.ats_percel) ? percel == ModflowGPU.DNODATA : percel == m.adv.ats_percel
        end
        isnothing(m.fmi) || @test (flag("FMI/IFLOWERR") == 1) == m.fmi.flow_imbalance_correction
        @test (flag("IDV_SCALE") == 1) == m.dependent_variable_scaling
    end
    @testset "MST" begin
        same("MST/POROSITY", m.mst.porosity)
        @test flag("MST/IDCY") == m.mst.decay_order
        @test flag("MST/ISRB") == findfirst(==(m.mst.sorption), (:none, :linear, :freundlich, :langmuir)) - 1
        for name in (:decay, :decay_sorbed, :bulk_density, :distcoef, :sp2)
            given("MST/$(uppercase(string(name)))", getfield(m.mst, name))
        end
    end
    isnothing(m.dsp) || @testset "DSP" begin
        d = m.dsp
        @test flag("DSP/IXT3D") == Dict(:off => 0, :lhs => 1, :rhs => 2)[d.xt3d]
        given("DSP/DIFFC", d.diffc)
        if flag("DSP/IDISP") > 0
            ath2 = something(d.ath2, d.ath1)
            for (name, a) in (("ALH", d.alh), ("ALV", something(d.alv, d.alh)), ("ATH1", d.ath1), ("ATH2", ath2), ("ATV", something(d.atv, ath2)))
                same("DSP/$name", a)
            end
        else
            @test all(isnothing, (d.alh, d.alv, d.ath1, d.ath2))
        end
    end
    @testset "IST $(i.name)" for i in m.ist
        @test flag("$(i.name)/IDCY") == i.decay_order && flag("$(i.name)/ISRB") == findfirst(==(i.sorption), (:none, :linear, :freundlich, :langmuir)) - 1
        given("$(i.name)/CIM", i.cim, zeros(length(m.ic.strt)))
        for name in (:porosity, :volfrac, :zetaim, :decay, :decay_sorbed, :bulk_density, :distcoef, :sp2)
            given("$(i.name)/$(uppercase(string(name)))", getfield(i, name))
        end
    end
    # The period data of the last period (without time series).
    @testset "$(b.name)" for b in m.boundaries
        p = period_data(b.periods, nper(s.tdis))
        w(name) = final["$(m.name)/$(b.name)/$name"]
        @test only(w("MAXBOUND")) == b.maxbound && only(w("NAUX")) == length(b.auxnames) && only(w("IAUXMULTCOL")) == b.auxmultcol
        nb = Int(only(w("NBOUND")))
        @test nb == (isnothing(p) ? 0 : length(p.nodeu))
        if nb > 0
            @test act[w("NODELIST")[1:nb]] == p.nodeu
            isempty(p.ts) && @test w(boundary_kind(b) === :CNC ? "TSPVAR" : "SMASSRATE")[1:nb] == p.bound[1, :]
            n[] += 2
        end
    end
    # SSM source types by flow package, in the order of the flow model's packages.
    x = findfirst(x -> x.transport == m.name, s.flow_transport)
    isnothing(m.ssm) || isnothing(x) || @testset "SSM" begin
        flow = model_spec(s, s.flow_transport[x].flow)
        source(b) = findfirst(q -> q.package == b.name, m.ssm.sources)
        types = [isnothing(source(b)) ? 0 : findfirst(==(m.ssm.sources[source(b)].srctype), (:aux, :auxmixed, :spc6, :spc6mixed)) for b in flow.boundaries]
        cols = [isnothing(source(b)) ? 0 : something(findfirst(==(m.ssm.sources[source(b)].auxname), b.auxnames), 0) for b in flow.boundaries]
        @test v("SSM/ISRCTYPE") == types && v("SSM/IAUXPAK") == cols
        for (ip, b) in enumerate(flow.boundaries)
            q = source(b)
            (isnothing(q) || isnothing(m.ssm.sources[q].spc) || !m.ssm.sources[q].spc.readasarrays) && continue
            a = period_data(m.ssm.sources[q].spc.periods, nper(s.tdis))
            isempty(a.tas) && (@test final["$(m.name)/SPC-$ip/DBLVEC"] == a.values["concentration"]; n[] += 1)
        end
    end
    return n[]
end

@testset "GWT model with every package" begin
    s = load_files(TRANSPORT_SIM)
    @test [m.name for m in s.models] == ["FLOW"] && sprint(show, s) == "SimulationSpec(2 model(s): FLOW, TRANS; 3 period(s); 1 exchange(s))"
    m = only(s.transport)
    @test m === model_spec(s, "trans") && m isa GwtSpec && m.save_flows && m.print_input && !m.print_flows
    x = only(s.flow_transport)
    @test (x.flow, x.transport, x.id, x.exgtype) == ("FLOW", "TRANS", 1, "GWF6-GWT6") && isempty(gwf_exchange_ids(s))
    @test m.fmi.save_flows && m.fmi.flow_imbalance_correction && isempty(m.fmi.files)
    @test m.adv.scheme === :tvd && m.adv.ats_percel == 0.5
    @test m.dsp.xt3d === :off && m.dsp.alh == ones(15) && isnothing(m.dsp.alv) && isnothing(m.dsp.atv)
    @test m.mst.sorption === :freundlich && m.mst.decay_order == 1 && m.mst.save_flows && m.mst.sorbate_file == "trans.mst.sorbate"
    @test m.mst.porosity == collect(0.1:0.01:0.24)
    i = only(m.ist)
    @test i.name == "IST-1" && i.budget_file == "trans.ist.bud" && i.budgetcsv_file == "trans.ist.csv" && i.cim_file == "trans.ist.cim"
    @test i.cim_print_format == PrintFormat(5, 12, 4, "GENERAL") && i.sorbate_file == "trans.ist.sorbate" && i.volfrac == fill(0.25, 15)
    @test m.oc.head_file == "trans.ucn" && m.oc.budget_file == "trans.cbc" && m.oc.head_print_format == PrintFormat(5, 12, 4, "GENERAL")
    @test OcRecord(:save, "CONCENTRATION", :all, Int[]) in m.oc.periods.data[1]
    @test m.obs_files == ["trans.obs"] && [e.type for e in m.obs.outputs[1].observations] == ["CONCENTRATION", "FLOW-JA-FACE"]
    # CNC before SRC, as in MF6's package list.
    @test [(b.name, boundary_kind(b)) for b in m.boundaries] == [("CNC-1", :CNC), ("SRC-1", :SRC)]
    cnc, src = m.boundaries
    p = cnc.periods.data[1]
    @test p.nodeu == [11] && p.bound == [2.0;;] && p.auxvar == [1.5;;] && p.boundname == ["INLET"] && cnc.auxmultcol == 1 && !cnc.highest_saturated
    @test cnc.obs.outputs[1].observations[1].boundname == "INLET"
    @test src.highest_saturated && src.periods.iper == [2] && src.periods.data[1].bound == [0.25;;]
    # SSM: SOURCES, then FILEINPUT.
    @test m.ssm.print_flows && m.ssm.save_flows
    @test [(q.package, q.srctype, q.auxname) for q in m.ssm.sources] == [("CHD-1", :aux, "CONCENTRATION"), ("WEL-1", :spc6mixed, ""), ("RCH-1", :spc6, "")]
    spc = m.ssm.sources[2].spc
    @test spc.maxbound == 3 && spc.print_input && spc.ts_files == ["trans.wel.spc.ts"] && spc.periods.iper == [1, 2]
    q = spc.periods.data[1]
    @test q.bndno == [1, 2] && q.var == [:CONCENTRATION, :CONCENTRATION] && q.value == [7.0, 8.0] && all(==(Symbol("")), q.ts)
    q = spc.periods.data[2]
    @test q.bndno == [1] && isnan(only(q.value)) && q.ts == [:WELLCONC] && spc.timeseries[:WELLCONC].values == [1.0, 21.0]
    spca = m.ssm.sources[3].spc
    @test spca.readasarrays && spca.periods.iper == [2] && spca.periods.data[1].values["concentration"] == 1.0:15.0

    # XT3D: default, RHS (wins over OFF).
    xt3d(new) = load_files(transport_files("trans.dsp" => ("XT3D_OFF" => new))).transport[1].dsp.xt3d
    @test xt3d("") === :lhs && xt3d("XT3D_RHS") === :rhs && xt3d("XT3D_RHS\n  XT3D_OFF") === :rhs
    # Zero order wins over first order; ATS_PERCEL 0 is none; SCHEME default.
    m = load_files(
        transport_files(
            "trans.mst" => ("FIRST_ORDER_DECAY" => "ZERO_ORDER_DECAY\n  FIRST_ORDER_DECAY"), "trans.ist" => ("FIRST_ORDER_DECAY" => "ZERO_ORDER_DECAY"),
            "trans.adv" => ("  SCHEME TVD\n  ATS_PERCEL 0.5" => "  ATS_PERCEL 0.0"),
        ),
    ).transport[1]
    @test m.mst.decay_order == 2 && m.adv.scheme === :upstream && isnan(m.adv.ats_percel)
    # A TEMPERATURE setting in the SPC6 file of a GWT model is read (and unused), as in MF6.
    m = load_files(transport_files("trans.wel.spc" => ("2 CONCENTRATION" => "2 TEMPERATURE"))).transport[1]
    @test m.ssm.sources[2].spc.periods.data[1].var == [:CONCENTRATION, :TEMPERATURE]
    # Arrays given without the option that uses them: MF6's warning.
    nosorp = transport_files("trans.mst" => ("  SORPTION FREUNDLICH\n" => ""), "trans.ist" => ("  SORPTION FREUNDLICH\n" => ""))
    m = (@test_logs (:warn, r"BULK_DENSITY will have no affect") match_mode = :any load_files(nosorp)).transport[1]
    @test m.mst.sorption === :none && m.mst.sp2 == fill(0.7, 15)
    # Every option of the tables is one of the DFN.
    for ((dfn, block), tags) in SUPPORTED_OPTIONS
        startswith(dfn, "gwt-") || dfn in ("utl-spc", "utl-spca", "exg-gwtgwt") || continue
        known = [uppercase(v.name) for v in ModflowGPU.dfn_block(ModflowGPU.dfn_definition(dfn), block).variables]
        @test all(t -> t in known || t == "AUX", tags)
    end
end

@testset "GWT models: read, not run" begin
    s = load_files(TRANSPORT_SIM)
    for f in (() -> run_simulation(s), () -> initialize(s), () -> mktempdir(d -> write_simulation(d, s)), () -> simulation_solutions(s))
        e = try
            f()
        catch err
            err
        end
        @test e isa MF6UnsupportedError && startswith(e.msg, "unsupported: running or writing a GWT6 model ('TRANS')")
    end
    unsupported_of(files; strict = true) = try
        load_files(files; strict)
    catch err
        err
    end
    for strict in (true, false)
        for t in ("SFT6", "LKT6", "MWT6", "UZT6", "MVT6", "API6")
            e = unsupported_of(transport_files("trans.nam" => ("  OC6" => "  $t  x.x  adv\n  OC6")); strict)
            @test e isa MF6UnsupportedError && e.msg == "unsupported: $t package 'ADV' in model 'TRANS'"
        end
        e = unsupported_of(transport_files("mfsim.nam" => ("GWT6  trans.nam" => "GWE6  trans.nam")); strict)
        @test e isa MF6UnsupportedError && startswith(e.msg, "unsupported: GWE6 model 'TRANS'")
        e = unsupported_of(transport_files("flow.nam" => ("  OC6" => "  BUY6  flow.buy\n  OC6")); strict)
        @test e isa MF6UnsupportedError && startswith(e.msg, "unsupported: BUY6 package")
    end
    e = unsupported_of(transport_files("trans.mst" => ("  SAVE_FLOWS" => "  EXPORT_ARRAY_ASCII")))
    @test e isa MF6UnsupportedError && startswith(e.msg, "unsupported: MST6 option EXPORT_ARRAY_ASCII")
end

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

@testset "GWT6-GWT6 exchange" begin
    s = load_files(gwtgwt_files())
    @test [(x.flow, x.transport, x.id) for x in s.flow_transport] == [("FLOW", "TRANS", 1), ("FLOW2", "TRANS2", 3)] && gwf_exchange_ids(s) == [2]
    x = only(s.transport_exchanges)
    @test (x.model1, x.model2, x.id, x.flowmodel1, x.flowmodel2) == ("TRANS", "TRANS2", 4, "FLOW", "FLOW2")
    @test x.adv_scheme === :utvd && x.dsp_xt3d === :lhs && x.print_flows && x.save_flows && !x.print_input && x.boundnames
    @test x.data.nodem1 == [10, 15] && x.data.nodem2 == [6, 11] && x.data.auxnames == ["ANGLDEGX", "CDIST"] && x.data.boundname == ["MID", ""]
    @test [(e.cells, e.boundname) for e in x.obs.outputs[1].observations] == [([2], ""), (Int[], "MID")]
    @test endswith(sprint(show, s), "4 exchange(s))")
    xt3d(new) = only(load_files(transport_files("sim.gwtgwt" => ("  PRINT_FLOWS" => new); files = gwtgwt_files())).transport_exchanges).dsp_xt3d
    @test xt3d("  DSP_XT3D_OFF") === :off && xt3d("  DSP_XT3D_RHS") === :rhs
    e = try
        load_files(transport_files("sim.gwtgwt" => ("  PRINT_FLOWS" => "  MVT6 FILEIN x.mvt"); files = gwtgwt_files()))
    catch err
        err
    end
    @test e isa MF6UnsupportedError && occursin("MVT6 on a GWT6-GWT6 exchange", e.msg)
end

# Input mf6 6.8.2 rejects: (name, edits, message), on TRANSPORT_SIM and `gwtgwt_files()`.
const _GWT_FIRST = "mfsim.nam" => ("GWF6  flow.nam  flow\n  GWT6  trans.nam  trans" => "GWT6  trans.nam  trans\n  GWF6  flow.nam  flow")
const _TRANSPORT_ERRORS = [
    ("no IC", ["trans.nam" => ("  IC6  trans.ic\n" => "")], "Initial conditions (IC6) package not specified."),
    ("no MST", ["trans.nam" => ("  MST6  trans.mst\n  ADV6  trans.adv\n" => "  ADV6  trans.adv\n"), "trans.nam" => ("  IST6  trans.ist\n" => "")], "Mass storage and transfer (MST6) package not specified."),
    ("no DIS", ["trans.nam" => ("  DIS6  trans.dis\n" => "")], "Discretization package not specified for model \"TRANS\"."),
    ("two ADV", ["trans.nam" => ("  ADV6  trans.adv\n" => "  ADV6  trans.adv\n  ADV6  trans.adv\n")], "Multiple instances specified for model base package type [model=TRANS, type=ADV6]."),
    ("GWF package", ["trans.nam" => ("  OC6" => "  WEL6 flow.wel\n  OC6")], "Model package type not supported [model=TRANS, type=WEL6]."),
    ("package name", ["trans.nam" => ("  CNC6  trans.cnc" => "  CNC6  trans.cnc  src-1")], "Cannot create package.  Package name  already exists: SRC-1"),
    ("no SSM", ["trans.nam" => ("  SSM6  trans.ssm\n" => "")], "Flow model has boundary packages, but there is no SSM package.  The SSM package must be activated."),
    ("SSM without flow", ["mfsim.nam" => ("  GWF6-GWT6  sim.gwfgwt  flow  trans\n" => ""), "trans.nam" => ("  FMI6  trans.fmi\n" => "")], ModflowGPU._NO_FLOW_PACKAGES),
    (
        "FMI without PACKAGEDATA", ["mfsim.nam" => ("  GWF6-GWT6  sim.gwfgwt  flow  trans\n" => "")],
        "Programming error in memory manager. Variable 'FLOWTYPE' in '__INPUT__/TRANS/FMI' cannot be assigned because it does not exist in memory manager.",
    ),
    (
        "FMI FILEOUT", ["mfsim.nam" => ("  GWF6-GWT6  sim.gwfgwt  flow  trans\n" => ""), "trans.fmi" => ("END options\n" => "END options\nBEGIN packagedata\n  GWFHEAD FILEOUT trans.ic\nEND packagedata\n")],
        "Unexpected packagedata input keyword read: \"FILEOUT\".",
    ),
    (
        "same solution", ["mfsim.nam" => ("  IMS6  flow.ims  flow\n  IMS6  trans.ims  trans\n" => "  IMS6  flow.ims  flow  trans\n")],
        "Problem with GWF-GWT exchange GWF-GWT_1.  The GWF model must be solved by a different IMS than the GWT model. Furthermore, the IMS specified for GWF must be listed in mfsim.nam before the IMS for GWT.",
    ),
    (
        "solution order", ["mfsim.nam" => ("  IMS6  flow.ims  flow\n  IMS6  trans.ims  trans\n" => "  IMS6  trans.ims  trans\n  IMS6  flow.ims  flow\n")],
        "Problem with GWF-GWT exchange GWF-GWT_1.  The GWF model must be solved by a different IMS than the GWT model. Furthermore, the IMS specified for GWF must be listed in mfsim.nam before the IMS for GWT.",
    ),
    ("model order", ["mfsim.nam" => ("flow  trans\nEND" => "trans  flow\nEND")], "Problem with GWF-GWT exchange GWF-GWT_1.  Specified GWF Model does not appear to be of the correct type."),
    ("two flow models", ["mfsim.nam" => ("flow  trans\nEND" => "flow  flow\nEND")], "Problem with GWF-GWT exchange GWF-GWT_1.  Specified GWT Model does not appear to be of the correct type."),
    ("exchange type", ["mfsim.nam" => ("GWF6-GWT6" => "GWF6-ABC6")], "Idm selector subcomponent not found; component=\"EXG\", subcomponent=\"GWFABC\"."),
    ("exchange file", ["mfsim.nam" => ("sim.gwfgwt" => "nofile.gwfgwt")], "Could not open \"nofile.gwfgwt\".  Specified file status OLD."),
    (
        "IDOMAIN count", ["trans.dis" => ("1 1 1 1 0" => "1 1 1 1 1")],
        "GWF and GWT Models do not have the same discretization for exchange GWF-GWT_1.  GWF Model has 15 user nodes and 14 reduced nodes.  GWT Model has 15 user nodes and 15 reduced nodes.  Ensure discretization packages, including IDOMAIN, are identical.",
    ),
    (
        "IDOMAIN", ["trans.dis" => ("1 1 1 1 0\n    1 1 1 1 1" => "1 1 1 1 1\n    1 1 1 1 0")],
        "GWF and GWT Models do not have the same discretization for exchange GWF-GWT_1.  GWF Model and GWT Model have different IDOMAIN arrays.  Ensure discretization packages, including IDOMAIN, are identical.",
    ),
    ("ADV scheme", ["trans.adv" => ("TVD" => "QUICK")], "Unknown scheme, must be \"UPSTREAM\", \"CENTRAL\", \"TVD\" or \"UTVD\""),
    ("ADV option", ["trans.adv" => ("SCHEME TVD" => "SCHEMA TVD")], "Input file tag not found: \"SCHEMA\" in block \"OPTIONS\"."),
    ("sorption", ["trans.mst" => ("FREUNDLICH" => "LINEER")], "Unknown sorption type was specified. Sorption must be specified as LINEAR, FREUNDLICH, or LANGMUIR."),
    ("DSP", ["trans.dsp" => ("  alh\n    CONSTANT 1.0\n" => "")], "if dispersivities are specified then ALH and ATH1 are required."),
    ("MST porosity", ["trans.mst" => (r"  porosity\n(.*\n){4}" => "")], "POROSITY not specified in GRIDDATA block."),
    ("MST BULK_DENSITY", ["trans.mst" => (r"  bulk_density\n.*\n" => "")], "Sorption is active but BULK_DENSITY not specified.  BULK_DENSITY must be specified in GRIDDATA block."),
    ("MST DISTCOEF", ["trans.mst" => (r"  distcoef\n.*\n" => "")], "Sorption is active but distribution coefficient not specified.  DISTCOEF must be specified in GRIDDATA block."),
    ("MST SP2", ["trans.mst" => (r"  sp2\n.*\n" => "")], "Freundlich or langmuir sorption is active but SP2 not specified.  SP2 must be specified in GRIDDATA block."),
    ("MST DECAY", ["trans.mst" => (r"  decay\n.*\n" => "")], "First or zero order decay is active but the first rate coefficient is not specified.  DECAY must be specified in GRIDDATA block."),
    ("MST DECAY_SORBED", ["trans.mst" => (r"  decay_sorbed\n.*\n" => "")], "DECAY_SORBED not provided in GRIDDATA block but decay and sorption are active.  Specify DECAY_SORBED in GRIDDATA block."),
    (
        "IST DECAY_SORBED without sorption", ["trans.ist" => (r"  decay_sorbed\n.*\n" => ""), "trans.ist" => ("  SORPTION FREUNDLICH\n" => ""), "trans.mst" => ("  SORPTION FREUNDLICH\n" => "")],
        "DECAY_SORBED not provided in GRIDDATA block but decay and sorption are active.  Specify DECAY_SORBED in GRIDDATA block.",
    ),
    ("IST ZETAIM", ["trans.ist" => (r"  zetaim\n.*\n" => "")], "Dual domain is active but dual domain mass transfer rate (ZETAIM) was not specified.  ZETAIM must be specified in GRIDDATA block."),
    ("IST POROSITY", ["trans.ist" => (r"  porosity\n.*\n" => "")], "Dual domain is active but immobile domain POROSITY was not specified.  POROSITY must be specified in GRIDDATA block."),
    ("IST VOLFRAC", ["trans.ist" => (r"  volfrac\n.*\n" => "")], "Dual domain is active but immobile domain VOLFRAC was not specified.  VOLFRAC must be specified in GRIDDATA block. This is a new requirement for MODFLOW versions later than version 6.4.1."),
    ("IST decay", ["trans.ist" => ("FIRST_ORDER_DECAY" => "ZERO_ORDER_DECAY")], "DECAY must be activated consistently between the MST and IST Packages.  Activate or deactivate DECAY for both Packages."),
    (
        "IST sorption", ["trans.ist" => ("FREUNDLICH" => "LANGMUIR")],
        "SORPTION must be activated consistently between the MST and IST Packages.  Activate or deactivate SORPTION for both Packages.  If activated, the same type of sorption (LINEAR, FREUNDLICH, or LANGMUIR) must be specified in the options block of both the MST and IST Packages.",
    ),
    ("SSM package", ["trans.ssm" => ("  chd-1" => "  chd-9")], "Flow package cannot be found: CHD-9"),
    ("SSM FILEINPUT package", ["trans.ssm" => ("  wel-1" => "  wel-9")], "Flow package cannot be found: WEL-9"),
    (
        "SSM twice", ["trans.ssm" => ("  wel-1  SPC6" => "  chd-1  SPC6")],
        "A package cannot be specified more than once in the SSM SOURCES block.  The following package was specified more than once: CHD-1",
    ),
    ("SSM srctype", ["trans.ssm" => ("  AUX  " => "  AUXMIX  ")], "SRCTYPE must be AUX or AUXMIXED.  Found: AUXMIX"),
    ("SSM auxname", ["trans.ssm" => ("  concentration" => "  conc")], "Auxiliary name cannot be found: CONC"),
    ("SSM no auxname", ["trans.ssm" => ("  concentration" => "")], "Auxiliary name cannot be found:"),
    ("SSM no SOURCES", ["trans.ssm" => ("BEGIN sources\n  chd-1  AUX  concentration\nEND sources\n" => "")], "Error: Required block \"SOURCES\" not found. Found block \"FILEINPUT\" instead."),
    ("SSM SPC7", ["trans.ssm" => ("  SPC6  FILEIN  trans.wel" => "  SPC7  FILEIN  trans.wel")], "SRCTYPE must be SPC6. Found: SPC7"),
    ("SSM FILEOUT", ["trans.ssm" => ("  FILEIN  trans.wel" => "  FILEOUT  trans.wel")], "SPC6 keyword must be followed by \"FILEIN\" then by filename and optionally by <MIXED>."),
    ("SPC file", ["trans.ssm" => ("trans.wel.spc" => "nofile.spc")], "Could not open \"nofile.spc\".  Specified file status OLD."),
    ("SPC no file", ["trans.ssm" => ("  FILEIN  trans.wel.spc  MIXED" => "  FILEIN")], "Could not open \"\".  Specified file status OLD."),
    ("SPC BNDNO", ["trans.wel.spc" => ("  2 CONC" => "  4 CONC")], "BNDNO 4 on row 2 must be greater than 0 and less than or equal to 3."),
    ("SPC BNDNO 0", ["trans.wel.spc" => ("  2 CONC" => "  0 CONC")], "BNDNO 0 on row 2 must be greater than 0 and less than or equal to 3."),
    ("SPC setting", ["trans.wel.spc" => ("  2 CONCENTRATION" => "  2 CONC")], "Unrecognized keystring keyword \"CONC\" in PERIOD block."),
    (
        "SPC MAXBOUND 0", ["trans.wel.spc" => ("MAXBOUND 3" => "MAXBOUND 0")],
        "Programming error in memory manager. Variable 'CONCENTRATION' in '__INPUT__/TRANS/SSM-SPC1' cannot be assigned because it does not exist in memory manager.",
    ),
    (
        "SPC no MAXBOUND", ["trans.wel.spc" => ("  MAXBOUND 3\n" => "")],
        "Programming error in memory manager. Variable 'MAXBOUND' in '__INPUT__/TRANS/SSM-SPC1' cannot be assigned because it does not exist in memory manager.",
    ),
    ("SPC series", ["trans.wel.spc" => ("wellconc" => "noseries")], "Error in list input. Expected numeric value or time-series name, but found 'NOSERIES'."),
    (
        "SPC MAXBOUND", ["trans.wel.spc" => ("MAXBOUND 3" => "MAXBOUND 1"), "trans.wel.spc" => ("  2 CONCENTRATION 8.0\n" => "")],
        "The SPC Package corresponding to flow package WEL-1 has MAXBOUND set less than the number of boundaries active in this package.  Found MAXBOUND equal 1 and number of flow boundaries (NBOUND) equal 2. Increase MAXBOUND in the SPC input file for this package.",
    ),
    (
        "SPC list for RCHA", [
            "trans.ssm" => ("  rch-1  SPC6  FILEIN  trans.rch.spc" => "  rch-1  SPC6  FILEIN  trans.wel.spc"), "trans.ssm" => ("  wel-1  SPC6  FILEIN  trans.wel.spc  MIXED\n" => ""),
            "trans.wel.spc" => ("MAXBOUND 3" => "MAXBOUND 15"),
        ],
        "Array-based recharge must be used with array-based stress package concentrations.  GWF Package RCH-1 is being used with list-based SPC6 input.  Use array-based SPC6 input instead.",
    ),
    (
        "SPC array for WEL", ["trans.ssm" => ("trans.wel.spc" => "trans.rch.spc")],
        "List-based packages must be used with list-based stress package concentrations.  GWF Package WEL-1 is being used with array-based SPC6 input.  Use list-based SPC6 input instead.",
    ),
    (
        "SPC list for RCHA, MAXBOUND", ["trans.ssm" => ("  wel-1  SPC6  FILEIN  trans.wel.spc  MIXED\n" => ""), "trans.ssm" => ("trans.rch.spc" => "trans.wel.spc")],
        "The SPC Package corresponding to flow package RCH-1 has MAXBOUND set less than the number of boundaries active in this package.  Found MAXBOUND equal 3 and number of flow boundaries (NBOUND) equal 15. Increase MAXBOUND in the SPC input file for this package.",
    ),
    # A GWT model before its GWF model: `ssm_ar` runs before the flow packages are read.
    ("GWT first, AUX", [_GWT_FIRST], "Auxiliary name cannot be found: CONCENTRATION"),
    (
        "GWT first, SPC array", [_GWT_FIRST, "trans.ssm" => ("  chd-1  AUX  concentration\n" => "")],
        "List-based packages must be used with list-based stress package concentrations.  GWF Package RCH-1 is being used with array-based SPC6 input.  Use list-based SPC6 input instead.",
    ),
    ("SPC period order", ["trans.wel.spc" => ("BEGIN period 1" => "BEGIN period 2")], "Error in stress period 2. Period numbers not increasing.  Found 2 but last period block was assigned 2."),
    ("CNC cell", ["trans.cnc" => ("  1 3 1" => "  1 1 5")], "Cell is outside active grid domain: (1,1,5)"),
    ("CNC AUXMULTNAME", ["trans.cnc" => ("AUXMULTNAME mult" => "AUXMULTNAME m")], "AUXMULTNAME was specified as M but no AUX variable found with this name."),
    ("OC file", ["trans.oc" => ("  CONCENTRATION FILEOUT trans.ucn\n" => "")], " REQUESTING TO SAVE CONCENTRATION BUT CONCENTRATION SAVE FILE NOT SPECIFIED. CONCENTRATION SAVE FILE MUST BE SPECIFIED IN OUTPUT CONTROL OPTIONS."),
    ("OC HEAD", ["trans.oc" => ("SAVE CONCENTRATION ALL" => "SAVE HEAD ALL")], "Input OC period block rtype not found:  \"HEAD\"."),
    ("OBS type", ["trans.obs" => ("c1 CONCENTRATION" => "c1 HEAD")], "Observation type not found: HEAD"),
    ("CNC OBS type", ["trans.cnc.obs" => ("cnc1 CNC" => "cnc1 SRC")], "Observation type not found: SRC"),
]

_gwtgwt_need(what) = "GWT-GWT exchange GWT-GWT_4 requires that $what"
const _GWTGWT_ERRORS = [
    ("GWFMODELNAME1", ["sim.gwtgwt" => ("  GWFMODELNAME1 flow\n" => "")], _gwtgwt_need("GWFMODELNAME1 be entered in the OPTIONS block.")),
    ("GWFMODELNAME2", ["sim.gwtgwt" => ("  GWFMODELNAME2 flow2\n" => "")], _gwtgwt_need("GWFMODELNAME2 be entered in the OPTIONS block.")),
    ("ANGLDEGX, DSP", ["sim.gwtgwt" => ("ANGLDEGX" => "OTHER")], _gwtgwt_need("ANGLDEGX be specified as an auxiliary variable because dispersion was specified in one or both transport models.")),
    (
        "ANGLDEGX, XT3D", ["sim.gwtgwt" => ("ANGLDEGX" => "OTHER"), "trans.nam" => ("  DSP6  trans.dsp\n" => ""), "trans2.nam" => ("  DSP6  trans2.dsp\n" => "")],
        _gwtgwt_need("ANGLDEGX be specified as an auxiliary variable because XT3D is enabled"),
    ),
    ("XT3D OFF and RHS", ["sim.gwtgwt" => ("  PRINT_FLOWS" => "  DSP_XT3D_OFF\n  DSP_XT3D_RHS")], "DSP_XT3D_OFF and DSP_XT3D_RHS cannot both be set as options."),
    ("ADV_SCHEME", ["sim.gwtgwt" => ("UTVD" => "QUICK")], "Unrecognized input value for ADV_SCHEME option."),
    ("DEV option", ["sim.gwtgwt" => ("  PRINT_FLOWS" => "  DEV_INTERFACEMODEL_ON")], "Invalid keyword 'DEV_INTERFACEMODEL_ON' detected in block 'OPTIONS'."),
    (
        "solutions", ["mfsim.nam" => ("  IMS6  trans.ims  trans  trans2" => "  IMS6  trans.ims  trans\n  IMS6  trans.ims  trans2")],
        "Two models are connected in a GWT exchange but they are in different solutions. GWT models must be in same solution: TRANS TRANS2",
    ),
    (
        "flow exchange cells", ["sim.gwtgwt" => ("  1 3 5  1 3 1" => "  1 3 5  1 2 1")],
        "Cannot find GWF-GWF exchange when connecting GWT model TRANS with exchange GWT-GWT_4 to GWF model FLOW. Note: GWF-GWF and GWT-GWT need identical exchange data (both in value and order) for the match to succeed.",
    ),
    (
        "flow model names", ["sim.gwtgwt" => ("GWFMODELNAME1 flow\n  GWFMODELNAME2 flow2" => "GWFMODELNAME1 flow2\n  GWFMODELNAME2 flow")],
        "Cannot find GWF-GWF exchange when connecting GWT model TRANS with exchange GWT-GWT_4 to GWF model FLOW. Note: GWF-GWF and GWT-GWT need identical exchange data (both in value and order) for the match to succeed.",
    ),
    ("model 1 type", ["mfsim.nam" => ("sim.gwtgwt  trans  trans2" => "sim.gwtgwt  flow  trans2")], "Problem with GWT-GWT exchange GWT-GWT_4.  First specified GWT Model does not appear to be of the correct type."),
    ("model 2 type", ["mfsim.nam" => ("sim.gwtgwt  trans  trans2" => "sim.gwtgwt  trans  flow2")], "Problem with GWT-GWT exchange GWT-GWT_4.  Second specified GWT Model does not appear to be of the correct type."),
    ("GWF-GWF of a GWT model", ["mfsim.nam" => ("sim.gwfgwf  flow  flow2" => "sim.gwfgwf  flow  trans2")], "Problem with GWF-GWF exchange GWF-GWF_2.  Second specified GWF Model does not appear to be of the correct type."),
    ("cell", ["sim.gwtgwt" => ("  1 2 5 " => "  1 1 5 ")], "TRANS Cell is outside active grid domain (1,1,5)."),
    ("obs id", ["sim.gwtgwt.obs" => ("FACE 2" => "FACE 3")], "Exchange id \"3\" for observation \"FLOW-JA-FACE\" is invalid in package \"GWT-GWT_4\""),
    ("obs name", ["sim.gwtgwt.obs" => ("FACE mid" => "FACE top")], "Exchange \"TOP\" for observation \"FLOW-JA-FACE\" is invalid in package \"GWT-GWT_4\""),
]

# An mf6 or ported message without the parts that differ in form: the file unit, the block or
# period named by the port, the doubled parentheses around a cell and the case of names.
_plain_message(m) = lowercase(
    replace(m, r" on unit \d+" => "", r" \(block \w+\)" => "", r"^PERIOD \d+: " => "", "((" => "(", "))" => ")"),
)

@testset "Transport input errors: MF6's messages" begin
    # mf6 has no message for a second flow model or exchange (it stops on a corrupted line).
    twice = transport_files("mfsim.nam" => ("  GWF6-GWT6  sim.gwfgwt  flow  trans\n" => "  GWF6-GWT6  sim.gwfgwt  flow  trans\n"^2))
    @test occursin("only one GWF6-GWT6 exchange", input_error_of(() -> load_files(twice)).msg)
    isfile(RUN_MF6) || @info "mf6 not found at $RUN_MF6: the transport input messages are checked against the recorded ones only"
    for (files, cases) in ((TRANSPORT_SIM, _TRANSPORT_ERRORS), (gwtgwt_files(), _GWTGWT_ERRORS))
        @testset "$name" for (name, edits, msg) in cases
            mktempdir() do dir
                write_files(dir, transport_files(edits...; files))
                e = try
                    load_simulation(dir)
                catch err
                    err
                end
                @test e isa MF6InputError
                e isa MF6InputError || return
                want = _plain_message(_mv_norm(msg))
                @test startswith(_plain_message(_mv_port(e.msg)), want)
                if isfile(RUN_MF6)
                    theirs = something(_mv_mf6_error(_run_mf6_output(dir)), "mf6 gave no error")
                    ok = startswith(_plain_message(theirs), want)
                    ok || @info "mf6 differs" name theirs
                    @test ok
                end
            end
        end
    end
end

# Rows (number, value) of the listing's tables of list-based SPC6 input of flow package `pkg`.
function listed_spc(file, pkg)
    out = Vector{Pair{Int, Float64}}[]
    reading = false
    for l in eachline(file)
        if occursin("INPUT VALUES FOR", l) && occursin("(PACKAGE $pkg)", l)
            push!(out, [])
            reading = true
        elseif reading
            w = split(replace(l, '|' => ' '))
            k = isempty(w) ? nothing : tryparse(Int, w[1])
            if !isnothing(k)
                push!(out[end], k => parse(Float64, w[end]))
            elseif !isempty(out[end])
                reading = false
            end
        end
    end
    return out
end

@testset "mf6 runs the test models" begin
    if isfile(RUN_MF6)
        for files in (TRANSPORT_SIM, gwtgwt_files())
            mktempdir() do dir
                out = _run_mf6_output(write_files(dir, files))
                @test occursin("Normal termination of simulation", out)
                # The SPC6 list as mf6 prints it, all MAXBOUND rows (it is not in libmf6's memory).
                rows = listed_spc(joinpath(dir, "trans.lst"), "WEL-1")
                p1, p2 = load_simulation(dir).transport[1].ssm.sources[2].spc.periods.data
                @test p1.bndno == [1, 2] && rows[1] == [1 => p1.value[1], 2 => p1.value[2], 3 => 0.0]
                @test only(p2.bndno) == 1 && rows[end][2] == (2 => p1.value[2])
            end
        end
    else
        @info "Skipping the mf6 runs of the transport test models: mf6 not found at $RUN_MF6"
    end
end

const _TRANSPORT_AUTOTESTS = joinpath(REFERENCE_DIR, "autotests")

# Autotests compared with libmf6: small, together with every package and discretization.
const _TRANSPORT_MEMORY_CASES = (
    "adv04", "disu01", "dsp02", "dsp04", "dsp05_noadv", "dvscale", "fmi02", "ist01", "ist02", "mst02", "mst03",
    "mst06_noadv", "mst07_1storder", "mst08", "spc_ts", "src01", "ssm02", "ssm03", "ssm04", "ats_gwtgwt",
)

@testset "Transport input equals libmf6's memory" begin
    if !libmf6_available()
        @info "Skipping the comparison of transport input with libmf6: see docs/dev/reference_tooling.md"
    else
        for (files, n) in ((TRANSPORT_SIM, 20), (gwtgwt_files(), 40))
            mktempdir() do dir
                s = load_simulation(write_files(dir, files))
                mem = libmf6_transport(dir)
                @test sum(m -> compare_transport_memory(s, m, mem), s.transport) >= n
            end
        end
        if isdir(_TRANSPORT_AUTOTESTS)
            auto = TOML.parsefile(joinpath(@__DIR__, "..", "..", "validation", "autotests.toml"))["autotests"]
            @testset "$name" for name in _TRANSPORT_MEMORY_CASES
                case, c = first(sort!(collect(auto[name]["cases"]); by = first))
                for folder in c["folders"]
                    dir = joinpath(_TRANSPORT_AUTOTESTS, name, case, folder)
                    s = load_simulation(dir)
                    isempty(s.transport) && continue
                    # An FMI6 model reads files of the flow folder next to it.
                    mktempdir() do tmp
                        cp(joinpath(_TRANSPORT_AUTOTESTS, name, case), joinpath(tmp, "case"))
                        mem = libmf6_transport(joinpath(tmp, "case", folder))
                        @test sum(m -> compare_transport_memory(s, m, mem), s.transport) > 0
                    end
                end
            end
        end
    end
end

# The inventory of phases 9-11 (T9.0): every simulation folder of the transport cards loads,
# except those with a package or model of a later card.
@testset "Transport inventory loads" begin
    validation = joinpath(@__DIR__, "..", "..", "validation")
    sims = Tuple{String, String}[]
    for (name, c) in TOML.parsefile(joinpath(validation, "examples.toml"))["cases"]
        any(startswith("GT"), c["tiers"]) || continue
        append!(sims, [("$name/$f", joinpath(REFERENCE_DIR, "mf6examples", c["path"], f)) for f in c["folders"]])
    end
    for (name, x) in TOML.parsefile(joinpath(validation, "autotests.toml"))["autotests"], (case, c) in x["cases"]
        # Modules without a tier: those of the transport cards.
        startswith(x["tier"], "GT") || (isempty(x["tier"]) && !startswith(name, r"prt|gwe")) || continue
        append!(sims, [("$name/$case/$f", joinpath(_TRANSPORT_AUTOTESTS, name, case, f)) for f in c["folders"]])
    end
    # (part of the name, start of the message)
    rejected = [
        (r"^ex-gwt-(henry-[ab]|rotate|saltlake)/|^henry", "unsupported: BUY6 package"),  # T9.14
        (r"^ex-gwt-synthetic-valley/mf6gwf", "unsupported: SFR6 package"),
        (r"^ex-gwt-keating/mf6prt", "unsupported: PRT6 model"),
        (r"^tsp_adv_ats.*gwe", "unsupported: GWE6 model"),
        (r"^ex-gwt-adv-schemes.*/gwf_", "unsupported: NPF6 option EXPORT_ARRAY_ASCII"),
    ]
    ntransport = nflow = nrejected = missing_dirs = 0
    for (name, dir) in sort!(sims)
        isdir(dir) || (missing_dirs += 1; continue)
        k = findfirst(((re, _),) -> occursin(re, name), rejected)
        s = try
            Base.CoreLogging.with_logger(() -> load_simulation(dir), Base.CoreLogging.NullLogger())
        catch err
            err isa Union{MF6InputError, MF6UnsupportedError} || rethrow()
            err
        end
        if isnothing(k)
            s isa SimulationSpec || @info "does not load" name s
            @test s isa SimulationSpec
            s isa SimulationSpec && (isempty(s.transport) ? (nflow += 1) : (ntransport += 1))
        else
            nrejected += 1
            @test s isa MF6UnsupportedError && startswith(s.msg, rejected[k][2])
            # An output option of the flow model only: read with strict = false.
            occursin("EXPORT_ARRAY_ASCII", rejected[k][2]) && @test load_simulation(dir; strict = false) isa SimulationSpec
        end
    end
    if missing_dirs > 0
        @info "Skipping $missing_dirs of $(length(sims)) transport simulations: not in $REFERENCE_DIR (docs/dev/reference_tooling.md)"
    else
        @test (ntransport, nflow, nrejected) == (162, 26, 51)
    end
end
