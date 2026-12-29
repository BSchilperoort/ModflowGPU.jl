# API map of `src/`

Update this file in every card's merge; skip `src/input/dfn/definitions.jl` (generated).

One entry per file, in include order (`src/ModflowGPU.jl`): purpose, key types and
functions, and the test groups (`MFGPU_TEST_GROUPS`, see `test/runtests.jl`) that cover
it. Underscore-prefixed helpers are omitted.

## Public API (T8.2)

- **ModflowGPU.jl**: the `export` and `public` lists, by group (running, backends and
  precision, stepping, builder, output, backend authors). Exported: the user-facing names
  (`run_simulation`, `finalize_simulation`, the stepping calls, builders, readers);
  `public` only: `run` and `finalize` (aliases of `run_simulation` and
  `finalize_simulation`, same function objects; Base clash), `solve` (CommonSolve clash), `update` (CUDA.jl exports `update`),
  `device_bound!`, the error and component types (`MF6InputError`, `HeadStep`, ...), the
  backend hooks (`register_backend!`, `pin_memory!`, `free_memory!`, `host_mapped_zeros`,
  `free_device_arrays!`). Every public name has a docstring and is listed in exactly one
  `@docs` block of `docs/src/api/*.md` (`checkdocs = :public` in docs/make.jl). A new
  public name needs both. Tests: api (test/unit/api_test.jl: names vs the API pages,
  docstrings, no clash with Base exports, aliases).

## Backends and precision

- **backend_setup.jl**: backend registry, adapted from mGV. `select_backend` (name → KA
  backend), `register_backend!` (called by `ext/*Ext.jl`), `backend_options`,
  `backend_name`, `known_backend_package`, `_WG` (T4.5: static work-group size 256 of the element-wise kernels), `pin_memory!` (extension hook; returns a handle to keep, or `nothing`; CUDA, ROCm since T4.6), `free_memory!` (extension hook, T5.4: release a device array now; default `KernelAbstractions.unsafe_free!`, ROCm and CUDA methods), `free_device_arrays!` (T5.4: frees every device array reachable from an object; used by `finalize` and the AMG rebuild), `host_mapped_zeros`
  (extension hook, T3.1: device view of a host vector for reduction results; CPU, ROCm), `BackendEntry`, `BACKEND_REGISTRY`, `KNOWN_BACKENDS`; `_device_copy` (host array → new device array). Tests: backend.
- **ext/*Ext.jl** (AMDGPU, CUDA, Metal, oneAPI, OpenCL): `__init__` registers the backend;
  overrides `supports_float64` where needed; AMDGPUExt adds `host_mapped_zeros` and
  `pin_memory!` (registered host memory); AMDGPUExt and CUDAExt add `free_memory!` (T5.4). Tests: backend (GPU file with `MFGPU_TEST_BACKEND`).
- **precision.jl**: precision presets (PLAN.md 3.7). `resolve_precision(backend, preset)`
  → `(; T, Ts, Tp)` (`:double`, `:mixed` = Float64 with Float32 `Tp` since T4.4, `:single`; `:auto` = `:mixed` with Float64, else `:single`), `PRECISION_PRESETS`, `supports_float64` (extension hook). Tests: precision, kernel.
- **instrument.jl** (T4.1): optional timing of the hot loop. `@timed_section name expr`
  (one `Ref` load and a branch when off; no closure), `set_section_timer!` /
  `section_timer`, hooks `section_begin` / `section_end` (methods come from the timer type,
  e.g. benchmark/run.jl's `SyncTimer`). Sections: `assembly`, `linear_solve`
  (`precond_setup`, `precond_apply`, `spmv_dot`, `update_reduce`, `vector_update`, `true_residual`),
  `outer_reduction`, `underrelax` (picard.jl, krylov.jl); `period_data`,
  `start_timestep`, `flows`, `budget`, `output`, `mirrors` (stepping.jl). Tests: stepping.

## MF6 input (host)

- **input/tokenizer.jl**: MF6 line and word rules (URWORD). `InputLine`, `MF6InputError`,
  `input_error`, `read_input_lines`, `is_comment_line`, `tokenize_line`, `tokens` /
  `ntokens` / `token` / `eachtoken` (non-allocating words), `keyword`, `parse_double` /
  `parse_int`, `get_double` / `get_int`, `each_double`. Tests: input_tokenizer.
  T6.20: numbers as mf6 6.8.2's Intel runtime reads them: `parse_int` takes a real truncated
  toward zero (Int32 range), `_parse_digits` (sign and digits: repeat counts, arrays.jl),
  `_list_value` (repeat count `r*`, a slash ends the read), `_list_real`/`_LIST_REAL`
  (exponent letter without digits, underflow to 0).
  T6.21: `scalar_error` (BlockParser.f90 `ReadScalarError`: a number missing at the end of
  a line; `caps` for MF6's in-place upper case of keywords); `get_int`/`get_double(...;
  block, caps)` throw it when the word is missing.
  T6.22: InputOutput.f90 `openfile`: `openfile_iostat` (mf6 6.8.2's IOSTAT: 43 blank, 29
  missing, 30 a directory as output, 9 permission), `openfile_error` (MF6's message without
  the unit number; `at` an `InputLine` or a file), `check_openfile` (the one check where a
  file is opened); `read_input_lines(path; fname, at)` (a directory: u9rdcom's message).
  T6.23 review: `_list_value` takes several repeat counts (`3*4*5` is 5; 32-bit counts).
  T6.24: `is_null_value` (a null word: `3*`, `2*3*`, `/`), `null_value_error` (a null
  where MF6's variable is undefined); `_conversion_error` gives that message for a null.
- **input/dfn/schema.jl**: DFN schema types. `DfnVariable`, `DfnBlock`, `DfnDefinition`,
  `DFN_DEFINITIONS` (filled by the generated `definitions.jl`), `dfn_definition`,
  `dfn_block`, `dfn_variable`, `dfn_name`, `dfn_tag`. Tests: input_blocks.
- **input/dfn/generate.jl**: script that writes `definitions.jl` from the MF6 DFN files
  (`main`, `parse_dfn`); not loaded by the package.
- **input/blocks.jl**: block parser (BlockParser.f90), OPEN/CLOSE, plans of which blocks a
  file has. `InputBlock`, `InputFile`, `parse_blocks`, `read_input_file`, `find_block`,
  `find_blocks`, `block_number`, `ReadPlan` / `read_plan`, `select_blocks`. Tests:
  input_blocks, input_examples. T6.21: a header without its number is `scalar_error`
  ('BEGIN PERIOD').
  T6.22: `read_input_file(path; fname, at)` (the name as given and where, for the openfile
  error); a block OPEN/CLOSE file (also without a name: '') through `check_openfile`;
  `_check_fileout` (an output name that MF6's `openfile` REPLACE cannot open: blank, a
  missing directory or a directory; thrown at load); OBS CONTINUOUS FILEOUT without a name
  is Obs.f90's message.
  T9.4: `read_input_file(...; nper)`: nothing is read after the PERIOD block of the last period
  (`dynamic_rp`), with a warning (`_warn_after_nper`).
  T6.24: `_resolve_path` joins the name as given without normalizing it (`./sub/../x`:
  the system resolves it, as for MF6; messages keep the name-file spelling).
- **input/arrays.jl**: READARRAY (ArrayReaderBase.f90): control records, CONSTANT /
  INTERNAL / OPEN/CLOSE, LAYERED, binary arrays. `GridDims` (`dis_dims`, `disv_dims`,
  `disu_dims`, `grid_dims`), `array_size`, `layered_shape`, `ArrayControl`,
  `read_control_record`, `list_read!`, `read_array!`, `read_grid_array`,
  `read_array_block`, `BinaryArrayHeader`, `read_binary_array` / `write_binary_array`.
  Tests: input_arrays. T6.21: `block` keyword of `read_control_record`/`read_array!`/
  `read_grid_array` (CONSTANT, FACTOR, IPRN without a number: `scalar_error`).
  T6.22: OPEN/CLOSE without a name is `file = ""`; `read_array!` opens the file with
  `check_openfile` (binary: UNFORMATTED STREAM).
  T6.23: read errors as MF6 (`_read_data_error`: 'Error reading data for array X.  <Intel
  iomsg>, file F', `legacy` for ArrayReaders.f90's form; `_ld_kind` syntax vs conversion
  error, `_fortran_path` the file as Intel names it, `_gap_word` comment and END lines MF6
  reads inside INTERNAL data); repeat counts as Intel (count <= 0 fills the rest, `r*m*c`
  is m-1 copies); binary: header read error, MF6's 'Unexpected file size' message;
  `mf6_array_name` (MF6's array name, `mf6internal`); `read_array!(...; legacy)`; MF6's
  control-record message.
  T6.23 review: `_legacy_options` (TAS6 control records as ArrayReaders.f90
  `read_control_dbl`/`read_control_2`), `read_binary_array(...; legacy)`
  (`check_binary_size`, no file size check); control-record numbers with URWORD's message.
  T6.24: `_line_file(file, simdir)` (INTERNAL data: Intel's name of the package file, the
  name-file spelling); TAS6 FACTOR/IPRN null as `read_control_dbl` (1, -1). IDM binary
  arrays checked against mf6: one header per control record, M1-M3 unused, exact size.
- **input/lists.jl**: list and period input (IDM): cellids, boundnames, time-series refs,
  binary lists, OC/STO/TDIS period records, exchanges. `ListColumn`, `ListSchema` /
  `list_schema`, `PackageOptions` / `package_options`, `cellid`, `user_node`,
  `valid_cellid`, `PeriodList`, `TsRef`, `StressPeriods`, `ArrayPeriod`,
  `read_list_block`, `read_list_periods`, `read_array_periods`, `read_period_data`,
  `read_oc_periods` (`OcRecord`), `read_sto_periods`, `read_tdis_perioddata`,
  `read_records`, `ExchangeData` / `read_exchange_data` / `exchange_schema`,
  `write_binary_list`. Tests: input_lists.
  T6.11: `list_schema` takes the two cellid columns of HFB6 (`cellid1`, `cellid2`; `ncellid`
  2, `PeriodList.nodeu` holds both cells of each record in turn); binary lists with them.
  T6.18: `read_arraygrid_periods` (READARRAYGRID CHDG/WELG/DRNG/RIVG/GHBG,
  Mf6FileGridArray.f90 `param_load`: list schema and `PeriodList`s of the list form;
  `read_period_data` dispatches to it). Tests: input_lists, arraygrid.
  T6.21: `_missing_value` (a value missing at the end of a record: `scalar_error` with the
  block name, or with TS6 in a time-series column `read_value_or_time_series`'s message for
  ''); OC `FREQUENCY` without a number (or not one) is 0 (urword without errors).
  T6.22: binary list OPEN/CLOSE: 'Specified OPEN/CLOSE file X does not exist' (MF6's text,
  without the path), then `check_openfile`; `package_options` keeps a TS6/TAS6 FILEIN
  without a name as ''.
  T6.24: EVT PETM0 (optional last column) null keeps the struct array's row value
  (`read_list_block(...; last)`, `_keep_last!`: the block read before, 0 at first); a
  word that is not a number there is URWORD's error (was DNODATA); OC FREQUENCY null and a
  first STEPS null are `null_value_error`, a later STEPS null repeats the step before.
- **input/timeseries.jl** (T6.3): TS6 and TAS6 files and their evaluation on the host in
  Float64 (TimeSeries.f90, TimeArraySeries.f90). `TimeSeries` / `read_time_series_file`
  (NAME(S), METHOD(S), SFAC(S), several series per file, DNODATA), `ts_value(s, t0, t1)`
  (`GetValue`: STEPWISE/LINEAR time-weighted average over the step, LINEAREND value at
  `t1`), `TimeArraySeries` / `read_time_array_series_file`, `tas_values!` (`GetAverageValues`).
  Tests: timeseries. T6.23: TAS6 arrays read one row of `rowlen` (DIS: NCOL) per line, with
  ArrayReaders.f90's messages (`legacy`).
  T6.24: `file` keyword of both readers (the FILEIN name as given, in MF6's `dataFile`
  messages); TAS6 SFAC null keeps the SFAC before (1), TS6 SFAC null the SFAC/SFACS
  value before (`sfaclocal`; before none: `null_value_error`).
- **input/options.jl**: OPTIONS / DIMENSIONS / TIMING blocks through the DFN schema.
  `OptionSet`, `read_options`, `option`, `has_option`, `option_line`. Tests:
  simulation_loader. T6.21: `_read_members!` as `parse_record_tag` (a record ends at the end
  of the line; a tag without its number is `scalar_error`). T6.21 review: a missing string
  is '' (`GetString`); a keyword-first record line with the keyword alone is the keyword
  (OC `HEAD`), a second word that is no member tag is looked up as a block tag (`TS6 X`:
  'Input file tag not found'; `_second_is_tag`).
  T6.22: a FILEIN/FILEOUT name missing at the end of the line is '' (`load_io_tag`); any
  keyword alone on a line is that keyword (`FILEIN`, `FILEOUT` alone: no effect).
  T6.22 review: a value given twice keeps the first (`_set_first!`, the memory store; also
  the DIMENSIONS readers `grid_dims`, `package_options`, TDIS NPER, NEXG); `option_line`
  gives the first line (`last = true`: the last, for 'Multiple ...' errors).
  T6.23: a value member alone on a line (`FORMAT`: '', `COLUMNS`: `scalar_error`); a
  member with a second word that is no tag, and a nested record without its tag (`HEAD
  PRINT_FORMAT`): 'Input file tag not found'.
- **input/supported.jl**: what the engine supports; the loader checks input against it.
  `MF6UnsupportedError`, `SUPPORTED_OPTIONS`, `SUPPORTED_VALUES`, `SUPPORTED_FEATURES`,
  `UNSUPPORTED_PACKAGES` / `UNSUPPORTED_MODELS`, `check_options`, `check_value`,
  `check_feature` (T6.4: `:disv`, `:disu` supported; DISV/DISU options; T6.1: `:convertible`,
  `:convertible_storage`, NPF THICKSTRT/VARIABLECV/DEWATERED/PERCHED/REWET, WEL
  AUTO_FLOW_REDUCE). Tests: simulation_loader, input_lists.
  T6.6: `:multi_model` and `:exchange` supported, `:multi_solution` (more than one solution)
  not; `SUPPORTED_OPTIONS` of `exg-gwfgwf`.
  T6.10: NPF SAVE_SATURATION.
  T6.11: HFB6 no longer in `UNSUPPORTED_PACKAGES`; `SUPPORTED_OPTIONS` of `gwf-hfb` (PRINT_INPUT).
  T6.17: OC BUDGETCSV, IMS CSV_OUTER_OUTPUT / CSV_INNER_OUTPUT, WEL AUTO_FLOW_REDUCE_CSV.
  T6.18: `SUPPORTED_OPTIONS` of the READARRAYGRID variants (`gwf-chdg`, ...); IMS
  SCALING_METHOD L2NORM accepted; REORDERING_METHOD RCM and MD accepted (no effect).
  T6.12: NPF TVK6, STO TVS6; `SUPPORTED_OPTIONS` of `utl-tvk` and `utl-tvs`.
  T6.13: GNC6 no longer in `UNSUPPORTED_PACKAGES`; exchange option GNC6 accepted (the GNC6
  file itself is hand-parsed by `_load_gnc`, which checks its options).
  T6.15: `:multi_solution` supported.
  T6.22: `check_options` skips the `FILEIN`/`FILEOUT` keywords alone on a line.
  T6.23: `_MEMBERS_ALONE` (also OC `PRINT_FORMAT`, `FORMAT`, name file `UNDER_RELAXATION`).

## Model description (host specs, plain structs)

- **spec/grid.jl**: discretization specs (PLAN.md 3.2). `AbstractDisSpec`, `DisSpec`,
  `DisvSpec`, `DisuSpec`, `grid_dims`, `nodes_user`, `idomain_user`. Tests:
  simulation_loader, connectivity.
  T7.2: `SphericalGeometry` (a ModflowGPU extension: latitude of the outer edge of row 1,
  `northward`, `radius`), `EARTH_RADIUS`, `DisSpec.spherical` (`nothing` by default and
  from MF6 input). Tests: spherical.
- **input/obs.jl** (T6.7; included after spec/grid.jl): OBS6 input (Obs.f90
  `read_obs_options`/`read_obs_blocks`, Observe.f90 `ConstructObservation`, the ID
  processors of gwf-obs.f90 and `DefaultObsIdProcessor`). `ObsEntry` (name, type, user
  node(s) or boundname), `ObsOutputSpec` (one CONTINUOUS FILEOUT block, BINARY),
  `ObsSpec` (DIGITS, PRINT_INPUT), `OBS_TYPES` (per owner: `:GWF` HEAD/DRAWDOWN/FLOW-JA-FACE,
  package kinds incl. TO-MVR and WEL-REDUCTION), `OBSNODATA` (3.0e30), `read_obs_file(path,
  owner, dis)`. Loaded into `GwfSpec.obs` and `BoundarySpec.obs` by input/simulation.jl.
  Tests: obs.
  T6.6: owner `:GWFGWF` (`FLOW-JA-FACE`; `cells` holds the exchange number, or a boundary
  name), read for GWF-GWF exchanges. T6.20: a cellid where `parse_int` reads the first word
  (`nodeu_from_cellid`), an exchange number where `_obs_i10` does (`(i10)`: digits).
  T6.21: `_obs_idstring` (Observe.f90: the line after the type, or its last letter when
  nothing follows), `_obs_cellid` with missing indices 0 and `_nodeu_error`
  (`nodeu_from_string`'s messages for DIS, DISV, DISU).
  T6.24: a null first word of a package observation ID is a cellid (MF6 reads it as an
  integer, `iostat` 0), so `_obs_cellid`'s null message, not a boundary name.
- **spec/packages.jl**: GWF package specs. `NpfSpec`, `StoSpec` (`is_transient`), `IcSpec`,
  `OcSpec`, `PrintFormat`, `BoundarySpec{Kind}` (T6.3: `timeseries`, `timearrayseries`
  dictionaries by name, read by the loader, `_load_time_series` in input/simulation.jl,
  which also checks every name the period data use and, T6.1, rejects a TS6 file named twice), `BOUNDARY_KINDS`. Tests:
  simulation_loader, npf, timeseries.
- **spec/packages.jl** (T6.12): `TvPeriod` (a PERIOD block of TVK6/TVS6: user node, property
  `:K`/`:K22`/`:K33`/`:SS`/`:SY`, value or series name), `TvSpec` (`kind` `:TVK`/`:TVS`,
  PRINT_INPUT, DISABLE_STORAGE_CHANGE_INTEGRATION, TS6 files and series, periods);
  `NpfSpec.tvk`, `StoSpec.tvs`. Tests: tv.
- **spec/packages.jl** (T6.11): `HfbPeriod` (barriers of a PERIOD block: user nodes `cell1`,
  `cell2`, `hydchr`), `HfbSpec` (`maxhfb`, `print_input`, `periods::StressPeriods{HfbPeriod}`).
  Tests: hfb.
- **spec/packages.jl** (T6.13): `GncSpec` (GNC6: `print_input`, `print_flows`, `explicit`,
  `i2kn`, `numalphaj`; per GNCDATA record user nodes `noden`, `nodem`, `nodesj[:, k]` (0:
  none) and `alphasj[:, k]`). Tests: gnc.
- **spec/transport.jl** (T9.1): GWT6 specs. `AdvSpec`, `DspSpec`, `MstSpec`, `IstSpec`,
  `SsmSpec` / `SsmSource` (`srctype` :aux/:auxmixed/:spc6/:spc6mixed), `SpcSpec` / `SpcPeriod`
  (SPC6 list, or `ArrayPeriod`), `FmiSpec`, `AbstractTransportSpec`, `GwtSpec` (grid, IC, OC,
  OBS and CNC/SRC `BoundarySpec`s are the shared types), `FlowTransportExchangeSpec`,
  `TransportExchangeSpec`. In `SimulationSpec`: `transport`, `flow_transport`,
  `transport_exchanges`; `gwf_exchange_ids(spec)`: MF6 numbers of `exchanges`. Tests:
  transport_input.
- **spec/simulation.jl**: simulation-level specs. `TdisSpec` (`nper`), `ImsSpec`
  (`ims_defaults`), `SolutionGroupSpec`, `PackageEntry`, `GwfSpec`, `ExchangeSpec`,
  `SimulationSpec`, `model_spec`. Tests: simulation_loader.
  T6.6: `ExchangeSpec.obs` (the exchange's OBS6 file read, or `nothing`).
  T6.11: `GwfSpec.hfb` (`HfbSpec` or `nothing`).
  T6.13: `GwfSpec.gnc`, `ExchangeSpec.gnc` (`GncSpec` or `nothing`).
  T6.16: `AtsSpec` (ATS6 PERIODDATA columns `iperats`, `dt0`, `dtmin`, `dtmax`, `dtadj`,
  `dtfailadj`; `file`), `TdisSpec.ats` (`AtsSpec` or `nothing`), `ats_periods(ats, nper)`
  (`kperats`: the record of each period, 0 for none). Tests: ats.
- **input/simulation.jl**: simulation loader, mfsim.nam → `SimulationSpec` (TDIS, IMS,
  GWF name files, DIS/DISV/DISU, IC, NPF, STO, OC, boundaries, exchanges).
  `load_simulation`, `LENMODELNAME`, `LENPACKAGENAME`. Tests: simulation_loader (examples
  need `reference/`).
  T6.6: GWF6-GWF6 options checked with `strict`, the exchange OBS6 file read and its
  exchange numbers / boundary names checked (`gwf_gwf_rp_obs`).
  T6.11: `_load_hfb` (HFB6: MAXHFB, PERIOD blocks; one per model, `_GWF_BASE_FTYPES`).
  T6.16: `_load_ats` (ats.f90 `ats_read_options`/`_dimensions`/`_timing`/`ats_check_timing`
  with MF6's messages, `_fortran_g15_7`), IMS ATS_OUTER_MAXIMUM_FRACTION. Tests: ats.
  T6.18: READARRAYGRID stress packages read (`read_arraygrid_periods`); records at
  inactive cells dropped (`nodeu_to_nlist`). Tests: arraygrid.
  T6.12: `_load_tv` (TVK6 from NPF, TVS6 from STO: keystring PERIOD records `cellid
  property value|series`, TS6 files; one file per package). Tests: tv.
  T6.21: missing values: `MXITER` without a number keeps 1 (`read(fname, *, iostat)`),
  GNC6 and TVK6/TVS6 records value by value (`scalar_error`; TV: 'Unrecognized keystring
  keyword "" in PERIOD block.'); TS6/TAS6 `SFAC` as `read(keyvalue, *)` (input/timeseries.jl).
  T6.21 review: TS6/TAS6 `NAME`/`METHOD` without a value as MF6 ('' then its later error);
  `_load_oc` `ocd_rp_check` (SAVE without the file of the OPTIONS block); a name-file
  package without a file name is `open_mf6file`'s message.
  T6.22: files opened as MF6 does: `_Loader.named` (the line naming each file, `_name!`),
  `_check_input_file` (blank name: `open_mf6file`'s 'File unspecified', or `openfile`'s
  error for `_OPENFILE_FTYPES`: IMS6, the FILEIN of TS6/TAS6/OBS6/ATS6/exchange GNC6, and
  the `readarray` packages CHD/DRN/EVT/GHB/RCH/RIV/WEL; TDIS6 'does not exist'; then
  `check_openfile`), `_filein` through it, `_fileout` (HEAD/BUDGET/BUDGETCSV FILEOUT,
  GRB6, LIST, AUTO_FLOW_REDUCE_CSV; IMS CSV_OUTER/INNER_OUTPUT in `_ims_fileout`), no
  mfsim.nam: comarg.f90's message; mfsim.nam MODELS/EXCHANGES/SOLUTIONGROUP records with
  missing words as '' (a model without a file: 'File unspecified', IMS6: openfile; an
  exchange model name not found: IdmLoad.f90's 'Exchange has invalid (unrecognized) model
  name(s):'). Tests: input_lists (`_OF_CASES` vs mf6), input_tokenizer.
  T6.13: `_load_gnc` (GNC6 of a model, `_GWF_BASE_FTYPES`, and of an exchange,
  `GNC6_FILENAME`; hand-parsed as GhostNode.f90 `read_options`/`read_dimensions`/`read_data`:
  user nodes, active-cell check). Tests: gnc.
  T6.23: `_load_ims` keeps every CSV_OUTER/INNER_OUTPUT name but the last in
  `csv_replaced`; `_load_oc` sets a head print format only with COLUMNS, WIDTH, DIGITS and
  FORMAT (OutputControl.f90 `source_options`); TAS6 `rowlen`; period arrays named
  `mf6_array_name` (`AUXVAR` for auxiliaries). Tests: input_lists (`_AR_CASES`,
  `_RK_CASES` vs mf6).
  T6.24: MXITER null: the MXITER read before (one `mxiter` for all groups; none:
  `null_value_error`); TVK6/TVS6 value null: `null_value_error`; TS6/TAS6 read with the
  FILEIN name (`file`). Tests: input_lists (`_PS_CASES`, `_BIN_CASES`, `_NV_ERRORS` and
  the null-value run cases vs mf6).

## Discretization and connectivity (host)

- **input/transport.jl** (T9.1; EXPORT_ARRAY_ASCII T9.3): GWT6 loader: `_load_gwt` and one `_load_*` per package,
  `_load_transport_exchange`, `_check_flow_transport` (solutions, model types),
  `_check_flow_exchanges` (gwt.f90, exg-gwtgwt.f90 checks); T9.11: checks shared with builder_transport.jl
  (`_check_dispersivities`, `_check_sorption_decay`, `_check_ist_mst`, `_check_same_solution`, `_check_transport_exchange`). Tests: transport_input (libmf6 memory via validation/libmf6_transport.jl, mf6's
  messages, the phase 9 inventory).
- **discretization/connectivity.jl**: MF6 CSR connectivity layout (PLAN.md 3.3).
  `Connectivity` (ia/ja/jas/isym/ihc, cl1/cl2/hwva/anglex, top/bot/area/xc/yc, reduced
  numbering; T6.4: `grid` = `:dis`/`:disv`/`:disu`, xc/yc empty for DISU without vertices),
  `build_connectivity`, `reduced_numbering`, `fill_isym!`, `fill_jas!`,
  `iajausr`, `getjaindex`, `connection_lengths`. Tests: connectivity.
- **discretization/dis.jl**: DIS → `Connectivity` (Dis.f90): `build_connectivity(::DisSpec)`
  with IDOMAIN 0 / pass-through cells, `check_dis_grid`. Tests: connectivity (parity vs
  libmf6 and `.grb`).
  T7.2: the geometry of a connection through `_PlaneGeometry` (MF6's, bit for bit) or
  `_SphereGeometry` (`DisSpec.spherical`: per row the sphere's areas, face widths, distances;
  the values an MF6 DISU grid of the same cells gets, which Disu.f90/Connections.f90
  `disuconnections` use as read), `_cell_area`, `_right_face`, `_front_face`,
  `_dis_connectivity`; `_spherical_edges` (row-edge latitudes and the `ArgumentError`
  checks, from `check_dis_grid`). Tests: spherical.
- **discretization/disv.jl** (T6.4): DISV → `Connectivity` (Disv.f90 `grid_finalize`,
  `connect`, `define_cellverts`; Connections.f90 `disvconnections`/`vertexconnect`;
  DisvGeom.f90 `cprops`, `shared_edge`, `anglex`): `build_connectivity(::DisvSpec)`,
  `check_disv_grid` (MF6 messages; returns the cell2d areas), `disv_anglex`;
  `_cell_vertex_csr` (closed vertex lists, the GRB IAVERT/JAVERT). Tests: disv_disu,
  connectivity (libmf6 oracle, `.grb`), npf (CONDSAT oracle).
- **discretization/disu.jl** (T6.4): DISU → `Connectivity` (Disu.f90 `disu_ck`,
  `grid_finalize`, `disu_face_normal`; Connections.f90 `disuconnections`, `con_finalize`):
  `build_connectivity(::DisuSpec)` (reduced grids: rows sorted, input arrays compressed),
  `check_disu_grid`, `disu_angldegx_errors` (MF6's `nangldegxerr` and warnings), `DNODATA`.
  Tests: disv_disu, connectivity, npf.

## In-memory models and the MF6 writer (host, T3.2)

- **builder.jl**: `SimulationSpec` from Julia arrays (grid arrays `(ncol, nrow[, nlay])`
  as ModflowCoupling, or scalar / per layer / by user node; boundary records as cell lists
  + value matrices `(nrecords, ncolumns)`), validated with `ArgumentError`s. `build_dis`,
  `build_npf`, `build_ic`, `build_sto`, `oc_record`, `build_oc`, `build_boundary` (list
  packages), `build_array_boundary` (RCHA/EVTA), `build_model` (package entries, default
  names and files `<model>.<ext>`, MF6 package order), `build_tdis`, `build_ims` (`given`
  = keywords passed), `build_simulation`; structural equality `spec_difference` /
  `spec_identical` (types, shapes, order, Float64 bits; `ignore` fields). Tests: builder.
  T7.2: `build_dis(...; spherical)` (a `SphericalGeometry`, DELR/DELC in degrees). Tests:
  spherical.
  T9.14: `build_buy` (`buy` of `build_model`). T6.9: `build_exchange` (GWF6-GWF6 `ExchangeSpec` from cell lists, aux by name),
  `build_simulation(...; exchanges)`.
- **builder_transport.jl** (T9.11): `build_transport_model`, `build_mst`, `build_ist`, `build_adv`, `build_dsp`, `build_ssm`, `build_spc` (list, or arrays with `dis`),
  `build_fmi`, `build_exchange(flow, trans)` and `build_exchange(t1, t2, flow_exchange)`; `_check_transport` (the checks between the models, called by `build_simulation`).
  In builder.jl: `build_boundary` with `:CNC` and `:SRC`, `build_simulation(...; transport_ims)`. Tests: builder.
- **mf6_writer.jl**: `write_simulation(dir, spec)`: MF6 input files of a spec (DIS grids,
  NPF, IC, STO, OC, `BOUNDARY_KINDS` lists and arrays, TDIS, IMS; generalised from
  ModflowCoupling's `mf6_writer.jl`), round trip `load_simulation` → identical spec.
  Tests: builder (round trip; mf6 runs the written model, needs `reference/`). T6.9: DISV
  and DISU (`_write_dis` methods, VERTICES/CELL2D, CONNECTIONDATA), OBS6 (`_write_obs`: model,
  package and exchange observations) and GWF6-GWF6 exchanges (`_write_exchange`, mfsim
  EXCHANGES). T6.11: HFB6 (`_write_hfb`; tests: hfb round trip).
  T6.12: TVK6 and TVS6 files with their TS6 files (`_write_tv`, `_write_tv_files`;
  FILEIN options of NPF and STO). Tests: tv (round trip).
  T6.13: GNC6 files of a model and an exchange (`_write_gnc`). Tests: gnc (round trip).
  T9.11: GWT models and their exchanges (`_write_package` methods, `_write_spc`, `_write_series_files`), EXPORT_ARRAY_ASCII (`_exports`). Tests: builder (round trip, mf6).
  T6.16: the ATS6 file (`_write_ats`, `ATS6 FILEIN` in TDIS). Tests: ats (round trip).
  T6.10: TS6 and TAS6 files (`_write_ts`, `_write_tas`, `_series_of_file`: the series of a
  FILEIN name, matched by the path it was read from), their FILEIN options, and linked
  values written as the series name (list) or `TIMEARRAYSERIES <name>` (arrays).
  T7.2: a spherical DIS grid is an `ArgumentError` (MF6 would read it as a plane grid).

## GWF engine

- **gwf/offsets.jl**: heads as offsets from per-cell references (PLAN.md 3.7 rule 1).
  `reference_heads` (STRT for ICELLTYPE 0 with a clamp fallback for implausible STRT,
  `REFERENCE_FALLBACK_MIN_DISTANCE`; clamp for convertible cells, or T9.15 their bottom, `bottom_reference` in gwf/npf.jl), `reference_differences`, `reference_difference` (device-safe),
  `to_offsets` (Float64 head-like values → offsets, per node or per record). Tests: npf,
  boundaries.
- **gwf/npf.jl**: NPF, confined: saturated conductance per connection (NPF.f90). T6.12:
  `_condsat_connection` (one connection of `calc_condsat`, also used by TVK6). Device-safe
  `logmean`, `condmean`, `staggered_thkfrac`; host `hyeff` / `hy_eff` (anisotropic K),
  `NpfProperties` / `npf_properties`, `check_npf_options`, `calc_condsat`, `NpfSetup` /
  `npf_setup(::GwfSpec)`, device struct `NpfModel{T}` (`NpfModel(backend, T, setup)`, Adapt), `CCOND_*` averaging codes. T6.1:
  THICKSTRT (`NpfProperties.thickstart`, `sat0`, `calc_condsat` with initial saturations), `wetdry`,
  `NpfSetup.hyl`/`hyh`, reference heads clamped also for STO ICONVERT ≠ 0 cells, `NpfModel.cv`
  (`nothing` for confined models: the constant-conductance path; `npf_setup(...; options, conn)`). T6.4: connection
  normals from `anglex` by cos/sin on DISV/DISU (exact axes on DIS), the DISU ANGLDEGX
  checks of `prepcheck`/`npf_ar` (`_check_disu_angldegx`). Tests:
  npf (parity vs libmf6 CONDSAT, also DISV/DISU), disv_disu.
- **gwf/convertible.jl** (T6.1; included after solver/csr.jl): convertible cells and wetting/drying
  (gwf-npf.f90 `cf_default_flow`, `fc_default_flow`, `sgwf_npf_qcalc`, `sgwf_npf_wetdry`,
  `rewet_check`, `npf_ad`; GwfConductanceUtils.f90 `hcond`, `vcond`). Device struct
  `ConvertibleNpf{T}` (offsets `topoff`/`botoff`, `thk`, `sat`, per-connection `hyl`/`hyh`/cl/hwva,
  `ihcx`; options VARIABLECV, DEWATERED, PERCHED), `thksat`, `connection_terms` (row-kernel terms
  of one connection for `condsat` or a `ConvertibleNpf`, PERCHED included; used by every
  assembly/residual/flow kernel), `_cond_arg`, `npf_cf!` (`npf_sat_kernel!`), `WetDry` (state),
  `npf_rewet_kernel!` (Jacobi passes equal to MF6's sequential loop), `npf_rewet_apply_kernel!`,
  `npf_dry_kernel!`, `wetdry_device!` (T6.9: also returns the rewet flags), `npf_ad!`. Tests: convertible, assembly, run.
  T9.15: heads less than 2^20 spacings of MF6's Float64 heads above a cell's bottom are rounded to
  them (`WetDry.spacing`, `bottom_spacing`, `_bottom_height`): in `npf_dry_kernel!` before the drying
  test, and by `round_near_bottom!` at the start of `calc_flows!`.
  `drained_rows!` (`npf_drained_row_kernel!`; Float64 state, DEWATERED and PERCHED; end of
  `formulate!`): the residual of those cells and their neighbours with MF6's rounding. Their diagonal can exceed
  Float32: `colscale` of `solve!` (solver/krylov.jl). Tests: convertible, transport, krylov.
  T6.11: `ConvertibleNpf.hfb` (HYDCHR per connection of the standard-formulation barriers,
  `ihcx` bit 16; empty without HFB6), `_cv_conductance` → `_cv_npf_conductance` then
  `_hfb_conductance` (`hfb_fc`); `_convertible_npf(...; hfb)`, `NpfModel(...; hfb)`. Tests: hfb.
  T6.2 (Newton–Raphson; gwf-npf.f90 `fn_default_flow`, `highest_cell_saturation`,
  `sgwf_npf_thksat`; SmoothingFunctions.f90): `ConvertibleNpf.newton`/`ihighcellsat` (`ihcx`
  bit 8: bottoms differ by ≥ 0.01), `newton_saturation`, `newton_saturation_derivative`
  (`sQuadraticSaturation[Derivative]`, SATOMEGA 1e-6), `_newton_conductance` (upstream
  saturation × condsat; ties at the offsets' rounding level go to the higher-numbered cell),
  `_newton_jacobian`, `connection_terms(...; jac)` (the Jacobian term of the upstream cell in
  `a`/`dd`/`sb`; `q` unchanged); DEWATERED guard: a saturation below `sqrt(floatmin(T))` is 0
  (`_min_saturation`; T6.1 follow-up, eps(T) until T9.15). Tests: newton (FD Jacobian), convertible, assembly (libmf6 oracle), run.
- **gwf/buy.jl** (T9.14; gwf-buy.f90): BUY6. `BuyNpf` / `BuyNpfModel`: what the row kernels take in place of the `NpfModel` (`_flow_npf(m)`): `connection_terms` and `connection_flow` with the density terms
  (`calchhterms`; both formulations; `_buy_conductance`, `_barrier_terms` with HFB6), `_CV_BUYHI` (bit in `cv.ihcx`: the lower-numbered cell is the second one of the connection, `_interface_second`); `BuyRecord`, `BuyDrain`: the record
  kinds of GHB6, RIV6 and DRN6 (`buy_cf_ghb`, `_riv`, `_drn`); `BuyState` (`GwfModel.buy`), `buy_state`, `buy_density!` (`buy_calcdens`, from `start_timestep!`), `link_density!` (the concentrations, from stepping.jl), `buy_elevations!`,
  `buy_records!` (densities and elevations of the records), `buy_densities` (output); `free_level`, `check_balance!`, `remove_level!`, `remove_imbalance!` (a closed box in steady state: the level of the heads, from `outer_iteration!`); `_check_exchange_buy`.
  `_density_asymmetric`: BiCGSTAB in place of CG. Reference heads: `density_head_range` (gwf/offsets.jl). Tests: buy (against mf6 and libmf6), transport (`DENSITY_CASES`), kernel_hygiene, sweep seeds from 1001.
- **gwf/hfb.jl** (T6.11; included after gwf/convertible.jl): HFB6 (gwf-hfb.f90 `source_data`,
  `check_data`, `hfb_rp`, `condsat_reset`, `condsat_modify`, `hfb_fc`). `HfbBarriers` /
  `hfb_barriers` (a block's barriers on the grid: reduced nodes, `jas`, static or dynamic;
  MF6's warning and errors), `hfb_condsat` (`condsat_modify`, host Float64), `HfbState`
  (`GwfModel.hfb`; `hfb_state(spec)`), `hfb_rp!` (at a period
  with a block: one `hfb_scatter_kernel!` writes `condsat`, `cv.condsat`, `cv.ihcx` bit 16
  and `cv.hfb` of the old and new barriers; returns whether `condsat` changed). Tests: hfb
  (input, device conductances, run parity vs mf6), kernel_hygiene.
  T6.14: `HfbState.xt3d`, `xjs`, `xchr` (with XT3D `hfb_rp!` only resolves the barriers;
  the model applies them with `xvar_hfb!`, src/gwf/xt3d_var.jl).
- **gwf/xt3d.jl** (T6.5; included after gwf/convertible.jl): XT3D for confined models
  (Xt3dAlgorithm.f90 `qconds`, `abhats`, `getrot`, `tranvc`, `abwts`; Xt3dInterface.f90
  `xt3d_load`, `xt3d_areas`, `xt3d_ac`, `xt3d_fcpc`/`xt3d_fc`, `xt3d_rhs`, `xt3d_flowja`;
  `connection_vector` of Dis/Disv/Disu.f90). T6.14: convertible cells, NEWTON, HFB6 and
  TVK6 with XT3D run on src/gwf/xt3d_var.jl; `check_xt3d` rejects only convertible cells
  with ANGLE2 (T7.2: and spherical DIS grids; also XT3D on an exchange of such a model,
  gwf/exchange.jl). `check_xt3d` (DISU without vertices/ANGLDEGX:
  MF6's errors; convertible cells or NEWTON: unsupported), host `Xt3dSetup` / `xt3d_setup`
  (Float64 coefficients as flux terms `c·(h_a − h_b)` per symmetric connection, the
  extended stencil `_xt3d_structure` with neighbours of neighbours, the constant XT3D matrix
  and `sb = −Σ a·Δr`), device `Xt3dNpf{T}` (Adapt), `CsrStructure(backend, ::Xt3dSetup)`,
  `_xt3d_flux` (compensated face flow), `xt3d_formulate_system!` (`xt3d_formulate_kernel!`:
  packages, storage, matrix row, flux-form residual; RHS option: matrix of the primary terms),
  `xt3d_flowja!` (`xt3d_flowja_kernel!`). Tests: xt3d (K-orthogonal reduction, libmf6 oracle,
  universal residual, RHS and test/models/xt3d run parity), run.
  T6.6: `xt3d_assemble` (the structure, matrix and `sb` from flux terms per connection;
  `xt3d_setup` ends with it, and the XT3D of a multi-model solution uses it).
  T6.13: `xt3d_assemble(...; structure = :terms)` with `_terms_structure` (the connectivity
  plus the entries the flux terms need, GNC's `gnc_ac`; default `:xt3d` unchanged).
- **gwf/gnc.jl** (T6.13; included after gwf/xt3d.jl): GNC6 (GhostNode.f90 `gnc_ac`,
  `gnc_mc`, `gnc_fmsav`, `gnc_fc` implicit/explicit, `gnc_cq`/`deltaQgnc`). GNC as flux terms
  `c·(h_n − h_j)`, `c = α_j·condsat(n, m)`, appended to the conductance term of connection
  n–m and run on the XT3D kernels (`GwfModel.xt3d`): `check_gnc` (XT3D with GNC: MF6's
  error; T6.14: NEWTON, ICELLTYPE ≠ 0, HFB6, TVK6 run on src/gwf/xt3d_var.jl), `_gnc_reduced`,
  `_conductance_terms`, `_flatten_terms`, `gnc_terms!` (MF6's "GHOST NODE ERROR" for
  unconnected cells), `gnc_setup` (implicit: `structure = :terms`; EXPLICIT: the XT3D RHS
  option). Tests: gnc (input, structure vs libmf6, run parity vs mf6).
- **gwf/xt3d_var.jl** (T6.14; included after gwf/gnc.jl): XT3D and GNC6 with head-dependent
  coefficients (Xt3dInterface.f90 `xt3d_fc` with saturations and Newton areas, `xt3d_areas`,
  `xt3d_fn`, `xt3d_fhfb`, `xt3d_flowjahfb`, `xt3d_load` with inactive neighbours;
  Xt3dAlgorithm.f90 `qconds` weighting; gwf-hfb.f90 `hfb_fc`/`hfb_cq` XT3D branches;
  GhostNode.f90 `gnc_fmsav`, `gnc_fc`, `gnc_fn`, `deltaQgnc`). `xt3d_variable(spec,
  icelltype)` (XT3D or GNC6 with convertible cells, NEWTON, HFB6 or TVK6), host
  `Xt3dVarSetup` (unscaled terms `tc` + side `tside`, per connection `xa0`/`xa1`/`xA`/
  `xhw`/`xflag`/`xhyd`, system structure, term positions `kptr`/`posa`/`posb`/`spos`, node
  offsets, `ibound`), `xt3d_var_setup` (XT3D: fixed term layout, all neighbours),
  `gnc_var_setup` (GNC: weights α, the conductance applied on the device), device
  `Xt3dVarNpf{T}` (Adapt), `CsrStructure(backend, ::Xt3dVarSetup)`, `xvar_connection`
  (device: flow and matrix terms of one connection in a row), `xvar_formulate_system!`
  (`xvar_formulate_kernel!`), `xvar_flowja!` (`xvar_flowja_kernel!`), host updates
  `xvar_recompute!` (connections of given nodes, scatter of changed values,
  `xvar_scatter_kernel!`), `xvar_ibound!` (IBOUND changes), `xvar_hfb!` (barriers).
  T6.20: `Xt3dVarNpf.keep` and `xvar_keephead!` (GNC6: a contributing cell of
  `GwfModel.keephead` has its head, not HDRY, in `gnc_fc`).
  Tests: xt3d_var (factorization vs qconds, forced path on confined models vs T6.5/T6.13,
  libmf6 oracle, run parity of test/models/xt3d_var/variants.jl), kernel_hygiene.
- **gwf/exchange.jl** (T6.6; included after gwf/xt3d.jl): multi-model solutions and GWF-GWF
  exchanges, host setup in Float64 (NumericalSolution.f90 `sln_df`/`sln_connect`,
  exg-gwfgwf.f90 `validate_exchange`, `calc_cond_sat`, `condcalc`, `gwf_gwf_fc`; the
  interface model of XT3D on an exchange: SpatialModelConnection.f90, GridConnection.f90,
  GwfGwfConnection.f90). The models of the solution become one merged model: `ModelPart`
  (spec, own conn and NpfSetup, node/user offsets, `jamap` model CSR entry → merged entry,
  package range), `ExchangeSetup` (name `GWF-GWF_<id>`, model indices, nodes per model and
  merged, `pos` = merged entry of the flow into the model-1 cell, `condsat`),
  `SolutionSetup` (models, exchanges, merged `conn` (sorted rows, grid `:disu`) and
  `setup`, `exgentry` per CSR entry, `xt3d`, merged `ic` and `sto`); `solution_setup(sim)`
  (checks: confined models only, MF6's exchange errors), `_exchange_condsat`,
  `_merge_properties`, `_merge_sto`, `_solution_xt3d` (flux terms: conductance, each model's
  own XT3D, and `_interface_xt3d!` on `_interface_grid` (global coordinates, nozee false) for
  `_interface_connections`: the exchange connections and, with XT3D in the owner model, the
  connections of its exchange cells), `solution_colors` (per-model red–black made
  consistent across exchanges, else greedy), `ModelView` (one model of the merged model; the
  accessors `_vspec`, `_vconn`, `_vrange`, ... are in gwf/model.jl). Tests: exchange.
  T6.13: `_solution_gnc` (the flux terms of the models' and exchanges' GNC6 on the merged
  model; an exchange record's `cond` is the exchange condsat), `_check_exchange_gnc`
  (MF6's errors of `read_gnc`/GwfGwfConnection.f90); GNC6 with XT3D in a solution, or
  implicit and EXPLICIT packages in one solution: unsupported. Tests: gnc.
  T6.15: `simulation_solutions(sim)` (per IMS solution in solution-group order: group, ims,
  model specs, exchange numbers; an exchange between solutions: unsupported),
  `solution_setup(sim, isol)` and `solution_setup(models, exchanges; ids)` (MF6's exchange
  numbers kept); `_check_solution_convertible` (NEWTON must agree; the NPF options of the
  convertible models, NEWTON UNDER_RELAXATION, SS_CONFINED_ONLY must agree; per exchange
  connection with a convertible cell the exchange's NEWTON/CELL_AVERAGING/VARIABLECV/
  DEWATERED against the models'; XT3D or GNC6 with convertible cells/NEWTON:
  unsupported), `_any_convertible`, `_any_iconvert`, `_exchange_hy_condcalc` (`condcalc`'s K,
  ANGLDEGX in degrees as MF6 passes it), `_exchange_condsat` with the THICKSTRT
  saturations, `_merge_sto` with ICONVERT, SY and SS_CONFINED_ONLY; exchanges with XT3D last
  in `SolutionSetup.exchanges` (`setConnectionsToSolution`). Tests: multimodel.
  T6.19: `simulation_solutions` raises `gwf_gwf_df`'s `MF6InputError` for an exchange
  between solutions; `_uniform_options` (the T6.15 case: one set of options, unchanged
  kernels and data), else `SolutionSetup.mixed`, a `MixedOptions` (`_mixed_options`:
  per merged connection the `ConvertibleNpf.ihcx` option bits of the connection's model or
  exchange, per node NEWTON, SS_CONFINED_ONLY and the REWET parameters, per package
  NEWTON, `anynewton`, `ptc`, `ptcalways`); `_check_solution_convertible` keeps XT3D/GNC6
  with convertible cells or NEWTON and NEWTON models with and without STO6 unsupported.
  Tests: multimodel.
- **gwf/convertible.jl** (T6.15, multi-model solutions): `ConvertibleNpf.ihcx` bit 32 (an
  exchange connection without the exchange's NEWTON in a Newton model: the standard
  conductance, no Jacobian; `_convertible_npf(...; standard)`, `NpfModel(...; standard)`);
  `WetDry` fields `xn1`, `xn2`, `xihc`, `xdr`, `xflag`, `skip` (`WetDry(...; exchange)`),
  `npf_exchange_rewet_kernel!` (exg-gwfgwf.f90 `rewet`: one work item over the exchange
  connections in order, IBOUND 30000), `_exchange_rewet!`, `npf_rewet_kernel!(...; skip)`
  (the exchange entries left out, `_skip_entry`), `npf_rewet_apply_kernel!` (30000 → 1);
  `wetdry_device!` returns the exchange rewet flags too. Tests: multimodel, kernel_hygiene.
- **gwf/convertible.jl** (T6.21): `MixedNpf.keep` (per node, the cells of
  `GwfModel.keephead`; `mixed_keephead!`, from `_sync_keephead!` in stepping.jl only when
  keephead changes) and `_cv_keep`: `connection_terms` gives the exchange Jacobian next to
  such a cell from its kept head (`gwf_gwf_fn`'s stale `x`), not HDRY. Tests: multimodel
  (exchange_keephead).
- **gwf/convertible.jl** (T6.19, per-model options): `ConvertibleNpf.mx` (`MixedNpf`:
  per-node `cnewton`, `ictdry`; `nothing` for one set of options), the `ihcx` bits
  `_CV_VARCV`, `_CV_DEWAT`, `_CV_PERCHED`, cell averaging (`_CV_AVGSHIFT`), `_CV_NEWTON`,
  `_CV_HCS`, `_CV_TIELO`, `_CV_EXCHANGE` and their accessors `_cv_varcv`, ... (scalar option
  without `mx`, resolved at compile time); `connection_terms` with the exchange Jacobian
  next to a dry cell (`gwf_gwf_fn` with HDRY); `npf_sat_kernel!` per-cell NEWTON
  (`_cellflag`, `_cell_newton`); `WetDry.mx` (`MixedWetDry`: per-cell WETFCT, IHDWET,
  IWETIT, host `iwetits`), `_cellval`, `_rewet_now` (the rewet kernels gated per cell).
  gwf/sto.jl: `ConvertibleStorage` `newton`/`iconf_ss` a `Bool` or per node
  (`StoragePackage(...; mixed)`). gwf/model.jl: `_model_mixed`, `_package_newton`,
  `ptc_period` (picard.jl). gwf/xt3d_var.jl: GNC6 with a dry contributing cell, HDRY in the
  formulation (`gnc_fc`), left out of the flow and `gnc_fn`. Tests: multimodel, xt3d_var.
- **gwf/tv.jl** (T6.12; included after gwf/npf.jl): TVK6 and the settings of TVK6/TVS6
  (TvBase.f90 `rp`/`ad`/`sync_node_changes`, gwf-tvk.f90, gwf-npf.f90 `npf_ad` →
  `calc_condsat`). `TvSource` (tracked user nodes, per node and property the value or the
  series name), `tv_rp!` (a period's block; whether to apply now: no TS6), `tv_ts_active`,
  `tv_value` (series over the step), `TvkState` (`GwfModel.tvk`: current K/K22/K33 in an
  `NpfProperties` copy, current condsat/hyl/hyh, Float64), `tvk_state(spec, conn, setup)`
  (HFB6 with TVK6: unsupported), `tvk_sync!` (MF6's errors; `_condsat_connection`
  for the connections of the changed cells; `tvk_scatter_kernel!` writes only the changed
  ones), `tvk_rp!`, `tvk_ad!`. Tests: tv, kernel_hygiene. T6.14: `TvkState.nodes` (the
  cells of the last syncs; the model recomputes their XT3D terms and empties it).
- **gwf/ic.jl**: IC (gwf-ic.f90 `ic_ar`). `initial_heads` (starting heads per reduced
  node as offsets, Float64 host or device copy in `T`). Tests: sto.
- **gwf/sto.jl**: storage (gwf-sto.f90 `sto_rp`/`sto_fc`/`sto_cq`/`sto_bd`,
  GwfStorageUtils.f90 `SsCapacity`/`SsTerms`/`SyTerms`). `storage_capacity`, `check_storage_spec`
  (rejects TVS6), T6.1: `ConvertibleStorage` (ICONVERT, offsets, `rho2`, SS_CONFINED_ONLY),
  `storage_saturation`, `storage_terms`, `StoragePackage.conv`/`sc2`/`strgsy` (STO-SY), `StoragePackage{T}`
  (device `rho = sc/delt`, `strgss`; Adapt), `apply_period!` (steady/transient), `set_timestep!`
  (`rho` from Float64 `delt`), `add_to_system!` (diagonal and `b`), `calc_storage_rates!`
  (STO-SS), `add_storage_flowja!`, `storage_budget` (rin/rout, host Float64). Tests: sto
  (parity: residual test on fhb with constant stresses, mf6 run at test time).
  T6.2 (`fn_default_sto`): `ConvertibleStorage.newton`, `newton_satthk` (thk·S without the
  division), `storage_terms(...; jac)` (Newton: quadratic saturations; with `jac` the SY term
  as `rho2·(thk·sn − thk·snold)` on the right-hand side, without it MF6's `SyTerms`),
  `storage_jacobian` (the diagonal Newton term). Tests: newton, convertible, run.
  T6.12 (TVS6): `StorageChange` (device `rhoold`, `rho2old`, `sdr`), `TvsStorage`
  (`StoragePackage.tvs`: settings, current SS/SY, previous capacities, `active`),
  `storage_terms(..., jac, old)` (`SsTerms`/`SyTerms` with `rho1old`/`rho2old`; confined:
  `−rhoold·hold' + sdr`), `tvs_sync!`, `tvs_rp!`, `tvs_ad!`, `storage_args` (the storage
  tuple of `formulate_system!`, a 4-tuple in a step integrating a change),
  `tv_scatter_kernel!`; `set_timestep!` with TVS (`_tvs_timestep!`: changed cells of `rho`
  scattered, `rhoold` = `rho` but at the changed cells); `check_storage_spec` accepts TVS6;
  `storage_add_kernel!`/`storage_rate_kernel!` take the `StorageChange` (or `nothing`).
  Tests: tv.

## Boundary packages

- **boundaries/framework.jl**: boundary framework (PLAN.md 3.4; BoundaryPackage.f90
  `bnd_rp`/`bnd_fc`/`bnd_cq`). `BoundaryKind{K}`, `BoundaryPackage{K,T}` (device
  `nodelist`, `bound`, `hcof`, `rhs`, `simvals`, node→record map; host copies; Adapt moves the device
  arrays and copies the host period state),
  `bound_columns` / `head_columns` / `mult_column` (per kind), `bound_layout` (per spec:
  list columns, aux variables, constants), `check_records` (`*_ck` hook),
  `check_boundary_spec` (rejects WEL AUTO_FLOW_REDUCE; EVT NSEG / READASARRAYS checks),
  `apply_period!` (period data, MULTIPLIER aux, checks, RCH/EVT highest active cell, head
  columns → offsets), `highest_active`, `boundary_ibound` (CHD → IBOUND
  −1), `formulate!` / `formulate_record`, `add_to_system!`, `calc_simvals!`,
  `boundary_kind`. Tests: boundaries.
  T6.1: `BoundaryPackage.icelltype` (cell-bottom checks of `riv_ck`/`drn_ck`/`ghb_ck`, which
  also check the raw conductance and the multiplier separately: `_check_cond_mult!`), `moved`
  (no period fast path after records were moved), `move_to_highest_active!` (RCH/EVT after
  IBOUND changes, from the cells given), `boundary_ibound(conn, packages, current)` (dry cells
  stay dry, `chd_rp`), `formulate!(...; kind)`. Tests: convertible, run.
  T3.3: `bound_user` (host values as given, before the multiplier) and `set_bound!` (stepping
  API writes: multiplier + offsets as period data, then copy to the device); tests: stepping.
  T4.6 (period-data path): a block with the cells in force keeps nodes and the node→record
  map (`_apply_period!` → `:unchanged` / `:values` / `:structure`); values are read from the
  PERIOD block through `BoundSource` (lazy `(ncol, n)` view, multiplier applied; what
  `check_records(kind, pkg, bound, n)` sees) and staged in one fused pass (Float64
  multiplier and offsets with per-record references `rrec`, one cast) into the pinned
  `staging` buffer, one `copyto!` (Float64 pass-through columns are copied directly);
  `bound_user!` fills `bound_user` on demand; `bound_version` counts value changes;
  `bound_values(pkg, r)` (Float64 `bound`, replaces the `bound_host` field). Tests:
  boundaries (fast path vs full application). T6.2: `newton_record` (the diagonal Newton
  term of a record, `*_fn`; 0 for every kind but `WelAfr` with `newton` and `DrnNewton`).
  T6.3 (time series): a PERIOD block with `TsRef`s or TIMEARRAYSERIES is applied through a
  working copy (`tsblock`, `_ts_working_copy`, `_block_data`) whose linked entries hold the
  series values of the step (`apply_period!(...; window)`); `advance_time_series!(pkg,
  window, r)` re-evaluates them per step and restages `bound` (multiplier and offsets in
  Float64, as period data; after a stepping API write the series replace their columns of
  `bound_user`); `tswindow`. Tests: timeseries, run, assembly, sto.
  T6.6: `BoundaryPackage.uoffset` (keyword `uoffset`: a package of a model of a merged
  model resolves its cells through the solution's user numbering, `_reduced(pkg, nu)`).
  T6.9: `BoundaryPackage.device_written` (set by `device_bound!`, cleared by a full host
  staging) and `tsscatter`; `advance_time_series!` writes only the entries linked to a series
  (`_linked_entries`, `_stage_linked!`, `bound_scatter_kernel!`) and checks the records
  (`check_records`, as `gwf_ad` → `bnd_ck`); `move_to_highest_active!` restages nothing for
  RCH and only the EVT surface of moved records (`bound_shift_kernel!` by the reference
  difference when written on the device). Tests: timeseries, riv_drn_evt.
  T6.10: `BoundaryPackage.nocheck` (NOCHECK, set by `initialize`): `_check_records!` skips
  the `bnd_ck` checks (`_is_bnd_ck`: all but EVT's `check_pxdp`). Tests: riv_drn_evt.
- **boundaries/chd.jl**: CHD (gwf-chd.f90; see `docs/dev/mf6_notes.md`). `apply_chd_heads!`,
  `calc_chd_rate!`. Tests: boundaries (parity vs MF6 CBC).
  T6.6: `calc_chd_rate!(...; exg)` skips the exchange entries (`_is_exchange`).
- **boundaries/wel.jl**, **rch.jl**, **ghb.jl**: WEL, RCH (list and RCHA arrays, cell
  area), GHB formulations (`formulate_record` methods). Tests: boundaries. T6.1: WEL
  AUTO_FLOW_REDUCE (`WelAfr` record kind, `sq_saturation`, `record_kind`; tests: run, model
  test/models/afr), `ghb_ck` (`check_records`). T6.2: `record_kind(pkg, cv; newton)`,
  `WelAfr.newton` and `sq_saturation_derivative` (`wel_fn`); `sq_saturation(..., c1, c2)`.
- **boundaries/riv.jl**, **drn.jl**, **evt.jl** (T2.4): RIV (`riv_cf`, stage/rbot as
  offsets, `riv_ck`), DRN (`drn_cf` with AUXDEPTHNAME drainage depth, device-safe
  `linear_saturation` = `sQuadraticSaturation` with eps 0), EVT/EVTA (`evt_cf`: NSEG
  segments, PETM0 / SURF_RATE_SPECIFIED, `check_pxdp`; `bound` = surface, rate, depth,
  petm0, pxdp…, petm…). Tests: riv_drn_evt (parity: residual and CBC flows on
  test/models/coupling_rde, mf6 run at test time). T6.2: `DrnNewton` (DRN AUXDEPTHNAME in a
  Newton model: cubic scaling `sq_saturation(…, −1, 2)` and the `drn_fn` term; tests: newton,
  run on test/models/newton).

## Assembly and residual

- **solver/csr.jl, Float32** (T9.22; docs/dev/precision.md, last section): `Remainder` (`GwfModel.remainder`, `TransportModel.remainder`, `nothing` in Float64): what rounding left of the
  heads or concentrations (`low`, `lowold`) and the row sums; `FluxMatrix` (the matrix with its row sums, `spmv!`), `remainder_residual!`, `_host_state` / `_set_state!` (output, BMI),
  `_two_sum`, `_less_rounding` (exact product of a flow), `_add_cell_terms`; `_head_difference`; gwf/convertible.jl `_above_bottom` (saturations);
  gwf/offsets.jl `constant_references!` (the constant head as the reference of its cell); transport/model.jl `_add_product`, `_rate_rounding` with `_linear_rate` (a new `node_term` that is linear in the concentration needs
  a method, and `_old_slope` when it depends on the old one); transport/advection.jl `SummedVector` (limiters). Tests: picard, convertible, transport.
- **gwf/npf.jl** `NpfProperties.drystart` (T9.22): THICKSTRT cells whose STRT is not above their bottom start dry. Tests: convertible.
- **solver/csr.jl** (T2.6): MF6-layout assembly and the flux-form residual (PLAN.md 3.3,
  3.7 rule 2; `npf_fc`, `bnd_fc`, `sto_fc`, `sln_ls`). Device structs `CsrStructure`
  (ia/ja/jas/isym, `idiag`, `inode`; Adapt) and `LinearSystem{T}` (`amat`, offset rhs
  `b' = b − A·r`, per-node boundary + storage terms `bdiag`/`brhs`); `reset_terms!`,
  `add_terms!` (boundary or storage package → `bdiag`/`brhs`), `assemble!` (CHD identity
  rows, small-diagonal fix, `symmetric` CG column move), `flux_residual!` (compensated row
  sums; optional `scale`/`bound` outputs for the universal residual test). Tests:
  assembly (parity: universal residual on Tier 0–2 + synthetic models, libmf6 first-solve
  AMAT/RHS oracle via validation/libmf6_first_solve.jl, cancellation test), also used by
  boundaries, sto, riv_drn_evt through `flux_residual` in test/residual.jl. Also `spmv!`
  (`y = A·x`, T2.7; tests: krylov). T4.5: `formulate_system!` (`formulate_kernel!`:
  boundary/storage terms, assembly and residual in one pass, bitwise as the separate
  kernels; `offdiag = false` skips the off-diagonal writes), `CsrStructure.irow` (row of
  each entry, for entry-parallel kernels); tests: picard, run, stepping.
  T4.7: `LinearSystem.diag` (contiguous copy of the diagonal, written by `assemble!` and
  `formulate_system!`); `formulate_system!` keywords `terms = false` (no `rhs`/`bdiag`/`brhs`
  writes, the solver path) and package tuples `(kind, bound, area, hcof, rhs, nodeptr,
  noderec)` whose records are formulated in the row kernel (`_package_terms`); tests:
  assembly. T6.2: `formulate_system!(...; jac)` (Newton terms of NPF, storage and packages
  on the diagonal/off-diagonals and the right-hand side; `bdiag`/`brhs` and the residual
  without them).

## Linear solvers

- **solver/krylov.jl** (T2.7): correction solve `A·δ = res` with zero initial guess
  (PLAN.md 3.7 rules 3–4; ImsLinearBase.f90 `ims_base_cg`, `ims_base_bcgs`,
  `ims_base_scale`, `ims_base_testcnvg`, `ims_base_epfact`). `KrylovSettings` (host; from
  an `ImsSpec`: LINEAR_ACCELERATION, INNER_*, rclose options, NUMBER_ORTHOGONALIZATIONS,
  SCALING_METHOD, `preconditioner`; ILU0/MILU0/ILUT → `preconditioner`, `:auto` = `:mc_ilu0` by default since T4.4; the replacement is logged once per session, at info level when ILUT/MILU come from COMPLEXITY only, T5.2), `ims_preconditioner`
  (`resolve_ipc`; T5.4: once-per-session messages keyed by message, `_log_id`, not by call site), `ims_testcnvg`, `ims_epfact`, `KrylovSolver{Ts,Tp,Ta}` (device
  workspace; `colscale`: rows and columns beyond Float32, BiCGSTAB and since T9.16 CG), `solve!(δ, solver, amat, res; kstp, tol)` (`tol`, T9.17: residual tolerances per row, `_beyond`; Float32: BiCGSTAB restarts from its best iterate, `BCGS_GUARD`, `_bcgs_restart_true`, `KrylovSolver.saved`; T9.25: for Float64 the iterate that first met the closures) → `KrylovResult` (converged,
  iterations, status, dvmax, rmax, l2norm0, l2norm). Device reductions: `Reducer`,
  `accumulation_type`, `device_dot`, `device_maxabs`, `device_argmaxabs` (T3.1; fused
  map-reduce kernels `mapreduce_kernel!` / `finalize_reduction_kernel!`, `map_kernel!`;
  T4.5: `_reduce_async!` / `_reduce_stage1!` / `_finalize_async!` / `_reduced` (launch
  without waiting, read after one synchronisation) and `post` maps of the finalisation
  (`_SetRho`, `_AlphaPost`, `_OmegaPost`: rho, alpha, omega kept on the device in `sa`/`ss`),
  so CG and BiCGSTAB synchronise once per iteration (`KrylovSolver` fields `reducer2`,
  `reducer3`, `sa`, `ss`).
  T4.7: `solve!(...; diag, offdiag_id)` (setup from the contiguous diagonal; incremental
  preconditioner setup while `offdiag_id` is unchanged, `_precond_setup!` hook);
  single-pass reductions `mapreduce_last_kernel!` / `_reduce_last!` (the last work group
  finalises, atomic counter `Reducer.count`); `_NoScale` / `_op_factors` (SCALING_METHOD
  NONE: operator rows without reading `rowfac`/`colfac`); CG: direction fused into the
  SpMV (`_dir_apply_dot`, direction vectors `p`/`phat`), device convergence test
  `_CgStopPost` (`sa[4]`) so MC-ILU0 skips the last application.
  `_ArgMaxAbsOp` as the first op also returns the first index of the largest magnitude,
  `_mapreduce_loc!`; results land in host-mapped memory where `host_mapped_zeros` allows).
  Adapt rules on `KrylovSolver` and `Reducer` (a new one on the target). IMS mapping in
  docs/dev/mf6_notes.md, accuracy and timing in docs/dev/precision.md. Tests: krylov.
  `KrylovSettings` has `preconditioner` and `precond_options`, `KrylovSolver` a `precond`
  field. Non-Jacobi preconditioners run through `precond_apply!` between non-fused kernels
  (`_cg_init_nf`, `_cg_update_nf`, `_bcgs_direction_nf`, `_bcgs_half_nf`; section
  `precond_apply`; CG's `r·z` fused by `_precond_apply_dot!` where the preconditioner
  does); `_precond_record!` / `_precond_retry!` after a solve (a failed solve is repeated
  once after an AMG rebuild); `KrylovSolver(...; colors)` passes a host colouring.
  T6.17: `InnerTrace` (per inner iteration and model: signed largest change and residual
  with their rows, alpha, omega; `_trace_inner!`, two argmax reductions per model) filled by
  `solve!(...; trace)` for IMS CSV_INNER_OUTPUT; `trace = nothing` changes nothing.
  T6.2: in Newton–Raphson solves (`solve!(...; newton = true)`) BiCGSTAB restarts with
  `dhat = r` (`_bcgs_restart`) when `rho` vanishes at the rounding level of the vectors
  (`|rho| <= eps(Ts)·|dhat|·|r|`; ex-gwf-zaidel with the red–black ILU0, nwt-p02a `:single`).
  T9.18: in Float32 at `BCGS_GUARD.breakdown` (1e3) times that, with `|r|` of the scaled rows (`q·q` in slot 4 of
  `_OmegaPost`); `_attainable_rclose` gets the unscaled first residual.
- **solver/precond/precond.jl** (T4.2, T4.3): preconditioner interface. `AbstractPreconditioner`,
  `precond_setup!(P, solver, amat)` (per `solve!`, after scaling), `precond_apply!(z, P, r)`,
  `JacobiPreconditioner` (wraps the solver's `minv`; fused path), `PRECONDITIONERS`
  (`:jacobi`, `:chebyshev`, `:mc_sgs`, `:mc_ilu0`, `:ilu0`, `:amg`), `DEFAULT_PRECONDITIONER` /
  `resolve_preconditioner` (`:auto` → `:mc_ilu0`, T4.4), `build_preconditioner` (the
  constructor; `precond_options` as its keywords), `auto_preconditioner(model)` (T9.18: `:auto` on a grid of chains is
  `:tridiagonal`; T9.20: also for flow models in Float64; called in stepping.jl). Tests: krylov (unit/precond_test.jl), amg.
- **solver/precond/chebyshev.jl** (T4.2): `ChebyshevPreconditioner` (scaled operator copy in
  `Tp`, host interval `bounds`; options `degree`, `ratio`, `lanczos`, `safety`),
  `lanczos_extremes`. Tests: krylov.
- **solver/precond/multicolor.jl** (T4.2): host colouring `greedy_colors`,
  `dis_parity_colors` (red–black), `grid_colors` (used by `PicardSolver`),
  `is_valid_coloring`; `MulticolorPreconditioner` (`:sgs` / `:ilu0`; colour-ordered CSR copy
  in `Tp`, per-colour kernels for the ILU0 factorisation and the sweeps; option `relax`,
  MILU), `ncolors`. Red–black ILU0 (T4.5): entry-parallel copy `_mc_rb_copy`, pivots
  `_mc_rb_factor` through the transpose positions `ctr`, `r·z` fused into the two apply
  kernels (`_precond_apply_dot!`). T4.7: incremental red–black setup (`_precond_setup!`
  method, `_mc_rb_diag`, `_mc_rb_refactor`; fields `dprev`, `flag`, `key`): only rows whose
  diagonal changed and their second-colour neighbours are refactored, bitwise equal to a
  full setup. T9.20: `:ilu0`, natural order: `natural_levels` as the colours, `levels = true`; `level_kernel!` runs many levels in one work
  group (`_level_sweeps`, `_sweep!`); a pivot may change sign, as in MF6. T9.6: with more than two colours or levels the factors are kept while
  `offdiag_id` and the diagonal are the same (`_mc_new_diagonal`). Tests: krylov.
- **solver/precond/tridiagonal.jl** (T9.18): `chain_order(ia, ja)` (host: the cells in chains, or `nothing`),
  `TridiagonalPreconditioner` (parallel cyclic reduction in `Ts`, an exact solve; not in `PRECONDITIONERS`, chosen by
  `:auto`); T9.20: `e`, the size of the terms whose rounding is in a pivot, tells which pivots are rounding (singular blocks between dry
  cells). T9.22: with `FluxMatrix` it eliminates with the row sums. Tests: krylov (unit/precond_test.jl), transport ("A long row of cells against mf6").
- **solver/precond/amg.jl** (T4.3): smoothed-aggregation AMG. `AMGOptions`,
  `AMGPreconditioner` (host Float64 setup: `_strength`, `_aggregate`, `_tentative`,
  `_smoother_matrix`, threaded `_spgemm`, `_build_hierarchy`; device `AMGLevel`s in `Tp`),
  `AMGStats` / `amg_stats(solver)`; device recomputation of prolongators
  (`_update_prolongator!`) and Galerkin products (`galerkin_kernel!`,
  `galerkin_store_kernel!`, accumulated in Float64 where available; exempt in the
  kernel-hygiene test) when the matrix changed (row signatures, `_matrix_change!`);
  Gershgorin bounds for the Chebyshev/Jacobi smoother; V-cycle `_cycle!`, fused finest
  level `_fine_cycle1!`, dense coarsest inverse; T4.5: `_amg_apply!` (function barrier
  for the untyped `fine`), smoother coefficients cached per level (`_level_coefficients`);
  T5.4: a rebuild frees the previous hierarchy (`free_device_arrays!`). Tests: amg (also kernel_hygiene, run:
  ex-gwf-hwell-a).

## Time stepping, outer iterations, flows and budgets (T2.8)

- **timing.jl**: TDIS on the host (tdis.f90 `tdis_set_timestep`/`tdis_set_delt`).
  `TimeStep` (kper, kstp, delt, pertim, totim, endofperiod), `time_steps(tdis)`,
  `time_step_window(steps, i)` (T6.3: `(totimc, totimc + delt)` for the time series). Tests:
  picard, timeseries.
  T6.16: ATS6. `time_steps` throws an `ArgumentError` with ATS. `TdisClock` (mutable: the
  TDIS/ATS counters of tdis.f90/ats.f90, `endofperiod`, `endofsimulation`, `dtstable`),
  `is_adaptive`, `has_next_step`, `current_step`, `step_window`, `peek_step`,
  `tdis_set_counters!`, `sln_dt!` (NumericalSolution.f90 `sln_dt` + `ats_submit_delt`),
  `tdis_set_timestep!` (`ats_set_delt`/`ats_set_endofperiod`; without ATS `tdis_set_delt`,
  bitwise as `time_steps`), `ats_reset_delt!` (`ats_reset_delt` + `tdis_delt_reset`).
  Tests: ats.
- **gwf/model.jl**: one model on a device. `GwfModel{T}` (spec, conn, NpfSetup, CSR,
  NpfModel, LinearSystem, boundary packages, STO, ibound, offset heads `h`/`hold`, `res`,
  `δ`, `flowja`; `offdiag_id` (T4.7, session-unique id of the last off-diagonal write); Adapt, e.g. `adapt(backend, m)`, T3.1), `apply_period!(::GwfModel, kper; window)` (once per period: package period
  data, STO, CHD ibound, rebuilt only when a CHD package has new cells), `advance_time_series!(::GwfModel, window)` (T6.3: every step, in `prepare_time_step`), `start_timestep!` (`rho`, `hold ← h`, CHD heads), `formulate!`
  (T6.1: `npf_cf!` and new off-diagonals every call for convertible models), `wetdry!` (T6.1:
  `sgwf_npf_wetdry` per outer iteration, IBOUND to the host, RCH/EVT moves), field `wd`
  (per-package formulation, then `formulate_system!`; off-diagonals rewritten only when
  `ibound` or `symmetric` changed, field `offdiag`, T4.5), `absolute_heads` (host Float64 `r + h'`; HDRY for dry cells, T6.1). Tests:
  picard, run. T6.2: fields `newton`, `nurbot` (`newton_ur_bottoms`: `npf_nur`'s `ibotnode`
  bottom as an offset, −Inf where it does not apply), `vol` (PTC), `delt`; `wd = nothing` with
  NEWTON (no drying); `formulate!(m; jac = m.newton)`. T6.5: fields `xt3d` (`Xt3dNpf` or
  `nothing`) and `scsr` (the system/solver CSR: `csr`, or the extended XT3D stencil; `sys`,
  the Krylov solver, the colouring and PTC use it; `csr` stays the connectivity for flows);
  `formulate!` calls `xt3d_formulate_system!` for XT3D models.
  T6.6: fields `solution` (`SolutionSetup` or `nothing`) and `exgentry` (device Bool per CSR
  entry), `GwfModel(backend, T, sol::SolutionSetup, nper)` (the merged model: packages with
  `uoffset`, merged storage and starting heads), `model_views`, the view accessors
  (`_vspec`, `_vconn`, `_vrange`, `_voffset`, `_vpackages`, `_vmodel`, `_vsetup`, `_vname`;
  a `GwfModel` is its own view), `absolute_heads(::ModelView)`.
  T6.9: field `conversions` (the `(kiter, wet, dry)` cell conversions of `wetdry!` in the
  current step, cleared by `start_timestep!`).
  T6.15: the merged model with convertible cells, REWET and NEWTON (`GwfModel(backend, T,
  sol::SolutionSetup, nper)`: options of the convertible models, the exchange connections
  for the standard conductance and the exchange rewetting, NEWTON UNDER_RELAXATION bottoms
  of each model's grid, initial `wetdry!`); field `exgrewet` (`(kiter, connection, side)`
  of the cells rewetted across an exchange, for the listing); `absolute_heads(::ModelView)`
  with HDRY.
  T6.11: field `hfb` (`HfbState` or `nothing`); `apply_period!` calls `hfb_rp!` and marks the
  off-diagonals stale when a saturated conductance changed.
  T6.12: field `tvk` (`TvkState` or `nothing`); `apply_period!` (`tvk_rp!`, `tvs_rp!`) and
  `advance_time_series!` (`tvk_ad!`, `tvs_ad!`) apply TVK6/TVS6 and mark the off-diagonals
  stale when a conductance changed; `formulate!` takes `storage_args`.
  T6.14: field `xvar` (`Xt3dVarSetup` or `nothing`; then `xt3d` is an `Xt3dVarNpf`),
  `GwfModel(...; variable)` (tests: force the path), `formulate!` calls
  `xvar_formulate_system!` (with `jac`, off-diagonals every time), `wetdry!` and
  `apply_period!` call `_xvar_ibound!`, TVK6 `_xvar_tvk!`, HFB6 `xvar_hfb!`;
  `_current_properties`. budget.jl `calc_flows!`: `xvar_flowja!`.
  T9.3: `abstract type NumericalModel` (`GwfModel`, `TransportModel`): what a `Simulation` steps.
- **solver/underrelax.jl**: `sln_underrelax`. `UnderRelaxation` (SIMPLE, COOLEY host
  scalars, DBD device state), `underrelax!` (`relax_update_kernel!`,
  `dbd_update_kernel!`); Adapt. Tests: picard (vs a host port), run (variants vs MF6). T9.16:
  `full`: where the relaxed change rounds to nothing in Float32, the whole correction.
- **solver/backtracking.jl** (T6.2a): `sln_backtracking`. `BacktrackRecord` (kiter, flag,
  count, resin, resout: MF6's "Backtracking" row), `backtrack!` (the reduction loop on a
  `reformulate` callback; reusable for Newton, T6.2), `residual_l2norm` (`sln_l2norm`,
  Float64 accumulation), `backtrack_update!` (`backtrack_update_kernel!`,
  `apply_backtracking`), `save_hprev!` (`save_hprev_kernel!`: `xtemp` with HDRY for dry
  cells). Tests: picard (unit and vs mf6), run (coupling_rde COMPLEX).
- **solver/newton.jl** (T6.2): outer-iteration parts of Newton–Raphson. `PtcState`
  (`ptcdel`, `l2norm0`, kept across steps), `ptc_allowed` (IMS NO_PTC), `apply_ptc!`
  (`sln_calc_ptc`/`gwf_ptc`/`sln_ls`: one reduction of max |res|/V and the L2 norm, then
  `−1/ptcdel` on the active diagonal; T6.20: `_ptc_first_zero`, the zero-residual fallback
  of the first NEWTON model of a multi-model solution, one more reduction when needed), `newton_ur!` (`npf_nur` + `sln_nur_has_converged` in one
  reduction). Tests: newton, run.
- **solver/picard.jl**: outer loop (`sln_ca`/`solve`; PLAN.md 3.7 rule 3). `PicardSettings`
  (from `ImsSpec`, `closures` overrides, Float32 floors `FLOAT32_CLOSURES`),
  `PicardSolver` (KrylovSolver, UnderRelaxation, Reducer, `hprev` for backtracking; Adapt), `solve_timestep!` →
  `OuterResult` (converged, outer and inner iterations, hncg and its node `lrch` from one
  argmax reduction, the dvclose/rclose used, `backtracking` records, `backtrack_count`;
  T6.2a: `_backtracking!` after the formulation when BACKTRACKING_NUMBER > 0); `OuterState` + `outer_iteration!` (one outer
  iteration, T3.3; `solve_timestep!` loops over it; T9.22: in Float32 `_rounded_correction_term` (a
  converged step needs another iteration when rounding the correction leaves more than INNER_RCLOSE) and
  `_above_tolerance_term` (converged when the residual before the solve was only rounding);
  T6.1: `wetdry!` before each formulation; T6.5: with XT3D the rclose scale of a row
  is the sum of the face terms' magnitudes; the Krylov solver and its colouring use `m.scsr`).
  T9.20, T9.25: `takeover(model, first, kind)`: which preconditioners may take over in a time step with `:auto` (the whole path: precision.md, "The decision path of `:auto`"); `LAST_SOLVE`, `_ends_early` (T9.22: with loose closures the last solve of a step goes further; `OuterState.step0` / `.strict`); `with_preconditioner(ps, kind)` (shares the vectors), `_solver!`,
  `timestep_start` / `restart_timestep!` (also in transport/model.jl), `OuterResult.preconditioner` / `.failed`; used by `_repeat_step!` (stepping.jl).
  T9.21: `KrylovSettings.goal::InnerGoal` (precond/precond.jl: `REPLACED_ILU0_GOAL`, `inner_goal`; tested by `_goal_testcnvg` in krylov.jl, status `:accepted`),
  how far inner solves go on after the closures; `_inner_solve!`, `_switching_solve!`, another preconditioner takes over within a solve (`:auto` only; `AUTO_ITERATIONS`, `AUTO_AMG_OPTIONS`, `OuterState.others` / `.solvers`,
  `OuterResult.switched` / `.first_preconditioner`), kept for the stress period by `finalize_solve`. Tests: krylov, transport ("A vertical cross section").
  T9.23, T9.22: `LIMITER_CYCLE` (transport and NEWTON flow in Float32: OUTER_DVCLOSE of a cycle; `OuterState.smallest` / `.since`), `OuterResult.unsolved` (outer iterations whose inner solve did not
  meet the closures), `_limits_flux(model)`, `_lags(model)`; in stepping.jl `AmgStart`, `_start_period!`, `_record_start!` (periods that start with `:amg`) and `_nonlinear_failure`
  (the hint of the error); `JacobiStart`, `JACOBI_ITERATIONS`, `_jacobi_solve!`: solves of XT3D transport that start with Jacobi. Tests: transport ("Inner solves that start with Jacobi", "The preconditioner at the start of a stress period", "Time steps that do not converge, CONTINUE").
  T9.9: `SENSITIVE_CLOSURE`, `_closure_scale(model)`: smaller floors of the closures in Float32 for a transport model with an immobile domain whose Freundlich coefficient is negative.
  T6.2: Newton formulation (`jac`; with backtracking first the formulation without the
  Newton terms), PTC in steady-state Newton periods, NEWTON UNDER_RELAXATION after the
  update, `PicardSolver.ptc`.
  Tests: picard, run, stepping.
  T6.6: the colouring of a merged model is `solution_colors`.
  T6.17: `OuterState(ps; trace)`, field `trace` (an `InnerTrace` or `nothing`), passed to `solve!`.
  T9.3: works on a `NumericalModel` through accessors (`_matrix_csr`, `_matrix_colors`, `_dependent`,
  `_ibound`, `_newton`, `_wets`, `_scale_changes`, `_dxmax_function`, `ptc_period`);
  `PicardSettings(...; relative)`: closure floors relative to the largest concentration.
  T9.4: `PicardSettings(...; scaled)`, `dependent_scale` (DEPENDENT_VARIABLE_SCALING: the closures times the
  scale, `hncg` and the CSV values divided by it, `OuterState.dscale`); `solution_scaled` (gwf/exchange.jl).
  T9.16, T9.17 (Float32): a residual tolerance per row (`FLOAT32_CLOSURES.inner_rclose_factor`, `_row_tolerance`, passed to
  `solve!` as `tol`; INNER_RCLOSE has a floor only for transport in Float64).
- **budget.jl**: `gwf_cq`/`gwf_bd`. `npf_flowja!` (one work item per entry, T4.5; T6.1 `connection_terms`, STO-SY term), `calc_flows!` (NPF, STO, packages with
  `bnd_cf` + `simvals`, CHD `calc_chd_rate!`, `csr_diagsum`), `BudgetTerm`, `ModelBudget`
  (`total_rate_in`/`_out`, `total_cum_in`/`_out`, `percent_discrepancy`,
  `cum_percent_discrepancy`), `BudgetAccumulator` (Adapt), `model_budget!` (device reductions,
  host cumulative volumes), `budget_text` (CBC text per package). Tests: picard, run.
  T9.9: `ModelBudget.immobile` (the budgets of the IST6 packages).
  T6.6: `ModelBudget.model` (the model's name); `calc_flows!` passes `exgentry` to the CHD
  rate.
  T6.15 (solution.jl): `_view_uses_sy` (a model's `iusesy`): STO-SY in a view's budget
  accumulator, budget and budget file.

## MF6 output files (host)

- **output/binary.jl**: shared binary I/O helpers (little-endian stream files).
  `MF6BinaryFileError`, `pad_text`, `OUTPUT_TEXT_BYTES`. Tests: output.
- **output/grb.jl**: binary grid files. `BinaryGridFile`, `GrbVariable`, `read_grb`,
  `write_grb`. Tests: output, input_arrays, connectivity. T6.9: `grb_file(dis, conn,
  icelltype)` (Dis/Disv/Disu.f90 `write_grb`, version 1; ICELLTYPE after `preprocess_input`,
  `_mf6_icelltype` in gwf/npf.jl; `_fortran_g` for the scalar definitions), written by
  `ModelOutput` (tests: run, byte-identical to MF6's for every reference run; disv_disu).
- **output/layout.jl**: how arrays split into records. `OutputLayout`, `nodesuser`,
  `budget_dims`. Tests: output.
- **output/hds.jl**: head files. `HeadFile` / `open_head_file`, `HeadStep`, `head_kstpkper`,
  `head_times`, `find_head_step`, `read_head`, `head_output_values`, `write_head_record`,
  `write_head_file`, `HNOFLO`, `HDRY`. Tests: output.
- **output/cbc.jl**: cell-by-cell budget files. `BudgetFile` / `open_budget_file`,
  `BudgetRecord`, `BudgetList`, `budget_texts`, `budget_kstpkper`, `budget_times`,
  `find_budget_records`, `read_budget`, `write_budget_array`, `write_budget_list`,
  `write_budget_file`. Tests: output.
- **output/listing.jl**: listing-file budget tables. `ListingBudget`, `ListingBudgetTerm`,
  `read_listing_budgets`, `listing_rates`, `percent_discrepancy`, `write_listing_budget`
  (`budget_ot` layout, T2.8; T9.18: `_fortran_nonfinite`, NaN and Infinity as Fortran writes them). Tests: output, picard.
- **output/obs.jl** (T6.7): observation values and files (gwf-obs.f90 `gwf_obs_bd`,
  BoundaryPackage.f90 `bnd_rp_obs`/`bnd_bd_obs`, gwf-wel.f90 `wel_bd_obs`, Obs.f90
  `build_headers`/`write_obs_simvals`, ObsUtility.f90 `write_fmtd_obs`/`write_unfmtd_obs`).
  `ObservationOutput` (built by `ModelOutput` when the model has OBS6 input; FLOW-JA-FACE
  connections checked with `getjaindex`), `obs_rp!` (records per package observation, at
  the first step of every period, from `prepare_time_step`), `obs_gather!`
  (`obs_gather_kernel!`: one launch per source array, one device→host copy per step),
  `obs_values`, `write_observations` (from `_write_step`), `obs_format` (Fortran G editing
  as MF6's Intel build: G0 with 16 digits, G20.13 times, DIGITS), `ObservationFile` /
  `read_observations` (CSV and BINARY, ours and MF6's). Tests: obs, run (parity of the
  observation files, `_obs_difference` in test/run_parity.jl).
  T6.6: `ObservationOutput(::ModelView, ...)` (nodes, connections and packages of the
  merged model, `_obs_node`, `_obs_ja`).
  T9.4: for any `NumericalModel` (CONCENTRATION; CNC and SRC packages). Tests: transport.
  T6.9: `ObservationOutput.hostidx`: `_obs_plan!` keeps the plan when a period gives the
  same records and reuses the device index vectors and value buffers of the same length.
  T6.10: `_obs_open_all` (closes the files already opened when one fails; also used by
  `ExchangeObservations`); `ObservationOutput` closes its files when `_obs_plan!` throws.
- **output/oc.jl** (T2.8): output control and run output. `oc_selected` (OC PERIOD
  blocks, ALL/FIRST/LAST/FREQUENCY/STEPS), `ModelOutput` (open HDS/CBC/listing files),
  `write_heads`, `write_budget` (STO-SS, FLOW-JA-FACE, package lists as MF6),
  `write_head_listing` (PRINT HEAD); T6.7: `ModelOutput.obs`. Tests: picard, run.
  T6.9: `write_conversions` (`sgwf_npf_wdmsg`: the `GwfModel.conversions` of the step in the
  listing; tests: run, `_conversion_blocks` vs MF6's listing).
  T6.9: `ModelOutput.grb_path` (the binary grid file written when the output is opened),
  `RunResult.models[k].grb_file`.
  T6.6: `ModelOutput`, `write_heads`, `write_budget(...; exflows)`, `write_head_listing`
  take a `GwfModel` or a `ModelView`; `model_flowja` (a model's FLOW-JA-FACE; the diagonal
  of a constant-head cell without its exchange flows), `_model_values`.
  T6.10: DATA-SAT after DATA-SPDIS (`write_sat`); `ModelOutput` closes what it opened when
  a later step of its construction throws.
  T6.22: `_output_path(simdir, outdir, name; binary, at)` checks the output file as MF6's
  `openfile` (REPLACE): a directory missing in the simulation directory (29), a directory
  (30), not writable (9); it no longer makes a directory MF6 would not find (only under
  `outdir`). Used by the HDS/CBC/listing/GRB, CSV (output/csv.jl) and observation
  (output/obs.jl) files; `_input_name`.
  T6.15: `write_conversions(io, ::ModelView, ...)` (the view's cells of the merged model's
  conversions, and before each block the `CELL ... REWET FROM GWF MODEL ...` lines of
  `exgrewet`), `_write_conversion_block`.
  T9.3: `ModelOutput` for a transport model (concentration file, no GRB); `write_array_exports`
  (EXPORT_ARRAY_ASCII, `SimulationSpec.array_exports`). Tests: transport.
- **output/spdis.jl** (T6.9; included after solution.jl): DATA-SPDIS (gwf-npf.f90
  `calc_spdis`, `sav_spdis`, `set_edge_properties`; GwfConductanceUtils.f90 `thksatnm`;
  exg-gwfgwf.f90 `gwf_gwf_set_flow_to_npf`). `check_spdis` (DISU needs ANGLDEGX and vertices),
  `specific_discharge(m, flowja)` (host Float64, from the model's FLOW-JA-FACE; exchange
  connections as edges), `write_spdis` (from `write_budget`, after FLOW-JA-FACE). Tests: run
  (vs MF6's DATA-SPDIS), disv_disu.
  T6.10: `cell_saturation(m)` (NPF `sat`: `cv.sat` of the last formulation for convertible
  cells, `sat0` otherwise) and `write_sat` (DATA-SAT, `sav_sat`). Tests: convertible (vs mf6).
  T6.10: DATA-SPDIS on the device for a model alone in its solution without convertible
  cells (`_spdis_on_device`): `SpdisDevice` (per-connection weights from
  `_spdis_coefficients!`, shared with the host version; areas; per-node `den`; built at
  the first write and kept in `ModelOutput.spdis`), `spdis_kernel!`, `specific_discharge!`;
  `write_spdis(...; cache)`. Tests: disv_disu (device vs host), run (vs MF6).
  T9.6: `_spdis_as_mf6!`: MF6's rounding in cells where the interpolation is singular, host and device
  (`_spdis_singular!`, `_rounded_normal`). Tests: transport (unit/xt3d_dispersion_test.jl).
  T9.2: `SpdisDevice(m)` for any `GwfModel` or `ModelView`: the kind of every face
  (`_spdis_face`, `_FACE_*`; `_face_area` is the device `thksatnm`), exchange connections as
  edges (`_spdis_edges`, now static; `_spdis_edge_sum`), elevations and references `z`;
  bitwise the host values in Float64. `write_spdis` uses it always in Float64; `:single` models
  with convertible cells or exchanges keep the host arithmetic in the file
  (`_spdis_on_device`). Tests: flow_field (device vs host, vs mf6).
- **flow_field.jl** (T9.2; included after output/csv.jl): the flow field a transport or
  particle model reads (FlowModelInterface.f90, tsp-fmi.f90, PackageBudget.f90, exg-gwfgwt.f90).
  `FlowField` (flowja, sat, head + `r`, dry, spdis, strgss, strgsy, `PackageFlows`,
  updated), `zero_flow_field`, `absolute_heads(ff)`. Producers: `GwfFlows(m; spdis, limit_dry)` (the arrays
  of the model in memory; device copies for a `ModelView`) and `FmiFlows(backend, T, fmi, dis,
  conn; simdir, component, spdis)` (GWFBUDGET, GWFHEAD, GWFGRID; `_reads_next` has the
  time-step rules of `advance_bfr`/`advance_hfr`), both advanced with `update_flow!(p, step,
  last)`. T9.19: `limit_dry` (transport): with NEWTON, the flow below a completely dry cell is 0 when no water enters it or the
  dry cells above it (`dry_cell_flows!`, into a copy; a deliberate difference from mf6). `exchange_flow(x, ie)`: the device flows of a GWF-GWF exchange. Tests: flow_field
  (memory, own files and mf6's files; fmi01-fmi04; mf6's errors).
- **transport/cell_status.jl** (T9.2): what a transport model adds to a `FlowField`
  (tsp-fmi.f90): `CellStatus` and `set_active_status!` (dried and rewetted cells, in passes that
  give MF6's node order), `saturation_old` (`gwfsatold`),
  `flow_imbalance` (FLOW_IMBALANCE_CORRECTION: `fmi_fc`),
  `check_ssm_packages` (SSM6 names against an FMI6 budget file), `DHDRY(T)`. Tests: flow_field
  (vs libmf6 through validation/libmf6_cell_status.jl, vs the GWT budget file).
- **transport/advection.jl** (T9.3; tsp-adv.f90, InterpolationScheme/): `UpstreamScheme`,
  `CentralScheme(wlow)`, `face_weight(scheme, jas, n, m, ii, q)` (weight of cell `m` in the face
  concentration), `central_weights(conn)` (host), `advection_scheme`, `_courant_term` (`adv_dt`).
  T9.7: `TvdScheme`, `UtvdScheme` (`HighOrderScheme`): `high_order_flux(scheme, jas, n, m, ii, q, c)` (the limited part, in the residual and in
  `calc_flows!` only), `second_upstream!` (TVD: when flows or IBOUND change), `set_field!` (UTVD: gradients and local extrema, in every
  formulation and `calc_flows!`). In Float32 `_update_scheme!` (model.jl) makes on the host what Float32 rounds otherwise: the second
  upstream cells for flows from files (`FmiFlows.flowja64`) and `UtvdScheme.gdry` (dry cells). Tests: transport (unit/high_order_test.jl, parity), kernel_hygiene.
- **transport/gradient.jl** (T9.7; SingularValueDecomposition.f90, PseudoInverse.f90, LeastSquaresGradient.f90): host, Float64: `gradient_weights(conn, d)`,
  `scaled_gradient_weights(conn, d)` (Float32, where weights are large), `connection_vectors(conn)`, `dry_gradients!(gdry, conn, d, dry)`, `_pinv!` (bitwise as the Intel build of mf6: do not replace it by LAPACK). Tests: transport.
- **transport/dispersion.jl** (T9.5; gwt-dsp.f90 with XT3D_OFF): `DispersionTensor` (input, and `d`/`dir`: the dispersion ellipse per
  cell; for XT3D too), `dispersion_ellipse!` (`calcdispellipse`), `dispersion_normal` (`hyeff`), `Dispersion` (`coef`: DISPCOEF per
  symmetric connection, geometry), `dispersion_coefficients!(dsp, field, csr)` (`calcdispcoef`, from `start_timestep!` when the flows
  changed). The flux is in `transport_formulate_kernel!` and `transport_flowja_kernel!`. Tests: transport.
  T9.6: `_dispersion_faces(conn)` (kind of face, normal, sills), also for xt3d.jl.
- **transport/xt3d.jl** (T9.6; DSP6 with XT3D: Xt3dInterface.f90 `xt3d_fcpc`, `xt3d_load`, `xt3d_areas`, `xt3d_fc`, `xt3d_flowja`; Xt3dAlgorithm.f90 `qconds`,
  `abhats`, `getrot`, `tranvc`, `abwts`): everything in kernels. `DoubleSingle` (two Float32: the geometry in Float32, `_geometry_type`), `Xt3dGeometry`,
  `Xt3dDispersion` (`tensor`, `coef` per symmetric connection, `cross`: a k × k block per cell with k neighbours, `diag`, `lagged`), `check_xt3d_dispersion` (MF6's errors),
  `_is_straight` (a row: no cross terms, the matrix of the grid), `dispersion_coefficients!(::Xt3dDispersion, field, csr)` (`xt3d_side_kernel!`, `xt3d_weight_kernel!`),
  `dispersion_flux(disp, ...)` (the flux through a connection, for `Dispersion` too), `Xt3dFlux`, `xt3d_matrix_kernel!` (the off-diagonal entries on `m.scsr`, the structure `_xt3d_structure`
  of gwf/xt3d.jl). `lagged` (XT3D_RHS and rows): the matrix has the direct terms only, the residual all. Tests: transport (unit/xt3d_dispersion_test.jl, parity), kernel_hygiene.
- **transport/mst.jl** (T9.8; gwt-mst.f90 decay and sorption, Isotherm/): `LinearIsotherm`, `LangmuirIsotherm`, `FreundlichIsotherm` with
  `sorbed`, `sorbed_derivative`, `sorbed_change`; the cell terms `SorptionTerm`, `DecayTerm`, `SorbedDecayTerm`, `ZeroOrderDecayTerm`,
  `ZeroOrderSorbedDecayTerm`; `zero_order_decay` (`get_zero_order_decay`); `MobileReactions` (`m.reactions`, `nothing` without decay and
  sorption: arrays, the limited rates of the last iteration, budget rates), `_reaction_terms(r, m, iteration)` (0: the budget),
  `_next_iteration!` (limits the zero-order rates once per formulation; `_backtracking!` of a transport model formulates twice as MF6 does),
  `check_isotherm` (where MF6 crashes), `sorbed_concentrations` (SORBATE). Tests: transport (unit/reactions_test.jl, parity), kernel_hygiene.
- **transport/ist.jl** (T9.9; gwt-ist.f90): `ImmobileDomain` (`m.immobile`, one per IST6 package), `effective_kd` (MF6's Kd, not S/c), `immobile_terms` (`get_ddterm`; Float64 keeps the order of its products and the rounding of `get_hcofrhs`), `mobile_fraction` and
  `_mobile_spec` (porosity and bulk density of the mobile domain, `get_volfracm`), `advance_immobile!` (`ist_ad`), `start_immobile!` (`k` and `s` of the exchange, constant during a solve), `ImmobileTerm` (`m.exchange`, the sum over the domains; `node_term`, `ist_fc`),
  `immobile_flows!` (`ist_cq`: new immobile concentrations, budget rates). Its budget is `ModelBudget.immobile`. Tests: transport (unit/immobile_test.jl, parity), kernel_hygiene.
- **transport/model.jl** (T9.3; gwt.f90, gwt-mst.f90, tsp-ssm.f90, tsp-fmi.f90): `TransportModel{T,S}
  <: NumericalModel` (spec, conn, csr, sys, `flow` producer and `field::FlowField`, `status::CellStatus`,
  `scsr` (the matrix: `csr`, or the XT3D structure), scheme, `dsp`, pore volumes, `c`/`cold`, `packages` (CNC, SRC), `srctop` (HIGHEST_SATURATED), `sources::Vector{SsmPackage}`, rates, `eqnsclfac`).
  `apply_period!`, `start_timestep!(m, step, last; retry)` (`gwt_ad`: old concentrations,
  `update_flow!`, `set_active_status!`, CNC), `courant_timestep` (ATS_PERCEL), `formulate!` (matrix
  and flux-form residual in one kernel), `calc_flows!` (`gwt_cq`), `model_budget!` (`gwt_bd`),
  `_budget_terms` (the budget terms in MF6's order), `dependent_values`, `dependent_name`.
  Terms of a cell: `node_term(term, n, c, cold) -> (hcof, rate, size)` with `StorageTerm`,
  `CorrectionTerm`, `SourceTerm` (`source_record`: `ssm_term`), `LoadTerm` (T9.4, SRC), listed in `_node_terms(m, iteration)` in MF6's order (T9.8: with those of mst.jl); a new
  process is a new term there. The accessors of the outer loop (`_matrix_csr`, `_dependent`,
  `_ibound`, `_newton`, `_wets`, ...) are here for a transport model, in solver/picard.jl for GWF.
  T9.10: `part` (`SolutionPart`; `nothing` alone in its solution) and `MatrixRows`, `RowStart`: a model whose vectors and rows are part of a `TransportSolution`.
  Tests: transport (unit and parity), kernel_hygiene.
- **transport/interface.jl** (T9.10; host, Float64; SpatialModelConnection.f90, GridConnection.f90, GridSorting.f90, GwtGwtConnection.f90 `setGridExtent`): the interface models of
  GWT6-GWT6 exchanges: `TransportSide`, `InterfaceGrid`, `interface_grid`, `interface_grids(sides, exchanges)` (the grids in MF6's order and the masks of the models), `interface_xt3d`,
  `check_transport_exchanges` (MF6's errors). Tests: transport (unit/transport_exchange_test.jl).
- **transport/solution.jl** (T9.10): several transport models in one solution: `TransportSolution <: NumericalModel` (`parts`, the merged matrix and vectors), `TransportSetup`, `InterfaceGroup` (the interface
  models with one scheme and kind of dispersion as one grid on the device), `formulate!` (interface rows first, the models go on from their sums), `interface_*_kernel!`, `ExchangeFlows(m)` (the mass flows of the exchanges,
  as in GWF: budgets, observations, tables). Tests: transport (unit/transport_exchange_test.jl, parity), kernel_hygiene.
- **transport/output.jl** (T9.3): the budget file (`write_budget`: FLOW-JA-FACE, STORAGE-AQUEOUS, T9.8 DECAY-AQUEOUS, STORAGE-SORBED,
  DECAY-SORBED, T9.9 IMMOBILE DOMAIN; the SORBATE and CIM files are written with the concentrations),
  SSM lists `SSM_<package>`, FLOW-CORRECTION, CNC) and the listing lines of a transport model. Tests: transport.
- **transport/spc.jl** (T9.4; TspSpc.f90): `SpcInput`, the concentrations of an SPC6 file during a run (host
  values, one device array per flow record): `spc_rp!`, `spc_ad!` (time series), `spc_sync!` (`get_value`),
  `check_spc_flow` (`check_flow_package`; the loader calls it for flows in memory, `_check_spc_files` for
  FMI6). Tests: transport.
- **boundaries/src.jl** (T9.4; gwt-src.f90): SRC as a kind of the boundary framework; `HighestSaturated`,
  `move_to_highest_saturated!`. Tests: transport.
- **boundaries/cnc.jl** (T9.3; gwt-cnc.f90): CNC as a kind of the boundary framework, on the CHD code
  (`apply_chd_heads!`, `calc_chd_rate!`); `check_records` (negative concentration). Tests: transport.
- **solution.jl** (T6.6; included after output/oc.jl): multi-model solutions at run time
  (exg-gwfgwf.f90 `gwf_gwf_calc_simvals`, `gwf_gwf_bd`, `gwf_gwf_chd_bd`,
  `gwf_gwf_bdsav_model`, `gwf_gwf_rp_obs`, `gwf_gwf_save_simvals`). `ExchangeFlows` /
  `exchange_flows!` (gather of the exchange flows from the merged FLOW-JA-FACE, one copy
  per step), `exchange_simvals`, `BudgetAccumulator(::ModelView)` and
  `model_budget!(acc, v, step, x)` (per model: STO-SS, packages, then FLOW-JA-FACE and
  FLOW-JA-FACE-CHD per exchange in MF6's order, `_exchange_rows`), `write_exchange_budget`
  (the IMETH 6 lists of exchanges with SAVE_FLOWS), `ExchangeObservations` /
  `write_exchange_observations` (exchange OBS6). Tests: exchange, run.
  T6.9: `write_exchange_flow_tables` (PRINT_FLOWS tables in the model listings,
  `gwf_gwf_bdsav_model` / TableModule layout, `_table_real`), from `_write_step`; tests: run
  (`_exchange_tables` vs MF6's listing), exchange (FLOW-JA-FACE-CHD on exchange cells,
  several solutions without `strict`).

- **output/spdis.jl** (T6.15): `_spdis_edges` with the cells' IBOUND, saturations, heads
  and the exchange's NEWTON (`thksatnm`); for an exchange with XT3D (interface model,
  `setNpfEdgeProps`) the centre distance `_interface_distance` instead of CDIST.
- **output/csv.jl** (T6.17; included after output/spdis.jl): CSV output (Budget.f90
  `writecsv`/`write_csv_header`; NumericalSolution.f90 `writeCSVHeader`, the outer CSV row
  of `sln_ca`, `csv_convergence_summary`; gwf-wel.f90 `wel_afr_csv_init`/`wel_afr_csv_write`).
  `CsvOutput` (files, `InnerTrace`, model numbers/rows/user nodes of the views, `itertot`),
  `has_csv_output`, `csv_outer_iteration!` (from `solve`), `csv_time_step!` (from
  `finalize_time_step`: `write_budget_csv`, `write_afr_csv`), `_csv_g0` (MF6's G0),
  `_csv_g15` (`g15.7`). Tests: csv (mf6 at test time on ex-gwf-fhb, test/models/afr,
  ex-gwf-u1gwfgwf-s1).
  T6.15: one `CsvOutput(sim, ims, m, ps, outdir)` per IMS solution (its CSV files and its
  models' budget/AFR CSVs); `has_csv_output` over every solution, `_has_model_csv`.
  T6.16: `_csv_headers`, `csv_retry_headers!` (the outer/inner headers again at each retry
  of step 1 of period 1, `sln_ad`). Tests: ats.
  T9.9: `CsvOutput.immobile` (IST6 BUDGETCSV). T9.11: `csv_start!`, `csv_again!`: a repeated step keeps the rows of its last try.
  T6.23: `ImsSpec.csv_replaced` (earlier CSV_OUTER/INNER_OUTPUT names) created empty.

## Running a simulation

- **run.jl** (T2.8): `run_simulation(simdir or SimulationSpec; backend, precision,
  outdir, closures, write_output, preconditioner, precond_options)` (on the stepping API since T3.3) → `RunResult` (model, precision types, `StepResult`s,
  `ModelBudget`s, final heads, output paths); `ConvergenceError` (T9.16: `hint`, from `_convergence_hint`). One model, one IMS
  solution. Tests: run (parity vs MF6 on Tier 0, ex-gwf-fhb, ts_tas, coupling_rde and IMS
  variants; flopy read-back with MFGPU_FLOPY=1). `_write_step` (step output) copies the
  heads to the host only when OC saves or prints them (T5.2). `run` is a `const` alias
  of `run_simulation` (T8.2). T6.7: `RunResult.obs_files`; `_write_step` writes the
  observations every step. T6.17: `RunResult.csv_files`.
  T6.6: several models: `RunResult.models` (per model `name`, `nodes` (range in `heads`),
  the output files), `heads` and `budgets` of every model; `_listing_header` and
  `_write_step` take a view.
  T6.15: `heads` of every solution's model, one solution after the other (`models[k].nodes`
  shifted); `_failed_result` (the first solution of the step that did not converge).
  T6.16: the loop runs until `_simulation_ended` (with ATS6 MF6's `endofsimulation`);
  `RunResult.retried` (the `StepResult`s of the failed tries).

- **stepping.jl** (T3.3): libmf6/XMI-like stepping (PLAN.md 3.6). `Simulation`,
  `initialize`, `prepare_time_step`, `prepare_solve`, `solve` (one outer iteration),
  `finalize_solve`, `finalize_time_step`, `do_time_step`, `update`, `finalize_simulation`
  (T8.2; `finalize` is a `const` alias),
  `get_current_time` / `get_start_time` / `get_end_time` / `get_time_step`, `StepResult`;
  T5.4: `finalize_simulation(sim; free = true)` frees the device arrays (stage `:freed`; `run_simulation` uses
  `free = false`), `device_bound!` (the device BOUND write window between
  `prepare_time_step` and `prepare_solve`, enforced; `prepare_solve` checks the written
  records on the device: finite, RIV stage ≥ bottom and conductance ≥ 0,
  `device_bound_check_kernel!`);
  addresses `get_var_address`, `var_addresses`, `input_addresses`, `get_value_ptr` (host
  Float64 mirror, absolute; `device = true` for the engine array), `get_value`,
  `set_value` (X, BOUND). Mirror sync rules in the file header.
  T9.11: also `<gwt>/<package>/TSPVAR` / `SMASSRATE` (`_vector_name`) and the concentrations of SPC6 files (`_spc_addresses`, `_spc_variable`).
  BOUND and NODELIST mirrors are versioned (T4.6: copied only when the engine values changed, dirty check by
  memcmp). T5.2: device BOUND writes between `prepare_time_step` and `prepare_solve` (the
  contract ModflowCoupling's device-resident coupling uses; header of the file). Tests: stepping
  (T8.5: "addresses documented" checks that `var_addresses` of a model with every stress
  package matches the address table of `docs/src/coupling/stepping.md`; a new address
  needs a row there).
  T6.17: `Simulation.csv` (`CsvOutput` or `nothing`, in every run); `solve` writes the
  outer/inner CSV rows, `prepare_solve` passes the `InnerTrace` to the `OuterState`.
  T6.9: `Simulation.obsonly` (the `ObservationOutput`s of a run without `write_output`:
  OBS6 files are written in every run, into `outdir`; `RunResult.obs_files` lists them).
  T6.6: several models in one solution: `Simulation` fields `views`, `models` (names),
  `outputs`, `accs`, `exflows`, `exobs`; `initialize` builds the merged model
  (`solution_setup`) when the simulation has several models or exchanges; addresses of every
  model (`_find_view`, `_find_package(s, model, package)`, `_view_variable`: device X, XOLD,
  IBOUND as views, host NODELIST in the model's numbering).
  T6.10: `initialize` sets `BoundaryPackage.nocheck` from the simulation's NOCHECK (the
  device BOUND check then only tests for finite values, `_device_check_kind`), and closes
  every output file it opened when a later step throws (tests: obs, riv_drn_evt).
  T6.15: several IMS solutions: `SolutionRun` (model, solver, outer state, IMS, view range,
  group, exchange flows/observations, CSV), `Simulation` fields `sols`, `viewsol`, `isol`,
  `stepres`, `stepbud` (`model`, `solver`, `outer`, `exflows`, `exobs`, `csv` are solution
  1's / the current one's); `_check_asymmetric` per solution; `prepare_solve(sim, k)` /
  `solve` / `finalize_solve` per solution (`_check_solution(s, isol)`, `_check_current`);
  `do_time_step` → `_solution_group!` (SolutionGroup.f90 `sgp_ca`: MXITER Picard loop, the
  passes before the last undone) → `_sln_ca!` (calls `solve` up to MXITER times); the last call of `solve` repeats a step that failed (T9.20, T9.25, T9.11: `_repeat_step!`, from `SolutionRun.start`, so in every kind of loop, ATS periods and MXITER > 1; `gaveup`: more calls return false) once with `:ilu0`, `_confirmed!` (solves the result further, `CONFIRMED`, `_formulation_state`; `active_solver`, `_start_with!`); addresses per view model (`_variable`,
  `_view_variable`, `_package`, `_sln_index`: `SLN_<k>/MXITER`); `device_writes` holds the
  packages. Tests: multimodel.
  T6.16: ATS6. `Simulation` fields `clock` (`TdisClock` or `nothing`), `retry` (MF6's
  `iFailedStepRetry`), `retried`; `steps` grows by one per `prepare_time_step` with ATS
  (`tdis_set_counters!`, `sln_dt!` per solution, `tdis_set_timestep!`); `do_time_step`
  holds Mf6DoTimestep's retry loop (`_do_groups!`, `ats_reset_delt!`; drops the failed try's
  results, budgets and cumulative volumes, `advance_time_series!` for the shorter step);
  `prepare_solve` with `retry > 0`: `h ← hold` on the device (`gwf_ad`), CSV headers again
  for step 1 of period 1; `_atsfrac`, `_has_next_step`, `_simulation_ended`;
  `get_time_step`/`get_end_time` with ATS (`peek_step`, `totalsimtime`); the steady-state
  ATS warning (gwf.f90 `steady_period_check`). `BMI.update_until` with
  ATS (bmi.jl). `_keep_dried_heads!` (at a retry: `GwfModel.keephead`, the cells dried in
  the failed try that cannot rewet keep their head; `absolute_heads` and the observations
  skip HDRY for them; T6.20: `_sync_keephead!` to the device, `xvar_keephead!`; T6.21:
  also `mixed_keephead!`). The steady-state warning in `prepare_time_step` at the first step
  of a period (`gwf_rp`). Tests: ats.
  T9.3: a solution can be one `TransportModel` (built after the flow models); addresses `X`, `XOLD`,
  `IBOUND` and CNC packages; ATS_PERCEL through `ats_submit_delt!` (timing.jl).
- **bmi.jl** (T3.3, T8.9): BasicModelInterface methods on `Simulation`, all 41 functions
  of the spec. `BMI.initialize(Simulation, config_file)` (no keywords; `_bmi_config`
  reads the TOML configuration file, or takes a directory / mfsim.nam with defaults),
  `update`, `update_until` (step ends only), time, variables (`_bmi_units`: UDUNITS from
  LENGTH_UNITS / TIME_UNITS; `_bmi_var_grid`), getters returning `dest`, grids
  (`_bmi_grid`: 0 scalar, 1 model grid, 2 model nodes as points, 1 + 2i / 2 + 2i package
  records / BOUND as vectors; coordinates with XORIGIN, YORIGIN, ANGROT; unstructured
  faces and edges from the DISV/DISU vertices), `_bmi_unsupported` (the ArgumentError of
  unsupported functions). Tests: bmi (conformance on DIS, DISV, DISU), stepping.
  T6.6: the grids of every model, one model after the other (`_bmi_ngrids`,
  `_bmi_grid_base`, `_bmi_view_grid`).
- **mf6model.jl** (T8.10): `MF6Model`, libmf6's BMI/XMI as ModflowInterface.jl wraps it
  (`ModflowModel`), a handle (`source`, `settings`, `simulation`, `last_error`, `arrays`)
  around a `Simulation`; every call forwards to the stepping API (`_mf6call` keeps the
  error message for `get_last_bmi_error`). `_mf6_ptr`: host mirrors with libmf6 shapes
  (0-dim scalars, length-1 NODEUSER/NODEREDUCED dummies); grid 1 per mf6bmiGrid.f90
  (`_mf6_dis(m, f, grid, T)` = `confirm_grid_type`, failures throw); functions libmf6
  lacks throw (`_mf6_not_libmf6`). Simulation's BMI (bmi.jl) is separate and unchanged.
  Tests: bmi (`test/unit/mf6model_test.jl`: validation/bmi_script.jl on MF6Model and,
  via validation/libmf6_bmi.jl, on libmf6 6.3.0 and 6.8.2).
  T6.6: grid k = model k of the solution (libmf6's model ids).
  T6.15: `get_subcomponent_count` = the number of IMS solutions; `SLN_<k>` addresses scalar.

## Test helpers (`test/`, always loaded)

- **test_groups.jl**: `TEST_GROUPS` (group => files; T6.15: group `multimodel`,
  test/unit/multimodel_test.jl; T6.14: group `xt3d_var`; T6.13: group `gnc`; T6.12: group `tv`; T6.11: group `hfb`; T6.6: group `exchange`,
  test/parity/exchange_test.jl: universal residual and libmf6 oracle of the Tier 7 merged
  models, exchange unit tests, a two-model simulation against mf6). T9.3b: `TEST_TIERS`
  (`MFGPU_TEST_TIER=fast`), group `driver` (test/unit/driver_test.jl: runs runtests.jl on small
  artificial groups, `MFGPU_TEST_GROUPS_FILE`, and checks results, exit codes and tiers).
  **selection.jl** (T9.3b): `selected_tier`, `selected_units` (groups and lists of models of a
  run), `selection_note` ("not the full suite" in the summary). T9.3c: `milestone_run`
  (`MFGPU_TEST_TIER=milestone`), `host_tests_selected`, `omission_notes` (what a run leaves out
  on its own), `milestone_note`, `list_selects`; the lists `HOST_GROUPS`, `PARTLY_HOST_GROUPS` and
  `LARGE_RUN_MODELS` are in test_groups.jl.
  **setup.jl** (T9.3b): the package, backend and helpers, loaded by runtests.jl.
  **parallel.jl** (T6.8):
  `run_parallel_tests`, the `MFGPU_TEST_JOBS=N` driver (work units, `UNIT_SECONDS`,
  `GROUP_SPLITS` by model or part through `MFGPU_TEST_MODELS`, which accepts
  `!a,b` = all but those). **worker.jl** (T9.3a): the worker process, which runs unit after unit
  (`serve_units`; `one_kernel_variant!`, `MFGPU_TEST_FAST_COMPILE`).
- **testutils.jl**: `for_each_precision`, `write_input`, `input_error_of`.
- **input_files.jl**: `REFERENCE_DIR`, `in_scope_examples`, `simulation_input_files`,
  `model_package_files`; `parity_examples` (T6.0: Tier 0–2 plus `EXTRA_PARITY_EXAMPLES`,
  ex-gwf-lgrv-gc/-gr; `MFGPU_TEST_LGRV_GR=0` drops -gr; T6.4: plus the Tier 5 examples),
  used by the assembly and run parity tests; `reference_rundir(name)` (T6.3: the converged
  reference run, tight or tight-relative, e.g. ex-gwf-fhb; T6.1: `relaxed` only for
  `RELAXED_REFERENCE_EXAMPLES`); T6.1: the Tier 3 convertible examples in
  `EXTRA_PARITY_EXAMPLES`; `rad_disu_confined` (T6.4:
  ex-gwf-rad-disu with ICONVERT 0, written from the reference run at test time).
  T6.6: Tier 7 (several models, exchanges) in `parity_examples`.
- **transport_models.jl** (T9.1): `TRANSPORT_SIM`, the input files (name => text) of a small
  GWF6 + GWT6 simulation with every phase 9 package; `write_files(dir, files)`. T9.3:
  `core_transport_files(edits...)` (only what runs), `transport_files` (edits that must match),
  `gwtgwt_files`, `add_transport!` (a GWT model for a flow model on disk), `wetdry_transport`,
  `save_all_flows`. T9.4: `source_transport_files` (SRC6, SPC6, OBS6, DEPENDENT_VARIABLE_SCALING).
- **dispersion_models.jl** (T9.5): `random_transport(dir; seed, grid, flow, scheme, dsp)`, a random GWF + GWT model with DSP6 on
  DIS, DISV or DISU: uneven layers, a rotated grid, excluded and dry cells, flows that change in every step. T9.18:
  T9.8: `random_transport(...; mst)` with `reaction_mst(; seed, sorption, decay, factor, n)`, `age_transport(dir; porosity)`;
  `long_row_transport(dir; n, layers, flow_limits, delr)`, a nearly steady row of cells or cross section.
  T9.9: `random_transport(...; ist)` with `immobile_ist(i; seed, sorption, decay, factor, volfrac, empty, n)`, one text per IST6 package.
  T9.6: `random_transport(...; xt3d, strips)`, `reversed_row_transport(dir)` (a DISU row with ANGLDEGX 180).
- **transport_exchange_models.jl** (T9.10): `random_transport_exchange(dir; seed, layout, grids, flow, exg_scheme, exg_options, model, ...)`: two or three GWF and GWT models (DIS, DISV, DISU) beside, below or in front of each other (`GX_LAYOUTS`) with exchanges.
- **buy_models.jl** (T9.14): `_by_files(; cells, buy, npf, barrier, aux, mxiter, ats, cuts, closed, ...)`: a section with two species and BUY6, as one model or several.
- **transport_runs.jl** (T9.3): the cases of T9.3, T9.4, T9.5, T9.7 (`HIGH_ORDER_CASES`, `HIGH_ORDER_SCHEMES`) T9.8 (`REACTION_CASES`) and T9.9 (`IMMOBILE_CASES`, `_save_immobile!`; `SHORT_CASES`: fewer steps; T9.6 `XT3D_CASES`; `stable_time`: a shorter end time; `_is_adapted`: mf6 run again; T9.10 `EXCHANGE_CASES`; T9.14 `DENSITY_CASES`, `_shorten!`, `_wet_cells`, `density_limits`; `_tighten!`: smaller closures): `transport_cases(; full)` (`_is_milestone`: only with `full`), `transport_limit(case, preset, flow)`,
  `run_transport_case(case, flow, preset)` with `flow` `:fmi` (mf6's flows from files) or `:memory`,
  `mf6_solution_iterations`, `transport_presets`, `observation_file_difference`. Used by the parity test and docs/parity/collect.jl.
- **libmf6_oracle.jl**: libmf6 subprocess oracle. `LIBMF6_ENV`, `libmf6_available`,
  `run_libmf6_script` (validation/libmf6_connectivity.jl, libmf6_first_solve.jl), `libmf6_connectivity`, `write_dis_simulation` (synthetic DIS sims; DISV/DISU since T6.4),
  `_libmf6_first_solve` (T6.5: moved from the assembly test; SLN_1 IA/JA/AMAT/RHS/X0 after the first solve; T6.20: PTCDEL).
- **grids.jl**: `_synthetic_coupling_dis`, `_synthetic_passthrough_dis`, `_rel_close`,
  `_dis`, `_Lcg`/`_next!`; T6.4: `_dis_as_disv`, `_dis_as_disu` (the DISV/DISU description of
  a DIS grid, same user node numbers; T7.2: of a spherical grid, its areas, CL12, HWVA,
  vertices in degrees).
- **run_parity.jl** (T3.4, moved from parity/run_test.jl; T6.7: `_obs_outputs`,
  `_obs_difference` (observation files vs MF6's or the CPU run's), `single_obs_tol`): `_run_parity(name, rundir)`
  (ModflowGPU vs MF6 output in `rundir`: heads, CBC, listing tables, both presets, GPU vs
  CPU; returns the numbers per preset; `single_preconditioner` for `:single`, T6.0; `single_budget_tol` and list records matched by package, T6.4; T6.1: `double_budget_tol`, dry cells compared, `_rounding_bounds` for the `:single` budgets), `_mf6_iterations`, `_head_difference`,
  `_budget_difference`, `_listing_difference`, `RUN_MF6`; T6.5: `_null_space_model` (steady state
with WEL/RCH only: heads compared after removing the mean difference, `_head_difference(...; shift)`,
`_maxdiff`). Used by groups run, synthetic. T6.12: budget and listing comparisons of
  steps without flow (relative to at least 1e-6 of the run's largest total inflow).
  T6.9: `_conversion_blocks` (cell-conversion messages of a listing), `_single_budget_replay`
  (`:single` budget vs a `:double` replay of the `:single` heads through the stepping API;
  `_rounding_bounds` also rounds the top/bottom offsets of convertible storage cells; the
  replay also compares DATA-SPDIS), `_spdis_thin_cells` (Newton cells left out of the
  DATA-SPDIS comparison), `run_parity_options(name).spdis_tol`.
  T6.6: `_run_parity` on several models (each model's files, the exchange observation
  files; periodic exchange lists matched in file order in `_budget_difference`).
  T7.2: `_run_parity(...; engine)` (ModflowGPU runs the `SimulationSpec` `engine`, MF6's
  output of `rundir` is the reference: the spherical DIS model vs MF6's DISU description),
  `_budget_difference(...; dims = false)` (record dimensions not compared).
- **compare.jl** (T9.0): comparisons of phases 9-11: `dependent_difference`,
  `dependent_file_difference`, `budget_totals`, `budget_file_difference`,
  `listing_budget_difference`, `read_tracks`, `track_difference`. Tests: compare
  (unit/compare_test.jl, also validation/reverse_flow_files.jl and closures.toml).
- **residual.jl**: `to_test_device`, `flux_residual` (device `flux_residual!` → (rel, rounding
  bound)), `residual_stats`, `host_flux_residual` (the T2.3 host loop, validates the kernel).
- **models/coupling_rde/**: synthetic coupling-like model (2 × 12 × 15, confined, steady +
  transient) with CHD, WEL, RCHA, RIV, DRN, EVT, EVTA; `generate.jl` writes it
  (riv_drn_evt parity test); test/unit/builder_test.jl builds it in memory.
- **models/wetdry/**, **models/disu_staggered/**, **models/afr/** (T6.1): synthetic models
  run with mf6 at test time (groups assembly, run; disu_staggered also bmi): wetting and drying (2×1×12, VARIABLECV
  DEWATERED, PERCHED, REWET, convertible storage, RCH moving to layer 2), DISU with staggered
  horizontal connections (IHC 2) and convertible cells, WEL AUTO_FLOW_REDUCE (fraction and
  FLOW_REDUCTION_LENGTH with AUTO_FLOW_REDUCE_AUXNAME).
- **models/xt3d/** (T6.5): synthetic XT3D model (3×6×7 DIS, uneven layers, an IDOMAIN 0 cell,
  K/K22/K33 with ANGLE1–3, CHD, WEL, GHB, RCH, steady + transient STO); `generate.jl` writes
  it; run with mf6 at test time (group xt3d; also the kernel-hygiene workload).
- **models/hfb_vhfb/**, **models/hfb_disu/**, **models/hfb_conv/** (T6.11): HFB6 models
  (`generate.jl` in each): MF6 autotests test_gwf_vhfb.py (vertical barriers between
  convertible layers; K 10) and test_gwf_disu_hfb_idomain.py (DISU, IDOMAIN), and a
  convertible DIS model with barriers changing between periods; run with mf6 at test time
  (group hfb; hfb_conv also in the kernel-hygiene workload).
- **models/tv/** (T6.12): `generate.jl` writes the TVK6/TVS6 models: the MF6 autotests
  test_gwf_npf_tvk01..06 (`tvk01`, `tvk02`, `tvk02_disv`, `tvk03`, `tvk04`, `tvk05`,
  `tvk06ts`) and test_gwf_sto_tvs01 (`tvs01`..`tvs05`), and `tv_conv` (convertible DIS, TVK
  with a LINEAR series and K33OVERK, TVS of confined and convertible cells); run with mf6 at
  test time (group tv; tv_conv, tvs01 also in the kernel-hygiene workload).
- **models/gnc/** (T6.13): `generate.jl` writes the GNC6 models: `gnc_disv` (a 2-layer 7 × 7
  grid of 90 m cells, the centre 3 × 3 block refined 3 × 3, DISV, one GNC record per
  coarse–fine connection), `gnc_disu` (the same as DISU) and `gnc_lgr` (parent DIS and child
  DIS models, GNC6 on the GWF6-GWF6 exchange, like ex-gwf-lgrv-lgr); EXPLICIT variants made
  at test time; run with mf6 at test time (group gnc).
- **models/xt3d_var/** (T6.14): `generate.jl` writes `xt3dnr_cont`, `xt3dnr_conv`,
  `xt3dnr_conv_std` (MF6 autotest test_gwf_xt3d_newton_upstream.py) and `xt3d_conv`
  (convertible DIS with drying and rewetting); `variants.jl` (`xt3d_var_cases`,
  `xt3d_var_case`: the T6.14 cases as edits of these and of models/xt3d, gnc/gnc_disv,
  hfb_conv, tv/tv_conv: NEWTON, RHS, DISV, HFB6, TVK6, GNC6 with convertible cells; T6.20:
  `gnc_disv_dry_ats`(`_explicit`), ATS6 with a contributing cell dried in a failed try); run
  with mf6 at test time (group xt3d_var; four cases in the kernel-hygiene workload).
- **models/multimodel/** (T6.15): `generate.jl` writes `ifmod_newton`, `par_newton`,
  `ifmod_rewet`, `ifmod_rewet_h` (MF6 autotests test_gwf_ifmod_newton.py,
  test_par_gwf_newton.py serially with the exchange's NEWTON, test_gwf_ifmod_rewet.py and a
  positive-WETDRY variant: a reference model and a left/right pair in one solution),
  `rewet_exchange` (rewetting across the exchange), `ifmod_mult_exg` (test_gwf_ifmod_mult_exg.py:
  two exchanges between the same models, one with XT3D), `disu_noverts_{no,left,right,all}`
  (test_par_gwf_disu_noverts.py serially), `two_solutions` and `two_solutions_mxiter` (two
  IMS solutions, MXITER 1 and 2); T6.20: `ptc_zero_first`, `ptc_zero_last` (two NEWTON
  models without an exchange, one with a zero residual: the PTC factor per model, also
  against libmf6's SLN_1/PTCDEL); run with mf6 at test time (group multimodel; two in the
  kernel-hygiene workload). run_parity.jl (T6.15): Newton bottoms per model.
- **models/int_reals/** (T6.20): integers written as reals (NROW 3.9, NSTP 2.9, `PERIOD 2.5`,
  cellids such as `3.7`, `1e0`, OBS DIGITS 10.0, observation cellids and boundnames), read
  truncated as mf6 6.8.2 does; run with mf6 at test time (group input_lists).
- **models/ts_tas/** (T6.3, replaces models/fhb_const): synthetic time-series model (1×5×10,
  3 transient periods): TS6 LINEAR/STEPWISE/LINEAREND with SFACS, DNODATA and several series
  per file (CHD heads, WEL rate and AUXMULTNAME multiplier, GHB conductance), TAS6 RCHA
  (LINEAR, zeroed by a later block) and EVTA (STEPWISE); run with mf6 at test time (groups
  assembly, run).

## Random models against MF6 (`validation/sweep/`, T9.24)

How to use it, add an option or a family, and the results on main: `docs/dev/test_suite.md`, "Random models against MF6". Tests: sweep (test/unit/sweep_test.jl).

- **run.jl**: the command line (`run`, `table`, `compare`, `keep`); hands the models out to worker processes (**worker.jl**). Does not load ModflowGPU.
- **draws.jl**: `Draws(family, seed)` with `pick`, `chance`, `between`, `logbetween`, `normal`: random numbers by name, independent of the order.
- **families.jl** (`FAMILIES`: flow, transport, exchanges, sections), **flow_model.jl** (`flow_model`: large models; `add_buoyancy!`, `BUY_SEEDS`: BUY6), **ims.jl** (`draw_ims`, `set_ims`): the generators, on those of the tests. **standard.jl**: `STANDARD_SEEDS`, `standard_seeds`.
- **reference.jl**: `reference` (tight run of mf6, its own error and changes; cached), `errors`, `FIELD_FILES`, `REFERENCE_VERSION`. **verdict.jl**: `verdict`, `LIMITS`.
- **sweep.jl**: module `Sweep`; `judge(family, seed; presets, backend, cache, tmp, engine)`. **tables.jl**: `print_table`, `print_passing`, `print_comparison`.

## Benchmarks (`benchmark/`, workspace project)

- **synthetic.jl** (T3.4): module `SyntheticModels`, the synthetic coupling-model
  generator (tests `include` it; also a script). `SYNTHETIC_PRESETS` (tiny, indus,
  continental, global5m, regional30s, global30s), `synthetic_fields` (counter-based noise
  `value_noise!`, land mask + ocean rim, DEM, log-normal K, priority-flood
  `flow_accumulation`), `synthetic_simulation` (builder API → `SimulationSpec`: CHD rim,
  RIV, DRN, EVT, RCH, STO; steady + 12 daily periods, `ntransient`; `output = :none` = OC without records for mf6), `synthetic_ims` (`:parity`,
  `:production`), `write_synthetic`, `synthetic_counts` / `scaled_counts`, device memory
  `device_bytes` / `memory_coefficients` / `estimate_device_bytes`, `synthetic_main`
  (benchmark driver). Tests: synthetic (unit + parity vs mf6). Results: docs/dev/scaling.md.
- **hardware.jl** (T0.4): hardware baseline (stream, SpMV, dot, atomics).
- **run.jl** (T4.1): benchmark harness: indus / continental / global5m, steady state + 30
  daily steps (`synthetic_simulation(...; ntransient)`), on a backend in `:double` and
  `:single`, with `precond=` preconditioners (wall time per step, iterations, pool peak memory, SpMV GB/s, TimerOutputs
  time split through `SyncTimer`) or with mf6 (serial, per-step times from stdout).
  T4.3: `precond=amg`, `amg=key:value,...` (`AMGOptions`), AMG hierarchy/setup table.
  Results: benchmark/results/<date>.md.

## GPU tests (`test/gpu/`, T3.1)

- **runtests.jl**: GPU entry, the full suite with `MFGPU_TEST_BACKEND` (default rocm);
  every parity test runs on the GPU, run and assembly parity also compare with the CPU.
- **backend_gpu_test.jl**: backend registry on the GPU (group backend).
- **kernel_hygiene_test.jl** + **kernel_hygiene_workload.jl**: rule 5 (group
  kernel_hygiene, ROCm only): a subprocess runs `:single` work under
  `AMDGPU.@device_code_llvm` with Float64 and with Float32 accumulation and reports the
  `double`s per kernel; every `gpu_*` kernel of the package must be compiled by the
  workload. Exempt with Float64 accumulation: `mapreduce_kernel!`,
  `finalize_reduction_kernel!`.
