# Support matrix (Milestone A, and Phase 6 cards as they merge)

What ModflowGPU runs at Milestone A (end of Phase 3), derived from the checks in the code,
not from the plan: the strict-loading tables in `src/input/supported.jl`
(`SUPPORTED_OPTIONS`, `SUPPORTED_VALUES`, `SUPPORTED_FEATURES`, `UNSUPPORTED_PACKAGES`,
`UNSUPPORTED_MODELS`) and every `MF6UnsupportedError` / `unsupported(...)` /
`check_feature(...)` site (`grep -rn "MF6UnsupportedError(\|unsupported(\|check_feature(" src`).
Update this file when a card changes one of them.

`load_simulation(dir; strict = true)` (what `ModflowGPU.run(dir)` uses) throws an
`MF6UnsupportedError` ("unsupported: ...") for anything below marked *rejected*: no option
is silently ignored. With `strict = false` the loader reads all in-scope input (Tiers
0–7) into a spec, but the engine still rejects what it cannot run (the engine checks
are marked *engine*). The builder API (`build_*`, T3.2) produces the same specs and goes
through the same engine checks.

## Simulation

| Item | Supported | Rejected (card that adds it) |
| --- | --- | --- |
| Models | one or more GWF6 models (T6.6, `:multi_model`), also with convertible cells and NEWTON (T6.15, T6.19); GWT6 models (T9.3, see "Transport"), several in one solution (T9.10) | GWF6 and GWT6 models in one solution; GWE6, PRT6 (planned: phases 10, 11); CHF6, OLF6 (out of scope, always) |
| Solutions | one or more IMS6 solutions in one or more solution groups, MXITER (T6.15, `:multi_solution`) | an exchange between models of different solutions; EMS6 (planned with PRT6, T11.1) |
| Exchanges | GWF6-GWF6 (T6.6, `:exchange`): AUXILIARY (ANGLDEGX, CDIST), BOUNDNAMES, PRINT_INPUT, PRINT_FLOWS (no tables written), SAVE_FLOWS, CELL_AVERAGING, VARIABLECV/DEWATERED/NEWTON (no effect on confined cells), XT3D (the interface model's coefficients), OBS6 (FLOW-JA-FACE), DEV_INTERFACEMODEL_ON, GNC6 (T6.13: GNC6_FILENAME, one record per exchange connection); a model with itself (periodic) | MVR6 on an exchange; GNC6 with XT3D on the exchange or EXPLICIT GNC6 with the exchange's NEWTON (MF6's errors); GNC6 and XT3D in one solution, implicit and EXPLICIT GNC6 in one solution; XT3D on a periodic exchange (MF6's error); other exchange types (out of scope) |
| mfsim.nam OPTIONS | CONTINUE, NOCHECK, MEMORY_PRINT_OPTION, PROFILE_OPTION, MAXERRORS, PRINT_INPUT | HPC6 (parallel input) |
| TDIS6 | TIME_UNITS, START_DATE_TIME, ATS6 (T6.16); PERIODDATA (PERLEN, NSTP, TSMULT) | – |

## IMS6

| Block | Supported | Rejected |
| --- | --- | --- |
| OPTIONS | PRINT_OPTION, COMPLEXITY (SIMPLE, MODERATE, COMPLEX presets), NO_PTC [ALL / FIRST] (T6.2: pseudo-transient continuation of Newton steady states), CSV_OUTER_OUTPUT, CSV_INNER_OUTPUT (T6.17) | ATS_OUTER_MAXIMUM_FRACTION, DEV_PTC* (developer options) |
| NONLINEAR | OUTER_DVCLOSE, OUTER_MAXIMUM, UNDER_RELAXATION NONE / SIMPLE / COOLEY / DBD (+ THETA, KAPPA, GAMMA, MOMENTUM), BACKTRACKING_NUMBER / _TOLERANCE / _REDUCTION_FACTOR / _RESIDUAL_LIMIT (also COMPLEXITY COMPLEX's; T6.2a, `sln_backtracking`, on DIS, DISV and DISU, confined and convertible cells, every precision preset), LINEAR_SOLVER DEFAULT / LINEAR | other LINEAR_SOLVER values |
| LINEAR | INNER_MAXIMUM, INNER_DVCLOSE, INNER_RCLOSE (absolute, STRICT, L2NORM_RCLOSE, RELATIVE_RCLOSE), LINEAR_ACCELERATION CG / BICGSTAB, NUMBER_ORTHOGONALIZATIONS, SCALING_METHOD NONE / DIAGONAL / L2NORM (T6.18), REORDERING_METHOD NONE / RCM / MD (T6.18: no effect, an Info) | – |

Accepted with a different behaviour (logged warnings, not errors):

- Preconditioner: ILU0, MILU0 (RELAXATION_FACTOR > 0) and ILUT / MILUT
  (PRECONDITIONER_LEVELS > 0, PRECONDITIONER_DROP_TOLERANCE) are accepted and replaced by
  the ModflowGPU option `preconditioner` (`ModflowGPU.run` / `initialize` keyword):
  `:auto` (default: `:mc_ilu0`, T4.4; logged as a message for ILU0, a warning for the
  others), `:jacobi`, `:chebyshev`, `:mc_sgs`, `:mc_ilu0` (multicolour ILU0, T4.2), `:amg` (smoothed-aggregation AMG, T4.3), with `precond_options`
  (docs/dev/mf6_notes.md). RED_BLACK_ORDERING is accepted (it only affects MF6's ILU).
- `:single`: closures below the Float32 floors (`FLOAT32_CLOSURES`, docs/dev/precision.md) are
  raised, with an info message.

## GWF model packages

| Package | Supported | Rejected (card) |
| --- | --- | --- |
| Name file | LIST, PRINT_INPUT, PRINT_FLOWS, SAVE_FLOWS, NEWTON [UNDER_RELAXATION] (T6.2, `:newton`; IMS CG is MF6's input error with NEWTON) | – |
| DIS6 | LENGTH_UNITS, NOGRB, GRB6 FILEOUT (the GRB file is written unless NOGRB), XORIGIN, YORIGIN, ANGROT, CRS; IDOMAIN 0, 1 and −1 (pass-through) | – |
| DISV6 (T6.4) | as DIS6; VERTICES, CELL2D (vertex lists closed as in MF6); IDOMAIN 0, 1 and −1 (pass-through) | – |
| DISU6 (T6.4) | as DIS6, plus VERTICAL_OFFSET_TOLERANCE; CONNECTIONDATA IAC, JA, IHC (0, 1, 2), CL12, HWVA, ANGLDEGX (optional); VERTICES, CELL2D (optional); IDOMAIN 0 and 1 (MF6 rejects −1) | READASARRAYS stress input (MF6 rejects it too) |
| NPF6 | ICELLTYPE 0 (confined) and ≠ 0 (convertible, standard formulation, T6.1), THICKSTRT, VARIABLECV [DEWATERED], PERCHED, REWET (WETFCT, IWETIT, IHDWET) with WETDRY (T6.1), K, K22, K33, ANGLE1–3, K22OVERK, K33OVERK (on DISV/DISU the K ellipse uses the connection angles, `anglex`, T6.4; DISU K22 or SAVE_SPECIFIC_DISCHARGE without ANGLDEGX, or with inconsistent ANGLDEGX, is MF6's error), ALTERNATIVE_CELL_AVERAGING (LOGARITHMIC, AMT-LMK, AMT-HMK; harmonic default), SAVE_FLOWS, PRINT_FLOWS, SAVE_SPECIFIC_DISCHARGE, XT3D [RHS] (T6.5 confined; T6.14: convertible cells with drying/REWET, NEWTON `xt3d_fn`, HFB6 `xt3d_fhfb`, TVK6) | XT3D with convertible cells and ANGLE2 (T6.14), TVK6 with HFB6 or in a multi-model solution (TVK6 itself since T6.12: K, K22, K33 per period and with TS6), other options; HIGHEST_CELL_SATURATION is supported with NEWTON (T6.2), PERCHED, VARIABLECV and REWET with NEWTON are MF6's input errors |
| GNC6 (T6.13) | a model's GNC6 (name file) and an exchange's: PRINT_INPUT, PRINT_FLOWS (accepted, nothing written), I2KN (no effect, as in MF6), EXPLICIT (correction on the right-hand side; default implicit: GNC's matrix entries, nonsymmetric, BICGSTAB), NUMGNC, NUMALPHAJ, GNCDATA; T6.14: with convertible cells, NEWTON (`gnc_fn`), HFB6 and TVK6 (head-dependent path, src/gwf/xt3d_var.jl) | XT3D with GNC6 (MF6's error); GNC6 and XT3D in one solution; implicit and EXPLICIT GNC6 in one solution; CG with implicit GNC6 (MF6's error) |
| BUY6 (T9.14) | HHFORMULATION_RHS, DENSEREF, DENSITY FILEOUT, NRHOSPECIES, PACKAGEDATA; several species from GWT6 models of the simulation; auxiliary DENSITY, ELEVATION and species of GHB6 and RIV6, DRN6; NEWTON, convertible cells, HFB6; GWF6-GWF6 exchanges with an interface model (both models BUY6) and without | XT3D (MF6's error), DEV_EFH_FORMULATION (MF6's error in a release); GNC6; XT3D in another flow model of the solution; two formulations in one solution; periodic exchanges; an exchange of convertible models with BUY6 and different NEWTON or NPF options, REWET or THICKSTRT; density terms of SFR6, LAK6, MAW6 (the packages are phase 12) |
| STO6 | SS, SY, ICONVERT 0 and ≠ 0 (convertible storage, STO-SY, T6.1), STORAGECOEFFICIENT, SS_CONFINED_ONLY, SAVE_FLOWS, STEADY-STATE / TRANSIENT periods, TVS6 (T6.12: SS, SY per period and with TS6, storage-change integration, DISABLE_STORAGE_CHANGE_INTEGRATION) | TVS6 in a multi-model solution |
| IC6 | STRT | – |
| OC6 | HEAD and BUDGET FILEOUT, HEAD PRINT_FORMAT; SAVE / PRINT HEAD / BUDGET with ALL, FIRST, LAST, FREQUENCY, STEPS; BUDGETCSV (T6.17) | other options |
| CHD6, WEL6, GHB6, RIV6, DRN6 (lists) | AUXILIARY, AUXMULTNAME, BOUNDNAMES, PRINT_INPUT, PRINT_FLOWS, SAVE_FLOWS, TS6 / OBS6 FILEIN (see below), MAXBOUND, PERIOD blocks (incl. empty blocks); DRN AUXDEPTHNAME; values given as time-series names in any column MF6 allows, auxiliary variables (also the AUXMULTNAME multiplier) included (T6.3) | MOVER (MVR6 out of scope), NETCDF arrays and EXPORT_ARRAY_NETCDF of READARRAYGRID input (READARRAYGRID itself is supported since T6.18: `read_arraygrid_periods`); WEL AUTO_FLOW_REDUCE, FLOW_REDUCTION_LENGTH, AUTO_FLOW_REDUCE_AUXNAME are supported (T6.1), AUTO_FLOW_REDUCE_CSV (T6.17) |
| RCH6 (list and READASARRAYS) | as the lists, plus FIXED_CELL, IRCH; READASARRAYS: TAS6 FILEIN and `RECHARGE` / auxiliary `TIMEARRAYSERIES` (T6.3) | – |
| EVT6 (list and READASARRAYS) | as the lists, plus FIXED_CELL, SURF_RATE_SPECIFIED, NSEG ≥ 1 (PXDP, PETM, PETM0), IEVT; READASARRAYS: TAS6 FILEIN and `RATE` / auxiliary `TIMEARRAYSERIES` (T6.3) | – |
| OBS6 (T6.7) | observations of heads, flows and stress packages, evaluated and written | – |
| TS6 (T6.3) | ATTRIBUTES NAME(S), METHOD(S) STEPWISE / LINEAR / LINEAREND, SFAC(S), AUTODEALLOCATE (no effect); several series per file and several files per package; DNODATA values; evaluated per time step on the host in Float64 (time-weighted average over the step, LINEAREND the value at its end) | a series that ends before a step ends (MF6's error; no extension to the end of the simulation) |
| TAS6 (T6.3) | ATTRIBUTES NAME, METHOD STEPWISE / LINEAR, SFAC, AUTODEALLOCATE; one `TIME` block per array (CONSTANT, INTERNAL, OPEN/CLOSE, FACTOR); evaluated per time step on the host in Float64 (time-weighted average) | DISU grids (MF6 does not support them either) |
| Always rejected | – | CSUB6, API6 (out of scope); VSC6 (planned: T10.6); SFR6, LAK6, MAW6, UZF6, MVR6 (planned: phase 12); HFB6 is supported since T6.11, GNC6 since T6.13 |

## Transport (T9.1 input, T9.3 and T9.4 engine)

Read into `SimulationSpec.transport` (`GwtSpec`), `.flow_transport` and `.transport_exchanges`.
The engine runs storage, advection (all schemes), CNC, SRC, SSM with SPC6, observations and the flow correction, with the
flows of a GWF6 model in the simulation, of FMI6 files, or zero; what it does not run yet it rejects
when the run starts (*engine*: `simulation_solutions`). `write_simulation` writes everything that is read, and builder_transport.jl builds it (T9.11). The option tables are the `gwt-*`, `utl-spc*` and
`exg-gwtgwt` entries of `SUPPORTED_OPTIONS`.

| Package | Read | Rejected (card); *engine*: read, but not run |
| --- | --- | --- |
| GWT6 name file | LIST, PRINT_INPUT, PRINT_FLOWS, SAVE_FLOWS, DEPENDENT_VARIABLE_SCALING; DIS6, DISV6, DISU6, IC6, OC6, OBS6, ADV6, DSP6, SSM6, MST6, IST6, FMI6, CNC6, SRC6 | SFT6, LKT6, MWT6, UZT6, MVT6 (T12.9); API6 (out of scope) |
| OC6 | CONCENTRATION, BUDGET, BUDGETCSV FILEOUT, PRINT_FORMAT; SAVE / PRINT as in GWF | – |
| ADV6 | SCHEME UPSTREAM, CENTRAL, TVD, UTVD; ATS_PERCEL | – |
| DSP6 | XT3D_OFF, XT3D_RHS, EXPORT_ARRAY_ASCII; DIFFC, ALH, ALV, ATH1, ATH2, ATV | EXPORT_ARRAY_NETCDF; *engine*: the package (T9.5, T9.6) |
| MST6, IST6 | every option and array (sorption, decay, SORBATE; IST: BUDGET, BUDGETCSV, CIM), EXPORT_ARRAY_ASCII | EXPORT_ARRAY_NETCDF |
| SSM6, SPC6 | PRINT_FLOWS, SAVE_FLOWS; SOURCES (AUX, AUXMIXED), FILEINPUT (SPC6 [MIXED]); SPC6 lists with TS6, arrays with TAS6 | – |
| FMI6 | SAVE_FLOWS, FLOW_IMBALANCE_CORRECTION; PACKAGEDATA: GWFBUDGET, GWFHEAD, GWFGRID, read step by step (T9.2) | GWFMOVER (T12.9) |
| CNC6, SRC6 | the list options of the GWF packages, with TS6 and OBS6; SRC HIGHEST_SATURATED | – |
| GWF6-GWT6 | the models; the file must exist, its content is ignored, as in MF6 | – |
| GWT6-GWT6 | ADV_SCHEME, DSP_XT3D_OFF, DSP_XT3D_RHS, AUXILIARY, BOUNDNAMES, PRINT_INPUT, PRINT_FLOWS, SAVE_FLOWS, OBS6; EXCHANGEDATA equal to that of the GWF6-GWF6 exchange | MVT6 (T12.9); DEV_INTERFACEMODEL_ON (MF6 release builds reject it); *engine*: DIFFC or dispersivities in one of the two models only (MF6 reads outside its arrays), flows from FMI6 files (MF6 stops) |

## Engine features

| Feature | Status |
| --- | --- |
| Formulation | confined (ICELLTYPE 0) and convertible cells with wetting/drying (standard formulation, T6.1), the Newton–Raphson formulation (T6.2: NPF, STO, WEL AUTO_FLOW_REDUCE and DRN AUXDEPTHNAME Jacobian terms, pseudo-transient continuation, NEWTON UNDER_RELAXATION, backtracking on the system without the Newton terms; BiCGSTAB only), Picard outer iterations, flux-form residual, heads as offsets (PLAN.md 3.7) |
| Precision presets | `:double`, `:mixed` (T4.4), `:single`, `:auto` (`:mixed` with Float64, else `:single`) |
| Backends | CPU (KernelAbstractions), ROCm (tested on the RX 7800 XT); CUDA, Metal, oneAPI, OpenCL registered but untested |
| Output | HDS, CBC (FLOW-JA-FACE, STO-SS, package lists), listing budget tables and PRINT HEAD, in the DIS, DISV (one head record per layer) and DISU (one record) layouts; GRB files (read and written); CSV budgets, DATA-SPDIS and DATA-SAT |
| Stepping | libmf6/XMI-like stepping API and BMI (`get_value_ptr`, `set_value` of X and BOUND), T3.3 |
| Grid | DIS, DISV and DISU (T6.4; host connectivity in MF6's CSR layout; the multicolour preconditioners colour DISV/DISU greedily, DIS red–black); no longitude wrap (not planned: T7.1 was dropped), spherical geometry of DIS built in memory (T7.2) |

## Validated models (Milestone A gate)

Parity against mf6 6.8.2 in both presets on the CPU backend and on ROCm (tolerances of
PLAN.md section 4; numbers in docs/dev/precision.md and docs/dev/scaling.md): Tier 0
(ex-gwf-toth, ex-gwf-hanic, ex-gwf-hanir), Tier 2 (ex-gwf-fhb since T6.3, which replaced the
`fhb_const` stand-in; ex-gwf-hwell-a only in `:double`, opt-in), and Tier 1, the synthetic coupling models (test/models/coupling_rde
and benchmark/synthetic.jl `tiny` and `indus`). The Tier 3–7 examples load with
`strict = false` only.

T6.0 adds the two confined Tier 3 examples (ICELLTYPE 0, steady state, RIV, RCHA,
K33OVERK, IMS CG with STRICT rclose): ex-gwf-lgrv-gc (9×61×49) and ex-gwf-lgrv-gr
(25×183×147, 672525 cells; `MFGPU_TEST_LGRV_GR=0` skips it), in the universal residual
test and the run parity test, `:single`, `:mixed` and `:double`, CPU and ROCm. Default
preconditioner, except ex-gwf-lgrv-gr in `:single`, which runs with `:amg`: with
`:mc_ilu0` the Float32 solve does not converge (docs/dev/precision.md, T6.0).

T6.3 adds time series: ex-gwf-fhb (CHD heads and WEL rates from LINEAREND series) in the
universal residual test, the storage residual test and the run parity test against its
tight-relative reference run (its tight run does not converge in MF6), `:single`,
`:mixed` and `:double`, CPU and ROCm; and the synthetic model test/models/ts_tas (TS6
LINEAR, STEPWISE and LINEAREND with SFACS, DNODATA, several series per file, a time-series
AUXMULTNAME multiplier, TS6 GHB conductance, RCHA and EVTA TAS6 arrays and MF6's zeroing
of a TAS-linked array by a later PERIOD block), run with mf6 at test time. ex-gwf-advtidal
also uses time series and is validated since T6.1.

T6.4 adds the Tier 5 DISV examples ex-gwf-u1disv (121 cells), ex-gwf-curve-90 (288) and
ex-gwf-curvilin (864) (CHD, STO steady state, BiCGSTAB), and `rad_disu_confined`
(ex-gwf-rad-disu, DISU with vertices, 550 cells, transient WEL, with STO ICONVERT 0; built
from the reference run at test time, AMG preconditioner) in the universal residual test
and the run parity test, `:single`, `:mixed` and `:double`, CPU and ROCm (docs/dev/precision.md,
T6.4). ex-gwf-u1disv-x and ex-gwf-disvmesh (XT3D) run since T6.5.

T6.1 adds convertible cells: ex-gwf-twri01, ex-gwf-bcf2ss-p01a, ex-gwf-bump-p01b,
ex-gwf-nwt-p02b (Tier 3), ex-gwf-advtidal, ex-gwf-maw-p03a, ex-gwf-maw-p03c (Tier 2 with
convertible layers), ex-gwf-rad-disu (DISU, convertible storage; AMG) and the synthetic
test/models/wetdry, disu_staggered and afr (mf6 at test time), in the universal residual
test, the libmf6 oracle and the run parity test, `:single`, `:mixed` and `:double`, CPU and
ROCm (docs/dev/precision.md, T6.1, with two documented per-example criteria). Left out of the
convertible examples (until T6.2): the Tier 4 examples (NEWTON); OBS6 output of advtidal,
maw-p03c and rad-disu is not written (T6.7).

T6.2 adds the Newton–Raphson formulation: the Tier 4 examples ex-gwf-bcf2ss-p02a,
ex-gwf-bump-p01a, ex-gwf-bump-p01c, ex-gwf-nwt-p02a (COMPLEXITY COMPLEX, STO, 30 steps),
ex-gwf-nwt-p03a, ex-gwf-nwt-p03b, ex-gwf-zaidel, `capture_saved` (ex-gwf-capture, whose
reference saves no heads, with OC saving them; mf6 at test time) and the synthetic
test/models/newton (NEWTON UNDER_RELAXATION, HIGHEST_CELL_SATURATION, convertible storage,
DRN AUXDEPTHNAME, WEL AUTO_FLOW_REDUCE, COMPLEXITY COMPLEX: backtracking in the same outer
iterations as MF6) in the universal residual test, the libmf6 oracle (the first Newton
matrix with the pseudo-transient continuation term: 0 to 3e-16 in `:double`) and the run
parity test, `:single`, `:mixed` and `:double`, CPU and ROCm; ex-gwf-nwt-p03b without
`:single` (its Newton iterations do not converge in Float32). Heads of cells below their
bottom (Newton-dry) are compared as dry (docs/dev/precision.md, T6.2).

T6.6 adds several models in one solution and GWF-GWF exchanges: the Tier 7 examples
ex-gwf-u1gwfgwf-s1 (outer 7×7 with a refined 9×9 inner model), -s2 (XT3D in both models),
-s3 (XT3D in the models and on the exchange), -s4 (XT3D on the exchange only),
ex-gwf-lgrv-lgr (parent 9×61×49 and child 25×90×78, 8400 exchange connections, RIV,
RCHA) and ex-gwf-spbc (a 190×1×100 model exchanging with itself: periodic boundary), in
the exchange tests (universal residual of the merged model, libmf6 oracle of the solution
matrix: 0 to 9e-16 in `:double`, flows of each model and exchange) and the run parity test
(every model's head, budget and listing files), `:single`, `:mixed` and `:double`, CPU and
ROCm; and a two-model test simulation with exchange observations, run with mf6 at test
time.
