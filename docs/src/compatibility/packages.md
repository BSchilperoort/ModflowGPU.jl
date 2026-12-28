# Supported packages

ModflowGPU runs MODFLOW 6 groundwater flow (GWF) models, and groundwater transport (GWT)
models with a part of their packages (see [Transport models](@ref)). For flow: IMS solutions with one GWF
model, or with several GWF models connected by GWF–GWF exchanges (see
[Several models and GWF–GWF exchanges](@ref)), and several IMS solutions in a simulation
(see [Several solutions](@ref)). This page lists what it reads and runs.
The tables in the first three sections are generated from the checks in the code when
this manual is built, so they are always current.

Reading is strict: anything outside these tables stops the run with an
[`MF6UnsupportedError`](@ref) that names the file, the package and the option, before
anything runs. No option is silently ignored (see
[Getting started](@ref "Unsupported input")). A few options are accepted but behave
differently from MODFLOW 6; they are listed on
[Differences from MODFLOW 6](differences.md).

## Packages and options

Each row is one block of one input file, with the options ModflowGPU accepts in it. Where
an option selects a method, only the values in brackets are accepted. Grid data, initial
conditions, package data and stress-period data (`GRIDDATA`, `PACKAGEDATA`, `PERIOD` and
similar blocks) are read as MODFLOW 6 reads them, including `OPEN/CLOSE` files, binary
arrays and lists, `LAYERED` arrays, `CONSTANT` and `FACTOR`. Numbers are read as
MODFLOW 6 6.8.2 reads them: an integer may be written as a real (`2.0`, `1e2`), which is
truncated toward zero, also in dimensions, options and list records. A missing last
number is MODFLOW 6's error, or its value (OC `FREQUENCY` 0).

```@eval
Main.CompatTables.options_table()
```

Notes:

- `TS6`, `TAS6` and `OBS6` are `FILEIN` options of the stress packages. Time series are
  supported (see below), and so are observations (see [Observations (OBS6)](@ref)).
- `PRINT_INPUT`, `PRINT_FLOWS`, `MEMORY_PRINT_OPTION` and `PROFILE_OPTION` are accepted
  and have no effect on the output (see the listing file on
  [Differences from MODFLOW 6](@ref "Listing file")).
- `SAVE_SPECIFIC_DISCHARGE` and `SAVE_SATURATION` write the `DATA-SPDIS` and `DATA-SAT`
  records to the budget file, as MODFLOW 6 does.
- IMS: the ILU preconditioner options (`PRECONDITIONER_LEVELS`,
  `PRECONDITIONER_DROP_TOLERANCE`, `RELAXATION_FACTOR`) are accepted, but ModflowGPU uses
  its own preconditioner (see [Differences from MODFLOW 6](differences.md)). The
  backtracking options (`BACKTRACKING_NUMBER`, `_TOLERANCE`, `_REDUCTION_FACTOR`,
  `_RESIDUAL_LIMIT`, and the backtracking that `COMPLEXITY COMPLEX` turns on) are applied
  as in MODFLOW 6.
- In OC, `HEAD` and `BUDGET` stand for `HEAD FILEOUT`, `BUDGET FILEOUT` and
  `HEAD PRINT_FORMAT` (accepted, not applied). The `PERIOD` blocks accept `SAVE` and
  `PRINT` of `HEAD` and `BUDGET` with `ALL`, `FIRST`, `LAST`, `FREQUENCY` and `STEPS`.
- `READARRAYGRID` (CHD, WEL, DRN, RIV, GHB) gives the stress-period data as arrays with
  a value per cell, `3.0e30` where the cell has no boundary. As in MODFLOW 6, the first
  array of a `PERIOD` block selects the cells (in cell order), the other arrays of the
  block are read at those cells, and an array not given keeps its values from the
  previous block. Cells that are not active are left out (MODFLOW 6 version 6.8.2 can
  then shift the values of later cells to other cells). `NETCDF` arrays are not
  supported.
- IMS `SCALING_METHOD L2NORM` is applied as in MODFLOW 6.
- A model can have several packages of one type (for example three RCH packages).

## Several models and GWF–GWF exchanges

A simulation can have several GWF models in its IMS solution, connected by `GWF6-GWF6`
exchanges, as in MODFLOW 6: a parent and a refined child grid (local grid refinement),
neighbouring regions, or a model connected to itself (a periodic boundary, such as the
two sides of a global grid along the date line). The models are solved together as one
system, as MODFLOW 6 does; each writes its own head, budget and listing files, and has
its own variables in the stepping API and BMI (`"<model>/X"`, see
[Stepping API](@ref "Several models")).

- Exchange options: `AUXILIARY` (`ANGLDEGX` and `CDIST` as MODFLOW 6 uses them),
  `BOUNDNAMES`, `SAVE_FLOWS` (the exchange flows in each model's budget file),
  `CELL_AVERAGING` (`HARMONIC`, `LOGARITHMIC`, `AMT-LMK`), `XT3D` and `OBS6 FILEIN`
  (observations of the exchange flows), `PRINT_FLOWS` (the flow table of the exchange in
  each model's listing file). `PRINT_INPUT` is accepted and prints nothing. `VARIABLECV`,
  `DEWATERED` and `NEWTON` act on the exchange connections with a convertible cell, as in
  MODFLOW 6 (see below), and change nothing between confined cells.
- Each model's budget has MODFLOW 6's exchange terms: `FLOW-JA-FACE` (the flow across the
  exchange) and `FLOW-JA-FACE-CHD` (the part into constant-head cells), with the
  exchange's name (`GWF-GWF_1`, ...) as the package name.
- `XT3D` on the exchange gives the same coefficients as MODFLOW 6's interface model,
  also next to models with or without XT3D themselves.
- Convertible cells (`ICELLTYPE` ≠ 0, `THICKSTRT`), convertible storage (`ICONVERT`),
  wetting and drying (`REWET`) and `NEWTON` (T6.15). As in MODFLOW 6, each model keeps its
  own `NEWTON` (and `UNDER_RELAXATION`), NPF options (`VARIABLECV`, `DEWATERED`,
  `PERCHED`, `THICKSTRT`, `REWET` with its settings, `HIGHEST_CELL_SATURATION`,
  `ALTERNATIVE_CELL_AVERAGING`) and STO `SS_CONFINED_ONLY` (T6.19); cells of `NEWTON`
  models never dry. An exchange connection with a convertible cell takes the exchange's
  own options, as MODFLOW 6's exchange does: with its `NEWTON` the upstream conductance
  and its Newton terms (also between models without `NEWTON`), else the standard
  conductance with its `CELL_AVERAGING` or `VARIABLECV`/`DEWATERED` (the models'
  `PERCHED` does not act on exchange connections). A dry cell is rewetted across an
  exchange before the models' own rewetting, with its model's settings and MODFLOW 6's
  listing message (`CELL ... REWET FROM GWF MODEL ...`). Not supported with these: `XT3D`,
  GNC6, and `NEWTON` models with STO6 next to `NEWTON` models without it.
- Models with storage must agree on the steady-state and transient periods. Movers
  (`MVR6`) on exchanges are not supported.
- Ghost-node correction on the exchange (`GNC6 FILEIN` in its OPTIONS; MODFLOW 6's
  `GNC6_FILENAME`): one `GNCDATA` record per exchange connection, in the order of
  `EXCHANGEDATA`, with the ghost node and its contributing cells in the first model (see
  [Ghost-node correction (GNC6)](@ref)). As in MODFLOW 6, GNC with `XT3D` on the exchange,
  and `EXPLICIT` GNC with the exchange's `NEWTON`, are input errors; GNC6 together with
  `XT3D` in a model of the solution, and implicit and `EXPLICIT` GNC6 packages in one
  solution, are rejected as unsupported.
- Exchange observations (`OBS6 FILEIN` in the exchange file) are written as MODFLOW 6 does
  (see [Observations (OBS6)](@ref)).

## Transport models

A GWT model runs with storage, sorption and decay (MST6), advection (ADV6), sources and sinks (SSM6), constant concentrations (CNC6), mass loading (SRC6), observations
(OBS6) and output control (OC6).
Its flows come from

- a GWF model of the same simulation (a `GWF6-GWT6` exchange; the flow model has an IMS
  solution of its own, listed first, as MODFLOW 6 requires),
- the head and budget files of an earlier run of MODFLOW 6 or ModflowGPU (`GWFHEAD`,
  `GWFBUDGET` and `GWFGRID` of FMI6), or
- nowhere: without either, the flows are zero.

As in MODFLOW 6:

- `ADV6` has the schemes `UPSTREAM`, `CENTRAL`, `TVD` and `UTVD` on DIS, DISV and DISU grids. `TVD` takes the cell with the largest
  inflow as the second upstream cell; `UTVD` takes the gradient of the upstream cell from all its neighbours and is meant for grids that are
  not rectangular. A DISU grid needs `VERTICES` and `CELL2D` for `UTVD`. Both limiters are nonlinear and enter the right-hand side,
  so a time step takes more outer iterations than with the other schemes (about 10 to 20 with tight closures) and may need a larger `OUTER_MAXIMUM`
  (see [Differences](@ref limiter-iterations));
- `ATS_PERCEL` of ADV6 limits the time step when ATS6 is active;
- `FLOW_IMBALANCE_CORRECTION` of FMI6 is applied, and cells that dry and rewet in the flow model
  leave and enter the transport model;
- `DSP6` has molecular diffusion (`DIFFC`) and mechanical dispersion (`ALH`, `ALV`, `ATH1`, `ATH2`, `ATV`, with
  MODFLOW 6's defaults) on DIS, DISV and DISU grids. As in MODFLOW 6 it uses XT3D, also for flow at an angle to the grid; `XT3D_OFF` selects
  the standard formulation, which is faster but leaves out the part of the dispersion that is not along the line between two cells. `XT3D_RHS` keeps only the direct
  terms in the matrix. MODFLOW 6 6.8.2 crashes on it; here the result is that of XT3D without it, but the outer iterations often do not converge where
  the grid is irregular or the flow is at an angle to it, so prefer the default. A DISU grid needs `VERTICES`, `CELL2D` and `ANGLDEGX` for XT3D. With flows from files, the flow model must save
  its specific discharge (`SAVE_SPECIFIC_DISCHARGE` in NPF6);
- `MST6` has first-order and zero-order decay, linear, Freundlich and Langmuir sorption, decay of the sorbed mass (`DECAY_SORBED`)
  and the file of sorbed concentrations (`SORBATE`). A negative zero-order rate produces mass: a rate of minus the porosity, in water that
  enters with concentration zero, gives the age of the groundwater. Zero-order decay stops at zero concentration, with the limit of
  MODFLOW 6 (see [Differences](@ref zero-order-limit) for what that means for the results). A Freundlich isotherm needs `DISTCOEF` and `SP2` other than 0 and
  `SP2` other than 1 in active cells: MODFLOW 6 crashes on those (use `LINEAR` for an exponent of 1), ModflowGPU gives an error;
- `IST6` is an immobile domain, and a model can have several. Each has its own porosity, volume fraction (`VOLFRAC`), exchange rate (`ZETAIM`), starting concentration (`CIM`),
  sorption and decay (of the same kinds as in `MST6`: MODFLOW 6 gives an error otherwise), files of its concentrations (`CIM`) and sorbed concentrations (`SORBATE`), and budget: a table of its own in the
  listing file and `BUDGETCSV`. The exchange is `IMMOBILE DOMAIN` in the budget of the model. The volume fractions together are left out of the mobile domain. MODFLOW 6 computes
  the immobile concentrations after the time step is solved, with sorption and zero-order decay from the concentrations at its start, so large time steps are less accurate. It creates
  the `BUDGET` file and leaves it empty; so does ModflowGPU. Avoid Freundlich sorption with `SP2` below 1 in an immobile domain (see [Differences](@ref immobile-freundlich));
- a source of a flow package has the concentration of its auxiliary variable (`AUX`, `AUXMIXED`
  in the `SOURCES` block of SSM6) or of an SPC6 file (`FILEINPUT` block, also with `MIXED`), and
  zero without one. SPC6 files are lists by record number, with time series, or arrays for RCH and
  EVT with `READASARRAYS`, with time-array series;
- with flows from files, `MAXBOUND` of an SPC6 file is compared with the number of records of the
  time step before, so MODFLOW 6 accepts a value that is too small in the first step. Where it then
  uses a value beyond the end of the array, ModflowGPU stops with the `MAXBOUND` error;
- `HIGHEST_SATURATED` of SRC6 puts the load in the highest saturated cell at or below the given one;
- with `DEPENDENT_VARIABLE_SCALING` the closures `OUTER_DVCLOSE`, `INNER_DVCLOSE` and `INNER_RCLOSE` and the
  changes in the CSV files are relative to the largest concentration. Do not use it with a flow
  model whose cells dry: the scale is then the value of a dry cell (1e30), and as in MODFLOW 6 no
  concentration changes any more in such a time step (ModflowGPU gives a warning);
- the concentration file, the budget file, `BUDGETCSV` and the mass budget tables of the
  listing file are written;
- a transport model with ADV6, or with XT3D in DSP6, needs `LINEAR_ACCELERATION BICGSTAB`.

`run_simulation` returns the results of all models in `models`, in the order of the solutions.
In the stepping API and BMI a transport model has the addresses `"<model>/X"` (concentrations),
`XOLD`, `IBOUND`, those of its CNC and SRC packages and the concentrations of its SPC6 files.

Transport models can also be built in memory ([`build_transport_model`](@ref)), and [`write_simulation`](@ref) writes them as MODFLOW 6 input.

### Variable density (BUY6)

With a `BUY6` package in the flow model the density of the water follows from the concentrations of one or more transport models of the simulation:
`DENSEREF + Σ DRHODC · (c − CRHOREF)`. A `GWF6-GWT6` exchange must connect each of them to the flow model. As in MODFLOW 6:

- the density is computed at the start of a time step, from the concentrations at the end of the one before. With `MXITER` above 1 in the solution group every pass uses those of the pass before. It does not change during the
  outer iterations of the flow solution;
- `HHFORMULATION_RHS` puts a part of the density terms on the right-hand side; the converged heads are the same. `DENSITY FILEOUT` writes the density file;
- the water of a GHB or river cell has the density of its auxiliary variable `DENSITY`, or that of the concentrations in the auxiliary variables named in `PACKAGEDATA`, or else `DENSEREF`. An auxiliary variable `ELEVATION` gives the
  elevation of the boundary (that of the cell without it). The flow of a drain is multiplied by the relative density of its cell. Constant heads, wells, recharge and evapotranspiration have no density terms;
- the heads in the output are heads of the water in the cell itself, not of fresh water;
- budgets are volumes, not masses;
- two flow models with an exchange must have the same `BUY6` settings. The exchange then has density terms too. With `BUY6` in the second model of the exchange only, it has none.

In the stepping API and BMI the auxiliary variables of a package, with these densities and concentrations, are at `"<model>/<package>/AUXVAR_IDM"`. [`build_buy`](@ref) builds the package in memory.
`BUY6` does not go with `XT3D`, and `SFR6`, `LAK6` and `MAW6` are not supported yet. See [Differences](@ref variable-density) for the limits, and the
[Henry problem](../examples/ex-gwt-henry.md) for an example.

### Several transport models in one solution

An IMS solution can have several GWT models, with or without `GWT6-GWT6` exchanges between them. Their flow models can be in one solution or in several.
An exchange needs a `GWF6-GWF6` exchange between the two flow models with the same `EXCHANGEDATA`, as in MODFLOW 6; it gives the flows.

As in MODFLOW 6 6.8.2:

- advection over the exchange follows `ADV_SCHEME` of the exchange (`UPSTREAM` without it), also when the models have another scheme. With `TVD`, `UTVD` or XT3D the connections next to
  the exchange also use the cells beyond it;
- `DSP_XT3D_OFF` and `DSP_XT3D_RHS` of the exchange have no effect on the results: the DSP6 package of each model decides for its own rows. They only count in the checks of the input
  (`ANGLDEGX`);
- a cell sees the cells beyond this exchange only, not those beyond another exchange. Where a model is one cell wide or thick between two exchanges with `TVD`, `UTVD` or XT3D, the
  result is not that of one undivided model;
- both models must have ADV6 or neither, and the same for DSP6;
- `FLOW-JA-FACE` of a model does not contain the flow over the exchange. That is in a record of its own with `SAVE_FLOWS` of the exchange, and in the budget table.

Not supported: `MVT6` on the exchange (it needs the water mover), an exchange between models with flows from files (MODFLOW 6 stops there too), and `DIFFC` or dispersivities in only one of
the two DSP6 packages (see [Differences](differences.md#Transport)).

## Several solutions

A simulation can have several IMS solutions (T6.15), in one or more `SOLUTIONGROUP`
blocks of `mfsim.nam`, each with its own IMS file and settings and its own models (one, or
several connected by exchanges). As in MODFLOW 6, every time step solves the solutions of
each solution group one after the other, each to convergence of its own outer
iterations; with `MXITER` > 1 in the group, the group repeats this until every solution
converges in the same pass and then solves the step once more (MODFLOW 6's Picard loop of
the solution group, in which each pass starts from the heads of the previous one, also as
the old heads of the storage term). Each solution writes its own outer-iteration CSV file;
in the stepping API a solution is `SLN_<k>`, numbered in the order of the solution groups
(see [Stepping API](@ref "Several models")). An exchange between models of two solutions
is an input error, as in MODFLOW 6 (`Two models are connected in a GWF exchange but they
are in different solutions. GWF models must be in same solution: ...`).

## Adaptive time stepping (ATS6)

The TDIS option `ATS6 FILEIN` (T6.16) lets the solution choose the time steps of the
periods named in the ATS file, as in MODFLOW 6 (`ats.f90`):

- A period with an ATS record starts with the step `DT0` (or, with `DT0` 0, the last step
  of the previous period); its `NSTP` and `TSMULT` are not used. After each step, the step
  is multiplied by `DTADJ` when the solution needed fewer outer iterations than
  `OUTER_MAXIMUM` × `ATS_OUTER_MAXIMUM_FRACTION` (IMS option, 1/3 by default), divided by
  it when it needed more than `OUTER_MAXIMUM` × (1 − that fraction), and kept otherwise;
  with several solutions the smallest step they ask for. The step stays within `DTMIN`
  and `DTMAX`, and a step that would leave less than `DTMIN` of the period ends the
  period. Periods without a record keep their TDIS steps.
- A step that does not converge is retried with the step divided by `DTFAILADJ`, as long as
  it stays at least `DTMIN`: the heads go back to those at the start of the step (on the
  device), time-series values are evaluated for the shorter step, and the failed try
  leaves nothing in the head, budget and observation files or the cumulative budget (the
  outer- and inner-iteration CSV files have its rows, and the header again for step 1 of
  period 1, as in MODFLOW 6). As in MODFLOW 6 (version 6.8.2), a retried
  step whose first try reached the end of the simulation still ends the run (the run then
  ends before the last period's end time), and the IBOUND of cells that went dry in the
  failed try is not restored: such a cell that cannot rewet (no `REWET`, or `WETDRY` 0)
  stays inactive with the head it had at the start of the step, and that head, not `HDRY`,
  is in the head file and the observations for the rest of the run.
- Output control applies `FIRST`, `LAST`, `FREQUENCY` and `STEPS` to the steps ATS takes
  (their numbers in the period), and the head, budget and observation files have one
  record per step taken, as in MODFLOW 6.
- The step length is known only once the step starts: see the
  [stepping API](@ref "Time steps with ATS6") and [BMI](@ref "Control and time") for what
  `get_time_step` returns.
- As in MODFLOW 6, records of periods after `NPER` are ignored with a warning, and a
  steady-state period with ATS gives a warning when the period starts.

## Observations (OBS6)

Observation files (`OBS6`) are read for the model (`OBS6` in the name file) and for every
stress package (`OBS6 FILEIN` in its OPTIONS), and their output is written as MODFLOW 6
writes it: one row per time step, CSV (`time` and one column per observation, the names in
upper case, the values with 16 significant digits or `DIGITS`) or `BINARY`. The
observation types are MODFLOW 6's:

| Owner | Types | ID |
| :-- | :-- | :-- |
| Model (`OBS6` in the name file) | `HEAD`, `DRAWDOWN` (`STRT` minus head) | a cellid |
| | `FLOW-JA-FACE` (flow from the second cell into the first) | two cellids |
| `CHD`, `WEL`, `DRN`, `RIV`, `GHB`, `RCH`, `EVT` | the package type (`CHD`, `WEL`, ...): the flow of the package, positive into the model | a cellid, or a boundary name (`BOUNDNAMES`) |
| `WEL` | `WEL-REDUCTION`: the rate taken off by `AUTO_FLOW_REDUCE` | a cellid or a boundary name |
| GWF–GWF exchange (`OBS6 FILEIN` in its OPTIONS) | `FLOW-JA-FACE`: the flow across the exchange, positive into the cell of the first model | an exchange number (its line in `EXCHANGEDATA`), or a boundary name (the sum over its connections) |
| GWT model (`OBS6` in the name file) | `CONCENTRATION` | a cellid |
| | `FLOW-JA-FACE` (mass flow from the second cell into the first) | two cellids |
| `CNC`, `SRC` | the package type: the mass rate of the package, positive into the model | a cellid, or a boundary name |
| `WEL`, `DRN`, `RIV`, `GHB`, `SRC` | `TO-MVR` | accepted; always `3.0e30` (MVR is not supported) |

A package observation sums the records that match it (all records of a boundary name,
or every record in the cell), as MODFLOW 6 does; when no record matches in a time step,
the value is `3.0e30` ([`ModflowGPU.OBSNODATA`](@ref)). The options `DIGITS` and
`PRINT_INPUT` are accepted (`PRINT_INPUT` writes nothing, see the listing file on
[Differences from MODFLOW 6](@ref "Listing file")). [`read_observations`](@ref) reads the
output files of ModflowGPU and of MODFLOW 6.

## CSV output

The CSV files of MODFLOW 6 are written with its headers and columns, in every run (also
with `write_output = false`, as for observations); their paths are in
[`RunResult`](@ref)`.csv_files`:

| Option | File |
| :-- | :-- |
| OC `BUDGETCSV FILEOUT` | the model's volumetric budget, one row per time step: the rate in and the rate out of every budget term, `TOTAL_IN`, `TOTAL_OUT`, `PERCENT_DIFFERENCE` |
| IMS `CSV_OUTER_OUTPUT FILEOUT` | one row per outer iteration: total inner iterations, time, period, step, outer iteration, its inner iterations, the largest head change with its model and cell |
| IMS `CSV_INNER_OUTPUT FILEOUT` | one row per inner iteration: the largest change and residual with their model and cell, `alpha` (and `omega` with `BICGSTAB`); with several models also per model |
| WEL `AUTO_FLOW_REDUCE_CSV FILEOUT` | one row per well and time step whose rate `AUTO_FLOW_REDUCE` reduced: requested and actual rate, reduction |

The inner iterations are those of ModflowGPU's linear solver, not MODFLOW 6's (see
[Differences from MODFLOW 6](@ref "CSV files")), and `CSV_INNER_OUTPUT` slows the run
down: it reads two values per model from the device in every inner iteration. The other
files cost nothing measurable.

## Model features

Besides options, the input is checked for features that change how the model is solved.
These are supported:

```@eval
Main.CompatTables.features_table()
```

Both the standard formulation of convertible cells and wetting and drying (`REWET` with
`WETDRY`, `WETFCT`, `IWETIT`, `IHDWET`) are supported, as are `THICKSTRT`, `VARIABLECV`
(with `DEWATERED`) and `PERCHED`.

The Newton–Raphson formulation (`NEWTON` in the options of the model name file) is
supported as in MODFLOW 6:

- the saturation of convertible cells is the quadratic smoothing of MODFLOW 6 (`SATOMEGA`
  1e-6), horizontal conductances use the saturation of the upstream cell, cells do not dry
  (a cell whose head falls below its bottom keeps that head and has no outflow), and the
  matrix gets the Newton terms of NPF, STO (convertible storage), WEL with
  `AUTO_FLOW_REDUCE` and DRN with `AUXDEPTHNAME` (which then scales the conductance with
  MODFLOW 6's cubic function);
- NPF `HIGHEST_CELL_SATURATION` is supported; `PERCHED`, `VARIABLECV` and `REWET` are input
  errors with `NEWTON`, as in MODFLOW 6;
- `NEWTON UNDER_RELAXATION` limits heads that fall below the bottom of the lowest
  convertible cell;
- in steady-state stress periods the pseudo-transient continuation of IMS is applied
  (turned off with the IMS option `NO_PTC ALL`, or `NO_PTC FIRST` for the first period),
  with several models its factor taken model by model as in MODFLOW 6;
- the matrix is not symmetric: IMS must use `LINEAR_ACCELERATION BICGSTAB` (the default of
  `COMPLEXITY MODERATE` and `COMPLEX`); `CG` is an input error, as in MODFLOW 6.

Backtracking with Newton–Raphson works on the system without the Newton terms, as in
MODFLOW 6. How the results compare with MODFLOW 6 is on
[Differences from MODFLOW 6](@ref "Newton–Raphson") and [Comparing results](results.md).

The XT3D formulation of NPF (the NPF option `XT3D`, with or without `RHS`) is supported on
DIS, DISV and DISU grids (DISU with vertices and `ANGLDEGX`, as MODFLOW 6 requires):

- the flow across each face uses the full conductivity tensor (`K`, `K22`, `K33` and
  `ANGLE1` to `ANGLE3`; `ANGLE1` is 0 when not given) and the heads of the neighbours of
  both cells, as in MODFLOW 6. In a model whose cells are all confined the coefficients
  are computed once, as MODFLOW 6 does for permanently confined cells;
- convertible cells (`ICELLTYPE` ≠ 0): the face areas follow the saturated thickness of
  each cell in every outer iteration, as in MODFLOW 6; a cell that dries (with `REWET`, or
  without it) leaves the XT3D stencils of its neighbours until it is wet again;
- `NEWTON`: the flow across a horizontal face is scaled by the saturation of the cell the
  flow comes from (from the direction of the XT3D flow, not of the head difference), and
  the Newton terms are added to the matrix, as in MODFLOW 6;
- with horizontal flow barriers (HFB6) and time-varying hydraulic conductivity (TVK6), see
  below;
- without `RHS` the matrix holds every XT3D term, so a row also has entries for the
  neighbours of the cell's neighbours; with `RHS` the matrix holds only the terms of the
  direct connection and the other terms enter through the residual, which takes more outer
  iterations but gives the same heads;
- the matrix is not symmetric: IMS must use `LINEAR_ACCELERATION BICGSTAB`; `CG` is an input
  error, as in MODFLOW 6;
- convertible cells together with `ANGLE2` (a tilted conductivity tensor, which makes the
  horizontal connections depend on the saturated thickness) are rejected (see below).

Horizontal flow barriers (HFB6) are supported on DIS, DISV and DISU grids, as in MODFLOW 6:

- each barrier lies on the connection between two cells (`CELLID1`, `CELLID2`; on DISU the
  user node numbers) and has a hydraulic characteristic `HYDCHR` (the barrier's hydraulic
  conductivity divided by its thickness); a zero or negative `HYDCHR` multiplies the
  conductance of the connection by `-HYDCHR`;
- the barriers of a `PERIOD` block apply from that stress period on, until the next block
  replaces them (an empty block removes them);
- between confined cells, and in every connection with `NEWTON`, the barrier changes the
  saturated conductance once per stress period; next to a convertible cell (`ICELLTYPE` 1)
  of the standard formulation the barrier is combined with the head-dependent conductance
  in every outer iteration, with the saturated thickness of the face, as MODFLOW 6 does
  (also as in MODFLOW 6, a barrier without `NEWTON` has no effect when neither cell has
  `ICELLTYPE` 1 and one has `ICELLTYPE` greater than 1);
- a barrier with a cell outside the active grid is dropped with a warning; a barrier
  between cells that are not connected, or two barriers on one connection, are input
  errors, as in MODFLOW 6;
- HFB6 has no budget term: the barriers change the flows between cells (`FLOW-JA-FACE`).

With `XT3D`, a barrier scales all XT3D coefficients of its connection, as MODFLOW 6 does:
by `1 − C/(C + HYDCHR·A)` (`C` the direct XT3D coefficient of the face, `A` the face area
from the heads; `HYDCHR` alone with `NEWTON`), and for a zero or negative `HYDCHR` by
`1 + HYDCHR` (MODFLOW 6's XT3D code takes the negative value this way, unlike the standard
formulation). HFB6 in a model of a multi-model solution is rejected (see below).

Time-varying hydraulic conductivity (TVK6, `TVK6 FILEIN` in the NPF options) and storage
(TVS6, `TVS6 FILEIN` in the STO options) are supported as in MODFLOW 6:

- each `PERIOD` record sets one property of one cell: `K`, `K22` or `K33` (TVK), `SS` or
  `SY` (TVS); the value holds from that stress period until a later block sets the same
  property of the cell again. With `K22OVERK` or `K33OVERK` the value is a ratio,
  multiplied by the cell's `K` at the time it is set;
- with a time series (`TS6 FILEIN` in the options and a series name instead of a number)
  the values are evaluated every time step, as for the stress packages;
- after a change the saturated conductances of the connections of the changed cells are
  recomputed (only those) and the storage capacities of the changed cells. In the time step
  of a change in `SS` or `SY`, the storage terms of the previous heads use the old values,
  as MODFLOW 6 integrates the change; `DISABLE_STORAGE_CHANGE_INTEGRATION` turns that off;
- a value at a cell outside the active grid, a `K`, `K22` or `K33` that is not positive, a
  negative `SS` or `SY`, or `SY` in a model without convertible cells (`ICONVERT` 0 in
  every cell) are input errors, as in MODFLOW 6;
- `PRINT_INPUT` is accepted; the changes are not printed to the listing file.

With `XT3D` a change recomputes the XT3D coefficients of the connections of the changed
cells. TVK6 with HFB6, and TVK6 or TVS6 in a model of a multi-model solution, are rejected
(see below).

### Ghost-node correction (GNC6)

Ghost-node correction (GNC6, `GNC6` in the model's name file, or on a GWF–GWF exchange) is
supported as in MODFLOW 6, typically for a locally refined grid: a nested DISV or DISU
grid in one model, or a refined child model joined to its parent by an exchange (tested on
these three: DISV, DISU, and two DIS models):

- each `GNCDATA` record names the cell `CELLIDN` that holds the ghost node, the connected
  cell `CELLIDM`, and `NUMALPHAJ` contributing cells `CELLIDSJ` with their weights
  `ALPHASJ` (a contributing cell of all zeros is none). The flow from `m` into `n` is
  computed with the head at the ghost node, `(1 − Σα)·h_n + Σ α_j·h_j`, instead of `h_n`;
  `FLOW-JA-FACE` (and the exchange flow) includes the correction;
- implicit (the default): the correction is in the matrix, which then has entries between
  the cells and their contributing cells and is not symmetric, so IMS must use
  `LINEAR_ACCELERATION BICGSTAB` (`CG` is an input error, as in MODFLOW 6). `EXPLICIT`: the
  correction is computed from the latest heads and added to the right-hand side, which can
  take more outer iterations but gives the same heads;
- a cell outside the active grid, two cells that are not connected, or (on an exchange) a
  number of records that differs from the exchange connections, are input errors (a
  contributing cell with `IDOMAIN` 0 counts as none, as in MODFLOW 6); `XT3D` with GNC6 is
  an input error, as in MODFLOW 6;
- `PRINT_INPUT` and `PRINT_FLOWS` are accepted and print nothing (MODFLOW 6's GNC flow table
  is not written); `I2KN` is accepted and, as in MODFLOW 6, has no effect.

GNC6 works with convertible cells (`ICELLTYPE` ≠ 0), with `NEWTON` (the Newton terms of
the correction, from the upstream cell by head, as in MODFLOW 6), with HFB6 and with TVK6:
the conductance in the correction is the one of the current outer iteration, with the
barrier and the current `K`, as MODFLOW 6 takes it from the matrix. A contributing cell
that is dry enters the matrix with its head `HDRY` (−1e30) and is left out of the flow, as
in MODFLOW 6 (one dried in a failed ATS6 try with its head of the start of the step). GNC6 together with `XT3D` in a model of the same
solution, and implicit and `EXPLICIT` GNC6 packages in one solution, are rejected (see
below).

## Spherical geometry of DIS grids

A DIS grid built in memory can have the geometry of the sphere: [`build_dis`](@ref) with
`spherical = SphericalGeometry(...)`, `DELR` and `DELC` in degrees. The cell areas, face
widths and distances are then those of a latitude–longitude grid, row by row. This is a
ModflowGPU extension that MODFLOW 6 does not have. No MODFLOW 6 input keyword turns it on,
so MODFLOW 6 input files always give the plane geometry. Recharge and ET then act on the
true cell areas. The formulas, how to check a model against MODFLOW 6 (a DISU grid with
the same geometry) and what it means for the output are on
[Differences from MODFLOW 6](@ref "Spherical geometry"). XT3D is not supported on such a
grid.

## Packages and models that are rejected

These file types always give an [`MF6UnsupportedError`](@ref), also when reading with
`strict = false`:

```@eval
Main.CompatTables.rejected_table()
```

## Out of scope, and why

ModflowGPU is built to run large groundwater flow models on a GPU, coupled to land-surface
and hydrology models that compute the surface water themselves. That decides what is in
scope. These parts of MODFLOW 6 will not be supported:

| Feature | Why it is out of scope |
| :-- | :-- |
| CHF, OLF (channel and overland flow models) | Surface water, which the hydrology model handles. |
| CSUB (compaction and subsidence) | A separate physics package, not needed for regional and global flow. |
| API package | The stepping API and BMI of ModflowGPU give access to the model from Julia instead. |
| PETSc and parallel input (`HPC6`) | ModflowGPU runs on one GPU with its own linear solver. |

## Planned models and packages

These parts of MODFLOW 6 are not available yet. A simulation that contains one is
rejected with an [`MF6UnsupportedError`](@ref). Of transport (GWT) a part
runs: see [Transport models](@ref).

| Model or package | Status |
| :-- | :-- |
| Groundwater energy transport (GWE) | planned, after GWT |
| Particle tracking (PRT) | planned, after GWE |
| VSC (viscosity) | planned, with GWE |
| SFR, LAK, MAW, UZF (streams, lakes, multi-aquifer wells, unsaturated zone) and MVR (water mover) | planned, after PRT |
| The packages that carry solute and heat through them (SFT, LKT, MWT, UZT, MVT and SFE, LKE, MWE, UZE, MVE) | planned, after their flow packages |

In the coupled models ModflowGPU is made for, the hydrology model handles rivers, lakes and the
unsaturated zone, and exchanges water with ModflowGPU through RIV, DRN, RCH and EVT.

## Not supported yet

These MODFLOW 6 flow features are in scope but not supported yet. A model that uses them is
rejected with an [`MF6UnsupportedError`](@ref), except where the status says that the
input is accepted.

| Feature | Status |
| :-- | :-- |
| XT3D with convertible cells (`ICELLTYPE` ≠ 0) and `ANGLE2` | not planned at the moment |
| In a multi-model solution with convertible cells or `NEWTON`: `XT3D`, GNC6, `NEWTON` models with and without STO6 (see [Several models and GWF–GWF exchanges](@ref)) | not planned at the moment |
| Horizontal flow barriers (HFB6) in a model of a multi-model solution | not planned at the moment |
| Ghost-node correction (GNC6) with `XT3D` in a model of the same solution; implicit and `EXPLICIT` GNC6 in one solution | not planned at the moment |
| Time-varying hydraulic conductivity (TVK6) with HFB6; TVK6 or TVS6 in a model of a multi-model solution | not planned at the moment |

The tested models are listed on [Comparing results](results.md).
