# Comparing results

ModflowGPU solves the same equations as MODFLOW 6, so on the same input it should give
the same heads and budgets, up to the closure criteria of the solver and the rounding of
the chosen precision. This page says how close the results are, how that is checked, and
how to check it on your own model.

## What is compared

Every tested model is run with MODFLOW 6.8.2 and with ModflowGPU, and the results are
compared:

- **Heads:** every saved time step of the head file, every cell.
- **Budgets:** every record of the budget file (the flows between cells, storage and
  each package's flow per boundary cell) and every term of the budget tables in the
  listing file (rate in and rate out per package), per time step. Differences are
  given relative to the total inflow of the time step.
- **Percent discrepancy** of each budget table.

Both programs run with tight closures (`OUTER_DVCLOSE 1e-9`, `INNER_DVCLOSE 1e-10`,
`INNER_RCLOSE 1e-10`, with enough iterations), so that each result is close to the exact
solution of the equations and the comparison measures the equations, not where each solver
happened to stop. With the loose closures of production runs (an `OUTER_DVCLOSE` of
metres) both programs stop early, at different places, and their heads differ by up to
the closure.

The preconditioner is ModflowGPU's default, not MODFLOW 6's ILU (see
[Differences from MODFLOW 6](differences.md)), so the iteration counts differ. Iteration
counts are reported, not compared.

## Acceptance limits

A model passes when all of these hold:

| Comparison | `:double` and `:mixed` | `:single` |
| :-- | :-- | :-- |
| Heads against MODFLOW 6 | max \|Δh\| < 1e-6 m (or 1e-7 × the head range, if larger) | max \|Δh\| < 1e-3 m |
| Budgets against MODFLOW 6 | < 1e-6 × total inflow, per record and per listing term | < 1e-4 × total inflow; percent discrepancy < 0.01 % |
| `:single` against `:double` | – | max \|Δh\| < 1e-3 m |
| GPU against the CPU backend | heads within 1e-10 × the largest \|head\| | heads within 1e-4 m |

`:mixed` keeps the heads and the solver vectors in Float64 and only runs the
preconditioner in Float32, so it must meet the `:double` limits.

Why `:single` has wider limits, in plain terms:

- **Rounding.** A Float32 number has about 7 significant digits. ModflowGPU stores each
  head as a difference from a reference head of its cell, so the 7 digits go to the part
  that changes; still, with heads that vary by hundreds of metres within a model, a
  Float32 head is only resolved to about 1e-5 to 1e-4 m.
- **Closures.** For the same reason the solver cannot meet closures below that
  resolution. In `:single`, closures tighter than what Float32 can reach are raised (to
  at least 1e-6 m for `OUTER_DVCLOSE` and `INNER_DVCLOSE`, more for models with a large
  head range), with an `Info` message in the log. The results are then as close to
  MODFLOW 6 as the rounding allows.
- **Budgets.** Flows are conductance × head difference. Where conductances or storage
  coefficients are very large, the rounding of the heads is multiplied by them. For five
  models (`rad_disu_confined`, `ex-gwf-rad-disu`, `ex-gwf-maw-p03c`, `ex-gwf-advtidal`,
  `ex-gwf-zaidel`) the `:single` budget limit is applied to the part of the difference
  that exceeds this rounding bound, computed per flow; the raw differences are larger (on
  the radial DISU grid, up to 0.4 × total inflow in single flows). Use `:mixed` or
  `:double` when budgets of such models matter.
- **Iterations.** Some models converge slowly or not at all in `:single` with the default preconditioner.
  `ex-gwf-lgrv-gr` is run with `preconditioner = :amg` in `:single` (see the
  [GPU guide](@ref "Which preset to use")). The Newton–Raphson example `ex-gwf-nwt-p03b`
  converges in `:single` with some solver settings only and is tested in `:mixed` and `:double` only.
- **Newton–Raphson.** Cells whose head is below their bottom are dry, and their head is
  not unique ([Differences from MODFLOW 6](@ref "Newton–Raphson")): the comparison checks
  that such cells are below their bottom in both runs and leaves their heads out of the
  differences.

Three models use a criterion of their own, all for documented reasons in the developer
notes: `ex-gwf-rad-disu` in `:double` and `:mixed` (budgets within 1e-5 × total inflow:
one storage flow in a step of 8 seconds amplifies a 2.5e-10 ft head difference), and
`ex-gwf-hwell-a`, `ex-gwf-rad-disu` and `rad_disu_confined`, which run with
`preconditioner = :amg` in every preset.

## Parity table

One row per tested model: the MODFLOW 6 examples (directory names of the
[MODFLOW 6 examples](https://github.com/MODFLOW-ORG/modflow6-examples)), the small test
models of the ModflowGPU test suite, and the synthetic coupling models of the size of
the tests (`synthetic tiny`, 50 × 40, and `synthetic indus`, the 204 × 180 grid of the
Indus basin model). Every model is run in every preset on both backends.

```@eval
Main.CompatTables.parity_source()
```

```@eval
Main.CompatTables.parity_table()
```

Columns: the grid as `DIS layers×rows×columns`, `DISV layers×cells per layer` or
`DISU nodes`, with the number of active cells; the stress packages (STO and NPF
included); max |Δh|, the largest head difference with MODFLOW 6 over all cells, saved
steps and backends; budget, the largest difference of a budget-file flow or a
listing-table rate divided by the total inflow of its time step (for `:single` beyond the
rounding bound where that applies, see above); the wall time of the whole run in
`:mixed` (including writing the output, and for the first model of a session the
compilation). The `ex-` models are compared with MODFLOW 6 runs made with tight closures
beforehand; the other models are run with MODFLOW 6 when the comparison runs.

The ROCm backend against the CPU backend, over all models:

```@eval
Main.CompatTables.parity_backend_table()
```

The table is produced by the script `docs/parity/collect.jl` in the repository, which
runs the parity tests of the test suite on a machine with a GPU and the MODFLOW 6
reference runs. It is not regenerated when the manual is built.

### [Transport](@id transport-results)

The transport examples and MODFLOW 6 autotests whose packages ModflowGPU runs (see
[Transport models](@ref)). Each runs with the flows of MODFLOW 6 from files, so that only the
transport model is compared, and, where the flow model is part of the test, also with our
flow model in the same simulation. Differences are relative: the largest concentration
difference over all cells and saved steps to the largest concentration, and the
largest difference of a budget rate to the total inflow of its time step. The limits are 1e-6 in `:double` and
`:mixed`, and 1e-4 in `:single`. Four cases have larger ones in `:single` with our own flow model: 2e-3 for `adv02__adv02b`, 3e-4 for
`mt3dms-p08`, and 1e-3 for the two `src02_ha` cases. The first one's heads of about 100 m give rounded flows that are out of balance by up to 2e-5
of the flow through a cell, and advection carries that along (`FLOW_IMBALANCE_CORRECTION` of
FMI6 removes it). In the `src02_ha` cases the water table falls out of cells; the concentration
of a cell with 1e-4 of its volume saturated follows the rounding of the head. `obs02` has
concentrations of 1e130, which Float32 cannot hold, so it does not run in `:single`. In `mt3dms-p08` too the rounding of the heads
decides: with the flows of MODFLOW 6 `:single` is as close as `:double`. `mt3dms-p02c` runs for 500 of its
1500 steps: clean water then flushes the column, and its last concentrations are below what the solver of the reference run resolves.
The columns with nonlinear sorption, `mst05`, `mt3dms-p02a` and `p02b`, run with a third of their steps and 100 times smaller
closures, in both programs: with those of the reference runs the concentrations of MODFLOW 6 itself are up to 8e-7 and its budgets up to 8e-6 from the result with smaller ones.
`ex-gwt-stallman` (`TVD`, linear sorption) also has 100 times smaller closures; with those of its reference run the concentrations of MODFLOW 6 are 7e-7 and its budgets 1.5e-5 from the result with smaller ones.
The listing file has five digits, so its rates are compared to 1e-5 of the total; one unit of the last digit is the 9e-6 of this model.
Models with immobile domains (`ist01` to `ist03`, `moc3d01zodc` and `d`, `mt3dms-p02d` to `p02f`, `mt3dsupp632`) have the concentrations of the immobile domain in the same column; `p02d` to `p02f` also run for 500 steps.
`ist03b` has 100 times smaller closures and limits of 1e-5 and, in `:single`, 5e-4, because its Freundlich sorption in the immobile domain is very sensitive to small changes (see [Differences](@ref immobile-freundlich)).
`mst01`, `mst03` and `mt3dms-p09` have changing flows in the same simulation and run only with our own flow model.
So do the cases with several transport models in one solution (`dsp06`, `gwtgwt_oldexg`, `ex-gwt-gwtgwt-p10` and those with `_gwtgwt`, which have `GWT6-GWT6` exchanges).
`synthetic-valley` and `hecht-mendez-b` and `-c` (38,000 to 267,000 cells) run on the GPU only.
The autotests with observations also compare those.

The models with variable density (`BUY6`: `henry`, `henry_nr`, `henry_gwtgwt`, `buy_solute_heat`, `ex-gwt-henry-a` and `-b`, `ex-gwt-saltlake`, `ex-gwt-rotate`, and `gwtbuy-henry*`, `-goswami` and `-elder*` of the test models of MODFLOW 6) need the flow model
in the same simulation. The table has their first 4 to 50 time steps, or their first 25 stress periods, with every step compared; `buy_solute_heat` is complete. Elder's problem, the salt lake and `rotate` are physically unstable: differences of rounding grow until the fingers of dense water are in other places, in two runs of
MODFLOW 6 too, so that a comparison at the end says nothing. The salt lake is within 3e-4 of the largest concentration in `:double` after 60 of its 400 steps, and 1.4e-2 off at the end.
The Henry problems are stable: over all their 250 to 500 steps `:double` stays within 2e-8 and `:single` within 3e-6. Where MODFLOW 6 with another `RELAXATION_FACTOR` differs from itself by more than 1e-6, the limits are larger:

| Model | MODFLOW 6 against itself: concentrations, budgets | Limits in `:double`, `:mixed` | Why |
| :-- | --: | --: | :-- |
| `henry_nr`, `henrytidal` | 2e-3, 5e-4 | 2e-3, 3e-3 | cells dry and fill with `NEWTON`; only cells with water are compared |
| `ex-gwt-saltlake` | 6e-5, 9e-5 | 2e-4, 2e-4 | its concentrations are 1e-4, close to the closures |
| `elderRa60`, `elderRa400` | 6e-10, 4e-3 | 1e-6, 5e-3 | almost no flow through the boundaries |
| `ex-gwt-rotate` | 3e-7, 6e-7 | 1e-6, 5e-6 | a closed box |

In `:single` the limits of the first two are 5e-3 and 2e-4 for the concentrations and 0.1 and 1e-3 for the budgets, those of `rotate` 2e-4 and 5e-3, and `buy_solute_heat` has 1e-2 for the concentrations: its heads change by up to 63 m during the run, and Float32 then stores them to 4e-6 m, which is not enough for it. Use `:mixed` for such a model.

```@eval
Main.CompatTables.transport_parity_table()
```

The `CENTRAL` scheme is unstable on the Voronoi grid, in MODFLOW 6 as well (the concentrations
grow without bound, and any difference with them), so those three cases are compared
over their first 40 seconds.

With `TVD` and `UTVD` on the triangular grid, and `UTVD` for the step wave on the Voronoi grid, differences also grow with time, because the limiter
switches on and off behind the front. These seven cases are compared over the first 100 of their 300 seconds, about 100 time steps.
Over the full 300 seconds the largest difference in `:double` is 4.6e-5 of the largest concentration (sine wave, `UTVD`) and at most 4.8e-7
in the others. Two runs of MODFLOW 6 with different closures of the linear solver (`INNER_RCLOSE` absolute, or relative to the first residual) also differ by 4.6e-5 in that case, and with the second one
ModflowGPU agrees to 2.1e-7 over the full time in all seven cases.
In `:single` the difference over the full time is up to 5.2e-2 (step wave, `UTVD`, on the triangles) and 2.2e-4 on the Voronoi grid.

### Feature test models

Some features are not used by any of the models above. They are compared with MODFLOW 6
in the test suite on small models of their own (in `test/models` of the repository, run
with MODFLOW 6 when the test runs), with the same criteria, on the CPU and ROCm backends
(ROCm against CPU: at most 9.5e-7 m in `:single`, identical in `:double`); these models are
not in the table above.

| Feature | Models (test group) | max \|Δh\| (m), `:double` | max \|Δh\| (m), `:single` |
| :-- | :-- | --: | --: |
| Horizontal flow barriers (HFB6) | `hfb_vhfb` (MODFLOW 6 autotest `test_gwf_vhfb.py`: vertical barriers between convertible layers) with its `NEWTON` and logarithmic averaging cases; `hfb_disu` (autotest `test_gwf_disu_hfb_idomain.py`: DISU with `IDOMAIN`); `hfb_conv` (convertible DIS, barriers changing between stress periods) and its `NEWTON` case; `ex-gwf-u1disv` with a line of barriers (DISV); `disu_staggered` with barriers on staggered DISU connections, and its `NEWTON` case (`hfb`) | 2.8e-8 | 8.0e-5 |
| Time-varying K and storage (TVK6, TVS6) | `tvk01` to `tvk06ts` (MODFLOW 6 autotests `test_gwf_npf_tvk01.py` to `tvk06.py`: `K`, `K33` changes per stress period on DIS and DISV, `K33` not given in NPF, a time series); `tvs01` to `tvs05` (autotest `test_gwf_sto_tvs01.py`: one convertible cell with `NEWTON`, `SS` and `SY` changes, a time series, `DISABLE_STORAGE_CHANGE_INTEGRATION`); `tv_conv` (convertible DIS with transient periods of several steps: TVK with a time series and `K33OVERK`, TVS of confined and convertible cells) with its `NEWTON` and `DISABLE_STORAGE_CHANGE_INTEGRATION` cases (`tv`) | 1.0e-9 | 1.9e-4 (heads of 3000 m in `tvs01`; 1.2e-6 in the others) |
| Ghost-node correction (GNC6) | `gnc_disv` (a nested grid in one DISV model: 90 m cells, the centre block refined 3 × 3, one GNC record per coarse–fine connection, steady and transient periods) and `gnc_disu` (the same grid as DISU); `gnc_lgr` (a parent and a refined child DIS model, GNC6 on the GWF–GWF exchange, like `ex-gwf-lgrv-lgr`); each implicit and `EXPLICIT` (`gnc`) | 1.9e-11 | 2.2e-6 |
| XT3D and GNC6 with convertible cells, `NEWTON`, HFB6 and TVK6 | `xt3dnr_cont`, `xt3dnr_conv` and its standard-formulation case (MODFLOW 6 autotest `test_gwf_xt3d_newton_upstream.py`: rotated anisotropy, `NEWTON`); `xt3d_conv` (convertible DIS with `REWET`, a cell that dries and rewets) with its `NEWTON` and `RHS` cases; `gnc_disv` with `XT3D` instead of GNC6 and a convertible layer, with and without `NEWTON` (DISV); `hfb_conv` with `XT3D` and its `NEWTON` case; `test/models/xt3d` with HFB6 (confined, `ANGLE1`–`ANGLE3`); `tv_conv` with `XT3D`; `gnc_disv` with a convertible layer: implicit, `EXPLICIT`, `NEWTON`, with HFB6 and with TVK6; `gnc_disv_dry` and its `EXPLICIT` case (a contributing cell that dries: MODFLOW 6's `HDRY` in the matrix), both also with ATS6 (`gnc_disv_dry_ats`: dried in a failed try, its old head) (`xt3d_var`) | 1.4e-9 | 2.2e-6 |
| Several models with convertible cells, `REWET` and `NEWTON`; several solutions | `ifmod_newton`, `par_newton` (MODFLOW 6 autotests `test_gwf_ifmod_newton.py`, `test_par_gwf_newton.py` serially: a reference model and the same grid split into two models, `NEWTON`, the exchange without and with `NEWTON`); `ifmod_rewet` and a variant with positive `WETDRY` (`test_gwf_ifmod_rewet.py`); `rewet_exchange` (a dry model rewetted across the exchange); `ifmod_mult_exg` (`test_gwf_ifmod_mult_exg.py`: two exchanges between the same models, one with `XT3D`); `disu_noverts_*` (`test_par_gwf_disu_noverts.py` serially: DISU models with and without vertices) and `disu_xt3d_all`; `two_solutions` and `two_solutions_mxiter` (two IMS solutions in one solution group, `MXITER` 1 and 2) (`multimodel`) | 2.0e-8 | 1.2e-4 |
| Models of one solution with different `NEWTON` and NPF options | `ifmod_newton_mixed`, `par_newton_mixed` (a right model without `NEWTON`; exchange without and with `NEWTON`), `ifmod_newton_mixed_sto` (with STO6); `rewet_exchange_mixed` (cell averaging, `THICKSTRT`, `REWET` per model); `vertical_exchange`, `vertical_exchange_cv` (stacked models, `PERCHED`, `VARIABLECV` per model and on the exchange); `ptc_zero_first`, `ptc_zero_last` (the PTC factor model by model); `exchange_keephead` (ATS6) (`multimodel`) | 1.2e-8 | 8.5e-5 |
| Adaptive time stepping (ATS6) | `ats01`, `ats02`, `ats03` (MODFLOW 6 autotests `test_gwf_ats01.py` to `ats03.py`: step growth and a failed step retried, convertible cells with time series, three retries ending the run, as MODFLOW 6 does); `ats02_retry` (retries with cells that rewet in the failed tries) and `ats02_dry` (`:double`; without `REWET`: cells dried in a failed try keep their head); `ats03_f32` (ats03 with closures above the Float32 floor, two retries; the `:single` case of ats03); `ats04` (periods with and without ATS, `DT0` 0, time series, OC `FIRST`, `LAST`, `FREQUENCY`, `STEPS`); the same step sequence and retries as MODFLOW 6 (ats) | 6.0e-7 | 7.1e-6 |
| Integers written as reals | `int_reals` (dimensions, options, block headers, list records and observation cellids such as `3.7` or `1e0`, read truncated as MODFLOW 6 6.8.2 does); `missing_values` (`input_lists`) | 6.8e-11 | 2.0e-8 |

## Large models: the Indus basin and the global 5′ model

ModflowGPU was built for coupled runs with a hydrological model, so it was also compared
with MODFLOW 6 on the models it was made for. These comparisons use the coupling
quantities (baseflow to rivers and capillary rise) as well as heads, with tight closures
(`INNER_RCLOSE` 1e-8, as MODFLOW 6 does not converge at 1e-10 on these models), on the
ROCm backend (on the Indus the CPU backend gives the same digits).

**Indus basin** (204 × 180 cells in 2 layers; RIV, DRN, RCH, EVT, CHD, STO; three monthly
stress periods, and 31 daily ones), against MODFLOW 6.3.0 (the version the coupling uses).
Flows are the largest difference relative to the largest value in the domain:

| Preset | Periods | max \|Δh\| (m) | Baseflow | Capillary rise |
| :-- | :-- | --: | --: | --: |
| `:double`, `:mixed` | monthly | 6.9e-11 | 2.2e-12 | 6.4e-14 |
| `:double`, `:mixed` | daily | 3.5e-11 | 1.5e-12 | 4.1e-13 |
| `:single` | monthly | 4.6e-5 | 1.8e-6 | 1.8e-7 |
| `:single` | daily | 1.9e-5 | 3.1e-6 | 2.9e-7 |

**Global 5′ model** (3 675 450 active cells: the land south of 60° N, with constant heads
at sea level along the coast; 31 daily steps driven by recorded output of the hydrological
model), against MODFLOW 6.3.0:

| Preset | max \|Δh\| (m) | Baseflow | Capillary rise | Budget terms per day |
| :-- | --: | --: | --: | --: |
| `:double`, `:mixed` | 4.4e-11 | 3.6e-12 | 5.3e-12 | 1.3e-12 relative |
| `:single` | 2.5e-5 | 1.2e-5 | 3.9e-6 | 1e-6 relative |

Per day MODFLOW 6 needed 7 outer and 14–15 inner iterations; ModflowGPU 7 and 15 (5 and
9 in `:single`).

At production closures (`OUTER_DVCLOSE` of 5 m) MODFLOW 6 stops up to 1.9 m from its own
tight-closure heads on monthly Indus periods, while ModflowGPU stops within 1e-5 m of
them. The two programs then differ visibly, and the difference is MODFLOW 6 stopping
early, not a difference in the equations. With daily periods at the same closure both
stop about 0.15 m from the tight heads, and agree with each other to 1e-6 m.

## Check it yourself

Run MODFLOW 6 and ModflowGPU on the same simulation and compare the output files with
the readers of ModflowGPU, which read the files of both programs. Use tight closures in
the IMS file of both runs (or pass `closures` to [`run_simulation`](@ref)) if you want to
compare the equations rather than the stopping points.

```julia
using ModflowGPU

simdir = "path/to/simulation"          # MODFLOW 6 has run here: model.hds, model.cbc, model.lst
r = run_simulation(simdir; backend = select_backend("auto"), outdir = mktempdir())

# Heads: the largest difference over all saved steps
ours, mf6 = open_head_file(r.head_file), open_head_file(joinpath(simdir, "model.hds"))
dh = maximum(maximum(abs.(read_head(ours, k) .- read_head(mf6, k))) for k in 1:length(mf6))

# A package's flows in the last saved step
a, b = open_budget_file(r.budget_file), open_budget_file(joinpath(simdir, "model.cbc"))
ia = last(ModflowGPU.find_budget_records(a; text = "RIV"))
ib = last(ModflowGPU.find_budget_records(b; text = "RIV"))
dq = maximum(abs.(read_budget(a, ia).q .- read_budget(b, ib).q))

# The listing budget tables: rate in and out per package, and the percent discrepancy
ModflowGPU.listing_rates(r.listing_file, "RIV"), ModflowGPU.listing_rates(joinpath(simdir, "model.lst"), "RIV")
[t.rate_percent_discrepancy for t in read_listing_budgets(r.listing_file)]
```

Dry cells hold the same `HDRY` value in both head files; leave them out of the
difference. The readers are described on [Output files](../api/output.md):
[`open_head_file`](@ref), [`read_head`](@ref), [`open_budget_file`](@ref),
[`find_budget_records`](@ref ModflowGPU.find_budget_records), [`read_budget`](@ref), [`read_listing_budgets`](@ref),
and [`listing_rates`](@ref ModflowGPU.listing_rates).
