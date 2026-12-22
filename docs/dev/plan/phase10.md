# Phase 10: Groundwater Energy (GWE), Milestone F

Task cards for this phase of [PLAN.md](../../../PLAN.md). Read PLAN.md sections 1–4 and 6
first: section 3.8 has the architecture, 4.2 the criteria, 4.3 the use cases.

Size: S ≈ < 1 day of agent work, M ≈ 1–3 days, L ≈ > 3 days. Fortran files are under
`reference/modflow6/src/`. The rules at the top of [phase9.md](phase9.md) apply here too.
Example names are short: `barends` is `reference/mf6examples/ex-gwe-barends`; autotest `cnd` is
`reference/modflow6/autotest/test_gwe_cnd.py`.

GWE solves the transport equation for temperature. It reuses the flow field, advection, SSM,
SPC6, output, budgets and stepping of phase 9. New are energy storage (water and solid), heat
conduction, and cells that stay active when they are dry.

**Which cards an example needs**

| Examples | Needs |
| --- | --- |
| `ates`, `barends`, the energy part of `ex-gwe-prt` | T10.2 |
| `bhe`, `geotherm`, `radial-slow` | T10.2, T10.3 (ESL) |
| `ex-gwe-vsc` | T10.6 |

---

**T10.1 Input, energy storage and first runs (EST6, CTP6) (M).** Depends: T9.4, T9.6, T9.7,
T9.8, T9.11.
- Read: `gwe-*.dfn`, `exg-gwfgwe.dfn`; `Model/GroundWaterEnergy/gwe.f90`, `gwe-est.f90`,
  `gwe-ctp.f90`; `Exchange/exg-gwfgwe.f90`; `Model/ModelUtilities/GweInputData.f90`.
- Deliver: definitions, specs, loader and checks for GWE6 and GWF6-GWE6; EST (storage in water
  and solid, zero-order production and decay in both, latent heat as MF6 uses it); CTP with
  time series; advection, SSM and SPC6 through the core with `eqnsclfac` = ρw·cpw; dry cells
  stay active (`idryinactive = 0`); temperature output; builder functions.
- Precision: store temperatures as offsets from a reference per cell, if measurements show
  that `:single` needs it. Confirm the criteria of PLAN.md section 4.2 for temperature.
- From T9.1 and T9.2: the loaders of ADV, SSM, FMI, IC and OC take the component name; the GWE
  spec goes next to `GwtSpec`. The tests of unsupported models use GWE6 and must move on. GWE
  does not call `set_active_status!` (`TransportModel` calls it since T9.3).
- Use cases: autotests `decay01`, `decay02`, `ssm01`–`ssm03`, `fmi01`, `obs`, `bad_input`; and
  a pure advection run that equals the matching GWT run when the solid stores no heat.
- Done when: they meet section 4.2 on both backends.

**T10.2 Conduction and dispersion (CND6) (M).** Depends: T10.1.
- Read: `Model/GroundWaterEnergy/gwe-cnd.f90` (`calcdispellipse`, `calcdispcoef`).
- Deliver: KTW, KTS and the dispersivities, with XT3D (default), XT3D_OFF and XT3D_RHS, on the
  dispersion code of T9.5 and T9.6. Cells that are partly saturated or dry conduct heat too.
- Port as it is: in 6.8.2 `calcdispcoef` takes `ibdgwfsat0` as the saturation. Compare on a
  partly saturated model before relying on the formula in the manual.
- Use cases: `barends` (also against its analytical solution), `ates` (127 periods, flow in
  memory, storage and wells), the energy part of `ex-gwe-prt`; autotests `vs_gwt`, `cnd`,
  `stallman`, `drycell_cnd0`–`drycell_cnd2`.
- Done when: they meet section 4.2, and `vs_gwt` gives the same field from GWE and GWT.

**T10.3 Energy sources (ESL6) (S).** Depends: T10.2.
- Read: `Model/GroundWaterEnergy/gwe-esl.f90`.
- Deliver: ESL with time series, observations and stepping addresses.
- Use cases: `bhe` (borehole heat exchangers), `geotherm` (DISV 18,815 cells), `radial-slow`
  (DISV 19,981 cells); autotests `esl01`, `esl02`, `esl_analyt_sln`.
- Done when: they meet section 4.2.

**T10.4 GWE–GWE exchanges (M).** Depends: T10.2, T9.10.
- Read: `Exchange/exg-gwegwe.f90`, `Model/Connection/GweGweConnection.f90`,
  `GweInterfaceModel.f90`.
- Deliver: GWE6-GWE6 on the exchange code of T9.10, and MF6's error for models with a
  different DENSITY_WATER.
- Use cases: autotests `gwegwe_exchng_with_comp2gwt`, `split_analyt`.
- Done when: a split model equals the single model within section 4.2.

**T10.5 Interfaces, performance, user manual and gallery for GWE (M).** Depends: T10.3, T10.4.
- Deliver: stepping, BMI and `write_simulation` for GWE where T10.1–T10.4 left gaps; benchmarks
  of `radial-slow`, `geotherm`, a refined `ates` grid and groundwater temperature on
  `global5m` (synthetic temperatures), against serial mf6; supported packages, differences and
  results pages; gallery pages for `ates` and `barends`.
- Done when: the numbers are in `benchmark/results/` and the docs build has no warnings. The
  owner declares Milestone F when T10.6 is merged too.

**T10.6 Viscosity (VSC6) (M).** Depends: T10.2, T9.14.
- Why: groundwater viscosity roughly halves between 5 and 35 °C, which matters for heat storage
  and warm climates. VSC was excluded only because there was no transport model.
- Read: `Model/GroundWaterFlow/gwf-vsc.f90`, `Model/ModelUtilities/GwfVscInputData.f90`.
- Deliver: LINEAR and NONLINEAR formulation, from temperature and concentration, applied to
  conductances and to GHB, RIV and DRN; viscosity output. K then changes each step: reuse the
  time-varying K path of T6.12.
- Use cases: `ex-gwe-vsc` (two GWF, two GWT and one GWE model); autotest `buy_solute_heat`
  (with BUY).
- Docs: VSC in the supported packages, and a gallery page for `ex-gwe-vsc`.
- Done when: `ex-gwe-vsc` meets section 4.2 for heads, concentrations and temperatures.
