# Phase 12: Streams, lakes, wells and the unsaturated zone, Milestone H

Task cards for this phase of [PLAN.md](../../../PLAN.md). Read PLAN.md sections 1–4 and 6
first: section 3.10 has the architecture, 4.2 the criteria, 4.3 the use cases.

Size: S ≈ < 1 day of agent work, M ≈ 1–3 days, L ≈ > 3 days. Fortran files are under
`reference/modflow6/src/`; `gwf-*.f90` files are in `Model/GroundWaterFlow/`. The rules at the
top of [phase9.md](phase9.md) apply here too. Example names are short: `sfr-p01` is
`reference/mf6examples/ex-gwf-sfr-p01`; autotest `gwf_maw01` is
`reference/modflow6/autotest/test_gwf_maw01.py`.

This phase adds the packages MODFLOW 6 calls "advanced": SFR (streams), LAK (lakes), MAW
(multi-aquifer wells), UZF (unsaturated zone) and MVR, which moves water between them. Then it
adds the packages that carry solute and heat through them.

**What to expect**
- These are the largest packages of MF6: SFR, LAK, MAW and UZF are 2,900 to 6,600 lines each.
- The GPU gain is in the aquifer. A few hundred stream reaches or one lake are too little work
  for a GPU, so the aim there is that they do not slow the model down. UZF is different: it has
  up to one column per surface cell, and the columns are independent.
- T12.0–T12.7 need nothing from phases 9–11, apart from the autotest script of T9.0 and the tool of
  T9.24. They can move forward if the owner wants them earlier; part 2 of T12.5 then waits for T9.14 and T10.6.

**Rules for every card of this phase** (from the retrospective of phase 9)
- **State.** A flow step can be repeated from its start: by ATS, and since T9.20 with another preconditioner. Everything a package
  carries from step to step (stages, well heads, storage, waves, water in the mover) must be restored then. Test
  that a forced repeat is bitwise equal to a run that takes the second preconditioner from the start (as in the review of T9.20).
- **Random models.** Add the package to the families of T9.24, with NEWTON, drying cells, several models and ATS, and
  with ordinary closures, also for the package's own settings.

**Which cards an example needs** (all need T12.0; all run with mf6 6.8.2)

| Examples | Needs |
| --- | --- |
| `maw-p01a`, `p01b`, `p02`, `p03b`, `maw-collector-a`–`c`, `hwell-b` | T12.1 |
| `sfr-p01` | T12.2 |
| `sfr-pindersauera`, `-b` | T12.2, T12.3 (STORAGE) |
| `lak-p01` | T12.4 |
| the flow part of `ex-gwt-synthetic-valley` | T12.2, T12.4 |
| `lak-p02` | T12.2, T12.4, T12.7 |
| `drn-p01a`, `drn-p01b`, `sagehen` | T12.2, T12.6, T12.7 |
| `sfr-p01b` | T12.2, T12.4, T12.6, T12.7 |
| `ex-gwf-lgr` (two models) | T12.2, T12.7 |
| `ex-gwt-prudic2004t2`, `ex-gwt-mt3dsupp82`, `ex-gwt-uzt-2d-a`, `-b` | T12.9 |
| `ex-gwe-danckwerts` | T12.10 |

---

**T12.0 Input and reference runs (M).** Depends: nothing (T9.0 for the autotest script, T9.24 for the random models).
- Read: `gwf-sfr.dfn`, `gwf-lak.dfn`, `gwf-maw.dfn`, `gwf-uzf.dfn`, `gwf-mvr.dfn`,
  `utl-sfrtab.dfn`, `utl-laktab.dfn`; the `*_source_*` and `*_check_*` routines of each package.
- Deliver: definitions, specs and loader for the five packages, with their table files, time
  series and MF6's checks and messages; the inventory (tier, `requires`) and `tight` reference
  runs of the examples above; autotest inputs. The engine still rejects the packages.
- Note: each package has its own closure settings (for example MAXIMUM_STAGE_CHANGE). The
  `tight` runs must tighten those too.
- Random models: a first generator per package for the tool of T9.24, with mf6 against itself (other closures, input changed by
  1e-14). This shows before any code is written where mf6's own results are undetermined, and so which criteria are
  realistic for stages, well heads and waves.
- Done when: all examples and autotest inputs load, and invalid input gives MF6's messages.

**T12.1 Extra unknowns in the matrix, and MAW6 (L).** Depends: T12.0.
- Read: `gwf-maw.f90` (`maw_ac`, `maw_mc`, `maw_fc`, `maw_fn`, `maw_nur`, `maw_cc`,
  `maw_calculate_satcond`, `maw_calculate_conn_terms`, `maw_calculate_wellq`).
- Deliver:
  1. Rows and columns for package unknowns after the cells of a model: matrix structure,
     colouring for the preconditioner, residual, convergence and scaling. The bitwise results of
     models without such packages must not change. `:auto` uses five preconditioners by now (MC-ILU0 with its red–black
     colouring, AMG, the direct solve of rows of cells, and for transport ILU0 in natural order and Jacobi; T9.18–T9.23). Each must handle such rows or be
     left out for them on purpose: a well with many cells breaks the red–black colouring, and a row of cells with a well is no longer a chain.
  2. MAW with all conductance equations (CONDEQN), well storage, flowing wells, rate scaling,
     shut-off and head limits, FLOW_CORRECTION, NON_VERTICAL_WELLS, Newton terms, head and
     budget files and observations.
- Precision: a well head is an offset from a reference, like a cell head (PLAN.md section 3.7).
- Use cases: the eight MAW examples; autotests `gwf_maw01`–`gwf_maw12`, `gwf_maw_lowk`,
  `gwf_maw_nonvertical_extent`, `gwf_maw_obs`, `gwf_ts_maw01`.
- Done when: they meet the head and budget criteria of PLAN.md section 4 on both backends.

**T12.2 Streamflow routing (SFR6) (L).** Depends: T12.0.
- Read: `gwf-sfr.f90` (`sfr_fc`, `sfr_solve`, `sfr_calc_qman`, `sfr_calc_qgwf`, `sfr_calc_div`,
  `sfr_cc`), `Model/ModelUtilities/SfrCrossSectionManager.f90`, `SfrCrossSectionUtils.f90`.
- MF6 solves the reaches one by one, upstream first, inside each outer iteration.
- Deliver: reaches grouped in levels, where a level depends only on earlier ones, and one kernel
  launch per level. A small network runs as one kernel or on the host, whichever is faster
  (measure). Rating by Manning with rectangular and irregular cross sections, diversions,
  rainfall, evaporation, runoff, inflow, STATUS (active, inactive, simple), reaches without a
  cell, Newton terms, stage and budget files, observations.
- Networks with loops have no such order: use MF6's reach order and MAXIMUM_PICARD_ITERATIONS.
- Use cases: `sfr-p01`; autotests `gwf_sfr_diversion`, `gwf_sfr_evap`, `gwf_sfr_reorder`,
  `gwf_sfr_npoint01`–`03`, `gwf_sfr_inactive01`/`02`, `gwf_sfr_tbedk`,
  `gwf_sfr_unconnected_reach`, `gwf_sfr_gwdischarge`, `gwf_ts_sfr01`, `gwf_ts_sfr02`.
- Done when: they meet PLAN.md section 4, with stages compared like heads.

**T12.3 Kinematic-wave storage in SFR (M).** Depends: T12.2.
- Read: `gwf-sfr.f90` (`sfr_dt`, `sfr_calc_celerity`, `sfr_precompute_tvd`, `sfr_ad`).
- Deliver: STORAGE, the TVD terms, and ATS_COURANT through the ATS code of T6.16.
- Use cases: `sfr-pindersauera` and `-b`; autotests `gwf_sfr_kinematic01`,
  `gwf_sfr_kinematic_ats`, `gwf_sfr_kinematic_surge`, `gwf_sfr_tvd`, `gwf_sfr_tvd_confluence`.
- Done when: they meet PLAN.md section 4.

**T12.4 Lakes (LAK6) (L).** Depends: T12.0; T12.2 for models with both.
- Read: `gwf-lak.f90` (`lak_fc`, `lak_fn`, `lak_solve`, `lak_solve_single`, `lak_bisection`,
  `lak_calculate_conn_conductance`, the outlet routines, `lak_cc`).
- Deliver: the default formulation, in which each lake stage is solved by itself within an outer
  iteration. Vertical, horizontal and embedded connections, stage tables, outlets (SPECIFIED,
  MANNING, WEIR), rainfall, evaporation, runoff, withdrawal, SURFDEP, STATUS, Newton terms,
  stage and budget files, observations. Sums over a lake's connections use the node→record map
  idea of PLAN.md section 3.4, not atomics.
- Use cases: `lak-p01`, the flow part of `ex-gwt-synthetic-valley` (DISV, SFR and LAK); autotests
  `gwf_lak_bedleak`, `gwf_lak_status`, `gwf_lak_et_rch`, `gwf_lak_wetlakbedarea01`/`02`,
  `gwf_lak_multi_table`, `gwf_lakobs01`/`02`, `gwf_ts_lak01`, `gwf_ats_lak01`.
- Done when: they meet PLAN.md section 4, with stages compared like heads.

**T12.5 Implicit lakes; density and viscosity in SFR, LAK and MAW (M).** Depends: T12.1, T12.2, T12.4, T9.14,
T10.6 (the last two for part 2 only).

Part 1, implicit lakes:
- Read: `gwf-lak.f90` (`lak_ac`, `lak_mc`, `lak_nur`), `submodules/gwf-lak-implicit.f90`.
- Deliver: the IMPLICIT option, which makes each lake stage an unknown of the matrix (T12.1).
- Use cases: autotests `gwf_lak_implicit`, `gwf_lak_implicit_existing`, `gwf_lak_implicit_dev`.

Part 2, density and viscosity (was T12.8):
- From T9.14: BUY6 with GNC6 stops with an error, where mf6 runs; about 150 lines (estimate). Refined coastal grids need it, as BUY6 does not go with XT3D. If a user needs it, do it earlier.
- Read: the `*_activate_density`, `*_activate_viscosity` and `*_calculate_density_exchange`
  routines of the three packages.
- Use cases: autotests `gwf_buy_sfr01`, `gwf_buy_lak01`/`02`, `gwf_buy_maw01`, `gwf_vsc03_sfr`,
  `gwf_vsc04_lak`, `gwf_vsc06_maw`.
- Done when: both parts meet PLAN.md section 4.

**T12.6 Unsaturated zone flow (UZF6) (L).** Depends: T12.0.
- Read: `gwf-uzf.f90` (`uzf_solve`, `uzf_fc`, `uzf_fn`, `uzf_ad`, `uzf_cc`),
  `Model/ModelUtilities/UzfCellGroup.f90`, `UzfEtUtil.f90`.
- MF6 follows wetting fronts ("waves") down each column of UZF cells.
- Deliver: one work item per column, which handles its cells from top to bottom, with a fixed
  number of waves per cell (NWAVESETS) and MF6's error when that is too few. The wave state is
  restored in each outer iteration, as MF6 does. ET options, LINEAR_GWET and SQUARE_GWET, surface
  seepage, rejected infiltration, Newton terms, water-content and budget files, observations.
- Precision: small differences decide when waves merge. If `:single` takes another path than
  `:double`, compare totals instead, and record it in `docs/dev/precision.md`.
- Use cases: autotests `gwf_uzf01`–`gwf_uzf05`, `gwf_disv_uzf`, `gwf_uzf_gwet`, `gwf_uzf_surfdep`,
  `gwf_uzf_wc_output`, `gwf_ts_uzf01`. Size: UZF on every land cell of the synthetic `indus` and
  `global5m` models.
- Done when: they meet PLAN.md section 4, and time and memory at `global5m` are reported.

**T12.7 Water mover (MVR6) (M).** Depends: T12.2, T12.4, T12.6 (and T12.1 for MAW).
- Read: `gwf-mvr.f90`, `Model/ModelUtilities/Mover.f90`, `PackageMover.f90`,
  `Exchange/GwfExchangeMover.f90`.
- Deliver: MOVER in WEL, DRN, RIV, GHB, SFR, LAK, MAW and UZF, with the four mover types (FACTOR,
  EXCESS, THRESHOLD, UPTO); movers between the models of an exchange; MF6's rule of at least two
  outer iterations; mover budgets.
- Use cases: `drn-p01a`, `drn-p01b`, `lak-p02`, `sfr-p01b`, `ex-gwf-lgr`, `sagehen` (3375 UZF
  cells, 213 reaches; the slowest, 129 s in mf6); autotests `gwf_mvr01`, `gwf_multimvr`,
  `gwf_exgmvr01`/`02`.
- Done when: all flow examples of this phase meet PLAN.md section 4.

**T12.8 Density and viscosity in SFR, LAK and MAW.** Merged into T12.5 on 2026-12-27: both are small additions to the finished packages.

**T12.9 Solute in streams, lakes, wells and the unsaturated zone (L).** Depends: T12.7, T9.6,
T9.7, T9.11.
- Read: `Model/TransportModel/tsp-apt.f90` (`apt_ac`, `apt_mc`, `apt_fc_expanded`), `tsp-mvt.f90`;
  `Model/GroundWaterTransport/gwt-sft.f90`, `gwt-lkt.f90`, `gwt-mwt.f90`, `gwt-uzt.f90`.
- Deliver: the shared core, in which each reach, lake, well or UZF cell adds a row to the
  transport matrix (T12.1), then SFT, LKT, MWT, UZT and MVT on it; flows from memory or from the
  packages' budget files (FMI6); concentration and budget files; observations.
- From T9.10: MVT6 on a GWT6-GWT6 exchange.
- From T9.2: the budget files of these packages in FMI6 give an `MF6UnsupportedError` until this
  card.
- Use cases: `ex-gwt-prudic2004t2`, `ex-gwt-mt3dsupp82`, `ex-gwt-uzt-2d-a` and `-b`; autotests
  `gwt_sft01`, `gwt_sft03`, `gwt_lkt01`–`gwt_lkt04`, `gwt_mwt01`/`02`, `gwt_uzt01`,
  `gwt_mvt01`–`gwt_mvt05`, `gwt_prudic2004t2fmi`.
- Done when: they meet PLAN.md section 4.2.

**T12.10 Heat in the same packages (M).** Depends: T12.9, T10.2.
- Read: `Model/GroundWaterEnergy/gwe-sfe.f90`, `gwe-lke.f90`, `gwe-mwe.f90`, `gwe-uze.f90`.
- Deliver: SFE, LKE, MWE, UZE and MVE on the core of T12.9, with conduction through the bed or
  well wall.
- Use cases: `ex-gwe-danckwerts`; autotests `gwe_sfe_strmbedcond`, `gwe_lke_conduction`,
  `gwe_mwe_conduction`, `gwe_uze00`, `gwe_mve`, and `gwe_drycell_cnd4`.
- Done when: they meet PLAN.md section 4.2.

**T12.11 Interfaces, performance, user manual and gallery (M).** Depends: T12.3, T12.5, T12.10.
- Deliver: stepping addresses as in libmf6 (autotests `gwf_libmf6_sfr01`, `_lak01`, `_maw01`,
  `_uzf01` show which are used), builder functions, `write_simulation`; benchmarks of `sagehen`,
  `ex-gwt-synthetic-valley` and UZF at `global5m` against serial mf6, with the share of time in
  each package; supported packages, differences, results; gallery pages for `sfr-p01`, `lak-p02`,
  `maw-p01` and `sagehen`.
- Done when: the numbers are in `benchmark/results/` and the docs build has no warnings. The
  owner then declares Milestone H.
