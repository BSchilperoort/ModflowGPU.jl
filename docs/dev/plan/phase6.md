# Phase 6: generic MF6 GWF (Milestone C)

Task cards for this phase of [PLAN.md](../../../PLAN.md). Read PLAN.md sections 1–4 and 6 for the goals, conventions, architecture and validation rules these cards refer to.

Size: S ≈ < 1 day of agent work, M ≈ 1–3 days, L ≈ > 3 days.
`‖` marks cards that can run in parallel with their siblings.

All cards need Phase 3. Dependencies inside the phase are on each card; they follow the
`requires` field of each example in `validation/examples.toml` (checked 2026-11-11).
T6.0, T6.1, T6.2a, T6.3 and T6.4 depend on no other Phase 6 card.

**T6.0 Parity on the confined lgrv examples (S) ‖ (done 2026-11-14)**
- Depends: T4.5 (no Phase 6 card).
- `ex-gwf-lgrv-gc` and `ex-gwf-lgrv-gr` have `requires = []`: ICELLTYPE 0 everywhere,
  RIV, RCHA, K33OVERK, and `-gr` is 25×183×147. The strict loader accepts them, but no
  parity test runs them. They are the only real MF6 decks with RIV and RCHA at size
  that the Milestone A engine supports (PLAN.md section 4.1).
- Deliver: both examples in the universal residual test (`test/parity/assembly_test.jl`)
  and in the run parity test (`test/parity/run_test.jl`) against
  `reference/runs/<example>/tight/`, in `:single`, `:mixed` and `:double`, with the
  default preconditioner, on CPU and rocm. If `-gr` is too slow for the default CPU
  suite, make it opt-out like hwell-a (`MFGPU_TEST_HWELL`). Add the measured numbers to
  `docs/dev/precision.md` and both examples to "Validated models" in
  `docs/dev/support_matrix.md`.
- From the T5.3 report: T5.3 (merged first) and this card both changed the Float32
  convergence test in `src/solver/picard.jl` for the same stall (a converged state whose
  first inner correction is above the fixed 1e-6 m INNER_DVCLOSE floor). T5.3 raises
  INNER_DVCLOSE to OUTER_DVCLOSE once the outer test is met and only the inner test
  fails, which also loosens the inner test when OUTER_DVCLOSE is loose. This card
  floors INNER_DVCLOSE at `eps32·max|h'|` under STRICT. Reconcile them into one rule
  that passes both the Indus coupling parity (patch 0002) and the lgrv tests.
- Done when: the section 4 heads and budget criteria pass in all three presets on CPU
  and rocm. A failure is fixed in this card if it is a bug in a supported feature, and
  otherwise reported with the missing feature named.

**T6.1 Convertible cells and rewetting (L) ‖ (done 2026-11-16)**
- Depends: no Phase 6 card.
- Read: `gwf-npf.f90` (`sat`, `THICKSTRT`, `VARIABLECV [DEWATERED]`,
  `PERCHED`, `wd` rewetting: `WETFCT`, `IWETIT`, `IHDWET`), `gwf-sto.f90` (Sy,
  convertible storage).
- Deliver: saturation-dependent conductance recomputed per outer iteration in a
  kernel (`condsat` stays constant; a per-connection saturation factor is
  applied), convertible storage, and rewetting as a per-cell kernel with a
  neighbour check, run between outer iterations as MF6 does.
- From the T2.3 review: RCH places records on the highest active cell once per period
  (`apply_period!`); MF6 redoes it in every `rch_cf` from `nodesontop`, which matters once
  IBOUND changes (dry cells). Also port the GHB input checks (`ghb_ck`: negative cond or
  multiplier, bhead below the bottom of a convertible cell). WEL `AUTO_FLOW_REDUCE` too.
- From the T2.4 review: RIV/DRN check negative conductance after the multiplier; MF6
  checks raw cond and the multiplier separately. Port the cell-bottom `*_ck` checks for
  convertible cells, and move EVT to the highest active cell when IBOUND changes.
- From the T4.5 review: the off-diagonals are rewritten only when `m.offdiag` says so
  (`src/gwf/model.jl`). Head-dependent conductance must set `m.offdiag = nothing` every
  outer iteration, or pass `offdiag = true`.
- From the T4.6 report: the period-data fast path keeps moved RCH/EVT nodes when a
  block applied with an `ibound` is followed by the same cells without one. The model
  path always passes `ibound = nothing` today; this becomes reachable once IBOUND
  changes.
- From the T6.3 merge (2026-11-16): this card owns `ex-gwf-advtidal` now. Also:
  (1) record checks (`riv_ck` etc.) on time-series values use the average over the
  period's first step, while MF6 uses the value at time 0 in period 1 and the previous
  step's average later: matters for the cell-bottom checks of this card;
  (2) `reference_rundir` (test helper) can fall back to the `relaxed` reference run:
  make that explicit per example before advtidal and maw-p03c use it;
  (3) a file named twice in TS6 FILEIN is not rejected (MF6: "Found duplicate
  time-series file name");
  (4) a package with series is restaged from the host every step, which overwrites
  device-only BOUND writes (`device_bound!`) to its other columns.
- From the T6.4 merge (2026-11-16): this card owns `ex-gwf-rad-disu` (convertible
  storage; `rad_disu_confined` is the ICONVERT 0 stand-in). (1) Its `:single` CBC
  tolerance of 5e-4 × total inflow has little headroom (a reviewer variant with 9
  excluded cells measured 7.5e-4): replace it with a bound from Float32 rounding of
  the cell flows. (2) Default MC-ILU0 + BiCGSTAB stalls on this radial grid (no fixed
  heads, nearly singular): use AMG or look at the ordering. (3) No run parity test
  covers DISU staggered horizontal connections (IHC=2): add a small one (the reviewer
  checked a 4-cell model by hand: 0 in `:double`).
- Done when: the Tier 3 examples pass parity. `ex-gwf-advtidal` also needs T6.3: it is
  owned by whichever of T6.1 and T6.3 merges last, and the first of the two leaves it
  out.

**T6.2 Newton–Raphson (L)**
- Depends: T6.1 for the Newton part: all eight Tier 4 examples require `convertible`
  cells, and the Newton terms are the derivatives of the saturation functions that T6.1
  adds. The backtracking part depends on no Phase 6 card: deliver it first on its own
  branch as **T6.2a** (S, ‖). It removes the "backtracking is not applied" warning for
  `COMPLEXITY MODERATE`/`COMPLEX` models, among them the coupling model.
- From the T6.1 merge (2026-11-16): PERCHED + VARIABLECV DEWATERED gives NaN when a
  cell sits exactly at its bottom (saturation ~1e-305, so `hwva/(sat·thk/2/K)`
  overflows); MF6 stays finite on the same input. Add a guard (floor on the
  saturation or the denominator) and a test. Reproducer (local, not committed):
  `reference/issues/T6.1-perched-dewatered-nan`. Also: `run(simdir)` writes output
  next to the inputs by default, which overwrote a reference run once; consider a
  guard against writing into `REFERENCE_DIR`.
- Read: `gwf-npf.f90` (`npf_fn`), `gwf-sto.f90` (`sto_fn`), boundary `*_fn`,
  `SmoothingFunctions.f90`, `NumericalSolution.f90` (Newton under-relaxation,
  backtracking, `UNDER_RELAXATION DBD`).
- Deliver: Newton terms (nonsymmetric → BiCGSTAB, AMG/ILU preconditioning of the
  nonsymmetric matrix), backtracking (also for non-Newton models with
  `COMPLEXITY MODERATE`/`COMPLEX`, deferred from T2.8), and `NEWTON
  UNDER_RELAXATION`.
- Done when: T6.2a: the coupling_rde COMPLEX run backtracks where MF6 does (MF6: in 3
  of 125 outer iterations, `docs/dev/precision.md`), the warning is gone, and the run
  parity tests still pass. T6.2: the Tier 4 examples pass parity.
- Docs: update `docs/src/compatibility/packages.md` (Newton options) and `compatibility/differences.md` (remove the backtracking note); adds gallery pages for `ex-gwf-bcf2ss-p02a`, `ex-gwf-bump-p01a`, `ex-gwf-bump-p01c`, `ex-gwf-capture`, `ex-gwf-nwt-p02a`, `-p03a`, `-p03b`, `ex-gwf-zaidel` (several can share a page, as on the existing bcf2ss, bump and nwt-p02 pages).
  Gallery (T8.1 rule; T8.7 is done, so this card adds the pages itself): a Literate script per
  MF6 example page in `examples/`, registered in `ExampleTools.GALLERY` (`docs/ExampleTools.jl`),
  following the T8.6/T8.7 pages (Makie figures redrawn from ModflowGPU output, comparison
  table against mf6, link to the MF6 example). Remove the card's feature from
  `ExampleTools.PLANNED`; the index build then fails until every example the card unlocks
  has a page. The docs build must stay warning-free; report its CI time.

**T6.3 Time series and time-array series (M) ‖ (done 2026-11-16)**
- Depends: no Phase 6 card.
- Read: `src/Utilities/TimeSeries/*.f90`.
- Deliver: TS6 files (`STEPWISE`, `LINEAR`, `LINEAREND`, `SFAC`) and TAS6,
  evaluated per time step on the host and copied to device `bound` arrays.
- Done when: fhb passes parity (replacing the `fhb_const` stand-in of Tier 2), and
  advtidal too if T6.1 is merged (see T6.1).

**T6.4 DISV and DISU (M) ‖ (done 2026-11-16)**
- Depends: no Phase 6 card.
- Read: `Disv.f90`, `Disu.f90`, `Connections.f90` (`disvconnections`,
  `disuconnections`, `anglex`).
- Deliver: connectivity for vertex and unstructured grids, `anglex` for the K
  ellipse, and HDS/CBC layouts for these grids.
- Done when: Tier 5 examples pass parity.

**T6.5 XT3D (L) (done 2026-11-20)**
- Depends: T6.4 for the DISV examples only (`ex-gwf-u1disv-x`, `ex-gwf-disvmesh`).
  `ex-gwf-hanix` and `ex-gwf-whirl` are DIS models and need no other Phase 6 card, so
  the card can start on DIS before T6.4 is merged.
- Read: `src/Model/ModelUtilities/Xt3dInterface.f90`, `Xt3dAlgorithm.f90`.
- Deliver: the extended connection stencil (CSR with neighbours of neighbours,
  `XT3D` and `RHS` options), formulated per cell in a kernel.
- Done when: Tier 6 examples pass parity.
- Docs: update `docs/src/compatibility/packages.md` (XT3D, RHS option); adds gallery pages for `ex-gwf-hanix`, `ex-gwf-whirl`, `ex-gwf-disvmesh`, `ex-gwf-u1disv-x` (the last may join the existing u1disv page).
  Gallery (T8.1 rule; T8.7 is done, so this card adds the pages itself): a Literate script per
  MF6 example page in `examples/`, registered in `ExampleTools.GALLERY` (`docs/ExampleTools.jl`),
  following the T8.6/T8.7 pages (Makie figures redrawn from ModflowGPU output, comparison
  table against mf6, link to the MF6 example). Remove the card's feature from
  `ExampleTools.PLANNED`; the index build then fails until every example the card unlocks
  has a page. The docs build must stay warning-free; report its CI time.

**T6.6 Multi-model solutions and GWF–GWF exchanges (L) (done 2026-11-20)**
- Depends: T6.5 for `ex-gwf-u1gwfgwf-s2`, `-s3` and `-s4` (XT3D in NPF or on the
  exchange). `-s1`, `ex-gwf-lgrv-lgr` and `ex-gwf-spbc` need no other Phase 6 card: all
  Tier 7 models are DIS, so T6.4 is not a dependency.
- Read: `src/Exchange/exg-gwfgwf.f90`, `src/Solution/NumericalSolution.f90`
  (global matrix across models), `GwfGwfConnection.f90` (interface model).
- Deliver: several GWF models in one solution, exchanges with `CDIST`, `ANGLDEGX`,
  `IHC`, `XT3D` on the exchange, and a self-exchange (spbc).
- Done when: Tier 7 examples pass parity.
- From T6.5 (merge d6592ba): XT3D is per model (`GwfModel.scsr` extended stencil,
  `Xt3dNpf`); XT3D across GWF-GWF exchanges needs a global stencil across models.
  Still unported: XT3D with convertible cells/Newton, TVK, HFB. The XT3D RHS outer-count
  gap (hanix 409 vs MF6 183) is probably inner-solve accuracy; correct the explanation
  in differences.md. Refresh the parity.toml header at the next full collection.
- From T6.7 (merge fe162b9): read OBS6 on GWF-GWF exchanges (`gwf_gwf_rp_obs`,
  bd_obs); the OBS engine is in src/input/obs.jl and src/output/obs.jl.
- Still open after the T6.6 merge (no card owns them): multi-model runs are confined
  only (convertible/ICONVERT/NEWTON rejected), one solution, no GNC6/MVR6 on exchanges,
  no XT3D exchange next to DISU without vertices; exchange PRINT_FLOWS tables not
  written; builder and write_simulation without exchanges; strict=false with several
  solutions gives ArgumentError; no unit test for FLOW-JA-FACE-CHD on exchange cells.
- Docs: update `docs/src/compatibility/packages.md` (multi-model solutions, GWF-GWF exchanges) and `docs/src/coupling/stepping.md` (addresses of several models); adds gallery pages for `ex-gwf-lgrv-lgr`, `ex-gwf-spbc`, `ex-gwf-u1gwfgwf-s1` to `-s4` (`-s2` to `-s4` need T6.5 too: if T6.5 is not merged yet, keep those three planned and leave them to T6.5). The plot helpers must draw several models on one figure.
  Gallery (T8.1 rule; T8.7 is done, so this card adds the pages itself): a Literate script per
  MF6 example page in `examples/`, registered in `ExampleTools.GALLERY` (`docs/ExampleTools.jl`),
  following the T8.6/T8.7 pages (Makie figures redrawn from ModflowGPU output, comparison
  table against mf6, link to the MF6 example). Remove the card's feature from
  `ExampleTools.PLANNED`; the index build then fails until every example the card unlocks
  has a page. The docs build must stay warning-free; report its CI time.

**T6.7 OBS for GWF heads and flows (S) (done 2026-11-20)**
- Depends: T6.3 for fhb; T6.1 and T6.3 for advtidal; T6.1 and T6.4 for rad-disu
  (DISU with convertible storage). The OBS code itself can be written and unit-tested
  on the Milestone A models before those cards.
- Deliver: `HEAD`, `DRAWDOWN`, `FLOW-JA-FACE` and package observations, written
  as CSV like MF6.
- From the T6.4 merge: `write_simulation` and the BMI grid x/y support DIS only; GRB
  files are read but not written; DATA-SPDIS is not written for any grid.
- From the T6.1 merge: (1) record checks (`riv_ck` etc.) on time-series values use the
  average over the period's first step; MF6 uses the value at time 0 in period 1 and
  the previous step's average later. (2) A package with time series is restaged from
  the host every step, and `move_to_highest_active!` restages RCH/EVT when IBOUND
  changes: both overwrite device-only BOUND writes (`device_bound!`); needs a partial
  restage. (3) The `:single` cell-by-cell budgets of advtidal, maw-p03c and rad-disu
  are not verified (`docs/dev/precision.md`). (4) Cell-conversion messages are not written
  to the listing.
- Done when: observation files of advtidal, fhb and rad-disu match within
  tolerance.
- Still open after the T6.7 merge (fe162b9): the T6.4 and T6.1 items above; also
  `write_simulation` rejects OBS6, `_obs_plan!` reallocates device buffers every period,
  and observations are written only with `write_output` (none in BMI/stepping runs
  without output). No card owns these yet.
- Docs: update `docs/src/compatibility/packages.md` (OBS) and `docs/src/getting_started.md` (CSV observation output); adds the observation output (CSV time series against mf6's) to the existing gallery pages `ex-gwf-fhb`, `ex-gwf-advtidal` and `ex-gwf-rad-disu`.

**T6.8 Parallel test runner (S)**
- Depends: no Phase 6 card (tooling). Added 2026-11-18 at the owner's request; schedule
  it after T6.2 merges, because it changes `test/runtests.jl`, which every card uses.
- Why: `test/runtests.jl` runs all groups in one Julia process, one file after another.
  The full CPU suite takes about 22 minutes locally and used one of 16 cores (about
  100 % CPU, machine 78 % idle, measured 2026-11-18 during the T6.2 run).
- Measure first: wall time per test group (CPU, and rocm for the GPU groups) on main,
  and the peak memory of one test process. Write the numbers into the card report.
- Deliver: an opt-in parallel mode, e.g. `MFGPU_TEST_JOBS=N` (unset or 1 = today's
  serial run, so `Pkg.test()` and every existing command keep working). The driver
  starts N Julia worker processes; each runs a bin of groups through the existing
  `MFGPU_TEST_GROUPS` filter, with bins balanced by the measured times. Results and
  failures of every worker are reported, and the run fails if any worker fails.
  Either a small hand-written driver or ParallelTestRunner.jl; choose by simplicity and
  how well its output reads, and say why.
  - If one group dominates (likely `run` or `assembly`), split it by model with the
    `MFGPU_TEST_MODELS` filter (added in T6.2) so it does not set the floor.
  - Check that tests do not write to shared fixed paths (output next to inputs,
    fixed temp names, the libmf6 oracle's copies) and fix any that do.
  - GPU run: workers share one GPU (16 GB); choose a safe default N for rocm (may be
    lower than for CPU) and check memory.
  - CI (4-core GitHub runners): use 2–3 jobs in `test.yml` if it is faster there;
    measure on the first push.
- Done when: the parallel run gives the same test counts and results as the serial run
  on CPU and rocm, its wall time is reported against the serial time (local and CI),
  and CLAUDE.md "Commands" plus the developer page list the new variable.

**T6.9 Phase 6 open issues (M)**
- Depends: T6.1–T6.7 (all merged). Added 2026-11-20 at the owner's request: bundles the
  issues left open by the Phase 6 merges (see "Still open" notes in T6.6 and T6.7).
- Part A (this card, in this order; WIP commit per item):
  1. Partial restage (from T6.1): time-series packages restaged every step and
     `move_to_highest_active!` restaging RCH/EVT overwrite device-only BOUND writes
     (`device_bound!`); restage only the host-owned columns/records.
  2. Record checks on time-series values (from T6.1): use MF6's value (time 0 in
     period 1, previous step's average later), not the first step's average.
  3. Cell-conversion messages in the listing (from T6.1), as MF6 writes them.
  4. Verify the `:single` cell-by-cell budgets of advtidal, maw-p03c and rad-disu (from
     T6.1; `docs/dev/precision.md`) and add tests.
  5. Output (from T6.4): write GRB files for DIS/DISV/DISU, write DATA-SPDIS
     (SAVE_SPECIFIC_DISCHARGE) for all grids; BMI grid x/y for DISV/DISU.
  6. `write_simulation` (from T6.4/T6.6/T6.7): DISV/DISU, OBS6 and GWF-GWF exchanges;
     the builder supports exchanges (several models in one simulation).
  7. Observations (from T6.7): written also when `write_output` is false (BMI/stepping
     runs) if OBS6 is present, as MF6 does; reuse `_obs_plan!` device buffers across
     periods.
  8. Exchanges (from T6.6): exchange PRINT_FLOWS tables in the listing; `strict=false`
     with several solutions raises `MF6UnsupportedError`; unit test for
     FLOW-JA-FACE-CHD on exchange cells.
  9. Refresh the parity.toml header with a full collection run (cpu and rocm).
- Part B (backlog, not in this card): carded on 2026-11-21 as T6.10 to T6.15; MVR6 gets
  no card (see the note after T6.15).
- Done when: every Part A item is fixed or has a written reason why not, with tests in
  `:single` and `:double`; non-affected models bitwise unchanged; global5m no regression.
- Docs: update the user pages each item touches (output, getting_started, bmi,
  differences, packages) and `docs/dev/api_map.md`.
- Still open after the merge (2026-11-21, unowned): NOCHECK (`isimcheck`) is not honoured,
  record checks always run (now every step for time-series packages); `write_simulation`
  rejects time series; DATA-SPDIS is computed on the host (move to the device if a large
  model needs it every step); `:single` DATA-SPDIS of maw-p03c is 4.3e-2 of the largest
  value (Float32 head rounding; use `:mixed`); `obsonly` files are not closed when
  `ExchangeObservations` fails in `initialize`; DATA-SAT not written. Part B unchanged.
  All carded on 2026-11-21: T6.10 (leftovers), T6.11 to T6.15 (Part B).

### Phase 6 backlog (cards added 2026-11-21)

The T6.9 Part B items and the leftovers noted after the T6.9 merge. None of these features
is used by a model in `validation/examples.toml` that is in scope, so each card builds its
own test models, modelled on the named MF6 autotests (`reference/modflow6/autotest`; flopy
is not installed, so write the input files by hand or with `write_simulation`), stores them
under `test/models/`, and runs mf6 6.8.2 at test time for the reference, as
`test/unit/xt3d_test.jl` and `test/unit/builder_test.jl` do. Parity criteria are those of
PLAN.md section 4 in `:single` and `:double`. Each card updates the matching row of "Not
supported yet" in `docs/src/compatibility/packages.md`, `docs/dev/api_map.md`, and keeps
non-affected models bitwise unchanged (parity.toml) and global5m without regression.
Order: T6.10 to T6.13 are independent (‖); T6.14 needs T6.11 and T6.12; T6.15 needs T6.14
for its XT3D items only.

**T6.10 Small leftovers from T6.9 (S) ‖ (done 2026-11-22)**
- Depends: T6.9 (merged).
- Items (WIP commit per item):
  1. NOCHECK: honour `isimcheck` (`gwf_ad`: `bnd_ck` only when `isimcheck > 0`; autotest
     `test_gwf_bnd_nocheck.py`); `check_records` is skipped with NOCHECK.
  2. `SAVE_SATURATION`: write `DATA-SAT` to the budget file (`npf_save_model_flows`,
     `sat` as MF6 computes it); remove the "not written" row in `differences.md`.
  3. `write_simulation` with time series: write TS6 and TAS6 files and their `FILEIN`
     references so that a loaded model with time series round trips (mf6 runs the written
     files; advtidal and fhb as tests).
  4. `initialize`: close the observation files already opened (`obsonly`) when a later
     step, e.g. `ExchangeObservations`, throws.
  5. DATA-SPDIS on the device: only if a timing on global5m with
     `SAVE_SPECIFIC_DISCHARGE` and output every step shows the host path costs more than
     10 % of the step; otherwise write the measurement in the card report and close the
     item.
- Not an item: the `:single` DATA-SPDIS of maw-p03c (4.3e-2) is Float32 head rounding,
  explained in `docs/dev/precision.md`; no fix planned.
- Done when: every item fixed (or item 5 measured), tests in both precisions.

**T6.11 Horizontal flow barriers, HFB6 (S) ‖ (done 2026-11-22)**
- Read: `src/Model/GroundWaterFlow/gwf-hfb.f90` (`hfb_ar`, `hfb_rp`, `hfb_fc`,
  `condsat_modify`, `condsat_reset`, `hfb_cq`), and how NPF calls it in `gwf.f90`.
- Deliver: HFB6 on DIS, DISV and DISU (hydraulic characteristic per connection, stress
  periods), applied to the conductances on the device when a period starts: saturated
  conductance for confined connections, and the thickness-weighted form MF6 uses for
  convertible cells and Newton (`hfb_fc`). Budgets unchanged in form (HFB has no budget
  term in MF6).
- Test models: from `test_gwf_vhfb.py` (vertical barrier check), `test_gwf_disu_hfb_idomain.py`
  (DISU, IDOMAIN), and a convertible DIS model with barriers changing between periods.
- Done when: those models pass parity; XT3D with HFB stays rejected (T6.14).
- Docs: packages.md (HFB6 row), `docs/src/compatibility/results.md` lists the test models.

**T6.12 Time-varying K and storage, TVK6 and TVS6 (M) ‖ (done 2026-11-22)**
- Read: `TvBase.f90`, `gwf-tvk.f90`, `gwf-tvs.f90`, and where NPF/STO recompute after a
  change (`npf_cond_changed`/`calc_condsat`, `sto` `ss`/`sy` updates).
- Deliver: TVK (K, K22, K33) and TVS (SS, SY) per period and with time series (T6.3
  engine); after a change, recompute the affected saturated conductances and storage terms
  on the device (only the changed cells and their connections, not a full rebuild).
  Device-only writes through the stepping API (`device_bound!`-style addresses for K/SS/SY
  if they exist) must not be overwritten (T6.9 item 1 rule).
- Test models: from `test_gwf_npf_tvk01.py` to `tvk06` and `test_gwf_sto_tvs01.py`.
- Done when: those models pass parity; XT3D with TVK stays rejected (T6.14).
- Docs: packages.md (TVK6, TVS6 row), stepping.md if addresses change.

**T6.13 Ghost-node correction, GNC6 (M) ‖**
- Read: `src/Exchange/GhostNode.f90` (`gnc_fc`, `gnc_fn`, `gnc_cq`, implicit and explicit),
  GNC in `gwf.f90` and `exg-gwfgwf.f90` / `GwfInterfaceModel.f90` (GNC on exchanges).
- Deliver: GNC6 within a model (DISU and DISV, `IMPLICIT` and `EXPLICIT`) and on GWF-GWF
  exchanges (`GNCDATA` in the exchange). Implicit GNC adds connections between a cell and
  the contributing cells: extend the CSR stencil (as XT3D did, T6.5) on the host; the
  correction itself is formulated in a kernel. Newton terms (`gnc_fn`) only if T6.2's
  Newton path reaches GNC models; otherwise reject NEWTON with GNC.
- Test models: there is no GNC autotest in this checkout (MF6 tests GNC through the
  external test models): build a DISU nested grid with ghost nodes and an LGR-style pair of
  models with GNC on the exchange (like `ex-gwf-lgrv-lgr`), both with mf6 at test time.
- Done when: both pass parity in both precisions, implicit and explicit.
- Docs: packages.md (GNC6 row, and the exchanges section that says GNC is not supported).

**T6.14 XT3D with convertible cells, Newton, HFB and TVK (L)**
- Depends: T6.11 and T6.12 (for the HFB and TVK parts; the convertible/Newton part can
  start first).
- Read: `Xt3dInterface.f90` (`xt3d_fc` and `xt3d_fn` with `inewton`, `xt3d_fhfb`,
  `xt3d_load_inbr`, the saturated-thickness terms), `Xt3dAlgorithm.f90`.
- Deliver: XT3D for convertible cells (saturated thickness in the XT3D conductance),
  the XT3D Newton terms, HFB on XT3D connections, and TVK changes recomputing the XT3D
  coefficients.
- Test models: from `test_gwf_xt3d_newton_upstream.py`, a convertible XT3D model on DIS and
  DISV, and XT3D with HFB and with TVK.
- Done when: those pass parity; the existing Tier 6 examples bitwise unchanged.
- Docs: packages.md (XT3D row), differences.md if outer counts differ.
- Also deliver (owner, 2026-11-23, from T6.13): GNC6 with convertible cells, NEWTON
  (`gnc_fn`, `GhostNode.f90`), HFB6 and TVK6. T6.13 supports GNC for confined models only
  and rejects these in `check_gnc`. GNC runs on the XT3D term kernels, so the per-iteration
  conductance updates built here carry over. Test models: a convertible GNC model (DISV)
  with and without NEWTON, and GNC with HFB and with TVK; parity in both precisions.
- Still open from T6.13 (not in scope unless cheap): rejected are
  GNC with XT3D in one solution, implicit and EXPLICIT GNC in one solution. A model with
  GNC has not been benchmarked at large size.

**T6.15 Multi-model with convertible cells and Newton; several solutions (L) (done 2026-12-14)**
- Depends: T6.6, T6.2 (merged); T6.14 for the XT3D-exchange-with-Newton item only.
- Read: `GwfGwfConnection.f90`, `GwfInterfaceModel.f90` (Newton and convertible cells across
  the interface), `exg-gwfgwf.f90` (`gwf_gwf_fn`, `rewet` across exchanges),
  `SolutionGroup.f90` and `NumericalSolution.f90` (several solutions in a group, `mxiter`
  of the group).
- Deliver: (1) the joined-model approach of T6.6 extended to convertible cells, ICONVERT,
  rewetting and NEWTON (per-model `NEWTON` must agree, as MF6 requires); (2) several IMS
  solutions solved one after another in a solution group, each with its own IMS settings,
  with the group's outer loop; (3) an XT3D exchange next to a DISU model without vertices
  (`test_par_gwf_disu_noverts.py`, run serially).
- Test models: from `test_gwf_ifmod_newton.py`, `test_gwf_ifmod_rewet.py`,
  `test_gwf_ifmod_mult_exg.py`, `test_par_gwf_newton.py` (serial), and a two-solution
  simulation (two IMS, models without exchanges between solutions, as MF6 allows).
- Done when: those pass parity; T6.6 Tier 7 examples bitwise unchanged; strict=false with
  several solutions no longer raises.
- Docs: packages.md (rows on several solutions and multi-model Newton), stepping.md
  (addresses with several solutions).
- Still open after the merge (2026-12-14, unowned): rejected with MF6UnsupportedError are
  XT3D or GNC6 with convertible cells or NEWTON in a multi-model solution, an exchange
  between models in different solutions, and on convertible exchange connections: exchange
  NEWTON between non-Newton models, cell averaging / VARIABLECV / DEWATERED differing from
  the models, PERCHED on vertical exchange connections. Models of a solution must agree on
  NEWTON and convertible-cell NPF options (MF6 keeps them per model; owner to confirm).
  With MXITER > 1 only the last group pass is listed. run_parity reports only the last
  solution's MF6 iteration count. differences.md quotes per-period outer counts, precision.md
  totals; ifmod_rewet (23 vs 25) not in differences.md.

**MVR6 gets no card.** In MF6 only LAK, MAW, SFR and UZF can receive moved water; WEL, DRN,
RIV and GHB can only provide it. Those four packages are out of scope
(`docs/src/compatibility/packages.md`), so a mover would have nothing to move water to.
`TO-MVR` stays accepted as `3.0e30`.

### Other MF6 features not supported yet (cards added 2026-11-21)

The remaining rows of "Not supported yet" in `docs/src/compatibility/packages.md`, outside
the T6.9 backlog. The test-model rule of the backlog section above applies (models under
`test/models/`, modelled on the named autotests, mf6 6.8.2 at test time, `:single` and
`:double`). T6.16, T6.17 and T6.18 are independent (‖) of each other and of T6.10 to T6.15.

**T6.16 Adaptive time stepping, ATS6 (M) ‖ (done 2026-12-15)**
- Read: `src/Timing/ats.f90` (`ats_set_delt`, `ats_submit_delt`, `ats_reset_delt`,
  `dtadj`/`dtfailadj`), `tdis.f90` (how ATS changes `delt` and `nstp` within a period),
  and the retry in `src/SimulationCreate.f90`/`NumericalSolution.f90` (`sln_ca` with a
  failed solve: `isim_mode`, `ats_reset_delt`, heads reset to the start of the step).
- Deliver: ATS6 periods: initial `dt0`, `dtmin`, `dtmax`, `dtadj` growth from the solver's
  outer iteration count, and the retry of a failed step with `dtfailadj`. A retry needs the
  device state at the start of the step (heads, storage old heads, Newton/PTC state,
  time-series values) restored, without a host round trip. Output times follow the steps
  actually taken (OC `FREQUENCY`/`STEPS` as MF6 applies them to ATS periods).
- Stepping API and BMI: the step size is no longer known in advance; `get_time_step`,
  `prepare_time_step` and ModflowCoupling's use of `delt` must say what they return (the
  coupled models with a fixed exchange interval may need ATS off, document it).
- Test models: from `test_gwf_ats01.py`, `ats02` (failed-step retry) and `ats03`.
- Done when: those pass parity (head and budget files, same step sequence as MF6);
  non-ATS models bitwise unchanged.
- Docs: packages.md (ATS6 row), `getting_started.md` (the ATS6 rejection example is
  replaced by another unsupported option), stepping.md and bmi.md (time step with ATS).
- Still open after the merge (2026-12-15, unowned): `build_tdis` has no ATS keyword; ATS
  with several solutions is implemented but not tested against MF6; the dry-cell parity
  cases (ats02_fail, ats02_dry) are `:double` only (Float32 takes another step
  sequence); a long ats02 variant leaves MF6's step sequence after ~950 steps (outer counts
  at the ATS threshold, in differences.md). ModflowCoupling must keep ATS off (stepping.md).

**T6.17 CSV output (S) ‖ (done 2026-11-22)**
- Read: `OutputControl.f90`/`gwf-oc.f90` and `BudgetObject.f90` (`BUDGETCSV`,
  `budgetcsv_write`), `ImsLinearSolver`/`NumericalSolution.f90` (`csv_convergence_summary`,
  `CSV_OUTER_OUTPUT`, `CSV_INNER_OUTPUT`), `gwf-wel.f90` (`AUTO_FLOW_REDUCE_CSV`).
- Deliver: the four CSV files with MF6's headers and columns. Budget CSV per saved step
  from the Float64 budget totals that already exist; outer CSV per outer iteration (one
  host read of values the convergence check already reduces); inner CSV only when asked
  for (it needs a host read per inner iteration: document the cost); WEL reduction CSV
  from the WEL-REDUCTION values of T6.7.
- Done when: headers equal MF6's; budget CSV and WEL CSV values match MF6 within the
  budget tolerances (`ex-gwf-fhb` and `test/models/afr` (AUTO_FLOW_REDUCE) with the options
  added); outer CSV matches where the outer iteration sequence is the same (`:double`,
  Jacobi or the parity preconditioner); inner CSV checked for format and consistency only
  (inner counts differ from MF6 by design, `differences.md`).
- Docs: packages.md (CSV row), `differences.md` (CSV row), `api/output.md`.

**T6.18 Grid-array input (READARRAYGRID) and IMS solver options (S) ‖ (done 2026-11-22)**
- Read: the `gwf-welg`, `gwf-drng`, `gwf-rivg`, `gwf-ghbg`, `gwf-chdg` DFNs and their
  loaders (`*_rp` with `readarraygrid`, `DNODATA`), `src/input/dfn/schema.jl`
  (`dfn_name` already selects the variant).
- Items:
  1. READARRAYGRID for WEL, DRN, RIV, GHB and CHD (ASCII arrays; NetCDF input stays
     rejected): build the same bound records the list form gives (a record per cell whose
     value is not `DNODATA`, in MF6's order), so assembly and budgets are unchanged; the
     period-data fast path (T4.6) and stepping addresses work as for list input.
  2. IMS `SCALING_METHOD L2NORM`: implemented in T2.7 (`ims_base_scale`) but rejected with
     `strict = true`; add a parity test (mf6 at test time, `test_gwf_ims_convergence.py`
     style) and accept it, or write why not.
  3. IMS `REORDERING_METHOD RCM` and `MD`: they only change MF6's ILU fill order, not the
     converged heads; accept them with the existing `Info` ("no effect"), as
     `RED_BLACK_ORDERING` is, if the owner agrees (ask before merging).
- Test models: list-input examples (e.g. `ex-gwf-twri01`, `ex-gwf-bcf2ss-p01a`) rewritten with
  READARRAYGRID inputs, run with mf6; the result must be bitwise equal to our run of the list
  form and within parity of mf6.
- Docs: packages.md (rows READARRAYGRID and IMS), differences.md (reordering paragraph).


### Follow-up cards (added 2026-12-15)

**T6.19 Per-model NPF options and NEWTON in a multi-model solution; GNC6 dry cells as MF6 (M) (done 2026-12-16)**
- Depends: T6.15 (merged); queued after T6.16 (owner, 2026-12-15).
- Why: T6.6/T6.15 merge the models of a solution into one model with one set of NPF
  options, so the models must agree on `NEWTON` and the models with convertible cells on
  their NPF options (`MF6UnsupportedError` otherwise). MODFLOW 6 keeps these per model; the
  owner asked to follow MF6.
- Read: `gwf-npf.f90` (`npf_fc`, `npf_fn`, `hcond`/`vcond`, `thksat`, `rewet`, the options
  block), `exg-gwfgwf.f90` (`condcalc`, `gwf_gwf_fn`, `rewet`, the exchange's own
  `NEWTON`, cell averaging, `VARIABLECV`, `DEWATERED`), `GwfGwfConnection.f90` and the
  T6.6/T6.15 merge code (`_merge_properties`, `_check_solution_convertible` in
  `src/gwf/exchange.jl`).
- Deliver: the merged model carries each model's options as per-cell or per-connection data
  instead of one value: `NEWTON` (with its `RELAXATION`/`DRY_CELL` handling), cell averaging
  (`ALTERNATIVE_CELL_AVERAGING`), `THICKSTRT`, `VARIABLECV` and `DEWATERED`, `PERCHED`, and
  the rewetting parameters (`WETFCT`, `IWETIT`, `IHDWET`, wetting threshold). Connections
  within a model use that model's options; exchange connections follow the exchange's own
  options as MF6 does. Also lift the T6.15 exchange rejections where MF6 supports them:
  exchange `NEWTON` between models without `NEWTON`; exchange cell averaging, `VARIABLECV`
  or `DEWATERED` that differ from the models'; `PERCHED` on vertical exchange connections.
  Models whose options all agree keep the current kernels and data (a uniform fast path),
  so existing models stay bitwise unchanged.
- Also (owner, 2026-12-15, "follow MF6"): an exchange between models in different
  solutions. MF6 does not support it either: `gwf_gwf_df` (`exg-gwfgwf.f90`) stops with
  "Two models are connected in a GWF exchange but they are in different solutions. GWF
  models must be in same solution". Raise it as an `MF6InputError` with MF6's message
  (not `MF6UnsupportedError`, also with `strict = false`), with a test, and move it in
  packages.md and differences.md from "not supported" to an input error as in MF6.
- Also (owner, 2026-12-15, "always match MF6"): GNC6 with a dry contributing cell. MF6
  (`gnc_fc`/`gnc_cq`, `GhostNode.f90`) uses the dry cell's head (`HDRY`) in the matrix and
  leaves the cell out of the flow; ModflowGPU leaves it out of both. Reproduce MF6's
  behaviour (results then match mf6 6.8.2, however large), with a test model where a
  contributing cell dries, and remove the paragraph in differences.md. No warning (MF6
  writes none).
- Test models: variants of the T6.15 models (`test/models/`): ifmod_newton with one model
  without `NEWTON`; rewet_exchange with different cell averaging, `THICKSTRT` and rewetting
  parameters per model; an exchange with `VARIABLECV DEWATERED` and `PERCHED` between models
  without it; mf6 6.8.2 at test time, parity in `:single` and `:double`.
- Done when: those pass parity; T6.6/T6.15 models and all other models bitwise unchanged
  (parity.toml); global5m no regression.
- Not in scope: XT3D or GNC6 with convertible cells/NEWTON in a multi-model solution
  (still open after T6.15).
- Docs: packages.md and differences.md (remove the "must agree" rule), api_map.md.
- Still open after the merge (2026-12-16): carded as T6.20. Unsupported as before: XT3D or
  GNC6 with convertible cells or NEWTON in a multi-model solution; NEWTON models with STO6
  next to NEWTON models without it; HFB6, TVK6 and TVS6 in a multi-model solution.

**T6.20 Remaining MF6 mismatches from T6.16 and T6.19 (S) (done 2026-12-16)**
- Depends: T6.16, T6.19 (merged). Owner rule "always match MF6" (CLAUDE.md).
- Items (WIP commit per item, each with a test against mf6 6.8.2):
  1. GNC6 contributing cell kept dry by a failed ATS try (`keephead`, T6.16): MF6 uses the
     cell's old head (the stale `x`) in `gnc_fc`/`gnc_fn`, ModflowGPU uses `HDRY`. Pass the
     per-cell `keephead` flag to the GNC kernel and use `h[j]` there. Test model: GNC6 with
     convertible cells and ATS where a contributing cell dries in a failed try.
  2. PTC with several NEWTON models: MF6 applies the zero-residual fallback
     (`1/(10·delt)`) per model in model order (`sln_calc_ptc`, the models' `model_ptc`);
     ModflowGPU applies it once after the maximum. Match MF6's order; test with a NEWTON
     model whose residual is all zero next to one that is not.
  3. Integers outside arrays (`parse_int`/`get_int`, list records such as cellids, option
     values): mf6 6.8.2 truncates a real ("1.0" -> 1) as it does for arrays (T6.19 review
     fix f983cfd). Do the same, keeping how observations tell a number from a boundname
     as MF6 does (`urword`); update the tokenizer tests.
- Done when: each item matches mf6 6.8.2 in `:single` and `:double` (or has a written reason
  why it cannot); other models bitwise unchanged; global5m no regression.
- Docs: differences.md (remove the entries these fix), api_map.md.
- Still open after the merge (2026-12-16): carded as T6.21. Kept as unavoidable: null
  values (`3*`, `/`), Inf/NaN and reals beyond Int32 where an integer is expected are
  `MF6InputError`s (MF6 leaves the variable undefined or crashes).

**T6.21 Exchange Newton term next to a kept-head cell; missing trailing values (S) (done 2026-12-17)**
- Depends: T6.20 (merged). Owner rule "always match MF6" (CLAUDE.md).
- Items (WIP commit per item, each with a test against mf6 6.8.2):
  1. A cell kept at its old head after a failed ATS try (`keephead`, T6.16) next to a
     GWF-GWF exchange with NEWTON: MF6's `gwf_gwf_fn` uses the cell's old head (the stale
     `x`), ModflowGPU uses `HDRY` (`connection_terms` in `src/gwf/convertible.jl`). Pass a
     device keep flag and use the real head there (about 15-20 lines). Test model: two
     convertible NEWTON models with an exchange and ATS, where a cell next to the exchange
     dries in a failed try and cannot rewet.
  2. A value missing at the end of a line: `urword` returns 0 (legacy behaviour) where the
     port reports "missing X". Probe mf6 6.8.2 for the places this reaches (options with a
     value, list records, block headers) and match what MF6 then does (the value 0, or
     MF6's later error message); a test per kind of place.
- Done when: both match mf6 6.8.2 in `:single` and `:double` (or have a written reason);
  other models bitwise unchanged; global5m no regression.
- Docs: differences.md if an entry changes, api_map.md.
- Still open after the merge (2026-12-17): carded as T6.22. Kept as unavoidable (in
  differences.md "Input errors"): only the first error is reported (MF6 also stops there in
  every tested case); messages without MF6's "File unit N:" prefix and with
  `(line: "...")`; errors in later stress periods stop the run at load. XS edges left:
  `TS6 BOUNDNAMES` (MF6 reads an undefined `nwords`, cannot be matched), `FILEIN` alone as
  a line.

**T6.22 File-open errors with MF6's openfile message (S) (done 2026-12-17)**
- Depends: T6.21 (merged). Owner rule "always match MF6" (CLAUDE.md).
- Item: where MF6 opens a file (InputOutput.f90 `openfile`) and fails, it stops with
  'Could not open "X" on unit N. Specified file status OLD. ...'; the port says "not
  properly formed" or "file not found". Covers missing input files (name file, package
  files, OPEN/CLOSE in arrays and lists, TS6/TAS6/OBS6 FILEIN) and FILEIN/FILEOUT without a
  name (MF6 tries to open `""`, e.g. `TS6 FILEIN`, `OBS6 FILEIN`, `HEAD FILEOUT`). Let `''`
  through the record reader and have one helper produce the open error everywhere a file is
  opened (tokenizer, arrays, lists, simulation loader, output files). Probe mf6 6.8.2 for
  the exact text per place; the unit number is internal to MF6: document how it is shown
  (differences.md "Input errors"). Also the XS edge `FILEIN` alone as a line.
- Done when: each case gives mf6 6.8.2's first error (compared at test time, recorded
  messages when mf6 is absent); other models bitwise unchanged.
- Docs: differences.md "Input errors", api_map.md.
- Still open after the merge (2026-12-17): carded as T6.23. Kept as unavoidable (in
  differences.md "Input errors"): MF6's unit number is left out of the message; output
  files the user cannot write fail at initialize (a load-time check would reject a
  read-only input folder used with `outdir`); 'File already open' cannot occur (Intel's
  runtime opens an open file on a second unit). Review fix: a value given twice keeps the
  first in IDM-loaded blocks, as MF6's memory store.

**T6.23 Array read errors, record keywords alone, CSV given twice as MF6 (S) (done 2026-12-17)**
- Depends: T6.22 (merged). Owner rule "always match MF6" (CLAUDE.md).
- Items (WIP commit per item, each with cases compared to mf6 6.8.2 at test time):
  1. Array read errors (bad value, end of file, a folder as OPEN/CLOSE file): MF6 says
     'Error reading data for array X.  <iomsg>' (Intel's iomsg, e.g. "error during read,
     unit 1005, file <abs path>"). Match the text; leave out the unit number as T6.22 does.
  2. Record-member keywords alone on a line, which MF6 runs: `PRINT_FORMAT` alone in OC,
     `UNDER_RELAXATION` alone in the name file (now rejected as unsupported options),
     `FORMAT` alone ("not properly formed" now). Probe what MF6 then does and match.
  3. IMS `CSV_OUTER_OUTPUT` (and `CSV_INNER_OUTPUT`) given twice: MF6 also creates the
     first file, empty. Do the same.
- Done when: each case gives mf6 6.8.2's result; other models bitwise unchanged.
- Docs: differences.md "Input errors", api_map.md.
- Still open after the merge (2026-12-17): carded as T6.24. Kept as unavoidable (in
  differences.md "Input errors"): null values, `/` or a bad value in a non-last row of a
  row-by-row read (MF6 runs on with leftover memory); a real like 1e20 in an integer array
  (MF6 crashes without a message). Review fix: TAS6 control records as ArrayReaders.f90,
  URWORD conversion messages for control-record numbers, multi-`*` list words as mf6.

**T6.24 Input edge cases left from T6.23 (XS) (done 2026-12-17)**
- Depends: T6.23 (merged). Owner rule "always match MF6" (CLAUDE.md).
- Items (each with a case compared to mf6 6.8.2 at test time):
  1. A package file named with `./` or `..` in the name file: read-error messages show the
     normalized path; MF6 shows the name-file spelling (joined to the simulation folder as
     Intel does). Carry the spelling through to the message.
  2. IDM binary arrays: probe whether MF6's IDM reader applies `check_binary_size` and reads
     several headers (layered arrays) as ArrayReaders.f90 does; match.
  3. A null `r*` inside a list word: MF6 leaves the variable at its previous value (T6.20
     kept this as an error). Probe the places it reaches and reproduce MF6 where the
     previous value is defined; keep the error only where MF6's value is undefined, and say
     which in differences.md.
- Done when: each case gives mf6 6.8.2's result; other models bitwise unchanged.
- Docs: differences.md "Input errors", api_map.md.
- Still open after the merge (2026-12-17), not carded: a test that EVT without PETM0 at a
  cell above the surface raises ConvergenceError (mf6 6.8.2 aborts with a floating
  overflow; documented in differences.md); EVT PETM0 missing on a line while TS6 is active
  (predates T6.24, not checked). Kept: nulls where MF6's value is undefined are errors.
