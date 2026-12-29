# Phase 9: Groundwater Transport (GWT), Milestone E

Task cards for this phase of [PLAN.md](../../../PLAN.md). Read PLAN.md sections 1–4 and 6
first: section 3.8 has the architecture of this phase, 4.2 the criteria, 4.3 the use cases.

Size: S ≈ < 1 day of agent work, M ≈ 1–3 days, L ≈ > 3 days. The order and what can run in
parallel is in PLAN.md section 6. Fortran files are under `reference/modflow6/src/`.
Example names are short: `mt3dms-p01a` is `reference/mf6examples/ex-gwt-mt3dms-p01a`.
Autotest names are short too: `adv01` is `reference/modflow6/autotest/test_gwt_adv01.py`
(`tsp_*` and `gwtgwt_*` have no `gwt_` prefix).

**Rules for every card of this phase**
- Port the input checks and error messages of a package together with the package.
- New kernels run in `:single`, `:mixed` and `:double`, on the CPU backend and on rocm, and
  are added to the kernel-hygiene workload.
- Heads and flows of existing GWF models stay bitwise equal. Report the `global5m` timing.
- Every parity example gets a row in the results page (`docs/parity/collect.jl`).
- Options that are not ported yet stay rejected with `MF6UnsupportedError`. A model must never
  run with a silently ignored option.
- From T9.24 on: compare with mf6 on random models with that tool, and add the new package to its generators (PLAN.md section 2).
- Where a result is mostly rounding, compare with the mf6 executable, not only with its source: its compiler rearranges formulas (T9.6, T9.7, T9.9).

**Which cards an example needs.** Every example in this table uses SSM, and many use OBS, so
both come early. An example is owned by the card in its row that is merged last; that card adds
its parity test and results row. All rows also need T9.3.

| Examples | Needs |
| --- | --- |
| `mt3dms-p01a`; `adv-schemes` with upstream or central (18 runs) | – |
| `adv-schemes` with TVD or UTVD (18 runs) | T9.7 |
| `mt3dms-p01b`, `p03` | T9.5 |
| `mt3dms-p02c`, `keating` | T9.4 (OBS), T9.5 |
| `mt3dms-p04a`, `p04c` | T9.6 |
| `mt3dms-p04b`, `p05`, `p07`, `p08`, `p09`, `synthetic-valley` | T9.6, T9.7 |
| `mt3dms-p06`, `moc3d-p01a`, `p01b`, `moc3d-p02` | T9.4, T9.5, T9.7 |
| `moc3d-p02tg` | T9.4, T9.6, T9.7 |
| `mt3dms-p01c`, `p01d` | T9.5, T9.8 |
| `mt3dms-p02a`, `p02b`, `mt3dsupp631` | T9.4, T9.5, T9.8 |
| `moc3d-p01c`, `p01d` | T9.4, T9.5, T9.7, T9.8 |
| `ex-gwt-stallman` | T9.5, T9.7, T9.8 |
| `mt3dms-p10` | T9.6, T9.8 |
| `hecht-mendez-b`, `-c` | T9.4 (SRC), T9.6, T9.7, T9.8 |
| `mt3dms-p02d`–`f`, `mt3dsupp632a`–`c` | T9.4, T9.5, T9.9 |
| `gwtgwt-p10` | T9.6, T9.8, T9.10 |

---

**T9.0 Reference runs and test models for phases 9–11 (M).** Done 2026-12-22. Depends: nothing.
- Read: `docs/dev/reference_tooling.md`, `docs/dev/examples_inventory.md`,
  `validation/make_examples_toml.jl`, `validation/run_reference.jl`.
- Deliver:
  1. **Inventory.** GWT, GWE and PRT simulations in `validation/examples.toml`, with tier
     (PLAN.md section 4.3) and `requires`. Out-of-scope packages keep their reason.
  2. **Runs of several folders.** `run_reference.jl` handles examples whose flow and transport
     are separate simulations (`mf6gwf/`, `mf6gwt/`, …) and runs them in order. The `tight`
     variant patches both the flow and the transport IMS. Some transport models may not
     converge at 1e-9: record the tightest closure that works per example.
  3. **Reversed flow files** for `mp7-p02` and `mp7-p04`: our own HDS and CBC readers and
     writers, time steps in reverse order, flows with the opposite sign. Both runs fail
     without them.
  4. **Autotest inputs.** A script that writes the inputs of the autotests named in PLAN.md
     section 4.3 into `reference/autotests/`, using a throwaway Python environment (`uv`) with
     FloPy, and runs mf6 on them. FloPy is not installed on this machine. Pin its version.
  5. **External models.** Fetch the density models from MODFLOW-ORG `modflow6-testmodels` and
     `modflow6-largetestmodels` at a pinned commit (for T9.14).
  6. **Comparison helpers** for concentration and temperature files (HDS layout with another
     text), budgets with transport terms, and particle tracks (sorted, PLAN.md section 4.2).
- Done when: every in-scope case of section 4.3 has a `tight` reference run, or a written
  reason why not. The existing GWF inventory and tests are unchanged.
- Known: all `ex-gwt-*`, `ex-gwe-*` and `ex-prt-*` simulations run with mf6 6.8.2 apart from
  item 3. `ex-gwt-rotate` takes about 3 minutes, all others less than 1.

**T9.1 Input: GWT6, exchanges, FMI6 (M).** Done 2026-12-22. Depends: nothing.
- Read: DFN files `gwt-*.dfn`, `exg-gwfgwt.dfn`, `utl-spc.dfn`, `utl-spca.dfn`;
  `Exchange/exg-gwfgwt.f90`; `Model/GroundWaterTransport/gwt.f90` (`ftype_check`, package
  creation).
- Deliver: definitions for the GWT packages (`src/input/dfn/generate.jl`), specs and loader for
  GWT6 models, the GWF6-GWT6 exchange and FMI6. The spec layer distinguishes model types
  without copying the discretization specs. MF6's checks: GWF and GWT in different IMS
  solutions, GWF first; required packages (DIS*, IC, MST). BUY is
  rejected until T9.14, and SFT, LKT, MWT, UZT and MVT until T12.9.
- Also: update the tests that expect `unsupported: GWT6 model`; use GWE6 there until T10.1.
- Test: all in-scope GWT examples and autotest inputs parse; a set of invalid inputs gives
  MF6's messages. The engine still rejects GWT with a clear message.
- Done when: every in-scope example of tiers GT1–GT6 loads into a `SimulationSpec`.

**T9.2 Flow field on the device (L).** Done 2026-12-22. Depends: T9.0, T9.1.
- Read: `Model/TransportModel/tsp-fmi.f90` (`fmi_ad`, `set_active_status`, `gwfsatold`,
  `initialize_gwfterms_from_bfr`), `Model/ModelUtilities/FlowModelInterface.f90`,
  `Exchange/exg-gwfgwt.f90` (`exg_ar`, `gwfbnd2gwtfmi`), `src/output/spdis.jl`.
- Deliver:
  1. A `FlowField`: flows per connection, saturation, specific discharge, heads, storage
     rates and the list of package flows, as device arrays in `T`. Nothing in it is specific
     to transport, since PRT uses it too.
  2. Producer 1, the GWF model in memory: no copies through the host.
  3. Producer 2, FMI6: GWFHEAD, GWFBUDGET and GWFGRID with MF6's rules for time steps (one flow
     step for the whole transport run, or matching steps) and its error messages.
  4. SPDIS on the device for all grids, convertible cells and several models. Today it is on
     the device only for a single model with confined cells.
  5. On the transport side: cell status when cells dry and rewet, with the flow-weighted
     concentration of a rewetted cell, and `FLOW_IMBALANCE_CORRECTION`.
- Test: both producers give the same `FlowField` for the same model; compare with DATA-SPDIS,
  DATA-SAT and FLOW-JA-FACE of mf6 on DIS, DISV, DISU, convertible and Newton examples.
  Autotests `fmi01`–`fmi04` (time-step rules, GWFGRID).
- From T9.1: the loader does not open the FMI6 files yet. Add MF6's messages for a missing file
  (`Could not find file ...`) and an unknown flow type, and check the SSM package names against
  the budget file. Replace `check_no_transport` step by step. The engine numbers GWF exchanges
  by index; with transport exchanges present, use `gwf_exchange_ids`.
- Done when: the comparisons pass in every preset, and SPDIS output of existing models has not
  changed.

**T9.3 Transport core: storage, advection, CNC, SSM, output (L).** Depends: T9.2.
- Read: `Model/TransportModel/tsp.f90`, `tsp-adv.f90`, `tsp-ic.f90`, `tsp-oc.f90`,
  `tsp-ssm.f90` (`ssm_term`, `get_ssm_conc`), `InterpolationScheme/UpstreamScheme.f90`,
  `CentralDifferenceScheme.f90`; `Model/GroundWaterTransport/gwt.f90`, `gwt-mst.f90`
  (`mst_fc_sto`, `mst_cq_sto`), `gwt-cnc.f90`.
- Deliver: a transport model in the solution loop, after its flow model:
  - porosity and storage, IC, UPSTREAM and CENTRAL advection, CNC with time series;
  - SSM with SOURCES (AUX and AUXMIXED) for WEL, RCH, EVT, GHB, RIV, DRN and CHD. A sink takes
    the concentration of the cell, and a negative cell concentration gives no outflow of mass;
  - ATS_PERCEL (`adv_dt`), through the ATS code of T6.16. All `adv-schemes` runs use it;
  - OC (concentration, budget), listing and CSV budgets.

  The boundary framework of GWF is reused. The core takes `eqnsclfac` from the start, so that
  phase 10 adds no second copy.
- Precision: use the forms of PLAN.md section 3.8. Measure `:single` against `:double` on the
  cases below. Set the criteria of section 4.2 and the Float32 floors for concentration
  closures in `docs/dev/precision.md`.
- Use cases: `mt3dms-p01a` (flow in memory), 18 `adv-schemes` runs (flow from files);
  autotests `adv01`–`adv04` (upstream and central), `disu01`, `tsp_adv_ats`,
  `tsp_adv_ats_dtadj`.
- From T9.0: `adv-schemes` voronoi square-wave central has no reference run, because mf6 itself
  is unstable there (concentrations from -2e10 to 5e9). Use an assembly test or a shorter time.
  Other voronoi central runs are unstable too (down to -6e6), so compare relative to the
  largest value.
- From T9.1, also deliver:
  - EXPORT_ARRAY_ASCII (NPF, IC and the other packages; `idm_export_*` in `IdmLogger.f90`),
    written at the start of a run. The three flow folders of `adv-schemes` use it and need
    `strict = false` until then. Estimate: 60–80 lines and a flag in the spec.
  - MF6's checks of `cnc_rp` and `cnc_ck` (duplicate cells, negative values), and its handling
    of CG with an asymmetric transport matrix (`_check_asymmetric`).
  - Remove `_read_only` from `docs/compat_tables.jl` once a GWT model runs.
- From T9.2: call `update_flow!` in every `prepare_solve` of the transport model, as mf6 calls
  `fmi_ad`: also when ATS repeats a step (FMI6 then reads the next records) and in every
  MXITER pass. Call `check_ssm_packages(spec, packages)` after building `FmiFlows`. mf6's
  storage term adds `strgss·delt` without the porosity. Still missing: the listing messages for
  dried and rewetted cells (`CellStatus.event`) and of FMI. `set_active_status!` needs one pass
  per link in a chain of rewetted cells: measure it on a large rewetting model.
- Done when: they meet section 4.2 on both backends, and `mt3dms-p01a` runs through
  `ModflowGPU.run` from its folder.

**T9.3a, T9.3b, T9.3c Trim the test suite.** Depends: T9.3. Cards A, C and B of
`docs/dev/test_suite.md`, in this order, with the owner's decisions recorded there.

**T9.15 CHD outflow in a wetting model (S).** Depends: T9.3.
- Found in the review of T9.3: in the wetting model of the transport tests (`wetdry_transport`)
  with extra RCH and CNC, the CHD outflow in period 4, step 1 is 347.947 and mf6's is 347.982,
  while the heads agree to 1e-11 m. In `:double` with the flow in memory it gives concentration
  differences of 0.9 to 3.4e-5, above the 1e-6 limit; with mf6's flows (FMI6) they are 1.1e-14.
- Deliver: the cause, from the Fortran (`gwf-chd.f90`, `gwf-npf.f90`, `gwf.f90`), a fix in the GWF
  engine if ours is wrong, and a test.
- Done when: the budgets agree within the GWF criteria, or the difference is explained in
  `docs/src/compatibility/differences.md` as unavoidable.

**T9.16 ex-gwf-fhb in `:single` with its own solver settings (S; done 2026-12-23).** Depends: T9.15.
- Found in the review of T9.15: with the IMS settings of the example (INNER_RCLOSE STRICT),
  `ex-gwf-fhb` in `:single` never converges in period 2, step 4, although the head change is 2.6e-7
  against a closure of 1e-6. mf6 converges. The parity tests miss it, as they run the
  `tight-relative` settings.
- Deliver: the cause (a residual limit below what Float32 can reach, or a bug in the check), a fix
  if ours is wrong, else a clear message and a line in `differences.md`. Run all `run` models once
  in `:single` and `:mixed` with their original settings, and list those that do not converge.
- From T9.15: CG with DEWATERED and PERCHED and a cell bottom at elevation 0 fails in `:double` and
  `:mixed` where mf6 converges with SCALING_METHOD DIAGONAL (without scaling both fail). BiCGSTAB
  scales such columns (`colscale` in `src/solver/krylov.jl`, only with a Float32 preconditioner).
- Done when: the example converges, or the user is told why not and what to set.

**T9.17 False convergence in `:single`: the floor of INNER_RCLOSE (M; done 2026-12-24).** Depends: T9.16.
- Found in the review of T9.16, already on main before it: in Float32 INNER_RCLOSE is at least
  `eps32·max_n Σ|terms|` (`inner_rclose_factor`, `src/solver/picard.jl`), one number for the whole solution. One large
  conductance therefore loosens the test in every cell, and `:single` reports wrong heads as converged.
- Example: 1x242 cells, a GHB of 6.5e7 m²/d, INNER_RCLOSE 1.1e-6 STRICT, OUTER_DVCLOSE 1e-3: the floor is
  107 m³/d and heads are up to 1.07 m off (mf6: within 2e-11 m). In 240 random models 372 of 2120 steps
  passed the ordinary test with an error above 1 cm, 20 times OUTER_DVCLOSE and 10 times mf6's error.
- Goal: a step that `:single` reports as converged is as close to the solution as Float32 heads allow, or it is
  reported as not converged. Candidates: a floor per row (residual against the rounding of that row), or
  the confirming solve of T9.16 whenever the floor is active. Raising a floor is not an option (T6.0: ex-gwf-lgrv-gr
  stops 6e-3 m off). `:mixed` and `:double` must not change.
- Check several models in one solution (exchanges), where the maximum is taken over all models, and
  transport models (`relative` floors, T9.3).
- From T9.16: a confirmed step can be off by more than OUTER_DVCLOSE (worst 3.7e-3 m at 1.7e-5; the error fits the
  INNER_RCLOSE in use); one random model (Newton, DBD, backtracking) now fails a step that converged
  before, probably by the correction of a rejected confirming solve.
- From T9.16, second priority: at least 3 random variants with CG, SCALING_METHOD DIAGONAL, DEWATERED and PERCHED
  converge in mf6 but not here. Find out whether that is only the preconditioner.
- Acceptance: the example and a random sweep against tight mf6 runs as above; cost per outer iteration on rocm
  for the global 5' model; both full suites; `gpu.md` and `differences.md` say what `:single` guarantees.

**T9.18 BiCGSTAB: breakdown in transport models, stalled solves in `:single` (M; done 2026-12-24).** Depends: T9.5, T9.17.
- From T9.5, first priority, `:double` and `:mixed`: on a row of hundreds of cells with nearly steady advection and
  dispersion, `rho` is 1.5e-16·|dhat||r| after the first inner iteration with the red-black ILU0, and the next steps are
  noise. 14 of 72 runs with ordinary limits (OUTER 10-25, INNER 50-100) end in a ConvergenceError in `:double`; mf6
  converges in all. The restart of T6.2 is on for Newton flow only; with it on for transport (`newton = true` in the
  `solve!` call of `picard.jl`) 1 of 72 fails. That changes 44 of 158 transport runs, as far as seen in the last digits,
  and one long row takes 745 instead of 677 iterations. Flow models must stay bitwise equal in `:mixed` and `:double`.
- From T9.17, `:single`: a few random BiCGSTAB models stall just above OUTER_DVCLOSE and fail (4 of 420;
  a larger INNER_MAXIMUM helped 1 of 8 failing models). On main before T9.17 one of them, with L2NORM scaling, was fine.
  Two CG models that were fine now fail too, not through the guard.
- With SCALING_METHOD two tests mix norms of scaled and unscaled rows: the breakdown test of `rho`
  (`dnorm * l2norm`, as in T6.2) and `_attainable_rclose` (`eps32·‖r0‖` of the scaled rows against the unscaled
  residual). The second was only read, not measured: with diagonals far below 1 it could loosen option 0.
- From T9.5: `_budget_value` (`src/output/listing.jl`) throws a MethodError for a NaN or Inf budget term, which hides the
  real failure. Write what mf6 writes.
- Repeat the example survey in `:single` (own and tight settings): after the last fix of T9.17 it was not run again.
- Done when: the long rows converge in every preset, with a small test; new parity numbers where results
  changed; both full suites pass.

**T9.19 Rounding flows of dry Newton cells (S; done 2026-12-25, with the structural rule below).** Depends: T9.5.
- With an in-memory Newton flow model, the flow between a dry cell and the cell below is exactly 0 in mf6 when their
  heads are bitwise equal, and about 1e-13 with our offset heads. That flow sets the concentration of the dry cell, which
  counts after rewetting. mf6 has the same noise, but less often (0.5-4 % of dry cell-steps, ours 4-14 %).
- Models within 1e-6 of mf6, of 40 DISU / 25 DIS / 38 others: mf6 against itself (other closures or starting
  heads) 32-38 / 7-18 / 5-9, ours 15 / 1 / 0, with absolute heads 27 / 1 / 0, with flows below 1e-9 set to 0
  33 / 8 / 4 (tested by editing flow files, not in the engine).
- mf6 has no such threshold. The owner approved it as an exception to the rule to always match MF6.
- Deliver: in the flow field of a transport model that runs with an in-memory Newton flow model, flows with an absolute
  value below `min(1e-9, 1e-9·max|q|)` of completely dry cells (zero saturation) are 0, on both sides of the connection.
  Relative to the largest flow of the model since the owner's second decision on 2026-12-24: a fixed 1e-9 cut off
  real flows, and all mass, in a model with very small flows.
- Review (32749bc on `T9.19-dry-cell-flows`, not merged): the relative limit still removes real recharge through dry cells when
  another part of the model has a flow over 1e9 times larger (concentration 0 instead of 1, silent with
  FLOW_IMBALANCE_CORRECTION), and does not help models with flows of about 1e6 or more. The owner's decision on 2026-12-24:
  whatever matches MF6 best. Compare a limit per connection from its own rounding (a multiple of eps·C·|h|), with and without
  min(1e-9, 1e-9·max|q|) as its maximum, with the relative limit and with no limit. Losing real flows counts as worse
  than rounding noise that mf6 has too. Merge the best one after a review.
- Second review (bd99ef3, sent back): a rule from flow imbalances and head differences still lost real flows (611 models: 2,331 of
  72,255 in `:double`, 12,963 of 63,986 in `:single`). Structural rule instead, without a tolerance: the flow below a completely
  dry cell is 0 when no water enters it or the dry cells above it (no package flow, flow from the sides, from a wet cell above or over an exchange)
  and each of these cells has one cell below. Take the package flows from `simvals`, not from the diagonal.
- Done also when: no real flow is lost in any preset; tests of a small recharge in `:single`, of a DISU dry cell above two cells and of
  a repeated transport step with dry Newton cells. Nothing
  else changes: not the flow model, its budget and output, not partly saturated cells, not flows read through FMI6
  (with mf6's flows we match to 2e-11 already).
- Document it as a deliberate difference in `docs/src/compatibility/differences.md`, replacing the present note.
- Done when: the counts above are measured again with the limit in the engine, in every preset; a small test of drying and
  rewetting; mass balance of transport not worse; CPU and rocm suites pass.
- Also: the ConvergenceError of `:single` in such cells.

**T9.20 Cross sections and strips that do not converge (M; done 2026-12-24).** Depends: T9.18.
- From the review of T9.18: with the default preconditioner random transport models with mf6's usual limits end in a
  ConvergenceError in `:double` where mf6 converges: 10 of 60 cross sections (100-600 columns, 10-40 layers; 4 of them in
  the flow model), 2 of 30 strips of 2-8 rows, 2 of 30 3-D grids, 0 of 30 plan views. `:mixed` has the same totals;
  `:single` fails on 28 of the 145 that mf6 solves. `:amg` solves 13 of the 14 and fails on 7 others, all
  CENTRAL. It is older than T9.18.
- Cause: mf6's ILU0 in natural order passes information along a whole row or column; the multicolour one does not.
- Compare: an exact natural-order ILU0 with level scheduling; line solves along the strongest direction with the
  kernels of `src/solver/precond/tridiagonal.jl`; a second attempt with another preconditioner when a solve fails (costs
  nothing where the default works). Measure the time per step on rocm for large models as well.
- First step, approved by the owner on 2026-12-24: the direct solve of T9.18 also for flow models on rows of cells in
  `:mixed` and `:double` (`auto_preconditioner` in `src/solver/picard.jl`). 20 of 120 random rows fail in `:double` now
  and 0 with it (1,133 inner iterations instead of 261,000). The last digits change on these grids; update the docs.
- Flow models on all other grids that converge now must stay bitwise equal in `:mixed` and `:double`.
- Done when: the sweep of 150 models has no failure in `:double` and `:mixed` where mf6 converges, and fewer in `:single`;
  large models are not slower; both full suites pass.

**T9.22 Results that are wrong or stop where MF6 converges, mostly in `:single`: the last solver card of this phase (L; done 2026-12-29).** Depends: T9.11, T9.14, T9.24, T9.25. The limit
is decided (PLAN.md section 8, decision 16).
- Scope: part 1, `:double` and `:mixed`, first, because these are wrong without a message; then part 2, `:single`, the list below. Start with the standard set of T9.24 on current `main`: some counts below are
  from before T9.23 and T9.25.
- **Part 1, from T9.14 (BUY6, other seeds than the standard set):**
  - WRONG in `:double`: flow 3013 and 3135, exchanges 3163. They agree with mf6 at tight closures, so they end too early at loose ones. Exchanges 3113 dries as many cells as mf6 with RCM ordering: ill-conditioned.
    In `:mixed` also flow 3062 (borderline) and transport 3002 (mf6 has 0 to 142 dry cells, depending on its closures). 8 of 201 models stop in both presets.
  - Find the cause, and whether models without BUY6 have it too (new seeds of all families). The fix must fit with T9.12, which looks for solves that go further than needed.
  - Add mf6 with another RELAXATION_FACTOR to the changes by which the sweep tool measures mf6's own variation (transport 1035: 0.019 in concentration).
  - An older bug: THICKSTRT with STRT below the cell bottom stops with "Negative cell thickness" where mf6 runs (4 models).
- Part 2, from T9.14: WRONG flow 1053, 1061 and 3027 (the last clearly worse with BUY6), stops flow 1026 and 1048, transport 1020, 1052 and 1068. A convertible model of 1M cells takes 250 ms per step, twice `:mixed`, with
  and without BUY6.
- After T9.25, 19 of 441 models WRONG without a message, 37 stop, 4 reach the time limit and 2 are undetermined (before it 27, 26, 10 and 4). Most new stops were WRONG before. Worse than before: transport 65,
  sections 5, 84 and 99.
  - transport 65: zero-order decay, LANGMUIR and DBD change by 0.026 per outer iteration (OUTER_DVCLOSE 0.0009) while all linear solves converge.
  - sections 37, 50 and 99: CG with COMPLEX closures blows up (corrections of 3.5e4 m), and a later solve that cuts that residual ten times counts as solved. Compare with the residual at the start of the step
    (`residual0`) and do not apply corrections of an unsolved solve.
- From T9.25, for every preset: no test notices when the call of `_confirmed!` in `_sln_ca!` is dropped. Add a small model that does.
- From T9.11:
  - flow 143: Float32 inner solves reported as solved give corrections of 18 and -4798 m in period 1, which dry 473 cells. With `:auto` it stops later, by luck; with a chosen `:ilu0` or `:amg` it is wrong without a
    message (639 and 366 cells). Same cause as sections 37, 50 and 99? transport 34 is wrong too (40 dry cells).
  - `_confirmed!` can reject a step that mf6 accepts after one loose iteration (heads change 2 to 5 cm, OUTER_DVCLOSE 1e-3), and ATS then stops. Seen only when every first try is made to fail (transport 21 and 29,
    exchanges 1), so check it with the test above and leave it if it does not occur otherwise.
- From T9.24, by cause, before T9.25 (23 of 390 models WRONG, 16 that stop or take too long; seeds in `docs/dev/test_suite.md`):
  - A large conductance (GHB, CHD) times the resolution of a Float32 head, budget only: 9 models, and flow 129 (inferred). Other closures and preconditioners do not help. Compute that flow from the offset heads or detect it.
  - Accepted too early: transport 24, 120, 192, 200, flow 11, 137. See first what T9.25 leaves of them.
  - Float32 flows times large concentrations (groundwater age): transport 72, 92, 100, 160. REWET: transport 34. Not examined: transport 122.
- From earlier cards, by cause:
  - XT3D (T9.6, T9.23): 15 of 492 models do not converge. Some are two-cycles at about twice the floor of the row tolerance, and the number of outer iterations of some steps is chance
    (3 to 50 of 50). Compare accepting such cycles within about 4 times the floor with compensated concentrations (`c + c_low`) and their row tolerance. Cases: `docs/dev/precision.md`, section T9.6.
  - A small signal on a large background is up to 0.06 off, where mf6 is 8.7e-4 off (T9.23). Compensated concentrations may solve this too, and temperatures need the answer (T10.1).
  - Dry cells of an in-memory NEWTON flow model (T9.19): UPSTREAM 94 of 174 with recharge of 1e-9 or 1e-12 of the usual one, 4 of 160 with more; CENTRAL 118 of 291. Float32 heads cannot
    resolve such small recharge. Find the cause for CENTRAL; for the tiny recharge apply decision 16.
  - Wrong without a message (T9.10; first in this part): with ATS, `:single` can end beyond the limit of decision 16 and report success: seeds 3, 36 and 95 of `t910r_sweep.jl` (7.9, 0.014 and 0.0013 of the
    largest concentration) and seed 156 of `t910_sweep.jl` (immobile domain, 0.012). Detect it and stop with an error that names `:mixed`, or solve it.
  - The closure floor eps·max|c| (T9.10): a linear model toggles by just more than it and never converges (seed 193 of `t910r_sweep.jl`). Not understood: seed 1 of `t910_sweep.jl` (Freundlich, UTVD), and
    seed 73 (Freundlich), which stops in `:double` on rocm and, with input changed by 1e-15, on CPU in 2 of 10 cases, mf6 in none.
- Closed here: transport on a loosely solved flow field (T9.21) and zero-order decay in IST6 (T9.9), each one or two models, get no work of their own unless the sweep finds them off by the measure of PLAN.md section 4.
  Jacobi for XT3D in `:single` went to T9.12, the check of rearranged formulas to the rules above.
- **End:** one implementation round and its review. What is left then is a documented limit in `differences.md`, with an error that points to `:mixed`. No further solver card in this phase, unless `:double` or
  `:mixed` gives wrong results.
- Done when: in the standard set `:single` meets decision 16 or stops with an error that names `:mixed`, and the limits are documented; part 1 has no WRONG model in `:double` and `:mixed`
  left that mf6 solves stably, and part 2 leaves these presets bitwise unchanged; both full suites pass.

**T9.23 When to change and keep the preconditioner (S; done 2026-12-26).** Depends: T9.21, T9.8.
- From the review of T9.21: every stress period starts with MC-ILU0 again and can lose up to 100 iterations before AMG takes over
  (100 to 150 ms on 3-D models of 1M cells). Start with AMG when the previous period switched in its first solve.
- Time it on the synthetic global model too: there only the first step needs AMG, and it must not get slower.
- From the review of T9.8: a transport step that fails on the nonlinearity (Freundlich, zero-order decay), while its linear solves
  converge, is repeated with other preconditioners, and `:ilu0` then stays for the stress period: 6.8 instead of 0.64 s per step on 1M cells.
  Do not repeat such a step where that cannot help, or at least do not keep `:ilu0`.
- From T9.7: the same when the limiter of TVD stalls the outer loop (1M cells, steps of 500 days, from step 20): `:auto` repeats the step with
  `:ilu0` and keeps it, 20 s per step. mf6 stalls in the same steps. Consider a floor of 3 to 5 `eps` times the largest concentration for OUTER_DVCLOSE in
  `:single` with TVD and UTVD (cycles of about 5 units in the last digit).
- From T9.6: on XT3D matrices (12 colours) the MC-ILU0 factorisation takes 21 ms per linear step at 267k cells. Jacobi made the step 1.8 times
  faster before the factors were kept between outer iterations; compare again, at 1M cells and with TVD too, and let `:auto` choose.
- Done when: no new failures or models that are off in a sweep that includes REWET, coupled models, ATS, nonlinear sorption, TVD and UTVD.

**T9.21 Accuracy of flow with loose closures (M; done 2026-12-25).** Depends: T9.20. Approved by the owner on 2026-12-24, also that the last
digits of flow models that converge now change: "We always want the results to be as close to mf6 as possible."
- From the review of T9.20, 208 models, `:double`: 22 have an error above 1e-3 and more than 10 times that of mf6 against a
  tight reference, on every grid shape except rows, also with the SIMPLE and MODERATE defaults (0.0043 m against 4.4e-5; 0.016 against
  0.0014). `:mixed` 21, `:single` 19 of 199. The convergence test is mf6's; it looks at the change per iteration, and with the
  slower multicolour ILU0 a small change leaves a larger error.
- Remedies, models that are off / not converged / flow inner iterations: now 22 / 0 / 214,556; inner closures x0.1
  3 / 1 / 280,270; `:amg` for all 0 / 4 / 24,363; `:ilu0` for all 0 / 1 / 98,162; a confirming solve 3 / 1 / 248,314
  (157 models).
- rocm, `:mixed`, 1M cells, ms per step now / inner x0.1 / `:amg`: confined plan view 240 / 297 / 31, box 106 / 200 / 93,
  section 166 / 312 / 33; convertible plan view 25 / 30 / 89, box 76 / 123 / 416.
- Proposal: `:auto` = `:amg` for flow with a constant matrix (confined, no Newton), else `:mc_ilu0` with inner closures x0.1;
  `:mc_ilu0` or `:ilu0` as the second try after `:amg`. The mix was not run as a whole.
  Accuracy comes first: if another choice is closer to mf6, take that one and report its cost.
- Done when: a sweep of 200 models has at most 1 % that are off and no new failures; small models, the Indus and the global
  model are timed on rocm (time and memory); parity table and docs updated; both full suites pass.
- Also: name both preconditioners in the error after two failed tries.

**T9.24 Random models against MF6: one tool in the repository (M; done 2026-12-27).** Depends: T9.10.
- Why: seven cards wrote their own sweep script (1,367 lines in 8 files), in a temporary folder that a reboot clears. The scripts for T9.5 and T9.15–T9.20 are gone. About 20 engine cards are still to come.
- Start from `t923_sweep.jl` (flow and coupled models with text input, `gen`, `run` and `join`), the kinds of model of `t96`, `t97`, `t98`, `t99`, `t910` and `t910r_sweep.jl` in the session's scratchpad, and the generators in
  `test/dispersion_models.jl` and `test/transport_exchange_models.jl` (T9.10). Reuse the generators, do not copy them. Save those scripts first: a reboot clears the folder.
- Deliver, in `validation/sweep/`:
  1. **Families** of models from a seed: *flow* (all grid shapes, confined, convertible, NEWTON, REWET, DEWATERED with PERCHED, exchanges, ATS, MXITER, many periods), *transport* (schemes, dispersion, reactions, IST, flow in
     memory and from files) and *exchanges*. IMS settings are drawn from the defaults and ordinary closures; tight closures are one of the draws. A later package adds a family or an option, not a script.
  2. **Reference runs** per model, kept and used again: mf6 as it is, mf6 tight, and mf6 changed (closures × 0.5, RCM ordering, input changed by 1e-14, input rounded to Float32). The last ones measure how
     sensitive mf6 itself is.
  3. **A verdict** per model and preset: agrees, off, undetermined, does not converge, mf6 fails too (PLAN.md section 4). One line per model with its seed, so that one model can be run again alone, and a table per family.
  4. **Comparison of two versions** of the engine: bitwise equal, new failures, mended, twice as far from mf6 or closer.
  5. **Limits:** a maximum number of processes (6 by default) and a check of the free memory before each start, a time limit per model, temporary files in a given folder and removed at the end, continuing after a stop.
- **Outside the normal tests:** `Pkg.test()`, the tiers and CI do not run it. One unit with a few fixed seeds (at most 20 s) checks that the tool works. A standard set per family, chosen so that all of them take at most 20 min on
  the CPU, is run by engine cards before review; a card with a new package adds a wider run of its own family.
- First use: the standard sets on `main`, with the table in `docs/dev/test_suite.md`. This is the baseline for T9.11, T9.14 and phases 10–12. Findings go to T9.22, or get a card at once if a result is wrong without a message.
- Done when: the baseline is recorded; on the commit before T9.21 (7b345b1) the tool finds models that are off in `:double`, and none or nearly none on `main`; `docs/dev/test_suite.md` says how to use it and add a package.

**T9.25 Transport solves accepted too early in `:double` and `:mixed` (M; done 2026-12-28).** Depends: T9.24.
- Why: found by the first sweep of T9.24. With default settings transport 120 and 184 (nearly steady sections, 775 × 5 and 857 × 6) end without a message with concentrations 29 % and 83 % off in `:double`, mf6 about 1 %. Other
  sizes of this section are wrong in `:mixed` too, up to 5 to 9 times the largest concentration. Of 38 such sections 8 are wrong in `:double` and 7 in `:mixed`.
- Cause (measured in the review of T9.24): `mc_ilu0` does not converge; the repeat with `:ilu0` hands back to `mc_ilu0` in its first outer iteration; the last try of T9.21, `mc_ilu0` with only the closures of IMS, is accepted. In 120
  INNER_RCLOSE is as large as the whole inflow. mf6 needs 24 outer iterations with its ILU0.
- Options measured on the 38 sections, wrong in `:double` / `:mixed`, time: now 8 / 7, 211 / 47 s; `:ilu0` without handing back 4 / 4, 21 / 19 s; `:amg` as the fallback 0 / 0, 4 s each. A tighter `InnerGoal` does not help.
- Deliver: a fallback for transport that solves these, and a last try whose result is never accepted silently when it misses the goal by much. Compare the options on all of: XT3D, TVD and UTVD, CENTRAL (in T9.20 `:amg` failed on 7
  of 150 that others solved), strong advection, exchanges, sorption and decay, and 1M cells for time and memory. Take the option closest to mf6.
- Same part of the code:
  - transport 66 stops in `:mixed`: the diagonal of the flow matrix spans 1 to 1.7e8, AMG meets the closure but not the goal and hands back to `mc_ilu0` for good.
  - A preconditioner chosen by the user (`:mc_ilu0`, `:ilu0`; 120): the flow solve is accepted at loose closures, heads 408 to 670 m off without a message. transport 66 with `:amg`: nearly dry cells keep residual noise.
  - Two random models with mf6's NEWTON flows and TVD or UTVD that stop in `:double` where mf6 converges (review of T9.9; was part 1 of T9.22). Seeds: `t99_sweep.jl`.
- Random models: add a family option for steady sections of other sizes, so that the standard set does not depend on two seeds.
- Done when: 0 WRONG and no failure (apart from exchanges 15, at OUTER_MAXIMUM) in the standard set and the 38 sections in `:double` and `:mixed`; no model that agrees now gets worse; large models are not slower; both full suites pass.

**T9.4 SRC, SPC6 and observations (M; done 2026-12-24).** Depends: T9.3.
- Read: `gwt-src.f90`, `tsp-ssm.f90` (`source_fileinput`), `Model/ModelUtilities/TspSpc.f90`,
  `tsp-obs.f90`.
- Deliver: SRC with HIGHEST_SATURATED; SSM FILEINPUT with SPC6 in list and array form, MIXED,
  time series and time-array series; OBS6 for concentration, flows and the GWT packages;
  `DEPENDENT_VARIABLE_SCALING`.
- Use cases: autotests `src01`, `src02_ha`, `ssm01fmi`, `ssm02`–`ssm05`, `spc_ts`, `obs01`,
  `obs02`, `dvscale`.
- From T9.2: the MAXBOUND check of SPC6 against the flow package needs NBOUND of the budget file
  when the flow comes from FMI6.
- From T9.1: DEPENDENT_VARIABLE_SCALING must be set for all models of a solution (error in
  `sln_ar`); FLOW-JA-FACE observations between cells that are not connected. For all packages,
  GWF too: mf6 does not read a PERIOD block after the one for period NPER, so blocks 3, 2 with
  NPER 3 are accepted; our block reader does not know NPER and rejects them.
- From T9.3: `test/transport_runs.jl` strips OBS6 from the reference models; restore it. Check
  the NOCHECK option together with CNC. This card and T9.5–T9.10 each remove the packages they
  add from the `NOT_RUN*` lists in `docs/compat_tables.jl`.
- Done when: the autotests pass and budgets match per package.

**T9.5 Dispersion without XT3D (M; done 2026-12-24).** Depends: T9.3.
- Read: `gwt-dsp.f90` (`calcdispellipse`, `calcdispcoef`, `dsp_fc`, `dsp_cq`).
- Deliver: DIFFC, ALH, ALV, ATH1, ATH2, ATV and their defaults, XT3D_OFF. The dispersion
  ellipse and the coefficients are kernels, computed again only when the flow changed.
- Use cases: `mt3dms-p01b`, `p03`, `p02c`, `keating` (Newton flow with
  FLOW_IMBALANCE_CORRECTION); autotests `dsp01`, and the XT3D_OFF cases of `dsp02`–`dsp05`.
- From T9.3: concentrations in dry cells of a NEWTON flow model (`keating`) are not determined,
  in mf6 either: leave those cells out of the comparison.
- From T9.17: in Float32 a transport row counts as solved within a tolerance that includes `|a_nn|` times the
  INNER_DVCLOSE floor. It was checked for advection only; check it with dispersion (small and
  large concentrations).
- From T9.4 (in `:double` too): with an in-memory Newton flow and cells of zero saturation, rounding flows of about 1e-13
  replace the concentration that mf6 keeps in such a cell. After rewetting the difference is 0.25 (relative), and
  `:single` gives a ConvergenceError. With mf6's flows through FMI6 we match to 2e-11. Find out which flow differs
  and match mf6; this also concerns `keating`.
- From T9.4: run `src01`, `ssm01` and `ssm01_gp` with their DSP6.
- Done when: they meet section 4.2; the assembly test passes on DIS, DISV and DISU.

**T9.6 Dispersion with XT3D (L; done 2026-12-26).** Depends: T9.5.
- XT3D is MF6's default for dispersion. The 2-D and 3-D examples mostly use it.
- From T9.5: run `dsp01b`, `dsp02a`, `dsp03b`, `dsp04b`, `dsp05`, `ssm01` and `ssm01_gp` with XT3D as well.
- From T9.8: add `mt3dms-p10`. As the later of T9.6 and T9.7: add `hecht-mendez-b` and `-c` and `moc3d-p02tg`, and run `ssm01`, `ssm01_gp`, `ssm01fmi`
  and `moc3d01_zod` with their own XT3D dispersion (now XT3D_OFF).
- From T9.7: the new rows must keep the page `results.html` under 200 KiB (120 now); split the transport table if needed.
- From T9.18: on a DISU row along x with ANGLDEGX 180, mf6 computes qy as rounding / sin(pi) (87 where qx is 0.01), so the
  dispersion is noise: ours differs by up to 0.1 in concentration, and `:single` does not converge. Match it if
  possible, else document it.
- Read: `gwt-dsp.f90`, `Model/ModelUtilities/Xt3dInterface.f90`, `Xt3dAlgorithm.f90`;
  `src/gwf/xt3d.jl`, `src/gwf/xt3d_var.jl` and the reports of T6.5 and T6.14.
- Deliver: XT3D coefficients on the device from the dispersion tensor of each cell, computed
  when the flow changes; XT3D_RHS. The GWF engine computes its coefficients on the host.
  Share the device version with GWF only if that keeps GWF results bitwise equal.
- Use cases: `mt3dms-p04a`, `p04c`; with T9.7 also `p04b`, `p05`, `p07`–`p09`,
  `synthetic-valley` (DISV, flow from mf6); autotests: the XT3D cases of `dsp02`–`dsp06`.
- From T9.1: mf6 6.8.2 crashes on every model with XT3D_RHS in DSP (`dsp_ad` → `xt3d_fcpc` →
  `xt3d_get_iinmx`: arrays of size 0 when `ixt3d = 2`). There is no reference for it; compare
  with the solution of XT3D on the left-hand side. DSP_XT3D_RHS on a GWT-GWT exchange runs.
- Done when: these meet section 4.2, and the cost per step is reported for a grid the size of
  `hecht-mendez-b` (266,000 cells).

**T9.7 TVD and UTVD (M; done 2026-12-26).** Depends: T9.3.
- From T9.5: run `ssm01` and `ssm01_gp` with their TVD scheme.
- From T9.8: add `moc3d-p01c`, `p01d` and `ex-gwt-stallman`. The later of T9.6 and T9.7 also adds `hecht-mendez-b` and `-c` and runs `mst05` and
  `moc3d01_zod` as they are (now with XT3D_OFF and UPSTREAM).
- Read: `InterpolationScheme/TVDScheme.f90`, `UTVDScheme.f90`,
  `Gradient/LeastSquaresGradient.f90`, `CachedGradient.f90`.
- Deliver: SCHEME TVD and UTVD, with the high-order part on the right-hand side as in MF6.
- Measure how the outer loop converges in mf6 itself at tight closures. If a limiter stalls,
  use the loosest closure that keeps both engines within section 4.2, and record it.
- Use cases: the other 18 `adv-schemes` runs; `moc3d-p01a`, `p01b`, `moc3d-p02`, `mt3dms-p06`;
  autotests `adv05` and the TVD cases of `adv01`–`adv04`.
- From T9.4: run `ssm01fmi` with TVD as in the autotest (it ran with UPSTREAM).
- Done when: all 36 `adv-schemes` runs pass on structured, triangle and Voronoi meshes.

**T9.8 Decay and sorption (M; done 2026-12-26).** Depends: T9.3.
- Read: `gwt-mst.f90` (`mst_fc_dcy`, `mst_fc_srb`, `mst_fc_dcy_srb`, `get_zero_order_decay`),
  `Model/TransportModel/Isotherm/`.
- Deliver: first-order and zero-order decay (a negative zero-order rate is production, which
  gives groundwater age), linear, Freundlich and Langmuir sorption, decay of the sorbed mass,
  SORBATE output.
- Use cases: `mt3dms-p01c`, `p01d`, `p02a`, `p02b`, `mt3dsupp631`, `ex-gwt-stallman` (heat as
  a solute), `mt3dms-p10`; autotests `mst01`–`mst08`, `moc3d01_zod`.
  New: an age test on a small synthetic model against mf6.
- Done when: they meet section 4.2, budgets included.

**T9.9 Immobile domain (IST6) (M; done 2026-12-27).** Depends: T9.8.
- Read: `gwt-ist.f90` (`ist_fc`, `ist_cq`, `get_ddterm`, `get_hcofrhs`).
- Deliver: one or more IST packages, with their own sorption and decay, the CIM file and the
  separate IST budget.
- Use cases: `mt3dms-p02d`–`p02f`, `mt3dsupp632a`–`c`; autotests `ist01`–`ist03`, `moc3d01_zod` c and d.
- From T9.8: reuse the isotherms and `zero_order_decay` of `src/transport/mst.jl`. Show with a model that the factor 10 of `_evaluation_size`
  is needed, or remove it. In Newton models with drying cells, compare through FMI flows.
- Done when: they meet section 4.2 for both domains.

**T9.10 GWT–GWT exchanges (L; done 2026-12-27).** Depends: T9.6, T9.7, T9.8.
- Read: `Exchange/exg-gwtgwt.f90`, `exg-gwfgwt.f90` (`gwfconn2gwtconn`),
  `Model/Connection/GwtGwtConnection.f90`, `GwtInterfaceModel.f90`.
- Deliver: GWT6-GWT6 exchanges with ADV_SCHEME, DSP_XT3D_OFF and DSP_XT3D_RHS, on top of the
  GWF exchange engine (T6.6, T6.15), and MF6's check that both exchanges have the same data.
- From T9.2: `exchange_flow` (device view of the exchange flows) has no direct test yet.
  `CellStatus` uses the connectivity of each model alone.
- From T9.3: a `TransportModel` holds one GWT model. Several GWT models in one solution need a
  merged one, as `GwfModel` has. GWT models whose flow models share a solution already run.
- Use cases: `gwtgwt-p10`; autotests `adv01_gwtgwt`–`adv03_gwtgwt`, `dsp01_gwtgwt`,
  `ats_gwtgwt`, `gwtgwt_oldexg`.
- From T9.9: `exchange` of a `TransportModel` sums its immobile domains; a merged model needs those of every part.
- From T9.6: run `dsp06` whole (several GWT models in one IMS; now its pairs a and b run separately).
- From T9.7: port how mf6 treats connections with mask 0 on exchanges in the high-order part of TVD and UTVD.
- Done when: they pass, and a split model equals the single model in the autotests that
  compare the two.

**T9.11 Stepping API, BMI, builder and writer (M; done 2026-12-28).** Depends: T9.4.
- Read: `src/stepping.jl`, `src/bmi.jl`, `src/builder.jl`, `src/mf6_writer.jl`.
- Deliver: libmf6 addresses of the transport model (`<gwt>/X`, CNC and SRC `BOUND`, SPC
  concentrations) as host mirrors and device arrays; `build_*` functions for the GWT packages;
  `write_simulation` for GWT.
- Use cases: a round trip builder → files → mf6 against builder → engine; address tests against
  libmf6 on `mt3dms-p03`.
- From T9.3: `write_simulation` drops EXPORT_ARRAY_ASCII. Add a budget check of the
  FLOW-CORRECTION term to the `transport` test group; only `flow_field` checks that rate now.
- From T9.20: a step that does not converge is repeated only by `do_time_step`. The ModflowCoupling patches loop over `solve`
  themselves, so they get no repeat: let the patch call `do_time_step`. Look at ATS periods and MXITER > 1 as well.
- From T9.21: such loops, ATS periods and MXITER > 1 do get the switch to AMG within a solve, but not the extra tries of a
  failed step. 3 of 146 random REWET models needed those, so test coupled runs with REWET that converged before T9.21. Add to the tool of T9.24 a way to run a model through such a loop,
  and compare it with `run` on the flow family (REWET, ATS, MXITER).
- Done when: the round trip and the address tests pass.

**T9.12 Performance and global groundwater age (L).** Depends: T9.6, T9.7, T9.8, T9.11, T9.22.
- Deliver:
  1. Benchmarks with sections (coefficients, assembly, solve, budgets, output) for
     `hecht-mendez-b`, `keating`, `synthetic-valley` and `global5m`, against serial mf6.
  2. A transport model on the synthetic models (`benchmark/synthetic.jl`): porosity, and age
     as zero-order production, steady flow first, then transient. Compare with mf6 on `tiny`
     and `indus`; report time and memory at `global5m`.
  3. The global age run on the real 5′ model, as a test of size and speed. Porosity is a uniform
     0.2, a stand-in that a map can replace later (PLAN.md section 8, decision 14). Compare only
     the spatial pattern with Gleeson et al. (2016); the ages themselves are not meaningful.
  4. Improvements for what the profile shows. Set targets from the baseline before optimising,
     as in Phase 4.
- From T9.7: `formulate!` costs 0.2 to 0.8 ms (TVD) and 0.9 to 1.5 ms (UTVD) extra on 1M cells, depending on the model: find out why. The arrays of
  UTVD take 281 MiB there.
- From T9.14: a confined BUY6 model of 1M cells takes 102 ms per step for flow, 51 without; the rest is iterations of BiCGSTAB. Over 10 steps mf6 is 1.2e-4 m off in 80 s, ours 4e-11 m in 2 to 3 s.
- From T9.22:
  - Six options for the goal are compared in `docs/dev/precision.md` (time against WRONG models). The chosen one makes the confined 1M box 41 % slower than before (`:mixed`; errors 6e-7 → 8e-8 m), the confined box and
    steady transport in `:single` about twice as slow.
  - exchanges 3163 (BUY6) is still 2.2 mm off in every preset (limit 1 mm, OUTER_DVCLOSE 0.1 m), and mf6 is stable there. 1/50 in every solve solves it, at a higher cost. Weigh this with the options above.
  - No test fails without `_rounded_correction_term` or `_above_tolerance_term` (Float32): add one or remove the rule. ex-gwf-bump-p01a in `:single` takes 81 outer iterations instead of 14.
  - Run ModflowCoupling's `parity` and `indus` groups once: it reads `:single` heads without their second part.
- From T9.14, tests: the full rocm suite takes 15.4 min (budget 12), the CPU suite 9.2 (8). Bring them back within the budgets.
- From T9.23: if T9.22 solved the stalls of XT3D in `:single`, try Jacobi first there too: 1M cells 230 → 132, 239 → 184, 240 → 188 ms per step
  (measured with a looser goal than the final one of T9.23).
- **More accurate than MF6 is not a goal (owner, 2026-12-28).** On nearly steady 1M-cell models T9.25 is far closer to the exact solution than mf6 at the same IMS settings. The aim is parity
  with MF6, so part of that work can probably be saved.
  - Measured on rocm, `:mixed`, first four steps, against serial mf6 6.8.2 (one run each, other tests running beside mf6). Errors in the concentration, over all steps, against a tight run of the same
    program; the sources are at most 1:

    | model | mf6 | error | T9.25 | error |
    |---|---|---|---|---|
    | box, UPSTREAM | 40 s | 36 | 3.8 s | 9.4e-6 |
    | plan, UPSTREAM | 62 s | 3.5 | 1.6 s | 5.0e-6 |
    | box, CENTRAL | 35 s | 91 (step 4: 0.6) | 3.8 s | 2.3e-5 |
    | plan, CENTRAL | 23 s | 6.7 (step 4: 0.7) | 5.2 s | 4.3e-6 |

    (UPSTREAM: the tight mf6 run was stopped after step 1, so mf6's error is that of step 1.) T9.21 did the same for flow: a 1M-cell section went from 3.2 to 110 ms per step, with heads
    1e-5 m off where mf6 is 10 m off.
  - Look for the time in: `InnerGoal` (0.05 × closures, a tenth of the first residual), `LAST_SOLVE` of T9.22 (one more outer iteration), extra outer iterations after the closures are met, and later steps that start near their solution
    (plan CENTRAL: 28 and 14 iterations of ILU0 in steps 3 and 4, 771 and 402 ms).
  - Limits: loose acceptance is what gave the wrong results of T9.21 and T9.25. A faster option must keep the standard set of T9.24 without a new WRONG or failure in `:double` and `:mixed`, and must
    not be further from the tight run than mf6 is on any model where it changes the result by more than the limits of PLAN.md section 4. Report time and error of each option; the owner chooses.
  - Put these models, and ordinary TVD ones of the same size, in the benchmarks, timed with mf6 on an idle machine (mf6 does not converge on the TVD box in step 1), and give the comparison in `docs/src/performance.md`.
- Done when: the numbers are in `benchmark/results/`, flow and transport fit on the GPU at
  `global5m`, and `hecht-mendez-b` and `-c` meet section 4.2.

**T9.13 User manual and gallery for GWT (M).** Depends: T9.12, T9.14 (all other cards merged).
- Deliver: supported packages, differences, results table, a getting-started section on
  coupled flow and transport, performance numbers. Gallery pages from the MF6 examples, for
  instance `mt3dms-p01`, `adv-schemes` and `keating`, and one on groundwater age. Remove GWT
  from the lists of what is not supported.
- From T9.7: document that an FMI run from our own NEWTON flow files can differ from a run in memory (up to 0.16 in concentration): the rule for dry
  cells (T9.19) holds in memory only, and the files have the flows of the flow model, as mf6's.
- Done when: the docs build has no warnings. The owner then declares Milestone E.

**T9.14 Variable density (BUY6) (L; done 2026-12-28).** Depends: T9.4, T9.6, T9.7, T9.24, T9.25.
- Why: saltwater intrusion is a common use of a coupled flow and transport model, and BUY was
  excluded only because there was no transport model.
- Read: `Model/GroundWaterFlow/gwf-buy.f90`, `Exchange/exg-gwfgwt.f90`.
- Deliver: density from one or more concentrations, the hydraulic-head formulation and
  HHFORMULATION_RHS, terms for CHD, GHB, RIV and DRN, density output. The terms
  for SFR, LAK and MAW are part of T12.5 (T12.8).
  Check the offset form of heads (PLAN.md section 3.7, rule 1): the density terms contain
  elevations.
- Use cases: `henry-a`, `henry-b`, `saltlake`, `rotate`; autotests `henry`, `henry_nr`,
  `henry_gwtgwt`; test models `gwtbuy-henry*`, `goswami`, `elderRa60`, `elderRa400`.
- Note: Elder-type problems are unstable by nature, so small rounding differences can grow.
  Compare them over a short time or by integral measures, and say so on the results page.
- From T9.0: the tight mf6 runs of the Elder, Goswami and rotate models take 12–24 minutes
  each. Do not repeat them with `--force` on the whole set.
- From T9.10: add `henry_gwtgwt` to `EXCHANGE_CASES`.
- From T9.11: add the address `<flow model>/<package>/AUXVAR_IDM`, live in libmf6: BUY6 (densities) and SSM6 (concentrations) read auxiliary variables of flow packages.
- Random models: add BUY to the flow and transport families of T9.24. Flow and transport depend on each other here, so an error in one feeds the other: compare heads and concentrations.
- Docs: BUY in the supported packages, and a gallery page for the Henry problem.
- Done when: the Henry and salt lake cases meet section 4.2 for heads and concentrations.
