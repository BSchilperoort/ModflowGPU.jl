# Phase 11: Particle Tracking (PRT), Milestone G

Task cards for this phase of [PLAN.md](../../../PLAN.md). Read PLAN.md sections 1–4 and 6
first: section 3.9 has the architecture, 4.2 the criteria, 4.3 the use cases.

Size: S ≈ < 1 day of agent work, M ≈ 1–3 days, L ≈ > 3 days. Fortran files are under
`reference/modflow6/src/`; `Method/`, `Domain/` and `Particle/` are in
`Solution/ParticleTracker/`. The rules at the top of [phase9.md](phase9.md) apply here too.
Example names are short: `mp7-p01` is `reference/mf6examples/ex-prt-mp7-p01`; autotest `dry` is
`reference/modflow6/autotest/test_prt_dry.py`.

**What differs from the other models**
- There is no matrix and no iteration. MF6 calls `prt_solve` once per time step, after the flow
  has converged.
- The hard part on a GPU is uneven work: one particle crosses ten cells, another ten thousand.
- MF6 supports PRT on DIS and DISV only, so this phase does too.
- There is no solver to repair, but a flow that is only rounding can decide which face a particle leaves by, as it
  chooses the second upstream cell of TVD (T9.7). So compare with mf6's own flow files first, then with our flow in memory,
  and use mf6 with flows changed by 1e-14 to tell a tie from an error.

---

**T11.1 Input and flow for PRT (M).** Depends: T9.0, T9.2.
- Read: `prt-*.dfn`, `exg-gwfprt.dfn`; `Model/ParticleTracking/prt.f90`, `prt-fmi.f90`,
  `prt-mip.f90`, `prt-prp.f90` (options and checks); `Particle/ParticleReleaseSchedule.f90`.
- Deliver: definitions, specs, loader and checks for PRT6, EMS6, MIP, PRP and OC, with FMI6 as
  the flow source. The net boundary flow per cell and per face (IFLOWFACE), from the package
  flows of the `FlowField`. The particle state as arrays on the device.
- From T9.2: with a GWF6-PRT6 exchange, mf6 never links the storage flows (`inmst` stays 0), but
  it uses them from FMI6 files. `GwfFlows` always has them, so ignore them with the exchange.
  The dry and rewet rule of PRT differs from `set_active_status!`: a cell with IBOUND 0 and a
  wet flow cell becomes active.
- Use cases: all PRT examples and autotest inputs of PLAN.md section 4.3 parse; autotest `fmi`
  for the flow input; `iflowface`, `faceflows` for the face flows.
- Done when: the inputs load, and face flows equal MF6's on DIS and DISV.

**T11.2 Pollock tracking on DIS (L).** Depends: T11.1, T9.24.
- Read: `Method/MethodDis.f90`, `MethodCellPollock.f90`, `MethodSubcellPollock.f90`
  (`track_subcell`, `pick_exit`, `calculate_dt`), `Method.f90`, `Particle/Particle.f90`.
- Deliver: the tracking kernel (one work item per particle), exit from a cell and entry into
  the next one, the event buffer that pauses and resumes a particle, compaction of the active
  particles, retardation and porosity. Port the rules for ties and nearly equal velocities.
- Precision: local coordinates per cell, time in Float64 or compensated. Confirm the criteria
  of PLAN.md section 4.2 for paths, positions and times.
- Random models: add a *tracks* family to the tool of T9.24: the flow models of that tool on DIS, random release points,
  corners and faces included. T11.5 adds DISV and T11.7 dry cells. A particle whose path changes in mf6 itself, with flows
  changed by 1e-14, counts as undetermined.
- Use cases: the first release of `mp7-p01`; autotests `fmi`, `rotated_rect`,
  `release_point_edge`, `clamp`; the exponential velocity solution in one cell as a unit test.
- Done when: cells, coordinates and times meet section 4.2 on both backends, and CPU and rocm
  give the same sequence of cells.

**T11.3 Release, termination and time stepping (M).** Depends: T11.2.
- Read: `prt-prp.f90`, `prt.f90` (`prt_ad`, `prt_solve`), `ParticleReleaseSchedule.f90`.
- Deliver: release by RELEASE_TIMES, RELEASE_TIME_FREQUENCY and period settings (ALL, FIRST,
  LAST, FREQUENCY, STEPS); LOCAL_Z; COORDINATE_CHECK_METHOD; several PRP packages; STOPTIME,
  STOPTRAVELTIME, STOP_AT_WEAK_SINK, stop zones, EXTEND_TRACKING; MF6's termination codes
  (2, 3 and 5–10); particles that continue over time steps.
- Use cases: `mp7-p01` complete (3801 particles, 2 packages), `mp7-p03` (transient flow, 1000
  particles, LOCAL_Z); autotests `release_timing`, `release_coord_check`,
  `stoptime_before_release`, `stop_zones`, `iflowface_stopzone`, `weak_sinks`.
- Done when: all particles end in the same cell with the same code as in MF6.

**T11.4 Track output, events and budgets (M).** Depends: T11.3.
- Read: `prt-oc.f90`, `Particle/ParticleTracks.f90`, `Particle/Events/`, `prt.f90`
  (`prt_cq`, `prt_cq_budterms`, `prt_bd`).
- Deliver: binary and CSV track files of the model and of each PRP, the TRACK_* event options
  and TRACKTIMES, the mass budget and its CSV, FLOW-JA-FACE of particle mass. A reader for
  track files, and an endpoint table for users.
- Choose how to count particles per face and cell (sort, or `Int32` atomics) from
  measurements. Both give the same integers in any order.
- Use cases: all 77,724 rows of `mp7-p01` and 22,767 rows of `mp7-p03`; autotests
  `track_events`, `budget`, `libmf6_budget`.
- From T9.0: the upstream assertion of `libmf6_budget` fails with the release mf6 (cause not
  known). Compare with our mf6 run.
- Done when: the sorted track files meet section 4.2 row by row, and budgets are equal.

**T11.5 DISV: rectangular and quad-refined cells (M).** Depends: T11.4.
- Read: `Method/MethodDisv.f90`, `MethodCellPollockQuad.f90`, `Domain/CellDefn.f90`,
  `CellRectQuad.f90`, `CellUtil.f90`.
- Deliver: cell polygons on the device, the choice of method per cell as in MF6, and tracking
  through quad-refined cells.
- Use cases: `mp7-p02` (3×651 cells, forward and backward) and `mp7-p04` (1974 cells,
  backward), both with the reversed flow files of T9.0; autotests `disv_vert`,
  `quad_refinement`, `vertex_order`.
- From T9.0: the upstream snapshots of `disv_vert` and `quad_refinement` fail with the release
  mf6; compare with our mf6 runs. Their "ternary" cases run Pollock, because the release mf6
  rejects DEV_FORCETERNARY, so they prove nothing about the ternary method.
- Done when: they meet section 4.2.

**T11.6 Ternary method for general polygons (L).** Depends: T11.5.
- Read: `Method/MethodCellTernary.f90`, `MethodSubcellTernary.f90`, `TernarySolveUtils.f90`.
- Deliver: vertex velocities, the triangle subcells, the exit search with
  EXIT_SOLVE_TOLERANCE, DEV_FORCETERNARY and the solution methods MF6 offers.
- Precision: the exit search is iterative and sensitive. If `:single` cannot follow MF6's
  path, compute the search in Float64 where the backend has it, and document the limits
  elsewhere.
- Use cases: the particle part of `ex-gwe-prt`; autotests `triangle`, `voronoi1`, `voronoi2`,
  `ternary_methods`, `exit_solve_tolerance`.
- From T9.0: the release mf6 rejects `DEV_` options. There is no reference for the ternary
  method on rectangular cells, and `ternary_methods` runs without its choice of root finder.
- Done when: they meet section 4.2 in `:double` and `:mixed`; `:single` limits are measured.

**T11.7 Dry cells and the water table (M).** Depends: T11.4.
- Read: `Method/MethodCellPassToBot.f90`, `Method/MethodCell.f90`, `prt-prp.f90` (DRAPE,
  DRY_TRACKING_METHOD).
- Deliver: DRAPE; DROP, STOP and STAY for dry cells; cells whose saturated top moves between
  time steps; Newton flow models, where dry cells stay active.
- Use cases: the particle part of `keating` (24 particles, 8,918 rows, Newton flow); autotests
  `dry`, `watertable`, `drape`, `newton_disv1`, `localz_celltype`.
- From T9.19: with a NEWTON flow in memory, flows below completely dry cells are rounding of about 1e-13 where mf6 often has
  exactly 0. Transport sets them to 0 (`dry_cell_flows!`), files do not have the rule. Find out what mf6 does with particles in such
  cells and whether the rule must hold for the exchange with PRT too (T11.8).
- From T9.0: the upstream check of `watertable` fails with the release mf6; compare with our
  mf6 run. The "ternary" case of `newton_disv1` runs Pollock.
- Done when: they meet section 4.2. The DISV cases may wait for T11.5.

**T11.8 Tracking in the same simulation as GWF (M).** Depends: T11.4.
- Read: `Exchange/exg-gwfprt.f90`; `prt.f90` (`prt_solve`, `prt_cq`); staging in `prt-prp.f90`.
- Deliver: the GWF6-PRT6 exchange with the flow on the device. Tracking is skipped in Picard
  iterations and runs once on the final flow. With ATS, a failed time step leaves the particles
  unchanged. The same when a flow step is repeated with another preconditioner (T9.20). Stepping addresses, builder functions and `write_simulation` for PRT.
- Use cases: autotests `exg`, `ats`; `mp7-p01` and `mp7-p03` again in one simulation.
- Done when: results equal those of the runs with flow files.

**T11.9 Performance, backward tracking, user manual and gallery (L).** Depends: T11.6, T11.7,
T11.8.
- Deliver:
  1. Benchmarks: particles per second for `mp7-p01` with more release points, a Voronoi grid
     (autotest `voronoi_perf`), and 1e6–1e7 particles on `global5m`, against serial mf6 on a
     smaller number. Report memory, output size and how evenly the work is spread.
  2. Improvements for what the profile shows, for instance sorting particles by cell or a
     different buffer size.
  3. A public helper for backward tracking (reversed flow files or a reversed `FlowField`).
  4. An applied case: capture zones and travel times. Check first whether the USGS New Jersey
     release (PLAN.md section 4.3) uses only supported packages; otherwise use a synthetic
     model. Do not add its data to the repository.
  5. User manual: supported packages, differences, results, performance; gallery pages for
     `mp7-p01` and the applied case.
- From T9.0: `voronoi_perf` has inputs only (its track files are about 1 GB); run mf6 when
  needed.
- Done when: the numbers are in `benchmark/results/` and the docs build has no warnings. The
  owner then declares Milestone G.
