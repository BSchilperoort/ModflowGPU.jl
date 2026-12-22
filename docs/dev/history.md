# Results and conclusions of phases 0–8 (GWF)

What the groundwater-flow part of the project delivered, what was measured, what was
decided and why, and what was left open. The task cards of these phases were removed from
[PLAN.md](../../PLAN.md) on 2026-12-22, when only the multi-GPU card (T7.5) was left.

**Finding the details**

- Card reports are the merge commit messages: `git log --merges --grep "T6.5"`.
- Old card texts: `git show cf7e80c:docs/dev/plan/phase6.md` (`phase0.md` to `phase8.md`);
  the old plan: `git show cf7e80c:PLAN.md`.
- Measurements: [precision.md](precision.md), [scaling.md](scaling.md),
  [mf6_notes.md](mf6_notes.md), [global_inputs.md](global_inputs.md) and
  `benchmark/results/`.
- What is supported now: [support_matrix.md](support_matrix.md) and the user manual
  (`docs/src/compatibility/`).

## 1. Milestones

| Milestone | Content | State |
| --- | --- | --- |
| A: coupling feature set | DIS, confined NPF, STO, the list packages, Picard, budgets, GPU execution | Reached 2026-11-07 |
| B: coupled production runs | ModflowCoupling with the GPU engine, mGV and MODFLOW on one GPU, global 5′ | All cards merged (last 2026-11-15). Not formally declared: see the open questions in section 6 |
| C: generic MF6 GWF | Convertible cells, Newton, time series, DISV/DISU, XT3D, exchanges, OBS, HFB, TVK/TVS, GNC, ATS, CSV output | Complete 2026-12-17 (T6.24) |
| D: beyond MF6 parity | Spherical geometry (T7.2, done 2026-12-17); multi-GPU (T7.5) | T7.5 is parked: this machine has one GPU |

## 2. What was built

| Phase | Result |
| --- | --- |
| 0 Setup | Package scaffold with GPU weak dependencies, reference toolchain (mf6 6.8.2, libmf6, examples), reference runs with tight closures, GPU baseline |
| 1 Input/output | MF6 tokenizer, block, array, list and period readers driven by the DFN files; `SimulationSpec`; HDS, CBC and GRB readers and writers |
| 2 CPU engine | Connectivity, NPF, STO, boundary framework, assembly, PCG and BiCGSTAB with the IMS stopping rules, Picard loop, budgets, output |
| 3 GPU and APIs | Device execution, in-memory builder, MF6 writer, libmf6-like stepping API and BMI, synthetic coupling models |
| 4 Performance | Chebyshev, multicolour Gauss–Seidel and ILU0, AMG, `:mixed` precision, kernel fusion, period-data path |
| 5 Coupling | KA 0.10, `engine = "gpu"` in ModflowCoupling (patch series), device-resident coupling with mGV, Indus parity, global 5′ run |
| 6 Generic GWF | T6.0–T6.24: the features of Milestone C, and MF6's behaviour and messages for unusual input |
| 7 Beyond parity | Spherical geometry (`SphericalGeometry`). T7.1, T7.3 and T7.4 were dropped |
| 8 User docs | Documenter manual on GitHub Pages: guides, compatibility, example gallery, performance, BMI |

## 3. Key results

**Tests at the last engine merge (T7.2, 2026-12-17).** 295,855 tests pass on the CPU
backend and 296,860 on rocm. All 134 "Run parity" lines equal the published
`docs/src/assets/parity.toml` on both backends.

**Real global 5′ model, 31 daily steps, open loop (T5.6)**

| Quantity | Result |
| --- | --- |
| Largest head difference from MF6 6.3.0, `:mixed` and `:double` | 4.4e-11 m |
| Same, `:single` | 2.5e-5 m |
| MODFLOW part of one day, rocm `:mixed`, closure 0.01 m | 65 ms |
| Serial MF6 at the same closure | 3.9 s (about 60× slower) |
| Serial MF6 at closure 5 m | 1.6 s (about 25× slower, and up to 0.51 m from converged) |

**Coupled global run (T5.5b).** 89.0 ms per coupled day (mGV and MODFLOW on one GPU), with
a device pool peak of 5229 MiB in `:mixed`. The 200-year spin-up took 34 s per year. It
did not meet its criterion: the mean head change is 0.0134 m/yr (target 0.01) and the 99th
percentile 0.252 m/yr (target 0.1).

**Solver performance (T4.7, rocm)**

| Target | Result | Met |
| --- | --- | --- |
| `global5m` daily step < 0.1 s, `:single` | 0.086 s | yes |
| `global5m` daily step < 0.2 s, `:double` | 0.217 s (`:mixed` 0.201 s) | no, by 8 % |
| `global5m` steady state + 30 days < 10 s, `:double` | 9.61 s (`:mixed` 8.74 s) | yes |
| Indus < 40 µs per inner iteration | 74 µs | no: launches cost about 5 µs each and waiting for completion about 18 µs |
| `global5m` assembly < 4 ms per outer iteration | 4.98 ms | no |

## 4. Technical conclusions

These hold for the new phases too.

- **Matrix format: CSR only.** SELL-C-σ makes the SpMV 4–8 % faster but needs a second
  copy that is refreshed every outer iteration. A matrix-free stencil over the full grid
  moves more bytes than CSR over the active nodes (T4.5).
- **Preconditioner: multicolour ILU0 by default.** It was the fastest over a steady state
  plus daily steps on every benchmark model. AMG wins only some steady states, but
  ill-conditioned models in `:single` (`ex-gwf-lgrv-gr`, radial grids) need it.
- **Precision: `:mixed` where Float64 exists, else `:single`.** Float64 state and Krylov
  vectors with a Float32 preconditioner keep Float64 accuracy. `:single` meets its criteria
  because of the formulation rules (PLAN.md section 3.7): offsets, flux-form residuals,
  correction solves. Its closures need floors, since Float32 cannot reach 1e-9.
- **No atomics.** Gathering over a node→record map is deterministic, which made CPU/GPU
  comparison tight (often bitwise equal).
- **Small models are limited by launch overhead, large ones by memory bandwidth.** The GPU
  pays off with many cells, many steps or many runs.
- **Tight closures are required for parity.** At production closures MF6 stops early (up to
  1.9 m from its own converged heads on the Indus), so engines cannot be compared there.
- **MF6 parity includes odd behaviour and error messages.** Much of Phase 6 (T6.19–T6.24)
  was spent on these. Porting the input checks together with a package is cheaper than
  returning to them.
- **Explicit channel routing in mGV is unstable for short channels** (below about 3.6 km at
  its time step). Masking everything north of 60°N removes them (shortest left: 4639 m).
- **MVR6 has no use without the advanced packages.** Only LAK, MAW, SFR and UZF can receive
  the water it moves, so it got no card in phase 6. It is now part of phase 12, with those
  packages (T12.7).

## 5. Decisions of the project owner

PLAN.md section 8 keeps the numbers and a short form, because code and patches cite them.

1. **Data (2026-11-06, updated 2026-11-14).** Indus inputs in `/home/bart/data/modflow/data`
   (`INDUS_DATA`); global inputs in `/home/bart/data/modflow/global_data`, with the mGV
   parameters and WFDE5 forcing listed in PLAN.md section 2. Never copied into the repository.
2. **ModflowCoupling changes (2026-11-06)** are a patch series in
   `patches/modflow-coupling/`: no fork, no upstream PRs, no edits to the owner's checkout.
3. **Name (2026-11-06):** `ModflowGPU.jl`.
4. **30″ as a stretch goal (2026-11-06).** Superseded by decision 11.
5. **GPU tests run only on this machine (2026-11-06).** CI runs CPU tests and formatting.
6. **Git workflow (2026-11-07).** Local card branches, independent review, local
   `--no-ff` merge with the card report as message, push of `main`. No GitHub PRs.
7. **KernelAbstractions 0.10 is the minimum (2026-11-11).** mGV uses it too (0.10.7, with
   AMDGPU 2.11), so both load in one environment.
8. **Milestone B includes the real global run (2026-11-11).** Done in T5.5b.
9. **Production closures (2026-11-14).** `outer_dvclose = inner_dvclose = 0.01` m for the GPU
   engine; the mf6 engine keeps 5 m. On daily Indus steps 0.01 stays within 1.5e-4 m of the
   tight heads, against 0.15 m at 5, for 20–40 % more time.
10. **Domain of the global run (2026-11-15).** Everything north of 60°N is masked out;
    Greenland and the Arctic are not modelled.
11. **Phase 7 scope (2026-11-16).** No longitude wrap-around (T7.1: very little land crosses
    the date line) and no 30″ work (T7.3, T7.4). Spherical geometry (T7.2) and multi-GPU
    (T7.5, now for global 5′) stay.

Also: the user manual decisions of 2026-11-17 (Documenter on GitHub Pages, gallery from the
MF6 examples), reduced test runs for cards that do not touch the engine (2026-11-18), and
"always match MF6" (2026-12-15). The rules that follow from them are in PLAN.md section 2.

## 6. Open questions for the owner

1. **Global spin-up:** continue from
   `/home/bart/data/mGV/global_60N/runs/spinup/checkpoint_y0200`, or accept the present
   state? The answer also decides whether Milestone B is declared reached.
2. **Forcing:** the spin-up used 1979 only. mGV's gridded reader ignores the scale, offset
   and fill value of int16 data, so other years need a fix in mGV first.
3. **Closed-loop parity criterion of T5.4:** baseflow differs by 2.2e-6 against a criterion
   of 1e-6. Proposal: an open-loop replay plus a 31-day closed loop.
4. **Heads far above the surface:** up to 105 m above the cell top in the lower Amazon. This
   and the circulation of water between rivers and aquifer are questions about the model
   parameters, not the engine.
5. **Spherical geometry in ModflowCoupling:** adopting it changes east-west conductances by
   1/cos φ and north-south ones by cos φ, and drops the K33 ratio and the RCH/EVT area
   factor. The mf6 engine would then need a DISU writer.
6. **Public DIS→DISU converter:** only the tests have one.

## 7. Known technical leftovers

None of these has a card. Pick one up when a model needs it.

- **Rejected combinations** (`MF6UnsupportedError`; details in the support matrix): XT3D or
  GNC6 with convertible cells or NEWTON in a multi-model solution; HFB6, TVK6 or TVS6 in a
  multi-model solution; NEWTON models with STO next to models without; XT3D with convertible
  cells and ANGLE2; GNC6 with XT3D; implicit with EXPLICIT GNC6; TVK6 with HFB6; XT3D on a
  spherical grid.
- **Not compared with MF6:** ATS with several solutions.
- **Builder:** `build_tdis` has no ATS keyword.
- **Precision:** river losses in `:single` differ by up to 0.73 % on 117 record-days of the
  coupled run, by rounding.
- **SPDIS** connection vectors between two spherical models use centres in degrees (matters
  only for diagonal exchange connections).
- **EVT:** no test that EVT without PETM0 and with the head above the surface raises
  `ConvergenceError`; PETM0 missing while a time series is active is not covered.
- **Performance:** no switch of preconditioner between solves; the finest AMG level is
  untyped (`fine::Any`); the real global replay was not timed again after T4.7.
