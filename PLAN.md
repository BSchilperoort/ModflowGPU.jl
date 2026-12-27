# ModflowGPU: plan for a GPU port of MODFLOW 6

This plan is written to be executed by coding agents, one task card at a time.
The cards are in `docs/dev/plan/phase<N>.md` (section 5). Each card lists its
dependencies, what to read, what to deliver, and how to prove it is done. Do not start a card
before its dependencies are merged.

**State (2026-12-22).** Groundwater flow (phases 0–8) is finished. Its results, conclusions
and open questions are in [docs/dev/history.md](docs/dev/history.md). Next are transport
(phase 9), energy (phase 10), particle tracking (phase 11), and streams, lakes, wells and the
unsaturated zone (phase 12). The multi-GPU card (T7.5) is parked, because this machine has one
GPU.

Section and decision numbers are fixed: source files, tests and patches cite them.

---

## 1. Goal and scope

**Goal.** Run MODFLOW 6 models on GPUs from Julia, with KernelAbstractions.jl (KA)
kernels and GPU backends loaded through package extensions, as in
[mGV](https://github.com/SWIFT-WUR/mGV). Groundwater flow (GWF) works. The next models are
Groundwater Transport (GWT), Groundwater Energy (GWE) and Particle Tracking (PRT), in that
order. After them come the stream, lake, well and unsaturated-zone packages. The first production user is
[ModflowCoupling.jl](https://github.com/SWIFT-WUR/Modflow-coupling), which couples
MODFLOW 6 to mGV for basin to global models at 5 arcmin.

**Correctness standard.** MODFLOW 6 itself is the reference (version 6.8.2). Every feature
is accepted only when it reproduces MF6 results on MF6 input files (section 4).

**Milestones**

| Milestone | Content | State |
| --- | --- | --- |
| **A: coupling feature set** | Confined GWF with the packages of section 1.1, on the GPU | Reached 2026-11-07 |
| **B: coupled production runs** | ModflowCoupling with `engine = "gpu"`, mGV and MODFLOW on one GPU, global 5′ | Cards merged; the owner has not declared it reached (history.md section 6) |
| **C: generic MF6 GWF** | Convertible cells, Newton, time series, DISV/DISU, XT3D, exchanges, OBS and more | Complete 2026-12-17 |
| **D: beyond MF6 parity** | Spherical geometry; multi-GPU domain decomposition at 5′ | Spherical geometry done; multi-GPU parked (T7.5) |
| **E: transport** | GWT on DIS, DISV and DISU, coupled to GWF in memory or from its output files | Phase 9 |
| **F: energy** | GWE, on the transport core of phase 9 | Phase 10 |
| **G: particle tracking** | PRT on DIS and DISV, forward and backward | Phase 11 |
| **H: streams, lakes, wells, unsaturated zone** | SFR, LAK, MAW, UZF and MVR, with their solute and heat packages | Phase 12 |

**In scope for E, F and G**

| Model | Packages |
| --- | --- |
| GWT | DIS, DISV, DISU, IC, ADV, DSP, MST, IST, CNC, SRC, SSM (with SPC6), FMI, OC, OBS; GWF6-GWT6 and GWT6-GWT6 exchanges |
| GWE | DIS, DISV, DISU, IC, ADV, CND, EST, CTP, ESL, SSM (with SPC6), FMI, OC, OBS; GWF6-GWE6 and GWE6-GWE6 exchanges |
| PRT | DIS, DISV, MIP, PRP, FMI, OC; GWF6-PRT6 exchange |
| GWF | BUY (T9.14) and VSC (T10.6), which need a concentration or temperature |

**In scope for H:** SFR, LAK, MAW, UZF and MVR, and the packages that carry solute and heat
through them: SFT, LKT, MWT, UZT, MVT and SFE, LKE, MWE, UZE, MVE. Until phase 12 they are
rejected at load time. A transport or particle model can already use the flows of such a GWF
model: run the flow with mf6 and read its files with FMI6.

**Out of scope** (document it; do not build): CSUB, the API package, channel and overland flow
models (CHF, OLF), and PETSc parallel runs. They are rejected at load time
(`docs/dev/support_matrix.md`).

### 1.1 What the coupling model needs (from `ModflowCoupling/src/mf6_writer.jl`)

- `DIS`: 2 layers, uniform `DELR`/`DELC`, `IDOMAIN` 0/1/2 (2 = CHD cells), `NOGRB`.
- `NPF`: `ICELLTYPE 0` (confined everywhere), `K`, `K33`, default CELLAVG.
- `STO`: `STORAGECOEFFICIENT`, `ICONVERT 0`, `SS`; `TRANSIENT` or `STEADY-STATE`.
- `IC`, `OC` (`PRINT BUDGET ALL`, optional `SAVE HEAD/BUDGET`).
- `CHD` in both layers; `RCH` list on all active cells; `RIV` (stage set each
  period through BMI); `DRN` (static); `EVT` with `NSEG 1` and `FIXED_CELL`;
  `WEL` (optional).
- `IMS`: `COMPLEXITY COMPLEX`, `BICGSTAB`, `UNDER_RELAXATION SIMPLE`, and loose
  closures (`outer_dvclose = 5`, `inner_rclose = 10 STRICT`).
- Libmf6 access pattern: `prepare_time_step` → write `RCH/BOUND`, `RIV/BOUND`,
  `WEL/BOUND` → `prepare_solve` → `solve` until converged → `finalize_*` → read
  `X`, `RIV/SIMVALS`, `DRN/SIMVALS`, `EVT/SIMVALS`.

The flow problem is **linear except for the head-dependent boundaries** (RIV
switching at RBOT, DRN on/off, EVT piecewise). For a confined model with
CG-compatible boundaries the matrix is symmetric, so preconditioned CG applies.

### 1.2 Sizes and the hardware

- Development GPU: **AMD Radeon RX 7800 XT**, gfx1101, 16 GB, wavefront 32;
  ROCm 7.2.2 in `/opt/rocm`; Julia 1.12.6 (juliaup); AMDGPU.jl 2.11.0 with
  KernelAbstractions 0.10.5 (the versions of the Phase 4 benchmarks). KA 0.10
  is the minimum (section 8, decision 7; `docs/dev/compat.md`).
- **Float32 and Float64 are both supported from the start** (section 3.7).
  Float32 is required on backends without Float64 (Metal, Intel Arc via
  oneAPI, some OpenCL devices). On every backend it halves memory and cuts
  matrix traffic by about a third. Float64 gives exact MF6 parity. RDNA3 runs
  Float64 at a small fraction of its Float32 rate, but sparse solvers are
  limited by memory bandwidth, so both are viable here. Hardware Float64
  atomics are not guaranteed on this card, so the design avoids atomics
  (section 3.4).
- Global 5′ grid: 4320 × 2160 × 2 ≈ 18.7 M cells, of which roughly a third
  are land. That gives ~5–7 M active nodes with about 6 non-zeros per row.
  Measured on the synthetic `global5m` (6.6 M nodes): the model arrays take
  1.9 GiB in `:single` and 3.0 GiB in `:double` (`docs/dev/scaling.md`), and the
  peak with the default preconditioner is about 2.5 GiB (`:single`) to 4 GiB
  (`:double`) (`benchmark/results/`). The coupled global run with mGV peaks at
  5.1 GiB in `:mixed` (T5.5b). A transport model on the same grid adds its own matrix,
  preconditioner and state, so expect about the size of the flow model again (T9.12 measures it).
- Global 30″ (43200 × 21600 × 2 ≈ 1.9 G cells, ~0.65 G active nodes) needs
  about 190 GiB in `:single` and 300 GiB in `:double` for the model arrays
  alone (`docs/dev/scaling.md`, scaled from `global5m`). That is 12 to 19 cards of
  16 GB. Its 3.9 G CSR entries also exceed `Int32` indices. A regional 30″
  model would fit on one card: the Indus at 30″ is 2040 × 1800 × 2 ≈ 7.3 M
  cells, about the size of global 5′. 30″ is not a goal for now (section 8,
  decision 11); the numbers stay here for reference.

---

## 2. Conventions for every agent

- **Find your way first:** `docs/dev/api_map.md` maps `src/` and the test group of each file.
- **Read before you write:** the MF6 Fortran source for the feature (cloned at
  `reference/modflow6`, see T0.2). Port behaviour, not structure. Cite the
  Fortran routine in a comment where the formula comes from, as
  ModflowCoupling does for the Python reference.
- **Always match MF6 (owner, 2026-12-15):** reproduce MF6 behaviour, also where its result
  looks questionable; no deliberate deviations. Input that MF6 rejects is an
  `MF6InputError` with MF6's message. Only unavoidable differences (iteration counts,
  rounding, Float32) go in `docs/src/compatibility/differences.md`.
- **Style:** match mGV: Runic formatting (`runic --inplace .`), docstrings on
  public functions, `@kernel` functions named `*_kernel!` with a launcher function
  next to them, `@Const` for read-only kernel arguments, `get_backend(array)` to
  launch, `Adapt.@adapt_structure` to move structs to the device, and `copyto!`
  (not slicing) to update device arrays.
- **Backends:** the core package depends only on KernelAbstractions. GPU
  packages are weak dependencies; `ext/AMDGPUExt.jl`, `CUDAExt.jl`,
  `MetalExt.jl`, `oneAPIExt.jl` and `OpenCLExt.jl` each call
  `register_backend!` in `__init__`. Copy `mGV/src/backend_setup.jl` and adapt
  it, keeping the same names (`select_backend`, `register_backend!`,
  `backend_options`). mGV is now a package with the same layout: GPU packages
  as weak dependencies, one `ext/*Ext.jl` per backend, BMI in `src/bmi/`, on
  KA 0.10.
- **Precision:** Float32 and Float64 are both first-class from the first
  kernel on (section 3.7). Engine structs are parametric in `T` (state and
  assembly), `Ts` (Krylov), `Tp` (preconditioner) and `Ti` (indices, default
  `Int32`). Every unit and parity test runs for the `:single` and `:double`
  presets; the solver and end-to-end tests also for `:mixed` (T4.4). **A card is not done if it passes
  only in Float64.** Follow the formulation rules of section 3.7 in every
  kernel. Host-side parsing, specs and setup stay Float64.
- **No scalar indexing on device arrays.** GPU tests run with
  `AMDGPU.allowscalar(false)` (or the backend's equivalent).
- **Host vs device:** input parsing, connectivity building, graph colouring and
  AMG setup run on the host. Everything that runs once per outer iteration
  (assembly, boundary formulation, SpMV, preconditioner application,
  convergence checks, budgets) runs in KA kernels.
- **Tests:** `julia --project -e 'using Pkg; Pkg.test()'` runs on the CPU
  backend and must pass in CI without a GPU. **GPU tests run only on this
  machine** (RX 7800 XT), never in CI: `MFGPU_TEST_BACKEND=rocm julia
  --project=test test/runtests.jl`. Their results must match the CPU backend
  within 1e-10 relative for `:double`, and within 1e-4 m in heads for `:single`
  (reductions run in a different order). Every card that touches kernels, solver or assembly
  includes the local GPU test summary in its card report. Parity tests that need
  `reference/` skip with a message when it is missing.
- **Compat:** `KernelAbstractions = "0.10"` since T5.0 (section 8,
  decision 7); KA 0.9 is no longer supported or tested.
- **Data:** Indus static inputs are in `/home/bart/data/modflow/data`. Tests
  find them through `INDUS_DATA=/home/bart/data/modflow/data` and skip with a
  message when it is unset. Never copy the data into this repository.
  MODFLOW global 5′ inputs (`*_oc.nc`, same fields as the Indus files) are in
  `/home/bart/data/modflow/global_data`. mGV global inputs: parameters
  `/home/bart/data/mGV/vic_global_5min_params_lossless.nc`, forcing
  `/media/bart/Data/Work/SWIFT/WFDE5_v3.1_5arcmin.zarr`; the global
  mGV routing parameters come from
  [mGV-input-data](https://github.com/SWIFT-WUR/mGV-input-data)
  (`docs/dev/global_inputs.md`). Only runs at global size use them; tests keep using the
  synthetic models of T3.4.
- **Reference data for phases 9–11:** T9.0 extends the reference tooling. MF6 autotest inputs
  are generated once into `reference/` with a throwaway FloPy environment; the test suite
  itself never needs Python. Small models a test needs without `reference/` are written by
  hand or by the builder under `test/models/`.
- **User docs:** a card that changes user-visible behaviour (a new package or option, a changed
  keyword, a new address) updates the matching page under `docs/src/` in the same branch; the
  reviewer checks it. `docs/make.jl` must still build without warnings.
- **Git:** one local branch per card, `T<id>-<short-name>`, branched from
  `main`. No GitHub PRs and no pushed card branches. After an independent
  review the branch is merged into `main` with `git merge --no-ff`, with the
  card report as the merge commit message, and `main` is pushed to `origin`.
  An agent does not merge its own branch or push (section 8, decision 6). Do
  not commit anything under `reference/` (it is gitignored).
- **ModflowCoupling changes are stored as patch files in this repository**
  (`patches/modflow-coupling/`), never pushed to SWIFT-WUR/Modflow-coupling and
  never made in `/home/bart/data/modflow/ModflowCoupling` (the owner's checkout).
  Workflow:
  1. `validation/fetch_reference.sh` clones
     `https://github.com/SWIFT-WUR/Modflow-coupling` into
     `reference/Modflow-coupling` and checks out the base commit
     `8dd8c010796fd3648b855bed51195c0f2e61dd60` (2026-10-19).
  2. `scripts/apply_coupling_patches.sh` resets that clone to the base commit
     and applies `patches/modflow-coupling/*.patch` in order with `git am`.
  3. Make changes there as commits, then export them with
     `git format-patch <base>..HEAD -o patches/modflow-coupling/`, with one
     numbered patch per card (`0001-T5.1-engine-switch.patch`, …). Commit the
     patch files in this repository.
  4. The patched clone uses ModflowGPU from this repository through a
     `[sources]` entry (`ModflowGPU = {path = "../.."}`), added by the first patch.
  `patches/modflow-coupling/README.md` lists each patch, its card, and the base
  commit. If the base must move to a newer upstream commit, rebase all patches
  and update the README in one card.
- **Random models** (reasons: [docs/dev/retrospective_phase9.md](docs/dev/retrospective_phase9.md)). A card
  that adds a package, or changes the solver or the assembly, is compared with mf6 on random models with ordinary closures, by the
  tool of T9.24 and the measure of section 4. The card adds its package to the generators there, and implementer and reviewer
  use other seeds. Scripts stay in the repository, not in a temporary folder.
- **Findings:** wrong results without a message, or a failure that blocks planned work, get a card at once. After a
  second finding in the same part of the code, first find the cause and measure how far it reaches; then write one card
  for the cause, not one per symptom. A robustness card has a fixed list and a defined end. A change to the solver is never size S.
- **Questions to the owner** about a numerical rule come with the result of every option on the random models.
- **Report:** finish each card with a card report (it becomes the merge commit
  message): what was ported (Fortran routines), test results with numbers
  (including the GPU test summary), deviations from MF6, open issues. At the merge every open
  issue gets one of three ends: it goes into the card that needs it ("From the T<id> review: …"), it is
  documented as a limit, or it is dropped with a reason. An issue moves to another card at most once.
  Collect the parity table once, on the reviewed commit.

---

## 3. Architecture

### 3.1 Repository layout

```
mf-gpu/
├── Project.toml            # ModflowGPU; [weakdeps] AMDGPU, CUDA, Metal, oneAPI, OpenCL
├── src/                    # file-by-file map with test groups: docs/dev/api_map.md
│   ├── ModflowGPU.jl
│   ├── backend_setup.jl    # from mGV
│   ├── precision.jl        # presets, resolve_precision, supports_float64
│   ├── input/              # MF6 file reader (host only): tokenizer, blocks, arrays, lists, options, dfn/, simulation, supported
│   ├── spec/               # host-side model description: plain structs, no device arrays
│   ├── discretization/     # dis.jl, connectivity.jl disv.jl, disu.jl
│   ├── gwf/                # model.jl, npf.jl, sto.jl, convertible.jl, xt3d*.jl, exchange.jl, hfb.jl, gnc.jl, tv.jl, …
│   ├── boundaries/         # framework.jl, chd, wel, rch, ghb, riv, drn, evt
│   ├── transport/          # planned (phases 9, 10): core shared by GWT and GWE, then gwt/ and gwe/ packages
│   ├── particles/          # planned (phase 11): PRT model, tracking methods, track output
│   ├── solver/             # csr.jl, krylov.jl, picard.jl, newton.jl, underrelax.jl, precond/ (chebyshev, multicolor, amg)
│   ├── budget.jl
│   ├── output/             # hds.jl, cbc.jl, grb.jl, listing.jl, oc.jl (writers and readers)
│   ├── builder.jl          # in-memory model construction (no files)
│   ├── mf6_writer.jl       # MF6 input files from a spec (small models, parity runs)
│   ├── run.jl              # ModflowGPU.run
│   ├── timing.jl           # TDIS on the host
│   ├── instrument.jl       # optional section timers for the benchmarks
│   ├── stepping.jl         # libmf6-like API: prepare_time_step, solve, …, get_value_ptr
│   └── bmi.jl              # BasicModelInterface
├── ext/                    # backend extensions
├── test/                   # Project.toml (workspace), unit/, parity/, gpu/, models/
├── validation/             # fetch_reference.sh, run_reference.jl, examples.toml, libmf6 probes
├── benchmark/              # hardware.jl, synthetic.jl, run.jl, results/*.md
├── docs/                   # Documenter manual; dev/: plan/ (task cards), history (phases 0–8), api_map, precision, scaling, compat, MF6 notes, support matrix
├── patches/modflow-coupling/  # git format-patch series for ModflowCoupling + README
├── scripts/                # apply_coupling_patches.sh and other helpers
└── reference/              # gitignored: mf6 binaries, example inputs, MF6 source,
                            #   reference runs, Modflow-coupling clone
```

### 3.2 Data flow

```
MF6 input files ──► input/ parser ──┐
                                    ├──► spec::SimulationSpec (host) ──► build ──► GwfModel{backend}
ModflowCoupling StaticParameters ───┘        (builder.jl, no files)                 │
                                                                                     ▼
                     time loop: TDIS → per period: read/apply stresses → Picard outer loop
                       outer: formulate (NPF, STO, boundaries) → assemble CSR → linear solve
                              → under-relax → convergence → budgets → output
```

The **spec** layer separates file formats from the engine. The MF6 reader and
ModflowCoupling's in-memory builder both produce a `SimulationSpec`. At global
scale, writing and parsing ASCII MF6 input (GBs of text) is too slow, so the
builder path is required, not optional.

### 3.3 Matrix: MF6-compatible CSR on reduced nodes

- Use MF6's own system layout: active ("reduced") nodes only, CSR `ia`/`ja`
  with the **diagonal stored first in each row**, plus `jas` (symmetric
  connection index) for per-connection arrays. Keep MF6's sign convention
  (negative diagonal).
  - This lets tests compare our `amat`/`rhs` directly with libmf6 (T2.6).
  - One format covers DIS, DISV, DISU, XT3D and GWF–GWF exchanges.
  - Julia `A[j, i, k]` column-major linear indices equal MF6 user node numbers
    (`(k-1)·nrow·ncol + (i-1)·ncol + j`), so mapping user ↔ reduced nodes is a
    pair of index arrays (`nodeuser`, `nodereduced`).
- Per connection, store saturated conductance `condsat` once (confined
  conductances never change) and the reference difference `Δr` (section 3.7).
  Per outer iteration only the diagonal and RHS change for the coupling model,
  so assembly is a cheap kernel.
- With reference offsets (section 3.7) the matrix `A` is the same as MF6's.
  Only the right-hand side changes, to `b' = b − A·r`, which tests compute in
  Float64 when comparing with libmf6.
- CSR is the only matrix format. T4.5 measured the alternatives and adopted
  neither (`benchmark/results/2026-11-08-T4.5.md`): SELL-C-σ makes the SpMV
  4–8 % faster but needs a second copy of the matrix that is refreshed every
  outer iteration, and a matrix-free stencil needs the full grid, which moves
  more bytes than CSR over the reduced nodes.

### 3.4 Boundary packages without atomics

Each list package keeps MF6's layout: `nodelist[nbound]`, `bound[ncol, nbound]`,
`hcof[nbound]`, `rhs[nbound]`, `simvals[nbound]`. A formulate kernel runs per
record (computes `hcof`/`rhs` from the current head). An add kernel then runs per
node over a node→record CSR map built at setup, adding the sums to the diagonal
and RHS. Packages are applied one after another. This avoids atomics and is
deterministic, which keeps CPU/GPU comparisons tight. Head-like columns of
`bound` (CHD/GHB head, RIV stage and RBOT, DRN elevation, EVT surface) hold
offsets from the cell's reference (section 3.7), not absolute elevations.

### 3.5 Solver stack

1. **Outer loop (Picard)** as in IMS `NumericalSolution`: formulate,
   assemble, compute the flux-form residual, linear solve for the **head
   correction** (section 3.7; MF6 solves for heads), under-relaxation (`NONE`,
   `SIMPLE`, `COOLEY`, `DBD`), backtracking, optional Newton terms, and the
   `outer_dvclose` check on the correction.
2. **Krylov:** hand-written PCG and BiCGSTAB in `Ts` with IMS convergence semantics
   (`inner_dvclose`, and `inner_rclose` with its `STRICT` / `L2NORM_RCLOSE` /
   `RELATIVE_RCLOSE` variants). Read `ImsLinearBase.f90` for the exact tests.
   Hand-written, not Krylov.jl, so the stopping rules match MF6 and kernels can be fused.
   Krylov.jl may be used as a test oracle.
3. **Preconditioners:** Jacobi (T2.7), Chebyshev polynomial, multicolour
   symmetric Gauss–Seidel and ILU0 (T4.2), and smoothed-aggregation AMG (T4.3),
   selected with the `preconditioner` keyword. The default is multicolour ILU0
   (`:mc_ilu0`, T4.4): it is the fastest over a steady state plus daily steps
   on every benchmark model, and AMG wins only some steady states. AMG setup
   runs on the host, and the hierarchy is copied to the device as CSR. For
   confined models the off-diagonals are constant, so the hierarchy is reused
   across outer iterations and time steps.
4. **Precision:** all of the above in `:single` and `:double` from the start
   (section 3.7). `:mixed` is the production default on backends with Float64.

### 3.6 Public APIs

- `ModflowGPU.run(simdir; backend = CPU(), precision = :auto, preconditioner = :auto)`:
  run an MF6 simulation directory and write `.hds`/`.cbc`/`.lst`, like `mf6`.
  `backend` is a KA backend, for example `select_backend("rocm")`.
- `ModflowGPU.initialize(simdir or spec; backend, precision, preconditioner)`:
  build a `Simulation` from files or from a spec in memory.
- **Stepping API (libmf6-like):** `initialize`, `prepare_time_step`,
  `prepare_solve`, `solve`, `finalize_solve`, `finalize_time_step`,
  `get_value_ptr(sim, "GWF/X")`, `"GWF/RIV/BOUND"`, `"GWF/DRN/SIMVALS"`, … Use the
  same addresses as libmf6, so ModflowCoupling's `advance!` can switch engines
  with few changes. As implemented in T3.3:
  - `get_value_ptr(sim, address)` returns a **host mirror** in Float64 with
    absolute heads, synchronised with the device at the call boundaries (see
    the header of `src/stepping.jl`). This is what libmf6 callers expect.
  - `get_value_ptr(sim, address; device = true)` returns the engine array on
    the device in precision `T`. Head-like arrays (`X`, head columns of
    `BOUND`) are offsets, and the reference is exposed as `"GWF/HREF"`. Writes
    there bypass the conversions. T5.2 uses this form.
  - `get_value`/`set_value` copy to and from the host and convert between
    offsets and absolute Float64 values.
- `BasicModelInterface` methods for general use, always in absolute values.

### 3.7 Precision: Float32 and Float64 from the start

Every kernel, test and benchmark runs in both precisions from Phase 2 on. The
preset is a keyword (`precision = :auto`) and a config option:

| Preset | State and assembly `T` | Krylov `Ts` | Preconditioner `Tp` | Use |
| --- | --- | --- | --- | --- |
| `:double` | Float64 | Float64 | Float64 | Exact MF6 parity |
| `:single` | Float32 | Float32 | Float32 | Backends without Float64; less memory everywhere |
| `:mixed` (T4.4) | Float64 | Float64 | Float32 | Float64 accuracy with a cheaper preconditioner |
| `:auto` | `:mixed` if `supports_float64(backend)`, else `:single` | | | Production default (T4.4, with `preconditioner = :auto` = `:mc_ilu0`; docs/dev/precision.md) |

`supports_float64(::Backend)` is an extension hook like mGV's `pin_memory!`.
CPU, CUDA and ROCm return `true`, Metal returns `false`, and oneAPI and OpenCL
query the device (`fp64` / `cl_khr_fp64`). Requesting `:double` or `:mixed` on a
device without Float64 is an error that names `:single`.

**Formulation rules.** They apply in every preset: they cost little in Float64
and make Float32 accurate.

1. **Reference offsets.** On the host, compute per cell
   `r_n` in Float64: `r_n = STRT_n` for confined cells (ICELLTYPE 0), falling
   back to `clamp(STRT_n, bot_n, top_n)` when STRT is implausibly far from the cell
   (threshold chosen in T2.8); `clamp(STRT_n, bot_n, top_n)` for convertible cells
   (T9.15: `bot_n` with DEWATERED and PERCHED in a Float64 state).
   Clamping confined cells too gave offsets up to 10600 m on toth. `r` is not
   re-referenced between stress periods. The device stores heads as
   offsets `h'_n = h_n − r_n`. Every head-like value (CHD/GHB head, RIV stage
   and RBOT, DRN elevation, EVT surface, cell top and bottom, IC, old heads) is
   converted to its cell's offset on the host in Float64 before it is cast to
   `T`. Per connection, store `Δr_nm = r_m − r_n`. This keeps device values to
   tens of metres instead of thousands: the Float32 step size drops from
   ~0.5 mm at 5000 m to a few µm. Absolute heads exist only on the host, in
   Float64, as `r + h'`. All MF6 formulas used here depend on head
   differences, so they carry over unchanged. Check this for every new package.
2. **Flux-form residual.** Compute each row's residual from the connection
   terms `C_nm·(h'_m − h'_n + Δr_nm)` plus the boundary and storage terms, never
   as `b − A·h`, which cancels large numbers in Float32.
3. **Correction solve.** Each outer iteration solves `A·δ = residual` with a
   zero initial guess and updates `h' ← h' + relaxation·δ`. The outer loop is
   then iterative refinement: a Float32 Krylov solve that reduces the residual
   by only a few orders of magnitude still converges, because the residual
   itself is accurate (rules 1–2). `outer_dvclose` applies to `max |δ|`, which
   equals MF6's head change.
4. **Accumulation.** Budget totals, dot products and norms accumulate in
   Float64 where the backend has it, and otherwise in Float32 with pairwise or
   compensated (Kahan) summation. Simulation time and `delt` stay Float64 on
   the host; kernels receive `T(delt)`.
5. **Kernel hygiene.** No Float64 literals or Float64-returning calls in
   kernels: write `T(0.5)`, `one(T)`, `oftype(x, …)`, not `0.5`. A GPU test
   (T3.1) compiles every kernel for `:single` on rocm and fails if the device
   LLVM IR contains `double`. This is how Metal and oneAPI compatibility is
   checked on this machine, which has neither.

**Closures in Float32.** Float32 runs cannot reach `1e-9` closures. T2.8 set
floors that `:single` applies to any tighter closure (`FLOAT32_CLOSURES`,
`docs/dev/precision.md`), and the parity runs use them as the single-precision
"tight" setting:

- `OUTER_DVCLOSE ≥ max(1e-6 m, eps32 · max |h'|)`, checked every outer
  iteration. A fixed floor does not work: on toth the correction stalls at
  3e-5 m because the offsets reach 1010 m.
- `INNER_DVCLOSE ≥ 1e-6 m`.
- Absolute `INNER_RCLOSE ≥ eps32 · max_n Σ|terms|` of the first outer iteration
  of the step (× √n for the L2 options), the rounding level of the flux-form
  residual.


### 3.8 Transport and energy (phases 9 and 10)

**One core, two models.** GWT and GWE solve the same equation, as MF6's `tsp.f90` does.
The core is written once, with the factor `eqnsclfac` (1 for GWT, ρw·cpw for GWE), and holds
the flow interface, ADV, SSM, IC, OC, OBS, budgets and time stepping. MST, IST, DSP, CNC and
SRC are GWT packages; EST, CND, CTP and ESL are their GWE counterparts.

```
GWF step converged ──► FlowField (device): flowja, package flows, saturation, SPDIS,
   or FMI6 files ────►                     storage rates, cell status
                              │  (once per step, or not at all if the flow is unchanged)
                              ▼
        coefficients: ADV weights, dispersion tensor, storage
                              ▼
        outer loop: assemble CSR → flux-form residual → BiCGSTAB correction → convergence
                              ▼
        budgets, observations, .ucn / .cbc / .lst output
```

- **Order of solutions.** MF6 requires GWF in an earlier IMS than GWT/GWE. The solution-group
  loop of T6.15 (several IMS solutions, MXITER) already runs in that order.
- **`FlowField` is the only link** between flow and the new models. It has two producers: a
  GWF model in memory (GWF6-GWT6, GWF6-GWE6, GWF6-PRT6) and the FMI6 file reader. Phase 11
  uses it too, so it must not contain transport-specific data.
- **SPDIS on the device for every grid.** Today only a single model with confined cells
  computes it there. Dispersion needs it each step for all grids and convertible cells (T9.2).
- **Matrix.** The CSR of section 3.3, not symmetric (BiCGSTAB with multicolour ILU0). XT3D
  dispersion adds neighbours of neighbours, as XT3D does in GWF, but its coefficients change
  with the flow, so they are computed on the device (T9.6).
- **Precision.** The rules of section 3.7 apply, with these forms:
  - advection as `Σ q·(c_face − c_n) + c_n·Σ q`, with the row's flow sum computed once in
    Float64 (or compensated);
  - storage as `V_new·(c − c_old) + (V_new − V_old)·c_old`;
  - concentrations are stored as they are (they start near zero). Temperatures use a
    reference per cell, like heads. T9.3 and T10.1 confirm both choices with measurements.

### 3.9 Particle tracking (phase 11)

- PRT has no matrix. MF6 solves it explicitly (EMS6), once per time step after the flow.
- **One work item per particle.** A kernel moves each particle through cells until it stops,
  reaches the end of the step, or fills its event buffer. The host drains the buffers,
  compacts the active particles and starts the kernel again. Long tracks then do not hold up
  the rest, and the output size need not be known beforehand.
- **State:** cell, local coordinates in the cell, and time. Local coordinates keep `:single`
  usable on large grids. Time is Float64, or compensated where Float64 is missing.
- **Tracking methods** as MF6: Pollock on rectangular cells, Pollock on quad-refined cells,
  the ternary method on other polygons, and pass-to-bottom for dry cells.
- **Deterministic budgets.** Each particle carries unit mass, so cell and face counts are
  integers. Count them by sorting or with `Int32` atomics (exact in any order); T11.4 chooses.
- **Backward tracking** is forward tracking on reversed flow files, as with MF6 and FloPy. A
  helper that writes the reversed files belongs to T9.0 (tests) and T11.9 (users).

### 3.10 Streams, lakes, wells and the unsaturated zone (phase 12)

These packages have their own equations next to the aquifer's. MF6 couples them in two ways,
and the port keeps both:

- **Extra unknowns in the matrix:** well heads (MAW), lake stages with IMPLICIT, and all
  concentrations and temperatures of SFT, LKT, MWT and UZT (and their energy versions). The
  matrix gets rows after the cells of the model. Structure, colouring and residual must handle
  rows that are not cells (T12.1).
- **Solved by the package in each outer iteration:** SFR (reach by reach, upstream first), LAK by
  default (lake by lake) and UZF (cell by cell down a column). The result enters the aquifer
  equations as `hcof` and `rhs`, like any boundary package (section 3.4).

Parallel work comes from the structure of each package: reaches of the same level in the stream
network, connections of a lake, and whole columns for UZF. Networks and lakes are usually small,
so a kernel launch (about 5 µs) can cost more than the work. T12.2 and T12.4 measure whether such
a package should run on the host. Stages and well heads are offsets from a reference (section 3.7).

---

## 4. Validation strategy

| Level | Test | Pass criterion |
| --- | --- | --- |
| Parsing | All in-scope example decks parse; arrays/lists equal a flopy-free independent read where available | exact |
| Connectivity | `ia`, `ja`, `ihc`, `cl1`, `cl2`, `hwva` vs libmf6 memory (`<model>/DIS/...`, `<model>/CON/...` addresses) | exact / 1e-14 rel |
| **Assembly, universal** | Plug MF6's converged heads (from a *tight-closure* reference run) into our assembly; residual `‖b − A·h_mf6‖∞ / max_row Σ|terms|` | `:double`: < 1e-8; `:single`: at most the bound from rounding the offset heads to Float32 (`docs/dev/precision.md`) |
| Assembly, oracle | `amat` and `b'` (section 3.3) vs libmf6 `SLN_1/AMAT`, `SLN_1/RHS` after the first `solve` call (if exposed; see T0.2) | `:double` < 1e-12 rel; `:single` < 1e-6 rel |
| Heads | Our run vs MF6 run, both with tight closures | `:double`: max abs diff < 1e-6 m (or 1e-7 × head range); `:single`: < 1e-3 m |
| Budgets | Per-package in/out rates per stress period vs MF6 listing/CBC | `:double`: < 1e-6 rel, or 1e-6 × total in; `:single`: < 1e-4 × total in, and percent discrepancy < 0.01 % |
| Precision | Same model in `:single` vs `:double` | heads < 1e-3 m; package flows < 1e-4 × total in |
| Backends | rocm vs CPU backend, same model | `:double` < 1e-10 rel; `:single` heads < 1e-4 m |
| Coupling | ModflowCoupling Indus tests with `engine = "gpu"` vs `"mf6"` (tight closures) | `:double`: heads < 1e-4 m; baseflow, capillary rise < 1e-6 rel. `:single`: heads < 1e-3 m; baseflow, capillary rise < 1e-4 × domain maximum |

These rows are for GWF; section 4.2 has those for transport, energy and particles.
`:mixed` (the production default) has Float64 state and Krylov vectors
and must meet the `:double` criteria in every row.

T2.8 confirmed the `:single` thresholds on Tier 0–2 and the synthetic models
(`docs/dev/precision.md`), and T5.3 on the Indus. A card may tighten them,
or loosen them with a written reason in `docs/dev/precision.md`.

**Tight-closure reference runs.** Production IMS settings (`outer_dvclose =
5 m` in ModflowCoupling) leave answers that depend on the solver path. All parity
runs therefore use a patched IMS: `OUTER_DVCLOSE 1e-9`, `INNER_DVCLOSE 1e-10`,
`INNER_RCLOSE 1e-10`, and enough iterations. Our `:single` runs use the Float32
closures of section 3.7 instead. `validation/run_reference.jl` writes
these runs to `reference/runs/<example>/tight/` and keeps the unpatched run in
`.../raw/`.

**Ordinary closures.** Two engines that stop early cannot be compared with each other, but each can be
compared with a tight mf6 run (T9.21). With the closures of the user, a model is *off* when its error is above 1e-3 and more than
10 times that of mf6 with the same input. Where mf6 changes its own result by as much (other closures or ordering, input
changed by 1e-14), it is not off but *undetermined*. Random models (T9.24) must have no new failures where mf6 converges, and at most 1 % that are off,
in `:double` and `:mixed`; the report lists each of those with its cause. This is a minimum: between options
the one closest to mf6 is taken, also within the limit. The limit for `:single` waits for the owner (section 8, "Still open").

T5.1 measured that gap on the Indus (monthly periods): at `outer_dvclose = 5`
MF6 stops up to 1.9 m from its own tight-closure heads, while the GPU engine
ends within 1e-5 m of them. The engines therefore differ visibly at production
settings, and the difference is MF6's early stop, not a difference in the
equations (section 8, decision 9, sets the production closures).

**MF6 versions.** Use mf6 **6.8.2** (`mf6.8.2_linux.zip`, which includes
`libmf6.so`) for the examples, which flopy 3.10 generated for MF6 ≥ 6.7. Use
`Modflow6_jll` 6.3.0 where ModflowCoupling uses it. Note the 6.3 quirk that RCH
list rates are multiplied by the cell area on read (`calibrate_bmi!`). The
ModflowGPU engine stores rates per unit area and multiplies by the area during
formulation, like MF6 ≥ 6.4. Check the version difference against the RCH
source code.

### 4.1 GWF example ladder (MF6 examples, `mf6examples.zip` release asset)

Package lists come from a scan of the 2026-10-29 build of the examples,
checked against the inputs in T0.3 (`validation/examples.toml`, whose
`requires` field lists the features each example needs; filter on it rather
than on the tier alone).

| Tier | Feature focus | Examples (directory names in the zip) |
| --- | --- | --- |
| 0 | Confined, steady, CHD/WEL, anisotropy | `ex-gwf-toth` (DIS 200×1×100, CHD), `ex-gwf-hanic`, `ex-gwf-hanir` (K22/ANGLE1, CHD, WEL) |
| 1 | Coupling package set | **synthetic coupling models** (T3.4) at several sizes; Indus via ModflowCoupling's writer (needs data) |
| 2 | Time series, transient | `ex-gwf-fhb` (TS on CHD/WEL, STO) |
| 3 | Convertible / standard formulation / rewetting | `ex-gwf-twri01` (VARIABLECV DEWATERED PERCHED, DRN, RCHA), `ex-gwf-advtidal` (convertible layer 1, VARIABLECV DEWATERED PERCHED; GHB, WEL, RIV, 3× RCH, EVT NSEG 3, TS, steady→transient), `ex-gwf-bcf2ss-p01a` (REWET, RIV, CG), `ex-gwf-bump-p01b`, `ex-gwf-nwt-p02b` (14 lay, REWET); size tests that are confined (ICELLTYPE 0) despite their tier: `ex-gwf-lgrv-gc`, `ex-gwf-lgrv-gr` (25×183×147, RIV, RCH) |
| 4 | Newton | `ex-gwf-bcf2ss-p02a`, `ex-gwf-bump-p01a/c`, `ex-gwf-nwt-p02a`, `ex-gwf-nwt-p03a/b`, `ex-gwf-zaidel`, `ex-gwf-capture` |
| 5 | DISV / DISU | `ex-gwf-u1disv`, `ex-gwf-curve-90`, `ex-gwf-curvilin`, `ex-gwf-rad-disu` (DISU, STO, WEL, OBS) |
| 6 | XT3D | `ex-gwf-hanix`, `ex-gwf-u1disv-x`, `ex-gwf-whirl`, `ex-gwf-disvmesh` (DISV + XT3D, GHB, RCH) |
| 7 | Multi-model / exchanges | `ex-gwf-u1gwfgwf-s1` (no XT3D), `-s2` (XT3D in NPF), `-s3` (NPF and exchange), `-s4` (XT3D on the exchange only), `ex-gwf-lgrv-lgr`, **`ex-gwf-spbc`** (GWF–GWF exchange of a model with itself = periodic boundary) |
| — | Phase 12 (section 4.3) | anything with SFR, LAK, MAW, UZF or MVR (`sfr-*`, `lak-*`, `maw-*`, `drn-p01*`, `sagehen`, `lgr`, `hwell-b`) |
| — | Out of scope | CSUB (`csub-*`) |

`ex-gwf-hwell/ex-gwf-hwell-a` (11×118×118, STO, WEL) is an extra Tier 2 size
test. `ex-gwf-maw-p03a/c` (no MAW package in those variants;
steady state without STO, convertible layer 1) are extra Tier 3 size tests.

### 4.2 Criteria for transport, energy and particles

T9.3 confirmed the rows for transport, with one exception (note 1).
T10.1 (energy) and T11.2 (particles) confirm or adjust theirs from measurements and record the reasons in `docs/dev/precision.md`, as T2.8 did for heads.
`:mixed` must meet the `:double` column.

| Quantity | Test | `:double` | `:single` |
| --- | --- | --- | --- |
| Assembly | MF6's converged field in our assembly, relative residual as in section 4 | < 1e-8 | bound from rounding the field to Float32 |
| Concentration | Max abs diff from the tight MF6 run, relative to the largest concentration | < 1e-6 | < 1e-4 (1) |
| Temperature | Same, relative to the temperature range | < 1e-6 | < 1e-4 |
| Mass and energy budgets | Per package and period, relative to total in | < 1e-6 | < 1e-4 (1) |
| Particle path | Sequence of cells, events and termination codes per particle | identical | identical, except at ties (listed per model) |
| Particle position | Coordinates at each event, relative to the cell size | < 1e-6 | < 1e-3 |
| Particle time | Event times, relative to the travel time | < 1e-6 | < 1e-3 |
| Backends | rocm vs CPU backend | < 1e-10 rel | < 1e-5 rel |

(1) < 1e-3 for a listed case whose flow is our own `:single` model in memory (T9.3: adv02b): heads
of 100 m in Float32 give flows out of balance by up to 2e-5 of the flow through a cell, which
advection carries along (`docs/dev/precision.md`, "Transport"). The small wetting models of the
unit tests have the same limit. Unstable cases (CENTRAL on the Voronoi grid of `adv-schemes`) are
compared over the steps before the growth of differences dominates.

- Flow for coupled runs: compare once with MF6's own flow files through FMI6 and once with
  the flow in memory. The first separates transport errors from flow errors.
- Analytical solutions (Ogata–Banks, Barends, Stallman, …) are a second check on the physics.
  They do not replace the comparison with MF6.
- Compare particle tracks after sorting by release point, release time and time: the
  order of rows in the file depends on the execution order.

### 4.3 Use cases for transport, energy and particles

Found on 2026-12-22 in the MF6 examples (`reference/mf6examples`), the MF6 autotests, the
MODFLOW-ORG test-model repositories and the literature. All 128 simulations in the
`ex-gwt-*`, `ex-gwe-*` and `ex-prt-*` folders were run with mf6 6.8.2: 126 finish normally.
The other two (`mp7-p02`, `mp7-p04`) need reversed flow files that are not in the zip. Times
are for serial mf6 with 10 runs in parallel, so only indicative.

**Transport**

| Tier | Focus | Cases |
| --- | --- | --- |
| GT1 | 1-D, one process at a time | `mt3dms-p01a` (advection), `p01b` (+ dispersion), `p01c` (+ linear sorption), `p01d` (+ decay); `moc3d-p01a`–`d`; autotests `adv01`, `dsp01`, `mst01`–`08`, `fmi01`–`04` |
| GT2 | 2-D and 3-D fields with sources and sinks | `mt3dms-p03`, `p04a`–`c` (100×100, XT3D), `p05`, `p06`, `p07` (8×15×21), `p08`, `p09`, `p10` (4×61×40, 28 s); `moc3d-p02` (40×12×30) |
| GT3 | Advection schemes on several meshes | `adv-schemes`: 36 runs = structured, triangle and Voronoi meshes × 3 wave shapes × upstream, central, TVD, UTVD |
| GT4 | Nonlinear sorption, immobile domain | `mt3dms-p02a` (Freundlich), `p02b` (Langmuir), `p02c`–`f`; `mt3dsupp631`, `632a`–`c`; autotests `ist01`–`03` |
| GT5 | DISV, partly saturated cells, flow from files | `moc3d-p02tg` (DISV 40×695), `keating` (80×1×400, Newton flow, flow imbalance correction, 29 s), `synthetic-valley` (DISV 6×6302; the flow has SFR and LAK, so it comes from mf6) |
| GT6 | Several models | `gwtgwt-p10` (41 s); autotests `*_gwtgwt` |
| GT7 | Density (needs BUY) | `henry-a`/`b`, `saltlake` (57×1×135), `rotate` (80×1×300, 156 s); test models `gwtbuy-henry*`, `goswami`, `elderRa60`/`400` |
| Size | Speed | `hecht-mendez-b`/`c` (13×83×247 = 266,000 cells, about 50 s); **global groundwater age** on the synthetic `global5m` (6.6 M nodes), then on the real global model |

**Energy**

| Tier | Focus | Cases |
| --- | --- | --- |
| GE1 | Conduction, storage, comparison with GWT | autotests `vs_gwt`, `cnd`, `decay01`/`02`, `ssm01`–`03`; `ex-gwt-stallman` (heat as solute) and autotest `stallman` |
| GE2 | Heat sources and boundaries | `barends` (200×1×250, analytical solution), `bhe` (borehole heat exchangers, 80×80); autotests `esl01`/`02`, `esl_analyt_sln` |
| GE3 | DISV and long transients | `ates` (aquifer thermal energy storage, 4874 cells, 127 periods, flow in memory), `radial-slow` (19,981 cells), `geotherm` (18,815 cells), the energy part of `ex-gwe-prt` |
| GE4 | Dry cells, several models | autotests `drycell_cnd0`–`2`, `split_analyt`, `gwegwe_exchng_with_comp2gwt` |
| GE5 | Viscosity (needs VSC) | `ex-gwe-vsc` (two GWF, two GWT and one GWE model) |
| Size | Speed | ATES field on a refined grid; groundwater temperature on `global5m` |

**Particles**

| Tier | Focus | Cases |
| --- | --- | --- |
| PT1 | Pollock on DIS | `mp7-p01` (3×21×20, 3801 particles, 77,724 track rows); autotests `fmi`, `budget`, `release_timing`, `stop_zones`, `weak_sinks`, `track_events` |
| PT2 | Transient flow | `mp7-p03` (12 steps, 1000 particles) |
| PT3 | DISV, quad-refined, backward | `mp7-p02` (3×651 cells), `mp7-p04` (1974 cells); autotests `disv_vert`, `quad_refinement`, `vertex_order` |
| PT4 | General polygons | the particle part of `ex-gwe-prt`; autotests `triangle`, `voronoi1`/`2`, `ternary_methods` |
| PT5 | Water table and dry cells | `keating` (particle part, Newton flow); autotests `dry`, `watertable`, `drape`, `newton_disv1` |
| Size | Speed | 1e6–1e7 particles on `global5m`: travel times from recharge to discharge; capture zones as in the USGS MODPATH studies |

**Streams, lakes, wells and the unsaturated zone** (phase 12; all run with mf6 6.8.2)

| Tier | Focus | Cases |
| --- | --- | --- |
| AP1 | Wells (MAW) | `maw-p01a`/`b`, `maw-p02`, `maw-p03b`, `maw-collector-a`–`c`, `hwell-b` (11×118×118) |
| AP2 | Streams (SFR) | `sfr-p01` (36 reaches), `sfr-pindersauera`/`b` (kinematic wave) |
| AP3 | Lakes (LAK) | `lak-p01`, flow part of `synthetic-valley` (with SFR) |
| AP4 | Unsaturated zone and mover | `drn-p01a`/`b`, `lak-p02`, `sfr-p01b`, `lgr` (two models), `sagehen` (3375 UZF cells, 213 reaches, 129 s) |
| AP5 | Solute and heat in them | `prudic2004t2`, `mt3dsupp82`, `uzt-2d-a`/`b`, `ex-gwe-danckwerts` |
| Size | Speed | UZF on every land cell of `global5m` |

**Scientific applications** that justify the size tests:
- Groundwater age as a transported quantity: zero-order production at rate 1. It needs no new
  input besides porosity. Compare the pattern with the global estimate of young groundwater of
  [Gleeson et al. (2016)](https://doi.org/10.1038/ngeo2590). A published global 5′ MODFLOW 6
  model is [He et al. (2025)](https://gmd.copernicus.org/articles/18/9653/2025/).
- Capture zones: USGS published complete MODFLOW 6 + MODPATH 7 inputs for a
  [New Jersey study](https://data.usgs.gov/datacatalog/data/USGS:62a259d3d34ec53d277072cc).
  T11.9 checks its packages before using it.
- No published GWT benchmark with millions of cells was found, so the size tests use our own
  models, timed against serial mf6 on the same input.

---

## 5. Task cards

The open cards live in one file per phase under `docs/dev/plan/`. An agent working on a
card reads this file (sections 1–4 and 6) and its own phase file. When a card is merged, mark
it "done" with the date here; its merge commit holds the card report. When a phase is
finished, move its conclusions to `docs/dev/history.md` and delete its phase file.

- **Phases 0–6 and 8** (GWF engine, coupling, user manual): finished,
  [docs/dev/history.md](docs/dev/history.md)
- **Phase 7: beyond MF6 parity**: [docs/dev/plan/phase7.md](docs/dev/plan/phase7.md)
  - T7.5 Multi-GPU domain decomposition (**parked**: needs a machine with more than one GPU)
- **Phase 9: Groundwater Transport, GWT (Milestone E)**: [docs/dev/plan/phase9.md](docs/dev/plan/phase9.md)
  - T9.0 Reference runs and test models for phases 9–11 (**done** 2026-12-22)
  - T9.1 Input: GWT6, exchanges, FMI6 (**done** 2026-12-22)
  - T9.2 Flow field on the device (**done** 2026-12-22)
  - T9.3 Transport core: storage, advection, CNC, SSM, output (**done** 2026-12-22)
  - T9.3a, T9.3b, T9.3c Trim the test suite: cards A, C and B of
    [docs/dev/test_suite.md](docs/dev/test_suite.md) (**done** 2026-12-23)
  - T9.15 CHD outflow in a wetting model (**done** 2026-12-23)
  - T9.16 ex-gwf-fhb in `:single` with its own solver settings (**done** 2026-12-23)
  - T9.17 False convergence in `:single`: the floor of INNER_RCLOSE (**done** 2026-12-24)
  - T9.18 BiCGSTAB: breakdown in transport models, stalled solves in `:single` (**done** 2026-12-24)
  - T9.19 Rounding flows of dry Newton cells (**done** 2026-12-25)
  - T9.20 Cross sections and strips that do not converge (**done** 2026-12-24)
  - T9.21 Accuracy of flow with loose closures (**done** 2026-12-25)
  - T9.22 Transport that stops where MF6 converges: the last solver card of this phase
  - T9.23 When to change and keep the preconditioner (**done** 2026-12-26)
  - T9.4 SRC, SPC6 and observations (**done** 2026-12-24)
  - T9.5 Dispersion without XT3D (**done** 2026-12-24)
  - T9.6 Dispersion with XT3D (**done** 2026-12-26)
  - T9.7 TVD and UTVD (**done** 2026-12-26)
  - T9.8 Decay and sorption (**done** 2026-12-26)
  - T9.9 Immobile domain (IST6) (**done** 2026-12-27)
  - T9.10 GWT–GWT exchanges (next)
  - T9.11 Stepping API, BMI, builder and writer
  - T9.12 Performance and global groundwater age
  - T9.13 User manual and gallery for GWT
  - T9.14 Variable density (BUY6)
  - T9.24 Random models against MF6: one tool in the repository
- **Phase 10: Groundwater Energy, GWE (Milestone F)**: [docs/dev/plan/phase10.md](docs/dev/plan/phase10.md)
  - T10.1 Input, energy storage and first runs (EST6, CTP6)
  - T10.2 Conduction and dispersion (CND6), energy sources (ESL6)
  - T10.3 Energy sources (ESL6): **merged into T10.2**
  - T10.4 GWE–GWE exchanges
  - T10.5 Interfaces, performance, user manual and gallery for GWE
  - T10.6 Viscosity (VSC6)
- **Phase 11: Particle Tracking, PRT (Milestone G)**: [docs/dev/plan/phase11.md](docs/dev/plan/phase11.md)
  - T11.1 Input and flow for PRT
  - T11.2 Pollock tracking on DIS
  - T11.3 Release, termination and time stepping
  - T11.4 Track output, events and budgets
  - T11.5 DISV: rectangular and quad-refined cells
  - T11.6 Ternary method for general polygons
  - T11.7 Dry cells and the water table
  - T11.8 Tracking in the same simulation as GWF
  - T11.9 Performance, backward tracking, user manual and gallery for PRT
- **Phase 12: Streams, lakes, wells and the unsaturated zone (Milestone H)**: [docs/dev/plan/phase12.md](docs/dev/plan/phase12.md)
  - T12.0 Input and reference runs
  - T12.1 Extra unknowns in the matrix, and MAW6
  - T12.2 Streamflow routing (SFR6)
  - T12.3 Kinematic-wave storage in SFR
  - T12.4 Lakes (LAK6)
  - T12.5 Implicit lakes; density and viscosity in SFR, LAK and MAW
  - T12.6 Unsaturated zone flow (UZF6)
  - T12.7 Water mover (MVR6)
  - T12.8 Density and viscosity in SFR, LAK and MAW: **merged into T12.5**
  - T12.9 Solute in streams, lakes, wells and the unsaturated zone
  - T12.10 Heat in the same packages
  - T12.11 Interfaces, performance, user manual and gallery

---

## 6. Dependency graph and parallelism

`‖` marks cards that can run side by side.

```
T9.0 ─┐
T9.1 ─┴→ T9.2 → T9.3 ─┬─ T9.4 ‖ T9.5 ‖ T9.7 ‖ T9.8
                      │         T9.5 → T9.6
                      │         T9.8 → T9.9
                      ├─ T9.6 + T9.7 + T9.8 → T9.10
                      ├─ T9.4 → T9.11
                      ├─ T9.10 → T9.24 → T9.11
                      ├─ T9.4 + T9.6 + T9.7 + T9.24 → T9.14
                      └─ T9.11 + T9.14 → T9.22 → T9.12 → T9.13             (Milestone E)

T9.22 → T10.1 → T10.2 → T10.5                                             (Milestone F, with T10.6)
                              T10.2 + T9.10 → T10.4 → T10.5
                              T10.2 + T9.14 → T10.6

T9.0 + T9.2 → T11.1 → T11.2 → T11.3 → T11.4 ─┬─ T11.5 → T11.6 ─┐
                                             ├─ T11.7 ─────────┼→ T11.9    (Milestone G)
                                             └─ T11.8 ─────────┘

T12.0 ─┬─ T12.1 ─────────┬→ T12.7 → T12.9 → T12.10 → T12.11                (Milestone H)
       ├─ T12.2 → T12.3  │   T12.9 also needs T9.6, T9.7, T9.11; T12.10 also needs T10.2
       ├─ T12.2 → T12.4 ─┤   T12.1 + T12.2 + T12.4 + T9.14 + T10.6 → T12.5 → T12.11
       └─ T12.6 ─────────┘   (T12.8 is part of T12.5)

T7.5: parked
```

- T9.0–T9.9, T9.15–T9.21 and T9.23 are done. Next: T9.10, T9.24, then T9.11.
- Longest chain to Milestone E: T9.1 → T9.2 → T9.3 → T9.5 → T9.6 → T9.10 or T9.12 → T9.13.
- Phase 11 depends only on T9.0, T9.2 and T9.24, not on transport. The order GWT, GWE, PRT is the
  owner's; PRT could start earlier if that changes.
- The flow part of phase 12 (T12.0–T12.7) needs nothing from phases 9–11, apart from the
  autotest script of T9.0, and T9.24 for the random models.
- **Order for the rest of phase 9:** T9.10, T9.24, T9.11, T9.14, T9.22, T9.12, T9.13. The tool comes first because every later card uses it. T9.22 comes after
  the last features, so that it is the only solver card left, and before T9.12, so that the timings are those of the final solver. T9.13 documents the end result.

---

## 7. Risks

| Risk | Mitigation |
| --- | --- |
| `:single` loses accuracy in transport: sharp fronts, small concentrations, flow imbalance times concentration | The forms of section 3.8; T9.3 measures on the 1-D problems before other packages build on it |
| The flow of a coupled run differs slightly from MF6's, and the difference shows up as a transport error | Test each case with MF6's flow through FMI6 first, then with the flow in memory (section 4.2) |
| TVD and UTVD limiters stall the outer loop at tight closures | Known for limiters. T9.7 measures how MF6 itself converges and sets the closures of the reference runs per example |
| XT3D dispersion recomputed every step is too slow or too large for the global model | Coefficients on the device (T9.6), reused while the flow is unchanged; XT3D_OFF stays available, as in MF6 |
| The solver stops early or fails on shapes that the MF6 examples do not have (seen in phase 9: T9.16–T9.23) | Random models with ordinary closures against a tight mf6 run, for every engine card (T9.24, sections 2 and 4) |
| A flow and a transport model together do not fit in 16 GB at global size | T9.12 measures it. Both models share the grid and the flow field; `:mixed` and `:single` reduce the rest |
| The ages of the real global run are wrong, because its porosity is a stand-in | The run tests size and speed. Label the ages as not meaningful in absolute terms; replace the porosity later (section 8, decision 14) |
| Particles diverge from MF6 at ties (a corner, a face between two cells, a stagnation point) | Port the tie rules of `MethodSubcellPollock.f90` and `CellDefn.f90` exactly; the autotests cover corner releases; list remaining ties per model |
| Tracks of very different length leave most of the GPU idle | Resumable kernels with compaction (section 3.9); T11.9 measures |
| Track output becomes huge (1e7 particles) | Event selection as in MF6's OC options; binary output by default; endpoints only as an option |
| Small stream networks and lakes slow the GPU down: many launches for little work | Measure host against device per package and choose by size (section 3.10; T12.2, T12.4) |
| Unsaturated-zone waves merge differently in `:single`, so results follow another path | T12.6 compares totals where paths differ and records it; `:mixed` keeps this state in Float64 |
| MF6 edge cases take as much work as the features (seen in Phase 6) | Each package card ports the input checks and messages together with the package |
| Float64 sneaks into kernels and breaks Metal/oneAPI, unnoticed because those backends cannot be tested here | IR hygiene test on rocm covers every new kernel; `T(…)` literals by convention |
| GPU regressions go unnoticed because CI has no GPU | GPU test summary in the card report of every engine card (section 2) |
| A change for transport slows down or alters the flow model | The GWF suite must stay bitwise equal; each engine card reports the `global5m` timing |
| ModflowCoupling patches stop applying after upstream changes | Patches are pinned to base `8dd8c01`; rebasing is its own card (section 2) |
| An open issue from a card report is forgotten | At the merge each open issue goes into a card, is documented, or is dropped (section 2, Report) |

---

## 8. Decisions (project owner)

Short form; the reasons and measurements are in
[docs/dev/history.md](docs/dev/history.md) section 5.

1. **Data (2026-11-06, updated 2026-11-14):** Indus and global inputs are at the paths of
   section 2 (Data) and are never copied into the repository.
2. **ModflowCoupling changes (2026-11-06)** are patches in `patches/modflow-coupling/`: no
   fork, no upstream PRs, no edits to the owner's checkout.
3. **Name (2026-11-06):** `ModflowGPU.jl`.
4. **30″ (2026-11-06):** superseded by decision 11.
5. **GPU tests (2026-11-06)** run only on this machine; CI runs CPU tests and formatting.
6. **Git workflow (2026-11-07):** local card branches, independent review, local
   `git merge --no-ff` with the card report as message, push of `main`. No GitHub PRs.
7. **KernelAbstractions 0.10 is the minimum (2026-11-11).** mGV requires 0.10.7 and AMDGPU 2.11.
8. **Milestone B includes the real global run (2026-11-11).** Done in T5.5b.
9. **Production closures of the GPU engine (2026-11-14):**
   `outer_dvclose = inner_dvclose = 0.01` m; the mf6 engine keeps 5 m
   (`docs/dev/precision.md`).
10. **Domain of the global run (2026-11-15):** everything north of 60°N is masked out in both
    models; Greenland and the Arctic are not modelled.
11. **Phase 7 scope (2026-11-16):** no longitude wrap-around and no 30″ work. Spherical
    geometry (done) and multi-GPU at global 5′ (T7.5) stay.
12. **New models (2026-12-22):** support GWT first, then GWE, then PRT. Multi-GPU is parked,
    because it cannot be worked on with one GPU.
13. **BUY and VSC are in scope (2026-12-22)**, as T9.14 and T10.6 for the list packages, and
    T12.8 for SFR, LAK and MAW.
14. **Porosity of the global age run (2026-12-22):** use a stand-in value for now. Real data
    is available but not important for the current work. T9.12 uses a uniform 0.2, as a
    setting that a map can replace. The specific yield in `global_data` is not used: it has a
    median of 0.055 and values up to 11.
15. **SFR, LAK, MAW, UZF and MVR are in scope (2026-12-22)**, with their solute and heat
    packages, as phase 12. They were left out at first because their calculations are
    sequential or very branchy, and the coupling with mGV does not need them.

Still open:

- **How close must `:single` be on extreme models?** Not decided; T9.22 needs it, and phases 10 and 12 will use it. The examples, autotests and synthetic models keep the
  criteria of section 4 in every option, and `:double` and `:mixed` do not change.
  - *A. As `:double`:* every random model that mf6 solves must converge and be within the limits. No defined end: some models have flows 1e-9 of the others, which Float32 heads
    cannot hold. It would need compensated (two-number) heads and concentrations, with their cost in memory and time.
  - *B. As good as Float32 input allows (recommended):* the error may be the largest of the limit of section 4, 10 times that of mf6, and 10 times the change of mf6 when its input is rounded to
    Float32. Beyond that `:single` must stop with an error that names `:mixed`, never give a wrong result silently. A kind of model where more than 2 % stop gets one diagnosis, then a fix or a documented limit.
  - *C. Examples only:* no work on random models in `:single`, except wrong results without a message.
- **Multi-GPU hardware:** which machine T7.5 could use.
- The open questions about the global flow run and ModflowCoupling: `docs/dev/history.md`
  section 6.
