# Test suite: why it is slow, and a plan to trim it

Analysis of 2026-12-22 on `main` at 91b9229 (after T9.2). (m) = measured, (e) = estimated.

**Decided by the owner (2026-12-22):** carry it out right after T9.3, before T9.4, one card at a
time: card A (T9.3a), card C (T9.3b), card B (T9.3c).
- Card B **without step 4**: the feature groups keep the comparison of rocm with the CPU backend in
  all presets.
- Card B step 5: nwt-p02a, nwt-p02b, hwell-a and lgrv-gr run in `:double` only at milestones, and in
  the other presets as now.
- The precompiled workload for users (choice 4) is a separate card, later.

## Conclusion
The suite is slow because it **compiles the same code again and again**, not because it checks
too much. In 12 feature groups 72 % of the time is compilation; in four parts of `run` 27–70 % (m).
Each of the 51 work units is a fresh Julia process. The first small model run in a process takes
51 s, of which 45 s is compilation; the second takes 0.6 s (m). Deleting tests would save little:
once a kind of model is compiled, one more test of that kind costs about a second or less.

| Full suite | Now (m) | After card A (e) | After cards A and B (e) |
| --- | --- | --- | --- |
| CPU, 8 workers | 13.8 min | 6–7 min | 5.5–6.5 min |
| rocm, 3 workers | 37 min | 19–21 min | 14–17 min |
| rocm, 6 workers | – | 12–13 min | 9–11 min |

Card A changes only how the tests are run: no test is removed. Without a change, 35 more cards
at the present cost per new group bring the CPU suite to about 22 min (e).

## Where the time goes
Share of wall time by stack sampling, one group per process, CPU backend (m):

| Group | s | Host compile | Kernel compile | mf6, libmf6 | Rest (runs, comparisons, start) |
| --- | --- | --- | --- | --- | --- |
| stepping, builder, picard | 103–122 | 65–72 % | 6–12 % | 0–2 % | 20–23 % |
| hfb, riv_drn_evt, newton | 39–110 | 73–79 % | 7–9 % | 0–1 % | 15–19 % |
| multimodel, krylov, flow_field, input_lists | 136–233 | 59–64 % | 9–14 % | 0–3 % | 22–27 % |
| xt3d_var | 355 | 26 % | **47 %** | 3 % | 24 % |
| assembly | 206 | 30 % | 16 % | **28 %** | 26 % |
| `run`: nwt-p02a/b | 291 | 26 % | 3 % | 0 % | **71 %** |
| `run`: lgrv-gr | 253 | 25 % | 2 % | 0 % | **73 %** |
| rocm: hfb, stepping | 111–163 | 70–74 % | 5–10 % | 0 % | 18–22 % |

- **Processes.** 15 groups in one process: 508 and 495 s (m, two runs). The same groups in
  separate processes: 1743 s in the full run, about 1450 s without its load (e). Each process
  avoided saves 60–70 s.
- **Type combinations.** A kernel is compiled again for every precision, every set of boundary
  packages and every NPF variant. `xvar_formulate_kernel!` costs 5–6 s each time and is compiled
  6 times per precision for `xt3d_conv`: 3 package sets (packages without records in a period are
  left out) × 2 kernel variants. Of the 21 `xt3d_var` run cases, 14 add under 0.3 s of run time.
- **Two variants of each kernel.** On the CPU, KernelAbstractions compiles a second variant from
  the second launch on, when the size is not a multiple of 256. Small tests gain nothing from it.
- **Presets.** `:double` after `:mixed` costs 0–5 s, as they share most code. Dropping `:mixed`
  only moves the compilation to `:double`. The exceptions are four large models (below).
- **rocm.** The GPU is mostly idle. The repeat of each run on the CPU backend is 28 % of `hfb`
  (162 s, 116 s without; m), because it compiles the CPU version too. `kernel_hygiene`
  (340–360 s) is two fresh processes, one after the other.
- **Not a cost:** the number of checks (300,000 `@test`s take 0.3 s, m) and mf6 runs (0–3 %).
  Only the libmf6 oracle in `assembly` matters (58 s).
- **Order of the units.** The weights are out of date. With the right order the same work takes
  12.3 instead of 13.8 min (CPU) and 35.3 instead of 37.2 min (rocm) (simulated from the logs).

## Growth

| | T6.8 (Nov) | T6.11 | T6.14 | T6.19 | T7.2 | T9.2 |
| --- | --- | --- | --- | --- | --- | --- |
| CPU, 8 workers (min) | 5.4 | 7.7 | 9.3 | 10.4 | 12.7 | 13.8 |
| rocm, 3 workers (min) | 16.7 | 22.6 | 28.9 | 36.1 | 35.3 | 37.2 |

- New groups since T6.8 are about 2,240 of the 5,800 s: xt3d_var 451, flow_field 262, multimodel
  219, arraygrid 139, tv 135, hfb 129, gnc 128, spherical 125, xt3d 121, exchange 119, obs 112,
  csv 111, ats 111, transport_input 77 (m, CPU, 8 workers).
- The first run in a process went from 35 to 51 s (m), because the engine has more code.
  Reading the input alone went from 7 to 13 s.
- `run` went from 547 s in one process to 1,501 s in seven: more models, seven starts, more load.

## Card A: run the same tests faster (M)
Files: `test/parallel.jl`, `test/runtests.jl`, `test/test_groups.jl`; no test file changes.

1. **Workers that stay alive.** Each worker loads the package once and takes unit after unit, with
   its own test set, log and counts per unit. A serial run already loads all groups in one process,
   so the tests allow this. A crashed worker is replaced and its unit fails. Watch host memory:
   the full serial suite needed 4.3–5.4 GB in T6.8.
   Saves 4.5–6 min on CPU and 11–15 min on rocm (e, including steps 2 and 3).
2. **Order from measured times.** The driver stores the seconds per unit in a file that is not
   committed and uses them in the next run. Kinds of model that share code go to the same worker.
3. **Split the longest units** by model or part: xt3d_var, multimodel, flow_field, and
   `kernel_hygiene` into its two passes.
4. **`-O1` for the workers.** 21 % faster (467 → 370 s, side by side, m). Heads were bitwise equal to
   `-O2` for 8 models on CPU, and budgets for the 5 of them where compared (m). Not tried on rocm.
5. **One kernel variant on the CPU** (`KernelAbstractions.split_launch` returns `false` in the
   tests). Bitwise equal for 3 models (m). It overrides an internal function, so it needs a guard
   and a check at each KernelAbstractions update. Steps 4 and 5 together: 495 → 352 s (m), so 2–2.5
   min on CPU and 4–5 min on rocm (e).
6. **More workers on rocm.** Try 4, 5 and 6 and record GPU memory. About 6 min less with 6 (e).
   The number of CPU workers stays 8 (8 cores).

**Done (T9.3a, 2026-12-23).** All (m), whole suite, same machine, nothing else running but the
desktop; "before" is the old driver at 54057d3. Memory: the largest total over all processes of
the run, and what the GPU had in use (1.5 GB of it by the desktop).

| Run | Before | After | After, steps 4 and 5 off | Host memory | GPU memory |
| --- | --- | --- | --- | --- | --- |
| CPU, 8 workers | 13.3 min | **6.3 min** | 8.5 min | 16.6 → 21 GB | – |
| rocm, 3 workers | 37.4 min | 15.7 min | – | 9.4 → 15.5 GB | 3.0 → 3.1 GB |
| rocm, 4 workers | – | 12.9 min | – | 16.5 GB | 3.2 GB |
| rocm, 5 workers | – | 12.1 min | – | 19.8 GB | 3.5 GB |
| rocm, 6 workers | – | **10.6 min** | 13.1 min | 22 GB | 3.7 GB |

- **Use 6 workers on rocm.** The GPU has 12 GB left; the 8 cores are the limit now. More than 6
  was not tried.
- **Counts** per group are those of the old driver: 306,097 on CPU, 307,138 on rocm.
- **Steps 4 and 5 are bitwise the same** on both backends: heads in memory and every output file but
  the listings (which hold the date), i.e. heads, budgets, concentrations and observations, for 376
  runs: the `run` models in their presets, all of `test/models`, the `xt3d_var` cases, and the
  transport cases with both kinds of flow. `MFGPU_TEST_FAST_COMPILE=0` turns both steps off. They
  apply to the workers only: a serial run compiles as a user's run does. Repeat the check when
  KernelAbstractions changes; if its `split_launch` is not the known one, step 5 is skipped and the
  summary prints a warning.
- **Different from the plan:**
  - Giving units that share code to the same worker gained nothing (383 s with, 379 s without), as
    every worker soon has most of the code. Left out.
  - The driver uses a pipe to each worker and no Distributed. A worker above 5 GB after a unit is
    replaced (less on a small machine); that did not happen in these runs, where workers ended with
    2 to 4.4 GB.
  - `transport` is split too (T9.6: also `transport[xt3d]` and `transport[sources]`). The tests of a split group that run no list of models now have a name
    for `MFGPU_TEST_MODELS` (e.g. `xt3d_var_unit`), so with that variable set they run only when named.
  - `kernel_hygiene`: the check that every kernel is compiled moved to the `float64acc` pass, which
    compiles them all; before, it looked at both passes together.
  - Workers include the test files in any order in one process, so two files must not use one global
    name for two things. One case was found (`BMI`).
- **What limits it now:** on CPU all workers are busy to the end, so only less work helps. On rocm
  the longest units (`xt3d_var[rest]`, `xt3d_var[newton]`) take 5.5 min, half of the run.
- The time of a unit depends on what its worker ran before (`xt3d_var[gnc]`: 11 or 64 s), so
  judge the budget of a card by the wall time or by a unit's own group in a full run.

Risk: low. A test that depends on a fresh process would show up as a failure. A switch turns off
steps 4 and 5, for milestones.
Done when: counts and results per group equal the old driver's on CPU and rocm; heads of the `run`
models are bitwise equal with and without steps 4 and 5 on both backends; times are recorded here.

## Card B: remove work that adds nothing (S)

| Step | Touches | Saves (e) | What still covers it |
| --- | --- | --- | --- |
| 1. No host-only groups on rocm | the input_* groups, transport_input, output, simulation_loader, api, compare, connectivity, precision, kernel | rocm 1.5 min | The CPU suite; they never use the device, apart from a few runs in input_lists |
| 2. Input parity in `:double` only | input_lists (8 cases with 3 presets) | CPU < 0.2 min | The parsed input is the same in every preset; presets are tested by `run` |
| 3. Store the libmf6 oracle results | assembly, xt3d, xt3d_var, multimodel | < 0.3 min | Same comparison; stored in `reference/` under a hash of the input and the mf6 version |
| 4. CPU repeat on rocm in `:double` only | `_run_parity` in the feature groups, not in `run` | rocm 1–1.5 min | `run` keeps all presets; every run is still compared with mf6 (**choice 2**) |
| 5. Four large models without `:double` | nwt-p02a, nwt-p02b, hwell-a, lgrv-gr | CPU 0.2–0.5, rocm 0.5–1 min | `:mixed` meets the `:double` criteria; about 40 other models keep `:double` (**choice 3**) |

Step 5 also shortens the longest units (lgrv-gr: 253 s, of which `:double` 84 s, m).
Done when: the card report lists the removed runs and what covers each.

**Done (T9.3c, 2026-12-23)**: steps 1, 2 and 5. Step 3 was not built (below); step 4 is not done
(owner). `MFGPU_TEST_TIER=milestone` runs everything that is left out here and turns steps 4 and 5
of card A off.

| Removed from a normal run | Checks | What still covers it |
| --- | --- | --- |
| GPU backend: driver, api, precision, input_tokenizer, input_blocks, input_examples, input_arrays, output, compare, simulation_loader, transport_input, connectivity (`HOST_GROUPS`) | rocm 43,309 | The CPU suite: they never use the device, so they run the same code on every backend |
| GPU backend: the tests of input_lists that run no model on the device | rocm 1,095 | The CPU suite |
| CPU: `:single` and `:mixed` of the 9 run parity cases of input_lists (int_reals, missing_values, dot_names, binary_arrays, null_values, null_petm0, repeat_counts, members_alone, newton_ur_lines) | CPU 5,511 | Their `:double` runs against mf6 (the input is read the same way in every preset); the GPU suite, which keeps all three; `run` tests the presets |
| All backends: `:double` of ex-gwf-nwt-p02a, nwt-p02b, hwell-a and lgrv-gr, with their `:single` vs `:double` head comparison and, on a GPU, the comparison with the CPU | CPU 1,325, rocm 1,329 | `:mixed` (Float64 state and solver), which meets the `:double` criteria; `:double` of about 40 other models; milestone runs |

- The `kernel` group was a candidate of step 1 but launches a kernel on the backend: it stays.
- The CSV test of input_lists (IMS CSV output given twice) is not one of the parity cases and
  keeps `:single` and `:double` everywhere.
- On a GPU the parity cases of input_lists keep all presets: they are that group's runs on the
  device. Step 2 therefore removes CPU runs only.
- Naming a group in `MFGPU_TEST_GROUPS` runs its host tests on a GPU backend too. The summary of
  a run names what it left out. The driver test checks that no file of `HOST_GROUPS` uses
  `TEST_BACKEND` or a helper that does, and the selection (30 new checks, CPU). The summary of a
  milestone run says that it is one.

| Full suite (m, same machine, the old one at 789f06e) | Before | After | Milestone run |
| --- | --- | --- | --- |
| CPU, 8 workers: wall time | 387 s | 362 s | 516 s |
| CPU: checks | 306,137 | 299,331 (−6,836 removed, +30 driver) | 306,167 (the old count, +30 driver) |
| rocm, 6 workers: wall time | 630 s | 579 s | 801 s |
| rocm: checks | 307,159 | 261,426 (−45,733 removed) | 307,159 (the old count) |

Fast tier, CPU, 8 workers: 165 s, 75,520 checks (81,001 − 5,511 + 30).

- **Step 3, storing the libmf6 oracle results: not built.** In the old suite all calls of the
  first-solve oracle (also those of gnc and exchange, which the step does not name) took 79 s on
  CPU (60 calls) and 76 s on rocm, summed over the workers: about 10 and 13 s of wall time with 8
  and 6 workers, below the 20 s that would pay for a cache.

Milestone runs:

```sh
MFGPU_TEST_TIER=milestone MFGPU_TEST_JOBS=7 julia --project=test test/runtests.jl
MFGPU_TEST_TIER=milestone MFGPU_TEST_JOBS=6 MFGPU_TEST_BACKEND=rocm julia --project=test test/runtests.jl
```

## Card C: tiers and CI (S)

| When | What | Target |
| --- | --- | --- |
| While working | The card's own groups | < 2 min |
| Before review, every card | **Fast tier**, `MFGPU_TEST_TIER=fast`: input and output groups, npf, boundaries, sto, newton, stepping, picard, riv_drn_evt and the exchange models of `run`; plus the card's groups on rocm | 2–3 min CPU (e) |
| Engine cards, once before merging | Full CPU and full rocm | 7 + 11 min |
| Other cards | No full run; CI runs after the push (existing rule) | – |
| Milestones | `MFGPU_TEST_TIER=milestone`: full suites, nothing left out, card A steps 4 and 5 off | 10 + 15 min |

**Done (T9.3b, 2026-12-23).** `MFGPU_TEST_TIER=fast` (`TEST_TIERS` in `test/test_groups.jl`),
the `driver` group (test/unit/driver_test.jl), `coverage: false` in CI. All (m), same machine.

| Fast tier | Wall time | Checks |
| --- | --- | --- |
| CPU, 8 workers | **2.8 min** (165 to 177 s) | 81,001 |
| CPU, serial | 10.1 min | 81,001 |
| rocm, 6 workers | 4.1 min (248 s) | 81,333 |

- **Rule:** with `MFGPU_TEST_GROUPS` it is the tier plus those groups, and a group named there
  runs whole. `MFGPU_TEST_MODELS` replaces the model lists of the tier. An unknown tier is an error.
  The summary of a restricted run says "Not the full suite" and why.
- **Full suite** after the card, CPU, 8 workers: 306,137 checks (306,097 and 40 of the driver
  test), 6.4 min (6.4 min before the card, the same day).
- **In it** (seconds of the unit on CPU, 8 workers, where 20 or more):
  - whole groups: backend, precision, api, kernel, the input groups (`input_lists` 125),
    timeseries, output, compare, simulation_loader, transport_input (47), connectivity (27),
    npf (60), boundaries, sto, newton, exchange (91), riv_drn_evt (32), krylov (110), picard (96),
    stepping (89), obs, bmi (51 to 86), driver (20);
  - `run` in two units (147, 127): coupling_rde, ts_tas, wetdry, disu_staggered, newton,
    rad_disu_confined (AMG); twri01, u1disv, u1disv-x (XT3D), nwt-p03a, lgrv-lgr, spbc,
    u1gwfgwf-s1;
  - `transport` (112): the unit tests, mt3dms-p01a, adv01b (CENTRAL), disu01a; `hfb` (40) and `ats` (23):
    the unit tests and hfb_conv_newton, hfb_disu, ats02_retry against mf6.
- **Left out:** the groups disv_disu, spherical, convertible, xt3d, arraygrid, tv, gnc, xt3d_var,
  multimodel, assembly (the libmf6 oracle), amg, csv, builder, synthetic, flow_field and
  kernel_hygiene; in `run`, all other examples (the large ones, FHB and TS6 of ex-gwf-fhb, the
  other wetting, Newton, DISV/DISU, XT3D and exchange examples); in `transport`, the other cases
  (all `adv-schemes` runs). A card that touches one of these adds its group.
- The wall time of the tier depends on how much the engine compiles: seven or more of its units
  compile most of it in their own worker.
- **The driver test** fails when the driver ignores a lost worker, a failed test, a worker that
  fails after its last unit or a run without any test, drops a part of a split group or the units
  after a crash, or always ends with exit code 0 (each tried). In the last case a parallel run of
  the whole suite still ends with 0 and reports the
  failure in its summary only, as the broken driver runs the test itself.
- **Number of Julia processes** (T9.9): never more than `MFGPU_TEST_JOBS` and the driver itself (from 4 jobs on; with fewer, the `driver` unit
  still takes 4). `EXTRA_PROCESSES` (test/parallel.jl) has the processes that a unit starts besides its worker: `driver` 3 (its runs of the driver, one at a time, have up to
  2 workers), `kernel_hygiene` 1 (on a GPU). These units go first and fewer workers start until they are done. Before, they came on top of the workers: about 19 processes at 8 jobs.
  The unit takes 58 s instead of 21 s. The libmf6 oracle of the `assembly` tests, a
  process of a few seconds, is not counted. A new test that starts Julia gets an entry there.
- **Milestone runs** (`MFGPU_TEST_FAST_COMPILE=0`): only they and serial runs use the CPU kernels
  without bounds checks that users get.

  Since T9.3c the commands are those of card B (`MFGPU_TEST_TIER=milestone`).
- **CI:** `action.yml` of julia-runtest v1 has `coverage` (default `true`) and `check_bounds`
  (`yes`, `no` or `auto`; default `yes`). Coverage is now off; nothing read it. The effect on the
  time of CI is not measured yet.

**CI** has no `reference/`, mf6 or Indus data, so it checks units but almost no MF6 parity. Parity
rests on the local full runs. The last three CI runs took 28, 35 and 39 min (GitHub).
`julia-runtest` turns on coverage and bounds checks by default (from memory: check its
documentation). Nothing in the workflow uses the coverage. Locally, krylov and stepping took 175 s
plain, 248 s with bounds checks and 389 s with both (m). Set `coverage: false`: about a third less
(e). Keep the bounds checks, which find real errors. Card A helps CI as well.

## Rules for new cards
1. **Budget:** full CPU suite 8 min, rocm 12 min. A card adds at most 60 s of test time in a warm
   worker. The driver prints the time per unit and marks units over budget. A card that goes over
   shortens something in the same card.
2. **Reuse type combinations.** New cases are variants of an existing model with the same packages.
   At most two new package sets per feature, and every package has records in every period.
3. **Presets:** one model per feature in all three presets, other runs in `:single` and `:double`,
   input and message tests without a run or in `:double`.
4. **Size:** feature models have at most 500 cells and 20 steps. Larger examples go to the results
   page (`docs/parity/collect.jl`), with one per feature in `run`. For example, 3 or 4 of the 36
   `adv-schemes` runs in the suite and all of them on the results page.
5. **Extend a group** before adding one. Host-only groups do not run on rocm.
6. The number of `@test`s does not matter. Keep detailed checks.

## Considered and not proposed
- **A precompiled workload for the tests only.** A single `stepping` run goes from 103 to 58 s
  (m), but each source change costs 130 s (m). With card A it gains only about
  85 s per worker.
- **Deleting feature cases, fewer checks, storing mf6 runs:** hardly any gain (see above).

## Choices for the owner
1. **Cards A and C:** carry them out now, before T9.4? They pay back within a few cards.
2. **Card B step 4:** feature groups then no longer compare `:single` and `:mixed` on the GPU with
   the CPU directly. That is a real, small loss of coverage.
3. **Card B step 5:** `:double` is then not tested at the size of the four large models. Also a
   real loss; they can stay in the milestone run.
4. **Startup for users:** a precompiled workload in the package itself could bring a first run from
   51 to about 14 s (m, with a trial package). The cost is about 130 s of precompilation at
   installation and after each source change, unless switched off for development. A separate card.

## Reliability
Another agent was using the machine, so single times can be off by 10–25 %. Side-by-side runs and
compile shares are more reliable. Times after each card come from a simulation of the workers with
the unit times of the last full runs and 50–70 s saved per avoided start; neither a persistent
driver nor 6 GPU workers has been tried. The gain of `-O1` on rocm (20 %) is an assumption.

## Random models against MF6
The tool of T9.24, in `validation/sweep/`: it makes random models, runs mf6 and the engine, and judges the difference by the rules of PLAN.md section 4 (for `:single`
also section 8, decision 16). It is not part of the test suite; the group `sweep` tests its random numbers, its verdicts and a few models (2 s warm).

```sh
export REFERENCE_DIR=/path/to/reference      # default: reference/ of the checkout
mkdir -p /tmp/sweep/cache
julia validation/sweep/run.jl run out=/tmp/sweep/new.txt cache=/tmp/sweep/cache tmp=/tmp/sweep          # the standard set, CPU, all presets: 13 to 22 min
julia validation/sweep/run.jl run out=/tmp/sweep/gpu.txt cache=/tmp/sweep/cache tmp=/tmp/sweep backend=rocm seeds=1:24 jobs=4
julia validation/sweep/run.jl run out=/tmp/sweep/old.txt cache=/tmp/sweep/cache tmp=/tmp/sweep engine=/path/to/worktree
julia validation/sweep/run.jl compare /tmp/sweep/old.txt /tmp/sweep/new.txt
julia --project=test validation/sweep/run.jl keep transport 120 /tmp/sweep/model                        # the input of one model
```

`run.jl` without a command lists the options (processes, time limit per model, memory and disk that must stay free). Run the same command again after a stop: the models in the output file are
skipped. An engine of another commit needs its own worktree, with `Manifest.toml` copied into it; the models and the comparison are always those of the checkout that `run.jl` is in.
A sweep that is killed leaves its folder `sweep_*` in `tmp`; the next sweep with the same `tmp` removes it.

The families are `flow`, `transport`, `exchanges` and `sections` (T9.25: nearly steady vertical sections of 300 to 1000 columns and 3 to 12 layers, flow with tight and transport mostly with SIMPLE closures; the solver of transport is what they test).
`preconditioner=amg` (or another one) runs the engine as if the user had chosen it. The note of a model says when steps were repeated (`repeated steps: 2 ilu0`): results to look at.

**Verdicts.** All saved steps and the end time are compared with a run of mf6 with tight closures: heads, concentrations (also immobile and sorbed), which cells are dry, and the terms of all budget files.

| Verdict | Meaning |
| --- | --- |
| agrees | every error is below the limit, or below 10 times the error of mf6 with the same input (`:single`: also 10 times the change of mf6 when its input is rounded to Float32) |
| **WRONG** | the run ends without a message and is beyond that: wrong without a message |
| undetermined | beyond it, but mf6 changes its own result by as much with closures × 0.5, another ordering or input × (1 ± 1e-14) |
| does not converge, error, time limit | the engine stops and mf6 does not |
| mf6 fails too, only mf6 fails | mf6 does not converge with this input |
| no tight run | mf6 converges, but not with closures of 1e-5 or less: nothing to compare with |

How the errors are measured:
- Heads in m; concentrations relative to the largest absolute value in the file of the tight run, over all steps; every budget term relative to the total of its step. The limit is 1e-3 for each, in every preset;
  the number of cells that are dry in only one of the two must be 0, or at most 10 times that of mf6.
- Steps are compared at equal times. Without ATS both must have saved the same steps. With ATS the steps can differ, because their length depends on the number of outer iterations; `steps=` in the output is then the
  number of steps that were *not* compared. The ends of the periods always are.
- A model where one cell has a concentration far above all others (mf6 does that in nearly dry NEWTON cells) has a scale that hides errors elsewhere.

Under the table of a sweep are the **largest errors that pass**, and the models whose limit is 1 m or 100 % because mf6 itself is that far off. Read them: a pass says that the engine is not much worse than mf6, not that it is
right.

What mf6 says about a model is kept in the cache: one file per model with the arrays of the tight run (0.15 MB on average), used only if the input, mf6 and `REFERENCE_VERSION` are the same.

**The same seed is the same model.** A draw depends only on the family, the seed and the *name* of the draw (`draws.jl`), not on what was drawn before, so a new option leaves the others
as they are. The generators of the tests that two families use (`random_transport`, `random_transport_exchange`) draw from Julia's `MersenneTwister`: with another version of Julia, or a change in
them, those models can change. The output has a hash of every input, and `compare` does not compare different models.

**Adding to it** (nothing in `run.jl`, `worker.jl`, `sweep.jl` or `verdict.jl` needs to change):
- *An option:* a draw with a new name in the function of the family, with `from` the first seed that may have it, for example
  `buy = pick(d, "buy", (false, true); from = 201)`, then change the input files with `add_option` or `change`. Seeds before `from` get the first value. Extend the range of the family in `standard.jl`, and leave out the new seeds that mf6 cannot solve.
  `flow_model` makes flow and transport models: there `from` depends on `d.family` (see `flow_packages`), or models of the other family change.
  Use a name that no other draw of the family has (`grep '"name"'`): two draws with one name have the same random number.
  Never change the values of an existing draw, or the seeds of the standard set that others have reported.
- *A family:* a function `(dir, d::Draws) -> description` that writes the input, a line in `FAMILIES` (families.jl) and its seeds in `standard.jl`.
- *A new kind of output* (temperature, stage, tracks in a grid-like binary file): a line in `FIELD_FILES` (reference.jl) and, for a new kind of result, one in `LIMITS` (verdict.jl).
  A change in the comparison or the reference runs needs another `REFERENCE_VERSION`.
- *Another loop over the time steps:* `loop=steps` runs the models with `prepare_time_step`, `do_time_step` and `finalize_time_step`, `loop=solve` with a loop over `solve` in the way
  ModflowCoupling did (`own_loop` in sweep.jl; T9.11), by default `run_simulation`. `compare` of two outputs then compares the loops. With `loop=solve` ATS models stop at a failed step, which it does not make shorter, and MXITER models are WRONG, because it solves every solution once (libmf6 has no more in its XMI).
- *Another way to run the engine* (for example a BMI loop): `Sweep.judge(family, seed; engine)` takes any function with the arguments of `run_engine`.

**What it cannot do.** Observations, CSV and listing files are not compared, nor text output of any kind (PRT tracks need their own comparison). Models that mf6 cannot solve are left
out of the standard set, a third of the exchange models and a quarter of the transport models, mostly with ZERO_ORDER_DECAY, or TVD and UTVD in drying NEWTON cells; so those are tested less. Errors below 10 times that of mf6 are not seen: with loose closures that can be much (58 of 386 models in `:double` have a limit of 1 m or 100 %). The largest model has 7000 cells.

### Standard set (T9.25, engine 85ad4a5d50, 2026-12-28)
441 models that mf6 solves, 1323 runs on the CPU in 13 min with 7 workers and a filled cache. The rocm part (seeds 1 to 24 of each family, those that mf6 cannot solve
included) took 15 min with 6 workers, mostly sections in `:single`.

| Family | Preset | Models | agrees | WRONG | undetermined | does not converge | time limit | mf6 cannot solve |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exchanges | `:double`, `:mixed`, `:single` (each) | 91 | 90 | 0 | 0 | 1 | 0 | 0 |
| flow | `:double`, `:mixed` (each) | 155 | 155 | 0 | 0 | 0 | 0 | 0 |
| flow | `:single` | 155 | 142 | 10 | 0 | 3 | 0 | 0 |
| sections | `:double`, `:mixed` (each) | 51 | 51 | 0 | 0 | 0 | 0 | 0 |
| sections | `:single` | 51 | 28 | 2 | 2 | 17 | 2 | 0 |
| transport | `:double`, `:mixed` (each) | 144 | 143 | 0 | 1 | 0 | 0 | 0 |
| transport | `:single` | 144 | 119 | 7 | 0 | 16 | 2 | 0 |
| rocm: exchanges | `:double`, `:mixed` (each) | 24 | 16 | 0 | 0 | 1 | 0 | 7 |
| rocm: exchanges | `:single` | 24 | 17 | 0 | 0 | 0 | 0 | 7 |
| rocm: flow | `:double`, `:mixed` (each) | 24 | 22 | 0 | 0 | 0 | 0 | 2 |
| rocm: flow | `:single` | 24 | 19 | 3 | 0 | 0 | 0 | 2 |
| rocm: sections | `:double`, `:mixed` (each) | 24 | 12 | 0 | 0 | 0 | 0 | 12 |
| rocm: sections | `:single` | 24 | 7 | 0 | 0 | 5 | 5 | 7 |
| rocm: transport | `:double`, `:mixed` (each) | 24 | 15 | 0 | 1 | 0 | 0 | 8 |
| rocm: transport | `:single` | 24 | 13 | 0 | 0 | 1 | 2 | 8 |

Every model of `:double` and `:mixed` that is wrong, stops or is undetermined ((m) measured, (i) inferred):

| Model | Preset | What | Cause |
| --- | --- | --- | --- |
| exchanges 15 (thin DISU, NEWTON, UTVD, FREUNDLICH, zero-order decay) | both | does not converge | At the limit of OUTER_MAXIMUM 100: mf6 needs 99 outer iterations in this step, the engine 105 (m). With 500 the errors are those of mf6 |
| transport 14 (DISU, sorption) | both | undetermined | mf6 changes by the same 0.0254 with input × (1 ± 1e-14) (m) |

Before T9.25 transport 120 and 184 were WRONG in `:double` (concentrations 29 and 83 % off) and 66 stopped in `:mixed`; the causes are in docs/dev/precision.md, "The decision path of `:auto`", also for a preconditioner
that the user chooses. Outside the standard set (transport seeds up to 380) 210 and 310 are WRONG and 330 stops in `:mixed`, as before.

`:single`: 19 wrong, 37 that stop, 2 undetermined, 4 over the time limit (main: 27, 26, 4 and 10). In T9.25 a solve in Float32 that only met the closures, without reducing the residual, no longer counts as solved, so more models stop with a message that were wrong without one.
- GHB with a large conductance times the resolution of a Float32 head, budget only: flow 12, 14, 33, 96, 99, 110, 116 and 155, transport 138; other closures or preconditioners do not help (m). Flow 129 is the same with CHD (i).
- Accepted too early: flow 11 (with tighter closures it is right) (m).
- CG in Float32 with COMPLEX closures blows up (corrections of 3.5e4 m, residuals of 5e6), a later solve reduces that residual more than ten times and counts as solved (m): sections 37 and 99 (heads 2010 and 57 m off; 99 was 14 m off before, mf6 1.6 m) and 50 (undetermined).
- Float32 flows times large concentrations, groundwater age: transport 72, 92, 100 (m), 160 (i). Not examined: transport 34, 122.
- Stops: flow 67, 137, 143; transport 4, 8, 32, 36, 51, 65, 66, 80, 81, 120, 140, 149, 184, 186, 192, 200; exchanges 85; sections 1, 5, 16, 18, 23, 31, 34, 45, 47, 51, 53, 59, 61, 66, 70, 84, 109. Over the time limit: transport 24, 28, sections 95, 100.
  WRONG on main: flow 137, transport 24, 120, 149 and 192, sections 31, 53, 66 and 70. Undetermined there with heads 11 and 217 m off: sections 5 and 84. The only one that agreed is transport 65: zero-order decay, LANGMUIR and DBD in Float32 change by 0.026 in every outer iteration, with OUTER_DVCLOSE 0.0009,
  while every linear solve converges in one iteration (m); main got through with one more try.

**On 7b345b1** (before T9.21) 12 of the 155 flow models are WRONG in `:double` and 14 in `:mixed`; all agree on main.

### Density models of the standard set (T9.14, 2026-12-28)
From seed 1001 on about two in three models of `flow`, `transport` and `exchanges` have `BUY6` (one or more species, both formulations, with NEWTON, HFB6, ATS and MXITER); seeds up to 1000 are the same models as before. The standard set has
1001 to 1028 without those that mf6 cannot solve: 497 models, 1491 runs, on the CPU 15 to 22 min with 6 workers and a filled cache.

| Models from seed 1001 | Preset | Models | agrees | WRONG | does not converge |
| --- | --- | --- | --- | --- | --- |
| exchanges | each | 19 | 18 | 0 | 1 |
| flow | `:double`, `:mixed` (each) | 17 | 17 | 0 | 0 |
| flow | `:single` | 17 | 16 | 0 | 1 |
| transport | `:double`, `:mixed` (each) | 20 | 20 | 0 | 0 |
| transport | `:single` | 20 | 19 | 0 | 1 |

All models without `BUY6` are bitwise those of 2a028ce in `:double`, `:mixed` and `:single` (m). What stops: exchanges 1010 (a dry cell at a GWT6-GWT6 exchange with XT3D; mf6 does not converge either with RCM ordering), flow 1026 and transport 1020 (no `BUY6`), both `:single`.

On rocm seeds 1001 to 1012 of each family (108 runs with those that mf6 cannot solve) have the verdicts of the CPU, and bitwise its results in 60 of the 66 runs that are in the standard set (not transport 1001 and 1009).

Seeds 1029 to 1070, outside the standard set, each family and preset:
- WRONG: transport 1035 in all presets. A nearly dry NEWTON cell with CENTRAL gets a concentration of -782, which sets its density; from that step on the errors grow by 1e4 to 1e5 per step. The model is ill-conditioned (m): mf6 with tight closures and
  RELAXATION_FACTOR 0.97 is as far from its own tight run (concentrations 0.019, heads 0.015 m) as we are. The changes of the sweep do not include RELAXATION_FACTOR. In `:single` also flow 1053 and 1061, budget only.
- Stops, `:single` only: flow 1048, transport 1052 and 1068.

Review of T9.14, seeds 3001 to 3165 of each family (3121 on only `:double` and `:mixed`): 201 models with `BUY6` that mf6 solves with a usable tight run (m).

| Preset | agrees | WRONG | does not converge | undetermined |
| --- | --- | --- | --- | --- |
| `:double` | 187 | 4 | 8 | 2 |
| `:mixed` | 185 | 6 | 8 | 2 |
| `:single` (142 models) | 126 | 8 | 7 (and 1 over the time limit) | 1 |

- WRONG in `:double`: with tight closures all four agree with mf6 or, exchanges 3113, dry the same cells as mf6 with RCM ordering. Flow 3013 and 3135 and exchanges 3163 stop too early with loose closures (flow 3013: transport closures of 0.1; exchanges 3163: 0.0022 m with an OUTER_DVCLOSE of 0.01).
  In `:mixed` also flow 3062 (head 27 m, limit 24) and transport 3002 (mf6 with closures x 0.1 to 0.9 has 0 to 142 dry cells there).
- Stops in `:double`: mf6 fails too with another ordering, relaxation, closures or an input of 1 + 1e-14 (flow 3015, 3054, 3065, 3114 and 3117, transport 3130), or both fail without `BUY6` (exchanges 3029); in flow 3076 mf6 is 53 m off.
- `:single`, those looked at one by one: flow 3002 and 3119, transport 3015 and 3070 are off without `BUY6` too, by as much or half; flow 3027 (perched, budget 44 against 1.3 without) is worse with it.
