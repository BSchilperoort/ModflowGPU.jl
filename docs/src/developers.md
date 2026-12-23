# For developers

This section is for people who change ModflowGPU. The developer material is not part of
the manual; it lives in the repository.

- [PLAN.md](https://github.com/BSchilperoort/ModflowGPU.jl/blob/main/PLAN.md): goals, architecture, conventions and the roadmap.
- [CLAUDE.md](https://github.com/BSchilperoort/ModflowGPU.jl/blob/main/CLAUDE.md): working rules for agents and contributors (git workflow,
  precision rules, tests).
- [docs/dev/](https://github.com/BSchilperoort/ModflowGPU.jl/tree/main/docs/dev): developer notes. Start with
  [api_map.md](https://github.com/BSchilperoort/ModflowGPU.jl/blob/main/docs/dev/api_map.md) (map of `src/`),
  [support_matrix.md](https://github.com/BSchilperoort/ModflowGPU.jl/blob/main/docs/dev/support_matrix.md) (what is supported, card by card),
  [mf6_notes.md](https://github.com/BSchilperoort/ModflowGPU.jl/blob/main/docs/dev/mf6_notes.md) (how MODFLOW 6 behaviour is mapped),
  [precision.md](https://github.com/BSchilperoort/ModflowGPU.jl/blob/main/docs/dev/precision.md) and [scaling.md](https://github.com/BSchilperoort/ModflowGPU.jl/blob/main/docs/dev/scaling.md).
- [docs/dev/plan/](https://github.com/BSchilperoort/ModflowGPU.jl/tree/main/docs/dev/plan): the open task cards, one file per phase.
- [history.md](https://github.com/BSchilperoort/ModflowGPU.jl/blob/main/docs/dev/history.md): results, conclusions and decisions of the finished phases.
- [benchmark/results/](https://github.com/BSchilperoort/ModflowGPU.jl/tree/main/benchmark/results): committed benchmark results.

## Running the tests

```sh
julia --project -e 'using Pkg; Pkg.test()'                    # CPU tests (what CI runs)
MFGPU_TEST_BACKEND=rocm julia --project=test test/runtests.jl # GPU tests, on a machine with a GPU
MFGPU_TEST_GROUPS=connectivity,npf julia --project=test test/runtests.jl # selected groups
MFGPU_TEST_JOBS=4 julia --project=test test/runtests.jl       # groups in 4 parallel worker processes
MFGPU_TEST_TIER=fast MFGPU_TEST_JOBS=8 julia --project=test test/runtests.jl # the short suite
julia --project=@runic -m Runic --check .                     # formatting
```

`MFGPU_TEST_JOBS=N` (N > 1) runs the test groups in N worker processes and prints a combined
summary with the test counts. Each worker loads the package once and takes one test group after
the other; one that crashes is replaced and its group fails, and the run fails if any group fails.
The summary names the groups in which no test ran, e.g. after a typing error in `MFGPU_TEST_MODELS`;
a run without any test fails.
Unset or 1 is the serial run (also for `Pkg.test()`; CI sets 3). On a machine with 8 cores (16
threads), N=8 suits the CPU suite (about 6.5 min, 21 GB of memory) and N=6 the suite on
`MFGPU_TEST_BACKEND=rocm` (about 10 min, 22 GB, and 2 GB on the GPU).

### Which tests to run

| When | What |
| --- | --- |
| While working | The groups of the change: `MFGPU_TEST_GROUPS` |
| Before review | The fast tier, plus the groups of the change |
| A change to the engine (kernels, solver, assembly, boundaries, input), once before merging | The full suite on the CPU and on the GPU |
| Milestones | The milestone runs: the full suites with `MFGPU_TEST_TIER=milestone` |

`MFGPU_TEST_TIER=fast` runs a selection of the suite (`TEST_TIERS` in `test/test_groups.jl`): about
3 minutes with 8 workers on an 8-core machine. It has the input and output groups, the main
features of the engine with one or two models compared with MODFLOW 6 each, transport, observations
and the BMI. With
`MFGPU_TEST_GROUPS` it runs the tier *plus* those groups, and a group named there runs whole, also
when the tier has only some of its models:

```sh
MFGPU_TEST_TIER=fast MFGPU_TEST_GROUPS=tv,xt3d MFGPU_TEST_JOBS=8 julia --project=test test/runtests.jl
```

Milestone runs, on a machine with MODFLOW 6 (`REFERENCE_DIR`) and a GPU:

```sh
MFGPU_TEST_TIER=milestone MFGPU_TEST_JOBS=8 julia --project=test test/runtests.jl
MFGPU_TEST_TIER=milestone MFGPU_TEST_JOBS=6 MFGPU_TEST_BACKEND=rocm julia --project=test test/runtests.jl
```

A milestone run is the full suite with what a normal run leaves out:

- On a GPU backend, the groups that never use the device (`HOST_GROUPS` in `test/test_groups.jl`:
  most input groups, output, compare, connectivity, precision, API, the test driver and others) and the host tests of
  `input_lists`. The CPU suite has them; naming a group with `MFGPU_TEST_GROUPS` also runs it.
- On the CPU backend, the run parity cases of `input_lists` in `:single` and `:mixed`.
- The `:double` runs of ex-gwf-nwt-p02a, ex-gwf-nwt-p02b, ex-gwf-hwell-a and ex-gwf-lgrv-gr
  (`LARGE_RUN_MODELS`).

The summary of a normal run says which groups and runs it left out; that of a milestone run says
that it is one. A new test file of a group in `HOST_GROUPS` must not use the device (the driver test
looks for `TEST_BACKEND` and the helpers that use it).

The workers of a parallel run otherwise compile only one variant of each CPU kernel, with bounds
checks. Users get the second variant, without them, from the second launch of a kernel on; only
milestone runs and serial runs test it.

CI has no `reference/`, MODFLOW 6 or input data, so it checks little parity with MODFLOW 6: that
rests on the local runs.

The summary of a run that is restricted by a variable (`MFGPU_TEST_TIER`, `MFGPU_TEST_GROUPS`,
`MFGPU_TEST_MODELS`, or `MFGPU_TEST_SYNTHETIC`, `MFGPU_TEST_HWELL=0` and `MFGPU_TEST_LGRV_GR=0`, which
leave out large models) says that it is not the full suite, and by which of them. Tests that need
`REFERENCE_DIR` or `INDUS_DATA` say so only in the logs when they are skipped.

### Options of a parallel run

- `MFGPU_TEST_LOGDIR` keeps the logs, one per group.
- The long groups are split by model or part (`GROUP_SPLITS` in `test/parallel.jl`). You can select
  models yourself with `MFGPU_TEST_MODELS=a,b`, or `!a,b` for all but those.
- The groups start in the order of the times measured in earlier full runs, longest first
  (`test/unit_times.toml`, not committed).
- The workers compile less than a normal run does (`-O1`, and one variant of each kernel on the CPU
  backend), which gives bitwise the same results. `MFGPU_TEST_FAST_COMPILE=0` turns this off, as a
  milestone run (above) does.
- `MFGPU_TEST_WORKER_MEMORY` is the memory in GB above which a worker is replaced (default 5, or less
  on a small machine).

## Building this manual

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The site is written to `docs/build/`. Warnings fail the build. A change that alters what
users see (a new package or option, a changed keyword, a new address) should update the
matching page under `docs/src/` in the same change.

The build also makes the [example gallery](examples.md): `docs/make.jl` turns the
[Literate](https://fredrikekre.github.io/Literate.jl/stable/) scripts in `examples/` into
pages, and Documenter runs them. They download `mf6examples.zip` and the mf6 6.8.2 Linux
binary (pinned sha256 in `docs/ExampleTools.jl`) into `docs/.cache` (gitignored; CI keeps
the downloads between runs). To use copies you already have, set
`MFGPU_GALLERY_ARCHIVES` to a folder that holds them, for example the `reference/archives`
folder made by `validation/fetch_reference.sh`. The build takes about 11 minutes on one
CPU thread (most of it in the larger examples: ex-gwf-hwell-a, ex-gwf-lgrv-gr and
ex-gwf-nwt-p02b, with their MODFLOW 6 runs) and 4.3 GB of memory.

A new gallery page is a script in `examples/` plus an entry in `ExampleTools.GALLERY`
(script, title and the MODFLOW 6 examples it runs). The overview page lists every
in-scope example of `validation/examples.toml` with its page, and the build fails when an
example that ModflowGPU supports has no page: the card that adds a feature (Newton–Raphson,
XT3D, exchanges) adds the pages of the examples it unlocks.
