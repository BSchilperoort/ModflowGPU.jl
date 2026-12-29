# Precision findings

Measured `:single` (Float32) vs `:double` (Float64) behaviour of the engine (PLAN.md
section 3.7). T2.8 adds the Float32 closures and the head and budget differences on every
parity model; this file starts with the assembly and residual findings of T2.6.

## Assembly and flux-form residual (T2.6)

Kernels: `assemble!` and `flux_residual!` (src/solver/csr.jl). The residual is computed
in flux form, `brhs − bdiag·h' − Σ C·(h'_m − h'_n + Δr)`, with compensated (Neumaier)
summation of the row in `T`. Test: test/parity/assembly_test.jl (group `assembly`).

**Universal residual test** with MF6 6.8.2 tight-closure heads (offsets formed in
Float64, then cast): max |res| / max Σ|terms| over all saved steps, and the bound
`eps(T)·max(Σ C·(|h'_m| + |h'_n| + |Δr|) + |bdiag·h'| + |brhs|) / max Σ|terms|` from
rounding the offset heads to `T`. CPU and ROCm (RX 7800 XT) give bitwise identical results.

| Model | nodes, steps | `:double` | `:single` | `:single` rounding bound |
| --- | --- | --- | --- | --- |
| ex-gwf-toth | 20000, 1 | 5.7e-13 | 4.6e-5 | 1.3e-4 |
| ex-gwf-hanic | 2601, 1 | 3.4e-11 | 2.1e-7 | 1.2e-6 |
| ex-gwf-hanir | 2601, 1 | 3.4e-11 | 2.1e-7 | 1.2e-6 |
| ex-gwf-hwell-a | 153164, 60 | 1.6e-12 | 8.0e-5 | 4.8e-4 |
| fhb_const (synthetic) | 30, 20 | 2.5e-12 | 7.2e-7 | 3.7e-6 |
| coupling_rde (synthetic) | 337, 10 | 8.0e-13 | 2.7e-7 | 8.1e-7 |

The `:double` values are MF6's own closure (the residual left by its inner solver). The
`:single` values are set by rounding the offset heads to Float32: the device assembly
reaches the same level as the host loop of T2.3 (toth 4.6e-5 then and now), and the
`< 1e-8` criterion of PLAN.md section 4 cannot be met in Float32, so `:single` passes
against the rounding bound.

**Why toth and hwell-a are large: the clamp in the reference heads.** Rule 1 sets
`r = clamp(STRT, bot, top)`. In confined cells with heads far above the cell top this
moves `r` away from the heads: toth has STRT 10000 m, cell tops from 50 m, heads
9984–11014 m, so `max |h'| = 10600 m`; hwell-a has STRT 50 m in cells 0–10 m thick,
`max |h'| = 49 m`, and its first time steps are very short (`delt` = 3.5e-6 d, so the
storage terms `rho·h'` are large). Measured on the first step in `:single` (scratch
experiment, not a test):

| r | toth max \|h'\| | toth residual (bound) | hwell-a max \|h'\| | hwell-a residual (bound) |
| --- | --- | --- | --- | --- |
| `clamp(STRT, bot, top)` (current) | 10600 | 4.6e-5 (1.3e-4) | 49 | 1.7e-9 (1.3e-7) |
| `STRT` (no clamp) | 1010 | 2.9e-6 (1.2e-5) | 0.21 | 3.2e-8 (1.6e-7) |
| MF6's converged heads | 0 | 4.1e-8 (1.2e-7) | 0 | 7.8e-8 (1.2e-7) |

Proposal for the owner (adopted after T2.6 and implemented in T2.8, see below): use
`r = STRT` without the clamp in ICELLTYPE 0 cells (the clamp only matters for
convertible cells, T6.1). Re-referencing `r` between stress periods was not adopted.

**Rule 1 as implemented (T2.8).** `reference_heads` (src/gwf/offsets.jl): `r = STRT` for
ICELLTYPE 0, `clamp(STRT, bot, top)` for convertible cells, and the clamp also for a
confined cell whose STRT is not finite or lies more than
`D = max(zmax − zmin, 1000 m)` outside the model's elevation range `[zmin, zmax]`
(`REFERENCE_FALLBACK_MIN_DISTANCE`; such values are sentinels, and the number of cells
is logged). None of the parity models triggers the fallback. Universal residual test,
re-measured (all saved steps, `:single`, rounding bound in brackets): toth 2.9e-6
(1.2e-5; was 4.6e-5), hwell-a 4.8e-6 (1.5e-4, 60 steps; was 8.0e-5), hanic/hanir 2.1e-7,
fhb_const 7.3e-7, coupling_rde 1.3e-7; `:double` unchanged.

**Cancellation test** (a column of 100 cells at 5000 m, 1 cm head differences, K = 3, a
GHB-like term on one cell): max |res_single − res_double| / max |res_double|:

| Form in Float32 | error | 1e-4 criterion |
| --- | --- | --- |
| flux form with offsets (rules 1 and 2) | 6.0e-6 | passes |
| flux form with absolute heads (no rule 1) | 6.3e-2 | fails |
| `b − A·h` with absolute heads (MF6's form) | 1.1e-1 | fails |

**Oracle vs libmf6** (first `solve`, `SLN_1/AMAT` and `b' = RHS − AMAT·r`): `:double`
amat is bitwise equal on all six models and `b'` within 3.6e-16 of
max(|RHS| + Σ|a·r|); `:single` within 7.1e-8 (amat, relative to max |a|) and 5.3e-8
(`b'`), i.e. one Float32 rounding.

## Linear solvers (T2.7)

Kernels: `src/solver/krylov.jl`. Vectors are in `Ts`, the Jacobi inverse diagonal in
`Tp`; every dot product and norm (`L2NORM0`, rho, the denominators, the max-abs `δ` and
residual) is a device reduction accumulated in `Ta = accumulation_type(backend, Ts)`:
Float64 when the backend has it (so also in `:single` on CPU and ROCm), else `Ts`. The
reduction is a pairwise tree in each 256-item work group, then one work group over the
group results; the scalars and the convergence test are Float64 on the host. Note for
T3.1 (no `double` in `:single` device IR): the reduction kernels of `:single` contain
Float64 by design (rule 4) on backends with Float64; the IR check must exempt them or
run with `Ta = Float32`.

Test: test/unit/krylov_test.jl (group `krylov`), random M-matrices (n = 500, about 6
neighbours per row), RELATIVE_RCLOSE 1e-11 (`:double`) or 1e-6 (`:single`); error
`max |x − x\| / max |x\|` (badly scaled: in the scaled variables `√|a_nn|·x`), CPU backend,
iterations in brackets:

| Case | `:double` | `:single` |
| --- | --- | --- |
| SPD, CG | 3.5e-11 (122) | 8.8e-7 (20) |
| SPD, MF6 sign (CG on −A) | 2.6e-11 (108) | 6.6e-7 (20) |
| SPD, rows scaled by e^N(0,1), CG + DIAGONAL | 8.3e-12 (63) | 2.8e-7 (20) |
| SPD, MF6 sign, BiCGSTAB | 4.4e-11 (29) | 7.8e-6 (13) |
| nonsymmetric, BiCGSTAB | 2.5e-11 (16) | 1.5e-6 (10) |
| nonsymmetric, MF6 sign, BiCGSTAB | 2.0e-11 (18) | 1.7e-6 (10) |
| nonsymmetric scaled, BiCGSTAB + DIAGONAL | 2.2e-12 (27) | 2.1e-7 (11) |
| nonsymmetric scaled, BiCGSTAB + L2NORM | 3.2e-12 (2000, see mf6_notes) | 1.2e-7 (11) |

The attainable relative residual of the recursively updated residual is about 1e-12 in
Float64 on these matrices (on one of them CG reaches 1e-9 in 27 iterations and needs
about 1000 for 1e-12, also in a host Float64 port), and about 1e-7 in Float32. In Float32 an absolute
INNER_RCLOSE below `eps(Float32)·‖A‖·‖δ‖` cannot be reached and the solve runs to
INNER_MAXIMUM; T2.8 sets the `:single` closures. ROCm (RX 7800 XT) and the CPU backend give
the same iteration counts in `:double` and `δ` within 1e-10.

Timing on the RX 7800 XT, 1e6 rows (2 × 500 × 1000 DIS grid, 7-point stencil), Jacobi:
CG 0.53 ms per iteration (`:double`) and 0.38 ms (`:single`); BiCGSTAB 1.05 ms and
0.69 ms. Each CG iteration has 2 host synchronisations (one 4-value copy each), BiCGSTAB 3.

## Outer iterations, closures and end-to-end parity (T2.8)

Kernels and host logic: src/solver/picard.jl (outer loop, correction solve with zero
initial guess, rule 3), src/budget.jl (flows in `T`, budget sums as device reductions in
Float64 where available, rule 4). Test: test/parity/run_test.jl (group `run`): every
saved step of our HDS and CBC files and every listing budget table against MF6 6.8.2
tight-closure runs (OUTER_DVCLOSE 1e-9, INNER_DVCLOSE 1e-10, INNER_RCLOSE 1e-10 or the
synthetic models' own tight IMS).

**Float32 closures** (`FLOAT32_CLOSURES`, applied by `PicardSettings` when `T = Float32`;
closures already looser are kept):

| Closure | Float32 floor | Why |
| --- | --- | --- |
| OUTER_DVCLOSE | `max(1e-6 m, eps32 · max_n \|h'_n\|)` (checked every outer iteration) | A Float32 offset head resolves `eps32·\|h'\|`; the correction of a converged state is noise of ~0.25 `eps32·max\|h'\|` (toth: `\|δ\|` stalls at 3.05e-5 m with offsets up to 1010 m, so a fixed 1e-5 never converges) |
| INNER_DVCLOSE | 1e-6 m; at least `eps32 · max_n \|h'_n\|` for the rest of the step once a correction meets OUTER_DVCLOSE but its inner solve did not converge (T5.3, T6.0, below) | the first inner correction of a converged Float32 state is rounding noise of that size |
| INNER_RCLOSE (absolute options) | `≥ eps32 · max_n Σ_m \|terms\|` of the first outer iteration of the step (×√n for the L2 options) | the rounding level of the flux-form residual (rule 2); T2.7: an absolute rclose below ~`eps32·‖A‖·‖δ‖` is unreachable |

Measured: the factor on the rclose floor sets the `:single` budget discrepancy (hanic: 10
→ 0.0055 %, 2 → 0.0016 %, 1 → 0.0008 %, 0.5 → same heads); 1 is used. OUTER_DVCLOSE
floors 1e-5 and 1e-6 both converge on every model; 1e-6 halves the `:single` head error
on coupling_rde (1.1e-5 → 1.5e-6 m vs `:double`) for 15 % more outer iterations.

**End-to-end parity** (CPU backend; ROCm on the RX 7800 XT gives bitwise identical heads
in both presets). Heads: max |Δh| over all saved steps vs MF6; CBC: max |Δq| over all
records (FLOW-JA-FACE, STO-SS, package lists) / total inflow of the step; listing: every
term's rate in and out (incl. the CHD split) beyond the printed rounding / total
inflow; pd: max |percent discrepancy| over the steps; iterations: outer/inner summed over
the steps (MF6 with ILU0, ours with Jacobi until Phase 4).

| Model | steps | `:double` max \|Δh\| | `:single` max \|Δh\| | `:single` vs `:double` (final) | CBC `:double` / `:single` | listing `:single` | pd `:single` | outer/inner `:double`, `:single`, MF6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ex-gwf-toth | 1 | 5.6e-9 | 4.9e-5 | 4.9e-5 | 3.4e-13 / 3.2e-7 | 1.3e-7 | 2.5e-5 % | 3/1247, 3/1435, 2/254 |
| ex-gwf-hanic | 1 | 1.5e-9 | 5.1e-7 | 4.6e-7 | 9.4e-10 / 4.0e-7 | 0 | 1.0e-3 % | 3/199, 3/146, 2/39 |
| ex-gwf-hanir | 1 | 1.4e-9 | 5.0e-7 | 5.3e-7 | 9.0e-10 / 4.9e-7 | 0 | 1.2e-3 % | 4/222, 3/151, 2/39 |
| fhb_const | 20 | 5.0e-11 | 5.9e-6 | 4.1e-7 | 1.6e-11 / 1.4e-6 | 6.7e-8 | 2.3e-4 % | 29/190, 28/149, 29/2251 |
| coupling_rde | 10 | 1.2e-11 | 1.2e-5 | 1.5e-6 | 9.2e-13 / 1.5e-7 | 7.7e-7 | 1.9e-4 % | 103/5722, 55/1101, 142/107439 |
| coupling_rde, SIMPLE 0.8 | 10 | 8.4e-11 | 3.8e-5 | 1.7e-5 | 1.4e-12 / 5.8e-7 | 3.4e-6 | 4.9e-4 % | 137/6402, 75/1825, 137/3807 |
| coupling_rde, COOLEY 0.5 | 10 | 1.3e-10 | 1.3e-5 | 1.7e-5 | 2.4e-12 / 1.7e-7 | 9.6e-7 | 2.2e-4 % | 94/4460, 58/1202, 94/5483 |
| coupling_rde, DBD | 10 | 1.5e-10 | 1.7e-5 | 8.5e-6 | 3.0e-12 / 3.4e-7 | 1.3e-6 | 3.4e-4 % | 112/5363, 66/1295, 113/5346 |
| coupling_rde, MODERATE | 10 | 1.1e-10 | 3.1e-5 | 6.3e-6 | 2.1e-12 / 4.5e-7 | 2.6e-6 | 5.1e-4 % | 94/4351, 55/1086, 94/1028 |
| coupling_rde, COMPLEX | 10 | 1.5e-10 | 2.2e-5 | 1.5e-5 | 3.0e-12 / 3.1e-7 | 1.5e-6 | 3.7e-4 % | 125/5750, 70/3548, 125/4019 |

The under-relaxation variants run with OUTER_DVCLOSE 1e-9, INNER_DVCLOSE 1e-11 and
INNER_RCLOSE 1e-9; their `:double` outer counts equal MF6's within one iteration.
The inner counts reflect Jacobi vs ILU0 and the relative denominator guard of the Krylov
solvers (`_safe_div`, docs/dev/mf6_notes.md): with MF6's absolute `DPREC` guard the
correction solves stalled at |r| ~ 1e-8 and hit INNER_MAXIMUM every outer iteration
(hanir `:double` 16/14402, coupling_rde 226/215792; MF6's own 107439 inner iterations on
coupling_rde show the same stall). Columns other than `:single` vs `:double` were
re-measured after that change. COMPLEXITY COMPLEX enables backtracking, which MF6
used in 3 of 125 outer iterations; the row above was measured before T6.2a, when
ModflowGPU did not backtrack (since T6.2a it backtracks in the same 3 iterations, see
"Backtracking (T6.2a)" below). In `:single` the outer loop stops at the Float32 floors,
hence fewer outer iterations than MF6.

**ex-gwf-hwell-a** (153164 cells, 60 steps, BiCGSTAB; part of the run parity test with
`preconditioner = :amg` since T4.3, where `:single` converges in every step, max |Δh|
3.0e-7 m, 596 inner iterations; `MFGPU_TEST_HWELL=0` skips it). With Jacobi, `:single` on ROCm: steps 1–56 converge in 2–15 outer iterations and
stay within 2e-5 m of MF6 (max |h'| 5.8 m); in step 57 (`delt` = 0.096 d) the Jacobi
BiCGSTAB solve does not converge in 1000 iterations and returns a correction of 3656 m
for a residual of 0.93, after which the outer iterations diverge (NaN by iteration 8).
Until T2.8's last fix the max-abs reduction skipped NaN and the step was reported as
converged; it now propagates NaN and the outer loop stops with a warning (and
`ConvergenceError`). `:double` on ROCm converges in all 60 steps (231 s at T2.8 merge time; 3.7 s after T3.1, see below; 2 outer and 12–30 inner iterations per step in the first steps), within 2.0e-10 m of MF6 in the last step, percent discrepancy 2.8e-8 %. The cure is the Phase 4 preconditioner (MF6 needs 2 outer
and 7–10 inner iterations per step with ILU0).

**Section 4 thresholds.** Confirmed for `:single` on Tier 0 and the synthetic models:
heads < 1e-3 m (largest measured 4.9e-5 m, toth, whose offsets reach 1010 m: the head
error scales with `eps32·max|h'|`), package flows < 1e-4 × total in (largest 3.4e-6),
percent discrepancy < 0.01 % (largest 1.5e-3 %), and `:single` vs `:double` heads
< 1e-3 m. The `:double` criteria hold with large margins (heads ≤ 4.0e-8 m, flows
≤ 1.0e-9 × total in). No threshold is changed; the measured values leave about a factor
20 on heads and 7 on percent discrepancy for the larger models of T3.4 and T5.3.

## Device execution (T3.1)

**Host synchronisations.** Every reduction (2 per CG iteration, 3 per BiCGSTAB iteration,
1 per outer iteration) launches two kernels, synchronises, and reads 4 values on the
host. Measured on the RX 7800 XT for a 360-row vector: kernels plus synchronisation
30 µs, the 4-value device-to-host `copyto!` (unpinned, staged) another 32 µs. The
reduction results now go to host memory registered with HIP (`host_mapped_zeros`, an
extension hook; the CPU backend aliases the same `Array`; backends without the hook keep
the copy; AMDGPU 2.8, which could not unregister wrapped memory, also copied until T5.0
raised the minimum to 2.11), so the copy is gone and a
reduction costs about 30 µs. The algorithms, the number of synchronisations and the
convergence checks per iteration are unchanged (MF6 semantics), and the results are
bitwise the same.

| `:double` on ROCm | before | after | outer / inner iterations |
| --- | --- | --- | --- |
| coupling_rde (360 cells, 10 steps) | 1.15 s (201 µs per inner it.) | 0.63 s (110 µs) | 103 / 5722 |
| ex-gwf-hwell-a (153164 cells, 60 steps) | 4.9 s (338 µs) | 3.7 s (254 µs) | 120 / 14532 |

`:single` coupling_rde: 0.24 s → 0.13 s. The remaining cost is launch latency (about
22 µs from launch to a completed synchronisation). Fewer synchronisations would need the
Krylov scalars (alpha, beta, omega) on the device, with one host check per iteration;
that changes where those scalars are rounded and is left open (Phase 4).

**Argmax.** `sln_get_dxmax` also returns `lrch`, the node of the largest change, for the
IMS convergence tables: the outer-iteration reduction carries the first index of the
largest magnitude (ties go to the lowest index, as MF6's sequential loop; 0 when every
change is zero), `OuterResult.lrch`. The tables themselves are not written yet.

**Kernel hygiene** (rule 5, test group `kernel_hygiene`, ROCm): 50 kernel
specialisations of the 19 kernels compiled by a `:single` workload; no `double` in the
optimised device IR except in the Float64-accumulating `mapreduce_kernel!` and
`finalize_reduction_kernel!`, and none at all when the backend reports no Float64
(`Ta = Float32`).

**Backends.** ROCm and the CPU backend give bitwise identical heads in both presets on
every Phase 2 parity model (run and assembly parity groups), well within the section 4
tolerances.

## Synthetic coupling models (T3.4)

Parity, device memory per preset and precision, and the `:single` BiCGSTAB + Jacobi
divergence on the synthetic models: docs/dev/scaling.md. The section 4 thresholds hold
unchanged (`:single` tiny 1.7e-4 m, indus 1.0e-4 m; pd <= 2.7e-3 %).

## `:mixed` preset and production default (T4.4)

`:mixed`: state, assembly and Krylov vectors in Float64 (`T = Ts = Float64`), every
preconditioner's data in Float32 (`Tp`: Jacobi `minv`, Chebyshev and multicolour operator
copies, the MC-ILU0 factors, the AMG levels below the finest one, their smoother data and
the dense coarsest inverse). The preconditioner kernels read `Tp` and compute in `Ts`
(`Ts(vals[k]) * x`); the Jacobi product is now formed in `Ts` (`x * Ts(minv[n])`; bitwise
unchanged for `Tp = Ts`). Rules 1–5 are unchanged; `:mixed` needs Float64 on the backend
(`resolve_precision` errors otherwise).

Measured with `benchmark/run.jl` (`benchmark/results/2026-11-08-T4.4.md`; rocm, steady
state + 30 daily steps, tight closures), `:mixed` vs `:double`:

| global5m, rocm | steady (s) | daily (s) | 31 steps (s) | peak GiB | Δh vs `:double` Jacobi (steady) |
| --- | --- | --- | --- | --- | --- |
| `:double` mc_ilu0 | 4.18 | 0.441 | 17.42 | 3.75 | 3.6e-9 m |
| `:mixed` mc_ilu0 | **3.36** | **0.386** | **14.94** | 3.56 | 3.6e-9 m |
| `:single` mc_ilu0 | 1.28 | 0.167 | 6.30 | 2.47 | 2.0e-6 m |
| `:mixed` amg | 4.52 | 0.754 | 27.13 | 4.28 | 3.7e-9 m |
| `:mixed` jacobi | 25.88 | 0.524 | 41.60 | 2.99 | 6.8e-13 m |

- Accuracy: `:mixed` has the outer and inner iteration counts of `:double` (all models and
  preconditioners; one exception, indus Jacobi 14292 vs 14306 inner) and heads at the
  closure level of `:double`, also in the global5m steady state (worst conditioning). The
  run parity tests (group `run`, Tier 0–2 and synthetic models) pass in `:mixed` with the
  `:double` tolerances; e.g. hwell-a (AMG) 9.03e-10 m, toth 5.57e-9 m, the same as
  `:double`.
- Speed: −20 % steady and −12 % daily on global5m with MC-ILU0, −16 % over 31 steps with AMG; Jacobi
  gains little (−2 to −7 %). CPU backend: within ±7 % of `:double`.
- Preconditioners: MC-ILU0 is the fastest over 31 steps on every model, backend and
  precision, and in the daily steps; AMG wins only the steady state of indus and
  continental (CPU continental `:mixed` 3.36 vs 6.76 s). A per-solve switch (AMG for
  steady periods) would gain at most 0.2 s on rocm continental and nothing on global5m,
  at +50 % memory for a second preconditioner: not adopted (on the CPU backend it would
  save 3.4 of 17.2 s on continental; an open option for CPU runs with long steady states).

**Production defaults** (`precision = :auto`, `preconditioner = :auto`, the defaults of
`ModflowGPU.run` and `initialize`):

| Backend class | precision | preconditioner | Why |
| --- | --- | --- | --- |
| with Float64 (CPU, ROCm, CUDA; oneAPI/OpenCL devices with fp64) | `:mixed` | `:mc_ilu0` | `:double` accuracy and parity tolerances; on GPU faster and smaller than `:double` (CPU: within ±7 %) |
| without Float64 (Metal; oneAPI/OpenCL without fp64) | `:single` | `:mc_ilu0` | fastest everywhere; converges on hwell-a in `:single` where Jacobi BiCGSTAB diverges (T4.2) |

`:single` on a Float64 backend is the opt-in fast mode (global5m 2.4× faster than `:mixed`
over 31 steps, heads within 2e-6–2e-4 m of `:double` on the synthetic models, i.e. inside
the section 4 `:single` tolerance of 1e-3 m). `:amg` remains the choice for badly
conditioned steady states where MC-ILU0 needs many iterations (e.g. on the CPU backend).
IMS ILU0 maps to `:mc_ilu0` with a logged message; MILU0 / ILUT / MILUT with a warning
(their relaxation and fill levels are not used).

## Coupling parity on the Indus (T5.3)

Test: `test/coupling_parity.jl` in the patched ModflowCoupling (patch 0002; run with
`Pkg.test(test_args = ["parity"])`, `MODFLOWCOUPLING_BACKEND=rocm` for the GPU). The Indus
model (180 × 204 × 2, `period = "month"` 1979-01 to 1979-03 and `period = "day"`
1979-01-01 to 1979-01-31, from the global steady state, synthetic forcing as in the
ModflowCoupling tests) with both engines; every period compared. Heads: max |Δh| over the
active cells; `baseflow_to_routing` and `capillary_rise`: max |Δ| over the land cells
divided by the domain maximum of the mf6 field in that period.

**Tight closures.** OUTER_DVCLOSE 1e-9, INNER_DVCLOSE 1e-10 and INNER_RCLOSE **1e-8**
m³/d (STRICT), OUTER_MAXIMUM 500, INNER_MAXIMUM 2000, for both engines. MF6 does not
converge on the Indus with INNER_RCLOSE 1e-10 (section 4's value): its residual does not
get below the rounding level of the large RIV and DRN terms; 1e-8 is the tightest power
of ten that converges (1e-2 to 1e-8 give the same MF6 heads to the printed digits). `:single` uses
the Float32 floors (`FLOAT32_CLOSURES`; outer 7e-6 to 9e-6 m from the offsets of up to
79 m, rclose 19 to 42 m³/d).

| GPU engine | period | max \|Δh\| | baseflow | capillary rise | outer / inner it. | criterion (heads; fluxes) |
| --- | --- | --- | --- | --- | --- | --- |
| `:double` | 3 months | 6.9e-11 m | 2.2e-12 | 6.4e-14 | 25 / 87 | 1e-4 m; 1e-6 |
| `:mixed` | 3 months | 6.9e-11 m | 2.2e-12 | 6.4e-14 | 25 / 87 | 1e-4 m; 1e-6 |
| `:single` | 3 months | 4.6e-5 m | 1.8e-6 | 1.8e-7 | 20 / 53 | 1e-3 m; 1e-4 |
| `:double` | 31 days | 3.5e-11 m | 1.5e-12 | 4.1e-13 | 210 / 451 | 1e-4 m; 1e-6 |
| `:mixed` | 31 days | 3.5e-11 m | 1.5e-12 | 4.1e-13 | 210 / 451 | 1e-4 m; 1e-6 |
| `:single` | 31 days | 1.9e-5 m | 3.1e-6 | 2.9e-7 | 158 / 286 | 1e-3 m; 1e-4 |

The CPU backend and rocm (RX 7800 XT) give the same numbers to two digits and the same
iteration counts. Every section 4 coupling criterion passes, `:mixed` against the
`:double` ones, with margins of 1e6 (`:double`, `:mixed`) and 20 to 30 (`:single`).

**Fix found on the way (`:single`).** Before T5.3, `:single` with tight closures did not
converge on the Indus: the outer correction stalled at 1.45e-6 m, below the Float32
OUTER_DVCLOSE floor (7.4e-6 m = `eps32·max|h'|`, offsets up to 62 m), but above the fixed
INNER_DVCLOSE floor of 1e-6 m, so the correction solves stagnated after two iterations
without reporting convergence and the outer iterations ran to OUTER_MAXIMUM (MF6
requires inner convergence too, `sln_has_converged` after `imslinear_ap`). Now, in
Float32, when an outer correction is already within OUTER_DVCLOSE and only the inner test
failed, the next inner solves of the step use INNER_DVCLOSE ≥ OUTER_DVCLOSE
(`outer_iteration!`, src/solver/picard.jl; one extra outer iteration per period). A
general floor `INNER_DVCLOSE ≥ eps32·max|h'|` was tried first and rejected: on ex-gwf-toth
(offsets 1010 m, steady, slow CG) it stops the inner solves early and the head error
rises from 6.6e-5 to 1.4e-3 m. T6.0 merged this rule with its STRICT case into one: the
raise is now bounded by `eps32·max|h'|` instead of going to OUTER_DVCLOSE (see "Float32
INNER_DVCLOSE after a converged correction" in the T6.0 section).

**Production closures** (indus.toml: OUTER_DVCLOSE 5, INNER_DVCLOSE 5, INNER_RCLOSE 10),
GPU engine vs mf6 engine (logged, not tested):

| GPU engine | period | max \|Δh\| | baseflow | capillary rise |
| --- | --- | --- | --- | --- |
| `:double`, `:mixed` | 3 months | 1.9 m | 0.59 | 1.0e-8 |
| `:single` | 3 months | 1.9 m | 0.59 | 2.1e-7 |
| `:double`, `:mixed` | 31 days | 6.0e-7 m | 3.3e-8 | 3.9e-10 |
| `:single` | 31 days | 1.9e-5 m | 2.6e-6 | 2.6e-7 |

Monthly, MF6 stops up to 1.9 m from its tight heads (February), and the baseflow differs by 59 %
of its domain maximum in some cells; the GPU engine stops within 8.2e-6 m (`:mixed`). Daily, both
engines stop after the same first outer iteration (the correction is below 5 m), so they
agree with each other, and both are 0.15 m from their tight heads.

### Closure table

Distance to the engine's own tight heads (max over periods and active cells) and median
wall time of a period (`BMI.update`, including the coupling's host work), after a warm-up
run; OUTER_DVCLOSE = INNER_DVCLOSE = the value in the column head, the other settings of
indus.toml. `MODFLOWCOUPLING_CLOSURE_TABLE=1`, run under the GPU benchmark lock;
2026-11-14, RX 7800 XT, mf6 = libmf6 6.3.0 (Modflow6_jll) on the CPU.

| engine | monthly tight | monthly 5 | monthly 0.5 | monthly 0.01 | daily tight | daily 5 | daily 0.5 | daily 0.01 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mf6 | 0.096 s | 1.9 m, 0.021 s | 3.0e-3 m, 0.050 s | 9.8e-10 m, 0.059 s | 0.059 s | 0.15 m, 0.011 s | 0.012 m, 0.019 s | 1.5e-4 m, 0.027 s |
| gpu `:single` rocm | 0.0061 s | 3.0e-3 m, 0.0036 s | 3.0e-3 m, 0.0041 s | 9.5e-7 m, 0.0046 s | 0.0045 s | 0.15 m, 0.0028 s | 0.012 m, 0.0032 s | 1.5e-4 m, 0.0038 s |
| gpu `:mixed` rocm | 0.0087 s | 8.2e-6 m, 0.0039 s | 5.0e-7 m, 0.0042 s | 4.0e-7 m, 0.0047 s | 0.0060 s | 0.15 m, 0.0028 s | 0.012 m, 0.0032 s | 1.5e-4 m, 0.0039 s |
| gpu `:double` rocm | 0.0079 s | 8.2e-6 m, 0.0037 s | 5.0e-7 m, 0.0042 s | 4.0e-7 m, 0.0045 s | 0.0056 s | 0.15 m, 0.0027 s | 0.012 m, 0.0031 s | 1.5e-4 m, 0.0035 s |
| gpu `:single` CPU | 0.048 s | 3.0e-3 m, 0.018 s | 3.0e-3 m, 0.025 s | 9.5e-7 m, 0.031 s | 0.029 s | 0.15 m, 0.0082 s | 0.012 m, 0.013 s | 1.5e-4 m, 0.018 s |
| gpu `:mixed` CPU | 0.064 s | 8.2e-6 m, 0.018 s | 5.0e-7 m, 0.024 s | 4.0e-7 m, 0.030 s | 0.043 s | 0.15 m, 0.0081 s | 0.012 m, 0.013 s | 1.5e-4 m, 0.019 s |
| gpu `:double` CPU | 0.068 s | 8.2e-6 m, 0.017 s | 5.0e-7 m, 0.025 s | 4.0e-7 m, 0.027 s | 0.040 s | 0.15 m, 0.0074 s | 0.012 m, 0.012 s | 1.5e-4 m, 0.017 s |

Notes. The timings are small (180 × 204 × 2 cells) and on rocm near the launch-latency
floor; the mf6 rows are the same in both runs (within 3 %). Daily, the distance is the
same for every engine: it is set by the outer iteration at which the loop stops, not by
the linear solver. At 0.01 the GPU engine stops 4e-7 m from its tight heads monthly,
MF6 1e-9 m; both are far below any coupling tolerance. `:single` at 5 and
0.5 stops 3e-3 m from its tight heads monthly, where `:mixed` stops 8e-6 m away: the
inner solves of `:single` end at the Float32 floors (INNER_RCLOSE ≥ 19 m³/d), probably
the cause (not investigated further).

### Proposal: production closures of the GPU engine (adopted 2026-11-14, PLAN.md section 8, decision 9; the GPU engine default since T5.4)

**Adopted.** Since T5.4 (ModflowCoupling patch 0004) `outer_dvclose` and `inner_dvclose`
default per engine in the patched `config.jl`: 0.01 m for the GPU engine, 5 m for the mf6
engine (`DEFAULT_DVCLOSE`, `dvclose(settings, :outer)`; a value in the config applies to
both engines), with the note in `examples/indus/indus.toml` that MF6 at 5 stops up to
1.9 m from its converged heads on monthly periods. The cost on the 1-year coupled run is
in the T5.4 section below. The proposal as written for T5.3:

1. **Use `outer_dvclose = inner_dvclose = 0.01` m for the GPU engine** (keep
   INNER_RCLOSE 10, the other settings unchanged). Measured on the Indus it is within
   1.5e-4 m (daily) and 4e-7 m (monthly) of the tight heads, against 0.15 m and 1.9 m at
   5, for +20 to +40 % wall time per period on rocm (daily 3.9 vs 2.8 ms, monthly 4.7 vs
   3.9 ms) and 1.7 to 2.3× the time on the CPU backend. The baseflow and capillary rise
   sent to the land-surface model then no longer depend on where the outer loop happened
   to stop, which matters for parity runs and for comparing engines.
2. Keep `5` as the mf6-engine default (the Python reference), but note in indus.toml
   that it stops up to 1.9 m from the converged heads on monthly periods; for mf6, 0.01
   costs 2.4× (daily) to 2.8× (monthly) the time.
3. Tight closures (1e-9) cost 2.1 to 2.2× the 5 m time on the GPU engine (rocm: 6.0 vs
   2.8 ms per day). At global size the ratio is the one to recheck (T5.4/T5.5a: global5m
   tight daily steps take 0.39 s, `:mixed` MC-ILU0); if 0.01 is within 10 % of 5 there
   as well, a tighter value (1e-3) is an option.

(T5.3 left the ModflowCoupling default at 5 for both engines; T5.4 made the per-engine
default above.)

## mGV and ModflowGPU on one GPU: the 1-year coupled Indus run (T5.4)

mGV `main` (42aebaa) and MODFLOW (ModflowCoupling patch 0004, `examples/mgv_coupling`) in
one process, daily exchange, 1979-01-01 to 1979-12-31 (365 days), Indus 180 × 204 × 2
from `steady_head_mgv_coupled.nc`, mGV's Indus inputs (GFDL-ESM4 1979, routing on,
`external_groundwater_routing = true`). mGV on rocm in every run; the GPU engine on rocm
with the device exchange (`set_value_device!` / `get_value_device!`, feedback applied to
mGV's state in kernels), the mf6 engine (libmf6 6.3.0 on the CPU) with the host exchange.
The device and host exchanges give bitwise equal heads, baseflow and capillary rise
(10 days, `:single` and `:double`). Tight closures as T5.3 (1e-9 / 1e-10 / INNER_RCLOSE
1e-8, STRICT).

**Coupled parity** (closed loop: each engine drives its own mGV), against the mf6 engine
at tight closures, max over the 365 days:

| GPU engine | max \|Δh\| | baseflow | capillary rise | outer / inner it. | T5.3 tolerance (heads; fluxes) |
| --- | --- | --- | --- | --- | --- |
| `:double` | 3.1e-7 m | **2.2e-6** | 1.2e-12 | 2274 / 4781 | 1e-4 m; 1e-6 |
| `:mixed` | 3.1e-7 m | **2.2e-6** | 1.2e-12 | 2274 / 4781 | 1e-4 m; 1e-6 |
| `:single` | 8.4e-6 m | 5.1e-6 | 5.2e-7 | 1545 / 2725 | 1e-3 m; 1e-4 |

The baseflow of `:double`/`:mixed` exceeds 1e-6 on 46 of 365 days (median 9e-12, first
31 days ≤ 7.9e-12 as in T5.3). The worst cell (day 301) differs by 6.2e-5 m³/s of 10.28
m³/s with |Δh| = 2.4e-7 m there: the coupled trajectories drift apart slowly through mGV's
state (channel storage, discharge, river stage). **Open loop** (the GPU engine driven by
the daily recharge and discharge the mf6 engine received in its coupled run, same
365 days; the mf6 engine replayed this way reproduces its run bitwise) the engines agree
to `:double`/`:mixed` 3.7e-10 m, baseflow 1.8e-11, capillary 1.2e-12 and `:single` 8.4e-6 m,
5.1e-6, 6.7e-7: every T5.3 tolerance holds with margins of 2.7e5 / 5.7e4 (`:double`) and
120 / 20 (`:single`). The closed-loop baseflow criterion is not met for `:double`/`:mixed`
because of that drift, not because of an engine difference.

**Closures and timings** (median wall time per coupled day from day 3, synchronised:
total, mGV part (feedback kernels + `BMI.update`), MODFLOW part (exchange + `BMI.update`);
the year total excludes day 1, which compiles; distance = max |Δh| to the same engine's
tight run over the year):

| engine | closure | distance to own tight | vs mf6 tight: \|Δh\|, baseflow | ms/day: total, mGV, MODFLOW | days 2–365 (s) | outer / inner it. |
| --- | --- | --- | --- | --- | --- | --- |
| mf6 | tight | – | – | 55.7, 3.3, 52.0 | 21.9 | – |
| mf6 | 5 (default) | 0.5 m | 0.5 m, 0.45 | 14.6, 3.2, 11.4 | 5.7 | – |
| gpu `:mixed` | tight | – | 3.1e-7 m, 2.2e-6 | 4.66, 1.70, 2.97 | 1.74 | 2274 / 4781 |
| gpu `:mixed` | 0.01 (default) | 3.6e-5 m | 3.6e-5 m, 8.3e-5 | 2.91, 1.70, 1.20 | 1.09 | 814 / 1263 |
| gpu `:mixed` | 5 | 0.5 m | 0.5 m, 0.45 | 2.51, 1.69, 0.82 | 1.29 | 365 / 365 |
| gpu `:single` | tight | – | 8.4e-6 m, 5.1e-6 | 3.55, 1.68, 1.85 | 1.32 | 1545 / 2725 |
| gpu `:single` | 0.01 (default) | 3.6e-5 m | 3.6e-5 m, 8.3e-5 | 2.86, 1.70, 1.15 | 1.08 | 814 / 1263 |
| gpu `:single` | 5 | 0.5 m | 0.5 m, 0.45 | 2.49, 1.70, 0.79 | 0.97 | 365 / 365 |
| gpu `:double` | tight | – | 3.1e-7 m, 2.2e-6 | 4.72, 1.67, 3.05 | 1.75 | 2274 / 4781 |
| gpu `:double` | 0.01 (default) | 3.6e-5 m | 3.6e-5 m, 8.3e-5 | 2.92, 1.68, 1.22 | 1.17 | 814 / 1263 |
| gpu `:double` | 5 | 0.5 m | 0.5 m, 0.45 | 2.52, 1.69, 0.83 | 0.93 | 365 / 365 |

**Cost of 0.01 against 5** (decision 9): the MODFLOW part takes 1.46× (`:mixed`
1.20 vs 0.82 ms, `:single` 1.45×, `:double` 1.47×), the whole coupled day 1.16× (2.91 vs
2.51 ms, mGV unchanged), for heads 3.6e-5 m instead of 0.5 m from the tight ones (2.2 outer
iterations per day instead of 1). Year totals (sums of the per-day times) are within the
run-to-run noise of a 1-second sum (1.09 vs 1.29 s `:mixed`, 1.17 vs 0.93 s `:double`), so
the medians are the numbers to use. At 0.01 every precision gives the same heads to the
printed digits (same iteration counts): the Float32 INNER_RCLOSE floor that made `:single`
stop 3e-3 m from its tight heads at 5 and 0.5 on monthly periods (T5.3) does not show at
0.01 on these daily steps, and the default precision of the coupled run is `:mixed`
(`:auto` on rocm), so it was not investigated further.

**Device memory** (`AMDGPU.used_memory`, the stream-ordered pool): mGV 63.9 MiB, MODFLOW
`:mixed` 22.8 MiB (`:single` 15.7, `:double` 23.7), both 86.7 MiB at start and 88.0 MiB at
the end of the year; after `BMI.finalize` of MODFLOW the pool is back to mGV's level plus
1.3 MiB (the example's own device maps and volume accumulators, still referenced).
`mGV.finalize!` does not free mGV's arrays (mGV closes its writer only).

**Float32 river stages.** In `:single` a RIV stage is stored as an offset from the
reference of its cell (the starting head). On the Indus 294 of 15165 RIV records have
|bottom_bankfull − r| > 1000 m (28 above 2000 m; max 2374 m at cell (136, 150): river
bottom 5689 m, head 3315 m): perched mountain rivers, where the leakage depends only on
stage' − rbot', both rounded to eps32/2 · 2374 m = 1.4e-4 m. Not fixed: a smaller
rounding needs a second per-record reference in the RIV formulation (or references at
the river level, which would move the rounding to the heads of those cells); the effect
is within the `:single` tolerances above.

**Transfers per daily step** (rocprofv3 7.16 HIP trace, `:single`, 3 profiled days after
35): two `hipMemcpyWithStream` host → device for the BMI inputs (`set_value`, 47–57 µs
each), and the third is the device-to-device `hold ← h` copy of `start_timestep!`
(2 µs of host time, no host transfer). With the device exchange the two uploads are
gone. The storage `rho` is copied host → device only when the step length changes
(monthly periods); see the T5.4 benchmark file for its cost at global size.

## Confined lgrv examples (T6.0)

ex-gwf-lgrv-gc (9×61×49, 26901 cells) and ex-gwf-lgrv-gr (25×183×147, 672525 cells):
ICELLTYPE 0, one steady period, RIV, RCHA, K33OVERK; IMS CG, ILU0, `INNER_RCLOSE ...
STRICT`. Both are in the assembly and run parity tests (`parity_examples`, test/input_files.jl;
`MFGPU_TEST_LGRV_GR=0` skips -gr, which adds about 2.5 min to the CPU suite; never in CI, which
has no `reference/`).

**Universal residual and oracle** (MF6 tight heads; CPU and ROCm alike): max |res| / max
Σ|terms| in `:single` (rounding bound) and `:double`; libmf6 first solve, `amat` and `b'`.

| Model | `:single` | `:double` | oracle `:double` amat / b' | oracle `:single` amat / b' |
| --- | --- | --- | --- | --- |
| ex-gwf-lgrv-gc | 1.84e-7 (6.08e-7) | 2.04e-13 | 0 / 1.2e-16 | 6.8e-8 / 5.0e-9 |
| ex-gwf-lgrv-gr | 2.61e-7 (8.26e-7) | 1.34e-12 | 0 / 1.0e-16 | 1.2e-7 / 5.3e-9 |

**Run parity** (max |Δh| vs MF6, tolerance `:double`/`:mixed` max(1e-6, 1e-7 × head
range) = 4.0e-6 m (gc) and 3.6e-6 m (gr), `:single` 1e-3 m; CBC max |Δq| / total in;
pd = |percent discrepancy|; listing 0 in every case; CPU backend times):

| Model, preset (preconditioner) | max \|Δh\| | CBC | pd | outer/inner (MF6 2/1001) | CPU time |
| --- | --- | --- | --- | --- | --- |
| gc `:single` (mc_ilu0) | 2.36e-5 | 7.1e-6 | 5.6e-4 % | 4/743 | 1.1 s |
| gc `:mixed` (mc_ilu0) | 3.06e-7 | 8.5e-11 | 5.9e-10 % | 2/566 | 1.0 s |
| gc `:double` (mc_ilu0) | 3.06e-7 | 8.5e-11 | 6.4e-10 % | 2/566 | 0.5 s |
| gr `:single` (amg) | 6.06e-6 | 2.5e-6 | 5.9e-4 % | 6/151 | 19.6 s |
| gr `:mixed` (mc_ilu0) | 2.32e-6 | 2.0e-10 | 2.6e-8 % | 5/3422 | 64 s |
| gr `:double` (mc_ilu0) | 2.32e-6 | 2.0e-10 | 2.6e-8 % | 5/3421 | 68 s |

ROCm (RX 7800 XT): the same iterations and bitwise the same heads as the CPU backend in
every row (max |Δh| = 0, also the assembled systems); run times gc 0.1 / 0.1 / 0.1 s and
gr 3.2 / 2.8 / 2.7 s (`:single` / `:mixed` / `:double`).

**The `:double` differences are MF6's.** Against the exact solution (a sparse Cholesky
solve of our Float64 system, residual 1e-15), MF6's tight heads are 3.1e-7 m (gc) and
2.3e-6 m (gr) off, ours in `:double` 3.5e-10 m and 3.5e-9 m. MF6 stops when one CG
iteration of the STRICT solve changes the heads by less than 1e-9 m; on gr its first
correction solve hits INNER_MAXIMUM (1000), and the remaining error is about 2300 times
the closure. gr therefore uses 64 % of its `:double` head tolerance; this is the reference,
not the engine.

**Float32 INNER_DVCLOSE after a converged correction** (src/solver/picard.jl
`outer_iteration!`; one rule for T5.3 and T6.0). The first inner correction of a converged
Float32 state is rounding noise of about eps32·max|h'| (the residual of rounded offset
heads), and an inner solve cannot get its per-iteration change below a fixed INNER_DVCLOSE
under that size. Two symptoms: on the Indus (T5.3, offsets up to 62 m) the correction
stalled at 1.45e-6 m and the inner solves ran to INNER_MAXIMUM; on ex-gwf-lgrv-gc
(offsets up to 49 m, `INNER_RCLOSE ... STRICT`, which accepts an inner solve only in its
first iteration, ImsLinearBase.f90 `ims_base_testcnvg`) the correction was 2–3e-6 m and
the run did not converge in 500 outer iterations.
- Trigger (Float32 only): from the second outer iteration of a step, the last correction
  met OUTER_DVCLOSE, so only the inner test kept the step from converging. It stays on for
  the rest of the step.
- Effect: INNER_DVCLOSE = max(INNER_DVCLOSE, eps32·max|h'| of the last outer iteration).
  The raise never goes above that noise level, so a loose OUTER_DVCLOSE (say 1e-2) no
  longer loosens the inner test (T5.3 raised it to OUTER_DVCLOSE; the T5.3 review's point).
- Not from the first outer iteration on: a head-resolution INNER_DVCLOSE in every inner
  solve stops slow CG solves early (ex-gwf-toth, offsets 1010 m: 1.4e-3 m instead of
  6.6e-5 m; found by both cards). Float64 (`:double`, `:mixed`) is unchanged.
- Measured with the merged rule (`:single`): Indus 4.6e-5 m monthly (20/53 iterations) and
  1.9e-5 m daily (158/286), the T5.3 numbers; lgrv-gc 2.36e-5 m in 4/743 iterations;
  ex-gwf-toth 6.63e-5 m, hanic 1.05e-6 m (10/1747), hanir 2.93e-7 m (4/78), the same as
  before T6.0. Unit tests: test/unit/picard_test.jl (the T5.3 case with a loose outer
  closure, and STRICT on lgrv-gc).

**ex-gwf-lgrv-gr in `:single` needs AMG** (until T9.16, which makes the default converge with these
closures: "Solver settings of the examples" below). With the default `:mc_ilu0` the Float32 run does
not converge in 500 outer iterations: the residual of a converged Float32 state (6.7e-8, the
exact heads rounded to Float32) is 4.4 times the STRICT rclose floor eps32·max Σ|terms| =
1.5e-8 (Σ|terms| is small where the offsets are large: 48 m with small flows). An rclose
floor from the head-rounding bound (`bound` of `flux_residual!`, eps32·max bound = 2.1e-7)
makes it converge in 3 outer iterations, but 6.1e-3 m from the exact heads: Float32 CG
with MC-ILU0 converges so slowly on this steady state that it stops on the 1e-6 m
per-iteration change while the error, a smooth mode, is about 5000 times larger, and the
residual cannot see it (7.8e-8 against 6.7e-8 for the rounded exact heads). Neither
INNER_MAXIMUM 10000, nor an INNER_DVCLOSE floor of 1e-7, nor NUMBER_ORTHOGONALIZATIONS 20
(true residual every 20 iterations) gets below 5.8e-3 m. AMG in Float32 reaches 6.7e-6 m
from the exact heads in 5 outer and 133 inner iterations (before the T5.0 merge; 6.06e-6 m
from MF6 in 6/151 now), and `:mixed` (Float64 Krylov, Float32 MC-ILU0) is
fine. That floor was therefore not adopted; the run parity test uses `:amg` for gr in
`:single` (as for ex-gwf-hwell-a), and the section 4 criteria are not met with the default
preconditioner in `:single` on this model. An automatic `:amg` choice for badly
conditioned steady states in `:single` was decided against in T5.5a (section below). The merged
INNER_DVCLOSE rule above does not change this (it does not touch the rclose side; with
`:mc_ilu0` the run still stops at 500 outer iterations).

## Global size: closures, the `:single` spin-up and the rclose floor (T5.5a)

Synthetic `global5m` (6.59 M nodes) through ModflowCoupling's GPU engine, coupled daily
with mGV's real global model for 1979 on rocm (`benchmark/results/2026-11-14-T5.5a.md`):

- **Closures** (decision 9): 5 and 0.01 cost the same here (2 outer / 3 inner iterations
  per day, MODFLOW 91.6 ms per day in `:mixed`); 1e-3 takes 128.8 ms (+41 %) for heads
  1.3e-5 m from those at 0.01. 0.01 stays the default; recheck on the real global model
  (T5.5b).
- **`:single` spin-up preconditioner.** Decision: `:auto` stays MC-ILU0, also for steady
  states in `:single`. On `global5m` the Float32 spin-up with MC-ILU0 takes 16.1 s
  (21 / 325) and ends 1.5e-5 m from `:double`; with AMG 41.5 s (16 / 87) and 9.4e-4 m.
  The lgrv-gr failure (above; converges since T9.16) shows as non-convergence, not as a wrong answer: run such a
  spin-up with `preconditioner = :amg`, or in `:mixed` (`:auto` where Float64 exists).
  On the Indus (real inputs, ModflowCoupling's spin-up settings, CPU backend) the Float32
  steady state stops about 0.03 m from the converged (`:double`, closure 1e-6) heads
  whatever the preconditioner and closure: at 0.01 MC-ILU0 0.072 m (42 / 14867, 22 s),
  AMG 0.032 m (34 / 16605, 46 s); at 1e-6 both 0.032 m (20886 and 31321 inner
  iterations); `:double` at 0.01 is 0.028 m away, `:mixed` at 1e-6 9.3e-10 m. **Spin-ups
  should run in `:mixed`**; `:single` (backends without Float64) gives centimetre heads on
  such steady states, beyond the 1e-3 m `:single` tolerance, and AMG does not change that.
- **Rclose floor.** Not changed: a floor from the head-rounding bound made lgrv-gr
  "converge" 6.1e-3 m from the exact heads (above), turning a visible failure into a
  silent error.

## Real global model against MODFLOW 6 (T5.6)

The real masked global model (60°N mask, 3,675,450 nodes, year-200 heads of T5.5b), 31
daily steps, open loop: mGV's daily discharge, recharge and channel volume recorded once
from the coupled GPU run and replayed to the mf6 engine (libmf6 6.3.0) and the GPU engine
from the same heads, river-loss limit on, tight closures (T5.3: 1e-9 / 1e-10 / INNER_RCLOSE
1e-8 STRICT) in both engines (`benchmark/results/2026-11-15-T5.6.md`). A replayed GPU run
reproduces the coupled run bitwise.

| GPU engine (rocm) | max \|Δh\| | baseflow | capillary rise | T5.3 tolerance |
| --- | --- | --- | --- | --- |
| `:mixed`, `:double` | 4.4e-11 m | 3.6e-12 | 5.3e-12 | 1e-4 m; 1e-6 |
| `:single` | 2.5e-5 m | 1.2e-5 | 3.9e-6 | 1e-3 m; 1e-4 |

Every T5.3 tolerance holds at global size, with margins 2.8e5 or more (`:mixed`,
`:double`) and 8 or more (`:single`). The differences grow over the month (`:mixed`
3.6e-12 m on day 1, 4.4e-11 m on day 31; `:single` 5.0e-6 to 2.5e-5 m). The largest
`:mixed` head differences are in deep water tables (164–508 m) in the Andes, the largest
`:single` ones in the lower Amazon, where the heads lie up to 105 m above the model top
(largest offsets from the per-cell reference). The budgets agree per term to 1e-12
(`:mixed`, `:double`) and 1e-6 (`:single`); MF6 converges in 7 outer / 14–15 inner
iterations per day, the GPU engine in 7 / 15 (`:single` 5 / 9 at its Float32 floors). The
river-loss limit gives the formula's fluxes in both engines (to 3.5e-7 relative) and no
loss above 0.999 of the channel volume, except in `:single` (117 record-days above the
volume in 31 days, 322 m³: the T5.5b review issue). At equal closures 0.01 the engines agree
to 4.4e-11 m, at 5 to 3.5e-7 m (both 0.51 m from the tight heads after 31 days).

## Time series: ex-gwf-fhb and ts_tas (T6.3)

Time-series values are evaluated on the host in Float64 per time step (TimeSeries.f90
`GetValue`, TimeArraySeries.f90 `GetAverageValues` over `[totimc, totimc + delt]`) and
go through the period-data staging pass (multiplier and offsets in Float64, one cast to
`T`), so they add no Float32 error of their own: a CHD head from a series reaches the
device as `T(h − r)`, as a constant head does. ex-gwf-fhb (3×10 cells, 20 steps; CHD
heads and WEL rates from LINEAREND series) replaces the `fhb_const` stand-in of the
tables above (the T2.x rows are kept as measured then); its reference is the
tight-relative MF6 run (the tight run does not converge in MF6). test/models/ts_tas
(5×10 cells, 15 steps; every TS6/TAS6 form, see docs/dev/support_matrix.md) is run with mf6
at test time.

**Universal residual and oracle** (CPU and ROCm bitwise identical): max |res| / max
Σ|terms| over all steps, `:single` (rounding bound) and `:double`; libmf6 first solve
`amat` / `b'`.

| Model | `:single` | `:double` | oracle `:single` amat / b' | oracle `:double` |
| --- | --- | --- | --- | --- |
| ex-gwf-fhb | 6.5e-7 (3.5e-6) | 9.5e-11 | 2.0e-8 / 1.2e-8 | 0 / 0 |
| ts_tas | 6.3e-7 (2.3e-6) | 2.5e-12 | 3.3e-8 / 2.5e-8 | 0 / 0 |

The ex-gwf-fhb `:double` residual (9.5e-11) is MF6's own closure of the tight-relative
run (RELATIVE_RCLOSE 1e-10). Storage residual test (group sto) on ex-gwf-fhb: STO-SS
max |Δq| / max(max |q|, total in) 1.5e-12 (`:single`) and 3.0e-21 (`:double`).

**Run parity** (default preconditioner `:mc_ilu0`; CPU, and ROCm with bitwise identical
heads in every preset). Heads: max |Δh| over all saved steps; CBC: max |Δq| / total in
over all records; listing beyond the printed rounding / total in; pd: max |percent
discrepancy|; outer/inner iterations (MF6 ILU0 in brackets).

| Model | preset | max \|Δh\| (m) | CBC | listing | pd | outer/inner (MF6) |
| --- | --- | --- | --- | --- | --- | --- |
| ex-gwf-fhb | `:single` | 3.9e-6 | 1.4e-6 | 7.4e-7 | 4.0e-4 % | 40/221 (40/300) |
| ex-gwf-fhb | `:mixed` | 4.4e-10 | 2.0e-10 | 0 | 4.5e-8 % | 40/259 |
| ex-gwf-fhb | `:double` | 2.3e-11 | 1.9e-10 | 0 | 5.6e-13 % | 40/220 |
| ts_tas | `:single` | 3.6e-7 | 3.4e-7 | 8.5e-8 | 2.0e-5 % | 38/347 (38/3126) |
| ts_tas | `:mixed` | 6.4e-12 | 1.4e-12 | 0 | 2.3e-10 % | 38/507 |
| ts_tas | `:double` | 3.4e-12 | 1.3e-12 | 0 | 9.1e-14 % | 38/460 |

`:single` vs `:double` final heads: ex-gwf-fhb 3.3e-7 m, ts_tas 3.6e-7 m. The outer
iteration counts equal MF6's in every preset.

## DISV and DISU: the Tier 5 examples and rad_disu_confined (T6.4)

Models: the DISV examples ex-gwf-u1disv (121 cells, BiCGSTAB, STRICT rclose),
ex-gwf-curve-90 (288) and ex-gwf-curvilin (864) (steady state, CHD, COMPLEXITY COMPLEX);
`rad_disu_confined` (ex-gwf-rad-disu with STO ICONVERT 0: DISU with vertices, 550 cells,
24 transient steps with TSMULT 1.62, five wells and no fixed heads; from MF6's
tight-relative reference inputs, mf6 run at test time); and test/models/ts_tas written as
DISV (TS6 and TAS6 on a vertex grid; test/unit/disv_disu_test.jl).

**Connectivity and conductances** against libmf6 6.8.2: IA, JA, JAS, ISYM, IHC and the
user-node IA/JA of the `.grb` files exact; CL1, CL2, HWVA, AREA, TOP, BOT, XC, YC and
CONDSAT bitwise equal on all four examples; ANGLEX within 1 ulp (2.2e-16, libm `atan2`).
Synthetic DISV/DISU grids with K22/ANGLE1–3 (the K ellipse in the connection direction
`anglex`): CONDSAT within 4.1e-16. The DISV and DISU descriptions of DIS grids give the
same connectivity and conductances as DIS, and with the Jacobi preconditioner bitwise the
same heads and budgets in every preset.

**Universal residual and oracle** (CPU and ROCm alike): max |res| / max Σ|terms|,
`:single` (rounding bound) and `:double`; libmf6 first solve, `amat` / `b'`.

| Model | `:single` | `:double` | oracle `:double` | oracle `:single` |
| --- | --- | --- | --- | --- |
| ex-gwf-u1disv | 3.26e-7 (2.34e-6) | 4.32e-13 | 0 / 0 | 2.7e-10 / 0 |
| ex-gwf-curve-90 | 1.08e-6 (8.61e-6) | 1.01e-10 | 0 / 1.1e-16 | 8.6e-8 / 8.1e-9 |
| ex-gwf-curvilin | 2.59e-6 (1.50e-5) | 7.35e-10 | 0 / 1.3e-16 | 8.4e-8 / 7.7e-9 |
| rad_disu_confined | 4.6e-4 (9.8e-2) | 9.06e-10 | 0 / 1.1e-16 | 3.4e-8 / 1.1e-16 |

The `:double` residuals of curvilin and rad_disu_confined (7e-10, 9e-10) are MF6's
closure: its heads are within 1e-9 m per iteration, not exact.

**Run parity** (max |Δh| vs MF6; CBC max |Δq| / total in; pd = |percent discrepancy|;
listing ≤ 1e-7 everywhere; default preconditioner except rad_disu_confined):

| Model, preset | max \|Δh\| | CBC | pd | outer/inner (MF6) |
| --- | --- | --- | --- | --- |
| u1disv `:single` / `:mixed` / `:double` | 1.45e-7 / 1.56e-12 / 1.6e-12 | 1.1e-7 / 5.6e-13 / 5.9e-13 | 4.4e-5 / 5.3e-10 / 5.1e-10 % | 2/14, 2/17, 2/17 (2/16) |
| curve-90 | 4.48e-6 / 3.77e-10 / 3.8e-10 | 2.0e-7 / 1.3e-11 / 1.3e-11 | 2.5e-4 / 4.6e-11 / 1.4e-10 % | 4/37, 2/33, 2/33 (2/18) |
| curvilin | 9.36e-6 / 1.47e-8 / 1.44e-8 | 1.3e-6 / 1.5e-9 / 1.5e-9 | 5.9e-4 / 1.7e-8 / 4.5e-8 % | 3/202, 3/83, 2/80 (2/36) |
| rad_disu_confined (amg) | 1.49e-6 / 6.17e-9 / 6.17e-9 | 1.9e-4 / 9.8e-10 / 9.8e-10 | 9.0e-6 / 1.0e-9 / 4.3e-10 % | 124/28256, 48/316, 48/324 (53/922) |
| ts_tas as DISV | 3.57e-7 / 6.41e-12 / 3.42e-12 | 3.4e-7 / 1.4e-12 / 1.3e-12 | 2.0e-5 / 2.3e-10 / 9.1e-14 % | 38/347, 38/507, 38/460 (38/3126) |

(heads in the model's length unit: rad_disu_confined is in feet.)

**rad_disu_confined needs AMG.** The late steps (Δt up to 3.8 d) of this radial grid
without fixed heads are nearly singular: with the default MC-ILU0 (greedy colouring)
BiCGSTAB, `:double` stalls at corrections of 1e-8–1e-7 ft from step 21 on and does not
converge in 500 outer iterations; AMG converges in 2 outer iterations per step, as MF6
(ILUT, COMPLEXITY COMPLEX) does. The run parity test uses `:amg` for it, like
ex-gwf-hwell-a.

**`:single` budget criterion loosened for rad_disu_confined** (5e-4 × total in instead of
1e-4; replaced in T6.1 by the rounding bound of the cell flows, see below). The conductances next to the wells reach 5.5e7 ft²/d and the offsets 26 ft, so one
Float32 FLOW-JA-FACE value rounds to C·eps32·(|h'n| + |h'm|) = 81 ft³/d, 2e-2 of the total
inflow (4000 ft³/d); measured 1.9e-4, growing with the drawdown (steps 23–24). The heads
are within 1.5e-6 ft of MF6 and the percent discrepancy is 9e-6 %, so this is the
precision of Float32 flows through very large conductances, not of the solution. Use
`:mixed` where such cell-by-cell flows matter.

ROCm (RX 7800 XT): every row above is the same on ROCm, with the same iteration counts and
bitwise the same heads and assembled systems as the CPU backend (max |Δh| = 0).

## Convertible cells, wetting and drying (T6.1)

Models: the Tier 3 examples ex-gwf-twri01 (VARIABLECV DEWATERED, PERCHED, CG, STRICT),
ex-gwf-bcf2ss-p01a (REWET, RIV, CG), ex-gwf-bump-p01b (REWET, 584 of 2601 cells dry),
ex-gwf-nwt-p02b (14 layers, REWET IHDWET 1, transient, 11778 of 22400 cells dry); the Tier 2
examples that need convertible cells, ex-gwf-advtidal (convertible storage, TS6, EVT NSEG
3, 361 steps), ex-gwf-maw-p03a and -p03c (convertible layer 1); ex-gwf-rad-disu (DISU,
convertible storage; replaces nothing: `rad_disu_confined` stays); and the synthetic
models (mf6 run at test time) test/models/wetdry (2×1×12: every layer-1 cell dries in the
steady period, RCH moves to layer 2, cells rewet in period 3; PERCHED, VARIABLECV
DEWATERED, convertible storage), test/models/disu_staggered (DISU, IHC 2, convertible) and
test/models/afr (WEL AUTO_FLOW_REDUCE). References: tight runs, tight-relative for
advtidal, bcf2ss-p01a, maw-p03c and rad-disu (their tight runs do not converge in MF6).

**Universal residual and oracle** (convertible models through `GwfModel`: MF6's heads and
dry cells in, `formulate!`; only steps whose previous step is saved, nwt-p02b saves the
last step of each period: 1 step). `:single` with the rounding bound in parentheses.

| Model | `:single` | `:double` | oracle `:double` amat / b' | oracle `:single` |
| --- | --- | --- | --- | --- |
| ex-gwf-twri01 | 5.8e-8 (3.0e-7) | 8.8e-13 | 0 / 0 | 5.4e-8 / 2e-17 |
| ex-gwf-advtidal (361 steps) | 1.1e-7 (4.4e-7) | 9.3e-13 | 0 / 5e-17 | 1.6e-8 / 4.6e-9 |
| ex-gwf-bcf2ss-p01a | 4.5e-7 (2.8e-6) | 1.8e-12 | 0 / 0 | 0 / 6e-35 |
| ex-gwf-bump-p01b | 3.0e-6 (9.8e-6) | 7.2e-11 | 1.2e-16 / 6e-44 | 1.2e-7 / 3e-36 |
| ex-gwf-nwt-p02b | 1.6e-6 (7.0e-6) | 7.7e-13 | 0 / 7e-42 | 1.2e-8 / 7e-42 |
| ex-gwf-maw-p03a | 6.6e-6 (1.9e-5) | 1.4e-12 | 0 / 1.9e-17 | 0 / 1.7e-10 |
| ex-gwf-maw-p03c | 4.4e-5 (2.2e-4) | **2.9e-8** | 0 / 5.8e-17 | 5.0e-8 / 1e-16 |
| ex-gwf-rad-disu (24 steps) | 4.7e-2 (2.8e-1) | 2.6e-10 | 0 / 9.3e-17 | 3.4e-8 / 1.2e-9 |
| wetdry (11 steps) | 6.9e-7 (2.3e-6) | 3.6e-12 | 0 / 2.3e-17 | 1.1e-8 / 2.6e-9 |
| disu_staggered | 9.4e-6 (7.4e-5) | 2.4e-11 | 0 / 4.1e-17 | 3.1e-8 / 4.1e-17 |

**ex-gwf-maw-p03c `:double`: criterion 1e-7 instead of 1e-8** (`UNIVERSAL_TOL`,
test/parity/assembly_test.jl). Its reference is the tight-relative run (INNER_RCLOSE 1e-10
RELATIVE_RCLOSE; the strict tight run does not converge), whose heads leave 2.9e-8 of the
row magnitudes; the formulation agrees with libmf6's first AMAT and RHS to 0 and 6e-17.
The `:single` residual of rad-disu (4.7e-2) is within its rounding bound: the storage
coefficients Sy·area/Δt of the first steps (Δt = 5.8e-5 d) multiply offsets of up to
26 ft.

**Run parity** (CPU; max |Δh| vs MF6; CBC max |Δq| / total in, `:single` beyond the
rounding bound below; pd = |percent discrepancy|, `:single` beyond the bound in
parentheses when not 0; listing ≤ 6.0e-6 everywhere; outer/inner, MF6 in parentheses).
Dry cells (HDRY) are the same as MF6's in every saved step of every preset.

| Model | max \|Δh\| `:single` / `:mixed` / `:double` | CBC | pd | outer/inner `:single`, `:mixed`, `:double` (MF6) |
| --- | --- | --- | --- | --- |
| twri01 | 1.19e-5 / 1.42e-8 / 1.42e-8 | 2.7e-9 / 8.1e-12 / 8.1e-12 | 4.7e-7 / 3.4e-10 / 3.4e-10 % | 11/554, 13/926, 13/928 (14/927) |
| advtidal | 5.97e-4 / 4.66e-10 / 4.66e-10 | 5.9e-7 / 9.2e-12 / 9.2e-12 | 1.9e-2 (0) / 4.9e-10 / 4.9e-10 % | 878/5063, 1110/8952, 1110/8952 (1103/6294) |
| bcf2ss-p01a | 2.55e-5 / 9.28e-10 / 9.28e-10 | 1.3e-8 / 4.7e-13 / 4.7e-13 | 6.9e-6 / 6.2e-10 / 6.2e-10 % | 26/513, 39/985, 39/981 (39/632) |
| bump-p01b | 5.67e-6 / 1.89e-9 / 1.89e-9 | 1.6e-7 / 6.7e-11 / 6.7e-11 | 7.4e-4 / 5.8e-9 / 5.8e-9 % | 12/517, 19/1112, 19/1112 (19/5379) |
| nwt-p02b | 1.98e-5 / 2.93e-10 / 2.92e-10 | – (no CBC) | 4.0e-4 / 1.3e-10 / 1.3e-10 % | 223/11037, 321/38435, 321/38246 (339/226156) |
| maw-p03a | 3.72e-5 / 2.81e-8 / 2.81e-8 | – (no CBC) | 5.9e-4 / 1.2e-9 / 1.0e-9 % | 4/827, 7/1729, 7/1706 (25/21764) |
| maw-p03c | 7.78e-6 / 1.72e-9 / 1.72e-9 | 7.7e-5 / 1.2e-7 / 9.7e-8 | 0.60 (0) / 8.9e-5 / 8.9e-5 % | 2/103, 2/228, 2/228 (2/77) |
| rad-disu (amg) | 2.96e-6 / 2.51e-10 / 2.51e-10 | 6e-16 / **6.0e-6** / **6.0e-6** | 48.5 (0) / 2.5e-9 / 2.5e-9 % | 69/266, 77/441, 77/441 (80/6631) |
| wetdry | 1.35e-6 / 8.13e-12 / 8.13e-12 | 1.6e-6 / 7.4e-12 / 7.4e-12 | 3.1e-4 / 1.7e-11 / 1.7e-11 % | 40/139, 53/235, 53/235 (54/1137) |
| disu_staggered | 3.36e-8 / 3.2e-12 / 3.2e-12 | 1.6e-13 / 3.5e-11 / 3.5e-11 | 0 / 1.5e-9 / 1.5e-9 % | 5/15, 7/24, 7/23 (7/49) |

(rad-disu and twri01 heads in feet; MF6's maw-p03c percent discrepancy is 8.9e-5 % too.)

**`:single` budgets: a bound from Float32 rounding of the cell flows** (replaces the 5e-4 ×
total in of rad_disu_confined, T6.4, which now passes 1e-4 with 9.6e-13 beyond the bound).
An engine flow is `C·(h'_m − h'_n + Δr)` or `κ·(h'old − h')` (`κ = (Ss·thk + Sy)·area/Δt`)
from Float32 offsets, so it can differ from MF6's by `C·(4·eps32·(|h'_n| + |h'_m| + |Δr|) +
|δh_n| + |δh_m|)`, `δh` the difference of the converged heads (tested separately against
1e-3 m). `_rounding_bounds` (test/run_parity.jl) computes these per FLOW-JA-FACE entry (C
from MF6's flow and head difference, condsat when MF6's heads are equal; the diagonal, the
cell's net flow, gets the sum over its connections plus its storage bound) and per STO-SS /
STO-SY cell; their sum per step bounds the listing terms and the in − out imbalance. The
criteria (1e-4 × total in, 0.01 %) apply to what is beyond the bound, for rad_disu_confined,
ex-gwf-rad-disu, ex-gwf-maw-p03c and ex-gwf-advtidal only (`single_rounding_bound`,
test/parity/run_test.jl); every other model keeps the raw criteria (reviewer, T6.1). The
bound contains the measured head difference, so it checks that the flows agree with the
heads, not the budget itself: the per-step sum allows a percent discrepancy of up to 47 %
(advtidal), 3400 % (maw-p03c) and 6e5 % (rad-disu), i.e. **the `:single` budgets of these
three models are not verified**. This matters where
large coefficients meet small flows: rad-disu (the STO-SY coefficient of the first steps:
one Float32 offset rounding is thousands of ft³/d against 4000 ft³/d in; raw pd 48.5 %),
maw-p03c (total inflow 18 m³/d; raw CBC 1.0e-3, pd 0.60 %), advtidal (raw pd 1.9e-2 %).
Use `:mixed` where such cell-by-cell flows or budgets matter.

**T6.9: the `:single` budgets of these three models verified.** The bound above contains the
head difference, so it does not check the budget. The test "`:single` budgets vs a Float64
evaluation of the `:single` heads" (test/parity/run_test.jl, `_single_budget_replay` in
test/run_parity.jl) runs each model in `:single` with OC saving every step, then replays it
in `:double` through the stepping API with the heads (and saturations, `npf_cf!`) set to the
`:single` heads of each step instead of solved, and compares the two budget files with
`_rounding_bounds` of the `:single` heads against themselves (no head difference: only the
Float32 arithmetic of the flows; T6.9 adds the top and bottom offsets of convertible
storage cells, which `SsTerms`/`SyTerms` round, to the storage bound). CPU:

| Model | CBC beyond the bound / total in | max \|pd\| `:single` / Float64 evaluation | max \|Δ pd\| |
| --- | --- | --- | --- |
| ex-gwf-advtidal (361 steps) | 2.7e-8 (GHB) | 0.0188 % / 0.0188 % | 4.9e-5 % |
| ex-gwf-maw-p03c | 7.5e-9 (CHD) | 0.604 % / 0.604 % | 3.9e-6 % |
| ex-gwf-rad-disu (24 steps) | 0 | 51.0 % / 51.5 % | 0.52 % (bound of the step 3.8e5 %) |

So the `:single` budgets are what the `:single` heads give in Float64: the large percent
discrepancies are those of the Float32 heads (their residual times the large storage
coefficients or conductances), not errors of the flow computation. Criteria: CBC 1e-6 ×
total in beyond the bound, Δ pd below 1e-3 % or the step's bound. The replay also
compares DATA-SPDIS (SAVE_SPECIFIC_DISCHARGE, T6.9): max |Δ| relative to the record's
largest value 2.5e-7 (advtidal) and 2.2e-8 (maw-p03c), criterion 1e-6.

**DATA-SPDIS (T6.9).** The run parity compares the specific discharge (qx, qy, qz) of every
model that saves it, as max |Δ| over the record relative to its largest |q|: criterion
1e-6 in `:double`/`:mixed` and 1e-3 in `:single` (largest elsewhere: ex-gwf-lgrv-lgr child
1.2e-4 in `:single`; advtidal 6.7e-5 `:single`, 2.2e-11 `:double`). Newton models leave out
the cells whose saturated thickness in MF6's heads is below 1e-6 of their thickness
(Newton-dry: MF6's head 1e-15 above the bottom, ours on it) and the cells connected to one
(`_spdis_thin_cells`): their face velocities divide a vanishing flow (MF6 7e-27, ours 0) by
a vanishing upstream saturated area, so MF6's value there is noise (ex-gwf-bump-p01a: 0.99
of the record's largest |q| without the skip; with it 5.1e-10 `:double`, 1.8e-6 `:single`;
bump-p01b/c 1.4e-9 / 1.9e-9 and 4.1e-6 / 9.7e-6). **ex-gwf-maw-p03c: 1e-5 and 0.1** (`spdis_tol`, test/run_parity.jl). CPU:
3.1e-6 `:double`, 3.8e-6 `:mixed`, 4.26e-2 `:single`. The `:double` value is the reference's
(the tight-relative run, heads leave 2.9e-8 of the row magnitudes, see above). The `:single`
value is the qz of the cells next to the former well (large vertical conductance per unit
area, flat heads near 10.0001 m) computed from Float32 heads that differ 7.8e-6 m from
MF6's; the same heads evaluated in Float64 give the `:single` DATA-SPDIS within 2.2e-8
(replay above), so it is the head rounding and not the specific discharge computation.
The observed flows of maw-p03c (OBS6, T6.7: flows next to the former well, heads flat at
10.0001 m, large conductances) differ by up to 2.2e-4 × the total inflow in `:single`
(heads 1.6e-6 m); their parity criterion is 1e-3 × total inflow instead of 1e-4
(`single_obs_tol`, test/run_parity.jl).

**ex-gwf-rad-disu `:double` / `:mixed` budget: criterion 1e-5 instead of 1e-6.** The
largest difference is the STO-SY rate of cell 21 in step 2 (MF6 0.0241 ft³/d, ours 0):
with Δt = 9.4e-5 d the coefficient Sy·area/Δt turns the 2.5e-10 ft head difference to
MF6's tight-relative reference into 6.0e-6 × total in. The heads agree to 2.5e-10 ft.

**Float32 STO-SY.** MF6's `rho2·thk·snold − rho2·thk·snnew` cancels in Float32 when the
saturations are near 1 (rad-disu: rates quantised to 4, 8, 64, 512 ft³/d); the engine uses
the equivalent `rho2·(clamp(hold) − clamp(h))` (docs/dev/mf6_notes.md).

**Float32 rclose floor with convertible cells.** The floor `eps32·max Σ|terms|` was taken
from the first formulation of a step (T2.8). With convertible cells the terms grow as cells
saturate (twri01: the first iteration's floor was below the attainable residual, and the
STRICT inner test then failed in every outer iteration while the heads changed by 5e-6 m,
500 outer iterations); it is now the maximum over the step's iterations for convertible
models (confined models unchanged).

**Float32 rclose floor with XT3D (T6.5).** The same rule (maximum over the step's
iterations) applies to XT3D models, and their per-row scale is Σ|c_t·(h_a − h_b + Δr_t)|
over the flux terms of every face (`_xt3d_flux`), not |q| per face: the XT3D terms of a face
cancel, so |q| understates the rounding of the residual, and a model starting from flat
heads (ex-gwf-whirl) has no flow terms in the first formulation. Without it ex-gwf-whirl did
not converge in `:single`. Only `:single` (the floor factor is 0 otherwise), only XT3D models
(`m.xt3d !== nothing`), only the inner INNER_RCLOSE: OUTER_DVCLOSE is unchanged.

**Confined models unchanged.** ICELLTYPE 0 models keep the constant-`condsat` kernels
(`NpfModel.cv === nothing`): the final heads (bits) and the outer/inner iterations of every
step are identical to main (79b2447) for ex-gwf-hanic, -hanir, -toth, -fhb, -lgrv-gc,
-curve-90, -curvilin, -u1disv, coupling_rde and ts_tas in `:single`, `:mixed` and
`:double`, on the CPU backend and on ROCm (60 runs). Synthetic global5m daily step on
ROCm (benchmark/run.jl, `precond=mc_ilu0 timed=0`): daily step 0.221 → 0.214 s (`:double`), 0.201 → 0.198 s (`:mixed`), 0.091 → 0.084 s (`:single`), the same 8.3/26.1 (5.2/13.0) outer/inner iterations per step and the same peak memory (4.204, 4.007, 2.842 GiB); main and branch measured back to back (benchmark/results/2026-11-16-T6.1.md).

ROCm (RX 7800 XT): every convertible model above passes the same criteria on ROCm, with heads bitwise equal to the CPU backend in all three presets (max |Δh| = 0).

## Solver performance changes (T4.7)

The T4.7 changes (incremental red–black MC-ILU0 setup, contiguous diagonal, CG direction
fused into the SpMV, skipped last MC-ILU0 application, scale-free operator rows for
SCALING_METHOD NONE, single-pass reductions, package records formulated in the row
kernel) compute the same operations in the same order: heads and outer/inner iteration
counts are bitwise those of `main` (24ccc38) in `:single`, `:mixed` and `:double`, on CPU
and rocm (coupling_rde, ts_tas, ex-gwf-u1disv, ex-gwf-curve-90, synthetic tiny/indus; see
benchmark/results/2026-11-16-T4.7.md). The accuracy numbers in this file are unchanged.

## Backtracking (T6.2a)

`sln_backtracking` (src/solver/backtracking.jl): the residual L2 norm is a device reduction
of the flux-form residual with Float64 accumulation; the reduction of the head change acts
on the offset heads. Measured on CPU and ROCm (identical numbers; ROCm vs CPU heads equal):

| Model (IMS) | preset | backtracking (step, outer iteration) | outer/inner, ours (MF6) | max \|Δh\| vs MF6 |
| --- | --- | --- | --- | --- |
| coupling_rde (COMPLEX) | `:double` | (1,2), (1,3), (1,4), flag 1, 1 reduction each, as MF6 | 125/3083 (125/4019) | 7.5e-11 m |
| coupling_rde (COMPLEX) | `:mixed` | same | 125/3069 | 7.5e-11 m |
| coupling_rde (COMPLEX) | `:single` | same | 72/3449 | 5.7e-6 m |
| wetdry (COMPLEX, test only) | `:double` | 18 outer iterations of steps 9 and 10, as MF6 (also flags and counts) | 103 (103) | – |
| wetdry (COMPLEX, test only) | `:single` | the same 18; fewer reductions in the two flag-4 rows (5, 6 vs 8, 9: OUTER_DVCLOSE floored to 1e-6) | 76 (103) | – |

The incoming and outgoing norms of the backtracking rows agree with MF6's listing to its
8 printed digits in `:double` (e.g. coupling_rde step 1: 5440.7412 → 2402.1836). Before
T6.2a (no backtracking; the same input with BACKTRACKING_NUMBER 0, MC-ILU0):
coupling_rde `:double` 125/2948, `:single` 71/2239 — MF6 also needs 125 there; wetdry
with COMPLEX `:double` 83 outer iterations against MF6's 103 (steps 9 and 10: 15 and 16
instead of 22 and 29); now equal per step. On DISV (ex-gwf-curve-90 with ICELLTYPE 1)
and DISU (disu_staggered) the incoming norms of the first outer iterations agree with
MF6's within 1e-6 (`:double`) and 1e-3 (`:single`, norms above 1e-3 of the first; below,
the Float32 rounding of the residual dominates).

Models without backtracking are bitwise unchanged: heads and outer/inner iterations per
step equal `main` for coupling_rde (MC-ILU0 and Jacobi), ts_tas, wetdry, disu_staggered,
afr, ex-gwf-u1disv and ex-gwf-advtidal in `:single`, `:mixed` and `:double`, on CPU and
ROCm (24 of 24 cases each). Cost on global5m: benchmark/results/2026-11-16-T6.2a.md
(ModflowCoupling's COMPLEX IMS: +1 ms per daily step, no reduction ever applied).

## Newton–Raphson: the Tier 4 examples (T6.2)

Models: ex-gwf-bcf2ss-p02a, ex-gwf-bump-p01a and -p01c, ex-gwf-nwt-p02a, ex-gwf-nwt-p03a and
-p03b, ex-gwf-zaidel, `capture_saved` (ex-gwf-capture with an OC that saves heads; the
reference run saves none) and the synthetic test/models/newton (convertible storage, WEL
AUTO_FLOW_REDUCE, DRN AUXDEPTHNAME, RCH, CHD; mf6 run at test time). Parity table
(docs/src/assets/parity.toml, commit e719f66, MC-ILU0 BiCGSTAB in every preset): max
|Δh| against MF6 (m, ft for bcf2ss and nwt-p02a; cells whose MF6 head is below the bottom
are dry and left out, see below), the budget difference (the larger of CBC and listing,
× total in), and outer iterations ours/MF6. CPU and ROCm give the same numbers (ROCm vs
CPU heads: 0 in every preset).

| Model | `:double` \|Δh\| / budget / outer | `:mixed` \|Δh\| / budget | `:single` \|Δh\| / budget / outer |
| --- | --- | --- | --- |
| ex-gwf-bcf2ss-p02a | 7.5e-11 / 3.3e-13 / 14 (17) | 7.5e-11 / 3.3e-13 | 1.3e-5 / 6.5e-8 / 13 |
| ex-gwf-bump-p01a | 8.4e-8 / 9.5e-12 / 22 (23) | 8.4e-8 / 9.5e-12 | 1.1e-6 / 3.5e-7 / 17 |
| ex-gwf-bump-p01c | 2.6e-9 / 4.5e-11 / 8 (10) | 2.6e-9 / 4.4e-11 | 1.5e-5 / 8.7e-6 / 7 |
| ex-gwf-nwt-p02a (1 + 11 steps) | 3.5e-10 / 0 / 456 (464) | 3.8e-10 / 0 | 1.7e-4 / 4.6e-5 / 282 |
| ex-gwf-nwt-p03a | 1.2e-9 / 1.1e-16 / 9 (10) | 1.1e-9 / 1.1e-16 | 2.6e-5 / 3.4e-7 / 8 |
| ex-gwf-nwt-p03b | 1.8e-8 / 0 / 96 (159) | 1.7e-8 / 0 | does not converge |
| ex-gwf-zaidel | 6.8e-8 / 0 / 27 (21) | 7.3e-8 / 0 | 1.6e-4 / 0 (rounding bound) / 21 |
| capture_saved | 4.2e-7 / 2.5e-9 / 6 (8) | 4.2e-7 / 2.5e-9 | 3.8e-6 / 1.1e-6 / 7 |
| newton (test model) | 3.1e-12 / 7.7e-12 / 91 (100) | 3.1e-12 / 7.7e-12 | 9.4e-6 / 1.8e-6 / 60 |

Criteria as for the other run parity tests (`:double`/`:mixed` 1e-6 m and 1e-6 × total
in, `:single` 1e-3 m and 1e-4 × total in); budget 0 means MF6 writes no budget file and
the listing tables agree within their printed digits.

**Dry cells.** With Newton–Raphson a cell whose head is below its bottom keeps that head
(no HDRY) and has no outflow; any head between the bottom and the highest wet neighbour
solves its row, so MF6 and ModflowGPU stop at different such heads (e.g. 1e-8 m and 1e-6 m
below the bottom). The parity test checks that a cell below its bottom in MF6 is below its
bottom in ours, and leaves its head out of |Δh| (also out of the ROCm vs CPU and `:single`
vs `:double` comparisons).

**ex-gwf-nwt-p03b `:single`** (until T9.18; now with some settings, see the last section)**.** The Newton iterations do not converge in Float32 (500
outer iterations, with MC-ILU0 and with AMG). MF6's own path is erratic (inner solves at
INNER_MAXIMUM in outer iterations 1–3, head changes up to 1420 m, 159 outer iterations in
`:double`); in Float32 the unconverged inner solves end far off and the iterations wander
between states with changes of 10–1000 m. With recharge 1000 times that of p03a, MF6's
solution is a water table just above the bottom: median saturated thickness 0.55 mm, 4077
of 6400 cells below 1 cm and 127 within the quadratic smoothing interval (1e-6 of the
150–165 m cell thickness, 1.6e-4 m). The head offsets are about −20 m there (STRT is 20 m
above the bottom), whose Float32 spacing is 1.9e-6 m: the saturated thicknesses, hence the
transmissivities, carry 2–3 significant digits, the smoothing interval is about 80 rounding
units and the OUTER_DVCLOSE floor (`eps(Float32)·max|h'|`, 2.4e-6 m) about one (review of
T6.2). The Float32 formulation itself is consistent: started from MF6's heads (STRT = the
MF6 solution, so the offsets are near 0), `:single` converges in 2 outer iterations to
6.4e-6 m of MF6. The run parity test and the parity table run `:mixed` and `:double` only.
`FLOAT32_CLOSURES.dvclose_head_cap` (1 cm) keeps a diverging Float32 iteration (heads of
1.6e27 m) from raising OUTER_DVCLOSE with its head resolution and ending the step as
converged.

**ex-gwf-zaidel `:single` budget.** K = 1e-4 m/d, head differences of 6 cm per cell next
to heads of 13 m: the raw percent discrepancy is 1.3e-2 % and the raw flow differences
exceed 1e-4 × total in; the criterion applies to the part beyond the Float32 rounding of
the cell flows (`single_rounding_bound`, as for rad-disu, maw-p03c and advtidal; MF6
writes no budget file, so the bound takes C = condsat).

**BiCGSTAB restart (Newton only).** In Newton–Raphson solves, when `rho = dhat·r`
vanishes at the rounding level of the vectors (`|rho| <= eps(Ts)·|dhat|·|r|`), BiCGSTAB
restarts with `dhat = r` (MF6 has no restart). It was added for the first outer iteration
of the zaidel steady state with the red–black ILU0 (`rho` at 3.7e-31·|dhat|·|r| in
`:double`, exactly 0 in `:single`; after that the next step length is noise and the solve
diverges). In Float32, `rho` of the Newton systems also falls to 1e-7 of |dhat|·|r| in
long solves: with these restarts ex-gwf-nwt-p02a `:single` converges (282 outer
iterations; 14 restarts in 282 solves, at most 2 per solve), without them step 1 of period
4 does not (500 outer iterations). nwt-p03b `:double` restarts 3 times (ratios
3.6e-18–2.1e-16). The check uses the `rho` BiCGSTAB already reduces (no extra reduction).

Other systems do not restart, as in MF6 and `main`. Two variants that also restarted them
were tried and dropped: with `eps(Ts)`, coupling_rde with Chebyshev in `:single` restarted
about 10 times per solve (ratios 8e-11–1.2e-7) and step 1 no longer converged in 25 outer
iterations (nor with at most one restart per solve), and rad-disu `:single` changed (110 →
109 outer iterations); with the rounding level of the dot product (`eps(Float64)`, true
breakdowns only: hanic 1.4e-22 `:single` / 5.8e-17 `:double`, hanir 0 / 9.9e-17,
curve-90 `:single` 0), hanic and hanir needed fewer iterations (`:double` 4/270 → 3/100
and 5/368 → 3/94) but one restart at `rho = 0` in rad_disu_confined `:single` (AMG,
nearly singular, most inner solves unconverged) took it from 180 to 341 outer iterations.

**Non-Newton models.** The Newton terms, PTC, NEWTON UNDER_RELAXATION and the BiCGSTAB
restart apply only with NEWTON. Heads (sha256 of the head file), budget files and
outer/inner iterations equal `main` (d0ba506) for coupling_rde, wetdry, disu_staggered,
ex-gwf-u1disv (DISV), ex-gwf-rad-disu (DISU), ex-gwf-twri01, ex-gwf-hanic, ex-gwf-hanir and
ex-gwf-curve-90 in `:single`, `:mixed` and `:double` with the default preconditioner
(MC-ILU0), on CPU and ROCm (ROCm equal to CPU), and every non-Newton row of the parity
table equals the previous table (cf78ba7) or, where T6.2a changed it, a run of
docs/parity/collect.jl on `main`. Cost on global5m: none
(benchmark/results/2026-11-18-T6.2.md).

## Several models and GWF-GWF exchanges: the Tier 7 examples (T6.6)

The models of a solution run as one merged model (src/gwf/exchange.jl), so the precision
rules apply unchanged: each model keeps its own reference heads, and an exchange
connection between two models is a connection of the merged CSR with `Δr = r_m − r_n`
across the models. Run parity against the tight reference runs (CPU, default
preconditioner MC-ILU0; the solution is coloured red–black per model where the exchange
connections allow, else greedily):

| Example | Models, cells | `:double` max \|Δh\| | `:single` max \|Δh\| | `:single` CBC / total in | outer/inner `:double` (MF6) |
| :-- | :-- | --: | --: | --: | :-- |
| ex-gwf-u1gwfgwf-s1 | 2, 121 | 1.6e-12 | 1.5e-7 | 1.7e-7 | 2/17 (2/16) |
| ex-gwf-u1gwfgwf-s2 (XT3D in the models) | 2, 121 | 2.2e-13 | 5.7e-8 | 2.3e-7 | 2/13 (2/12) |
| ex-gwf-u1gwfgwf-s3 (XT3D models and exchange) | 2, 121 | 1.7e-13 | 1.9e-7 | 2.3e-7 | 2/13 (2/11) |
| ex-gwf-u1gwfgwf-s4 (XT3D on the exchange) | 2, 121 | 2.3e-13 | 1.9e-7 | 2.3e-7 | 2/13 (2/14) |
| ex-gwf-lgrv-lgr | 2, 195381 | 3.4e-7 | 3.7e-5 | 7.3e-6 | 2/999 (2/1001) |
| ex-gwf-spbc (periodic) | 1, 19000 | 1.0e-7 | 2.4e-7 | 9.9e-8 | 2/115 (2/1001) |

`:mixed` equals `:double` to the digits shown. ex-gwf-lgrv-lgr and ex-gwf-spbc in `:double`
end 3.4e-7 and 1.0e-7 m from MF6's tight run, within 1e-6 m: these are the accuracy of
the reference runs' linear solves (MF6 needs 1001 inner iterations, INNER_MAXIMUM, in
both); the universal residual of MF6's heads in our merged model is 1.1e-12 and 1.8e-10 of
the largest row. T6.6 review, mf6 rerun in scratch copies of the tight runs: with
INNER_MAXIMUM 20000, lgrv-lgr's first solve takes 1947 inner iterations and MF6 moves
2.5e-7 m; with INNER_DVCLOSE 1e-13, INNER_RCLOSE 1e-12 (and ModflowGPU with the same
closures) MF6 and ModflowGPU agree to 2.2e-8 m (lgrv-lgr) and 3.1e-9 m (spbc), while MF6
moves 3.4e-7 and 1.0e-7 m from the tight run. On spbc the inner cap alone matters little
(6.7e-9 m with 1063 inner iterations): MF6's CG/ILU0 solve stops early on this
near-singular periodic system at the tight closures. Default parity tolerances, not loosened. ex-gwf-lgrv-lgr `:single` takes 5 outer iterations (1720 inner) for
3.7e-5 m (K = 1e-6 m/s next to 300 m heads, as ex-gwf-lgrv-gc). Its flows with MF6's heads
differ from MF6's by up to 2.6e-4 of the largest flow in `:single`, all within the Float32
rounding of the flows' terms (the exchange test compares beyond that bound).

## Multi-model solutions with convertible cells and Newton; several solutions (T6.15)

The merged model of a solution now carries convertible cells, REWET and NEWTON with the same
formulation rules as a single model: each model keeps its reference heads (clamped into the
cells for convertible ones), the exchange connections are connections of the merged CSR with
`Δr` across the models, and the exchange rewetting writes offsets in the rewetted cell's
frame (`xdr`). Run parity against mf6 6.8.2 (test/models/multimodel, run at test time; CPU,
MC-ILU0):

| Case | `:double` max \|Δh\| | `:single` max \|Δh\| | `:single` CBC / total in | outer `:double` |
| :-- | --: | --: | --: | :-- |
| ifmod_newton (exchange without NEWTON) | 3.8e-9 | 9.5e-5 | 1.1e-4 | 37 (MF6 36) |
| par_newton (exchange with NEWTON) | 2.0e-8 | 1.2e-4 | 1.1e-4 | 34 (MF6 36) |
| ifmod_rewet | 5.9e-9 | 1.3e-5 | 8.2e-5 | 23 (MF6 25) |
| ifmod_rewet_h | 9.1e-9 | 1.1e-5 | 1.0e-4 | 25 (MF6 26) |
| rewet_exchange | 7.6e-10 | 6.9e-7 | 1.2e-6 | 13 (MF6 13) |
| ifmod_mult_exg | 1.3e-11 | 3.6e-6 | 2.0e-7 | 2 (MF6 2) |
| disu_noverts (4 cases), disu_xt3d_all | 2.7e-15 | 4.8e-7 | 4.6e-7 | 2 (MF6 2) |
| two_solutions | 1.5e-10 | 1.4e-5 | 1.1e-5 | 41 over both solutions |
| two_solutions_mxiter | 9.7e-10 | 9.6e-6 | 1.3e-5 | 26 over both solutions |

`:mixed` equals `:double` to the digits shown. The `:single` budgets of ifmod_newton and
par_newton exceed 1e-4 × total in (1.1e-4): their Float32 heads are 1e-4 m from MF6's and
the conductances are 1e4 m²/d (K 10 m/d, 100 m layers, 5000 m wide cells). The reference
model of these simulations alone, in a simulation of its own, gives the same (1.08e-4), so
this is the Float32 accuracy of this Newton model, not of the exchange; the test uses 2e-4
for these two. The `:single` Newton runs need many inner iterations (2345 for
ifmod_newton against 1450 in `:double`): Float32 BiCGSTAB on the Newton matrices of the
nearly dry start.

## Transport: closures, criteria and the flow in memory (T9.3)

**Formulation.** Residual and budgets as in PLAN.md section 3.8 (`transport_formulate_kernel!`):
`Σ q·w_m·(c_m − c_n) + c_n·Σ q` with `Σ q` by compensated summation, storage
`−V_new/Δt·(c − c_old) + (strgss + strgsy)·c_old`. MF6's concentrations and flows of every step in
our equations (`test/parity/transport_test.jl`) leave, relative to the largest sum of the
magnitudes of the terms of a cell, 2.2e-16 in `:double` and 3.7e-8 in `:single` (limits 1e-8 and
`8·eps32` = 9.5e-7), with the flow imbalance and storage of a convertible flow model included.

**Closures.** Concentrations have no natural size, so the fixed floors of the heads (1e-6 m) do
not apply. With `eps` that of the state `T`, for every preset:

| Closure | Floor | Why |
| --- | --- | --- |
| OUTER_DVCLOSE | `eps·max\|c\|` over the cells that are not dry, every outer iteration, no cap | the resolution of the concentrations |
| INNER_DVCLOSE | `eps·max(max\|c\|, max\|res/a_nn\|)`, every outer iteration | the first correction of a step can be larger than `c` (a source reaching clean water) and is not resolved below its own rounding |
| INNER_RCLOSE | `:single`: per row `max(0.1·eps32·Σ\|terms\|, \|a_nn\|·floor of INNER_DVCLOSE)` (T9.17); Float64: `eps·max_n Σ\|terms\|` | rounding of the residual |

In Float64 they only act where concentrations grow without bound: CENTRAL on the Voronoi grid
reaches 3e7, and 1e-9 is then below the rounding, so the outer loop never ended.

**Measured against mf6 6.8.2** (all cases of `test/transport_runs.jl`; ROCm and CPU give bitwise
equal results). Largest relative difference, concentration / budgets:

| Cases | Flow | `:double`, `:mixed` | `:single` |
| --- | --- | --- | --- |
| adv01–04 (8 runs) | FMI6 | 3.1e-10 / 2.9e-11 | 2.4e-6 / 2.6e-6 |
| | memory | 2.1e-9 / 4.0e-11 | 8.1e-4 / 1.0e-4 |
| disu01 | FMI6 | 3.2e-11 | 2.1e-7 |
| | memory | 7.8e-10 | 1.2e-6 |
| mt3dms-p01a | FMI6 | 8.8e-15 / 8.2e-16 | 7.0e-7 / 4.4e-7 |
| | memory | 9.4e-14 / 4.8e-14 | 6.7e-6 / 4.6e-6 |
| adv-schemes, upstream (9) | FMI6 | 1.7e-10 / 1.6e-10 | 3.5e-6 / 7.3e-6 |
| adv-schemes, central (9) | FMI6 | 6.2e-8 / 2.1e-8 | 1.0e-5 / 9.1e-7 |
| tsp_adv_ats, _dtadj (3) | FMI6 | 3.8e-12 / 4e-15 | 7.6e-7 / 9.5e-7 |
| | memory | 4.6e-12 / 5e-15 | 4.4e-6 / 1.4e-6 |
| core model (STO, CNC, SSM, 3 layers) | memory | 1.0e-10 / 2.8e-10 | 5.7e-7 / 4.0e-6 |
| wetdry (cells dry and rewet), both schemes | memory | 9.7e-11 / 8.3e-12 | 2.6e-5 / 2.6e-4 |
| ats02 with retries | memory | 2.3e-10 / 5.2e-9 | 6.1e-8 / 1.4e-6 |

**Exception: adv02b in `:single` with the flow in memory, 2e-3 (1e-3 until T9.18) instead of 1e-4** for
concentrations and budgets; the 12 other cases with the flow in memory stay below 2.2e-5. adv02b
(CENTRAL, pure advection, heads falling over 98 m) gives 8.1e-4 with our Float32 flow model and
3.0e-7 with mf6's flows in Float32. The heads are offsets of up to 98 m, so each flow is rounded
separately by up to `eps32·C·|h'|`, and a cell ends up with an imbalance of 2.3e-5 of the flow through
it. The equation keeps the term `c·Σq`, as MF6's does, and pure advection sums it over the 100 cells of
the path. `:mixed` does not have it. T9.18: 1.6e-3 with the direct solve of the flow, as with `:amg` and `:jacobi` before: the heads are
closer to mf6 (2.5e-6 instead of 5.1e-6 m), but their rounding falls differently.
Taking `Σq` from the sources and storage of the cell instead is what FLOW_IMBALANCE_CORRECTION does.
Measured on adv02b: concentrations 5.7e-6, but a FLOW-CORRECTION term of 5.1e-4 of the total inflow,
which without the option would be missing from the mass balance. It is also not MF6's equation where
the flow model leaves a real imbalance (loose closures), which Float32 flows do not tell from rounding.
So it is not done by default; a user can set the option.

**Dispersion (T9.5).** Largest relative difference with mf6, concentration / budgets (`:mixed` as `:double`; CPU and ROCm the same):

| Cases | Flow | `:double`, `:mixed` | `:single` |
| --- | --- | --- | --- |
| dsp01a, dsp02b, dsp03a, dsp04a, dsp05a | FMI6 | 4.1e-10 / 1.8e-9 | 2.1e-6 / 8.0e-6 |
| dsp01a, dsp02b, dsp03a, dsp04a | memory | 4.1e-10 / 1.8e-9 | 2.1e-6 / 7.3e-6 |
| mt3dms-p01b, p03 | FMI6 | 3.6e-13 / 4.1e-13 | 1.7e-7 / 1.2e-6 |
| | memory | 1.1e-12 / 4.3e-13 | 2.1e-6 / 1.4e-6 |
| mt3dms-p02c, 500 of 1500 steps | FMI6 | 4.5e-9 / 4.2e-7 | 6.3e-7 / 2.0e-6 |
| keating, all 3000 steps | FMI6 | 7.2e-9 / 0 | 1.9e-7 / 0 |
| random models (12 seeds; DIS, DISV, DISU; confined and convertible) | FMI6 | 8.6e-13 / 6.4e-13 | 1.9e-7 / 1.6e-6 |

- p02c: over all 1500 steps the difference is 8.2e-6 in `:double`. That is the reference run: mf6 with closures of 1e-12 differs from it by the same
  8.2e-6 (step 990: the largest concentration is 4e-7, and the reference is off by 4e-7).
- **The row tolerance of T9.17 with dispersion.** Random models (15, dispersion as is and × 100) with all concentrations and the
  closures multiplied by 1e-6, 1e-3, 1, 1e3 and 1e6: `:single` stays within 1.0e-7 to 6.4e-7 of mf6 and takes the same inner iterations within
  0.5 %. The tolerance scales with the unit, as it should.
- **Smooth errors.** The tolerance `|a_nn|·eps32·max|c|` is a residual that a smooth error over N cells of a diffusive steady state
  reaches with an error of about `eps32·N²·max|c|` times a factor below one. A column with fixed concentrations at both ends, steady after 10 steps, `:single` −
  `:double`: 9e-6 (100 cells), 5e-5 (300), 7e-4 (CG) to 9e-4 (BiCGSTAB) (1000), the same for concentrations × 1e-3 and × 1e3, and with STRICT or
  RELATIVE_RCLOSE. AMG gives 6e-6 at 300 cells with slow flow (3e-5 with the default). Not changed: it would change every transport result in `:single`.
  T9.18: a row is solved directly now, with 3.0e-8 for 100, 300 and 1000 cells (as with `:amg`; MC-ILU0 7.5e-6, 6.8e-5 and 6.0e-4 in the same models).
- **Cost** (ROCm, 1.2 million cells, DIS, `:single` / `:mixed`): coefficients 0.67 / 1.49 ms (the ellipse 0.21 / 0.56 of that) and the specific
  discharge 0.62 / 1.34 ms per step with changing flow. Steady flow from files: a transport step takes 7.2 / 10.5 ms with DSP6 and 5.6 / 8.4 ms without
  (3 to 4 inner iterations against 3); the coefficients are computed once.

**Dry cells of a NEWTON flow model in memory (T9.19).** For transport, the flow below a completely dry cell is 0 when no water enters that cell
or the dry cells above it (`dry_cell_flows!` in src/flow_field.jl): a deliberate deviation from mf6; the owner chose "whatever matches MF6
the best". Dry: the saturation and both storage rates of the step are 0 (V_new and V_old of `mst_fc_sto`).

- The flow is 0 by the water balance of the dry cells; what is computed is rounding and what the solver leaves. There is no tolerance: any
  flow into the dry cells other than 0 keeps the flows below. The flow between dry cells side by side is exactly 0 (upstream saturation 0).
- Package flows are taken from the records: the diagonal of FLOW-JA-FACE loses a small recharge by rounding, in `:single` above all.
- A dry cell with several cells below (DISU): water can really go up through it from one and down to another (0.3 m³/d in the test), so its flows are kept, with their rounding.
- History: a limit of 1e-9, one relative to the largest flow, and one from the flow imbalances with a tolerance for the heads ("limits") each took real recharge out.

625 random models that dry and rewet (`test/dispersion_models.jl` with NEWTON, and cross sections on DIS, DISV and DISU with 2 to 12 layers, several cells above and below, IDOMAIN 0 and -1,
RCH, WEL, GHB, RIV, DRN, EVT, HFB; recharge × 1 to 1e-12; closures from 1e-10 to IMS6's defaults and DVCLOSE 0.1; with and without FLOW_IMBALANCE_CORRECTION).
Within 1e-6 (relative; `:single` 1e-4) of mf6 as it is / of mf6 with its own flows after the same rule, through FMI6:

| Rule | `:double` | `:mixed` | `:single` | Real flows set to 0, `:double` | `:single` | ConvergenceErrors, `:single` |
| --- | --- | --- | --- | --- | --- | --- |
| none | 2 / 4 | 2 / 4 | 3 / 5 | 0 | 0 | 221 |
| limits from the imbalances and heads | 21 / 131 | 21 / 131 | 17 / 59 | 1,294 of 43,339 | 6,522 of 37,708 | 121 |
| **no water enters** | **24 / 149** | **24 / 149** | **17 / 58** | **0** of 43,435 | **0** of 35,057 | **216** |

- Real flows and rounding are told apart by a separate version of the rule on the host; of 13,032 rounding flows none is left (`:double`; none in `:single`), but for dry cells with several cells below.
- mf6 with and without the rule are within 1e-6 of each other in 84 of 625.
- The ConvergenceErrors that remain in `:single` with UPSTREAM are nearly all with recharge × 1e-9 and 1e-12 (94 of 174 models; 4 of 160 with more). That recharge is below the rounding of Float32
  heads, so the flows through the dry cells are noise of both signs. The limits removed them with the recharge (12 of 174). With CENTRAL: 118 of 291.
- One model leaves the 1e-6 of mf6 (`:double`, `:mixed`) that the limits gave: DISU, rounding below dry cells with two cells below. None leaves it against no rule.
- Balance of the transport model (models that do not blow up, `:double`, against no rule; largest percent discrepancy over 20 % better / worse): 2 / 0 of 435 with FLOW_IMBALANCE_CORRECTION, 10 / 1 of 145 without; `:single` 3 / 2 of 305 and 9 / 0 of 64.
- keating with the flow in memory, 150 steps, 20,424 of 32,000 cells dry, largest relative difference with mf6 in all cells: 1.3e-8 (`:double`, `:mixed`) and 2.5e-3 (`:single`), without the rule 1.0; in wet cells 1.1e-8 and 1.8e-5.
- Cost on ROCm, 1.2 million cells in 30 layers, half of them dry: 1.1 ms (`:single`) and 1.8 ms (`:double`) per flow step; NEWTON only. In memory a copy of the flows, four integers per cell and one per connection.

**Unstable cases.** CENTRAL on the Voronoi grid amplifies any difference by about 45 per 20 steps,
in mf6 too: ours − mf6 is 1.8e-10 at step 20 and 4e-5 at step 100. The growing mode sits in clean water
(cell 2594 of sin2). mf6's solver leaves about 1e-20 there and ours the closure, 1e-10, so the same growth
shows in mf6 about 100 steps later (3e2 at 255 s, 6e6 at 300 s). The end of the run says nothing about
the equations, so these three run for 40 of the 300 s (38 steps), against mf6 run at test time;
that also covers the square wave, which has no reference run. Over all 300 s mf6's concentrations
satisfy our equations (the residual test).

**Time steps.** ATS_PERCEL follows the flows: in `:single` the step lengths differ from mf6's by up
to 3e-6 relative, so the times in the files are compared to 1e-5 there.

**Iterations** (`:double`, totals over the run, outer / inner; mf6 with its ILU0, ours with multicolour
ILU0, both BiCGSTAB): p01a 200/622 (mf6 200/300), adv01a 400/1012 (400/600), adv04a 400/731 (400/1821),
structured sin2 central 375/1224 (375/13210), structured step central 362/1201 (363/19887), triangle square
upstream 672/1970 (672/23340), triangle square central 724/1991 (724/26429), Voronoi sin2 upstream 620/1556
(620/3560). In 1-D mf6's natural ordering is nearly exact (1.5 inner iterations per outer) and the
colouring needs 2.5 to 3. mf6's large counts on the 2-D grids were not investigated; the absolute guards of its
stagnation tests at these closures (differences.md) are a likely cause.

**Rewetting chains** (`set_active_status!`, T9.2: one pass per link of a chain of cells that rewet
in one step, each from its lower-numbered neighbour). 2 M cells (2×1000×1000) on ROCm, `:double` /
`:single`: 0.16 / 0.11 ms without rewetting; 2.3 / 1.9 ms with 30 % of the cells rewetting at random;
20 / 17 ms when every cell rewets with flows in random directions; 197 / 150 ms for chains of 1000 cells and 413 / 315 ms for 2000
links, the worst case of this grid. About 0.2 ms per pass, once per time step with rewetting: no other
algorithm is needed.

## Solver settings of the examples (T9.16)

The parity tests run tight closures. A user first meets a model with its own settings: the `run` models
(`reference/runs/<name>/raw`, `test/models`) and the transport cases (with the IMS files of the example or autotest),
default preconditioner, CPU backend, mf6 6.8.2 on the same input. 87 cases, each in `:single` and `:mixed`; mf6
converges in all of them. Outer / inner iterations over the run:

| Case | mf6 | `:single` before | `:single` now | `:mixed` | `:double` | With `:amg`, `:single` / `:mixed` |
| --- | --- | --- | --- | --- | --- | --- |
| ex-gwf-fhb | 40/292 | **2 of 20 steps fail** | 47/249 | 40/243 | 40/240 | 48/126 (before), 40/131 |
| ex-gwf-nwt-p02a | 316/2761 | **1 of 30 fails** | 308/10365 | 344/9964 | 492/13678 | – |
| ex-gwf-lgrv-gr | 16/1500 | **fails** (50/5000) | **fails** | **fails** | **fails** | 6/151, 2/41 |
| ex-gwf-nwt-p03b | 88/6187 | **fails** | **fails** | 149/14008 | 96/10440 | – |
| rad_disu_confined | 48/189 | **5 of 24 fail** | **5 of 24 fail** | 143/24907 | 92/10488 | 69/1960, 48/100 |

The other 82 converge in both presets. Those that need more than 3 times mf6's inner iterations or outer iterations
(`:single`, `:mixed`; mf6): ex-gwf-hanic 11/682, 3/86 (2/21); hanir 3/67, 3/84 (2/21); toth 8/701, 8/701 (3/146);
curvilin 4/71, 2/52 (2/15); lgrv-lgr 41/3905, 44/4292 (10/884); maw-p03a 47/4601, 83/8201 (10/890);
maw-p03c 4/298, 5/327 (2/68); rad-disu 89/8655, 51/1623 (49/153); zaidel 25/982, 36/1133 (21/78). The cause is the
multicolour ILU0, except for hanic in `:single`: there the first BiCGSTAB solve breaks down (a correction of
3e29 m after 3 iterations), and the outer iterations recover. The transport cases take mf6's outer iterations within 3
and at most 2.5 times its inner ones.

**ex-gwf-fhb: rounding of the heads under STRICT.** MF6's STRICT (`ims_base_testcnvg` option 1) returns 1
only in the first inner iteration, so the heads at the start of the solve must have a residual below about
INNER_RCLOSE; `ims_base_cg` resets the −1 of later iterations to 0 and `solve` repeats the outer iteration. Our test
is the same. The Float32 floor of INNER_RCLOSE is the rounding of the flows, eps32·max Σ|terms| = 1.3e-3 m³/d here, but rounding the
heads themselves leaves up to eps32·max|a_nn·h'_n| = 1.5e-2 m³/d: conductances are large (diagonal 2e4 m²/d) and flows
small next to the offsets (6.8 m). In period 2, step 4, the iterations alternate between two states with residuals of 2.9e-3 and
4.4e-3 m³/d and corrections of 2.6e-7 m.

**Fix.** Raising the floor to the rounding of the heads was rejected in T6.0: ex-gwf-lgrv-gr then stops 6e-3 m from the solution, as
the noise hides a smooth error and the inner solves stop at their closures before finding it. Instead, after two
outer iterations in a row that only STRICT (or L2NORM_RELATIVE_RCLOSE, option 4) kept from converging, one solve reduces the
residual by 1e4 and to INNER_RCLOSE (L2 norm, no test on the head change; the second limit is from the review: in random models with
diagonals up to 1e7 m²/d the accepted heads were up to 60 times closer to the solution with it). The step has converged if the whole correction is within
OUTER_DVCLOSE and the residual within its rounding (`rounding_residual`); else the correction is applied and the iterations go
on. For fhb the full solve ends the cycle and the next iteration passes STRICT itself. ex-gwf-lgrv-gr with the tight closures and
MC-ILU0 (500 outer iterations without convergence before):

| Reduction | First confirming solve | Second | Max difference from mf6 |
| --- | --- | --- | --- |
| 1e-3 | 355 iterations, corrects 1.07e-4 m | 14 iterations, accepted | 5.2e-5 m |
| **1e-4** | 540, 1.10e-4 m | 37, accepted | 3.5e-6 m |
| 1e-5 | 859, 1.11e-4 m | 420, accepted | 2.8e-6 m |
| 1e-6 | 1000 (INNER_MAXIMUM), 1.11e-4 m | 614, accepted | 2.8e-6 m |

So this model no longer needs `:amg` in `:single` with tight closures. With its own settings (INNER_MAXIMUM 100,
OUTER_MAXIMUM 50) it does in every preset: MC-ILU0 converges too slowly.

**ex-gwf-nwt-p02a: under-relaxation below the resolution.** Period 4: DBD has reduced the factor of one cell to 0.18; its
correction of 6.2e-6 m (closure 4.8e-6 m) becomes 1.1e-6 m, less than half a spacing at 39 m, so the head never moves
again. When the largest correction stays the same (within 0.1 %) in the same cell, cells whose relaxed change
rounds to nothing now take the whole correction (`full` of `underrelax!`). SIMPLE with a factor of 0.1 on coupling_rde failed
the same way.

**Unchanged.** Both rules act in Float32 only. All models with the settings of the tests (99 runs per preset: the `run` models, `test/models`, the
transport cases; 100 in Float64) give bitwise the same heads, budgets and observations as before in `:single`, `:mixed` and `:double`
(CPU backend).

**CG and a cell that drains to a bottom at elevation 0** (T9.15's open point). C reaches 1e150, beyond Float32. In `:mixed` CG
without scaling handed that to the Float32 preconditioner and diverged; CG now scales those rows and columns by 1/√|a_nn| (`colscale`),
and tests the unscaled change and residual. 150 random variants of test/models/wetdry with CG, both SCALING_METHODs:

| `:mixed` | Fail before | Fail now | `:double` |
| --- | --- | --- | --- |
| SCALING_METHOD NONE | 72 (30 where mf6 converges) | 1 | 1 |
| SCALING_METHOD DIAGONAL | 1 | 1 | 1 |

The one left is the same variant each time: PERCHED puts the flow in the row of the lower cell and not in that of the upper one, so the
matrix is not symmetric and CG diverges. mf6's CG does too (a change of −560 m); every cell then dries and mf6 reports convergence.

## False convergence in `:single` (T9.17)

Until T9.17 the Float32 floor of INNER_RCLOSE was one number, `eps32·max_n Σ|terms|`. A GHB of 6.5e7 m²/d with an offset of
14 m gives 107 m³/d for every cell. Three things followed, all measured on random models:

1. The inner solves stop at that floor (options 0, 1) while the error is spread over many cells.
2. L2NORM_RCLOSE and RELATIVE_RCLOSE need only a small change, and all relative criteria compare with a first residual
   that is mostly the rounding of the heads. That noise hides a smooth error, also without any floor.
3. The confirming solve of T9.16 rejected good steps: rounding the heads can leave up to twice `eps32·max|a_nn·h'_n|`, its limit
   for the residual. Those steps then failed.

**Rule now** (`outer_iteration!`, `solve!(...; tol)`):

- INNER_RCLOSE is not raised. The residual of a row counts as zero within `0.1·eps32·Σ|terms|` of that row
  (`FLOAT32_CLOSURES.inner_rclose_factor`; an L2 norm passes when all rows do). The factor hardly matters: 1e-2, 0.1 and 0.3 gave the
  same sweep within a few steps; 1e-2 costs more iterations and doubled the error of adv02b by chance (0.8 to 1.6e-3).
- An inner solve is not asked for more than `eps32·‖r0‖`. Without this limit ex-gwf-whirl diverged from flat heads.
- With options 1 to 4 the confirming solve runs as soon as a correction meets OUTER_DVCLOSE (STRICT and
  L2NORM_RELATIVE_RCLOSE: unless the step passed MF6's own test). It solves until every row is within its tolerance. The step has converged if
  the whole correction is within OUTER_DVCLOSE, whatever the residual was. INFINITY_NORM (option 0) needs none: it tests change and residual together.
- Transport: a row of clean water has terms far below what a solve of the whole plume resolves, so its
  tolerance is at least `|a_nn|` times the floor of INNER_DVCLOSE. Without it the first step of voronoi sin2 CENTRAL failed.

`:mixed` and `:double` do not use any of this: 350 runs (the cases below, original and test settings, and the transport cases)
are bitwise equal to before.

**Random sweep** (CPU, `:single`, errors against tight mf6; "wrong": above the largest of OUTER_DVCLOSE, 1e-5 m and the error of
mf6 and `:double` with the same settings; "wrongly dry": reported as converged with more other dry cells than `:double` and mf6;
these steps, and 12 with as many as those, are not in the "wrong" columns). "Rows only" is the rule above without the guard of BiCGSTAB below:

| | Steps | Not converged | Wrongly dry | Wrong by > 3 times | > 10 | > 100 | > 1 cm (and > 3) | Inner iterations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 431 single models, before | 2964 | 139 | 39 | 546 | 243 | 38 | 196 | 269,485 |
| rows only | 2964 | 50 | 53 | 44 | 1 | 0 | 4 | 401,784 |
| now | 2964 | 50 | 9 | 41 | 1 | 0 | 0 | 427,682 |
| 160 pairs of models with an exchange, before | 793 | 118 | 11 | 359 | 226 | 53 | 205 | 419,565 |
| rows only | 793 | 100 | 47 | 55 | 15 | 3 | 23 | 644,766 |
| now | 793 | 4 | 0 | 90 | 48 | 6 | 26 | 137,229 |
| 160 models with Newton, DBD and backtracking, before | 991 | 68 | 0 | 236 | 109 | 21 | 90 | 148,228 |
| rows only | 991 | 56 | 0 | 32 | 0 | 0 | 0 | 245,363 |
| now | 991 | 40 | 0 | 43 | 10 | 0 | 10 | 174,120 |

- The 9 dry steps now follow a step of the same model that is reported as not converged; before, that step was accepted too.
- In the pairs the large GHB is in one model and the test covers both ("wrongly dry" there: with any other dry cell than tight mf6). No pair has more failing steps than before T9.17. More steps
  are wrong by over 10 times than with the rows only: some failed there, four models went from below 10 to 12 to 22 times. The 6 steps above 100 are one model that failed before,
  with INNER_RCLOSE 0.016. Five models were traced with the rows only
  (31, 46, 61, 76, 106): their errors do not change with the row factor (1e-3 to 0.1). They fit the INNER_RCLOSE that was asked for, which allows
  such an error in a chain of 250 cells.
- No model of the 431 fails now in a step that was right (within 3 times) before, except the one with the dry cells. Models that fail in both have
  OUTER_DVCLOSE near 1e-6 m and corrections of 3 to 4 times `eps32·max|h'|`, with errors of about 1e-5 m; or BiCGSTAB does not reach the tolerances.
- With Newton, DBD and backtracking 73 steps did not converge before T9.16 (it made one such model fail). T9.16's failures with a good
  confirming solve (point 3) no longer occur. The 10 steps wrong by more than 10 times are one model with STRICT, 1.4 cm off in its steady state (0.4 cm before)
  within its INNER_RCLOSE of 4e-4. Three models have more failing steps than before; the errors reported as converged there were 2.5, 3.1 and 3.8 times the reference.
- The example of the card (1×242 cells, GHB 6.5e7 m²/d, INNER_RCLOSE 1.1e-6 STRICT, OUTER_DVCLOSE 1e-3), rebuilt twice with other conductivities: 4.8e-3 and
  5.5e-2 m off before, 2.5e-6 and 4.6e-5 m now; L2NORM_RCLOSE failed before (21 and 370 m) and gives 3.0e-6 and 5.5e-5 m.

**BiCGSTAB in Float32.** Without a floor on INNER_RCLOSE the solves run longer, often to INNER_MAXIMUM, and BiCGSTAB does not survive that in Float32. Traced
on a strip of 1×240 convertible cells (25 m; K = 10·10^(1.2·sin j²), RCH 5e-5, GHB of 1e7 m²/d in cell 120, INNER_RCLOSE 1e-6):

- `rho = dhat·r` falls to 1e-9 to 1e-7 of `‖dhat‖·‖r‖`, the rounding of its terms. The step lengths are then noise: the iterate stands still
  for 250 iterations, or its residual grows, in one solve from 0.39 to 1.4e5 with a head change of 1e5 m.
- The recursive residual is not at fault: it stays equal to the true one (2.62 and 2.63; 1.35e5 both), except below about 1e-7 of the largest
  residual in the solve. The solver knows that it diverged; MF6's loop uses the iterate anyway.
- That correction dried 177 of the 240 cells. The cells that are left converge, and the step was accepted. Origin/main (with the floor) does the same with harder K.
- CG has no such solve: no step with a head above 1e4 m and none wrongly dry in 203 steps of the sweep below and 15 of the strip.

So with Float32 vectors BiCGSTAB (`BCGS_GUARD` in krylov.jl)

- restarts with the true residual and `dhat = r` when `rho` vanishes at `eps32·‖dhat‖·‖r‖` or after 50 iterations without a smaller residual, from
  the iterate, or from the best iterate if the residual is more than 100 times its;
- returns the best iterate when it ends unconverged with a residual above the first one or above 100 times the best;
- solves once more without restarts when it found no better iterate than zero.

The residuals compared are those of the unscaled rows. (Review of T9.17: the first one was that of the scaled rows, as MF6's `L2NORM0`, so with SCALING_METHOD the
best iterate was almost always zero and good solves were thrown away. The tables below are from before that correction. In the reviewer's 420 models, 854 BiCGSTAB
steps: not converged 91 before T9.17, 143 rows only, 25 with the error, 17 now; wrongly dry 12, 33, 0, 0; wrong by > 10 times 233, 19, 47, 22, all 22 within their INNER_RCLOSE.
The strip above with DIAGONAL, 45 variants: 20, 12, 31 and 2 not converged.)

Then no diverged correction reaches the heads, and the outer iterations need no test of their own. Sweep of 420 random strips (60 to 300 cells, 80 % BiCGSTAB for the models without
Newton, log-normal K, GHB 1e3 to 1e8, all options; 1559 steps, those after a failed step of the same model are counted only as steps) and the strip above with
amplitudes 1.2, 1.6 and 2.0, all options, CG, BiCGSTAB and Newton (45):

| | Not converged | Of these, a head above 1e4 m | Wrongly dry | Wrong by > 3 times | > 10 | Inner iterations |
| --- | --- | --- | --- | --- | --- | --- |
| Strips, before T9.17 | 225 | 95 | 120 | 608 | 380 | 761,795 |
| rows only | 223 | 142 | 193 | 117 | 40 | 1,454,080 |
| now | 77 | 0 | 0 | 104 | 71 | 2,727,225 |
| The strip above, before | 23 | 14 | 2 | 18 | 16 | 230,583 |
| rows only | 22 | 19 | 7 | 0 | 0 | 357,062 |
| now | 0 | 0 | 0 | 0 | 0 | 223,545 |

By kind, not converged before, rows only, now: confined BiCGSTAB 71, 77, 12; convertible BiCGSTAB 67, 61, 37; Newton 63, 81, 24; CG 24, 4, 4.

More steps are wrong by over 10 times than with the rows only, because steps that failed or dried are now solved, to the INNER_RCLOSE that was asked for (up to 0.01).
31 of the 420 models have more failing steps than before T9.17. In 29 of them the step had wrong or dry heads, or an earlier step failed; in two (132, 324) the heads were about as good
as those of `:double` (which fails itself in the first): their INNER_MAXIMUM of 100 or 300 is probably too small for BiCGSTAB in Float32 (not traced).

Other forms of the guard, failing steps / wrongly dry steps in the strips (the first five did not yet cover RELATIVE_RCLOSE, which keeps 13 dry steps in the models that had them before):

| Guard | Not converged | Wrongly dry |
| --- | --- | --- |
| best iterate returned always, no restart | 160 | 13 |
| the same, restart when `rho` vanishes | 158 | 13 |
| the same, also after 20 iterations without progress | 209 | 19 |
| best iterate only after growth, restart when `rho` vanishes | 117 | 13 |
| the same, also after 50 iterations without progress | 112 | 13 |
| A: the same for RELATIVE_RCLOSE too | 101 | 0 |
| A, but no restart when `rho` vanishes | 135 | 6 |
| B: A, and no second start from the same iterate, every best iterate saved | 86 | 0 |
| B, but no restart after 50 iterations without progress | 100 | 0 |
| B, but restarts only at `rho = 0` | 164 | 2 |
| now: B, and a second solve without restarts when nothing was gained | 77 | 0 |

A solve that gains nothing gives a correction of zero, and all outer iterations are then the same: that is why the last points matter. Without them
rad_disu_confined has 7 failing steps with its own settings (5 now, as before), and coupling_rde with CHEBYSHEV and BiCGSTAB 4 of 10. That model needs hundreds of iterations per
solve, and a restart sets such a solve back.

**Test models** (`:single`, default preconditioner, failing steps, outer / inner iterations, largest head difference from mf6):

| Case | Before | Now |
| --- | --- | --- |
| ex-gwf-fhb, own settings | 0, 47/249, 1.8e-6 | 0, 71/509, 6.2e-7 |
| ex-gwf-lgrv-gr, own | fails, 50/5000 | fails, 50/5000 |
| ex-gwf-nwt-p03b, own | fails | fails |
| rad_disu_confined, own | 5 of 24 | 5 of 24 |
| ex-gwf-rad-disu, own | 0, 89/8655, 6.8e-4 ft | 0, 61/3962, 7.5e-5 ft |
| ex-gwf-lgrv-gr, tight | 0, 10/3328, 3.5e-6 | 0, 9/5089, 2.8e-6 |
| ex-gwf-hanic, own | 0, 11/682, 1.8e-6 | 0, 3/55, 2.8e-6 |
| ex-gwf-nwt-p02b, tight | 0, 223/11037, 2.0e-5 | 0, 227/18691, 1.3e-6 |
| ex-gwf-maw-p03a, tight | 0, 4/827, 3.7e-5 | 0, 6/1640, 5.6e-7 |
| hfb_vhfb, tight | 0, 8/146, 8.0e-5 | 0, 8/218, 2.6e-6 |
| **ex-gwf-rad-disu, tight** | 0, 242/4990, 6.4e-4 ft | **5 of 24 fail**, 2613/853121, 9.0e-4 ft |
| **rad_disu_confined, tight** | 6 of 24 | **13 of 24** |

**Trade-off.** The last two rows: OUTER_DVCLOSE is about 6e-6 ft there, and on this radial grid the rounding of the heads moves the solution by
1e-4 ft or more, so the steps that converged before were wrong by 100 times OUTER_DVCLOSE. Both run with `:amg` in the tests.
CHEBYSHEV with BiCGSTAB on coupling_rde converges with INNER_RCLOSE 1e-10 and 1e-4, in 552,919 and 75,631 inner iterations (108,974 before with either, at the floor).
Steps 10 and 13 of rad_disu_confined fail with heads 2.4e-6 and 3.2e-6 ft off, just above OUTER_DVCLOSE (1.9e-6 ft); steps 11 and 12, which failed with the rows only, converge.

**Cost** (synthetic `global5m`, 6.6 million cells, rocm, `:single`, MC-ILU0; steady state and 10 daily steps, two runs each). The floor
needed a reduction per time step (per outer iteration with convertible cells); the tolerances need one kernel per outer iteration without
synchronisation instead, and the confirming solve one reduction.

| Closures | Steady state (s, outer / inner) | Daily step (s, outer / inner) |
| --- | --- | --- |
| `parity` (option 0), before | 1.02, 11 / 264 | 0.091, 5.3 / 13.1 |
| now | 1.24, 11 / 333 | 0.093, 5.3 / 13.3 |
| `production` (STRICT, OUTER_DVCLOSE 5 m), before | 1.00, 7 / 107 | 0.071, 1.8 / 2.6 |
| now | 0.98, 5 / 106 | 0.052, 2.0 / 3.9 |

An outer iteration of a daily step takes 17 ms (`parity`) before and now; the longer steady state is the 69 extra inner iterations.
`parity` uses CG and `production` BiCGSTAB: saving the best iterate there is one vector copy, 1 % of an inner iteration
(9.26 ms in the steady state, 9.17 without the guard), and one more vector of 25 MiB.

**CG with SCALING_METHOD DIAGONAL, DEWATERED and PERCHED** (T9.16's open point). 80 random variants in `:double`; mf6 converges in 67, ours not in 4 of these
(one is the 9th variant, that fails with all preconditioners; the other three converge with JACOBI or MC_SGS). mf6 itself fails on
three of the four with INNER_RCLOSE 1e-8, and on the same three with a RELAXATION_FACTOR of 0.97. So whether such a model converges depends on the
path of the inner solves, through the cells that dry, and not on an error in our scaling or formulation.

## Rows of cells, and BiCGSTAB again (T9.18)

**Transport on a row of cells.** On a row (no cell with more than two neighbours) mf6's ILU0 in natural order is an exact LU: one or two
inner iterations. The red–black ILU0 is Jacobi on every second cell; it passes information on by a few cells per iteration, so a nearly
steady state on 1000 cells needs hundreds, and with INNER_MAXIMUM 50 to 100 the outer iterations run out. 120 models (100, 300 and 1000 cells, UPSTREAM and
CENTRAL, dispersivity 10 and 100 m, with and without recharge, OUTER/INNER_MAXIMUM 25/100 and 10/50, two steps; mf6 converges in all), CPU:

| Models that converge | `:double` | `:mixed` | `:single` | Inner iterations, `:double` |
| --- | --- | --- | --- | --- |
| before | 103 | 98 | 57 | 80,140 |
| with the restart of T6.2 (`rho` within 1·eps of its terms) | 101 | 96 | – | – |
| the same, within 10, 1e4, 1e8·eps | 98, 105, 100 | 95, 97, 102 | – | – |
| with INNER_MAXIMUM 5000 | 108 | 110 | 117 | – |
| `:amg` | 120 | 120 | 120 | – |
| **now: tridiagonal solve** | 120 | 120 | 120 | 1,500 |

So the breakdown of `rho` is a symptom, and the restart is not switched on for transport. Instead `:auto` solves such a grid directly
(`TridiagonalPreconditioner`, parallel cyclic reduction, `log2` of the longest chain passes) as preconditioner, so the tests of IMS
and the outer iterations are the same. The errors against tight mf6 are at most 4.5e-8 in Float64 (7.7e-5 in `:single`).
144 models with little or no dispersion (300 to 5000 cells): `:double` and `:mixed` 144 (`:amg` 108 in `:double`). The reduction runs in `Ts`: with
Float32 `:mixed` converged in 142 of them, and one accepted result was 2.0 off (concentrations of 0 to 1).

Not rows: strips 2 to 8 cells wide gave no clear gain with the restart (models that fail where mf6 converges, before and with it, `:double`: 7 and 8 at 2
wide, 8 and 10 at 8 wide; mf6 itself fails 32 of 120 and 12 of 48 of these). `:amg` solved all 80 that were 3 wide. Nothing changes there.

**Flow models on a row** used the same solve in `:single` only until T9.20 (next section), so that Float64 results stayed bitwise the same. In `:double` 6 of 240 random rows fail
where mf6 converges; the direct solve would mend that too.
In the review 20 of 120 other rows (50 to 1500 cells) failed in `:double` and 19 in `:mixed`; with the direct solve all converged, with 1,133 inner iterations
in all instead of 261,000.

**Cross sections** (review; 150 random transport models with mf6's usual limits, `:double`): the default fails where mf6 converges in 10 of 60 cross
sections of 100 to 600 columns by 10 to 40 layers (4 in the flow model), 2 of 30 strips, 2 of 30 3-D grids and 0 of 30 plan views. `:amg` solves 13 of these 14 and fails on 7 others.

**Norms with SCALING_METHOD.** `dhat` and `rho` are those of the scaled rows, the residual that is tested is not. Both places that mixed them are corrected
for Float32 vectors: the breakdown test compares `rho` with `|dhat|` and the scaled `|r| = sqrt(q·q − ω(2 t·q − ω t·t))`, from a sum in a reduction that
was there already; and "not more than `eps32·‖r0‖`" (T9.17) uses the unscaled `r0`. With diagonals far below 1 the scaled one is larger, so INNER_RCLOSE was
loosened too much. It changed 3 of 28 models in each scaled sweep (largest error 1.0e-4 before, 5.2e-5 now); we found no step accepted wrongly through it. The Newton restart of T6.2 in Float64
keeps the unscaled norm: correcting it could change results of flow models in Float64.

**BiCGSTAB in `:single` that stalls just above OUTER_DVCLOSE.** `rho` need not fall to `eps32` times its terms for the step lengths to be useless.
Failing models with the restart at a multiple of that (random strips of 1 to 4 rows of 60 to 300 cells, log-normal K with σ up to 2.5, GHB 1e3 to 1e8, all RCLOSE options and scaling methods):

| Multiple | seeds 1–240 | 241–400 | K × 1e-6, DIAGONAL (80) | K × 1e-6, L2NORM (80) | All 560 |
| --- | --- | --- | --- | --- | --- |
| 1 | 24 | 19 | 12 | 31 | 86 |
| 30 | 23 | – | – | – | – |
| 100 | – | 17 | – | – | – |
| **1000** | 18 | 16 | 7 | 28 | 69 |

(Before T9.18 39 of the first 240 failed; the rows among them are gone through the direct solve.) Accepted steps that are wrong by more than the closures: 21 before, 22 now, the
extra one in a model on which mf6 fails too. Of 43 failures that were left, 30 converge with INNER_MAXIMUM 2000: these solves are too long for the limit of the model, not stuck.

**Survey of the examples** as in T9.16 and T9.17: 231 runs per preset (the `run` models, `test/models` and the transport cases, with their own and the
test settings), before and after. Flow models in `:mixed` and `:double` are bitwise equal in all runs. Transport changed on rows only (56 and 54 of
152 runs); with own settings the largest error against mf6 there was 6.7e-6 (src01) and is now 2e-8 (dvscale).
In `:single` (failing steps, outer / inner iterations, largest difference from mf6):

| Case | Before | Now |
| --- | --- | --- |
| **ex-gwf-nwt-p03b**, own settings | fails, 500/53130 | 0, 107/21362, 1.3e-5 |
| ex-gwf-nwt-p03b, tight | fails, 500/74080 | 0, 439/92750, 8.8e-6 |
| rad_disu_confined, own | 5 of 24 | 3 of 24 |
| rad_disu_confined, tight | 13 of 24 | 12 of 24 |
| ex-gwf-lgrv-gr, own | fails | fails (as in every preset) |
| ex-gwf-rad-disu, tight | 5 of 24 | 5 of 24 |
| ex-gwf-zaidel, own | 0, 26/988, 3.5e-5 | 0, 21/43, 5.5e-7 |
| dsp02b, flow in memory, own | 0, 601/1617, 1.6e-5 | 0, 602/605, 3.4e-8 |
| adv02b, flow in memory, own | 0, 602/1492, 8.1e-4 | 0, 602/1006, 1.6e-3 |
| ex-gwf-nwt-p02a, own | 0, 300/10269, 1.5e-4 | 0, 291/10581, 9.2e-4 |
| ex-gwf-nwt-p03a, own | 0, 8/779, 7.9e-6 | 0, 8/1566, 6.5e-6 |
| ex-gwf-hwell-a, tight | 0, 149/13627, 2.8e-7 | 0, 148/22327, 2.9e-7 |

No case has more failing steps. Worse in another way:

- adv02b: the rounding of the heads (above, T9.3). `:amg` and `:jacobi` gave 1.6e-3 before too.
- nwt-p02a with its own loose closures: 1.5e-4 to 9.2e-4 in no order for multiples of 1, 10, 30, 100, 300 and 1000 in the breakdown test (`:double` 1.7e-4), so it follows
  the path of the solves; with tight closures 2.4e-6 for all.
- nwt-p03a and hwell-a: more restarts, twice and 1.6 times the inner iterations; the multiple 1 gives the old counts, 100 gives 1092 and 18295.

nwt-p03b is near the edge: with the tight closures it converges with the multiples 10, 30, 300 and 1000 and fails with 1 and 100; with its own it fails with 1 and 10. rad_disu_confined and
lgrv-gr still need `:amg` or another preset.

**Cost** (rocm). Transport on 100 × 10,000 cells (CENTRAL, dispersion, 1 million cells): 215.6 ms per step in `:mixed` before and now, 5.0 outer and 198.6 inner iterations in both;
`:single` 201 ms (4.6 / 146) before and 205 ms (3.7 / 120) now, with the solve of the flow model included. The tridiagonal solver on 1 million cells in rows of 1000: setup 1.4 ms and
0.53 ms per application in Float64 (0.57 and 0.35 in Float32), for one row of a million cells 2.7 and 1.0 ms; MC-ILU0 takes 0.25 and 0.06 ms, for 100 or more times as many iterations.

## Rows, cross sections and strips (T9.20)

**Flow models on a row of cells** are solved directly in `:mixed` and `:double` too (approved by the owner); the last digits of their results
change. 150 random rows (50 to 1500 cells, log-normal K, sloping bottoms, three stress periods with falling and rising constant heads; confined, convertible,
NEWTON, REWET; OUTER_MAXIMUM 20 to 50, INNER_MAXIMUM 50 to 100; not used for the development). mf6 converges in 108: 27, 30, 29 and 22 of the four kinds.

| | `:double` before | now | `:mixed` before | now | `:single` (both) |
| --- | --- | --- | --- | --- | --- |
| No convergence | 63 | 4 | 67 | 4 | 13 |
| Outer / inner iterations of the models that converge in both | 2149 / 75,085 | 1019 / 1839 | 1522 / 57,940 | 844 / 1498 | 2645 / 10,074 |
| Error above 1e-3 m and 10 times that of mf6 itself | 29 of 44 | 1 of 99 | 22 of 40 | 1 of 99 | 7 and 8 of 93 |

Two models converged before and do not now (208 and 313; the repeated time step below solves them). The five that fail or are wrong have cells cut off by dry cells, without
storage or a boundary: a singular block. In MF6's ILU0 the last pivot of such a block is rounding, and so is the correction of its heads: they
jump, until the block falls dry, and what is left is well posed. In 208, 313 and 204 (0.4 m off) mf6 itself ends with other cells dry when K changes by 1e-12 (relative).
In 285 and 341 it always ends with the block dry; our correction, from a residual in flux form, wanders by 1e-6 to 1e-4 m around OUTER_DVCLOSE instead.

Parallel cyclic reduction ends with a pivot per row, so in a singular block all are rounding, with random signs, and the cells moved in different directions. Now a pivot
within the rounding error carried into it (100 times that when its sign is wrong too) becomes one of that size with the sign of the diagonal, so that the
block moves as a whole. The first version compared with the largest diagonal eliminated. The review found that this replaced good pivots next to a constant head (diagonal 1) with
small conductances, or a GHB with a large one: 3 inner iterations became 77 in `:double` with a GHB conductance of 1e14 and an error of 3e-5 m, and 5 became 101 with 4e-3 m in `:single`. On the 91 models of development without this rule 6 failed in `:double`, 3 of which had converged before.

In the parity table (45 flow examples, 76 transport cases, CPU and rocm) only the flow models on rows changed: ex-gwf-zaidel (27 outer and 1563 inner iterations before, 22 and 43 now, 7.2e-8 m
from mf6), afr (244 and 137 inner) and the transport cases with such a flow model in memory (in the last digits).

**Why cross sections and strips failed.** Not a breakdown: iterations run out. A red–black ILU0 passes information on by a few cells per iteration, and a grid of
hundreds of cells between its boundaries, or of layers with a vertical conductance far above the horizontal one, needs hundreds. 9 of 10 failures are
already in the flow model. Alternatives on the 120 models of development that mf6 solves (39 cross sections, 28 strips, 24 3-D grids, 29 plan views; own closures, OUTER_MAXIMUM 10 to 25 (flow with convertible cells
and Newton twice that), INNER_MAXIMUM 50 to 100), models that fail:

| Preconditioner | `:double` | `:mixed` | `:single` |
| --- | --- | --- | --- |
| MC-ILU0 (before) | 37 | 38 | 36 |
| `:amg` (all but one of its failures in transport) | 20 | 22 | 27 |
| line solves along the strongest direction | 23 | 23 | – |
| line solves and MC-ILU0 | 10 | 15 | – |
| ILU0 in natural order for all | 1 | 1 | 5 |
| ILU0 in natural order for transport, AMG for flow after a failure | 2 | 2 | 3 |
| **MC-ILU0; after a failure AMG for flow, ILU0 in natural order for transport** | 2 | 2 | 3 |

ILU0 in natural order runs level by level (`:ilu0`; the levels of a cross section are its diagonals). On rocm an application takes 1.2 ms on 600 × 40 cells (639 levels; MC-ILU0 0.015 ms, AMG
0.20 ms) and 25 ms on 10,000 × 100 (10,099 levels; 0.14 and 1.6 ms), so it cannot be the default. The last design leaves every model that converges as it was, bit for bit, which the owner
asked for flow models. AMG suits the symmetric flow matrix; on advection with CENTRAL it fails, where mf6's ILU0 does not. mf6 without RELAXATION_FACTOR keeps a pivot that changes sign; `:ilu0` does
the same (CENTRAL without dispersion needs it), `:mc_ilu0` does not.

**Results** on 150 other models, of which mf6 solves 114 (failures before → now, and with `:amg` before):

| | `:double` | `:mixed` | `:single` | `:amg`, `:double` |
| --- | --- | --- | --- | --- |
| 38 cross sections | 23 → 1 | 24 → 1 | 24 → 3 | 12 |
| 25 strips | 12 → 0 | 12 → 0 | 11 → 1 | 5 |
| 24 3-D grids | 6 → 0 | 5 → 0 | 5 → 0 | 2 |
| 27 plan views | 6 → 0 | 6 → 0 | 5 → 0 | 5 |

The heads (hash of the file) and the iterations of all 67, 67 and 69 models that converged before are the same. The one that is left in Float64 (section_246, Newton with nearly dry cells): mf6 itself fails
in 5 of 9 runs with its flow closures scaled by 0.1 to 5. The same holds for the models of development that are left (mf6 fails in 6, 3 and 1 of 9).

**Accepted too early.** Error in the concentration above 1e-3 and 10 times that of mf6 itself, on the new models: before 9 of 66 (`:double`), 12 of 67 and 18 of 69; now 11 of 109, 14 of 109 and 32 of 107; `:amg` 3 of 88, 2 of 86 and 10 of 83.
The flow model causes it: with loose closures its last MC-ILU0 corrections are small while the heads are still off. In the review (212 other models, `:double`) 29 of 181 before and
22 of 208 now, also 7 of 28 plan views; inner closures 10 times smaller leave 3 of 207 (1.3 times the inner iterations), `:amg` 0 of 204 (4 do not converge), `:ilu0` 0 of 207. Starting with AMG for flow would mend that, but changes the heads of models that converge now, so it was not done.

**Cost** (rocm, `:mixed`, 1 million cells). Models that converge are as fast and take as much memory as before (ms per step, before and now: plan view 1000 × 1000 658 and 659, 200 × 200 × 25 492 and 492, the same convertible 593 and 595),
with bitwise equal heads. With INNER_MAXIMUM 50 to 62 the same three failed in their first step (0.75, 0.75 and 1.6 s) and now take 626 to 664 ms per step, the failed tries included, with 0.2 to 0.4 GiB more memory.

## Accuracy of flow with loose closures (T9.21)

**The problem.** The tests of IMS measure the change in one iteration. MC-ILU0 converges more slowly than mf6's ILU0 in natural order, so the same change leaves a larger error.
"Off" below: heads or concentrations more than 1e-3 off and more than 10 times as far off as those of mf6 with the same input, against mf6 with tight closures (OUTER_DVCLOSE 1e-9).

**Models.** Random models (plan views, cross sections, strips of 2 to 8 rows, 3-D grids, DISV, DISU; confined, convertible, Newton; a third with transport; COMPLEXITY SIMPLE, MODERATE, COMPLEX or
explicit closures of 1e-2 to 1e-9 with each RCLOSE option; 120 to 6400 cells) that mf6 solves with both sets of closures: 415 to choose the design, 314 others for the result.

**What makes the difference** (415 models, `:double`; the models that are off, and all inner iterations of the flow models / 1000):

| | Off | Iterations |
| --- | --- | --- |
| Before | 46 | 330 |
| AMG or ILU0 takes over after 100 iterations, closures of IMS | 34 | 93 |
| The same, with inner closures × 0.1 | 4 | 121 |
| × 0.05 | 3 | 122 |
| × 0.03 (a tenth of the first residual in transport) | 2 | 127 |
| × 0.01 (same) | 2 | 133 |
| **× 0.05, and a tenth of the first residual** | 1 | 157 |
| closures of IMS, and a tenth of the first residual | 2 | 157 |
| closures of IMS, and a hundredth of the first residual | 0 | 180 |

On the first 165 of them, tighter closures alone (without another preconditioner) left 10 (× 0.3), 5 (× 0.1, 1.4 times the iterations) and 2 (× 0.03 and × 0.01, 1.6 and 1.8 times). A criterion from the measured rate of convergence left 16 to 18 of 24.
AMG for all flow models left 2 and ILU0 in natural order 2 (and 1 failed). The outer closure is not the cause: the corrections of the outer iterations are small because the inner solves stop early.

So two things go wrong. A solve that stops too early leaves a smooth error; and with loose closures it can stop after one iteration that changes little, where one iteration of mf6's
ILU0 nearly solves the system (the reduction of the residual). And where INNER_MAXIMUM ends the solves, every correction is small, whatever the error.

**The design**, with `preconditioner = :auto`:

1. `InnerGoal`: inner solves go on to 0.05 times INNER_DVCLOSE and INNER_RCLOSE (and the relative criteria) and a tenth of the first residual. In Float32 INNER_DVCLOSE is not lowered below what it can resolve, and the confirming solve (T9.16) is unchanged. IMS's closures still decide
   whether a solve has converged: one that meets them but not the goal at INNER_MAXIMUM counts (`:accepted`), so a goal out of reach is not a failure.
2. When a flow solve has not reached its goal after 100 iterations (or INNER_MAXIMUM), AMG solves the same system and stays for the rest of the stress period. For transport ILU0 in natural order does, but only when the closures of IMS are not
   met within INNER_MAXIMUM, because it is slow on a GPU. When neither gets there, the one with the smaller residual counts. When AMG in turn does not meet the closures of IMS in 100 iterations, MC-ILU0 takes over for the rest of the step (ex-gwf-nwt-p03b, Newton: 60,000 inner iterations with AMG kept, 13,100 now, 11,500 before). As this is within one solve it also works in a loop over `solve` (ModflowCoupling), with ATS6 and with MXITER.
3. The repeated step of T9.20 stays, for what is left (in the 314 models: 24 in `:double` before, 0 now).
   Review: if that fails too, each preconditioner is tried alone with the closures of IMS, as before T9.21. In 146 random models with REWET (coupled models, cross sections,
   channels, triangles) 3 that converged before did not without this and point 4's rebuild: with accurate corrections cells can go on drying and rewetting.
4. AMG keeps its coarse levels until the row sums of the matrix have changed by half (`AUTO_AMG_OPTIONS`): updating them takes 160 ms on 1 million cells in 3-D, a solve 50 ms.
   When a solve also fails with updated levels, the next one builds the whole hierarchy again: aggregates from before cells dried or rewetted were kept, and with INNER_MAXIMUM 30 no solve converged.

AMG from the start for confined flow was not taken: on the synthetic global model and the Indus-like one it is 4 to 11 times slower per step, and there MC-ILU0 needs few iterations. MF6's ILU0 (`:ilu0`) and the tridiagonal solve
have no goal.

**A preconditioner that the user chose** keeps the closures of IMS and gives the same bits as before. With the goal, explicit `:mc_ilu0` was off in 0 of the 314 models instead of 30, but 13 did not converge instead of 11: 4 new ones, 2 solved. With the goal the corrections stay
large until OUTER_MAXIMUM; three of the 4 had "converged" 0.3 to 5.6 m off, one within 3e-5 m.

**Results** on the 314 other models, before → now. The ratio is our largest error over that of mf6 (heads and concentrations apart).

| | `:double` | `:mixed` | `:single` |
| --- | --- | --- | --- |
| Off | 32 → 0 | 30 → 0 | 38 → 5 |
| – 101 confined | 12 → 0 | 11 → 0 | 15 → 0 |
| – 109 convertible | 14 → 0 | 13 → 0 | 14 → 4 |
| – 104 Newton | 6 → 0 | 6 → 0 | 9 → 1 |
| – 91 with transport | 9 → 0 | 8 → 0 | 12 → 5 |
| No convergence | 0 → 0 | 0 → 0 | 1 → 1 (the same model) |
| Ratio, median | 1.7 → 0.03 | 1.8 → 0.03 | 2.4 → 0.07 |
| Ratio, 90 % of the models | 13 → 0.5 | 13 → 0.5 | 120 → 26 |
| Ratio, worst | 22,000 → 4 | 22,000 → 4 | 310,000 → 14,000 |
| Inner iterations, flow / 1000 | 201 → 120 | 210 → 120 | 214 → 130 |
| Inner iterations, transport / 1000 | 17 → 19 | 16 → 18 | 16 → 20 |

The 5 in `:single` are concentrations with explicit, tight closures in Float32 transport: 4 were off by as much before; the other went from 7.5e-4 to 1.1e-3. One model of the 415 is left in `:double` (1.0e-3 m against 6.8e-5 m).

**Cost** (rocm, ms per step after the first (the first step), peak memory in GiB, and the largest error in the heads):

| `:mixed` | Before | Now | Error of mf6, now |
| --- | --- | --- | --- |
| plan view 1000 × 1000, confined | 96 (603), 0.50 | 67 (472), 0.66 | 2.2e-3, 1.7e-7 |
| 25 × 200 × 200, confined | 135 (155), 0.55 | 187 (744), 0.82 | 3.3e-4, 8.4e-8 |
| cross section 100 × 10,000 | 3.9 (8.7), 0.45 | 43 (353), 0.64 | 2.9e-2, 5.9e-9 |
| plan view, convertible | 96 (1296), 0.69 | 72 (734), 0.86 | 1.5e-3, 1.6e-4 |
| 25 × 200 × 200, convertible | 53 (485), 0.80 | 90 to 111 (938 to 973), 1.07 | 7.3e-4, 1.6e-7 |
| 25 × 200 × 200, Newton | 207 (358), 0.83 | 220 (1016), 1.10 | 4.9e-3, 3.8e-6 |
| 10 × 200 × 200 with transport | 93 (297), 0.57 | 108 (401), 0.67 | 2.5e-3, 2.2e-10 |
| plan views of 100, 1000, 10,000 cells, confined | 0.7, 1.0, 1.3 | 1.0, 2.0, 3.6 | |
| the same, convertible | 1.4, 2.0, 2.3 | 2.0, 3.0, 3.1 | |
| synthetic global model, 6.6 million cells, production closures | 60.3 (1028), 4.01 | 60.4 (1343), 4.01 | |
| the same, tight closures | 203 (2655), 4.01 | 218 (3155), 4.01 | |
| synthetic Indus-like model, production / tight | 0.6 (20) / 2.7 (83) | 0.7 (25) / 3.0 (122) | |
| Indus in ModflowCoupling, daily, production / OUTER_DVCLOSE 0.01 / tight (median) | 1.2 / 2.0 / 4.3 | 1.2 / 2.0 / 4.2 | |
| the same, monthly | 2.6 / 3.9 / 8.2 | 2.8 / 3.9 / 8.1 | |

On the Indus the distance to mf6 is the same (7e-11 m monthly and 3.5e-11 m daily with tight closures); with production closures that to our own tight monthly heads goes from 8.2e-6 to 4.9e-7 m (mf6: 1.9 m).
The memory grows only where AMG takes over, because both preconditioners are kept. `:double` and `:single` behave alike (plan view 112 → 84 and 72 → 44 ms, convertible 3-D 54 → 93 and 41 → 99 ms, global 67.3 → 67.4 and 48.3 → 48.0 ms). The cross section was
fast because every solve stopped after one iteration, as in mf6, with heads 3 cm off.

**Rewetting in `:single`.** With AMG after 100 iterations one cell of ex-gwf-nwt-p02b did not rewet (up to 0.1 ft off). In the exact solution the head of the cell below is 2.2e-5 ft above the threshold of 25.5 ft in the first outer
iteration, and each preconditioner leaves it 1.9e-5 to 2.3e-5 ft too low in Float32: exactly at the threshold with MC-ILU0, one rounding step below with AMG and Jacobi (explicit `:amg` failed on it before too). `:mixed` and `:double` convert the same cells as mf6 with every preconditioner,
also with closures of 1e-4. So in `:single` AMG took over in models whose cells can dry or rewet only at INNER_MAXIMUM, until T9.22: the heads in two parts do not have that rounding.

**Tests whose results moved.** ifmod_rewet in `:single`: the largest flow difference is
1.07e-4 of the inflow (9.2e-5 before) with the same heads; in `:double` the heads went from 5.9e-9 to 2.2e-10 m from mf6.

**Parity table** (45 flow examples, 76 transport cases, CPU and rocm, no failures). Largest head difference of the flow examples: ex-gwf-maw-p03c went from 1.7e-9 to 1.1e-9 in `:double` and `:mixed`, the others stay
the same within a factor 1.5 or below 1e-9. Transport: only triangle_square-wave_central moved (5.4e-8 → 8.6e-8). Inner iterations of the flow examples: `:double` 130,000 → 52,000, `:mixed` 128,000 → 52,000, `:single` 139,000 → 138,000
(ex-gwf-whirl 78 → 933); transport 88,000 → 95,000.

## TVD and UTVD (T9.7)

**What decides a result.** Both schemes take discrete choices (the second upstream cell, the limits of the virtual concentration), so rounding can become a visible difference:

- *UTVD next to dry cells.* mf6 uses the 1e30 of dry neighbours. Where the weights of these cancel in `∇c·d`, their rounding (1e-17) times 1e30 remains, and its sign decides between
  the smallest and the largest concentration around the cell. With LAPACK's pseudo-inverse instead of mf6's own algorithm and rounding, six models with dry cells were 1.7e-3 to 3.2e-2 off
  (mf6's flows, `:double`), with `_pinv!` 1e-11 or less.
- *The same in Float32.* Float32 has other rounding: 7e-4 to 7e-2 off. `dry_gradients!` computes the part of the dry neighbours in Float64 on the host when cells dry or rewet
  (0 where Float64 loses the other neighbours next to it: NaN in `gdry`). After that below 1e-5.
- *Second upstream cell of TVD.* In uniform flow at 45° (adv-schemes, structured) the inflows of a cell differ by 1e-10 to 1e-14. Chosen from Float32 flows the concentrations were 0.08 to 0.18 off;
  chosen on the host from the Float64 flows of the files 3e-7 to 1e-6. With the flow model in memory `:single` has only its Float32 flows.
- *DISU cells whose neighbours lie nearly in one plane* (some in nearly every rotated DISU grid with layers): a singular value of 1e-15 passes mf6's test (DPREC, absolute), the weights are 1e13, and the rounding of the
  vertices decides. `:double` follows mf6. In Float32 the products of weights and distances cancelled to noise: of 27 random UTVD models with mf6's flows 14 did not converge and 3 were off, one other was silently 5.7e-3 off.
  `scaled_gradient_weights` (Float32, only on grids with such weights) puts the gradient in the singular directions of each cell, where both are of order 1: all converge, concentrations within 8e-5, most below 1e-6
  (review of T9.7). mf6 itself changes by 2e-6 to 3e-5 on these models when the initial concentrations change by 1e-14.
- *NEWTON models with dry cells, flow model in memory:* up to 0.1 off, with UPSTREAM as much. The cause is the rounding of the flows in dry cells: mf6 with the flows our transport model used is within 1e-9 of ours in 24 models with
  TVD, UTVD and UPSTREAM.

**Equations.** mf6's concentrations leave a relative residual of 2e-13 (TVD), 1.4e-12 (UTVD, wetting and drying) and 1.1e-11 (UTVD, DISU) in `:double`, 4e-8 in `:single` (`transport_residual`).

**Outer iterations.** The limiter lags, so the outer loop converges linearly, often with alternating signs (factor 0.46 in triangle_sin2-wave_utvd, 0.86 in a NEWTON model with
UTVD), or ends in a cycle. 178 random models of 90 cells with closures of 1e-9 and 500 outer iterations (DIS, DISV, DISU, seeds 1 to 60 of `random_transport`): mf6 fails in 82, ours in the same step in 80 of
these. 71 of the 82 do not converge with OUTER_DVCLOSE 0.01 either. Of the 96 that mf6 solves, `:double` solves all and `:single` 95. The reference closures (1e-9) hold in all cases of the examples and autotests.

With `:single` closures the smallest OUTER_DVCLOSE is eps(Float32) times the largest concentration. An iteration with factor −0.86 ends in a cycle of 5 units in the last digit (4.8e-6 of 10.2, with a floor of
2.9e-6): the dry NEWTON models with UTVD all failed in `:single` (until T9.23: `LIMITER_CYCLE`). With 3 times this floor they converge, 1.8e-7 from mf6 (5 times: 3e-7, 10 times: 5e-7).

**Growing differences.** On the triangular grid of adv-schemes a difference grows in time. Largest at 300 s: ours in `:double` 4.6e-5 (sin2 UTVD), 4.8e-7 (square TVD), 3.8e-7 (step TVD), 2.3e-7 (sin2 TVD),
1.8e-7 (square UTVD), 3.2e-9 (step UTVD); mf6 with RELATIVE_RCLOSE against its reference run 4.6e-5 (sin2 UTVD), 2.4e-7 (sin2 TVD, 5.2e-7 at 275 s), 2.3e-7 (square UTVD) and 1.2e-8 (step UTVD). `:single`: 7.6e-3, 8.0e-5, 3.2e-5, 8.8e-5, 5.2e-4 and 5.2e-2.
Up to 100 s all are within 5.3e-8 and 8.4e-6, so the tests stop there.

**Cost** (rocm, 10 × 316 × 316 cells, heterogeneous, steady flow in memory, OUTER_DVCLOSE 1e-5, 25 steps, solve of the flow model included):

| `:mixed` / `:single` | UPSTREAM | TVD | UTVD |
| --- | --- | --- | --- |
| Steps of 100 days: ms per step | 29 / 37 | 105 / 75 | 123 / 86 |
| – outer (inner) iterations per step | 2.0 (8) / 2.0 (6) | 12.6 (56) / 12.4 (37) | 13.2 (61) / 13.1 (40) |
| `formulate!`, ms | 0.57 / 0.33 | 0.74 / 0.37 | 1.51 / 0.77 (`set_field!` 0.75 / 0.44) |
| Arrays of the scheme, MiB | 0 | 33 / 19 | 281 / 163 |
| Steps of 500 days: ms per step, `:mixed` | 44 | 6200 | 855 |

The weights of UTVD take 1.6 s on the host with 8 threads, once. The outer iterations are those of mf6: on 3 × 100 × 100 cells, 30 steps, equal in every step for TVD and UTVD with steps of 100 days, and within 1 with 500 days. mf6 stalls in the same steps: on 5 × 60 × 60 cells with smooth conductivities in 19 of 25 steps
of 500 days, as ours, with the same iterations in the others.
With steps of 500 days the limiter of TVD stalls from step 20 on (200 outer iterations). `:auto` then repeats the step with `:ilu0`, which cannot help; T9.23 halved the time of such steps.

## Dispersion with XT3D (T9.6)

**What the coefficients are sensitive to.** `getrot`, `tranvc` and `abwts` compare directions with a tolerance of 1e-10, and a slope of 1e-9 between two cell centres already changes the weights of
a direction with one strong neighbour. Differences of coordinates in Float32 (1e-7) give other weights, not less accurate ones. So in `:single` the geometry is computed in `DoubleSingle` (two Float32, 48 bits), and only
the tensor and what is multiplied by it in Float32. The coefficients then differ from those of `:double` by 1e-7 to 1e-5 of the largest.

**Cells with one or two horizontal faces.** `calc_spdis` divides by `1 − axy·ayx`, which is 0 but for rounding in a cell with one face (not along x or y) or with faces whose normals are in line or in
two opposite quadrants. The result is one rounding error divided by another. All other cells agree with mf6 to 1e-9 (random models, 1e-11 in most). It is reproducible: of 114 such cells of random models (`random_transport`, 12 seeds of DISU and DISV) this many equal mf6's to 1e-9 with

| | DISU (46) | DISV (68) |
| --- | --- | --- |
| our operations before T9.6 | 35 | 37 |
| `dltot·cl1/(cl1 + cl2)` instead of `dltot·cl1·(1/(cl1 + cl2))` (ifort does this to the source) | 42 | 49 |
| and correctly rounded `cos`, `sin` | 45 | 51 |
| and a correctly rounded `atan2` for the normals of DISV | 45 | 67 |
| and sums in two lanes (odd and even connections); 186 DISU cells with three to five faces in 150 seeds | 186 of 186 (144 without) | |

`_spdis_as_mf6!` does this for the cells with a determinant below 1e-6, since the review of T9.6 for every use of the specific discharge: dispersion with and without XT3D, and the saved DATA-SPDIS. Over 175 other random
models (strips, triangles, many excluded cells; 2606 such cells) 2577 equal mf6's (1607 before). The other 29 have one or two faces; the functions of ifort's library are not always correctly rounded, and which one is off was not found out.
What this rests on: the division and the two lanes are the choices of one compiler for one executable (mf6 6.8.2 for Linux); correctly rounded functions are the neutral choice, and no value was fitted to mf6. Repeat the count when the mf6 version changes.

Concentrations, `:double`, flow model in memory, against mf6 (relative):

| | Models | Before | After |
| --- | --- | --- | --- |
| XT3D (`random_transport`, without NEWTON) | 72 | 1e-2 or less | 1e-10 or less in most, 1.3e-7 at most |
| XT3D_OFF, DISV and DISU, strips, triangles and many excluded cells (budgets too) | 152 | median 2.2e-4, largest 0.38; 143 above 1e-10, 83 above 1e-4 | median 5.6e-12, largest 0.027; 10 above 1e-10, 2 above 1e-4 |
| the same in `:single` | 152 | 84 above 1e-4 | 4 above 1e-4 |
| a DISU row of equal cells with ANGLDEGX 180 (`reversed_row_transport`), where every cell is such a cell, with and without XT3D | 1 | 8.4e-14: here our operations happened to round as mf6's | 8.4e-14 |

`:mixed` is as `:double`. None of the 152 models is further from mf6 than before (by more than a factor 2 and above 1e-10; `:single` 1e-5).
mf6 against itself with the vertices moved by 1e-15: up to 4.9e-2. mf6's transport with our flows from files: 2e-13 or less from ours.

**Random models** (`random_transport`, 90 cells, mf6 6.8.2; largest concentration / budget difference):

| | Models | `:double` | `:single` |
| --- | --- | --- | --- |
| mf6's flows, UPSTREAM and CENTRAL (`:mixed` as `:double`) | 142 / 248 | 2.4e-12 / 7.9e-13 | 201 below 1e-5, 7 above 1e-4 (7.8e-4), 17 do not converge |
| without ADV | 36 | 3.3e-12 / 3.3e-12 | 2.6e-4 (1 above 1e-4) |
| sorption and decay | 43 | 8.1e-13 / 4.6e-13 | 1.7e-4 (2 above 1e-4) |
| flow model in memory, confined and convertible | 72 | 1.3e-7 / 9.7e-7 | 6 above 1e-4 (0.029), 1 does not converge |
| REWET, flows from files and in memory | 48 | 1.3e-7 / 9.7e-7 | 4 above 1e-4 (5e-4) |

NEWTON models in memory differ by up to 0.1 (one 0.7) because of the flows of their dry cells, as with XT3D_OFF, and as mf6 from itself with a well 1e-13 stronger.

**XT3D_RHS** iterates `A_direct·c = b − A_cross·c_old`, so it converges only where the spectral radius ρ of `A_direct⁻¹·A_cross` is below 1. In 36 random models (`:double`, DIS, DISV and DISU, confined and convertible, seeds 1 to 6) ρ was above 1 in some step of
10, which all diverged there (`ConvergenceError`), and 0.94 or less in every step of the other 26, which all converged to within 2e-10 of XT3D without it. That is a property of the method, not of the closures or the solver. Shorter steps lower ρ: 0.005 to 0.3 in the first steps, of 5 days.

**What is left in `:single`.** Two thirds of the models that do not converge are NEWTON with CENTRAL (as without XT3D). The others are DISV cells whose neighbours lie nearly in line: `1/√(1 − cos²)` makes cross coefficients up to 1000 times the direct one
(46,000 against 50). The rounding of the concentrations counts 1000 times as much in the residual. Strips one cell wide on DISV with mf6's flows: `:single` 2e-5 to 1.8e-3 off (1.2e-2 for one on DISU), where mf6 with input rounded to Float32 changes by 7e-7 to 5e-4.
The Float32 coefficients are not the cause: `:double` with the coefficients rounded to Float32 is within 2e-5 on the same models (1e-6 in most). A concentration with a compensation term (`c + c_low`) would help, but the row tolerance of the solver
(`|a_nn|·eps32·max|c|`) has the same factor 1000, so it needs a change there too.

**Cost** (RX 7800 XT, UPSTREAM, transient flow in memory, so new coefficients and a new matrix in every step; median of 10 steps in ms, memory in MiB of the transport model / its solver):

| Cells | Preset | Option | Step | Outer / inner | Coefficients | Matrix | Residual | Entries of the matrix | Colours | Memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 266,513 | `:mixed` | XT3D_OFF | 5.7 | 2.0 / 9.8 | 0.4 | 0.2 | 0.2 | 1.8 M | 2 | 120 / 91 |
| | | XT3D | 82.6 | 2.0 / 6.0 | 12.9 | 6.0 | 1.2 | 6.3 M | 12 | 334 / 202 |
| | | XT3D_RHS | 30.6 | 4.5 / 25.0 | 12.8 | 1.7 | 1.2 | 1.8 M | 2 | 200 / 91 |
| | `:single` | XT3D_OFF | 3.8 | 2.0 / 9.0 | 0.1 | 0.2 | 0.1 | | | 76 / 79 |
| | | XT3D | 69.2 | 2.0 / 6.0 | 5.3 | 4.9 | 1.0 | | | 235 / 191 |
| | | XT3D_RHS | 17.5 | 4.5 / 22.9 | 5.4 | 1.2 | 1.0 | | | 118 / 79 |
| 998,560 | `:mixed` | XT3D_OFF | 21.4 | 2.0 / 10.6 | 1.3 | 1.7 | 0.8 | 6.8 M | 2 | 447 / 342 |
| | | XT3D | 367.9 | 2.0 / 6.5 | 46.7 | 20.1 | 5.0 | 23.5 M | 12 | 1242 / 753 |
| | | XT3D_RHS | 123.7 | 5.4 / 33.3 | 45.8 | 6.7 | 5.0 | 6.8 M | 2 | 745 / 342 |
| | `:single` | XT3D_OFF | 14.5 | 2.0 / 9.9 | 0.6 | 1.1 | 0.6 | | | 282 / 296 |
| | | XT3D | 323.1 | 2.0 / 6.2 | 19.9 | 17.3 | 4.3 | | | 874 / 711 |
| | | XT3D_RHS | 77.8 | 5.4 / 31.8 | 19.9 | 5.6 | 4.2 | | | 441 / 296 |

Half of the step with XT3D is the factorisation of the MC-ILU0 preconditioner with 12 colours (266,513 cells, `:mixed`, measured with a synchronisation around each part: 42 of 84 ms; applying it 10, SpMV 9, coefficients
and flows of the step 13, matrix and residual 7). Jacobi needs 15 inner iterations instead of 6, but the step takes 47 ms instead of 84.
Since the review of T9.6 the factors are kept when the matrix and the scaling are those of the previous setup: the second outer iteration of a linear step no longer factorises. The table is from before that. Again, with steady flow in memory,
266,800 cells, whole step (flow model too): `:mixed` 86 to 65 ms, `:single` 69 to 48 ms, and with XT3D_OFF 8.1 and 5.9 ms as before; 998,118 cells, `:mixed`: 382 to 269 ms. The concentrations are bitwise the same. Steady flow costs as much as transient flow, because the
flows, and so the coefficients and the matrix, are updated in every step; with flows from files that do not change, and a constant step length, the first
factors serve all steps: 265,690 cells, `:mixed` 57 to 21 ms per step, `:single` 50 to 14 ms.

## Immobile domains (T9.9)

**Freundlich in `:single`.** The Kd of mf6's immobile domain, Kf·((c + ε)^(a − 1) − ε^(a − 1)), is negative for a < 1. In ist03b (Kf 0.1, a 0.7, ε 6.6e-8) the divisor f of the balance passes through 0 at cim = 3.0e-9, a concentration
at the front of the solute. The first version was 0.61 off there (immobile, relative; 6e-3 mobile). Tried on ist03b, immobile concentrations against the run without the change:

| Change | Immobile |
| --- | --- |
| `:double`, c rounded to Float32 after each solve | 5e-8 |
| `:double`, k and s of the exchange in Float32 | 2e-8 |
| `:double`, cim in Float32 | 2e-6 |
| `:double`, noise of 6e-8·max c in c | 0.12 |
| mf6, transport input rounded to Float32 | 7e-6 |
| mf6, closures 10, 100, 1000, 10000 times larger (1e-10 to 1e-7) | 9e-6, 9e-5, 0.45, 0.61 |

So Float32 is accurate enough, but not the floor of OUTER_DVCLOSE, eps·max c: the first difference is an error of 2e-8 in a cell that should have 5e-12. With floors 100 times smaller (`SENSITIVE_CLOSURE`, only for a < 1) `:single` has
3e-6 mobile, 9e-5 immobile, 3e-4 sorbed, 2e-6 budget, in 1625 outer iterations (`:double` 755). The other floors stay because outer iterations of `:single` rarely get that far: after 3 iterations without a smaller correction the usual floor holds again, and
after 10 `LIMITER_CYCLE`.

**One term for all domains.** The k of several domains with a < 1 and the storage nearly cancel (17082 − 8532 − 8375 in one cell). Their separate products with c left rounding of 1 to 7 times OUTER_DVCLOSE, a cause of the `ConvergenceError`s in `:single`. `ImmobileTerm`
adds the domains with the concentration relative to that of one of them. 134 models (sweep of the implementer, seeds 1 to 18), `:single`: 11 failed, now 4 (dry NEWTON cells with CENTRAL, and cycles of the zero-order limit).

**Rounding of the mf6 executable, `:double` and `:mixed`.** Three expressions are mostly rounding in some models. ModflowGPU now evaluates them as the executable (Intel Fortran) does; errors against mf6 with mf6's flows from files:

- Freundlich, a > 1, small Kf: ε up to 1e17, so S is a few units in the last digit of ε^a. The source has Kf·(c + ε)^a − Kf·ε^a; the executable computes Kf·((c + ε)^a − ε^a). Two of 204 random models went from 1.0e-2 and a `ConvergenceError` to 4e-11. The device's own `pow` has other
  last digits: 7e-10 and 6e-4 (sorbed) on rocm for one of them.
- `hcof = d9²/f − d9` of an immobile domain with a large ZETAIM (tested to 1e7): the exact form d9·g/f was 1e-8 to 4e-7 off, mf6's form with the products in the order of `get_ddterm` is below 1e-11. With the flow model in memory up to 4e-8 is left, from
  the last digit of the saturations.

`:single` keeps the exact forms.

**Sweeps** against mf6 with closures of 1e-9, on the CPU: models that do not converge, and models above the limit (1e-8, 1e-7, 1e-4; concentrations, immobile and sorbed concentrations).

| | `:double` | `:mixed` | `:single` |
| --- | --- | --- | --- |
| Sweep of the implementer, seeds 1 to 27, 198 models | 0, 8 | 0, 8 | 3, 9 |
| Sweep of the review, 204 models (one to four domains, ZETAIM 1e-12 to 1e7, VOLFRAC to 0.99, small POROSITY, long steps, XT3D, SSM, SRC, CNC, REWET) | 2, 19 | 2, 11 | 6, 36 |

The 8 all have zero-order decay (`:double` and `:mixed` have 7 in common); mf6 against itself (initial concentrations times 1 + 1e-14, closures halved or doubled, ILUT, RCM) moves as far on each of those of `:double`. ModflowGPU often ends on exactly the result of one of these runs, so it is not to one side.
In the second sweep the two failures (NEWTON flow with TVD and UTVD) are the same without IST6 packages. Differences of the concentrations above 1e-7 are 7 models with NEWTON flow in memory and dry cells, and one with concentrations of 1e-23; sorbed concentrations of four others are up to 6e-6 off.

## When `:auto` changes the preconditioner (T9.23)

**Start of a stress period with AMG.** Each period started with `:mc_ilu0` again and lost 100 iterations when it needed AMG. Now the 1, 2, 4 and then 8 periods after one whose first solve needed AMG start with it (`AmgStart`).
Box of 998,560 cells, RX 7800 XT, ms per period start (before / after; `:mc_ilu0` is tried again in periods 3 and 6 or 2 and 5):

| | `:mixed` | `:single` |
| --- | --- | --- |
| 8 steady periods of 1 step | 264–271 / 194–200 (265 where `:mc_ilu0` is tried) | 207–230 / 151–174 (218) |
| the first of 30 daily steps, periods 3 to 8 | 240–248 / 170–176 (246) | 201–214 / 148–158 (213) |

Periods of convertible cells gain less: `:mixed` 404–474 / 350–401 (`:single` with drying cells changes at INNER_MAXIMUM only, unchanged). The synthetic global model and the Indus have the same iterations and times as before (global, `:mixed` / `:single`: first step 3.2 → 3.1 and 1.3 → 1.3 s,
daily step 216 and 92 ms, 4.0 and 2.8 GiB; Indus: 6.2 s with compilation and 0.05 s, 3 and 1 ms). Peak memory of the box is as before (0.80 and 0.63 GiB).

**Steps that fail on what is not linear.** In the random models of the sweep below 573 transport steps failed with every inner solve solved (limiter, sorption, zero-order decay, XT3D_RHS), in 1 of them one of the other tries converged (`:mixed`, the
third). mf6 fails in the same steps. Flow steps that failed with unsolved inner solves were mended by the repetition (3 of 3); nothing changed for those. Now a simulation repeats such a step with everything until that has failed once, then only with `:ilu0` and the closures of
IMS (the last of the tries before), and does not keep `:ilu0` after a step that fails.

Why still once (review): with CONTINUE the run goes on from the iterate that a failed step leaves, and that of `:ilu0` is the closest to what mf6 goes on from. 189 random models of 6 periods with CONTINUE that mf6 does not solve in some step (TVD, UTVD, Freundlich, Langmuir, zero-order decay; XT3D in half),
concentrations against mf6's own run, compared with the version before; further or closer: by a factor of 2 and above 1e-6 (relative):

| | `:double` | `:single` |
| --- | --- | --- |
| Not repeated: further / closer | 8 (one 1.0e-5 to 0.22) / 2 | 4 (one 1.4e-5 to 0.22) / 2 |
| Repeated once with `:ilu0`: further / closer | 3 / 1 | 1 / 1 |
| Repeated tries, before / not repeated / once | 1159 / 227 / 542 | 1194 / 244 / 557 |

998,560 cells, XT3D_OFF, every step stalls, CONTINUE, seconds per step (before / after; not repeated it would be 3.1 and 1.9 s with TVD, 1.2 and 0.8 s with Freundlich):

| | `:mixed` | `:single` |
| --- | --- | --- |
| TVD, steps of 500 days, OUTER_MAXIMUM 200: first step (with compilation) | 54 / 54 | 46 / 46 |
| – next steps | 43.9 / 22.4 | 37.3 / 18.9 |
| Freundlich and zero-order decay, steps of 250 days, OUTER_MAXIMUM 100: first step (with compilation) | 22 / 22 | 18 / 18 |
| – next steps | 20.6 / 10.5 | 17.8 / 8.9 |

**Cycles of the limiters in `:single`.** `LIMITER_CYCLE`: when the largest correction has not become smaller for 10 outer iterations (at OUTER_MAXIMUM: in the last one, so iterations that still converge are not accepted), OUTER_DVCLOSE is at least 5 eps·max|c| instead of 1. Random models against mf6 (`random_transport`, seeds 1 to 40, closures of 1e-9,
500 outer iterations, TVD and UTVD, own and mf6's flows, 264 runs): 30 did not converge, now 1 (its flow model). Of the 234 that converged before, 232 give bitwise the same and none is worse; the 29 others are within 5.5e-7 (concentrations) and 1.1e-5 (budgets) of mf6.

**XT3D: Jacobi first.** The factors of a dozen colours cost as much as 15 to 40 iterations with Jacobi, also now that they are kept within a step. So in `:mixed` and `:double` the solves start with Jacobi, and `:mc_ilu0` takes over for the rest of the period when a step needs
more than 20 iterations, plus 10 per outer iteration after the first (`JACOBI_ITERATIONS`, `JacobiStart`). Median ms per step of 10 (review, 998,560 cells: 10 × 316 × 316 of 50 m by 50 m by 10 m, `:mixed`; flow in memory; K varies by exp(σ = 1); before / after):

| Scheme, flow | Dispersivity, m | Step, days | ms |
| --- | --- | --- | --- |
| UPSTREAM, steady | 10 | 10 | 355 / 157 |
| | 200 | 10 | 367 / 232 |
| | 10 | 100 | 378 / 252 |
| | 200 | 100 | 317 / 316 |
| | 10 | 1000 | 431 / 431 |
| | 10 | 20,000 | 1211 / 1212 |
| UPSTREAM, transient | 10 | 10 | 340 / 258 |
| | 10 | 1000 | 465 / 467 |
| TVD, steady | 50 | 10 | 1264 / 624 |
| | 200 | 30 | 410 / 411 |

`:mc_ilu0` took over in the rows with the same time; the step in which it does takes 80 to 120 ms more (6 periods of 3 steps of 100 days, 200 m: that was in periods 1, 3 and 6). The factorisation varies: the same step of the version before takes 257 or 355 ms.
Jacobi alone would take up to 1.7 times as long in some of these rows. Peak memory is the same (2.5 GiB with 1M cells). Chebyshev was not faster than `:mc_ilu0` in `:mixed`.

Jacobi needs a tighter goal (`JACOBI_GOAL`: 0.001 times the closures and 1e-6 of the first residual). With that of `:mc_ilu0` (0.05 and 0.1) four XT3D models with loose closures got worse: concentrations against tight mf6, `:mixed`

| Model (seed of the sweep) | mf6 | before | 0.05, 0.1 | 0.01, 0.01 | 0.005, 0.001 | 0.001, 1e-4 |
| --- | --- | --- | --- | --- | --- | --- |
| 209 | 1.7e-2 | 1.2e-5 | 5.7e-3 | 2.9e-4 | 2.7e-5 | 1.1e-5 |
| 261 | 9e-9 | 9e-9 | 3.0e-6 | 3.9e-7 | 2.9e-7 | 9e-9 |
| 42 | 1.4e-2 | 1.4e-2 | 3.2e-2 | 1.4e-2 | 1.4e-2 | – |
| 299 | 3.5e-3 | 3.4e-6 | 1.4e-5 | 3.4e-6 | 3.4e-6 | – |

Other models (review; 288 of up to 4300 cells that mf6 solves, own closures loose, mf6 with closures of 1e-10 as reference: XT3D on DIS and DISV, dispersivities that vary by a factor 100, layers down to a thousandth of the cell size, excluded cells,
steps up to 30 travel times, concentrations of 1e-10 to 1e5, a small signal on a large background). Models that are more than twice as far off as with `:mc_ilu0` alone, `:mixed`:

| Goal | Concentrations / budgets | Largest ratio | Inner iterations per step, 1M cells (100 days, 10 m / 10 days, 200 m) |
| --- | --- | --- | --- |
| 0.001, 1e-4 | 5 / 6 | 330 (1.4e-8 to 4.6e-6; mf6 1.7e-7) | 22 / 21 |
| 0.001, 1e-5 | 4 / 6 | 14 (1.4e-8 to 2.0e-7) | |
| 1e-4, 1e-5 | 3 / 4 | 14 | |
| **0.001, 1e-6** | 1 / 2 | 5.5 (2.3e-5 to 1.3e-4) | 26 / 24 |
| 1e-4, 1e-6 | 1 / 2 | 5.5 | |

The model that is left (TVD) stops an outer iteration earlier, as mf6 does: it is now 1.7e-6 from mf6's run with the same closures (1.1e-4 before). In a TVD model with COMPLEX closures 1e-4 gave 8.0e-4 to 1.7e-3, 1e-6 the 8.0e-4 of before.

*Not in `:single`.* It was as much faster there (998,560 cells: 230 to 132, 239 to 184, 240 to 188 ms), but not as robust:

- The goal of INNER_DVCLOSE stops at the rounding of the concentrations. With Jacobi that left concentrations 3.4e-6 and budgets 2.6e-5 off in dsp02a, which has 4e-8 and 5e-7 with `:mc_ilu0`. With 0.01 times that floor they are as before.
- Two of the 217 models of 90 cells (DISV) that converged before then failed, also when the failed step was repeated without Jacobi. In those steps the number of outer iterations is chance, with `:mc_ilu0` alone too: with
  the concentrations at the start of the step changed by 1e-7 to 1e-6 (relative, 48 runs per model) it is 3 to 50 of at most 50 and 8 to 100 of 100, and 1 run of each fails. That is the stall of XT3D in `:single` described above (T9.22).

A step that does not converge is repeated without Jacobi before anything else, and where steps are not repeated (adaptive periods, MXITER above 1, a loop over `solve`) Jacobi is not used.

**Sweep.** 543 random models per preset that mf6 converges on (flow and transport; confined, convertible, NEWTON, REWET; exchanges, ATS, several periods, MXITER above 1; sorption and decay; UPSTREAM, CENTRAL, TVD, UTVD; XT3D; strips, sections, boxes, plan views; ordinary and loose
closures), on the CPU, against mf6 with tight closures and against the version before. Off: an error above 1e-3 and 10 times that of mf6 with the same closures.

| | `:double` | `:mixed` | `:single` |
| --- | --- | --- | --- |
| Do not converge, before / after | 1 / 1 | 1 / 1 | 8 / 8 |
| Off, before / after | 9 / 9 | 9 / 9 | 22 / 22 |
| Worse than before by a factor of 2 | 0 | 0 | 1 (0.098 to 0.196, where mf6 is 0.97 off) |
| Better by a factor of 2 | 10 | 8 | 8 |
| Bitwise the same | 364 | 362 | 473 |
| 182 models that mf6 does not solve: do not converge, before / after | 157 / 157 | 155 / 155 | 154 / 153 |
| Repeated tries, all models | 1057 / 406 | 1041 / 399 | 1051 / 420 |

The table is from before the review: with the goal of 1e-4 for Jacobi and without the last repetition with `:ilu0`. No model that converged before fails now. Of the models that do not converge two ended further from mf6's own failed run (2.0e-3 to 5.5e-3 in `:double`, 0.048 to 1.7 in `:single`): there the last iterate is what is left of a cycle.

**Sweep of the review**, other models, before / after, against mf6 with tight closures. *A*: 358 of the kind of the table of the goals above, 85 % XT3D, all schemes, sorption and decay, REWET and NEWTON. *B*: 400 of 6 periods with CONTINUE, where TVD, UTVD, sorption or zero-order decay often stall (189 fail in mf6).
*C*: 90 of 90 cells, 60 with mf6's flows from files. *D*: 159 of the first sweep with new seeds (exchanges, ATS, MXITER, REWET, many periods). Worse: more than twice as far off in concentrations or budgets, and above 1e-9 (`:single` 1e-5); only where mf6 converges.

| | `:double` | `:mixed` | `:single` |
| --- | --- | --- | --- |
| A: do not converge | 3 / 3 | 4 / 4 | 9 / 8 |
| A: worse / better | 2 / 8 | 2 / 8 | 1 / 3 |
| B: do not converge, models that mf6 does not solve | 70 / 70 | 71 / 71 | 70 / 69 |
| B: worse / better, models that it solves | 1 / 3 | 2 / 1 | 0 / 2 |
| C (53 models): worse / better | 0 / 6 | 0 / 7 | 0 / 0 |
| D: do not converge; worse / better | 13 / 13; 0 / 2 | | 14 / 14; 0 / 1 |

In A the errors that grew stay below those of mf6 with the same closures in `:double` and `:mixed` (1.3e-4 at most). In B two models that need one outer iteration per step, with COMPLEX closures, went from 3.7e-3 to 1.8e-2 and from 7.9e-3 to 1.7e-2 in `:mixed`; `:double` went from 1.9e-2 to 5.0e-3
and stayed at 5.7e-3 there, and mf6 is 3.1e-2 and 1.0e-2 off. In `:double` one with TVD, Freundlich and REWET went from 4.8e-3 to 1.1e-2, where the version before has 8.9e-3 in `:mixed` and 9.7e-3 with `:ilu0`. Such closures leave that much to chance.

## The decision path of `:auto` (T9.25)

(The path is that of T9.22; the measurements below the table are of T9.25.)

Six cards (T9.18 to T9.23) changed which preconditioner solves what. This is the whole path; the sections of those cards tell how it got there.

| Where | Flow | Transport |
| --- | --- | --- |
| Starts with | `:mc_ilu0`; `:tridiagonal` on rows of cells; `:amg` when the period before needed it in its first solve (`AmgStart`) | `:mc_ilu0`; `:tridiagonal` on rows; `:jacobi` for matrices with the XT3D neighbours (not in `:single`, adaptive periods or with MXITER above 1) |
| An inner solve goes on to | `REPLACED_ILU0_GOAL` (0.05 times the closures of IMS, a tenth of the first residual; the last solve of a step: `LAST_SOLVE`, T9.22), also with a preconditioner that the user chose and `:tridiagonal` | the same; `:jacobi`: `JACOBI_GOAL` |
| Another one takes over (`takeover`) when | the goal is not reached in 100 iterations or INNER_MAXIMUM | the goal is not reached in INNER_MAXIMUM, with `:amg` in 100 iterations; from `:jacobi` after about 20 iterations |
| In this order, each once per time step | `:mc_ilu0`, `:amg`, `:mc_ilu0`; `:ilu0` only where the others have not reduced the residual to a tenth; `:tridiagonal`, `:mc_ilu0` | `:mc_ilu0`, `:amg`, `:ilu0`; `:tridiagonal` only |
| When none gets there | the one with the smallest residual counts and stays; the solve has converged if it meets the closures of IMS (`:accepted`), with vectors in Float32 only if the residual is also below a fiftieth of the largest one at the start of a step. In `:single` the ones that take over have BiCGSTAB, also with CG in the IMS file (T9.22) | the same |
| The next steps of the stress period start with | the one that took over last | the same |
| The step does not converge in OUTER_MAXIMUM | repeated once from its start, as MF6 solves it: `:ilu0` alone, closures of IMS; accepted if `_confirmed!` (after solves with `:jacobi` first repeated without those; a step that started with `:ilu0`, because the one before needed the repetition, first with the default) | the same |
| Where (T9.11) | in `run`, `do_time_step` and a loop over `solve` of the user (the last call does it); adaptive periods: before the step gets shorter; MXITER above 1: in every pass. Not with a preconditioner that the user chose, or after `set_value` between the calls of `solve` | the same |

Before T9.25 transport had `:ilu0` only, which handed back to `:mc_ilu0`, and a failed step was repeated up to three times: with the other preconditioner and all of the above, then with each of the two alone and the closures of IMS. In transport 120 and 184 (nearly
steady sections) the last of these tries (`:mc_ilu0`, closures of IMS) was accepted with concentrations 29 and 83 % off.

**The options for transport**, on 51 nearly steady sections (the family `sections` of the sweep tool, seeds 1 to 110) and 213 models of the family `transport` (seeds 1 to 380; UPSTREAM, CENTRAL, TVD, UTVD, XT3D, sorption, decay, IST6, ATS, NEWTON, strips and rows) that mf6 solves. WRONG and stopped
as in docs/dev/test_suite.md, seconds of the engine in 7 processes on the CPU (compilation included):

| After `:mc_ilu0` | sections `:double` | sections `:mixed` | transport `:double` | transport `:mixed` |
| --- | --- | --- | --- | --- |
| `:ilu0`, back to `:mc_ilu0` (before) | 4 WRONG, 494 s | 5 WRONG, 126 s | 5 WRONG, 684 s | 3 WRONG, 2 stop, 178 s |
| `:ilu0` | 1 WRONG, 397 s | 4 WRONG, 101 s | 3 WRONG, 714 s | 2 WRONG, 2 stop, 165 s |
| `:amg` | 0, 335 s | 0, 75 s | 2 WRONG, 5 stop, 940 s | 1 WRONG, 5 stop, 401 s |
| **`:amg`, then `:ilu0`** | 0, 336 s | 0, 72 s | 2 WRONG, 652 s | 1 WRONG, 2 stop, 121 s |
| `:ilu0`, then `:amg` | 1 WRONG, 345 s | 2 WRONG, 80 s | 2 WRONG, 698 s | 1 WRONG, 2 stop, 140 s |

- The models that are left with the choice are 210 and 310: the outer iterations stop at a loose OUTER_DVCLOSE as in mf6 (1.99e-2 with a limit of 1.97e-2, and a flow model 0.058 m off where mf6 changes its own result by 0.052 m). They are not in the standard set.
- The two that stop are 66 (below) and 330 (MXITER, TVD, Langmuir, XT3D: a later pass over the solutions does not converge; before too).
- Against the version before no model is more than twice as far off, and 49 of 51 sections and 25 of 213 transport models are more than twice as close (`:double`). The errors of the sections were 0.8 times those of mf6 (geometric mean), and are 1e-4 times.
- MF6's ILU0 is not enough in itself: it stops at the closures of IMS too, and mf6 has ILUT for COMPLEXITY COMPLEX and MILU0 for MODERATE.

**The repeated step.** 420 random models with REWET (736 runs in `:double` and `:mixed` of models that mf6 solves): all converge with the three tries of before, with the takeover and `:ilu0`, and with `:ilu0` alone, in 453, 599 and 399 s. One of them needs the repetition. Of the runs that mf6 fails 40, 37 and 37 converge.
So one try is enough, and it is the one that is closest to MF6; it also replaces the rule for steps that fail on the limiter or sorption (T9.23), which ended with this same try.

**Is the result of that try accepted too easily?** `:ilu0` with the closures of IMS stops as early as mf6 does, and with some closures that is anywhere (the table below: heads up to 957 m off, where mf6 itself is up to 929 m off). So when it has converged, `_confirmed!` solves the equations of
the final heads or concentrations further, with `:amg` and else `:ilu0`, up to `REPLACED_ILU0_GOAL`. The change is the distance to the solution of the current equations. Measured in the review with every step of 640 other random models solved by
`:ilu0` with the closures of IMS (`:double`): where the heads are off, the change is the real error to two digits. So the change is also the cure:
- When it is above OUTER_DVCLOSE and 1 mm (1e-3 of the largest concentration), it is applied and the equations are solved again, up to 5 times (`CONFIRMED`). Rejecting such results instead, as this card did first, was wrong in 60 of 70 cases: mf6 itself is as far off there.
- Not where a cell could dry or rewet: cells could start doing that again. Such a result stays as it is.
- The step has converged if the last change is at most 10 times OUTER_DVCLOSE, for concentrations also at most 1 % of the largest one (with OUTER_DVCLOSE 0.1 and concentrations of 1 the closures say nothing: 84 % off was accepted). With REWET the limit is 100 times: in 228 models with REWET
  (456 runs) all 47 results between 10 and 160 times OUTER_DVCLOSE were as good as those of mf6. Transport 1438, which the first version stopped, converges.
- Else the step has not converged, and the result of the try is put back. The saturations and the rates of zero-order decay are always those of the last iteration, as in MF6: the budget and the transport model read them.

**Closures that are met without solving anything** (review). Flow with COMPLEXITY COMPLEX (INNER_DVCLOSE and INNER_RCLOSE 0.1) can meet them in the first iteration, in which the heads change by 1e-5 m, while they are thousands of metres off. When neither `:mc_ilu0` nor `:amg` got to the goal, that iterate was accepted: two layered sections of 78 × 12 and
54 × 30 cells had heads 9010 and 3260 m off in `:mixed` without a message, also before T9.25. Now `:ilu0` solves such a system too when the residual is still above a tenth of the first one (0.003 m off, mf6 0.2 and 0.7 m). In 1292 runs of random models 12 steps ended with an accepted solve, so this costs nothing elsewhere.
In `:single` none of the three may get there (section 99: residual 0.046 → 0.051); then the solve has not converged, and the step stops with a message that names `:mixed`.

**A preconditioner that the user chose** now has the goal too (T9.21 left it with the closures of IMS, for the same bits as before). 234 models (30 sections, 87 transport, 117 flow; `:double`), closures of IMS → with the goal:

| | WRONG | does not converge |
| --- | --- | --- |
| `:mc_ilu0` | 33 → 7 | 21 → 29 |
| `:ilu0` | 9 → 3 | 6 → 7 |
| `:amg` | 3 → 1 | 10 → 10 |

What stops now was wrong before, or at the edge. `:auto` solves all of them.

These numbers are of a version before the kept iterate (below). With it transport 24 had heads 6 km off with `:mc_ilu0` again: the closures are met in the first iteration (above), and no other preconditioner takes over. So a flow solve with a chosen preconditioner
that ends with only the closures met has not converged while the residual is above a tenth of the largest one at the start of a step of the period (`OuterState.residual0`; a later step can start with its solution). Measured with that (review), sections, transport and flow, seeds 1 to 34 (102 models, `:double`), main → now:

| | WRONG | does not converge | agreed on main and not now |
| --- | --- | --- | --- |
| `:mc_ilu0` | 12 → 2 | 8 → 11 | stops: sections 20 |
| `:ilu0` | 3 → 1 | 0 → 2 | stops: transport 24 (heads 93 m off on main), 34 (mf6 stops with closures × 0.5); WRONG: transport 29 |
| `:amg` | 1 → 1 | 3 → 4 | stops: transport 34 |

Left as WRONG: flow 11 (heads 0.05 m) and sections 31 (459 m, mf6 413 m) with `:mc_ilu0`; transport 29 with `:ilu0` and `:amg` (with `:amg` on main too): one cell is dry that is not in mf6; probably it dries one ATS step earlier or later (not examined).

**The limit of 100 iterations for `:amg`** (as for flow): on a steady system of 1M cells that it does not solve, 1000 iterations cost more than `:ilu0`. With it and the goal also for `:ilu0`, the final version, on the same models as the first table:
sections 0 WRONG, 341 and 74 s; transport `:double` 2 WRONG and 1 stop, 695 s; `:mixed` 1 WRONG and 2 stop, 127 s. The new stop is 330 in `:double`: all its linear solves converge, the outer iterations stall at the edge.
Without the goal for `:ilu0` it does not stop, but one section is then undetermined and two or three are more than twice as far off as mf6; with it none is.

**A solve that gets worse on its way to the goal** (transport 66, `:mixed`; the diagonal of the flow matrix spans eight orders of magnitude). BiCGSTAB met the closures of IMS, went on to the goal and diverged: the residual rose from 6e-5 to 13, with corrections of 16 m, and that iterate was
accepted because the closures had been met before. Now the solver keeps the iterate that met them first (`KrylovSolver.saved`, one more vector) and returns it when the last one does not meet them and has a larger residual (vectors in Float32 have the rule of T9.17 instead). The
hierarchy of `:amg` is also not rebuilt any more, and the system solved again, after a solve that only STRICT ended: that is a solved system. 66 now runs to the end.

**Cost** on rocm, `:mixed`, 1M cells, ms of the first and of the next steps and GiB, before → after. Models that do not switch take the same iterations and time:

| Model | first | next | memory |
| --- | --- | --- | --- |
| plan view, UPSTREAM | 1120 → 1135 | 18.7 → 18.8 | 1.44 → 1.46 |
| box, TVD | 1496 → 1489 | 83.7 → 83.8 | 1.71 → 1.73 |
| section, UPSTREAM | 1117 → 1063 | 42.3 → 42.4 | 1.42 → 1.43 |
| box, flow only | 1252 → 1266 | 19.4 → 19.2 | 0.78 → 0.79 |
| plan view, nearly steady transport (switches) | 5586 → 7033 | 3980 → 4615 | 1.54 → 1.74 |
| box, nearly steady transport (switches) | 4235 → 3648 | 1949 → 4156 | 1.81 → 2.05 |

The last two solve further than before (the goal, also with `:ilu0`). A nearly steady section of 1M cells takes more than 10 min for 3 steps on both: `:ilu0` has 10,099 levels there.

Time against accuracy (review; other models than above, rocm, 1M cells, two runs of each engine at the same state of the machine, one for CENTRAL): ms of the first step | the next steps, and the largest error of the concentrations against a run with tight closures, relative to the largest one.

| Model | Preset | main: ms | error | T9.25: ms | error |
| --- | --- | --- | --- | --- | --- |
| box, nearly steady, UPSTREAM | `:mixed` | 3183 \| 308 47 58 | 1.4e-2 | 3369 \| 160 112 110 | 9.4e-6 |
| | `:double` | 2895 \| 334 53 53 | 1.1e-2 | 3037 \| 186 131 117 | 9.4e-6 |
| plan view, nearly steady, UPSTREAM | `:mixed` | 4921 \| 3627 59 59 | 1.5e-3 | 1511 \| 52 25 25 | 5.0e-6 |
| | `:double` | 4955 \| 6764 62 62 | 4.8e-3 | 1373 \| 65 30 30 | 5.0e-6 |
| box, steady, CENTRAL | `:mixed` | 2904 \| 1665 48 69 | 1.3e-3 | 3443 \| 165 134 82 | 2.3e-5 |
| plan view, steady, CENTRAL (`:amg` fails) | `:mixed` | 1914 \| 1093 86 60 | 8.0e-4 | 2757 \| 1275 771 402 | 4.3e-6 |

So the steps that got slower are those that main ended 50 to 1500 times further from the solution.

## Variable density (T9.14)

**Form.** With `drel = ρ/ρref − 1` and heads and elevations as offsets from the same `r` (`z' = z − r`), the flow of a connection is that without density plus `c·(ρ̄ − 1)·(h_m − h_n) + c·Δρ·((1 − w)(h_n − z_n) + w(h_m − z_m))`: only differences of heads and heights above the cell, never `ρ·h`. The
errors in `:single` of the same section at elevations of 0 and 4000 m are the same.

**The reference head.** Rule 1 takes STRT for confined cells. The flow of a density problem hangs on head differences of millimetres, and in ex-gwt-henry-a and -b STRT is 35 m while the heads are near 1 m, so all heads had offsets of 34 m (`eps32·34 = 4e-6 m`). In a solution with BUY6 whose first period is steady
state, `r` is now clamped to the range of the boundary heads (`density_head_range`); the first step moves the heads there anyway. Largest error of the concentrations, relative to the largest concentration, first 20 or 30 steps, against mf6:

| Model, `:single` | `r = STRT` | clamped |
| --- | --- | --- |
| ex-gwt-henry-a | 1.6e-2 | 2.4e-6 |
| ex-gwt-henry-b | 1.6e-2 | 1.4e-6 |
| goswami | 1.2e-4 | 2.2e-6 |

**A closed box** (ex-gwt-rotate: steady flow, no boundary at all). The heads are defined up to a level `α/ρ`. The Krylov solver leaves any level: 328 m away in `:double`, 219 to 2000 m in `:single`, where the concentrations were then 3 to 30 % off. The level is taken out of every correction, and the mean out of every
residual (`remove_level!`, `remove_imbalance!`): `:single` 5.2e-5 after 4 steps and 1.5e-4 after 60, `:double` as before (2.3e-7).

**What is left:** heads far from the reference head. In buy_solute_heat the water starts salt with heads of 1000 m, and the heads of the salt water then go up to 1063 m, so the offsets are up to 63 m
(`eps32·63 = 7.5e-6 m`). Its concentrations are 4.8e-3 off in `:single`, with any closures or preconditioner, and 1.3e-7 in `:double` and `:mixed`. It is the resolution of the stored heads and not the
density formula (m, T9.14 review): a `:double` run whose solved heads are rounded to Float32 offsets from 1000 m before the flows are computed is 2.8e-3 off, and noise of 1e-6, 1e-7 and 1e-8 m on these heads gives 2.6e-3,
2.5e-4 and 4e-5. Rounding the concentrations to Float32 gives 3e-8. Only reference heads that follow the solution, or heads in two parts, would help.

## Results that were wrong or stopped where mf6 converges (T9.22)

**Loose closures, every preset.** With an OUTER_DVCLOSE of 0.01 and more, a time step could end with a solve that had only reduced the residual to a tenth, with errors of up to 70 times those of mf6 (flow 3013 and 3135, exchanges 3163 of the sweep). `LAST_SOLVE`: a step whose last correction is
above a tenth of OUTER_DVCLOSE ends only when the residual is below a fiftieth of the first one of the step. Otherwise there is another outer iteration, whose solves go on to a fiftieth, once per step at most. Options that were compared (m): WRONG | stops of the standard set, seeds 3001:3165 and 4001:4045
(630 models) and the 229 REWET models together, and ms of all steps after the first at 1M cells on rocm in `:mixed` (flow with the default closures of MODERATE, transport with those of SIMPLE):

| Solves go on to | `:double` | `:mixed` | box confined | box convertible | plan confined | plan convertible | TVD front | nearly steady transport |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1/10 (main) | 4 \| 15 | 6 \| 16 | 258 | 340 | 112 | 443 | 1745 | 383 |
| 1/20 | 6 \| 14 | 7 \| 13 | 310 | 396 | 127 | 464 | 1747 | 416 |
| 1/30 | 4 \| 17 | 6 \| 15 | 341 | 394 | 135 | 468 | 1752 | 427 |
| 1/50 | 5 \| 14 | 4 \| 15 | 403 | 415 | 145 | 477 | 1802 | 479 |
| 1/50 in the first outer iteration, then 1/10 | – | – | 405 | 422 | 145 | 476 | 1801 | 469 |
| 1/10, and the last solve of every step to 1/50 | – | – | 538 | 573 | 169 | 521 | 1889 | 542 |
| **1/10, and the last solve to 1/50 where the last correction is above 0.1 OUTER_DVCLOSE** | 2 \| 14 | 4 \| 14 | 365 | 394 | 113 | 466 | 1745 | 384 |
| the same, above 0.03 OUTER_DVCLOSE | – | – | 363 | 398 | 125 | 480 | 1735 | 383 |

The error at 1M cells is 8e-8 m instead of 6e-7 m in the confined box, and the same as on main in the others (`:mixed`). With 1/50 in every solve transport 1014, 1051 and 3015 and flow 3062 became WRONG; all four are sensitive models, below. No model that agrees on main in `:double` or `:mixed` is WRONG or stops now.
Exchanges 3163 remains WRONG: heads 2.2 mm off where the limit is 1 mm, with an OUTER_DVCLOSE of 0.1 m. Its steps end with corrections of 1e-4 m, so only a stricter last solve in every step helps (403 to 538 ms instead of 365 in the confined box).
The direct solve of rows has the goal of a tenth too, and what a solve that met only the closures of IMS must have reached (`_close`) is that goal.

**Float32: the state in two parts.** Nearly all failures of `:single` were rounding in one of these places. None of them needed another rule in the decision path; the older rules that worked around them are gone (below).

| Where | What it did | Now |
| --- | --- | --- |
| The heads and concentrations | A correction is far below the resolution of the head it changes, so the outer iterations cycled; the flow of a conductance of 1e7 was off by 1e7 times 4e-6 m | `Remainder`: the state is `x + low`, updated with the error of the sum. The flows, the budget and the residual use both parts (except the flows of XT3D and ghost nodes with convertible cells, HFB6, TVK or NEWTON, `xvar_flowja!`, which have the Float32 heads as before), and so do the heads and concentrations in the output files and the BMI (`_host_state`) |
| The diagonal of the matrix | `Σ a_nm` rounded: a sink of `eps·a_nn` in every cell. In a nearly steady section that is as much as the recharge, and CG found no solution or one that was kilometres off | `FluxMatrix`: the sum of each row (boundaries and storage) is kept apart, and products are `Σ a_nm·(x_m − x_n) + rowsum·x_n`. The levels of AMG and the tridiagonal solver take their diagonals from it |
| The difference of the references of two cells | Computed in Float32 it was off by as much as the heads | Exact (`_head_difference`) |
| The products in the residual | Terms of a row cancel (large conductances, CENTRAL, XT3D, storage over the step, sinks): the residual was rounding, and the outer iterations a cycle of two states | The error of each product and sum is added, with `fma` (`_add_product`, `_rate_rounding`, `_less_rounding`) |

What follows from that:
- The solve that confirmed a converged step (T9.16, T9.17), the raised INNER_DVCLOSE of a step (T6.0) and the floor of OUTER_DVCLOSE by the size of the heads are gone. In their place a step needs another outer iteration while rounding the correction leaves a residual above
  INNER_RCLOSE (`_rounded_correction_term`), and it has converged when the residual before the solve was only the rounding of the flows in every row (`_above_tolerance_term`); STRICT never passes otherwise.
- `:amg` takes over after 100 iterations in models with cells that can dry too, and their failed steps are repeated in adaptive periods and with MXITER above 1, as in `:double`. The rule for under-relaxed changes that round to nothing (T9.16) is gone.
- A preconditioner that takes over has BiCGSTAB: CG in Float32 does not get to the end in the long sections that need one.
- `LIMITER_CYCLE` holds for every transport model, and its residual need not be within the tolerance. It also holds for flow with NEWTON: `ex-gwf-nwt-p03b` cycled between two states 2.4e-6 m apart, with a floor of OUTER_DVCLOSE of 1e-6 m. `SENSITIVE_CLOSURE` is still needed: without it `ist03b` is 0.6 off instead of 9e-5.
- An error in this list that was found on the way: in a dry NEWTON cell the outflow and the imbalance of the flows cancel, and can be 1e3 times the inflow that sets the concentration (`autotest-henry_nr`); the imbalance term has no rounding now either.
- With NEWTON the matrix has the derivative of the saturation, and multiplies the remainders of the heads. So there the saturation is that of the Float32 head; with both, `ex-gwf-bump-p01a` did not converge. In Picard iterations it has the remainder: a water table 1e-4 m above the bottom and 20 m from its reference has 2 digits without it.

**NEWTON UNDER_RELAXATION** ends a step in which it adjusted a cell, when the changes are small, whatever the solver did (`sln_nur_has_converged`). When our solver finds nothing it returns a correction of zero, and the step ended there: `ex-gwf-bump-p01a` with `:amg` in `:single`, 0.09 m off without a message.
Such a solve no longer counts (every preset).

**Rows that only met the closures.** A solve in Float32 that ends with only the closures of IMS met counts when its residual is below a fiftieth of that at the start of the step (`OuterState.residual0`), the rule that T9.25 has for a chosen preconditioner in every preset. Without it sections 4040 was WRONG and transport models with CENTRAL
38 % off; with the rule of T9.25 for Float32 (never) models stop that are right.

**Result**, all sweeps of the standard set and new seeds: docs/dev/test_suite.md. The two parts leave `:double` and `:mixed` bitwise as they are (994 of 994 runs of the standard set, m).

REWET models (229 seeds of `flow` and `transport`, those of T9.21 and T9.25 that dry or rewet), main → now (m): `:double` 138 → 139 agree, 4 → 4 stop, 1 → 0 undetermined; `:mixed` 139 → 139, 4 → 4 and one over the time limit in both; `:single` 127 → 137, 8 → 2 WRONG, 9 → 5 stop.

Models with ATS that were WRONG in `:single` (the sweep of T9.10; largest error of the concentrations): seed 156 5.9e-4 → 1.7e-5; seed 3 infinite → 2.4e-4; seed 95, zero-order decay at zero concentration, 2.7e-3 → 2.7e-3 (mf6 with input × (1 + 1e-15): 1.8e-4) (m).

**Cost** on rocm, 1M cells: ms of the first step | the next ones, and the largest error of heads (m) or concentrations (relative) against a run in `:double` with tight closures, main → now (m):

| Model | Preset | main: ms | error | now: ms | error |
| --- | --- | --- | --- | --- | --- |
| box, confined flow | `:mixed` | 1518 \| 76 34 34 34 34 34 13 | 6e-7 m | 1953 \| 119 97 76 34 13 13 13 | 8e-8 m |
| | `:single` | 1700 \| 49 11 11 11 11 11 12 | 5e-5 m | 1493 \| 107 68 12 12 12 12 12 | 1.6e-5 m |
| box, convertible flow | `:mixed` | 1584 \| 121 46 26 36 36 36 36 | 6e-5 m | 1627 \| 122 80 47 26 36 36 47 | 6e-5 m |
| plan view, confined flow | `:mixed` | 781 \| 27 23 23 16 9 9 6 | 6e-7 m | 763 \| 28 23 23 16 9 9 6 | 6e-7 m |
| | `:single` | 533 \| 19 7 5 4 5 5 5 | 2.4e-5 m | 823 \| 20 19 10 5 5 5 5 | 1.3e-5 m |
| box, moving front, TVD (its first step does not converge in 25 outer iterations) | `:mixed` | 4861 \| 392 556 171 182 171 140 132 | 1.5e-3 | 4797 \| 394 552 171 183 173 141 131 | 1.5e-3 |
| box, nearly steady transport | `:mixed` | 2814 \| 162 112 111 | 9.4e-6 | 2993 \| 161 112 111 | 9.4e-6 |
| | `:single` | 3104 \| 115 59 38 | 9.9e-5 | 2973 \| 145 155 99 | 1.5e-4 |

The global and Indus models of the benchmarks, a steady state and 30 daily steps on rocm: ms of the first step | median of the others, largest error of the heads, peak memory, main → now (m):

| Model | Closures | Preset | main | now |
| --- | --- | --- | --- | --- |
| `global5m`, 6.6M cells | production | `:mixed` | 1569 \| 61.8, 2.3e-7 m, 4.06 GiB | 1344 \| 61.4, 2.3e-7 m, 4.06 GiB |
| | | `:single` | 834 \| 52.5, 2.4e-2 m, 2.87 GiB | 850 \| 51.4, 3.1e-6 m, 2.94 GiB |
| | ModflowCoupling | `:mixed` | 1490 \| 75.4, 4.7e-5 m, 4.15 GiB | 1551 \| 75.1, 4.7e-5 m, 4.15 GiB |
| | | `:single` | 10467 \| 55.4, 4.7e-5 m, 4.03 GiB | 1340 \| 60.1, 4.7e-5 m, 2.99 GiB |
| `indus`, synthetic | production | `:mixed` | 24 \| 0.75, 1.3e-3 m | 25 \| 0.76, 1.3e-3 m |
| | | `:single` | 26 \| 0.74, 1.3e-3 m | 23 \| 0.80, 1.3e-3 m |

Steady states of the Indus basin with real inputs and a made-up recharge, first of 0.2 to 0.56 mm/d and then 15 times less, with the closures of ModflowCoupling (OUTER_DVCLOSE 0.01), main → now (m): `:single` 23.8 → 3.5 s and 13.1 → 2.2 s, 1.7e-3 → 7e-4 m and 1.4e-3 → 5e-5 m from the tight run in
`:double`; `:mixed` 3.3 → 3.3 s, 4e-5 and 2.6e-4 m, as before. The 3 to 7 cm of T5.5a, with recharge of mGV, did not come back on main either.

**What is left**, with the causes: "Standard set" in docs/dev/test_suite.md. Outside it ((m) measured): exchanges 3163 (above). Flow 3015, 3054, 3065 and 3117 and exchanges 3029 stop in `:double`; mf6 stops there too with another
ordering, relaxation factor or closures. Models whose verdict depends on the goal of the inner solves (m): density flow whose errors grow by 1e3 per time step (transport 1014: heads 0.02 to 1.5 m off in 18 runs with input × (1 ± 1e-14) and goals from 1/10 to 1/1000, without a trend; mf6 0.07 to 0.29 m), flow 3062 (cells
that dry ones cut off, 5960 m off in 1 of 18 runs; mf6 has 143 other dry cells with its own closures), transport 3015 (mf6 with input × (1 ± 1e-14) gives the budget and concentrations that were WRONG), transport 1051 (mf6 with input × (1 ± 1e-14) has the same extra dry cell; concentrations 0.028 off, ours 0.028, once
0.13) and transport 1438 (mf6 has a budget 1260 times the inflow off). `ex-gwf-nwt-p03b` converges in `:single` with its own closures (260 outer and 41,960 inner iterations, 9.7e-6 m from mf6; main 370 and 33,640), and not with tight ones, as on main.

The limits of the tests that were set for the rounding of the heads are gone: those of `adv02b` and `mt3dms-p08`, the bounds on the budgets of `maw-p03c`, `advtidal` and `zaidel`, and `:amg` for `ex-gwf-lgrv-gr`. Heads of the 138 `run` models are within 2e-4 m of mf6 in `:single` (6e-4 before) and budgets within 2e-6 of the inflow; the percent
discrepancy is at most 0.8 % (`ex-gwf-rad-disu`, 48 % before) (m).

**`THICKSTRT`** with STRT at or below the bottom of a cell: without NEWTON mf6 makes the cell dry before it computes the thickness (`wd`), and runs; we stopped with "Negative cell thickness". Now the cell starts dry (`NpfProperties.drystart`). With NEWTON both stop.
