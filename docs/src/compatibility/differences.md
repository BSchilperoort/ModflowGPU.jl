# Differences from MODFLOW 6

ModflowGPU reads MODFLOW 6 input and writes MODFLOW 6 output, and its heads and budgets
agree with MODFLOW 6 within the closure criteria ([Comparing results](results.md)). This
page lists what you will notice that is different: options that are accepted but work
differently, output that is not written, and behaviour of the run and of the stepping
API. Unsupported input is on [Supported packages](packages.md).

## Linear solver

### The preconditioner is replaced

MODFLOW 6's ILU0, MILU0 and ILUT preconditioners work through the matrix one row after
another, which does not run in parallel on a GPU. ModflowGPU replaces them with its own,
chosen with the `preconditioner` keyword of [`run_simulation`](@ref) and
[`initialize`](@ref):

- `:auto` (the default) is `:mc_ilu0`: ILU0 in a multicolour order (red–black on DIS
  grids, a greedy colouring on DISV and DISU grids), so that each colour runs in parallel.
  Where no cell has more than two neighbours (rows of cells without branches) it is a direct
  tridiagonal solve. Transport with XT3D starts with `:jacobi` (`:mixed` and `:double`). Where a linear solve needs too many iterations, `:amg` takes over (in
  transport `:ilu0` after that), and a time step that does not converge is solved once more with `:ilu0`.
  MODFLOW 6 does not do that; the listing file names such steps
  (see the [GPU guide](../gpu.md#Preconditioner));
- `:ilu0` (MODFLOW 6's ILU0 in natural order, slow on a GPU), `:amg` (smoothed-aggregation
  algebraic multigrid), `:jacobi`, `:chebyshev` and `:mc_sgs` (multicolour symmetric
  Gauss–Seidel).

The IMS options that configure MODFLOW 6's preconditioner (`PRECONDITIONER_LEVELS`,
`PRECONDITIONER_DROP_TOLERANCE`, `RELAXATION_FACTOR`, and the ones that `COMPLEXITY`
sets) are accepted, but their values are not used. The log says so when the run starts:
an `Info` for ILU0 and for settings that come from `COMPLEXITY` alone, a `Warning` when
you set `RELAXATION_FACTOR` or `PRECONDITIONER_LEVELS` yourself. MILU relaxation can be
switched on with `precond_options = (; relax = 0.97)`. The multicolour preconditioners
use their own ordering: `REORDERING_METHOD RCM` and `MD` and `RED_BLACK_ORDERING`
are accepted and have no effect (for `REORDERING_METHOD` an `Info` says so). In
MODFLOW 6 they only change the order of the ILU factorisation, so the number of
iterations, not the converged heads.

The convergence tests of IMS (`INNER_DVCLOSE`, `INNER_RCLOSE` with its `STRICT`,
`L2NORM_RCLOSE` and `RELATIVE_RCLOSE` variants, `OUTER_DVCLOSE`) decide whether a solve has
converged, as in MODFLOW 6, but **the number of inner iterations differs**. The red–black
ILU0 is a weaker preconditioner than MODFLOW 6's ILU0 in natural order and usually needs
more, cheaper, iterations; the [GPU guide](../gpu.md) helps to choose one.

**Inner solves go on a little longer.** The tests of IMS look at the change in one iteration. With a weaker
preconditioner the same change leaves a larger error, so with the same closures the heads would be less
accurate than those of MODFLOW 6. An inner solve therefore goes on until it meets 0.05 times `INNER_DVCLOSE` and
`INNER_RCLOSE` and has reduced the residual ten times. A solve that meets only the closures of IMS within
`INNER_MAXIMUM` has still converged (in `:single` only if it also reduced the residual to a tenth). The listing file has a line about it; the closures it shows, and those in the CSV files, are those of IMS. The direct solve of rows of cells and the repetition of a failed time step with `:ilu0` stop at the closures of IMS.

### Other differences in the linear solve

- Each linear solve computes the head change from a zero starting guess (MODFLOW 6 starts
  from the current heads). The residuals, the convergence tests and the updates are the
  same quantities, so only iteration counts are affected.
- The stagnation tests of CG and BiCGSTAB guard their divisions with a relative instead of
  an absolute tolerance. With the absolute guard, solves with tight closures could stall
  and run to `INNER_MAXIMUM` in every outer iteration; MODFLOW 6 can do that on such
  models, ModflowGPU stops earlier.
- When an ILU pivot is too small, ModflowGPU keeps the unfactorised diagonal; MODFLOW 6
  restarts the factorisation with a larger shift.
- With the Newton–Raphson formulation, BiCGSTAB restarts with a new shadow residual when
  its `rho` vanishes at the rounding level (a breakdown). MODFLOW 6 has no restart. It
  happens when the residual is nonzero in a few cells only, for example in the first outer
  iteration of a Newton–Raphson steady state (`ex-gwf-zaidel` with `:mc_ilu0`),
  where the solve would otherwise diverge. Other models do not restart, as in MODFLOW 6,
  except in `:single`.
- In `:single` BiCGSTAB restarts, for every model, when `rho` vanishes at the rounding
  level (within 1000 times the rounding of its terms), or after 50 iterations without a smaller residual: from the current heads, or from the best ones so far if the residual is over 100 times theirs. A solve that ends at `INNER_MAXIMUM`
  with a larger residual than it started from (or 100 times its best one) returns the best heads, and one that gains nothing is done once more without restarts,
  so it can take twice `INNER_MAXIMUM` iterations. MODFLOW 6 uses the last heads;
  in Float32 those could be off by thousands of metres and dry most of a model.

## Outer iterations

- **Iteration counts differ.** Because of the preconditioner, the
  number of outer iterations can differ by a few, and the inner counts differ more. In
  `:single` the outer loop stops at the Float32 closures, often in fewer outer iterations
  than MODFLOW 6.
- **The `INNER_RCLOSE` options in `:single`.** Rounding the heads to Float32 can leave a flow
  residual above `INNER_RCLOSE`, so that `STRICT` and `L2NORM_RELATIVE_RCLOSE` would never pass
  (`ex-gwf-fhb` with its own settings), and with the other options the linear solve can stop while that rounding
  hides an error. So with any of the four options, once the head changes are within `OUTER_DVCLOSE`, one more
  outer iteration solves the remaining residual completely. The step has converged if this
  changes no head by more than `OUTER_DVCLOSE`; the listing file says so when the residual was above
  `INNER_RCLOSE`. Otherwise the iterations go on. A step that passes `STRICT` or
  `L2NORM_RELATIVE_RCLOSE` as MODFLOW 6 tests them has converged without it.
- **Under-relaxation in `:single`.** A relaxed head change can be too small to change a Float32 head at all.
  When the largest correction stays the same in the same cell, cells with such a change
  take the whole correction (`ex-gwf-nwt-p02a` with its own settings).
- **The weaker preconditioner can need a larger `INNER_MAXIMUM` or `OUTER_MAXIMUM`.** Of the MODFLOW 6
  examples, `ex-gwf-lgrv-gr` (`INNER_MAXIMUM` 100, `OUTER_MAXIMUM` 50) does not converge with
  its own settings in any precision; with `preconditioner = :amg` it takes 41 inner
  iterations in `:mixed` (MODFLOW 6: 1500).
- **A time step that does not converge** stops the run with a
  [`ConvergenceError`](@ref) after that step's output is written (MODFLOW 6 writes the
  output and stops with an error message). The message names settings that may help. With the `CONTINUE` option in `mfsim.nam`
  ModflowGPU warns and continues, as MODFLOW 6 does.
- **With adaptive time stepping (ATS6)** the length of the next step follows the number
  of outer iterations of the last one, and a retry follows a failed solve. Where the
  outer iterations differ (most often in `:single`, which stops at the Float32 closures),
  ModflowGPU can take other steps than MODFLOW 6, with output at other times. In
  `:double` the test models take MODFLOW 6's steps and retries exactly
  ([Comparing results](@ref "Feature test models")); a model whose step growth or retry
  depends on an outer iteration count at its limit may not.

## Cells that drain to their bottom

With `VARIABLECV DEWATERED` and `PERCHED` (standard formulation) the flow from a cell to a partly
dewatered cell below it is `C·(head − bottom)`, with `C` divided by the saturated height of the last
iteration: the height cancels. A cell with less recharge than that flow then has no steady water
table: its head falls towards its bottom in every outer iteration, and the step converges
with a head less than about 1e-9 m above it. MODFLOW 6's heads are Float64 elevations, with a spacing
of 1.8e-15 m at 10 m, so its flow out of such a cell depends on the last digits of the head, and its own
budget of the cell can be out of balance by as much as the recharge.

In `:double` and `:mixed` ModflowGPU rounds these heads, and the equations of the cell and its neighbours,
as MODFLOW 6 does, and usually gives the same flows and dries the cell in the same step. In variants of a
small test model (recharge, vertical conductivity, starting and constant heads, elevations and wetting
options), the constant-head flows agree within 1e-5 m³/d and the cells dry in the same steps in:

| Variants | Agree |
| :-- | --: |
| Recharge on the cell above the constant head from 0.006 to 0.0218 m/d | 80 of 80 |
| The same with other options and elevations, also a bottom at elevation 0 | 406 of 480 |
| Random variants for which both programs converge | 2131 of 2820 |
| The same random variants with `INNER_RCLOSE` 1e-6 instead of 1e-10 | 2580 of 2824 |

The main cause of the remaining differences is the number of outer iterations. In such a model the
rounding in MODFLOW 6's linear solver can be larger than a small `INNER_RCLOSE`: the solver stops
at `INNER_MAXIMUM` without convergence, and MODFLOW 6 does more outer iterations, in which the cell drains
further. ModflowGPU solves for the correction of the heads, reaches the closure and stops earlier. With
an `INNER_RCLOSE` that MODFLOW 6 can reach, most of these variants agree, as the table shows. The other
differences remain: usually a cell dries in another step, and in 7 of the random variants only ModflowGPU does
not converge (there the first difference is one or two of those spacings in the head of one cell). If only the flow
differs, it is mostly by less than 0.01 m³/d, but the largest difference is the full outflow of the cell.

Do not rely on the budget of such a cell in either program: MODFLOW 6's own flows change in 47 of
the 80 variants with `SCALING_METHOD DIAGONAL`, and in 55 with `OUTER_DVCLOSE` 1e-10 instead of 1e-9
or with `PRECONDITIONER_LEVELS 1`, by up to 3333 m³/d (none change with `OUTER_DVCLOSE` 1e-8 or `INNER_DVCLOSE`
and `INNER_RCLOSE` 1e-11). In `:single` such a cell dries earlier,
when its head is within the Float32 resolution of the bottom (2e-7 m for a starting head 4 m above it); the
recharge on it is then lost, as in MODFLOW 6 once the cell is dry. A transport model takes these
flows as they are. With `XT3D` or `GNC6` only the heads are rounded, not the equations, so differences are more
likely there.

Use `LINEAR_ACCELERATION BICGSTAB` with `PERCHED`. The perched flow depends on the head of the upper cell only, so
the matrix is not symmetric when the cell below is active, and CG, in both programs, may not converge; which models fail differs, as the
preconditioners differ. In some random variants with CG and a bottom at elevation 0 both CG solvers diverge: ModflowGPU stops
with an error, while MODFLOW 6 reports convergence with every cell dry. Without `SCALING_METHOD`, MODFLOW 6
stops with a floating-point overflow in 65 of 150 such variants, for which ModflowGPU converges.

## Newton–Raphson

The Newton–Raphson formulation, its pseudo-transient continuation, `NEWTON
UNDER_RELAXATION` and backtracking follow MODFLOW 6 (the first matrix of a run equals
libmf6's), but:

- **Heads of dry cells differ.** A cell whose head is below its bottom has no saturation
  and no outflow, and any head between the highest wet neighbour and the bottom solves its
  equation. MODFLOW 6 and ModflowGPU stop at different such heads (for example 1e-8 m and
  1e-6 m below the bottom). Both are below the bottom, and the flows are the same.
- **Iteration counts differ more** than with the standard formulation: the iterations of
  a Newton steady state depend on the preconditioner through the pseudo-transient
  continuation (`ex-gwf-nwt-p03b`: 96 outer iterations, MODFLOW 6 159).
- **`:single` may not converge** on hard Newton problems: `ex-gwf-nwt-p03b` converges
  in Float32 with some settings only, while `:mixed` and `:double` do ([Comparing results](results.md)).
  Its water table lies a fraction of a millimetre above the cell bottoms in most cells,
  20 m below the starting heads: in Float32 those saturated thicknesses carry only 2–3
  significant digits.

### [Flows below dry cells that get no water are 0 for transport](@id dry-cell-flows)

This is a deliberate difference: MODFLOW 6 uses these flows as they are.

- **What:** a transport model that runs with its flow model in the same simulation takes the flow from a completely dry cell to the cell below as 0
  when no water enters that cell, nor the dry cells above it. Water enters by any flow from a stress package, from a cell at the side, from a
  cell above that is not completely dry, or through an exchange with another flow model, however small; a constant-head cell always counts
  as getting water. Completely dry means no water at the start and at the end of the time step.
- **When:** only for flow models with `NEWTON` in memory and without `BUY6`, not for flows read through FMI6. The flow model, its budget and its output files do not
  change.
- **Why:** by the water balance of the dry cells such a flow is 0. The computed flow, often about 1e-13, is only rounding or what the solver
  leaves. A transport model keeps the dry cells of a `NEWTON` model active, as MODFLOW 6 does, so this flow would replace the concentration of
  the dry cell, which counts when the cell rewets. MODFLOW 6 has such flows too, but not the same ones.
- **Effect:** a dry cell that gets no water keeps its concentration. Results are more often equal to those of MODFLOW 6, but its own
  rounding flows remain a difference: the concentration of cells that dry and rewet can differ. No real flow is lost.
- **Models with `BUY6`:** the flows are used as they are, like in MODFLOW 6. There the concentration of a dry cell also sets its density, and this matches MODFLOW 6 better.
- **Not covered:** the flows of a dry cell with several cells below it (DISU) are kept, rounding included.

In `:single` a very small recharge (about 1e-9 of the other flows) through dry cells is smaller than the rounding of the heads. Its flow is
then wrong, and the run can stop with a `ConvergenceError`; use `:mixed`. The same error can occur with `SCHEME CENTRAL`.

## Transport

- **[Specific discharge in cells with one or two faces](@id noisy-discharge).** MODFLOW 6 interpolates the specific discharge at the cell centre (`DATA-SPDIS`; dispersion uses it)
  from the flows through the faces. In a cell with only one horizontal face that is not along the x or y axis, or
  with two whose normals point into the same or opposite quadrants (such as opposite sides, or some corners of triangles, on a
  DISV or DISU grid), that interpolation divides by zero, apart from rounding, and its result is noise. In MODFLOW 6, moving
  the vertices by 1e-15 of their size changes the specific discharge of such cells by 0.5 % to 35 % or more, and concentrations by up to 5e-2 (relative).
  ModflowGPU follows the rounding of the MODFLOW 6 6.8.2 executable for Linux in these cells. In 2606 of them, in random models, the result was the same in 99 %; the others,
  in which a sine, cosine or arctangent of that executable was probably rounded otherwise, differ by up to 100 %. With the flow model in the same simulation the concentrations of 152 models with such cells and
  `XT3D_OFF` were within 1e-6 of MODFLOW 6 in `:double`, except in two (3e-2), and with XT3D those of 72 within 2e-7. This rests on the operations its compiler chose: the
  executables for Windows and macOS, or your own build, can give other results in these cells. The other cells, DIS grids and flows from files do not have this.
- **XT3D dispersion in `:single` on irregular grids.** Where the neighbours of a cell lie nearly in line but not quite, as in a strip one cell wide of a distorted DISV grid, XT3D gives
  the other neighbours weights up to 1000 times those of the direct connection. The rounding of the Float32 concentrations then counts 1000 times as much: in such
  random models `:single` was up to 3e-2 from MODFLOW 6 or stopped with a `ConvergenceError`, while `:double` and `:mixed` agree to 1e-10 with its flows. MODFLOW 6 itself changes by up to 5e-4 on these models when its
  input is rounded to Float32, and several of them it does not solve. Use `:mixed` there, or a grid without such cells. The published examples do not have this (within 5e-7 with the flows of MODFLOW 6).
- **Dry cells next to a `GWT6-GWT6` exchange with XT3D.** For the connections at an exchange MODFLOW 6 also counts the neighbours that are dry, with their concentration of
  -1e30. Where such a cell has a weight the concentrations get to 1e20 and more and MODFLOW 6 cannot converge: it stops, or with ATS repeats the step with a shorter one. ModflowGPU does the same, but
  sees it after one outer iteration; with `CONTINUE` its concentrations then are those before the step. Weights that are zero apart from rounding (below 16 times the rounding of the largest) count as zero: whether they
  are exactly zero depends on the rounding of each program. In 220 random models with such cells ModflowGPU stopped on and solved the same ones as MODFLOW 6, in `:double` and in
  `:single`. Without XT3D there is no difference. If a run stops here, use `XT3D_OFF`.
- **XT3D at a `GWT6-GWT6` exchange.** The interface model of MODFLOW 6 computes with the coordinates of the cell centres, also for DIS grids. Where the neighbours of a cell lie nearly in
  one plane the weights of XT3D depend on the rounding of those coordinates: in three random models a change of the vertices or cell sizes by 1e-15 of their value changed the
  concentrations of MODFLOW 6 by 8e-5 to 1.4e-2 (relative). ModflowGPU in `:double` was within 1e-6, 1e-6 and 9e-5 of MODFLOW 6 on these three.
- **XT3D in cells where the specific discharge is noise.** In the [cells with one or two faces](@ref noisy-discharge) above the specific discharge can be 1e13 instead of zero. XT3D then multiplies its own rounding with it. In two
  random models with DISU grids, with and without an exchange, the concentrations differed from MODFLOW 6 by 2e-6 and 8e-5 (relative) for this reason; changing the last digits of the input of MODFLOW 6 changed its concentrations as much. With `XT3D_OFF` there
  is no such difference.
- **`UTVD` where the gradient is hardly determined.** Where the neighbours of a cell lie nearly on a line, the least-squares gradient of `UTVD` leaves out a direction or not, depending on the last digit. In a few random models MODFLOW 6
  and ModflowGPU then took another branch, and MODFLOW 6 did so itself when its input changed by 1e-15 of its value.
- **DSP6 with other parameters across a `GWT6-GWT6` exchange.** Where only one of the two models has `DIFFC`, or only one has dispersivities, MODFLOW 6 reads outside its arrays and its results are not
  defined. ModflowGPU stops with an [`MF6UnsupportedError`](@ref); give the model without them zeros. Where only one of the models has a DSP6 package both programs stop, but MODFLOW 6 with an
  error of its memory manager and ModflowGPU with the message of MODFLOW 6's check, which MODFLOW 6 does not reach.
- **`:single` over long distances.** Where diffusion or dispersion spreads a concentration to a steady state over many cells, the
  Float32 error grows with the square of their number: 1e-5 of the largest concentration over 100 cells, 5e-5 over 300 and 1e-3
  over 1000, whatever the unit of the concentrations. `preconditioner = :amg` is better (6e-6 over 300 cells); or use `:mixed`.
  One row or column of cells does not have this: it is solved directly (3e-8).
- **Long narrow grids and vertical cross sections.** MODFLOW 6's ILU0 in natural order passes information along a whole row or
  column of cells at once; the default preconditioner does not. On grids that are hundreds of cells long, or have many thin layers,
  it can need more iterations than `INNER_MAXIMUM` and `OUTER_MAXIMUM` allow. Another preconditioner then takes over
  (see the [GPU guide](../gpu.md#Preconditioner)), so it costs more iterations than the listing file of MODFLOW 6 shows. One row of cells is solved directly.
- **Loose closures.** With loose closures neither program is exact, and the heads and concentrations of the two differ by the sum of their errors.
  In 314 random flow and transport models that MODFLOW 6 solves, none in `:double` and `:mixed` was more than 1e-3 off and more than 10 times further from the exact solution than MODFLOW 6;
  half of them were at least 30 times closer to it. In `:single` 5 were, all in the concentrations, and one did not converge. With a preconditioner
  that you choose yourself more models are off (in another set of 102 models 2 with `:mc_ilu0`, 1 with `:ilu0` and 1 with `:amg`), and more do not converge (11, 2 and 4).

- **[Zero-order decay near zero concentration](@id zero-order-limit).** MODFLOW 6 limits the rate of zero-order decay so that the concentration does not become
  negative. The limited rate follows from the concentrations of all outer iterations of the step, so where the limit is active the converged result depends on
  the path of the iterations, not only on the closures. That path can depend on rounding: the limit leaves concentrations of zero apart from rounding (about 1e-15), and
  their sign decides whether a sink takes mass from the cell and whether a Langmuir or Freundlich isotherm has a slope there. ModflowGPU has the same limit and
  the same rules, also with backtracking, and mostly follows the same path, but its rounding differs. In 22 of 227 random test models with zero-order decay, run with the flows of
  MODFLOW 6, results differed by more than 1e-6 (relative) in `:double`: concentrations by up to 2.1e-2, sorbed concentrations by up to 0.17. Two more stopped with a
  `ConvergenceError`. MODFLOW 6 does the same: with initial concentrations changed by 1e-15, or slightly larger or smaller closures, its own results change by up to 0.14 on
  these models, or it does not converge. In `:single` concentrations differed by up to 9e-2.

- **[Outer iterations of `TVD` and `UTVD`](@id limiter-iterations).** The limited part of the flux is computed from the last concentrations, on the right-hand side, so the outer iterations
  converge slowly, and with tight closures they may not converge: the limiter then jumps between two states. MODFLOW 6 has the same iterations and stops in the same way.
  Of 178 random models with closures of 1e-9 (DIS, DISV and DISU, with drying cells, sorption and decay) MODFLOW 6 did not solve 82; ModflowGPU in `:double` solved two of
  those, and all of the other 96. Most of the 82 do not converge with an `OUTER_DVCLOSE` of 0.01 either. Use smaller time steps, or `UPSTREAM`.
  In `:single` the iterations can end in a cycle of a few units in the last digit of the concentration, just above the smallest `OUTER_DVCLOSE` of `:single`. So when the largest change has not become smaller for 10 outer iterations,
  or at `OUTER_MAXIMUM` when the last one was not smaller, a `TVD` or `UTVD` step in `:single` has converged with a change of at most 5 times that smallest value (6e-7 of the largest concentration). Of 264 random models with closures of 1e-9
  that MODFLOW 6 solves, 1 instead of 30 then stops with a `ConvergenceError`. The 29 others are within 5.5e-7 of MODFLOW 6 (relative to the largest concentration). The same rule holds for models with an [immobile domain with Freundlich sorption](@ref immobile-freundlich) and `SP2` below 1. A larger `OUTER_DVCLOSE` in the IMS file is used as it is.
- **A second upstream cell with no real flow (`TVD`).** The second upstream cell is the neighbour with the largest inflow, however small. In a cell whose neighbours
  give it no water, a flow that is only rounding decides. In a model with a wet cell that is cut off by dry ones, MODFLOW 6 finds equal heads and a flow of exactly 0 there, and
  ModflowGPU with its own flow model finds 1e-12 of the other flows, or the other way round: concentrations differed by up to 7.1e-4 (relative) in `:double`. MODFLOW 6 with another solver or closures for the flow
  model differs from itself by up to 3.9e-4 in the same way. The same holds where two inflows are equal but for rounding, as in a uniform flow at 45° to the grid.
  With the flows of MODFLOW 6 from files the difference is below 1e-9.
- **More than one solution (`UTVD`).** A cell that gets water from one neighbour only can have two concentrations that both satisfy the equations of the limiter. Which one
  the iterations find can depend on rounding: in a `NEWTON` model with a flow of 1e-13 into a dry cell, `:single` ended 9.6e-4 of the largest concentration from MODFLOW 6 (its flows), `:double` 6e-12.
- **`UTVD` next to dry cells.** MODFLOW 6 does not leave dry cells, with their concentration of 1e30, out of the gradients. Rounding times 1e30 then decides which limit the
  concentration takes. ModflowGPU does the same, with the rounding of the MODFLOW 6 executable for Linux, so results are equal (to 1e-9 with its flows); another build of MODFLOW 6 can give others.
- **Nonlinear sorption in `:single`.** The outer iterations of MODFLOW 6 do not always converge where the concentration nearly reaches zero, and whether they do can depend
  on differences of the size of the closures or of rounding, which are larger in `:single`. Some random models with a Freundlich isotherm, or with a Langmuir isotherm and zero-order decay, then stop
  with a `ConvergenceError`: an error grows in each iteration, or the concentration of a cell jumps between two values. MODFLOW 6 stops in the same way on such Langmuir models with
  closures as large as those of `:single`. Use `:mixed` there.

- **Freundlich sorption with `SP2` above 1 in `:single`.** With a small `DISTCOEF` the offset in the formula of MODFLOW 6 is then so large that the sorbed mass is
  mostly rounding in Float64. `:double` and `:mixed` have the rounding of the MODFLOW 6 executable for Linux; `:single` computes the formula more accurately. In a model where little else
  happens the budget term `STORAGE-SORBED` differed by up to 1.7 % of the total, and concentrations by 3e-5.
- **[Freundlich sorption with `SP2` below 1 in an immobile domain](@id immobile-freundlich).** The distribution coefficient that MODFLOW 6 computes for the immobile domain (IST6) is not the sorbed over the
  dissolved concentration, but `DISTCOEF·((c + ε)^(SP2 − 1) − ε^(SP2 − 1))`, which is negative when `SP2` is below 1. The immobile domain can then act as if it had no or a negative volume:
  concentrations become negative or many times too large, without a message. ModflowGPU does the same, so that results are equal, but they are sensitive to small
  changes, because ε is small (7e-8 for `DISTCOEF` 0.1 and `SP2` 0.7). At a concentration of about 3e-9 the equation of that domain is divided by zero. In the MODFLOW 6 test `ist03b` the immobile concentrations of MODFLOW 6 (largest value 0.16) change by up to 0.07 when its closures are 1e-8 instead of 1e-9,
  and by 1e-5 when they are 1e-10; ModflowGPU in `:double` and `:mixed` agrees with MODFLOW 6 with smaller closures to 1e-6 (relative). In `:single` a model with such a domain gets an `OUTER_DVCLOSE` 100 times smaller than other models can have, as long as the
  outer iterations get closer, and after 10 iterations without progress 5 times the usual smallest value, as with `TVD`. `ist03b` then agrees to 9e-5 (relative; sorbed concentrations 3e-4), but it takes twice as many outer iterations. Still use `:double` or `:mixed` for such models.
  With `SP2` above 1, and with linear or Langmuir sorption, the coefficient is not negative.
- **Immobile domains in random test models.** 198 small models with one to three IST6 packages and closures of 1e-9 were compared with MODFLOW 6. In `:double` 190 agree to 1e-8, in `:mixed` 190 to 1e-7 (relative;
  concentrations of both domains, sorbed concentrations and budgets). The other 8 all have zero-order decay, and differ by up to 0.015 in the concentrations, 0.046 in the immobile and 0.16 in the sorbed ones. This is the
  [limit of the zero-order decay](@ref zero-order-limit): MODFLOW 6 also changes its own results on the same 8 models when only its preconditioner, its closures or
  the last digits of the initial concentrations change, by up to 0.031 and 0.051. In `:single` 3 models stopped with a `ConvergenceError` (2 with zero-order decay, 1 with Langmuir sorption and `CENTRAL`), and 9 more differ by more than 1e-4,
  6 of them with zero-order decay.
- **Immobile domains without voids.** In a cell with `POROSITY` or `VOLFRAC` 0, no sorption, and `ZETAIM` 0 (or, in a `NEWTON` model, a dry cell), MODFLOW 6 divides zero by zero and stops with a
  floating-point exception. ModflowGPU stops with an `MF6InputError` that names the cell.

## [Variable density (BUY6)](@id variable-density)

The density terms are those of MODFLOW 6, also where that surprises:

- **`LINEAR_ACCELERATION CG`.** The default formulation of `BUY6` gives a nonsymmetric matrix, for which CG is not meant. MODFLOW 6 does not check this and runs CG; ModflowGPU then uses
  BiCGSTAB (with convertible cells also with `HHFORMULATION_RHS`). The converged result is the same.
- **The water balance with convertible cells is not exactly closed.** In a connection of partly saturated cells whose centres are not equally far from their common face, MODFLOW 6 uses another conductance for the density term in
  the equation of one cell than in that of the other: it exchanges the two distances. The flow in the budget file is that of the first cell. The percent discrepancy of the flow model shows it. `NEWTON`, confined cells and
  columns of equal width do not have it. ModflowGPU does the same.
- **`HFB6` with convertible cells, without `NEWTON`.** MODFLOW 6 puts the barrier in series with an entry of the matrix that already contains the density term. The two cells then do not see the same flow, and the difference grows with the height of the heads above
  elevation zero. On a grid with unequal columns that made the salinity in one of our tests rise to eight times that of the inflow within a few steps, in both programs. ModflowGPU has the same equations. Use `NEWTON`, or a barrier of
  cells with a low `K`.
- **A closed box in steady state.** Without storage and with no other boundaries than wells and recharge the equations give the heads up to a level (`ex-gwt-rotate`). In MODFLOW 6 the level depends on the rounding of the solver. ModflowGPU keeps the average head at that of the starting
  heads; the flow and the concentrations are the same. If the wells and recharge do not add up to zero (within 1e-6), such a model has no solution and stops in both programs.
- **Unstable flow.** Dense water above fresh water (a salt lake, the problem of Elder) sinks in fingers that grow from any small difference, rounding included. After enough time two runs of
  MODFLOW 6 with other closures have other fingers, and so do MODFLOW 6 and ModflowGPU. Compare such models over a short time, or by their total salt mass (see [Comparing results](@ref transport-results)).
- **Dry cells with `NEWTON`.** The concentration of a dry cell is determined by flows that are only rounding, as in [other models](@ref dry-cell-flows). In the tidal Henry problems of MODFLOW 6 the concentrations in dry cells
  differ by up to 80 % of that of the sea; two runs of MODFLOW 6 with other solver settings differ as much. In the wet cells ModflowGPU differs by at most 5e-4 of that (`:double`), and MODFLOW 6 from itself by up to 2e-3.
- **`DATA-SPDIS` next to an exchange.** The interface model of MODFLOW 6 computes the specific discharge of the cells at the exchange with the distance between the centres of the saturated parts of the cells; ModflowGPU with that of the
  whole cells. The difference is about 1e-6 of the largest value in our tests. In a model of one row that is cut by an exchange, MODFLOW 6 also gets a discharge across the row of 1e13 instead of zero, by dividing rounding
  by rounding; its dispersion is then wrong and the transport model does not converge. ModflowGPU has zero there.
- **`:single`.** The head differences that drive the flow are often a few millimetres or less. Compare a run in `:single` with one in `:mixed` before you rely on it.

Not supported, with an [`MF6UnsupportedError`](@ref): `BUY6` with `GNC6`; `BUY6` in a solution that also has `XT3D` in another flow model; and
an exchange between models with `BUY6` and convertible cells that have different `NEWTON` or NPF options, `REWET`, or `THICKSTRT`. MODFLOW 6 itself does not allow `BUY6` with `XT3D` in one model, or on a periodic exchange (a model connected to itself).

## XT3D

The XT3D coefficients and the matrix of the first solve equal libmf6's (to 1e-15), but:

- **With the `RHS` option** MODFLOW 6 moves the XT3D terms of the neighbours to the
  right-hand side with the current heads. ModflowGPU keeps them in the residual (it solves
  for head corrections), with the same matrix of the direct terms: the converged heads are
  the same. The outer iteration counts differ, and they depend on the inner solves rather
  than on where the neighbour terms are: ex-gwf-hanix with `XT3D RHS` takes 409 outer
  iterations with the default preconditioner (MC-ILU0), 164 with `preconditioner = :amg`,
  and MODFLOW 6 183 (ILU0).
- **Convertible cells, `NEWTON`, HFB6 and TVK6.** MODFLOW 6 recomputes the XT3D
  coefficients of every connection with a convertible cell in every outer iteration.
  ModflowGPU computes the parts that depend only on the grid, `K` and which neighbours are
  active once on the host (again when a cell dries or rewets, or TVK6 changes `K`), and
  scales them on the device with the saturations of the iteration, which is the same
  arithmetic as MODFLOW 6's up to rounding. The outer iteration counts on the test models
  are within a few of MODFLOW 6's (mostly the same or lower; one more on the Newton
  autotest model).
- **The matrix couples each cell to the neighbours of its neighbours**, so on a DIS grid
  the multicolour ILU0 preconditioner uses more colours than the red–black ordering of
  the standard formulation.
- **Heads defined up to a constant.** A steady-state model whose only boundaries are
  wells and recharge (ex-gwf-whirl) has a singular matrix: adding a constant to every
  head changes no flow. MODFLOW 6 and ModflowGPU end at heads that differ by such a
  constant (ex-gwf-whirl: 8e-6 m); the flows are the same. This holds with or without
  XT3D.

## Several models and exchanges

The models of a solution are solved as one system with MODFLOW 6's matrix (the same
entries to 1e-15 on the examples), with these differences in how it is built and
reported:

- **XT3D on an exchange.** MODFLOW 6 builds an interface model for each side of the
  exchange (the cells near it, in global coordinates) and takes the XT3D coefficients of
  the exchange connections, and of the connections next to them, from it. ModflowGPU
  computes the same coefficients directly on the grid of all models, for the same
  connections: the result is the same, but there is no interface model (and no
  `GWFIM*`/`GWFCON*` memory to read).
- **Preconditioner colouring.** The multicolour preconditioners colour each DIS model
  red–black and keep that when every exchange connection joins two colours; otherwise
  (for example a refined child grid) they colour the whole solution greedily, with more
  colours.
- **Output.** Each model's listing file has the budget table with MODFLOW 6's exchange
  terms and, with the exchange's `PRINT_FLOWS`, its flow table (`EXG GWF-GWF_1 ...`, in
  the steps whose budget OC saves, after the step's summary); the exchange rate summary
  that MODFLOW 6 writes to `mfsim.lst` is not written (there is no `mfsim.lst`). The budget file of a model with an exchange with
  `SAVE_FLOWS` has MODFLOW 6's `FLOW-JA-FACE` list of the exchange.
- **Convertible cells and NEWTON (T6.15, T6.19).** Each model keeps its own `NEWTON` and
  NPF options, as in MODFLOW 6. The exchange connections follow MODFLOW 6's
  classical exchange (`condcalc`, `gwf_gwf_fn`, `rewet`), which MODFLOW 6 uses in serial
  runs without `XT3D` on the exchange: `DEV_INTERFACEMODEL_ON` (a developer option that
  release builds of MODFLOW 6 reject) is accepted and changes nothing. MODFLOW 6's
  `condcalc` passes `ANGLDEGX` in degrees to `cos`/`sin` for the K of convertible cells
  with `K22` (its `calc_cond_sat` converts it); ModflowGPU does the same. On the tested
  Newton models the outer iteration counts differ by a few (ifmod_newton: 18 against
  MODFLOW 6's 17 in the second period, par_newton 15 against 17; in total over the run
  ifmod_rewet 23 against 25, and with models of different options par_newton_mixed 43
  against 38, ifmod_newton_mixed_sto 91 against 88, vertical_exchange_cv 7 against 8).
- **Several solutions (T6.15).** Solved one after the other per solution group, with the
  group's Picard loop for `MXITER` > 1 as MODFLOW 6. The outer-iteration summaries of the
  passes of that loop before the last are not written (MODFLOW 6 writes them to
  `mfsim.lst`).
- **Exchange order.** As MODFLOW 6, the budget rows, budget-file lists and `PRINT_FLOWS`
  tables of exchanges with `XT3D` (MODFLOW 6's interface model) follow those of the other
  exchanges of the solution; their DATA-SPDIS edges use the distance between the cell
  centres (not `CDIST`).
- **Scope.** `MVR6` on exchanges is not supported (`GNC6` on exchanges is, see
  [Ghost-node correction (GNC6)](@ref)); neither are, in a multi-model solution with
  convertible cells or `NEWTON`, `XT3D` and GNC6. An exchange between models of
  different solutions is MODFLOW 6's input error.

## Precision

The `:double` and `:mixed` presets give MODFLOW 6's accuracy. `:single` computes in
Float32, which MODFLOW 6 cannot:

- **Closures are raised** to what Float32 can resolve: `OUTER_DVCLOSE` and
  `INNER_DVCLOSE` to at least 1e-6 m (an `Info` message says when this happens),
  `OUTER_DVCLOSE` also to the resolution of the heads of the model (with heads 1000 m
  from their reference that is about 1e-4 m; at most 1 cm). Once a
  step's head change meets `OUTER_DVCLOSE` but its linear solve did not converge, the
  inner `INNER_DVCLOSE` is raised to the head resolution for the rest of that step.
- **`INNER_RCLOSE` is tested per cell**: a cell passes if its residual is below `INNER_RCLOSE` or below a tenth of
  the rounding of its own flows (about 1e-8 of the sum of their magnitudes). An L2 norm also passes when
  every cell is below that rounding. One linear solve is not asked to reduce the residual by more than a factor of
  about 1e7, the limit of Float32; the next outer iteration starts from what is left.
- **Transport models** have no fixed floors, as concentrations have no natural size:
  `OUTER_DVCLOSE` and `INNER_DVCLOSE` are at least the rounding of the largest concentration
  (about 1e-7 of it; 5 times that for a step with `TVD` or `UTVD` that [cycles](@ref limiter-iterations)); in `:single` a cell also passes the `INNER_RCLOSE` test when its residual is that of such a
  change. The floors also hold in `:double` (about 2e-16 of it), where it only
  matters when an unstable `CENTRAL` scheme makes the concentrations grow without bound.
  Concentrations beyond the range of Float32 (about 3e38) stop a `:single` run with an error; use `:double` or `:mixed`.
- **Results differ from MODFLOW 6** by up to about 1e-4 m in heads, and budgets by
  about 1e-6 to 1e-4 of the total inflow; where conductances or storage coefficients are
  very large, single flows differ by more ([Comparing results](@ref "Acceptance limits")).
- **Some models need another preconditioner** in `:single` (`preconditioner = :amg`),
  see the [GPU guide](../gpu.md).

## Output files

| Output | MODFLOW 6 | ModflowGPU |
| :-- | :-- | :-- |
| Head file (`.hds`) | written as OC asks | the same; dry cells have `HDRY` |
| Budget file (`.cbc`) | written as OC asks | the same records |
| `DATA-SPDIS` (specific discharge, NPF `SAVE_SPECIFIC_DISCHARGE`) | written | the same (computed on the device from the step's flows; in `:single` on the host for models with convertible cells and for several models in one solution) |
| Binary grid file (`.dis.grb`, `.disv.grb`, `.disu.grb`) | written unless `NOGRB` | the same file (version 1; a `CRS` option is not written to it) |
| Model listing file (`.lst`) | full report | a short version, see below |
| Simulation listing file (`mfsim.lst`) | written | not written |
| Sorbed concentrations (IST6 `SORBATE`) without `SORPTION` | whatever is in memory (it reads beyond an array of one value) | 0 |
| Observation output (OBS6) | written every time step | the same files, CSV or `BINARY`; values as MODFLOW 6 prints them (16 significant digits) |
| CSV files (`BUDGETCSV`, `CSV_OUTER_OUTPUT`, `CSV_INNER_OUTPUT`, `AUTO_FLOW_REDUCE_CSV`) | written | the same files, see below |

### Listing file

ModflowGPU writes a short model listing file with:

- a header with the backend, the precision and the solver settings in use;
- per time step the number of outer and inner iterations, a message when the step did
  not converge, and the time step length and times;
- the budget tables, in MODFLOW 6's format, when OC prints the budget, at the end of every
  stress period and after a step that did not converge (as MODFLOW 6 does), so they can be
  read with [`read_listing_budgets`](@ref) like MODFLOW 6's;
- the heads or concentrations, when OC prints them, 10 values per line in `%12.4E`;
  `HEAD PRINT_FORMAT`, `CONCENTRATION PRINT_FORMAT` and `CIM PRINT_FORMAT` (IST6) are not applied;
- the cell conversions of a model with convertible cells (`CELL CONVERSIONS FOR ITER.=...`,
  the cells that became dry or wet), as MODFLOW 6 writes them, before the iteration count
  of the step (those of the starting heads after the header; with ATS6 also those of a
  failed try before its retry).

It does not contain the echo of the input (`PRINT_INPUT`), the flow tables of
`PRINT_FLOWS`, the solver convergence tables of IMS `PRINT_OPTION`, the memory and timing reports, or the warnings and notes that
MODFLOW 6 writes there. ModflowGPU reports warnings and notes in the Julia log instead.
The ATS6 messages (the settings of each adaptive period, the step lengths, the retries)
are in MODFLOW 6's simulation listing file (`mfsim.lst`), which ModflowGPU does not write.

### Observation files

The observation files have MODFLOW 6's header, times and number format, with these
differences:

- an observation value of zero is written as `0.000000000000000`;
- `RCH` and `EVT` observations by cell, in a model with convertible cells: at the start of
  a stress period that reads new recharge (evapotranspiration) data, MODFLOW 6 matches the
  records in the cells given in the input, ModflowGPU in the highest active cell the record
  was moved to. The values differ only when that cell (usually in layer 1) is dry at the
  start of the period; observations by boundary name are not affected;
- the observation files of GWF–GWF exchanges are written after those of the models.

### CSV files

The CSV files (`BUDGETCSV`, `CSV_OUTER_OUTPUT`, `CSV_INNER_OUTPUT`,
`AUTO_FLOW_REDUCE_CSV`) have MODFLOW 6's headers, columns and number format. Their values
follow from ModflowGPU's solution:

- the budget and well-reduction values match MODFLOW 6's within the budget differences of
  the run (in `:single`, a well whose reduction is at the Float32 rounding level may have a
  row in one file and not in the other);
- the outer-iteration file has the same rows where the outer iterations are the same (in
  `:double`); its inner-iteration counts, and the whole inner-iteration file, are those of
  ModflowGPU's linear solver, whose preconditioner differs from MODFLOW 6's (see
  [The preconditioner is replaced](@ref)): other counts, changes, residuals and step
  lengths. As in MODFLOW 6 the residual is the scaled one for `CG` and the unscaled one
  for `BICGSTAB`; after an iteration that recomputes the residual
  (`NUMBER_ORTHOGONALIZATIONS`) it is the recomputed one;
- where several cells have the same largest change to the rounding level (a symmetric
  model), the cell reported may differ;
- the package column of the outer-iteration file is always empty (no supported package
  has its own convergence test);
- `CSV_INNER_OUTPUT` reads two values per model from the device in every inner iteration,
  which slows down the linear solve, most on a GPU; the other files add no device work.

## Stepping API and BMI

The stepping API works as libmf6 and its XMI/BMI interface do, with these differences:

- [`get_value_ptr`](@ref) returns a host array, a Float64 mirror of the device data that
  is copied at the calls of the time-step loop, not a pointer into the model's memory.
  Heads in it are absolute heads. `get_value_ptr(...; device = true)` returns the device
  array in the precision of the run, with heads as offsets from a reference head per cell.
- Values written through `get_value_ptr` are sent to the device at the next
  `prepare_time_step` or `prepare_solve`. A write between `prepare_solve` and
  `finalize_solve` is discarded with a warning at `finalize_solve`; use
  [`set_value`](@ref) to change a value during the outer iterations.
- `BOUND` holds the values of a stress package and can be written, also for CNC and SRC packages. In MODFLOW 6.8.2 `BOUND` exists but stays 0, and what is written to it has no effect; `TSPVAR` (CNC)
  and `SMASSRATE` (SRC), which hold the values there, are in ModflowGPU too.
- The auxiliary variables of a flow package (`AUXVAR_IDM` in libmf6), which SSM6 can take concentrations from, have no address.
- With a TAS6 file, `DBLVEC` of an array SPC6 file has the values of the new time step after `prepare_time_step`, in libmf6 after `prepare_solve`.
- `BOUND` is the package data before the `AUXMULTNAME` multiplier is applied. For RIV
  ModflowGPU keeps `BOUND` (stage, conductance, bottom), as earlier MODFLOW 6 versions
  and ModflowCoupling do; MODFLOW 6.8 has separate `STAGE`, `COND` and `RBOT` arrays.
- The checks of boundary records (RIV stage and bottom, DRN elevation and GHB head not
  below the bottom of a convertible cell; conductances not negative) run when period
  data are read and, for a package with time series, at every time step on that step's
  series values. MODFLOW 6 repeats them at the start of every time step (unless
  `NOCHECK`), so it also checks values written through its API; ModflowGPU does not check
  values set with `set_value` or `get_value_ptr`. `BOUND` arrays written on the device
  ([`ModflowGPU.device_bound!`](@ref)) get a reduced check at `prepare_solve`: finite
  values and, for RIV, stage not below bottom and conductance not negative. With the
  simulation option `NOCHECK` these checks are skipped, as in MODFLOW 6 (the EVT PXDP
  checks of `NSEG` > 1 still run, and device `BOUND` values are still checked for being
  finite).
- There are two BMIs. [`MF6Model`](@ref) returns what libmf6's BMI returns (one grid per
  model, DIS x and y as indices, libmf6's shapes and type strings), with the differences
  listed under [Differences from libmf6](@ref); where libmf6 returns a failure status it
  throws. The BMI of [`Simulation`](@ref) follows the BMI specification where libmf6's BMI
  does not: settings come from a configuration file, the grid functions give real-world
  coordinates of the cell centres (DIS) or of the vertices (DISV, DISU), every variable
  has a grid (scalars and package arrays too), and the units are UDUNITS strings. See
  [BMI](../coupling/bmi.md).

## Input errors

Input that MODFLOW 6 rejects is an `MF6InputError` with MODFLOW 6's message, the file
and the line number. The message is MODFLOW 6's first error: where MODFLOW 6 collects
several errors before it stops, only the first is reported. The input line follows as
`(line: "...")`, not as MODFLOW 6's second error line, and the `File unit N:` prefix of
MODFLOW 6's conversion errors is left out. The whole simulation is read before the run,
so an error in the stress-period data of a later period stops the run before the first
time step, where MODFLOW 6 stops when it reaches that period. The same holds for an
observation of an exchange connection that does not exist, which MODFLOW 6 finds after all other input.

A file that cannot be opened (a missing input or OPEN/CLOSE file, a `FILEIN` or `FILEOUT`
without a file name, an output file in a folder that does not exist) gives MODFLOW 6's
message, `Could not open "name". Specified file status OLD. ... IOSTAT error number 29.
STOP EXECUTION in subroutine openfile().`, with the IOSTAT numbers of MODFLOW 6.8.2's
Fortran runtime (29: no such file or folder, 43: no file name, 30: the name is a folder,
9: no permission). MODFLOW 6's message also names the Fortran unit it used (`on unit
1004`): that number is internal to MODFLOW 6 and is left out (also in `u9rdcom: Could not
read from unit:`, for a folder named as an input file). The error names the line that
gives the file name. Output files are checked when the simulation is read (no file name,
or a folder that does not exist) and when the output is opened (permissions), where
MODFLOW 6 opens them as it reads the input.

Array data that cannot be read gives MODFLOW 6's `Error reading data for array NAME.`
with the message of MODFLOW 6.8.2's Fortran runtime (`list-directed I/O syntax error`,
`input conversion error`, `end-of-file during read`, `error during read`) and the file
as the runtime names it (the simulation folder, resolved, then the file name as given, also
with `./` or `..`);
the runtime's unit number is left out here too. ModflowGPU differs where MODFLOW 6 has
no message to match:

- A null value (`1,,3`, `3*`) or a `/` before all values of an array were read leaves
  array elements undefined in MODFLOW 6 (whatever was in memory), and so does a bad
  value in a row other than the last of an array MODFLOW 6 reads row by row (a layer of
  a DIS grid, DIS `TOP`): MODFLOW 6 checks only the last row's read and runs on.
  ModflowGPU stops with an error there.
- A null value given for one number (`3*`, `2*3*`, `/`: a repeat count without a value,
  or nothing before a slash) is read by MODFLOW 6 without an error and leaves the
  variable as it was. Where the variable has a value, ModflowGPU keeps that value as
  MODFLOW 6 does: EVT `PETM0` as the last column (the value of the same row in the
  PERIOD block read before, 0 in the first), TAS6 `SFAC` (1, or an earlier `SFAC`), TS6
  `SFAC` after an earlier `SFAC` or `SFACS` line, `MXITER` after an earlier `MXITER`, a
  step of an OC `STEPS` list after the first (the step before, again), TAS6 `FACTOR` (1)
  and `IPRN`. An array's `IPRN` is undefined then, but MODFLOW 6 does not use it: both
  run on. Everywhere else MODFLOW 6's value is undefined (whatever is in memory: it
  runs on with it, or stops with a message about that value): list values and cellids,
  time-series columns, options, dimensions, other array control values, block headers,
  observation cellids, the first `MXITER`, OC `FREQUENCY`, the first step of `STEPS`, the
  first TS6 `SFAC`, TAS6 `CONSTANT`, TVK6/TVS6 values, ATS6 and GNC6 data. ModflowGPU
  stops there with `Null value "3*" for ...: MF6 leaves ... undefined here`.
- A real number too large for an integer array (`1e20`) stops MODFLOW 6 with a
  floating-point exception and no message; ModflowGPU reports `input conversion error`.
- EVT with `SURF_RATE_SPECIFIED` and no `PETM0` in a record: both read it as no data
  (`3.0e30`), and MODFLOW 6 uses that as the rate fraction. Where the head is above the
  ET surface, MODFLOW 6.8.2 stops in the first solve with a floating-point exception
  (`forrtl: error (72): floating overflow`) and no message; ModflowGPU does not converge
  and stops with a `ConvergenceError` (checked in `:double` and `:single`).

## Spherical geometry

MODFLOW 6 computes the geometry of a DIS grid in a plane: the cell area is `DELR · DELC`,
the face widths are `DELC` and `DELR`, and the distances from a cell centre to its faces
are half of `DELR` and `DELC`. On a latitude–longitude grid, such as a global model at 5′,
the true cells shrink toward the poles. MODFLOW 6 models of such grids make up for this
with an area factor on the recharge and ET rates (ModflowCoupling does this), but the
horizontal conductances keep the plane geometry.

ModflowGPU can use the geometry of the sphere instead. This is a deliberate extension
that MODFLOW 6 does not have. It is off by default, and no MODFLOW 6 input keyword turns it
on (none was added), so every MODFLOW 6 model reads and runs exactly as before. It is
an option of a grid built in memory: [`build_dis`](@ref) with
`spherical = SphericalGeometry(; latitude, northward = false, radius = EARTH_RADIUS)`
(see [`SphericalGeometry`](@ref)). `DELR` and `DELC` are then in degrees of longitude and
latitude. `latitude` is the latitude of the outer edge of row 1, and `northward` says
whether the rows run south (as MODFLOW 6's row numbers do) or north. For cell `(j, i)`
between latitudes `φs` and `φn` (centre `φc`), with `Δλ = DELR[j]` and `Δφ = DELC[i]` in
radians and radius `R`:

| | Plane (MODFLOW 6) | Sphere |
| :-- | :-- | :-- |
| cell area, area of a vertical connection | `DELR · DELC` | `R² Δλ (sin φn − sin φs)` |
| east–west face width | `DELC` | `R Δφ` |
| east–west distance to the face | `DELR / 2` | `R cos φc Δλ / 2` |
| north–south face width | `DELR` | `R cos φf Δλ` (`φf`: latitude of the shared edge) |
| north–south distance to the face | `DELC / 2` | `R Δφ / 2` |

Everything else stays as MODFLOW 6 computes it from these values. RCH and EVT rates stay
per unit area and are multiplied by the true cell area, and so are the storage
capacities. A model that scaled its rates with an area factor passes them unscaled.

MODFLOW 6 can run the same model as a DISU grid with these values: `AREA` the cell
areas, and per connection `IHC` (0 vertical, 1 horizontal), `CL12` the distances, `HWVA`
the face widths (the cell area for vertical connections) and `ANGLDEGX` 0, 90, 180 or 270.
The tests write such a grid out cell by cell from the formulas above and run the model
(8 × 6 × 2 cells of 2° to 4° by 6° to 10°, from 75°N to 27°N,
with CHD, WEL, GHB, RCH, RIV, DRN, EVT and STO) with mf6 6.8.2 and compare: heads agree
within 2e-12 m in `:double` and `:mixed` and 1.3e-5 m in `:single`, and budgets within
3e-14 (`:double`) and 4e-6 (`:single`) of the total inflow.

What else to know:

- The head and budget files are those of a DIS grid. The binary grid file is the DIS
  file, with `DELR` and `DELC` in degrees, so a program that computes plane areas from it
  gets them wrong. Use the true areas from `<MODEL>/DIS/AREA` (stepping API).
- The cell centres and the grid coordinates of the BMI are in degrees.
- The model's y axis is that of DIS whatever `northward` says: y decreases from row 1 to
  the last row. With `northward = true` it therefore points south, so the BMI y
  coordinates and the y component of `DATA-SPDIS` have the sign of a southward axis.
- `DATA-SPDIS` is computed as on a DIS grid, from the true face areas. It agrees with
  MODFLOW 6 on the DISU grid above with its vertices in degrees.
- XT3D is not supported on a spherical grid ([`MF6UnsupportedError`](@ref)): it needs the
  plane cell coordinates.
- [`write_simulation`](@ref) rejects a spherical grid, because MODFLOW 6 would read the DIS
  file with plane geometry.

## Recharge rates and older MODFLOW 6 versions

RCH rates are per unit area, and ModflowGPU multiplies them by the cell area, as MODFLOW 6
does from version 6.4 on. MODFLOW 6.3 multiplies list recharge rates by the cell area
when it reads them; code that writes rates into `RCH/BOUND` through libmf6 6.3 (as
ModflowCoupling did) must write rates per unit area for ModflowGPU.

## Internal differences you may see in the data

- A dry cell keeps its bottom elevation as head inside the engine; the head file, the
  host heads and [`get_value_ptr`](@ref) give `HDRY` (−1e30) like MODFLOW 6.
- In `:single` the storage flows of convertible cells are computed from the clamped heads
  directly (in exact arithmetic the same as MODFLOW 6's formula), which avoids large
  rounding errors when cells are nearly saturated.
