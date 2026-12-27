# Why phase 9 needed so many extra cards

Analysis of 2026-12-27, on `main` at 3dd6e87 (T9.9 merged, T9.10 in review). Sources: the card reports (merge commit
messages), the plan commits, the phase files and `docs/dev/precision.md`. (r) = in the records, (i) = inferred.

## Conclusions

1. **Most extra cards repaired the solver of the flow engine, not transport.** Phase 9 was planned as 15 cards and got 12 more:
   3 to trim the test suite (the owner's request) and 9 repairs, T9.15 to T9.23 (r). Six of the nine have two causes, both
   present since phases 2 to 4: a Float32 floor on INNER_RCLOSE that was one number per model (T9.16, T9.17), and a multicolour
   ILU0 that converges more slowly than MF6's (T9.18, T9.20, T9.21, most of T9.23).
2. **We had decided not to look there.** PLAN.md section 4 said that the distance to MF6 at ordinary closures is "not for
   pass/fail", and history.md that engines "cannot be compared there". T9.21 showed that they can: compare the error of both with a tight
   MF6 run. By that measure 26 of 330 flow and transport models were off in `:double` before T9.21, and 0 after it (r).
3. **The signs were in the reports of November,** as remarks without a card (table below).
4. **The repairs were needed; the number of rounds was not.** They took 13 implementation rounds and 12 reviews (r). With one diagnosis per
   cause it would have been about 9 and 9 (i). The time from merge to merge was 64 h for the nine repairs and 40 h for the nine planned
   cards T9.1 to T9.9 (r; it includes waiting, nights and a crash).
5. **The gain is real:** with ordinary closures half of the random models are now at least 30 times closer to the exact solution than MF6 (T9.21, r).

## The added cards

| Card | Cause | Since | Exposed by | What would have shown it earlier | Rounds: built / reviewed |
| --- | --- | --- | --- | --- | --- |
| T9.15 | Flow out of a cell that drains to its bottom depends on the last digits of the heads (DEWATERED with PERCHED) | T6.1 | a wetting model in the T9.3 review | random models with these two options; T6.1 already reported a NaN there | 2 / 2 |
| T9.16 | `:single` cannot meet INNER_RCLOSE STRICT | T2.8, T6.0 | ex-gwf-fhb with its own settings (T9.15 review) | the examples with their own IMS settings: 5 of 87 failed | 1 / 1 |
| T9.17 | The same floor lets `:single` accept wrong heads (1.07 m) | T2.8 | T9.16 review, 240 random models | the same run as T9.16 | 2 / 2 |
| T9.18 | The multicolour ILU0 needs hundreds of iterations on long rows; the BiCGSTAB breakdown was a symptom | T4.2 | T9.5 review, long rows | long, thin grids | 1 / 1 |
| T9.19 | A flow of 1e-13 instead of 0 below a dry NEWTON cell sets its concentration | T6.2 | T9.4 review | only transport can show it: flow alone never does | 4 / 3 |
| T9.20 | As T9.18, on cross sections and strips | T4.2 | T9.18 review | the same models as T9.18: 27 of 212 failed in `:double` | 1 / 1 |
| T9.21 | As T9.18: a solve that stops early leaves a larger error | T4.2 | T9.20 review | the same models, compared with a tight run | 1 / 1 |
| T9.22 | Eight items, mostly `:single` (below) | mixed | reviews of T9.6, T9.9, T9.19, T9.21, T9.23 | – | open |
| T9.23 | Side effects of the switch built in T9.20 and T9.21; cost of XT3D matrices | T9.20 | reviews of T9.21, T9.8, T9.7, T9.6 | timing models with many periods and with stalled steps in T9.21 | 1 / 1 |

- **Blocking.** Only T9.18 hit planned work directly (14 of 72 rows with dispersion failed in `:double`). T9.17 gave wrong results without a message, so it
  was right to do it at once. The others were put before planned cards, but did not block them (i).
- **What could be combined (i).** T9.16 with T9.17; T9.18 with T9.20, T9.21 and the first part of T9.23. One sweep of flow models at ordinary
  closures would have shown five of the nine (T9.16, T9.17, T9.18, T9.20, T9.21) in one run.
- **What could not be foreseen.** T9.19 needs transport on a drying NEWTON model. The XT3D and limiter parts of T9.23 needed code of T9.6 and T9.7.
- **`:single` only:** T9.16, T9.17 and most of T9.22. On this machine the default is `:mixed`.

**Signs that were written down but not followed up (r)**

| When | Remark |
| --- | --- |
| T4.2, 2026-11-08 | The red-black ILU0 needs about 2.5 times MF6's inner iterations. Measured on plan-view coupling models only |
| T4.4, 2026-11-08 | "No per-solve preconditioner switch ... left open". T9.21 built it |
| T6.0, 2026-11-14 | A Float32 floor that converges leaves the heads of lgrv-gr 6e-3 m off: the subject of T9.17. Copied to T5.5a, whose report says "the rclose floor is unchanged" |
| T6.2, 2026-11-18 | Heads of dry NEWTON cells differ and are "left out of the comparison". T9.19 is what follows from them |
| T9.3, 2026-12-22 | 2.5 to 3 inner iterations against 1.5 on rows. Reported, with no limit to test it against |

## Earlier phases had it too

- Phase 6 was planned as 7 cards and ended with 26 (r). Part of it was chosen scope (T6.10 to T6.18). **T6.19 to T6.24 was the same chain as T9.16 to T9.21:** six cards in
  three days, each made from the leftovers of the one before, on input errors and edge cases.
- Its lesson, "port the input checks together with the package", went into the plan of phase 9, and **no card on input errors was added since** (r). A lesson that
  becomes a rule works.
- Phases 4, 5 and 8 each got about two extra cards, mostly from measurements or requests of the owner. That is normal.

## Other friction

- **T9.19: four rules, three owner decisions.** A limit of 1e-9, a limit relative to the largest flow, one per connection, and last the structural rule. The first two were
  approved before they had been tried on models with small flows; each lost real water there. The question to the owner came before the measurement.
- **Size labels.** T9.15, T9.19 and T9.23 were labelled S and took 5, more than 15 and 10.5 h. Every change to the solver costs both full suites and a sweep, so it is never S.
- **Sweeps written again.** Seven cards left 8 scripts of 1,367 lines in a temporary folder, two of them for T9.10 alone (implementer and reviewer). The scripts of T9.5
  and T9.15 to T9.20 are not there any more. T9.15 and T9.18 report that they could not reproduce the case they started from.
- **Issues copied from card to card.** The `:single` stalls went T9.17 → T9.18 → T9.20, and later T9.19 → T9.22. T9.22 is labelled S and holds eight items from five cards: solver, precision,
  speed, and a check of formulas. It had become the place for whatever was left.
- **Parity table.** Collected twice or more in 6 of the 9 cards from T9.5 on (by their commits); once, at the reviewed commit, is enough.
- **Environment.** A new worktree without the owner's `Manifest.toml` got AMDGPU 2.13.1 and an 11 GB download (T9.8). Too many Julia processes at once exhausted the memory and stopped the session
  (2026-12-25, T9.19). The disk filled up through caches. Rules for these exist only in the notes of the coordinator, not in the repository.

## The three proposed rules

1. **Broad random models at the start of each phase: yes, but as a tool in the repository and with the right measure.** The number of models matters less than comparing with a
   tight run and with MF6's own sensitivity. The flow engine has been covered by more than 900 random models since T9.20, so phase 12 needs new
   models for its new packages, not another round of old ones. → T9.24, and one line in each card that builds on it.
2. **At most one robustness card per phase: changed.** A fixed maximum creates a second T9.22. What went wrong is a card per symptom. → A second finding in the same
   part of the code first gets a diagnosis, then one card for the cause. A robustness card has a fixed list and a defined end.
3. **Decide in advance how close is close enough for extreme `:single` models: yes, and it is the owner's decision.** Decided on 2026-12-27: within 10 times mf6's error (PLAN.md
   section 8, decision 16).

## What the same mechanism would do next

| Phase | Rests on | Already pointed to in the reports | Now in |
| --- | --- | --- | --- |
| 10 GWE | Transport solver, with strong conduction and temperatures of 10 to 20 °C | `:single` is up to 0.06 off for a small signal on a large background (T9.23); its error grows with the square of the distance under diffusion (`differences.md`); XT3D stalls in `:single` (T9.6) | T10.1, T10.2 |
| 11 PRT | The flow field, to the last digit at ties | A flow that is only rounding chooses the second upstream cell of TVD (T9.7): it can choose the exit face too. The rule for dry cells holds in memory only (T9.19) | T11.2, T11.7, T11.8 |
| 12 matrix rows | Colouring, AMG, ILU0 and the direct solve of rows assume that rows are cells | `:auto` now chooses between five preconditioners (T9.18 to T9.23) | T12.1 |
| 12 packages with state | A failed step is repeated from its start, with ATS and with another preconditioner | T9.20's review found state that was not restored (DBD, rewetted CNC cells) | rules of phase 12 |
| Coupled runs | Loops over `solve` do not get the repeated step | 3 of 146 REWET models needed it (T9.21) | T9.11 |

## What the records do not show

- How long agents worked: the times are between commits. Token use is not recorded.
- Whether real models of users are like the random ones. The shapes were chosen to be difficult, so the shares of failures are not those of ordinary use.
- Whether the lost scripts would have found the later problems, and how much of T9.22 remains with today's solver.
