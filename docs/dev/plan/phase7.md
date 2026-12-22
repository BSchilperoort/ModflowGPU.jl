# Phase 7: beyond MF6 parity

One open card of [PLAN.md](../../../PLAN.md); it is **parked**. The other cards of this phase
are finished or dropped ([history.md](../history.md)). Read PLAN.md sections 1–4 and 6 for
the goals, conventions, architecture and validation rules this card refers to.

**T7.5 Multi-GPU domain decomposition (L). Parked since 2026-12-22.**
- **Why parked:** the development machine has one GPU. Several MPI ranks on one GPU can show
  that the results are right, but not that it is faster, which is the point of the card.
- **To resume:** a machine with at least two GPUs of one kind and a GPU-aware MPI. The cards
  it depends on (T4.3, T4.4) are done.
- **Target:** the global 5′ model. 30″ is not a goal (PLAN.md section 8, decision 11).
- **First, a short design section** in `docs/dev/design_multigpu.md` (part of this card, no
  separate go/no-go): partitioning (latitude bands or land-balanced blocks, given that about
  70 % of the grid is ocean and everything north of 60°N is masked), communication volume per
  iteration, whether the coupling with mGV can be partitioned the same way, and the speed-up
  to expect at 5′, where one GPU already holds the whole model.
- **Deliver:** MPI.jl, partitions from the design section, halo exchange of heads, the
  default preconditioner (MC-ILU0, or AMG) per partition inside a block-Jacobi or additive
  Schwarz preconditioner, and global reductions. Index types stay `Int32`.
- **Test:** with several MPI ranks on one GPU and on the CPU backend. The decomposed run must
  match the single-domain run on the synthetic `global5m` model within 1e-8 m in `:double`.
  Report the iteration counts against the number of partitions, and scaling on real hardware.
- **Check when resuming:** whether transport and particle tracking (phases 9–11) should be
  decomposed too. They share the grid and the flow field with the flow model.
- **Docs:** `docs/src/gpu.md` (running on several GPUs) and `docs/src/performance.md`
  (scaling numbers); no gallery example.
