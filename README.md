# Nonogram Solver — make.fun `nonogram-solver-01-run-20261202`

Exact nonogram solver in a single `main.ts` (Node 22, erasable TypeScript,
no dependencies). One run answers all 10 puzzles of a set.

## Method

- **Line solver**: forward/backward DP over each row/column's block clues;
  every cell all consistent placements agree on is forced. Propagated to a
  fixed point with dirty row/column sets and reused scratch buffers.
- **Probing**: after propagation stalls, every unknown cell is tried both
  ways; a value that contradicts is ruled out and cells both trials agree
  on are forced. Repeats until a full pass moves nothing.
- **DFS**: branches on the row/column with the fewest consistent
  placements (whole-line branching when the count is small), otherwise on
  the unknown cell whose fill marginal — from an exact counting DP — is
  closest to one half (balanced split, DPLL-style). DFS is skipped when
  probing leaves most of the grid unknown (measured to be beyond reach).
- **Deterministic**: every limit is a work budget (line solves / placement
  counts), never the wall clock; no randomness, no I/O outside
  `/input` and `/output`. Two runs write identical bytes.

## Practice result (kit checker)

- **6/10 puzzles, score 600,000** in ~11 s total (house baseline
  line-guess scores 200,000 on the same set).
- Solved: i001–i006 (small + medium). The four 60–70 puzzles resist
  line solving + probing + DFS: probing leaves ~4,000 of ~4,300 cells
  unknown and the search tree is enormous (millions of work units
  without progress, verified against the kit's own reference solver).
