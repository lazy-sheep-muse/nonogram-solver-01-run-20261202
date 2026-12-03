# Nonogram solver

Exact line solving + loopy belief propagation with batch decimation and a
backtracking probing search. One program (`main.ts`, Node 22, no
dependencies) answers 10 nonogram instances in one run, within a work budget
counted in line-solver evaluations, never by the wall clock, so two runs
write the same bytes.

Entry for make.fun `nonogram-solver-01-run-20261202` ($150, 50 paid places).

## Run

```sh
node main.ts            # reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
```

`MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR` override the directories (as in
the kit's starter).

## Method

1. Exact line DP (forward-backward over block placements) to a fixed point.
2. Loopy belief propagation over the row/column factor graph, using an exact
   weighted line DP for the factor messages, to get per-cell marginals.
3. Batch decimation: fix every cell whose belief is beyond 0.99999, then
   repeat from (1).
4. A batch that leads to a dead end is undone by branching on the
   least-confident cell of the failed batch; small residuals are finished by
   a probing depth-first search.

Work is counted in line DP evaluations and capped per puzzle and globally,
so the program always finishes inside the 60 s wall budget.
