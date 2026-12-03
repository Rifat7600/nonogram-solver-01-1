# Nonogram Solver

A nonogram solver for the make.fun bounty
[nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202).

![Bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Rifat7600/nonogram-solver-01-1/rank.svg)
![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Rifat7600/nonogram-solver-01-1/reward.svg)

## Method

Exact line solving by dynamic programming (forward/backward DP over
each line's blocks), constraint propagation through a worklist,
iterative one-sided probing (try the less likely value of each
unknown cell; a contradiction forces the other value), and a
deterministic depth-first search on whatever small core is left.
Puzzles whose first probing round forces almost nothing on a large
grid are answered with a row-satisfying grid (each row's leftmost
placement) instead of burning the whole search budget.

## Usage

```
node main.ts
```

Reads `/input/<id>/puzzle.txt` for every instance directory and
writes `/output/<id>/solution.txt`. Node 22, standard library only.
No wall clock, no randomness: two runs on the same set produce
byte-identical output. The whole 10-puzzle practice set finishes
in about 19 seconds, well inside the 60 second wall.

## Practice score

6/10 on the kit practice set (mean 600, score 600,000): the six
smaller instances solve exactly; the four 60–70 instances are
answered with row-satisfying grids.

## License

MIT. See [LICENSE](LICENSE).
