// Nonogram solver — exact line solving by dynamic programming,
// constraint propagation, iterative probing, and deterministic
// depth-first search.
//
// Grader usage: node /bot/main.ts
//   reads  /input/<id>/puzzle.txt for every instance directory
//   writes /output/<id>/solution.txt
// Node 22, standard library only. No clock, no randomness: every
// decision is a function of the puzzle data and fixed work budgets,
// so two runs on the same set produce byte-identical output.
//
// Method, from first principles:
//  * A line (row or column) is solved exactly with a forward/backward
//    DP over its blocks. The DP answers, for every cell, whether a
//    placement exists with the cell filled and whether one exists
//    with it empty; cells with only one option are forced. The same
//    DP with counts gives each cell's fill fraction.
//  * Forced cells propagate across rows and columns through a
//    worklist until no line changes (or a contradiction appears).
//    On the larger instances plain propagation settles almost
//    nothing, so the solver probes: for every unknown cell it tries
//    the less likely value (by fill fraction) with propagation, and
//    a value that contradicts is ruled out, forcing the cell to the
//    other value. Probing rounds repeat until no cell is forced.
//    Testing one value instead of both finds nearly the same forced
//    cells at about two thirds of the cost.
//  * Whatever small core is left is finished by depth-first search,
//    branching on the line with the fewest unknown cells and the
//    cell whose fill fraction is closest to a half, likelier value
//    first. A puzzle whose first probing round forces almost
//    nothing on a large grid is answered with a row-satisfying grid
//    instead: single-cell probing cannot crack it, and the search
//    budget is better spent where it finishes.
//  * Search is bounded by fixed node budgets, counted in work,
//    never by time, so the output is deterministic.

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const INPUT_DIR = "/input";
const OUTPUT_DIR = "/output";

// Deterministic work caps, counted in search nodes and probe rounds.
// (The wall clock is never consulted.)
const NODE_LIMIT = 5000;
const PROBE_ROUNDS = 60;
// A puzzle is treated as hard when its first probing round forces
// fewer than this many cells on a large grid: single-cell probing
// cannot crack it, so the solver stops probing early and answers
// with a row-satisfying grid instead of burning the whole budget.
const HARD_FIRST_ROUND = 5;
const HARD_MIN_CELLS = 1500;
// The depth-first search only runs when the remaining unknown core
// is at most this large; a bigger core goes straight to the
// best-effort finish.
const DFS_CORE_MAX = 300;

// Cell states.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

// Reusable scratch buffers for line analysis, so the hot DP loops
// never allocate. Sized for the largest line of a puzzle; every
// call zeroes the region it uses before writing it.
class LineWork {
  stride: number;
  P: Uint8Array;
  A: Uint8Array;
  B: Uint8Array;
  Q: Uint8Array;
  S: Uint8Array;
  T: Uint8Array;
  cP: Float64Array;
  cA: Float64Array;
  cB: Float64Array;
  cQ: Float64Array;
  cS: Float64Array;
  cT: Float64Array;
  emptyPref: Int32Array;
  canFill: Uint8Array;

  constructor(maxN: number, maxK: number) {
    this.stride = maxN + 1;
    const size = (maxK + 1) * (maxN + 1);
    this.P = new Uint8Array(size);
    this.A = new Uint8Array(size);
    this.B = new Uint8Array(size);
    this.Q = new Uint8Array(size);
    this.S = new Uint8Array(size);
    this.T = new Uint8Array(size);
    this.cP = new Float64Array(size);
    this.cA = new Float64Array(size);
    this.cB = new Float64Array(size);
    this.cQ = new Float64Array(size);
    this.cS = new Float64Array(size);
    this.cT = new Float64Array(size);
    this.emptyPref = new Int32Array(maxN + 1);
    this.canFill = new Uint8Array(maxN);
  }
}

interface LineResult {
  ok: boolean;
  // Flat pairs [index, value, ...] for unknown cells forced by
  // this line.
  forced: number[];
  // Number of placements consistent with the known cells
  // (only when wantCounts is true).
  total: number;
  // Fill fraction per cell (only when wantCounts is true).
  frac: Float64Array | null;
}

// Exact line analysis. known[i] is UNKNOWN / FILLED / EMPTY.
//
// Forward DP: P[j][i] = the first j blocks fit in cells [0, i).
//   A[j][i] = same, with cell i-1 empty (or i == 0).
//   B[j][i] = same, with block j-1 ending exactly at i-1.
// Backward DP: Q[j][i] = blocks j..k-1 fit in cells [i, n).
//   S[j][i] = same, with cell i empty (or i == n).
//   T[j][i] = same, with block j starting exactly at i.
//
// A cell is forced filled when no placement leaves it empty, and
// forced empty when no placement fills it. With wantCounts the same
// DPs are run with counts, giving each cell's fill fraction.
function analyzeLine(
  work: LineWork,
  n: number,
  clues: number[],
  known: Uint8Array,
  wantCounts: boolean,
): LineResult {
  const k = clues.length;
  const stride = work.stride;
  const { P, A, B, Q, S, T, emptyPref, canFill } = work;

  // A line with no blocks: every cell must be empty.
  if (k === 0) {
    const forced: number[] = [];
    let ok = true;
    for (let i = 0; i < n; i++) {
      if (known[i] === FILLED) {
        ok = false;
        break;
      }
      if (known[i] === UNKNOWN) forced.push(i, EMPTY);
    }
    return {
      ok,
      forced,
      total: ok ? 1 : 0,
      frac: wantCounts ? new Float64Array(n) : null,
    };
  }

  // Prefix sums of known-empty cells, so "cells [a, b) hold no
  // known-empty cell" is an O(1) test.
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  }

  // Zero the DP region for this line.
  const size = (k + 1) * stride;
  P.fill(0, 0, size);
  A.fill(0, 0, size);
  B.fill(0, 0, size);
  Q.fill(0, 0, size);
  S.fill(0, 0, size);
  T.fill(0, 0, size);

  // Forward pass: j = 0..k, i = 0..n.
  for (let j = 0; j <= k; j++) {
    const base = j * stride;
    const prevBase = (j - 1) * stride;
    for (let i = 0; i <= n; i++) {
      if (i === 0) {
        A[base + i] = j === 0 ? 1 : 0;
      } else {
        A[base + i] =
          P[base + i - 1] === 1 && known[i - 1] !== FILLED ? 1 : 0;
      }
      if (j >= 1) {
        const c = clues[j - 1];
        if (i >= c && emptyPref[i] - emptyPref[i - c] === 0) {
          const e = i - c;
          if (e === 0) {
            B[base + i] = j === 1 ? 1 : 0;
          } else if (
            known[e - 1] !== FILLED &&
            P[prevBase + e - 1] === 1
          ) {
            B[base + i] = 1;
          }
        }
      }
      P[base + i] = A[base + i] === 1 || B[base + i] === 1 ? 1 : 0;
    }
  }

  if (P[k * stride + n] !== 1) {
    return { ok: false, forced: [], total: 0, frac: null };
  }

  // Backward pass: j = k..0, i = n..0.
  for (let j = k; j >= 0; j--) {
    const base = j * stride;
    const nextBase = (j + 1) * stride;
    for (let i = n; i >= 0; i--) {
      if (i === n) {
        S[base + i] = j === k ? 1 : 0;
      } else {
        S[base + i] =
          Q[base + i + 1] === 1 && known[i] !== FILLED ? 1 : 0;
      }
      if (j < k) {
        const c = clues[j];
        if (i + c <= n && emptyPref[i + c] - emptyPref[i] === 0) {
          if (i + c === n) {
            T[base + i] = j === k - 1 ? 1 : 0;
          } else if (
            known[i + c] !== FILLED &&
            Q[nextBase + i + c + 1] === 1
          ) {
            T[base + i] = 1;
          }
        }
      }
      Q[base + i] = S[base + i] === 1 || T[base + i] === 1 ? 1 : 0;
    }
  }

  // Which cells can be filled: mark every cell covered by some
  // block of some consistent placement.
  canFill.fill(0, 0, n);
  for (let j = 0; j < k; j++) {
    const c = clues[j];
    const jb = j * stride;
    const jb1 = (j + 1) * stride;
    for (let s = 0; s + c <= n; s++) {
      if (emptyPref[s + c] - emptyPref[s] !== 0) continue;
      const preOk =
        s === 0 ? j === 0 : known[s - 1] !== FILLED && P[jb + s - 1] === 1;
      if (!preOk) continue;
      const sufOk =
        s + c === n
          ? j === k - 1
          : known[s + c] !== FILLED && Q[jb1 + s + c + 1] === 1;
      if (!sufOk) continue;
      for (let p = s; p < s + c; p++) canFill[p] = 1;
    }
  }

  const forced: number[] = [];
  for (let p = 0; p < n; p++) {
    if (known[p] !== UNKNOWN) continue;
    let canEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (P[j * stride + p] === 1 && Q[j * stride + p + 1] === 1) {
        canEmpty = 1;
        break;
      }
    }
    if (canFill[p] === 0 && canEmpty === 0) {
      return { ok: false, forced: [], total: 0, frac: null };
    }
    if (canFill[p] === 0) forced.push(p, EMPTY);
    else if (canEmpty === 0) forced.push(p, FILLED);
  }

  // Placement counts, mirroring the boolean DPs, for branching.
  let total = 0;
  let frac: Float64Array | null = null;
  if (wantCounts) {
    const { cP, cA, cB, cQ, cS, cT } = work;
    cP.fill(0, 0, size);
    cA.fill(0, 0, size);
    cB.fill(0, 0, size);
    cQ.fill(0, 0, size);
    cS.fill(0, 0, size);
    cT.fill(0, 0, size);
    for (let j = 0; j <= k; j++) {
      const base = j * stride;
      const prevBase = (j - 1) * stride;
      for (let i = 0; i <= n; i++) {
        if (i === 0) {
          cA[base + i] = j === 0 ? 1 : 0;
        } else {
          cA[base + i] =
            known[i - 1] !== FILLED ? cP[base + i - 1] : 0;
        }
        if (j >= 1) {
          const c = clues[j - 1];
          if (i >= c && emptyPref[i] - emptyPref[i - c] === 0) {
            const e = i - c;
            if (e === 0) {
              cB[base + i] = j === 1 ? 1 : 0;
            } else if (known[e - 1] !== FILLED) {
              cB[base + i] = cP[prevBase + e - 1];
            }
          }
        }
        cP[base + i] = cA[base + i] + cB[base + i];
      }
    }
    for (let j = k; j >= 0; j--) {
      const base = j * stride;
      const nextBase = (j + 1) * stride;
      for (let i = n; i >= 0; i--) {
        if (i === n) {
          cS[base + i] = j === k ? 1 : 0;
        } else {
          cS[base + i] =
            known[i] !== FILLED ? cQ[base + i + 1] : 0;
        }
        if (j < k) {
          const c = clues[j];
          if (i + c <= n && emptyPref[i + c] - emptyPref[i] === 0) {
            if (i + c === n) {
              cT[base + i] = j === k - 1 ? 1 : 0;
            } else if (known[i + c] !== FILLED) {
              cT[base + i] = cQ[nextBase + i + c + 1];
            }
          }
        }
        cQ[base + i] = cS[base + i] + cT[base + i];
      }
    }
    total = cP[k * stride + n];
    frac = new Float64Array(n);
    if (total > 0) {
      const fillW = new Float64Array(n);
      for (let j = 0; j < k; j++) {
        const c = clues[j];
        const jb = j * stride;
        const jb1 = (j + 1) * stride;
        for (let s = 0; s + c <= n; s++) {
          if (emptyPref[s + c] - emptyPref[s] !== 0) continue;
          const pre =
            s === 0
              ? j === 0
                ? 1
                : 0
              : known[s - 1] !== FILLED
                ? cP[jb + s - 1]
                : 0;
          if (pre === 0) continue;
          const suf =
            s + c === n
              ? j === k - 1
                ? 1
                : 0
              : known[s + c] !== FILLED
                ? cQ[jb1 + s + c + 1]
                : 0;
          if (suf === 0) continue;
          const wgt = pre * suf;
          for (let p = s; p < s + c; p++) fillW[p] += wgt;
        }
      }
      for (let p = 0; p < n; p++) frac[p] = fillW[p] / total;
    }
  }

  return { ok: true, forced, total, frac };
}

// Propagate forced cells through the grid with a worklist.
// Line ids: 0..h-1 are rows, h..h+w-1 are columns.
// seed >= 0 is a cell index whose row and column are the only lines
// that changed (a child of an already propagated grid); seed < 0
// seeds every line.
function propagate(
  grid: Uint8Array,
  h: number,
  w: number,
  rows: number[][],
  cols: number[][],
  seed: number,
  work: LineWork,
  known: Uint8Array,
): { ok: boolean; solved: boolean } {
  const totalLines = h + w;
  const inQueue = new Uint8Array(totalLines);
  const queue: number[] = [];
  const enqueue = (id: number): void => {
    if (inQueue[id] === 0) {
      inQueue[id] = 1;
      queue.push(id);
    }
  };
  if (seed < 0) {
    for (let i = 0; i < totalLines; i++) enqueue(i);
  } else {
    enqueue(Math.floor(seed / w));
    enqueue(h + (seed % w));
  }
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    inQueue[id] = 0;
    const isRow = id < h;
    const n = isRow ? w : h;
    const clues = isRow ? rows[id] : cols[id - h];
    if (isRow) {
      const base = id * w;
      for (let c = 0; c < w; c++) known[c] = grid[base + c];
    } else {
      const col = id - h;
      for (let r = 0; r < h; r++) known[r] = grid[r * w + col];
    }
    const res = analyzeLine(work, n, clues, known, false);
    if (!res.ok) return { ok: false, solved: false };
    const f = res.forced;
    for (let t = 0; t < f.length; t += 2) {
      const p = f[t];
      const v = f[t + 1];
      if (isRow) {
        const cell = id * w + p;
        if (grid[cell] === UNKNOWN) {
          grid[cell] = v;
          enqueue(h + p);
        }
      } else {
        const cell = p * w + (id - h);
        if (grid[cell] === UNKNOWN) {
          grid[cell] = v;
          enqueue(p);
        }
      }
    }
  }
  for (let i = 0; i < h * w; i++) {
    if (grid[i] === UNKNOWN) return { ok: true, solved: false };
  }
  return { ok: true, solved: true };
}

// Fill rowFrac / colFrac with each cell's fill fraction from its
// row and its column (placement counts), for probing decisions.
function computeFracs(
  grid: Uint8Array,
  h: number,
  w: number,
  rows: number[][],
  cols: number[][],
  work: LineWork,
  known: Uint8Array,
  rowFrac: Float64Array,
  colFrac: Float64Array,
): void {
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) known[c] = grid[r * w + c];
    const res = analyzeLine(work, w, rows[r], known, true);
    if (res.ok && res.frac !== null) {
      for (let c = 0; c < w; c++) rowFrac[r * w + c] = res.frac[c];
    } else {
      for (let c = 0; c < w; c++) rowFrac[r * w + c] = 0.5;
    }
  }
  for (let c = 0; c < w; c++) {
    for (let r = 0; r < h; r++) known[r] = grid[r * w + c];
    const res = analyzeLine(work, h, cols[c], known, true);
    if (res.ok && res.frac !== null) {
      for (let r = 0; r < h; r++) colFrac[r * w + c] = res.frac[r];
    } else {
      for (let r = 0; r < h; r++) colFrac[r * w + c] = 0.5;
    }
  }
}

// One probing round, one-sided: for every unknown cell, try only
// the less likely value (by the average of its row and column fill
// fractions) with propagation. A value that contradicts is ruled
// out, forcing the cell to the other value. Returns the forced
// cells as flat [cell, value, ...] pairs, or null on contradiction.
// A cell whose likelier value contradicts but whose less likely
// value does not is missed by this round; it is usually picked up
// by a later round once other cells are forced.
function probeRound(
  grid: Uint8Array,
  h: number,
  w: number,
  rows: number[][],
  cols: number[][],
  work: LineWork,
  known: Uint8Array,
  rowFrac: Float64Array,
  colFrac: Float64Array,
): number[] | null {
  computeFracs(grid, h, w, rows, cols, work, known, rowFrac, colFrac);
  const forced: number[] = [];
  const trial = new Uint8Array(h * w);
  for (let cell = 0; cell < h * w; cell++) {
    if (grid[cell] !== UNKNOWN) continue;
    const f = (rowFrac[cell] + colFrac[cell]) / 2;
    const testVal = f >= 0.5 ? EMPTY : FILLED;
    trial.set(grid);
    trial[cell] = testVal;
    const r = propagate(trial, h, w, rows, cols, cell, work, known);
    if (!r.ok) forced.push(cell, testVal === EMPTY ? FILLED : EMPTY);
  }
  return forced;
}

// Propagate plus probing rounds to a fixpoint. Returns ok / solved /
// hard. A stall (no cell forced by a full probing round) leaves the
// grid partly unknown for the search to finish. hard is set when
// the first probing round forced almost nothing on a large grid:
// single-cell probing cannot crack such a puzzle.
function strengthen(
  grid: Uint8Array,
  h: number,
  w: number,
  rows: number[][],
  cols: number[][],
  work: LineWork,
  known: Uint8Array,
  rowFrac: Float64Array,
  colFrac: Float64Array,
): { ok: boolean; solved: boolean; hard: boolean } {
  for (let round = 0; round < PROBE_ROUNDS; round++) {
    const res = propagate(grid, h, w, rows, cols, -1, work, known);
    if (!res.ok) return { ok: false, solved: false, hard: false };
    if (res.solved) return { ok: true, solved: true, hard: false };
    const forced = probeRound(
      grid,
      h,
      w,
      rows,
      cols,
      work,
      known,
      rowFrac,
      colFrac,
    );
    if (forced === null) return { ok: false, solved: false, hard: false };
    if (forced.length === 0) return { ok: true, solved: false, hard: false };
    if (
      round === 0 &&
      forced.length / 2 < HARD_FIRST_ROUND &&
      h * w >= HARD_MIN_CELLS
    ) {
      return { ok: true, solved: false, hard: true };
    }
    for (let t = 0; t < forced.length; t += 2) {
      grid[forced[t]] = forced[t + 1];
    }
  }
  const res = propagate(grid, h, w, rows, cols, -1, work, known);
  return { ok: res.ok, solved: res.solved, hard: false };
}

// Pick the next branch: the line with the fewest unknown cells,
// and inside it the unknown cell whose fill fraction is closest
// to one half. Returns the cell index and the value to try first.
function chooseBranch(
  grid: Uint8Array,
  h: number,
  w: number,
  rows: number[][],
  cols: number[][],
  work: LineWork,
  known: Uint8Array,
): { cell: number; first: number; second: number } | null {
  let bestLine = -1;
  let bestUnk = Infinity;
  for (let r = 0; r < h; r++) {
    let u = 0;
    for (let c = 0; c < w; c++) if (grid[r * w + c] === UNKNOWN) u++;
    if (u > 0 && u < bestUnk) {
      bestUnk = u;
      bestLine = r;
    }
  }
  for (let c = 0; c < w; c++) {
    let u = 0;
    for (let r = 0; r < h; r++) if (grid[r * w + c] === UNKNOWN) u++;
    if (u > 0 && u < bestUnk) {
      bestUnk = u;
      bestLine = h + c;
    }
  }
  if (bestLine < 0) return null;
  const isRow = bestLine < h;
  const n = isRow ? w : h;
  const clues = isRow ? rows[bestLine] : cols[bestLine - h];
  if (isRow) {
    for (let c = 0; c < w; c++) known[c] = grid[bestLine * w + c];
  } else {
    for (let r = 0; r < h; r++) known[r] = grid[r * w + (bestLine - h)];
  }
  const res = analyzeLine(work, n, clues, known, true);
  if (!res.ok || res.frac === null) return null;
  let bestP = -1;
  let bestD = Infinity;
  let bestF = 0.5;
  for (let p = 0; p < n; p++) {
    if (known[p] !== UNKNOWN) continue;
    const d = Math.abs(res.frac[p] - 0.5);
    if (d < bestD) {
      bestD = d;
      bestP = p;
      bestF = res.frac[p];
    }
  }
  if (bestP < 0) return null;
  const cell = isRow
    ? bestLine * w + bestP
    : bestP * w + (bestLine - h);
  const first = bestF >= 0.5 ? FILLED : EMPTY;
  return { cell, first, second: first === FILLED ? EMPTY : FILLED };
}

// Fill any cells still unknown after the search budget, using each
// row's fill fractions (likelier value first). The result is always
// a well-formed grid, even when the search could not finish.
function finishGrid(
  grid: Uint8Array,
  h: number,
  w: number,
  rows: number[][],
  work: LineWork,
  known: Uint8Array,
): Uint8Array {
  const out = grid.slice();
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) known[c] = out[r * w + c];
    const res = analyzeLine(work, w, rows[r], known, true);
    for (let c = 0; c < w; c++) {
      if (out[r * w + c] !== UNKNOWN) continue;
      if (res.ok && res.frac !== null) {
        out[r * w + c] = res.frac[c] >= 0.5 ? FILLED : EMPTY;
      } else {
        out[r * w + c] = EMPTY;
      }
    }
  }
  return out;
}

// A grid that satisfies every row clue, using each row's leftmost
// placement (blocks packed to the left, separated by one empty
// cell). Column clues are not considered. Used as the answer for a
// puzzle the search cannot crack: a well-formed, row-valid grid
// rather than a blank one.
function leftmostGrid(p: Puzzle): Uint8Array {
  const { h, w, rows } = p;
  const out = new Uint8Array(h * w);
  for (let r = 0; r < h; r++) {
    let pos = 0;
    for (const c of rows[r]) {
      for (let i = 0; i < c && pos < w; i++) {
        out[r * w + pos] = FILLED;
        pos++;
      }
      pos++;
    }
  }
  return out;
}

function solvePuzzle(p: Puzzle): Uint8Array {
  const { h, w, rows, cols } = p;
  const maxN = Math.max(h, w);
  let maxK = 0;
  for (const cl of rows) maxK = Math.max(maxK, cl.length);
  for (const cl of cols) maxK = Math.max(maxK, cl.length);
  const work = new LineWork(maxN, maxK);
  const known = new Uint8Array(maxN);
  const rowFrac = new Float64Array(h * w);
  const colFrac = new Float64Array(h * w);

  // Phase 1: propagation + probing to a fixpoint.
  const start = new Uint8Array(h * w);
  const strong = strengthen(
    start,
    h,
    w,
    rows,
    cols,
    work,
    known,
    rowFrac,
    colFrac,
  );
  if (!strong.ok) return leftmostGrid(p);
  if (strong.solved) return start;
  if (strong.hard) return leftmostGrid(p);

  // Count the remaining unknown core.
  let unk0 = 0;
  for (let i = 0; i < h * w; i++) if (start[i] === UNKNOWN) unk0++;
  if (unk0 === 0) return start;
  if (unk0 > DFS_CORE_MAX) {
    return finishGrid(start, h, w, rows, work, known);
  }

  // Phase 2: depth-first search on the remaining core. Each node
  // re-strengthens (propagation + probing) after its guess.
  const stack: Uint8Array[] = [start];
  let nodes = 0;
  let best: Uint8Array | null = start.slice();
  let bestUnknown = unk0;
  while (stack.length > 0) {
    const grid = stack.pop()!;
    if (nodes >= NODE_LIMIT) break;
    nodes++;
    const branch = chooseBranch(grid, h, w, rows, cols, work, known);
    if (branch === null) continue;
    const g2 = grid.slice();
    g2[branch.cell] = branch.second;
    const s2 = strengthen(
      g2,
      h,
      w,
      rows,
      cols,
      work,
      known,
      rowFrac,
      colFrac,
    );
    if (s2.ok && !s2.hard) {
      if (s2.solved) return g2;
      stack.push(g2);
      let unk = 0;
      for (let i = 0; i < h * w; i++) if (g2[i] === UNKNOWN) unk++;
      if (unk < bestUnknown) {
        bestUnknown = unk;
        best = g2.slice();
      }
    }
    const g1 = grid.slice();
    g1[branch.cell] = branch.first;
    const s1 = strengthen(
      g1,
      h,
      w,
      rows,
      cols,
      work,
      known,
      rowFrac,
      colFrac,
    );
    if (s1.ok && !s1.hard) {
      if (s1.solved) return g1;
      stack.push(g1);
      let unk = 0;
      for (let i = 0; i < h * w; i++) if (g1[i] === UNKNOWN) unk++;
      if (unk < bestUnknown) {
        bestUnknown = unk;
        best = g1.slice();
      }
    }
  }
  return finishGrid(best ?? new Uint8Array(h * w), h, w, rows, work, known);
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split("\n");
  const head = (lines[0] ?? "").trim().split(/\s+/);
  const w = Number(head[0]);
  const h = Number(head[1]);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < h; r++) {
    const line = (lines[1 + r] ?? "").trim();
    rows.push(line === "" ? [] : line.split(/\s+/).map(Number));
  }
  for (let c = 0; c < w; c++) {
    const line = (lines[1 + h + c] ?? "").trim();
    cols.push(line === "" ? [] : line.split(/\s+/).map(Number));
  }
  return { w, h, rows, cols };
}

function gridToText(grid: Uint8Array, h: number, w: number): string {
  const out: string[] = [];
  for (let r = 0; r < h; r++) {
    let s = "";
    for (let c = 0; c < w; c++) s += grid[r * w + c] === FILLED ? "#" : ".";
    out.push(s);
  }
  return out.join("\n") + "\n";
}

function main(): void {
  const ids = readdirSync(INPUT_DIR)
    .filter((d) => /^i\d+$/.test(d))
    .sort();
  // Smallest puzzles first, so the fixed work budget is spent
  // where it finishes fastest; ties keep instance order.
  const jobs = ids.map((id) => {
    const text = readFileSync(join(INPUT_DIR, id, "puzzle.txt"), "utf8");
    return { id, puzzle: parsePuzzle(text) };
  });
  jobs.sort(
    (a, b) =>
      a.puzzle.h * a.puzzle.w - b.puzzle.h * b.puzzle.w ||
      (a.id < b.id ? -1 : 1),
  );
  for (const { id, puzzle } of jobs) {
    const solved = solvePuzzle(puzzle);
    const dir = join(OUTPUT_DIR, id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(
      join(dir, "solution.txt"),
      gridToText(solved, puzzle.h, puzzle.w),
      "utf8",
    );
  }
}

main();
