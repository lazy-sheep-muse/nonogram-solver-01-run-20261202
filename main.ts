// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// One program answers 10 instances in one run. Method, per puzzle:
//   1. exact line solving (forward-backward DP per line) to a fixed point;
//   2. loopy belief propagation over the row/column factor graph, with exact
//      weighted line DP as the factor computation, to get per-cell marginals;
//   3. batch decimation: fix every cell whose belief is beyond 0.99999, then
//      go back to (1); a batch that leads to a dead end is undone by the DFS
//      in (4), which branches on the least-confident cell of the failed batch;
//   4. when few cells are left unknown, a probing depth-first search finishes
//      the puzzle (probing = trying each unknown cell both ways and keeping
//      what both trials agree on, plus backtracking).
// Everything is budgeted by WORK (line DP evaluations), never by the wall
// clock, so two executions write the same bytes. No network, no randomness,
// no environment reads except the input/output directories. All code ships
// in this file; nothing is read from outside the repository.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Work accounting. One unit = one boolean line solve; one weighted line
// marginals call costs 7 units (it measures ~7x a boolean solve: 233 us
// vs 32 us on this machine). Counting both in the same unit keeps the
// global limit a wall-time limit whatever the mix: at ~40k units/s,
// WORK_LIMIT bounds the whole run to ~25 s, far inside the 60 s wall.
// Each puzzle also gets its own share, small puzzles first, so a hard big
// puzzle can never starve the rest of the set.
// ---------------------------------------------------------------------------
let WORK = 0;
let WORK_LIMIT = 1000000;
let WORK_DEADLINE = Infinity; // per-puzzle work cap; set before each puzzle
let WORK_MARG = 0; // weighted line marginal evaluations (BP)
let WORK_BOOL = 0; // exact boolean line solves
const DEBUG = process.env.MAKEFUN_DEBUG === '1';
function debug(...args) {
  if (DEBUG) console.error(...args);
}

function workLeft() {
  return Math.min(WORK_LIMIT - WORK, WORK_DEADLINE - WORK);
}
function spend(n) {
  WORK += n;
  return workLeft() >= 0;
}

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  for (let y = 0; y < H; y++) {
    if (!sameClue(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!sameClue(lineClue(Array.from({ length: H }, (_, y) => grid[y * W + x])), cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Exact line solve: every arrangement of the blocks consistent with the
// known cells, weighed; writes the cells every arrangement agrees on into
// `out`. False when no arrangement fits (a contradiction).
// ---------------------------------------------------------------------------
// Scratch buffers, reused across calls (single-threaded, no reentrancy):
// they are what keeps the per-call cost down at 60 s / 10 puzzles.
let SCRATCH = null;
function scratch(L, k) {
  if (!SCRATCH || SCRATCH.L < L || SCRATCH.k < k) {
    const l = Math.max(L, SCRATCH ? SCRATCH.L : 0, 128);
    const kk = Math.max(k, SCRATCH ? SCRATCH.k : 0, 64);
    SCRATCH = {
      L: l,
      k: kk,
      emptyBefore: new Int32Array(l + 1),
      filledBefore: new Int32Array(l + 1),
      fwdB: new Uint8Array((kk + 1) * (l + 1)),
      bwdB: new Uint8Array((kk + 1) * (l + 2)),
      canEmpty: new Uint8Array(l),
      fillMark: new Int32Array(l + 1),
      preF: new Float64Array(l + 1),
      preFbad: new Int32Array(l + 1),
      preFilled: new Int32Array(l + 1),
      fw: new Float64Array((kk + 1) * (l + 1)),
      bw: new Float64Array((kk + 1) * (l + 2)),
      p: new Float64Array(l),
    };
  }
  return SCRATCH;
}

function solveLine(line, clue, out) {
  spend(1);
  WORK_BOOL++;
  const L = line.length;
  const k = clue.length;
  const sc = scratch(L, k);
  const emptyBefore = sc.emptyBefore;
  const filledBefore = sc.filledBefore;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const fwd = sc.fwdB;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // column 0 of rows >= 1: no block fits in an empty range
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = sc.bwdB;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // column L of rows < k: blocks remain but no cells
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = sc.canEmpty;
  const fillMark = sc.fillMark;
  for (let c = 0; c < L; c++) canEmpty[c] = 0;
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place). Returns
// 'solved' | 'stuck' | 'contradiction' | 'budget'.
function lineSolve(puzzle, grid, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (workLeft() < 0) return 'budget';
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (workLeft() < 0) return 'budget';
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Weighted line marginals (log-space DP): P(cell filled) under per-cell
// log-odds weights w. Null on contradiction. Used by belief propagation.
// ---------------------------------------------------------------------------
const NEG = -1e100;
function logaddexp(a, b) {
  if (a === NEG) return b;
  if (b === NEG) return a;
  if (a < b) {
    const t = a;
    a = b;
    b = t;
  }
  return a + Math.log1p(Math.exp(b - a));
}

function lineMarginals(line, clue, w) {
  WORK += 7;
  WORK_MARG++;
  const L = line.length;
  const k = clue.length;
  const sc = scratch(L, k);
  const preF = sc.preF;
  const preFbad = sc.preFbad;
  const preFilled = sc.preFilled;
  preF[0] = 0;
  preFbad[0] = 0;
  preFilled[0] = 0;
  for (let i = 0; i < L; i++) {
    const c = line[i];
    let lf;
    let bad;
    if (c === EMPTY) {
      lf = 0;
      bad = 1;
    } else {
      lf = w[i];
      bad = 0;
    }
    preF[i + 1] = preF[i] + lf;
    preFbad[i + 1] = preFbad[i] + bad;
    preFilled[i + 1] = preFilled[i] + (c === FILLED ? 1 : 0);
  }
  const fillSum = (a, b) => (preFbad[b] - preFbad[a] > 0 ? NEG : preF[b] - preF[a]);
  const noFilled = (a, b) => preFilled[b] - preFilled[a] === 0;
  const logEmpty = (i) => (line[i] === FILLED ? NEG : 0);
  const W1 = L + 1;
  const fw = sc.fw;
  const fwN = (k + 1) * W1;
  for (let i = 0; i < fwN; i++) fw[i] = NEG;
  for (let i = 0; i <= L; i++) fw[i] = noFilled(0, i) ? 0 : NEG;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let best = NEG;
      const e1 = fw[j * W1 + i - 1];
      if (e1 !== NEG && logEmpty(i - 1) !== NEG) best = e1;
      const s = i - len;
      if (s >= 0) {
        const fs = fillSum(s, i);
        if (fs !== NEG) {
          let base = NEG;
          if (j === 1) base = fw[s];
          else if (s >= 1 && logEmpty(s - 1) !== NEG) base = fw[(j - 1) * W1 + s - 1];
          if (base !== NEG) best = logaddexp(best, base + fs);
        }
      }
      fw[j * W1 + i] = best;
    }
  }
  const logZ = fw[k * W1 + L];
  if (logZ === NEG) return null;
  const W2 = L + 2;
  const bw = sc.bw;
  const bwN = (k + 1) * W2;
  for (let i = 0; i < bwN; i++) bw[i] = NEG;
  for (let i = 0; i <= L; i++) bw[k * W2 + i] = noFilled(i, L) ? 0 : NEG;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let best = NEG;
      const e1 = bw[j * W2 + i + 1];
      if (e1 !== NEG && logEmpty(i) !== NEG) best = e1;
      const e = i + len;
      if (e <= L) {
        const fs = fillSum(i, e);
        if (fs !== NEG) {
          let base = NEG;
          if (j === k - 1) base = bw[k * W2 + e];
          else if (e < L && logEmpty(e) !== NEG) base = bw[(j + 1) * W2 + e + 1];
          if (base !== NEG) best = logaddexp(best, base + fs);
        }
      }
      bw[j * W2 + i] = best;
    }
  }
  const p = sc.p; // NOTE: reused buffer; the caller must consume it before the next lineMarginals call
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      p[c] = 1;
      continue;
    }
    if (line[c] === EMPTY) {
      p[c] = 0;
      continue;
    }
    let acc = NEG;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = c - len + 1; s <= c; s++) {
        if (s < 0 || s + len > L) continue;
        const fs = fillSum(s, s + len);
        if (fs === NEG) continue;
        let left = NEG;
        if (j === 0) left = fw[s];
        else if (s >= 1 && logEmpty(s - 1) !== NEG) left = fw[j * W1 + s - 1];
        if (left === NEG) continue;
        const e = s + len;
        let right = NEG;
        if (j === k - 1) right = bw[k * W2 + e];
        else if (e < L && logEmpty(e) !== NEG) right = bw[(j + 1) * W2 + e + 1];
        if (right === NEG) continue;
        acc = logaddexp(acc, left + fs + right);
      }
    }
    p[c] = acc === NEG ? 0 : Math.exp(acc - logZ);
  }
  return p;
}

// ---------------------------------------------------------------------------
// Belief propagation. R/C are the factor-to-cell log-odds messages (row /
// column), kept across calls so a child node warm-starts from its parent.
// Returns the per-cell belief p (Float64Array) or null on contradiction.
// ---------------------------------------------------------------------------
const BP_THRESH = 0.99999;

function runBP(puzzle, grid, R, C, maxSweeps, tol) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowLine = new Int8Array(W);
  const colLine = new Int8Array(H);
  const wRow = new Float64Array(W);
  const wCol = new Float64Array(H);
  const damp = 0.5;
  for (let s = 0; s < maxSweeps; s++) {
    if (workLeft() < 0) return 'budget';
    let maxd = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        rowLine[x] = grid[y * W + x];
        wRow[x] = C[y * W + x];
      }
      const pr = lineMarginals(rowLine, rows[y], wRow);
      if (pr === null) return null;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        const pc = Math.min(0.9999999, Math.max(0.0000001, pr[x]));
        const msg = Math.log(pc / (1 - pc)) - wRow[x];
        const nv = damp * R[y * W + x] + (1 - damp) * msg;
        const d = Math.abs(nv - R[y * W + x]);
        if (d > maxd) maxd = d;
        R[y * W + x] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        colLine[y] = grid[y * W + x];
        wCol[y] = R[y * W + x];
      }
      const pr = lineMarginals(colLine, cols[x], wCol);
      if (pr === null) return null;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        const pc = Math.min(0.9999999, Math.max(0.0000001, pr[y]));
        const msg = Math.log(pc / (1 - pc)) - wCol[y];
        const nv = damp * C[y * W + x] + (1 - damp) * msg;
        const d = Math.abs(nv - C[y * W + x]);
        if (d > maxd) maxd = d;
        C[y * W + x] = nv;
      }
    }
    if (maxd < tol) break;
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    belief[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : 1 / (1 + Math.exp(-(R[i] + C[i])));
  }
  return belief;
}

// ---------------------------------------------------------------------------
// Probing: line solving, then each unknown cell tried both ways; a value
// that contradicts is ruled out, and the cells both trials agree on are
// set. Changes `grid` in place. Returns 'solved' | 'stuck' |
// 'contradiction' | 'budget'.
// ---------------------------------------------------------------------------
function trialSolve(puzzle, grid, cell, value) {
  const { width: W, height: H } = puzzle;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const st = lineSolve(puzzle, g, dr, dc);
  return { grid: g, status: st };
}

function probe(puzzle, grid) {
  let st = lineSolve(puzzle, grid);
  if (st !== 'stuck') return st;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (workLeft() < 0) return 'budget';
      const a = trialSolve(puzzle, grid, cell, FILLED);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trialSolve(puzzle, grid, cell, EMPTY);
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'budget' || b.status === 'budget') return 'budget';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          st = lineSolve(puzzle, grid);
          if (st !== 'stuck') return st;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Residual search: probing DFS over the cells line solving leaves unknown.
// `belief` (optional) orders branch cells and values. Returns the solved
// grid, null (proven unsatisfiable), or 'budget'.
// ---------------------------------------------------------------------------
function branchCell(puzzle, grid, belief) {
  const { width: W, height: H } = puzzle;
  if (belief) {
    let best = -1;
    let bestConf = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const conf = Math.abs(belief[i] - 0.5);
      if (conf > bestConf) {
        bestConf = conf;
        best = i;
      }
    }
    return best;
  }
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

function searchResidual(puzzle, grid, belief, depth) {
  // Probing at every node, like the kit's reference search: it is what keeps
  // the tree small on the residual core (plain line solving alone explodes).
  const st = probe(puzzle, grid);
  if (st === 'solved') return grid;
  if (st === 'contradiction') return null;
  if (st === 'budget') return 'budget';
  const cell = branchCell(puzzle, grid, belief);
  if (cell < 0) return null;
  const order =
    belief && belief[cell] < 0.5 ? [EMPTY, FILLED] : [FILLED, EMPTY];
  for (const v of order) {
    if (workLeft() < 0) return 'budget';
    const g = grid.slice();
    g[cell] = v;
    const r = searchResidual(puzzle, g, belief, depth + 1);
    if (r === 'budget') return 'budget';
    if (r !== null) return r;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Top-level puzzle solve: BP decimation with backtracking. Each node:
// propagate, run BP, batch-fix the cells beyond the threshold (fast path);
// if that subtree fails, branch on the least-confident cell of the failed
// batch, unlikely value first (slow path). Small residuals go straight to
// the probing search. Returns the solved grid or null.
// ---------------------------------------------------------------------------
const RESIDUAL_CELLS = 400;

// Belief propagation runs only at shallow nodes (depth < BP_DEPTH): a BP
// run costs thousands of weighted line evaluations, and a deep search tree
// that re-runs it at every node burns the whole budget on messages instead
// of searching (and steers the tree away from the branch that solves it).
// Deep nodes branch on one cell and rely on exact propagation + probing,
// which cost boolean line solves only.
// Isolate the cell of a confidence-ordered batch whose addition first
// makes the grid contradict (binary search over the prefix length:
// contradiction is monotone in the set of fixed cells). The batch is
// sorted most-confident first, so the isolated cell is the most likely
// wrong fix. Returns {index} or {solved} when a prefix already solves the
// puzzle, or 'budget' when the work runs out.
function isolateCulprit(puzzle, grid, batch) {
  let lo = 0; // prefix lo is consistent (prefix 0 is the grid itself)
  let hi = batch.length; // prefix hi contradicts (the whole batch does)
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    const g = grid.slice();
    for (let i = 0; i < mid; i++) g[batch[i][0]] = batch[i][1];
    const st = lineSolve(puzzle, g);
    if (st === 'budget') return 'budget';
    if (st === 'solved') return { solved: g };
    if (st === 'contradiction') hi = mid;
    else lo = mid;
  }
  return { index: hi - 1 };
}

const BP_DEPTH = 2;

function solveNode(puzzle, grid, R, C, sweeps, depth, belief) {
  const st = lineSolve(puzzle, grid);
  if (st === 'solved') return grid;
  if (st === 'contradiction') return null;
  if (st === 'budget') return 'budget';
  const unk = countUnknown(grid);
  if (unk <= RESIDUAL_CELLS) {
    // Beliefs handed down are stale (computed on an ancestor grid, before
    // the batch): they mislead the residual search's branch choice, so
    // search without them, on the shortest-line heuristic.
    return searchResidual(puzzle, grid, null, 0);
  }
  if (depth >= BP_DEPTH) {
    // Deep node: no fresh BP. A single-cell search over a large unknown
    // set is hopeless here (it burns the budget line-solving instead of
    // backtracking to a branch where BP runs again), so give up fast and
    // let the ancestors try their other branches.
    if (unk > 800) return null;
    // Branch on the first unknown cell of the shortest line (the beliefs
    // handed down are stale here, so they do not order the branch).
    const cell = branchCell(puzzle, grid, null);
    if (cell < 0) return null;
    const order = [FILLED, EMPTY];
    for (const v of order) {
      if (workLeft() < 0) return 'budget';
      const g = grid.slice();
      g[cell] = v;
      const r = solveNode(puzzle, g, R, C, 0, depth + 1, belief);
      if (r === 'budget') return 'budget';
      if (r !== null) return r;
    }
    return null;
  }
  belief = runBP(puzzle, grid, R, C, sweeps, depth === 0 ? 0.02 : 0.05);
  if (belief === 'budget') return 'budget';
  if (belief === null) return null;
  // Batch: every unknown cell beyond the threshold, most confident first.
  const batch = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    if (belief[i] >= BP_THRESH) batch.push([i, FILLED, belief[i]]);
    else if (belief[i] <= 1 - BP_THRESH) batch.push([i, EMPTY, 1 - belief[i]]);
  }
  batch.sort((a, b) => b[2] - a[2] || a[0] - b[0]);
  if (batch.length === 0) {
    // Nothing extreme: branch on the most confident cell, likely value first.
    const cell = branchCell(puzzle, grid, belief);
    if (cell < 0) return null;
    const order = belief[cell] < 0.5 ? [EMPTY, FILLED] : [FILLED, EMPTY];
    for (const v of order) {
      if (workLeft() < 0) return 'budget';
      const g = grid.slice();
      g[cell] = v;
      const r = solveNode(puzzle, g, R.slice(), C.slice(), 25, depth + 1, belief);
      if (r === 'budget') return 'budget';
      if (r !== null) return r;
    }
    return null;
  }
  // Apply the whole batch and check it before recursing.
  const gFast = grid.slice();
  for (const [cell, v] of batch) gFast[cell] = v;
  const stFast = lineSolve(puzzle, gFast);
  if (stFast === 'solved') return gFast;
  if (stFast === 'budget') return 'budget';
  if (stFast === 'contradiction') {
    // The batch itself is inconsistent: isolate the cell whose addition
    // first contradicts and branch on it, opposite value first (it is the
    // most likely wrong fix; the other value is tried too, so an innocent
    // culprit costs one more round, not the puzzle).
    const iso = isolateCulprit(puzzle, grid, batch);
    if (iso === 'budget') return 'budget';
    if (iso.solved) return iso.solved;
    const [cell, v] = batch[iso.index];
    const order = v === FILLED ? [EMPTY, FILLED] : [FILLED, EMPTY];
    for (const val of order) {
      if (workLeft() < 0) return 'budget';
      const g = grid.slice();
      g[cell] = val;
      const r = solveNode(puzzle, g, R.slice(), C.slice(), 25, depth + 1, belief);
      if (r === 'budget') return 'budget';
      if (r !== null) return r;
    }
    return null;
  }
  // Consistent batch: recurse into it (fast path).
  const fast = solveNode(puzzle, gFast, R.slice(), C.slice(), 25, depth + 1, belief);
  if (fast === 'budget') return 'budget';
  if (fast !== null) return fast;
  // The batch was consistent but the subtree below it is unsatisfiable:
  // fall back to branching on its least-confident cell, both values.
  const [cell, v] = batch[batch.length - 1];
  const order = v === FILLED ? [EMPTY, FILLED] : [FILLED, EMPTY];
  for (const val of order) {
    if (workLeft() < 0) return 'budget';
    const g = grid.slice();
    g[cell] = val;
    const r = solveNode(puzzle, g, R.slice(), C.slice(), 25, depth + 1, belief);
    if (r === 'budget') return 'budget';
    if (r !== null) return r;
  }
  return null;
}

function solvePuzzle(puzzle, budget) {
  WORK_DEADLINE = WORK + budget;
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const R = new Float64Array(puzzle.width * puzzle.height);
  const C = new Float64Array(puzzle.width * puzzle.height);
  const solved = solveNode(puzzle, grid, R, C, 60, 0, null);
  WORK_DEADLINE = Infinity;
  if (solved !== null && solved !== 'budget') return { grid: solved, status: 'solved' };
  if (solved === 'budget') return { grid, status: 'budget' };
  return { grid, status: 'failed' };
}

// Best-effort answer for an unsolved puzzle: the propagated partial grid
// with unknown cells filled by their last belief (or empty when unknown).
function bestEffort(puzzle, grid, belief) {
  const out = new Int8Array(grid.length);
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === FILLED) out[i] = FILLED;
    else if (grid[i] === EMPTY) out[i] = EMPTY;
    else out[i] = belief && belief[i] >= 0.5 ? FILLED : EMPTY;
  }
  return out;
}

function gridText(puzzle, grid) {
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let s = '';
    for (let x = 0; x < puzzle.width; x++) s += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: solve every instance in /input, write /output/<id>/solution.txt.
// Puzzles are attempted smallest first so cheap wins never wait behind a
// hard big puzzle; each puzzle's work share is proportional to its size and
// unspent work rolls forward to the later, bigger puzzles.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  return { id, puzzle, cells: puzzle.width * puzzle.height };
});
puzzles.sort((a, b) => a.cells - b.cells || (a.id < b.id ? -1 : 1));
const totalCells = puzzles.reduce((s, p) => s + p.cells, 0);
let pool = WORK_LIMIT;
for (const { id, puzzle, cells } of puzzles) {
  const share = Math.floor((WORK_LIMIT * cells) / totalCells);
  const budget = Math.min(pool, share * 3, 350000);
  pool -= budget;
  const before = WORK;
  const beforeMarg = WORK_MARG;
  const beforeBool = WORK_BOOL;
  const { grid, status } = solvePuzzle(puzzle, budget);
  const spent = WORK - before;
  pool += Math.max(0, budget - spent);
  debug(
    id,
    puzzle.width + 'x' + puzzle.height,
    'status=' + status,
    'budget=' + budget,
    'work=' + spent,
    '(marg ' + (WORK_MARG - beforeMarg) + ' bool ' + (WORK_BOOL - beforeBool) + ')',
    'poolLeft=' + pool,
  );
  let finalGrid = grid;
  if (status !== 'solved') {
    // One last cheap propagation for a tidier best-effort answer.
    lineSolve(puzzle, grid);
    finalGrid = bestEffort(puzzle, grid, null);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, finalGrid));
}
