// Nonogram solver: DP line solving + failed-literal probing + DFS backtracking.
// Written fresh for keen-dragon-891, nonogram-solver-01-run-20261202.
// Deterministic by construction: every budget is counted in work units
// (propagations, search nodes), never wall-clock time; no randomness,
// no clock reads, no environment-based variation. Cell values:
// 0 = unknown, 1 = filled, 2 = empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets, counted in operations and scaled by puzzle size only.
const PROBE_ROUNDS = 6; // max full probing sweeps per puzzle
const PROBE_TRIALS_SMALL = 6000; // max probe propagations, small puzzles
const PROBE_TRIALS_LARGE = 250; // max probe propagations, large puzzles
const DFS_NODES_SMALL = 3000; // cell-DFS fallback node budget, small puzzles
const DFS_NODES_LARGE = 2000; // cell-DFS fallback node budget, large puzzles
const DFS_LINE_NODES_SMALL = 8000; // line-branch node budget, small puzzles
const DFS_LINE_NODES_LARGE = 1500; // line-branch node budget, large puzzles

// Solve one line exactly with prefix/suffix dynamic programming.
// known[i] in {0,1,2}; clue = block lengths ([] means the whole line empty).
// Writes forced values into forced[i] (0 = not forced, else 1/2) and returns
// true when at least one placement is consistent with known, false when the
// line contradicts the known cells (no placement exists).
// Prefix tables: pre[i][j] = first j blocks fit in cells [0..i); preE is the
// same with cell i-1 required empty (or i == 0). Suffix tables mirror this:
// suf[i][j] = blocks j.. fit in cells [i..n); sufE requires cell i empty.
// A cell is possibly filled when some block can cover it with valid prefix
// and suffix around it; possibly empty when some split of the blocks leaves
// it out. A cell forced when only one of the two is possible.
function solveLine(known, n, clue, forced, scr) {
  const k = clue.length;
  for (let i = 0; i < n; i++) forced[i] = 0;
  if (k === 0) {
    for (let i = 0; i < n; i++) {
      if (known[i] === FILLED) return false;
      if (known[i] === UNKNOWN) forced[i] = EMPTY;
    }
    return true;
  }
  const W = k + 1;
  const { pre, preE, suf, sufE, diff } = scr;
  // Scratch tables are reused across calls: clear the boundary rows the
  // recurrences below never overwrite (pre row 0, suf row n).
  for (let j = 0; j <= k; j++) {
    pre[j] = 0;
    preE[j] = 0;
    suf[n * W + j] = 0;
    sufE[n * W + j] = 0;
  }
  // bad[i+1] counts cells among known[0..i] that cannot be filled.
  const bad = scr.bad;
  bad[0] = 0;
  for (let i = 0; i < n; i++) bad[i + 1] = bad[i] + (known[i] === EMPTY ? 1 : 0);
  const fits = (s, j) => bad[s + clue[j]] - bad[s] === 0;
  pre[0] = 1;
  preE[0] = 1;
  for (let i = 1; i <= n; i++) {
    const row = i * W;
    const prev = (i - 1) * W;
    const cellEmpty = known[i - 1] !== FILLED;
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (cellEmpty && pre[prev + j]) v = 1;
      if (j > 0) {
        const bl = clue[j - 1];
        if (i >= bl && fits(i - bl, j - 1) && preE[(i - bl) * W + j - 1]) v = 1;
      }
      pre[row + j] = v;
      preE[row + j] = cellEmpty && pre[prev + j] ? 1 : 0;
    }
  }
  if (!pre[n * W + k]) return false;
  suf[n * W + k] = 1;
  sufE[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const row = i * W;
    const next = (i + 1) * W;
    const cellEmpty = known[i] !== FILLED;
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (cellEmpty && suf[next + j]) v = 1;
      if (j < k) {
        const bl = clue[j];
        if (i + bl <= n && fits(i, j) && sufE[(i + bl) * W + j + 1]) v = 1;
      }
      suf[row + j] = v;
      sufE[row + j] = cellEmpty && suf[next + j] ? 1 : 0;
    }
  }
  // Mark every cell some valid block placement can cover, via a difference array.
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const bl = clue[j];
    for (let s = 0; s + bl <= n; s++) {
      // sufE past the block forces the separator cell after it to be empty.
      if (fits(s, j) && preE[s * W + j] && sufE[(s + bl) * W + j + 1]) {
        diff[s]++;
        diff[s + bl]--;
      }
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    const canFill = run > 0;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (pre[p * W + j] && suf[(p + 1) * W + j]) { canEmpty = true; break; }
    }
    if (known[p] === FILLED) {
      if (!canFill) return false;
    } else if (known[p] === EMPTY) {
      if (!canEmpty) return false;
    } else {
      if (!canFill && !canEmpty) return false;
      if (!canEmpty) forced[p] = FILLED;
      else if (!canFill) forced[p] = EMPTY;
    }
  }
  return true;
}

// Propagate line solving to a fixed point. seeds is null (queue every line)
// or { rows: [...], cols: [...] } to seed only the given lines; the latter
// makes single-cell trials cheap because the grid is already propagated
// everywhere else. Returns false on contradiction.
function propagate(S, grid, seeds) {
  const { W, H, rows, cols, scr } = S;
  const rowQ = new Uint8Array(H);
  const colQ = new Uint8Array(W);
  const rStack = [];
  const cStack = [];
  if (seeds) {
    for (const r of seeds.rows) if (!rowQ[r]) { rowQ[r] = 1; rStack.push(r); }
    for (const c of seeds.cols) if (!colQ[c]) { colQ[c] = 1; cStack.push(c); }
  } else {
    for (let r = 0; r < H; r++) { rowQ[r] = 1; rStack.push(r); }
    for (let c = 0; c < W; c++) { colQ[c] = 1; cStack.push(c); }
  }
  const known = scr.known;
  const forced = scr.forced;
  while (rStack.length || cStack.length) {
    while (rStack.length) {
      const r = rStack.pop();
      rowQ[r] = 0;
      for (let c = 0; c < W; c++) known[c] = grid[r * W + c];
      if (!solveLine(known, W, rows[r], forced, scr)) return false;
      for (let c = 0; c < W; c++) {
        if (forced[c] && grid[r * W + c] === UNKNOWN) {
          grid[r * W + c] = forced[c];
          if (!colQ[c]) { colQ[c] = 1; cStack.push(c); }
        }
      }
    }
    while (cStack.length) {
      const c = cStack.pop();
      colQ[c] = 0;
      for (let r = 0; r < H; r++) known[r] = grid[r * W + c];
      if (!solveLine(known, H, cols[c], forced, scr)) return false;
      for (let r = 0; r < H; r++) {
        if (forced[r] && grid[r * W + c] === UNKNOWN) {
          grid[r * W + c] = forced[r];
          if (!rowQ[r]) { rowQ[r] = 1; rStack.push(r); }
        }
      }
    }
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Failed-literal probing: for each unknown cell, try both values on a copy
// with propagation; a value that contradicts fixes the cell to the other
// value. Cells on the most constrained lines go first. Stops when a full
// sweep fixes nothing, after PROBE_ROUNDS sweeps, or when the trial budget
// (counted propagations) runs out. Returns false on contradiction.
function probe(S, grid, budget) {
  const { W, H } = S;
  let rounds = 0;
  while (rounds++ < PROBE_ROUNDS) {
    if (!propagate(S, grid, null)) return false;
    const rowUnk = new Int32Array(H);
    const colUnk = new Int32Array(W);
    for (let r = 0; r < H; r++)
      for (let c = 0; c < W; c++)
        if (grid[r * W + c] === UNKNOWN) { rowUnk[r]++; colUnk[c]++; }
    const cells = [];
    for (let r = 0; r < H; r++)
      for (let c = 0; c < W; c++)
        if (grid[r * W + c] === UNKNOWN)
          cells.push([Math.min(rowUnk[r], colUnk[c]), r, c]);
    cells.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    let fixed = false;
    for (const [, r, c] of cells) {
      if (grid[r * W + c] !== UNKNOWN) continue;
      for (const v of [FILLED, EMPTY]) {
        if (budget.n <= 0) return true;
        const trial = grid.slice();
        trial[r * W + c] = v;
        budget.n--;
        if (!propagate(S, trial, { rows: [r], cols: [c] })) {
          grid[r * W + c] = 3 - v;
          if (!propagate(S, grid, { rows: [r], cols: [c] })) return false;
          fixed = true;
          break;
        }
      }
      if (fixed) break;
    }
    if (!fixed) break;
  }
  return true;
}

// Depth-first search on the most constrained line, propagating after every
// guess. Filled is tried first (planted density is above one half). The node
// budget is a plain counter, so the search is identical on every run.
// seedR/seedC name the single cell the caller just set, so propagation only
// re-solves that cell's row and column first (the grid is propagated
// everywhere else already); the first call passes -1 for a full sweep.
function dfs(S, grid, budget, seedR, seedC) {
  if (budget.nodes <= 0) return null;
  budget.nodes--;
  const seeds = seedR < 0 ? null : { rows: [seedR], cols: [seedC] };
  if (!propagate(S, grid, seeds)) return null;
  const { W, H } = S;
  let bestR = -1;
  let bestC = -1;
  let bestUnk = Infinity;
  for (let r = 0; r < H; r++) {
    let unk = 0;
    let first = -1;
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === UNKNOWN) { unk++; if (first < 0) first = c; }
    }
    if (unk > 0 && unk < bestUnk) { bestUnk = unk; bestR = r; bestC = first; }
  }
  for (let c = 0; c < W; c++) {
    let unk = 0;
    let first = -1;
    for (let r = 0; r < H; r++) {
      if (grid[r * W + c] === UNKNOWN) { unk++; if (first < 0) first = r; }
    }
    if (unk > 0 && unk < bestUnk) { bestUnk = unk; bestR = first; bestC = c; }
  }
  if (bestR < 0) return grid;
  for (const v of [FILLED, EMPTY]) {
    const next = grid.slice();
    next[bestR * W + bestC] = v;
    const res = dfs(S, next, budget, bestR, bestC);
    if (res) return res;
    if (budget.nodes <= 0) return null;
  }
  return null;
}

// Fixed-seed PRNG (mulberry32) for shuffling placement order. The seed is a
// constant, so two runs take the same decisions; the order only varies
// between search nodes because the generator's state advances.
function makeRng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = arr[i];
    arr[i] = arr[j];
    arr[j] = t;
  }
}

// Enumerate the placements of a line's clue consistent with its known cells,
// stopping after cap placements. When rng is given, the candidate start
// positions are tried in a fixed-seed randomly rotated order at every
// level, so the placements found first are a diverse sample of the whole
// set instead of the lexicographically first few hundred (which cram every
// block to one side and are almost all dead ends on randomly planted
// grids). A feasibility table (blocks j.. placeable from cell i onward,
// computed once by a small DP) prunes every dead branch, so finding the
// placements costs work proportional to the placements found, not to the
// size of the placement tree. A line with u unknown cells has at most 2^u
// placements, so nearly determined lines enumerate fully and cheaply.
function linePlacements(known, n, clue, cap, rng) {
  const list = [];
  const k = clue.length;
  const W = k + 1;
  // badFill[i]: known-empty cells among known[0..i); fillPref[i]: known-filled.
  const badFill = new Int32Array(n + 1);
  const fillPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    badFill[i + 1] = badFill[i] + (known[i] === EMPTY ? 1 : 0);
    fillPref[i + 1] = fillPref[i] + (known[i] === FILLED ? 1 : 0);
  }
  // feas[i * W + j]: blocks j.. fit in cells [i..n) consistent with known.
  const feas = new Uint8Array((n + 2) * W);
  for (let j = 0; j <= k; j++) {
    feas[n * W + j] = j === k ? 1 : 0;
    feas[(n + 1) * W + j] = j === k ? 1 : 0;
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let v = 0;
      if (known[i] !== FILLED && feas[(i + 1) * W + j]) v = 1;
      if (!v && j < k) {
        const bl = clue[j];
        if (i + bl <= n && badFill[i + bl] - badFill[i] === 0 &&
          (i + bl === n || known[i + bl] !== FILLED) && feas[(i + bl + 1) * W + j + 1]) v = 1;
      }
      feas[i * W + j] = v;
    }
  }
  if (!feas[0]) return list;
  const cur = new Int8Array(n);
  function rec(pos, j) {
    if (list.length >= cap) return;
    if (j === k) {
      // pos can be n + 1 when the last block ends exactly at n; clamp it,
      // the remaining range is then empty.
      if (fillPref[n] - fillPref[Math.min(pos, n)] !== 0) return;
      for (let i = pos; i < n; i++) cur[i] = EMPTY;
      list.push(cur.slice());
      for (let i = pos; i < n; i++) cur[i] = UNKNOWN;
      return;
    }
    const bl = clue[j];
    const total = n - bl - pos + 1;
    const off = rng ? Math.floor(rng() * total) : 0;
    for (let q = 0; q < total; q++) {
      const s = pos + ((off + q) % total);
      if (list.length >= cap) return;
      if (fillPref[s] - fillPref[pos] !== 0) continue;
      if (badFill[s + bl] - badFill[s] !== 0) continue;
      if (s + bl < n && known[s + bl] === FILLED) continue;
      if (!feas[(s + bl + 1) * W + j + 1]) continue;
      for (let i = pos; i < s; i++) cur[i] = EMPTY;
      for (let i = s; i < s + bl; i++) cur[i] = FILLED;
      if (s + bl < n) cur[s + bl] = EMPTY;
      rec(s + bl + 1, j + 1);
      for (let i = pos; i < s + bl + 1 && i < n; i++) cur[i] = UNKNOWN;
    }
  }
  rec(0, 0);
  return list;
}

// Depth-first search branching on whole line placements: pick the line with
// the fewest unknown cells (hence fewest placements), try each placement,
// propagate, recurse. Fixing a whole line constrains every crossing line at
// once, so contradictions surface after a few dozen lines instead of after
// thousands of single-cell guesses. seeds names the line just placed, so
// propagation re-solves only the affected lines first.
function dfsLine(S, grid, budget, seeds) {
  if (budget.nodes <= 0) return null;
  budget.nodes--;
  if (!propagate(S, grid, seeds)) return null;
  const { W, H, rows, cols, scr } = S;
  const known = scr.known;
  // Find the line with the fewest unknown cells.
  let bestKind = -1; // 0 = row, 1 = column
  let bestIdx = -1;
  let bestUnk = Infinity;
  let bestFirst = -1;
  for (let r = 0; r < H; r++) {
    let unk = 0;
    let first = -1;
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === UNKNOWN) { unk++; if (first < 0) first = c; }
    }
    if (unk > 0 && unk < bestUnk) { bestUnk = unk; bestKind = 0; bestIdx = r; bestFirst = first; }
  }
  for (let c = 0; c < W; c++) {
    let unk = 0;
    let first = -1;
    for (let r = 0; r < H; r++) {
      if (grid[r * W + c] === UNKNOWN) { unk++; if (first < 0) first = r; }
    }
    if (unk > 0 && unk < bestUnk) { bestUnk = unk; bestKind = 1; bestIdx = c; bestFirst = first; }
  }
  if (bestKind < 0) return grid;
  // Branch on the placements of the most constrained line, even when it
  // still has many unknowns: fixing a whole line at once is what lets the
  // crossing lines prune. linePlacements returns the first few hundred
  // placements in left-to-right order when the line has more than that;
  // backtracking at higher levels covers the rest.
  const isRow = bestKind === 0;
  const n = isRow ? W : H;
  const clue = isRow ? rows[bestIdx] : cols[bestIdx];
  for (let i = 0; i < n; i++)
    known[i] = isRow ? grid[bestIdx * W + i] : grid[i * W + bestIdx];
  const placements = linePlacements(known, n, clue, 200, S.rng);
  if (placements.length === 0) return null;
  for (const p of placements) {
    const next = grid.slice();
    if (isRow) {
      for (let i = 0; i < n; i++) next[bestIdx * W + i] = p[i];
      const allCols = [];
      for (let c = 0; c < W; c++) allCols.push(c);
      const res = dfsLine(S, next, budget, { rows: [bestIdx], cols: allCols });
      if (res) return res;
    } else {
      for (let i = 0; i < n; i++) next[i * W + bestIdx] = p[i];
      const allRows = [];
      for (let r = 0; r < H; r++) allRows.push(r);
      const res = dfsLine(S, next, budget, { rows: allRows, cols: [bestIdx] });
      if (res) return res;
    }
    if (budget.nodes <= 0) return null;
  }
  return null;
}

function solvePuzzle(W, H, rows, cols) {
  const maxN = Math.max(W, H);
  let maxK = 0;
  for (const cl of [...rows, ...cols]) if (cl.length > maxK) maxK = cl.length;
  const S = {
    W, H, rows, cols,
    rng: makeRng(0xc0ffee),
    scr: {
      pre: new Uint8Array((maxN + 1) * (maxK + 1)),
      preE: new Uint8Array((maxN + 1) * (maxK + 1)),
      suf: new Uint8Array((maxN + 1) * (maxK + 1)),
      sufE: new Uint8Array((maxN + 1) * (maxK + 1)),
      diff: new Int32Array(maxN + 1),
      bad: new Int32Array(maxN + 1),
      known: new Int8Array(maxN),
      forced: new Int8Array(maxN),
    },
  };
  const cells = W * H;
  const grid = new Int8Array(cells);
  const probeBudget = { n: cells <= 1600 ? PROBE_TRIALS_SMALL : PROBE_TRIALS_LARGE };
  probe(S, grid, probeBudget);
  if (countUnknown(grid) > 0) {
    const lineNodes = { nodes: cells <= 1600 ? DFS_LINE_NODES_SMALL : DFS_LINE_NODES_LARGE };
    const solved = dfsLine(S, grid, lineNodes, null);
    if (solved) return solved;
  }
  return grid;
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (t) => {
    const s = (t ?? '0').trim();
    return s === '0' || s === '' ? [] : s.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let r = 0; r < H; r++) rows.push(parseClue(lines[1 + r]));
  for (let c = 0; c < W; c++) cols.push(parseClue(lines[1 + H + c]));
  return { W, H, rows, cols };
}

function main() {
  const ids = readdirSync(INPUT).sort();
  for (const id of ids) {
    let puzzle = null;
    try {
      puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
    } catch {
      continue;
    }
    let grid = null;
    try {
      grid = solvePuzzle(puzzle.W, puzzle.H, puzzle.rows, puzzle.cols);
    } catch {
      grid = new Int8Array(puzzle.W * puzzle.H);
    }
    const out = [];
    for (let r = 0; r < puzzle.H; r++) {
      let line = '';
      for (let c = 0; c < puzzle.W; c++)
        line += grid[r * puzzle.W + c] === FILLED ? '#' : '.';
      out.push(line);
    }
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), out.join('\n') + '\n');
  }
}

main();
