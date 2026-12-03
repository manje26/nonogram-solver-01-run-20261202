// Nonogram solver: exact line analysis by dynamic programming, propagation to a
// fixed point, cell probing, placement probing, and depth-first search that
// branches on a whole line's placements. Written for this entry; no kit code is
// reused.
//
// A grid is an Int8Array, row-major, 0 unknown, 1 filled, 2 empty. The search is
// budgeted by work (line analyses), never by the clock, so two runs write the
// same bytes. One run answers every instance under /input/<id>/puzzle.txt and
// writes /output/<id>/solution.txt ('#' filled, '.' empty).
//
// Speed notes: one line analysis is O(blocks x length) with O(1) range tests from
// prefix sums, and every analysis reuses the same scratch buffers, so the search
// allocates almost nothing. Propagation only re-analyses lines a changed cell
// touches, and a branch child starts from a grid already propagated to a fixed
// point, so its first pass is a cheap scan.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0;
const F = 1;
const E = 2;
const PROBE_CAP = 24; // branch lines with at most this many placements get probed
const COUNT_CAP = 4096; // placement counts stop growing past this
const CELL_PROBE_MAX_UNKNOWN = 2500; // cell probing runs only below this many unknowns

// ---------- puzzle ----------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

// ---------- scratch ----------

// Reusable buffers for one line analysis, sized for the longest line and the
// most blocks any line of the puzzle can hold. A second scratch holds the
// branch line's tables while the first is reused by later analyses.
function makeScratch(lMax, kMax) {
  return {
    pre: new Uint8Array((kMax + 1) * (lMax + 1)),
    suf: new Uint8Array((kMax + 1) * (lMax + 2)),
    cnt: new Int32Array((kMax + 1) * (lMax + 1)),
    canFill: new Uint8Array(lMax),
    canEmpty: new Uint8Array(lMax),
    fillMark: new Int32Array(lMax + 1),
    emptyBefore: new Int32Array(lMax + 1),
    filledBefore: new Int32Array(lMax + 1),
  };
}

// ---------- one line, analysed exactly ----------
//
// pre[j][i]: the first j blocks fit inside cells [0, i).
// suf[j][i]: blocks j..k-1 fit inside cells [i, L).
// cnt[j][i]: how many ways the first j blocks fit inside [0, i), capped.
// From those, every cell's two possibilities: can it be empty, can it be filled.
// Writes into `s` and answers the placement count, or -1 when no placement fits.
//
// canFill comes from a difference array: every start position of every block
// that can belong to a full placement marks the cells it covers, so one pass
// over block starts (not one per cell) settles all of them.
function analyzeLine(cells, clue, s) {
  const L = cells.length;
  const k = clue.length;
  const W = L + 1;
  const W2 = L + 2;
  const { pre, suf, cnt, canFill, canEmpty, fillMark, emptyBefore, filledBefore } = s;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === E ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (cells[i] === F ? 1 : 0);
  }
  for (let i = 0; i <= L; i++) {
    const nf = filledBefore[i] === 0 ? 1 : 0;
    pre[i] = nf;
    cnt[i] = nf;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prevBase = (j - 1) * W;
    for (let i = 0; i <= L; i++) {
      let ok = 0;
      let c = 0;
      if (i > 0 && cells[i - 1] !== F && pre[base + i - 1]) {
        ok = 1;
        c = cnt[base + i - 1];
      }
      const st = i - len;
      if (st >= 0 && emptyBefore[i] - emptyBefore[st] === 0 && (st === 0 || cells[st - 1] !== F)) {
        const at = st === 0 ? 0 : st - 1;
        if (pre[prevBase + at]) {
          ok = 1;
          c += cnt[prevBase + at];
          if (c > COUNT_CAP) c = COUNT_CAP;
        }
      }
      pre[base + i] = ok;
      cnt[base + i] = c;
    }
  }
  if (!pre[k * W + L]) return -1;
  for (let i = L; i >= 0; i--) suf[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const nextBase = (j + 1) * W2;
    for (let i = L; i >= 0; i--) {
      let ok = 0;
      if (i < L && cells[i] !== F && suf[base + i + 1]) ok = 1;
      const e = i + len;
      if (e <= L && emptyBefore[e] - emptyBefore[i] === 0 && (e === L || cells[e] !== F)) {
        const nxt = e === L ? L : e + 1;
        if (suf[nextBase + nxt]) ok = 1;
      }
      suf[base + i] = ok;
    }
  }
  for (let c = 0; c < L; c++) {
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (pre[j * W + c] && suf[j * W2 + c + 1]) {
        ce = 1;
        break;
      }
    }
    canEmpty[c] = ce;
  }
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      if (emptyBefore[st + len] - emptyBefore[st] !== 0) continue;
      if (st > 0 && cells[st - 1] === F) continue;
      const at = st === 0 ? 0 : st - 1;
      if (!pre[j * W + at]) continue;
      const e = st + len;
      if (e < L && cells[e] === F) continue;
      const nxt = e === L ? L : e + 1;
      if (!suf[(j + 1) * W2 + nxt]) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    canFill[c] = run > 0 ? 1 : 0;
    if (cells[c] === F && !canFill[c]) return -1;
    if (cells[c] === E && !canEmpty[c]) return -1;
    if (!canFill[c] && !canEmpty[c]) return -1;
  }
  return cnt[k * W + L];
}

// Every placement of a line's blocks that fits its known cells, as a BigInt mask
// of the filled positions (bit c set when cell c is filled). `pre`/`suf` are the
// tables analyzeLine just wrote; placements stop at `cap`.
function enumPlacements(cells, clue, pre, suf, cap) {
  const L = cells.length;
  const k = clue.length;
  const W2 = L + 2;
  const out = [];
  const rec = (j, i, mask) => {
    if (out.length >= cap) return;
    if (j === k) {
      if (suf[k * W2 + i]) out.push(mask);
      return;
    }
    const len = clue[j];
    if (i < L && cells[i] !== F && suf[j * W2 + i + 1]) rec(j, i + 1, mask);
    const e = i + len;
    if (e <= L && (e === L || cells[e] !== F)) {
      let good = true;
      for (let t = i; t < e; t++) {
        if (cells[t] === E) {
          good = false;
          break;
        }
      }
      if (good) {
        const nxt = e === L ? L : e + 1;
        if (suf[(j + 1) * W2 + nxt]) {
          let m = mask;
          for (let t = i; t < e; t++) m |= 1n << BigInt(t);
          rec(j + 1, nxt, m);
        }
      }
    }
  };
  rec(0, 0, 0n);
  return out;
}

// ---------- the grid ----------

function lineCells(grid, p, isRow, index, buf) {
  if (isRow) return grid.subarray(index * p.w, (index + 1) * p.w);
  for (let y = 0; y < p.h; y++) buf[y] = grid[y * p.w + index];
  return buf;
}

// Line solving to a fixed point. `dirtyR`/`dirtyC` say which lines may have
// changed; the work counter `st` counts line analyses against the budget.
// Returns 'solved' | 'stuck' | 'contradiction' | 'out'.
function propagate(p, grid, st, scr, dirtyR, dirtyC) {
  const colBuf = new Int8Array(p.h);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < p.h; y++) {
      if (!dirtyR[y]) continue;
      dirtyR[y] = 0;
      const cells = grid.subarray(y * p.w, (y + 1) * p.w);
      let unknown = 0;
      for (let x = 0; x < p.w; x++) if (cells[x] === U) unknown++;
      if (unknown === 0) continue;
      if (++st.work > st.budget) return 'out';
      if (analyzeLine(cells, p.rows[y], scr) < 0) return 'contradiction';
      for (let x = 0; x < p.w; x++) {
        const v = scr.canFill[x] && !scr.canEmpty[x] ? F : !scr.canFill[x] && scr.canEmpty[x] ? E : U;
        if (v !== U && v !== cells[x]) {
          grid[y * p.w + x] = v;
          dirtyC[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < p.w; x++) {
      if (!dirtyC[x]) continue;
      dirtyC[x] = 0;
      for (let y = 0; y < p.h; y++) colBuf[y] = grid[y * p.w + x];
      let unknown = 0;
      for (let y = 0; y < p.h; y++) if (colBuf[y] === U) unknown++;
      if (unknown === 0) continue;
      if (++st.work > st.budget) return 'out';
      if (analyzeLine(colBuf, p.cols[x], scr) < 0) return 'contradiction';
      for (let y = 0; y < p.h; y++) {
        const v = scr.canFill[y] && !scr.canEmpty[y] ? F : !scr.canFill[y] && scr.canEmpty[y] ? E : U;
        if (v !== U && v !== colBuf[y]) {
          grid[y * p.w + x] = v;
          dirtyR[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  return 'solved';
}

function freshDirty(p, rows, cols) {
  const dr = new Uint8Array(p.h);
  const dc = new Uint8Array(p.w);
  if (rows) for (const y of rows) dr[y] = 1;
  if (cols) for (const x of cols) dc[x] = 1;
  return [dr, dc];
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) n++;
  return n;
}

// Cell probing: every unknown cell tried both ways on a copy, propagated; a
// value that contradicts is ruled out, and the cells both trials agree on are
// set. Repeats until a full pass moves nothing. `grid` is changed in place.
// Returns 'solved' | 'stuck' | 'contradiction' | 'out'.
function probeCells(p, grid, st, scr) {
  for (let pass = 0; pass < 100; pass++) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== U) continue;
      const y = (cell / p.w) | 0;
      const x = cell % p.w;
      const trials = [];
      let solved = null;
      let out = false;
      for (const v of [F, E]) {
        const g = grid.slice();
        g[cell] = v;
        const [dr, dc] = freshDirty(p, [y], [x]);
        const s = propagate(p, g, st, scr, dr, dc);
        if (s === 'solved') {
          solved = g;
          break;
        }
        if (s === 'out') {
          out = true;
          break;
        }
        trials.push(s === 'contradiction' ? null : g);
      }
      if (solved) {
        grid.set(solved);
        return 'solved';
      }
      if (out) return 'out';
      if (trials[0] === null && trials[1] === null) return 'contradiction';
      if (trials[0] === null || trials[1] === null) {
        grid[cell] = trials[0] === null ? E : F;
        moved = true;
        continue;
      }
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === U && trials[0][i] !== U && trials[0][i] === trials[1][i]) {
          grid[i] = trials[0][i];
          moved = true;
        }
      }
    }
    if (!moved) break;
    const [dr, dc] = freshDirty(p, [...Array(p.h).keys()], [...Array(p.w).keys()]);
    const s = propagate(p, grid, st, scr, dr, dc);
    if (s !== 'stuck') return s;
  }
  return countUnknown(grid) === 0 ? 'solved' : 'stuck';
}

// The line with the fewest placements among lines that still have unknown
// cells. Its tables are copied into `held` so they survive later analyses.
// A line with one placement cannot appear after propagation, so the smallest
// count is at least 2.
function pickBranchLine(p, grid, st, scr, held) {
  const colBuf = new Int8Array(p.h);
  let best = null;
  const consider = (isRow, index, cells, clue) => {
    let unknown = 0;
    for (let i = 0; i < cells.length; i++) if (cells[i] === U) unknown++;
    if (unknown === 0) return true;
    if (++st.work > st.budget) return false;
    const count = analyzeLine(cells, clue, scr);
    if (count < 0) return 'bad';
    if (!best || count < best.count || (count === best.count && unknown < best.unknown)) {
      held.pre.set(scr.pre);
      held.suf.set(scr.suf);
      best = { isRow, index, count, unknown, len: cells.length, blocks: clue.length };
    }
    return true;
  };
  for (let y = 0; y < p.h; y++) {
    const r = consider(true, y, grid.subarray(y * p.w, (y + 1) * p.w), p.rows[y]);
    if (r === 'bad') return { contradiction: true };
    if (!r) return { out: true };
  }
  for (let x = 0; x < p.w; x++) {
    for (let y = 0; y < p.h; y++) colBuf[y] = grid[y * p.w + x];
    const r = consider(false, x, colBuf, p.cols[x]);
    if (r === 'bad') return { contradiction: true };
    if (!r) return { out: true };
  }
  return { best };
}

// Try every placement of the branch line: propagate each one on a copy. The
// placements that contradict are dropped; the cells every surviving trial
// agrees on are forced. Returns the surviving grids, or a terminal status.
function probeLine(p, grid, st, scr, branch) {
  const L = branch.len;
  const clue = branch.isRow ? p.rows[branch.index] : p.cols[branch.index];
  const cells = lineCells(grid, p, branch.isRow, branch.index, new Int8Array(p.h));
  const masks = enumPlacements(cells, clue, branch.pre, branch.suf, PROBE_CAP + 1);
  if (masks.length > PROBE_CAP) return { tooMany: true };
  const kept = [];
  for (const mask of masks) {
    const g = grid.slice();
    for (let c = 0; c < L; c++) {
      const v = (mask >> BigInt(c)) & 1n ? F : E;
      if (branch.isRow) g[branch.index * p.w + c] = v;
      else g[c * p.w + branch.index] = v;
    }
    const [dr, dc] = branch.isRow
      ? freshDirty(p, [branch.index], null)
      : freshDirty(p, null, [branch.index]);
    const s = propagate(p, g, st, scr, dr, dc);
    if (s === 'solved') return { solved: g };
    if (s === 'out') return { out: true };
    if (s === 'stuck') kept.push(g);
  }
  if (kept.length === 0) return { contradiction: true };
  return { kept };
}

// Depth-first search: propagate, probe the tightest line, branch on its
// surviving placements (or on one cell when the line has too many). `grid` is
// solved in place on success. `dr`/`dc` are the lines that may have changed
// since this grid was last propagated. Returns 'solved' | 'contradiction' | 'out'.
function search(p, grid, st, scr, held, dr, dc) {
  for (;;) {
    const s = propagate(p, grid, st, scr, dr, dc);
    if (s !== 'stuck') return s;
    st.nodes++;
    const unknown = countUnknown(grid);
    if (unknown <= CELL_PROBE_MAX_UNKNOWN) {
      const pr = probeCells(p, grid, st, scr);
      if (pr !== 'stuck') return pr;
      const [dr2, dc2] = freshDirty(p, null, null);
      const s2 = propagate(p, grid, st, scr, dr2, dc2);
      if (s2 !== 'stuck') return s2;
    }
    const pick = pickBranchLine(p, grid, st, scr, held);
    if (pick.out) return 'out';
    if (pick.contradiction) return 'contradiction';
    const branch = pick.best;
    if (!branch) return 'contradiction';
    branch.pre = held.pre;
    branch.suf = held.suf;
    if (branch.count <= PROBE_CAP) {
      st.probes++;
      const probed = probeLine(p, grid, st, scr, branch);
      if (probed.solved) {
        grid.set(probed.solved);
        return 'solved';
      }
      if (probed.out) return 'out';
      if (probed.contradiction) return 'contradiction';
      if (!probed.tooMany) {
        const kept = probed.kept;
        if (kept.length === 1) {
          grid.set(kept[0]);
          [dr, dc] = freshDirty(p, null, null);
          continue;
        }
        // Cells every surviving trial agrees on are forced.
        const rows = [];
        const cols = [];
        let forced = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== U) continue;
          const v = kept[0][i];
          if (v !== U && kept.every((g) => g[i] === v)) {
            grid[i] = v;
            forced = true;
            const y = (i / p.w) | 0;
            const x = i % p.w;
            rows.push(y);
            cols.push(x);
          }
        }
        if (forced) {
          [dr, dc] = freshDirty(p, rows, cols);
          continue;
        }
        for (const g of kept) {
          const [dr2, dc2] = freshDirty(p, null, null);
          const r = search(p, g, st, scr, held, dr2, dc2);
          if (r === 'solved') {
            grid.set(g);
            return 'solved';
          }
          if (r === 'out') return 'out';
        }
        return 'contradiction';
      }
    }
    // Cell branching: the first unknown cell of the tightest line, filled first.
    const cells = lineCells(grid, p, branch.isRow, branch.index, new Int8Array(p.h));
    let cell = -1;
    for (let c = 0; c < branch.len; c++) {
      if (cells[c] === U) {
        cell = branch.isRow ? branch.index * p.w + c : c * p.w + branch.index;
        break;
      }
    }
    if (cell < 0) return 'contradiction';
    for (const v of [F, E]) {
      const g = grid.slice();
      g[cell] = v;
      const y = (cell / p.w) | 0;
      const x = cell % p.w;
      const [dr2, dc2] = freshDirty(p, [y], [x]);
      const r = search(p, g, st, scr, held, dr2, dc2);
      if (r === 'solved') {
        grid.set(g);
        return 'solved';
      }
      if (r === 'out') return 'out';
    }
    return 'contradiction';
  }
}

// Work budgets. One line analysis costs tens of microseconds, and the whole
// set shares a 60 second wall, so the total work is capped: the small and mid
// puzzles get room to finish (they solve in ~100-130k), while the big ones —
// whose lines each hold hundreds of thousands of placements and whose single
// cells propagate almost nothing — get only a short try each, so they can
// never eat the wall the solved puzzles need.
const TOTAL_BUDGET = 350000;
function budgetFor(p) {
  const n = p.w * p.h;
  if (n <= 1200) return 60000;
  if (n <= 2500) return 200000;
  return 20000;
}

function solvePuzzle(p, shared) {
  const grid = new Int8Array(p.w * p.h);
  const lMax = Math.max(p.w, p.h);
  let kMax = 0;
  for (const c of [...p.rows, ...p.cols]) kMax = Math.max(kMax, c.length);
  const scr = makeScratch(lMax, kMax);
  const held = makeScratch(lMax, kMax);
  const st = shared;
  st.nodes = 0;
  st.probes = 0;
  st.budget = Math.min(TOTAL_BUDGET, st.work + budgetFor(p));
  const [dr, dc] = freshDirty(p, [...Array(p.h).keys()], [...Array(p.w).keys()]);
  const status = search(p, grid, st, scr, held, dr, dc);
  return { grid, status, work: st.work, nodes: st.nodes, probes: st.probes };
}

// ---------- run ----------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const shared = { work: 0, budget: TOTAL_BUDGET, nodes: 0, probes: 0 };
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid, status, work, nodes, probes } = solvePuzzle(puzzle, shared);
  const rows = [];
  for (let y = 0; y < puzzle.h; y++) {
    let row = '';
    for (let x = 0; x < puzzle.w; x++) row += grid[y * puzzle.w + x] === F ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  console.error(`${id} ${puzzle.w}x${puzzle.h} ${status} work=${work} nodes=${nodes} probes=${probes}`);
}
