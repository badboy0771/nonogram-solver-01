// Nonogram solver: exact line DP propagation + DFS over line placements.
// Deterministic: every limit is a work budget (line solves / placement
// counts), never the wall clock, so two runs write identical bytes.
//
// Method:
//  - grid cells: 0 unknown, 1 filled, 2 empty.
//  - solveLine: forward/backward DP over a line's block clues; every cell
//    that all consistent placements agree on is forced, else left unknown.
//  - propagate: solveLine to a fixed point with dirty row/column sets.
//  - dfs: after propagation stalls, pick the row/column with the fewest
//    consistent placements (>1) and branch over those placements (a whole
//    line per branch); if the fewest count is large, branch on one cell
//    of that line, majority value first. Node budget in work units.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
// Branch over placements only while the placement count stays small.
const PLACE_LIMIT = 96;
// How many placement counts may exceed the limit before we give up on
// line branching for that node (cell branch is used instead).
const MAXL = 128;
const MAXK = 80;

// Scratch reused by the line routines (single-threaded, never re-entered).
const S = {
  emp: new Int32Array(MAXL + 1),
  fil: new Int32Array(MAXL + 1),
  fwd: new Uint8Array((MAXK + 1) * (MAXL + 1)),
  bwd: new Uint8Array((MAXK + 1) * (MAXL + 1)),
  canE: new Uint8Array(MAXL),
  mark: new Int32Array(MAXL + 1),
  // Counting DP tables for lineFillCounts (capped counts, exact in double).
  fwdN: new Float64Array((MAXK + 1) * (MAXL + 1)),
  bwdN: new Float64Array((MAXK + 1) * (MAXL + 1)),
  fill: new Float64Array(MAXL),
};

function fillPrefix(line: Int8Array): void {
  const L = line.length;
  S.emp[0] = 0;
  S.fil[0] = 0;
  for (let i = 0; i < L; i++) {
    S.emp[i + 1] = S.emp[i] + (line[i] === EMPTY ? 1 : 0);
    S.fil[i + 1] = S.fil[i] + (line[i] === FILLED ? 1 : 0);
  }
}

// Solve one line exactly. `out` receives the forced cells (unknown where
// placements disagree). Returns false when no placement fits the clue.
export function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  fillPrefix(line);
  const { emp, fil, fwd, bwd, canE, mark } = S;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = fil[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const pb = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1] === 1) ok = 1;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && emp[i] - emp[s] === 0) {
          if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[pb + s - 1] === 1) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W1 + i] = fil[L] - fil[i] === 0 ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W1 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W1;
    const nb = (j + 1) * W1;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) ok = 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && emp[e] - emp[i] === 0) {
          if (j === k - 1) ok = bwd[k * W1 + e] === 1 ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[nb + e + 1] === 1) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }
  for (let c = 0; c < L; c++) {
    canE[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W1 + c + 1] === 1) {
        canE[c] = 1;
        break;
      }
    }
  }
  for (let i = 0; i <= L; i++) mark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (emp[s + len] - emp[s] !== 0) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W1 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W1 + e + 1] === 1;
      if (!right) continue;
      mark[s]++;
      mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const f = run > 0;
    const e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Counting forward/backward DP over a line: outFill[c] gets the number of
// consistent placements (capped at CAP) in which cell c is filled, and the
// return value is the total number of consistent placements (0 when the
// line contradicts the clue). Marginals outFill[c]/total guide branching:
// the cell closest to half is the most balanced split of the search space.
const MARG_CAP = 1000000;
export function lineFillCounts(line: Int8Array, clue: number[], outFill: Float64Array): number {
  const L = line.length;
  const k = clue.length;
  fillPrefix(line);
  const { emp, fil, fwdN, bwdN } = S;
  const W1 = L + 1;
  const cap = (v: number): number => (v > MARG_CAP ? MARG_CAP : v);
  for (let i = 0; i <= L; i++) fwdN[i] = fil[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const pb = (j - 1) * W1;
    fwdN[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? fwdN[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && emp[i] - emp[s] === 0) {
        if (j === 1) v += fwdN[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwdN[pb + s - 1];
      }
      fwdN[base + i] = cap(v);
    }
  }
  const total = fwdN[k * W1 + L];
  if (total === 0) return 0;
  for (let i = 0; i <= L; i++) bwdN[k * W1 + i] = fil[L] - fil[i] === 0 ? 1 : 0;
  for (let j = 0; j < k; j++) bwdN[j * W1 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W1;
    const nb = (j + 1) * W1;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? bwdN[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && emp[e] - emp[i] === 0) {
        if (j === k - 1) v += bwdN[k * W1 + e];
        else if (e < L && line[e] !== FILLED) v += bwdN[nb + e + 1];
      }
      bwdN[base + i] = cap(v);
    }
  }
  for (let c = 0; c < L; c++) outFill[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (emp[s + len] - emp[s] !== 0) continue;
      const left = j === 0
        ? fwdN[s]
        : s >= 1 && line[s - 1] !== FILLED
          ? fwdN[j * W1 + s - 1]
          : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwdN[k * W1 + e]
        : e < L && line[e] !== FILLED
          ? bwdN[(j + 1) * W1 + e + 1]
          : 0;
      if (right === 0) continue;
      const ways = cap(left) * cap(right);
      for (let c = s; c < e; c++) outFill[c] = cap(outFill[c] + ways);
    }
  }
  return total;
}

// Enumerate every consistent placement as a full line (FILLED/EMPTY).
// Caller guarantees the count is small (<= limit).
export function enumeratePlacements(line: Int8Array, clue: number[], limit: number): Int8Array[] {
  const L = line.length;
  const k = clue.length;
  const starts = new Array<number>(k);
  const res: Int8Array[] = [];
  const rem = new Array<number>(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) rem[j] = rem[j + 1] + clue[j]! + (j < k - 1 ? 1 : 0);
  const rec = (j: number, pos: number): void => {
    if (res.length >= limit) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      const out = new Int8Array(L).fill(EMPTY);
      for (let t = 0; t < k; t++) {
        const s = starts[t]!;
        for (let i = 0; i < clue[t]!; i++) out[s + i] = FILLED;
      }
      res.push(out);
      return;
    }
    const len = clue[j]!;
    const lastStart = L - rem[j]!;
    for (let s = pos; s <= lastStart; s++) {
      if (j > 0 && line[s - 1] === FILLED) continue;
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (line[i] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      for (let i = s; i < s + len; i++) {
        if (line[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      // The cell right after the block is its separator: it must not be
      // filled, or the block would merge with a known filled cell.
      if (s + len < L && line[s + len] === FILLED) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
      if (res.length >= limit) return;
    }
  };
  rec(0, 0);
  return res;
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'abort';

type Split =
  | { kind: 'place'; isRow: boolean; idx: number; count: number }
  | { kind: 'cell'; isRow: boolean; idx: number; cell: number; filledFirst: boolean };
export class Solver {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  work = 0;
  nodes = 0;
  // Unknowns left after probing (decides whether DFS is worth trying).
  probeUnknown = 0;
  budget: number;
  aborted = false;
  rowBuf: Int8Array;
  colBuf: Int8Array;
  rowOut: Int8Array;
  colOut: Int8Array;
  lineBuf: Int8Array;

  constructor(W: number, H: number, rows: number[][], cols: number[][], budget: number) {
    this.W = W;
    this.H = H;
    this.rows = rows;
    this.cols = cols;
    this.budget = budget;
    const M = Math.max(W, H);
    this.rowBuf = new Int8Array(W);
    this.colBuf = new Int8Array(H);
    this.rowOut = new Int8Array(W);
    this.colOut = new Int8Array(H);
    this.lineBuf = new Int8Array(M);
  }

  spend(n: number): boolean {
    this.work += n;
    if (this.work > this.budget) {
      this.aborted = true;
      return false;
    }
    return true;
  }

  // The clue of a fully known line; null when it still has unknowns.
  lineClueOf(line: Int8Array): number[] | null {
    const out: number[] = [];
    let run = 0;
    for (let c = 0; c < line.length; c++) {
      if (line[c] === FILLED) run++;
      else if (line[c] === UNKNOWN) return null;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  }

  sameClue(a: number[] | null, b: number[]): boolean {
    return a !== null && a.length === b.length && a.every((v, i) => v === b[i]);
  }

  // Every fully-known line must match its clue; a mismatch is a
  // contradiction even while other lines still have unknowns.
  fullLinesOk(g: Int8Array): boolean {
    const { W, H } = this;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) {
        const v = g[y * W + x]!;
        this.rowBuf[x] = v;
        if (v === UNKNOWN) unk++;
      }
      if (unk === 0 && !this.sameClue(this.lineClueOf(this.rowBuf), this.rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) {
        const v = g[y * W + x]!;
        this.colBuf[y] = v;
        if (v === UNKNOWN) unk++;
      }
      if (unk === 0 && !this.sameClue(this.lineClueOf(this.colBuf), this.cols[x]!)) return false;
    }
    return true;
  }

  propagate(g: Int8Array, dR: Uint8Array | null, dC: Uint8Array | null): Status {
    const { W, H } = this;
    const rowDirty = dR ?? new Uint8Array(H).fill(1);
    const colDirty = dC ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          const v = g[y * W + x]!;
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (!this.spend(1)) return 'abort';
        if (!solveLine(this.rowBuf, this.rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            g[y * W + x] = this.rowOut[x]!;
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          const v = g[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (!this.spend(1)) return 'abort';
        if (!solveLine(this.colBuf, this.cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            g[y * W + x] = this.colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) {
      return this.fullLinesOk(g) ? 'stuck' : 'contradiction';
    }
    return this.fullLinesOk(g) ? 'solved' : 'contradiction';
  }

  extractRow(g: Int8Array, y: number, buf: Int8Array): Int8Array {
    for (let x = 0; x < this.W; x++) buf[x] = g[y * this.W + x]!;
    return buf.subarray(0, this.W);
  }

  extractCol(g: Int8Array, x: number, buf: Int8Array): Int8Array {
    for (let y = 0; y < this.H; y++) buf[y] = g[y * this.W + x]!;
    return buf.subarray(0, this.H);
  }

  // Pick the branching move. Among the most-constrained lines (fewest
  // unknowns), a line with few placements is branched over whole; otherwise
  // the unknown cell whose fill marginal is closest to one half splits the
  // search space most evenly (DPLL-style). Returns null on contradiction
  // or when the budget runs out.
  bestSplit(g: Int8Array): Split | null {
    const { W, H } = this;
    const rowUnk = new Int32Array(H);
    const colUnk = new Int32Array(W);
    let uMin = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) n++;
      rowUnk[y] = n;
      if (n > 0 && n < uMin) uMin = n;
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) n++;
      colUnk[x] = n;
      if (n > 0 && n < uMin) uMin = n;
    }
    if (uMin === Infinity) return null;
    const cands: { isRow: boolean; idx: number; unk: number }[] = [];
    for (let y = 0; y < H; y++) {
      if (rowUnk[y] > 0 && rowUnk[y] <= uMin + 3) cands.push({ isRow: true, idx: y, unk: rowUnk[y] });
    }
    for (let x = 0; x < W; x++) {
      if (colUnk[x] > 0 && colUnk[x] <= uMin + 3) cands.push({ isRow: false, idx: x, unk: colUnk[x] });
    }
    cands.sort((a, b) => a.unk - b.unk);
    // Consider every most-constrained line: the marginals of all of them
    // are cheap next to a propagate pass, and the best split may live in
    // any line, not only the first few.
    const use = cands;
    let placeBest: { isRow: boolean; idx: number; count: number } | null = null;
    let cellBest: { isRow: boolean; idx: number; cell: number; filledFirst: boolean; dist: number } | null = null;
    for (const c of use) {
      const clue = c.isRow ? this.rows[c.idx]! : this.cols[c.idx]!;
      const line = c.isRow
        ? this.extractRow(g, c.idx, this.lineBuf)
        : this.extractCol(g, c.idx, this.lineBuf);
      if (!this.spend(2)) return null;
      const total = lineFillCounts(line, clue, S.fill);
      if (total === 0) return null;
      if (total <= PLACE_LIMIT && (placeBest === null || total < placeBest.count)) {
        placeBest = { isRow: c.isRow, idx: c.idx, count: total };
      }
      for (let i = 0; i < line.length; i++) {
        if (line[i] !== UNKNOWN) continue;
        const p = S.fill[i] / total;
        const dist = Math.abs(p - 0.5);
        if (cellBest === null || dist < cellBest.dist) {
          cellBest = { isRow: c.isRow, idx: c.idx, cell: i, filledFirst: p >= 0.5, dist };
        }
      }
    }
    if (placeBest !== null) return { kind: 'place', isRow: placeBest.isRow, idx: placeBest.idx, count: placeBest.count };
    if (cellBest !== null) {
      return { kind: 'cell', isRow: cellBest.isRow, idx: cellBest.idx, cell: cellBest.cell, filledFirst: cellBest.filledFirst };
    }
    return null;
  }

  // One trial: set one cell, propagate from its row and column only.
  trial(g: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const g2 = g.slice();
    g2[cell] = value;
    const dR = new Uint8Array(this.H);
    const dC = new Uint8Array(this.W);
    dR[(cell / this.W) | 0] = 1;
    dC[cell % this.W] = 1;
    return { grid: g2, status: this.propagate(g2, dR, dC) };
  }

  // Probing: propagate, then try both values of every unknown cell. A
  // value that contradicts rules itself out; cells both trials agree on
  // are forced. Repeats until a full pass moves nothing.
  probe(g: Int8Array): Status {
    let st = this.propagate(g, null, null);
    if (st !== 'stuck') return st;
    const { W } = this;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < g.length; cell++) {
        if (g[cell] !== UNKNOWN) continue;
        if (this.aborted) return 'abort';
        const a = this.trial(g, cell, FILLED);
        if (a.status === 'solved') {
          g.set(a.grid);
          return 'solved';
        }
        const b = this.trial(g, cell, EMPTY);
        if (b.status === 'solved' && a.status === 'contradiction') {
          g.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        let changed = false;
        if (a.status === 'contradiction') {
          g.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          g.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < g.length; i++) {
            if (g[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              g[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            st = this.propagate(g, null, null);
            if (st !== 'stuck') return st;
          }
        }
        if (changed) moved = true;
        if (this.aborted) return 'abort';
      }
    }
    return 'stuck';
  }

  dfs(g: Int8Array, dR: Uint8Array | null, dC: Uint8Array | null): Int8Array | null {
    this.nodes++;
    const st = this.propagate(g, dR, dC);
    if (st === 'solved') return g;
    if (st !== 'stuck') return null;
    const bs = this.bestSplit(g);
    if (bs === null || this.aborted) return null;
    const { W, H } = this;
    if (bs.kind === 'place') {
      const clue = bs.isRow ? this.rows[bs.idx]! : this.cols[bs.idx]!;
      const line = bs.isRow
        ? this.extractRow(g, bs.idx, this.lineBuf)
        : this.extractCol(g, bs.idx, this.lineBuf);
      const placements = enumeratePlacements(line, clue, PLACE_LIMIT);
      for (const p of placements) {
        const g2 = g.slice();
        if (bs.isRow) {
          for (let x = 0; x < W; x++) g2[bs.idx * W + x] = p[x]!;
        } else {
          for (let y = 0; y < H; y++) g2[y * W + bs.idx] = p[y]!;
        }
        // Only the branched line and the lines crossing it can change.
        const nR = new Uint8Array(H);
        const nC = new Uint8Array(W);
        if (bs.isRow) {
          nR[bs.idx] = 1;
          nC.fill(1);
        } else {
          nC[bs.idx] = 1;
          nR.fill(1);
        }
        const r = this.dfs(g2, nR, nC);
        if (r !== null) return r;
        if (this.aborted) return null;
      }
      return null;
    }
    // Balanced-split cell branch, majority value first.
    const pos = bs.isRow ? bs.idx * W + bs.cell : bs.cell * W + bs.idx;
    const order = bs.filledFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
    const nR = new Uint8Array(H);
    const nC = new Uint8Array(W);
    if (bs.isRow) {
      nR[bs.idx] = 1;
      nC[bs.cell] = 1;
    } else {
      nC[bs.idx] = 1;
      nR[bs.cell] = 1;
    }
    for (const v of order) {
      const g2 = g.slice();
      g2[pos] = v;
      const r = this.dfs(g2, nR, nC);
      if (r !== null) return r;
      if (this.aborted) return null;
    }
    return null;
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const g = new Int8Array(this.W * this.H);
    const st = this.probe(g);
    if (st === 'solved') return { grid: g, solved: true };
    if (st !== 'stuck') return { grid: g, solved: false };
    let unk = 0;
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) unk++;
    this.probeUnknown = unk;
    // Probing that leaves most of the grid unknown means the puzzle is
    // far beyond DFS reach (measured: DFS burns millions of work units
    // without progress there); skip the search and answer the partial
    // grid instead of wasting the wall budget.
    if (unk > 800) return { grid: g, solved: false };
    const r = this.dfs(g, null, null);
    if (r !== null) return { grid: r, solved: true };
    return { grid: g, solved: false };
  }
}

function solvePuzzle(W: number, H: number, rows: number[][], cols: number[][]): string[] {
  const cells = W * H;
  const budget = 120000 + 60 * cells;
  const solver = new Solver(W, H, rows, cols, budget);
  const { grid, solved } = solver.solve();
  console.error(`  work=${solver.work} nodes=${solver.nodes} probeUnknown=${solver.probeUnknown} budget=${budget} solved=${solved} aborted=${solver.aborted}`);
  const out: string[] = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out;
}

for (const id of readdirSync(I).sort()) {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  console.error(`${id} ${width}x${height}`);
  const out = solvePuzzle(width!, height!, rows, cols);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
