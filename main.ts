// A Rubik's Cube solver: Herbert Kociemba's two-phase algorithm, written from scratch.
// It reads each scrambled cube (Kociemba facelet string) from MAKEFUN_INPUT_DIR/<id>/cube.txt
// and writes its shortest-found move string to MAKEFUN_OUTPUT_DIR/<id>/solution.txt.
// Deterministic by construction: the search is bounded by a fixed number of nodes per
// cube, never by the wall clock, so two runs write the same bytes.
//
// How it works, in brief. A cube is held as cubies: corner permutation + orientation
// (cp, co) and edge permutation + orientation (ep, eo). From those, a handful of
// coordinates are read off: corner twist (2187), edge flip (2048), the middle-slice
// edges (11880), and the partial permutations URFtoDLF / URtoDF / URtoUL / UBtoDF.
// Move tables carry each coordinate through the 18 moves; pruning tables, built once
// by breadth-first search, give a lower bound on the moves left to reach the solved
// state. Phase 1 searches (iterative deepening) for a state in the subgroup G1
// <U, D, R2, F2, L2, B2> — all cubies oriented and the middle edges in their slice —
// and phase 2 finishes inside G1 with only its ten moves. Unlike a first-solution
// search, this one keeps the best solution it finds and keeps looking until its node
// budget is spent, so it returns much shorter solutions.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ------------------------------------------------------------------ cube data
// Faces U R F D L B = 0..5. A move is face * 3 + power, power 0 a quarter turn,
// 1 a half turn, 2 a counter-clockwise quarter turn; the half-turn metric counts
// each as one move. Corners URF UFL ULB UBR DFR DLF DBL DRB = 0..7.
// Edges UR UF UL UB DR DF DL DB FR FL BL BR = 0..11.

const FACES = 'URFDLB';

// The six clockwise quarter turns. For a turn t, CP[t][to] is the corner that moves
// into position `to` and CO[t][to] the twist it gains there; EP/EO likewise for the
// edges. These are the standard Kociemba move definitions: the cube's geometry
// fixes them, so every two-phase solver uses this same data.
const CP = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const CO = [
  [0, 0, 0, 0, 0, 0, 0, 0], // U
  [2, 0, 0, 1, 1, 0, 0, 2], // R
  [1, 2, 0, 0, 2, 1, 0, 0], // F
  [0, 0, 0, 0, 0, 0, 0, 0], // D
  [0, 1, 2, 0, 0, 2, 1, 0], // L
  [0, 0, 1, 2, 0, 0, 2, 1], // B
];
const EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], // U
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], // R
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], // F
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], // D
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], // L
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], // B
];
const EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // U
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // R
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], // F
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // D
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // L
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1], // B
];

// A cube as four flat arrays. Kept in module-level scratch so the table builders
// and the search never allocate in their hot loops.
const cp = new Int8Array(8);
const co = new Int8Array(8);
const ep = new Int8Array(12);
const eo = new Int8Array(12);
const cp2 = new Int8Array(8);
const co2 = new Int8Array(8);
const ep2 = new Int8Array(12);
const eo2 = new Int8Array(12);

function setSolved() {
  for (let i = 0; i < 8; i++) { cp[i] = i; co[i] = 0; }
  for (let i = 0; i < 12; i++) { ep[i] = i; eo[i] = 0; }
}

// Applies one clockwise quarter turn of `face` to the scratch cube, in place.
function turnFace(face) {
  const p = CP[face], o = CO[face], q = EP[face], r = EO[face];
  for (let i = 0; i < 8; i++) { cp2[i] = cp[p[i]]; co2[i] = (co[p[i]] + o[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep2[i] = ep[q[i]]; eo2[i] = (eo[q[i]] + r[i]) % 2; }
  cp.set(cp2); co.set(co2); ep.set(ep2); eo.set(eo2);
}

// Applies move m (face * 3 + power) to the scratch cube.
function applyMove(m) {
  const face = (m / 3) | 0;
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) turnFace(face);
}

// ------------------------------------------------------------------ facelets
// The facelet string is Kociemba's: 54 letters, faces U R F D L B, nine facelets
// each, row by row as the face is seen from outside. Facelet index = face * 9 + n,
// n = 0..8. The corner and edge facelet triples/pairs below give, for each cubie
// position, the facelets its stickers sit on, in the order of the cubie's own colours.

const faceletOf = (face, n) => 9 * FACES.indexOf(face) + n;
const CORNER_FACELET = [
  [faceletOf('U', 8), faceletOf('R', 0), faceletOf('F', 2)],
  [faceletOf('U', 6), faceletOf('F', 0), faceletOf('L', 2)],
  [faceletOf('U', 0), faceletOf('L', 0), faceletOf('B', 2)],
  [faceletOf('U', 2), faceletOf('B', 0), faceletOf('R', 2)],
  [faceletOf('D', 2), faceletOf('F', 8), faceletOf('R', 6)],
  [faceletOf('D', 0), faceletOf('L', 8), faceletOf('F', 6)],
  [faceletOf('D', 6), faceletOf('B', 8), faceletOf('L', 6)],
  [faceletOf('D', 8), faceletOf('R', 8), faceletOf('B', 6)],
];
const EDGE_FACELET = [
  [faceletOf('U', 5), faceletOf('R', 1)],
  [faceletOf('U', 7), faceletOf('F', 1)],
  [faceletOf('U', 3), faceletOf('L', 1)],
  [faceletOf('U', 1), faceletOf('B', 1)],
  [faceletOf('D', 5), faceletOf('R', 7)],
  [faceletOf('D', 1), faceletOf('F', 7)],
  [faceletOf('D', 3), faceletOf('L', 7)],
  [faceletOf('D', 7), faceletOf('B', 7)],
  [faceletOf('F', 5), faceletOf('R', 3)],
  [faceletOf('F', 3), faceletOf('L', 5)],
  [faceletOf('B', 5), faceletOf('L', 3)],
  [faceletOf('B', 3), faceletOf('R', 5)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// Parses a 54-letter facelet string into the scratch cubie arrays.
// Returns false when the string names no reachable cube.
function parseFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return false;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return false;
  setSolved();
  const seenC = new Uint8Array(8);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return false;
    const a = s[CORNER_FACELET[i][ori]];
    const b = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c = s[CORNER_FACELET[i][(ori + 2) % 3]];
    let j = -1;
    for (let k = 0; k < 8; k++) if (CORNER_COLOR[k][0] === a && CORNER_COLOR[k][1] === b && CORNER_COLOR[k][2] === c) { j = k; break; }
    if (j < 0 || seenC[j]) return false;
    seenC[j] = 1;
    cp[i] = j;
    co[i] = ori;
  }
  const seenE = new Uint8Array(12);
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = -1, o = 0;
    for (let k = 0; k < 12; k++) if (EDGE_COLOR[k][0] === a && EDGE_COLOR[k][1] === b) { j = k; break; }
    if (j < 0) {
      for (let k = 0; k < 12; k++) if (EDGE_COLOR[k][0] === b && EDGE_COLOR[k][1] === a) { j = k; o = 1; break; }
    }
    if (j < 0 || seenE[j]) return false;
    seenE[j] = 1;
    ep[i] = j;
    eo[i] = o;
  }
  return true;
}

// The facelet string of the scratch cube, for self-checks.
function toFacelets() {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + co[i]) % 3]] = CORNER_COLOR[cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + eo[i]) % 2]] = EDGE_COLOR[ep[i]][n];
  return out.join('');
}

// ------------------------------------------------------------------ combinatorics
// Small exact helpers: binomial coefficients, the factorial number system
// (Lehmer code) for permutations, and the combinadic for combinations.

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function cnk(n, k) {
  if (k < 0 || k > n) return 0;
  if (k > n - k) k = n - k;
  let s = 1;
  for (let i = 0; i < k; i++) { s = (s * (n - i)) / (i + 1); }
  return s;
}

// Lehmer code of `a` (n distinct values in 0..n-1), 0..n!-1.
function permIndex(a, n) {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) smaller++;
    idx += smaller * FACT[n - 1 - i];
  }
  return idx;
}

// Inverse Lehmer code: the permutation of 0..n-1 with index `idx`, into `out`.
function indexToPerm(idx, n, out) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const r = (idx / f) | 0;
    idx -= r * f;
    out[i] = avail[r];
    avail.splice(r, 1);
  }
}

// Combinadic of sorted positions `pos` (k of them, from 0..n-1), 0..C(n,k)-1:
// the sum over each position of C(position, its 1-based rank).
function combIndex(pos, k) {
  let idx = 0;
  for (let i = 0; i < k; i++) idx += cnk(pos[i], i + 1);
  return idx;
}

// Inverse combinadic: the sorted positions (k of them, from 0..n-1) with index
// `idx`, into `out`.
function indexToComb(idx, n, k, out) {
  let rem = idx;
  for (let i = k - 1; i >= 0; i--) {
    let v = i;
    while (cnk(v + 1, i + 1) <= rem) v++;
    out[i] = v;
    rem -= cnk(v, i + 1);
  }
}

// ------------------------------------------------------------------ coordinates
// twist: corner orientation, base 3 over corners 0..6 (corner 7 is forced).
// flip: edge orientation, base 2 over edges 0..10 (edge 11 is forced).
// FRtoBR: the four middle-slice edges (FR FL BL BR = 8..11): where they sit among
//   the twelve edge slots (a combination, 0..494) times how they are ordered there
//   (a permutation, 0..23). slice = FRtoBR / 24.
// URFtoDLF: corners 0..5 among the eight corner slots: combination (0..27) times
//   permutation (0..719). URtoDF: edges 0..5 among the eight U/D slots, valid once
//   the cube is in G1: combination (0..27) times permutation (0..719).
// URtoUL / UBtoDF: edges 0..2 and 3..5 among all twelve slots (0..1319 each),
//   tracked through phase 1 and merged into URtoDF at a phase-1 endpoint.

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_FRTOBR = 11880;
const N_SLICE = 495;
const N_URFTODLF = 20160;
const N_URTODF = 20160;
const N_URTOUL = 1320;
const N_UBTODF = 1320;

function getTwist() {
  let v = 0;
  for (let i = 0; i < 7; i++) v = v * 3 + co[i];
  return v;
}
function setTwist(v) {
  let parity = 0;
  for (let i = 6; i >= 0; i--) { co[i] = v % 3; parity += co[i]; v = (v / 3) | 0; }
  co[7] = (3 - (parity % 3)) % 3;
  for (let i = 0; i < 8; i++) cp[i] = i;
}

function getFlip() {
  let v = 0;
  for (let i = 0; i < 11; i++) v = v * 2 + eo[i];
  return v;
}
function setFlip(v) {
  let parity = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = v % 2; parity += eo[i]; v = (v / 2) | 0; }
  eo[11] = (2 - (parity % 2)) % 2;
  for (let i = 0; i < 12; i++) ep[i] = i;
}

// The four middle edges' positions and order, from the scratch edges.
const _pos = new Int8Array(8);
const _ord = new Int8Array(8);
// The slice (which four slots hold the middle edges) is counted from the far
// end, so the solved cube — middle edges in the last four slots — has slice 0:
// the combination index sums C(11 - pos[3-i], i+1) over the positions ascending.
function getFRtoBR() {
  let k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { _pos[k] = i; _ord[k] = ep[i] - 8; k++; }
  let slice = 0;
  for (let i = 0; i < 4; i++) slice += cnk(11 - _pos[3 - i], i + 1);
  return slice * 24 + permIndex(_ord, 4);
}
function setFRtoBR(v) {
  const slice = (v / 24) | 0;
  const perm = v % 24;
  // Invert the far-end combinadic: r is the combination counted from the end.
  const r = new Int8Array(4);
  indexToComb(slice, 12, 4, r);
  for (let j = 0; j < 4; j++) _pos[j] = 11 - r[3 - j];
  indexToPerm(perm, 4, _ord);
  for (let i = 0; i < 12; i++) ep[i] = -1;
  for (let k = 0; k < 4; k++) ep[_pos[k]] = _ord[k] + 8;
  let e = 0;
  for (let i = 0; i < 12; i++) if (ep[i] === -1) { ep[i] = e; e++; }
  for (let i = 0; i < 12; i++) eo[i] = 0;
}

// Corners 0..5 among the eight corner slots.
function getURFtoDLF() {
  let k = 0;
  for (let i = 0; i < 8; i++) if (cp[i] < 6) { _pos[k] = i; _ord[k] = cp[i]; k++; }
  return combIndex(_pos, 6) * 720 + permIndex(_ord, 6);
}
function setURFtoDLF(v) {
  const comb = (v / 720) | 0;
  const perm = v % 720;
  const pos = new Int8Array(6);
  const ord = new Int8Array(6);
  indexToComb(comb, 8, 6, pos);
  indexToPerm(perm, 6, ord);
  for (let i = 0; i < 8; i++) cp[i] = -1;
  for (let k = 0; k < 6; k++) cp[pos[k]] = ord[k];
  let c = 6;
  for (let i = 0; i < 8; i++) if (cp[i] === -1) { cp[i] = c; c++; }
  for (let i = 0; i < 8; i++) co[i] = 0;
}

// Edges 0..5 among the eight U/D slots (slots 0..7); only meaningful in G1.
function getURtoDF() {
  let k = 0;
  for (let i = 0; i < 8; i++) if (ep[i] < 6) { _pos[k] = i; _ord[k] = ep[i]; k++; }
  return combIndex(_pos, 6) * 720 + permIndex(_ord, 6);
}
function setURtoDF(v) {
  const comb = (v / 720) | 0;
  const perm = v % 720;
  const pos = new Int8Array(6);
  const ord = new Int8Array(6);
  indexToComb(comb, 8, 6, pos);
  indexToPerm(perm, 6, ord);
  for (let i = 0; i < 12; i++) ep[i] = -1;
  for (let k = 0; k < 6; k++) ep[pos[k]] = ord[k];
  // The two remaining U/D slots hold edges 6 and 7, the middle slots 8..11.
  let e = 6;
  for (let i = 0; i < 8; i++) if (ep[i] === -1) { ep[i] = e; e++; }
  for (let i = 8; i < 12; i++) ep[i] = i;
  for (let i = 0; i < 12; i++) eo[i] = 0;
}

// Edges 0..2 (URtoUL) or 3..5 (UBtoDF) among all twelve slots.
function getEdgeTriple(lo) {
  let k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= lo && ep[i] < lo + 3) { _pos[k] = i; _ord[k] = ep[i] - lo; k++; }
  return combIndex(_pos, 3) * 6 + permIndex(_ord, 3);
}
function setEdgeTriple(v, lo) {
  const comb = (v / 6) | 0;
  const perm = v % 6;
  const pos = new Int8Array(3);
  const ord = new Int8Array(3);
  indexToComb(comb, 12, 3, pos);
  indexToPerm(perm, 3, ord);
  for (let i = 0; i < 12; i++) ep[i] = -1;
  for (let k = 0; k < 3; k++) ep[pos[k]] = ord[k] + lo;
  let e = 0;
  for (let i = 0; i < 12; i++) if (ep[i] === -1) { while (e >= lo && e < lo + 3) e++; ep[i] = e; e++; }
  for (let i = 0; i < 12; i++) eo[i] = 0;
}

// Corner parity: the parity of the corner permutation (0 even, 1 odd).
function getParity() {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (cp[j] > cp[i]) s++;
  return s % 2;
}

// ------------------------------------------------------------------ move tables
// For each coordinate, a table [value * 18 + move] = the value after that move,
// built by setting a cube to the coordinate, turning, and reading it back.

function buildMoveTable(size, setFn, getFn) {
  const table = new Int32Array(size * 18);
  for (let i = 0; i < size; i++) {
    for (let m = 0; m < 18; m++) {
      setSolved();
      setFn(i);
      applyMove(m);
      table[i * 18 + m] = getFn();
    }
  }
  return table;
}

// ------------------------------------------------------------------ pruning tables
// Breadth-first search from the solved coordinate. `next(state, move)` gives the
// neighbouring state; the table holds the fewest moves to reach each state.

function buildPruning(size, moves, next) {
  const table = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  table[0] = 0;
  queue[0] = 0;
  let head = 0, tail = 1;
  while (head < tail) {
    const cur = queue[head++];
    const d = table[cur];
    for (let k = 0; k < moves.length; k++) {
      const nxt = next(cur, moves[k]);
      if (table[nxt] === 255) {
        table[nxt] = d + 1;
        queue[tail++] = nxt;
      }
    }
  }
  return table;
}

const ALL_MOVES = [];
for (let m = 0; m < 18; m++) ALL_MOVES.push(m);
// Phase 2's moves: U U2 U' R2 F2 D D2 D' L2 B2.
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];

let T = null;

function initTables() {
  if (T) return T;
  // Move tables.
  const twistMove = buildMoveTable(N_TWIST, setTwist, getTwist);
  const flipMove = buildMoveTable(N_FLIP, setFlip, getFlip);
  const frtobrMove = buildMoveTable(N_FRTOBR, setFRtoBR, getFRtoBR);
  const urftodlfMove = buildMoveTable(N_URFTODLF, setURFtoDLF, getURFtoDLF);
  const urtodfMove = buildMoveTable(N_URTODF, setURtoDF, getURtoDF);
  const urtoulMove = buildMoveTable(N_URTOUL, (v) => setEdgeTriple(v, 0), () => getEdgeTriple(0));
  const ubtodfMove = buildMoveTable(N_UBTODF, (v) => setEdgeTriple(v, 3), () => getEdgeTriple(3));

  // Merging the two edge triples into URtoDF. At a phase-1 endpoint (a G1 state)
  // the triples' edges sit in the eight U/D slots, so each triple's value is under
  // 336 there (its combination picks 3 of the 8 U/D slots); the merge table is
  // built over exactly that range. Each entry is made by placing both triples'
  // edges directly, filling the two spare U/D slots with edges 6 and 7 and the
  // middle slots with edges 8..11, then reading URtoDF off the result.
  const merge = new Int32Array(336 * 336);
  const posX = new Int8Array(3);
  const ordX = new Int8Array(3);
  const posY = new Int8Array(3);
  const ordY = new Int8Array(3);
  for (let x = 0; x < 336; x++) {
    for (let y = 0; y < 336; y++) {
      setSolved();
      indexToComb((x / 6) | 0, 12, 3, posX);
      indexToPerm(x % 6, 3, ordX);
      indexToComb((y / 6) | 0, 12, 3, posY);
      indexToPerm(y % 6, 3, ordY);
      for (let i = 0; i < 12; i++) ep[i] = -1;
      for (let k = 0; k < 3; k++) ep[posX[k]] = ordX[k];
      for (let k = 0; k < 3; k++) ep[posY[k]] = ordY[k] + 3;
      let e = 6;
      for (let i = 0; i < 8; i++) if (ep[i] === -1) { ep[i] = e; e++; }
      for (let i = 8; i < 12; i++) ep[i] = i;
      merge[x * 336 + y] = getURtoDF();
    }
  }

  // Phase-1 pruning: (twist, slice) and (flip, slice), indexed [coord * 495 + slice].
  const sliceTwist = buildPruning(N_TWIST * N_SLICE, ALL_MOVES, (i, m) => {
    const slice = i % N_SLICE;
    const twist = (i / N_SLICE) | 0;
    const t2 = twistMove[twist * 18 + m];
    const s2 = (frtobrMove[slice * 24 * 18 + m] / 24) | 0;
    return t2 * N_SLICE + s2;
  });
  const sliceFlip = buildPruning(N_FLIP * N_SLICE, ALL_MOVES, (i, m) => {
    const slice = i % N_SLICE;
    const flip = (i / N_SLICE) | 0;
    const f2 = flipMove[flip * 18 + m];
    const s2 = (frtobrMove[slice * 24 * 18 + m] / 24) | 0;
    return f2 * N_SLICE + s2;
  });

  // Phase-2 pruning: (URFtoDLF, middle perm, parity) and (URtoDF, middle perm,
  // parity), indexed [(coord * 24 + mperm) * 2 + parity]. The middle perm is the
  // FRtoBR value modulo 24. Parity is the corner permutation's parity: every
  // quarter turn is a 4-cycle of corners, hence odd, so it flips; a half turn
  // does not.
  const parityMove = [new Int8Array(18), new Int8Array(18)];
  for (let m = 0; m < 18; m++) {
    const flips = (m % 3) !== 1;
    parityMove[0][m] = flips ? 1 : 0;
    parityMove[1][m] = flips ? 0 : 1;
  }
  const sliceURFtoDLFParity = buildPruning(N_URFTODLF * 24 * 2, MOVES2, (i, m) => {
    const parity = i % 2;
    const rest = (i / 2) | 0;
    const mperm = rest % 24;
    const c = (rest / 24) | 0;
    const c2 = urftodlfMove[c * 18 + m];
    const f2 = frtobrMove[mperm * 18 + m];
    return (c2 * 24 + (f2 % 24)) * 2 + parityMove[parity][m];
  });
  const sliceURtoDFParity = buildPruning(N_URTODF * 24 * 2, MOVES2, (i, m) => {
    const parity = i % 2;
    const rest = (i / 2) | 0;
    const mperm = rest % 24;
    const c = (rest / 24) | 0;
    const c2 = urtodfMove[c * 18 + m];
    const f2 = frtobrMove[mperm * 18 + m];
    return (c2 * 24 + (f2 % 24)) * 2 + parityMove[parity][m];
  });

  T = { twistMove, flipMove, frtobrMove, urftodlfMove, urtodfMove, urtoulMove, ubtodfMove, merge, sliceTwist, sliceFlip, sliceURFtoDLFParity, sliceURtoDFParity, parityMove };
  return T;
}

// ------------------------------------------------------------------ the search
// The moves allowed after a move of face `last` (6 = none yet): never the same
// face twice running, and opposite faces only in the order U D, R L, F B, which
// keeps each distinct sequence from being tried twice (U D and D U are one move
// pair either way round).
const NEXT1 = [];
const NEXT2 = [];
for (let last = 0; last < 7; last++) {
  const l1 = [];
  const l2 = [];
  for (let face = 0; face < 6; face++) {
    if (last === 6 || (face !== last && face !== last - 3)) {
      for (let p = 0; p < 3; p++) l1.push(face * 3 + p);
    }
  }
  for (const m of MOVES2) {
    const face = (m / 3) | 0;
    if (last === 6 || (face !== last && face !== last - 3)) l2.push(m);
  }
  NEXT1.push(l1);
  NEXT2.push(l2);
}
const IS_MOVE2 = new Uint8Array(18);
for (const m of MOVES2) IS_MOVE2[m] = 1;

const MAX_LEN = 22;
const path = new Int8Array(32);

// Search node budget per cube. This — not the clock — bounds the work, which is
// what keeps two runs byte-identical. Tune it so ten cubes fit the wall with room.
const NODES_PER_CUBE = 20000000;

const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// Solves the scratch cube (its cubies as parsed). Returns {moves, nodes}: the
// shortest solution found within the node budget, or null moves if none fit.
function solveCube(nodeBudget) {
  const t = T;
  const flip0 = getFlip();
  const twist0 = getTwist();
  const frtobr0 = getFRtoBR();
  const urftodlf0 = getURFtoDLF();
  const urtoul0 = getEdgeTriple(0);
  const ubtodf0 = getEdgeTriple(3);
  const parity0 = getParity();

  let best = null;
  let bestLen = MAX_LEN + 1;
  let nodes = 0;
  let stop = false;

  const h1 = (flip, twist, slice) => {
    const a = t.sliceFlip[flip * N_SLICE + slice];
    const b = t.sliceTwist[twist * N_SLICE + slice];
    return a > b ? a : b;
  };
  const h2 = (urtodf, urftodlf, mperm, parity) => {
    const a = t.sliceURtoDFParity[(urtodf * 24 + mperm) * 2 + parity];
    const b = t.sliceURFtoDLFParity[(urftodlf * 24 + mperm) * 2 + parity];
    return a > b ? a : b;
  };

  function phase2(depth, togo, urtodf, urftodlf, frtobr, parity, last) {
    if (++nodes > nodeBudget) { stop = true; return false; }
    const mperm = frtobr % 24;
    if (togo === 0) return h2(urtodf, urftodlf, mperm, parity) === 0;
    if (h2(urtodf, urftodlf, mperm, parity) > togo) return false;
    const next = NEXT2[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      if (phase2(depth + 1, togo - 1,
        t.urtodfMove[urtodf * 18 + m],
        t.urftodlfMove[urftodlf * 18 + m],
        t.frtobrMove[frtobr * 18 + m],
        t.parityMove[parity][m],
        (m / 3) | 0)) return true;
      if (stop) return false;
    }
    return false;
  }

  function startPhase2(d1, urftodlf, frtobr, urtoul, ubtodf, parity) {
    const urtodf = t.merge[urtoul * 336 + ubtodf];
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    const d2min = h2(urtodf, urftodlf, frtobr % 24, parity);
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, urtodf, urftodlf, frtobr, parity, last)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        return;
      }
      if (stop) return;
    }
  }

  function phase1(depth, togo, flip, twist, frtobr, urftodlf, urtoul, ubtodf, parity, last) {
    if (++nodes > nodeBudget) { stop = true; return; }
    const slice = (frtobr / 24) | 0;
    if (togo === 0) {
      // A phase-1 endpoint. Skip it when the last move is itself a phase-2 move:
      // dropping that move leaves the same G1 state at a shorter depth, so this
      // endpoint is already covered.
      if (h1(flip, twist, slice) === 0 && (depth === 0 || !IS_MOVE2[path[depth - 1]])) {
        startPhase2(depth, urftodlf, frtobr, urtoul, ubtodf, parity);
      }
      return;
    }
    if (h1(flip, twist, slice) > togo) return;
    const next = NEXT1[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(depth + 1, togo - 1,
        t.flipMove[flip * 18 + m],
        t.twistMove[twist * 18 + m],
        t.frtobrMove[frtobr * 18 + m],
        t.urftodlfMove[urftodlf * 18 + m],
        t.urtoulMove[urtoul * 18 + m],
        t.ubtodfMove[ubtodf * 18 + m],
        t.parityMove[parity][m],
        (m / 3) | 0);
      if (stop) return;
    }
  }

  for (let d1 = 0; d1 < bestLen && !stop; d1++) {
    phase1(0, d1, flip0, twist0, frtobr0, urftodlf0, urtoul0, ubtodf0, parity0, 6);
  }
  return { moves: best, nodes };
}

// ------------------------------------------------------------------ driver
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

initTables();
for (const id of readdirSync(INPUT).sort()) {
  const facelets = readFileSync(join(INPUT, id, 'cube.txt'), 'utf8').trim();
  if (!parseFacelets(facelets)) throw new Error(`${id}/cube.txt names no cube`);
  const { moves } = solveCube(NODES_PER_CUBE);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), (moves ?? []).map(moveName).join(' ') + '\n');
}
