/**
 * Generates public/data/sample-network.csv — a SYNTHETIC wide-format dataset for
 * the "With your data" upload demo of the network-models module.
 *
 * The six columns item1..item6 are drawn from a multivariate normal whose
 * precision matrix K is the same sparse "chain" Gaussian graphical model used by
 * src/lib/stats/ggm.ts (buildPrecision('chain', 6, 0.4)). Data are x = L z with
 * Sigma = K^{-1} = L L^T, so the estimated partial-correlation network recovers
 * the chain (adjacent items linked, non-adjacent items ~ conditionally
 * independent). Values are affinely rescaled to a display mean of 3 (partial
 * correlations are scale/shift invariant, so this does not change the network).
 *
 * A couple of rows with a blank cell are appended so the upload path's
 * "dropped for incomplete/non-numeric rows" notice is exercised on load.
 *
 * Fully reproducible: same seeded mulberry32 / Box-Muller as src/lib/rng.ts
 * (never Math.random). Run: node scripts/make-network-data.mjs
 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT = resolve(__dirname, '../public/data/sample-network.csv');

const SEED = 20260710;
const P = 6;
const STRENGTH = 0.4;
const N = 150;
const SCALE = 1.4; // display scale
const OFFSET = 3; // display mean (network is invariant to this)

// --- mulberry32 / randNormal (identical to src/lib/rng.ts) -----------------
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randNormal(rng, mean = 0, sd = 1) {
  let u1 = rng();
  while (u1 === 0) u1 = rng();
  const u2 = rng();
  const z0 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + sd * z0;
}

// --- linear algebra (mirrors src/lib/stats/ggm.ts) -------------------------
function matInverse(a) {
  const n = a.length;
  const m = a.map((row, i) => {
    const r = row.slice();
    for (let j = 0; j < n; j++) r.push(i === j ? 1 : 0);
    return r;
  });
  for (let col = 0; col < n; col++) {
    let piv = col;
    let best = Math.abs(m[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(m[r][col]);
      if (v > best) { best = v; piv = r; }
    }
    if (piv !== col) { const t = m[piv]; m[piv] = m[col]; m[col] = t; }
    const pv = m[col][col];
    for (let j = 0; j < 2 * n; j++) m[col][j] /= pv;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = m[r][col];
      for (let j = 0; j < 2 * n; j++) m[r][j] -= f * m[col][j];
    }
  }
  return m.map((row) => row.slice(n));
}
function cholesky(a) {
  const n = a.length;
  const L = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let sum = a[i][j];
      for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
      L[i][j] = i === j ? Math.sqrt(sum) : sum / L[j][j];
    }
  return L;
}
function buildPrecision(p, strength) {
  const K = Array.from({ length: p }, () => new Array(p).fill(0));
  const degree = new Array(p).fill(0);
  for (let i = 0; i + 1 < p; i++) {
    const sign = i % 2 === 0 ? -1 : 1;
    const val = sign * strength;
    K[i][i + 1] = val; K[i + 1][i] = val;
    degree[i] += 1; degree[i + 1] += 1;
  }
  for (let i = 0; i < p; i++) K[i][i] = 1 + degree[i] * strength;
  return K;
}

// --- generate --------------------------------------------------------------
const K = buildPrecision(P, STRENGTH);
const Sigma = matInverse(K);
const L = cholesky(Sigma);
const rng = mulberry32(SEED);

const header = Array.from({ length: P }, (_, i) => `item${i + 1}`);
const lines = [header.join(',')];
for (let t = 0; t < N; t++) {
  const z = Array.from({ length: P }, () => randNormal(rng, 0, 1));
  const row = [];
  for (let i = 0; i < P; i++) {
    let s = 0;
    for (let k = 0; k <= i; k++) s += L[i][k] * z[k];
    row.push((OFFSET + SCALE * s).toFixed(4));
  }
  lines.push(row.join(','));
}

// two deliberately incomplete rows (a blank cell) to exercise the drop notice
lines.push(['2.9', '', '3.1', '2.8', '3.0', '3.2'].join(','));
lines.push(['3.0', '3.1', '', '2.9', '', '3.0'].join(','));

mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, lines.join('\n') + '\n');
console.log(`Wrote ${N} complete + 2 incomplete rows (${P} items) to ${OUT}`);
