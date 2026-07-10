/**
 * Generates public/data/sample-efa.csv — a SYNTHETIC wide-format dataset for
 * the "With your data" upload demo of the efa module.
 *
 * The eight columns item1..item8 are drawn from the same clean 2-factor
 * simple-structure population as src/lib/stats/efa.ts's "Clean 2-factor
 * structure" preset (buildTrueLoadings(8, 2, 0.75, 0.05)): items 1,3,5,7 load
 * mainly on factor 1 and items 2,4,6,8 mainly on factor 2 (round-robin
 * assignment i % k), each with a small 0.05 cross-loading on the other
 * factor. Standardized items (mean 0, sd 1 in the underlying model) are
 * affinely rescaled to a display mean of 3 (correlations, and therefore the
 * recovered loadings, are invariant to a common positive affine rescaling).
 *
 * A couple of rows with a blank cell are appended so the upload path's
 * "dropped for incomplete/non-numeric rows" notice is exercised on load.
 *
 * Fully reproducible: same seeded mulberry32 / Box-Muller as src/lib/rng.ts
 * (never Math.random). Run: node scripts/make-efa-data.mjs
 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT = resolve(__dirname, '../public/data/sample-efa.csv');

const SEED = 20260710;
const P = 8;
const K = 2;
const MAIN = 0.75;
const CROSS = 0.05;
const N = 300;
const SCALE = 1.2; // display scale
const OFFSET = 3; // display mean (loadings/correlations are invariant to this)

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

// --- ground-truth loadings (mirrors buildTrueLoadings in efa.ts) -----------
function buildTrueLoadings(p, k, mainLoading, crossLoading) {
  const lambda = Array.from({ length: p }, () => new Array(k).fill(0));
  for (let i = 0; i < p; i++) {
    const mainF = i % k;
    for (let f = 0; f < k; f++) lambda[i][f] = f === mainF ? mainLoading : crossLoading;
  }
  const psi = lambda.map((row) => {
    const commun = row.reduce((s, x) => s + x * x, 0);
    return Math.max(0.05, 1 - commun);
  });
  return { lambda, psi };
}

// --- generate ----------------------------------------------------------
const { lambda, psi } = buildTrueLoadings(P, K, MAIN, CROSS);
const sqrtPsi = psi.map(Math.sqrt);
const rng = mulberry32(SEED);

const header = Array.from({ length: P }, (_, i) => `item${i + 1}`);
const lines = [header.join(',')];
for (let t = 0; t < N; t++) {
  const f = Array.from({ length: K }, () => randNormal(rng, 0, 1));
  const row = [];
  for (let i = 0; i < P; i++) {
    let common = 0;
    for (let k = 0; k < K; k++) common += lambda[i][k] * f[k];
    const unique = sqrtPsi[i] * randNormal(rng, 0, 1);
    row.push((OFFSET + SCALE * (common + unique)).toFixed(4));
  }
  lines.push(row.join(','));
}

// two deliberately incomplete rows (a blank cell) to exercise the drop notice
lines.push(['2.9', '', '3.1', '2.8', '3.0', '3.2', '2.7', '3.1'].join(','));
lines.push(['3.0', '3.1', '', '2.9', '', '3.0', '3.2', '2.8'].join(','));

mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, lines.join('\n') + '\n');
console.log(`Wrote ${N} complete + 2 incomplete rows (${P} items) to ${OUT}`);
