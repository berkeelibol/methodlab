/**
 * Generates public/data/sample-cfa.csv — a SYNTHETIC wide-format dataset for
 * the "With your data" upload demo of the cfa-one-factor module.
 *
 * The six columns item1..item6 are drawn from the same one-factor
 * (correctly-specified) generating model as src/lib/stats/cfa.ts's
 * one-factor branch: a common true loading magnitude STRENGTH per item,
 * unique variance 1 - STRENGTH^2, x_i = STRENGTH*f + sqrt(1-STRENGTH^2)*e_i
 * with f, e_i ~ N(0,1) independent. Values are affinely rescaled to a display
 * mean of 3.5 and a modest spread (correlations are scale/shift invariant, so
 * this does not change the recoverable one-factor structure).
 *
 * A couple of rows with a blank cell are appended so the upload path's
 * "dropped for incomplete/non-numeric rows" notice is exercised on load.
 *
 * Fully reproducible: same seeded mulberry32 / Box-Muller as src/lib/rng.ts
 * (never Math.random). Run: node scripts/make-cfa-data.mjs
 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT = resolve(__dirname, '../public/data/sample-cfa.csv');

const SEED = 20260710;
const P = 6;
const STRENGTH = 0.65;
const N = 300;
const SCALE = 1.1; // display scale
const OFFSET = 3.5; // display mean (the one-factor structure is scale/shift invariant)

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

// --- generate ----------------------------------------------------------
const rng = mulberry32(SEED);
const uniquePsi = Math.sqrt(1 - STRENGTH * STRENGTH);

const header = Array.from({ length: P }, (_, i) => `item${i + 1}`);
const lines = [header.join(',')];
for (let t = 0; t < N; t++) {
  const f = randNormal(rng, 0, 1);
  const row = [];
  for (let i = 0; i < P; i++) {
    const x = STRENGTH * f + uniquePsi * randNormal(rng, 0, 1);
    row.push((OFFSET + SCALE * x).toFixed(4));
  }
  lines.push(row.join(','));
}

// two deliberately incomplete rows (a blank cell) to exercise the drop notice
lines.push(['3.4', '', '3.6', '3.3', '3.5', '3.7'].join(','));
lines.push(['3.5', '3.6', '', '3.4', '', '3.5'].join(','));

mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, lines.join('\n') + '\n');
console.log(`Wrote ${N} complete + 2 incomplete rows (${P} items) to ${OUT}`);
