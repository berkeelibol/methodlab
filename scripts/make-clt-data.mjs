/**
 * Generates public/data/sample-clt.csv — a small SYNTHETIC numeric column for
 * the "With your data" upload demo of the central-limit-theorem module.
 *
 * Drawn from the same heavy-tailed Pareto(alpha=10, xm=1) population as the
 * 'heavytail' preset in src/lib/stats/clt.ts (true mean 10/9, sd
 * sqrt(10/648), skewness ~2.811, excess kurtosis ~14.829) — a genuinely
 * distinct, interesting shape for the upload demo (right-skewed with a much
 * heavier tail than the built-in exponential shape), so resampling it at
 * small n visibly shows non-normal skewness/kurtosis of the standardized
 * mean before it fades at large n.
 *
 * A few deliberately non-numeric rows (a blank and "n/a") are added so the
 * upload path's "dropped as blank or non-numeric" notice is exercised on
 * load.
 *
 * Fully reproducible: uses the same seeded mulberry32 PRNG as the site (never
 * Math.random). Run: node scripts/make-clt-data.mjs
 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT = resolve(__dirname, '../public/data/sample-clt.csv');

const SEED = 20260710;
const PARETO_ALPHA = 10;
const PARETO_XM = 1;
const N = 400; // number of observations

// mulberry32 — identical to src/lib/rng.ts.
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

// Pareto Type I via inverse-CDF, identical to drawPareto in src/lib/stats/clt.ts.
function drawPareto(rng) {
  let u = rng();
  while (u <= 0) u = rng();
  return PARETO_XM * Math.pow(u, -1 / PARETO_ALPHA);
}

const rng = mulberry32(SEED);
const rows = [];
for (let i = 0; i < N; i++) rows.push(drawPareto(rng).toFixed(6));

// two deliberately non-numeric rows to exercise the drop-notice
const invalid = ['', 'n/a'];

const lines = ['value', ...rows, ...invalid];
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, lines.join('\n') + '\n');
console.log(`Wrote ${rows.length} numeric + ${invalid.length} invalid values to ${OUT}`);
