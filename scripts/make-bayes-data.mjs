/**
 * Generates public/data/sample-bayes.csv — a small SYNTHETIC numeric column for
 * the "With your data" upload demo of the bayesian-updating module.
 *
 * The column is continuous (drawn from Normal(mu = 0.5, sigma = 1)), so the
 * upload path selects the MEAN (Normal-Normal, sigma known = 1) conjugate model
 * — exactly the model that generated the data, so the posterior should recover
 * mu ~= 0.5. A few deliberately non-numeric rows (a blank and "n/a") are added so
 * the upload path's "dropped as non-numeric" notice is exercised on load.
 *
 * Fully reproducible: uses the same seeded mulberry32 PRNG and Box-Muller normal
 * as src/lib/rng.ts (never Math.random). Run: node scripts/make-bayes-data.mjs
 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT = resolve(__dirname, '../public/data/sample-bayes.csv');

const SEED = 20260710;
const MU = 0.5; // true mean
const SIGMA = 1; // known standard deviation (matches the model's sigma = 1)
const N = 50; // number of observations

// mulberry32 / randNormal — identical to src/lib/rng.ts.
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

const rng = mulberry32(SEED);
const rows = [];
for (let i = 0; i < N; i++) rows.push(randNormal(rng, MU, SIGMA).toFixed(6));

// two deliberately non-numeric rows to exercise the drop-non-numeric notice
const invalid = ['', 'n/a'];

const lines = ['value', ...rows, ...invalid];
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, lines.join('\n') + '\n');
console.log(`Wrote ${rows.length} numeric + ${invalid.length} invalid values to ${OUT}`);
