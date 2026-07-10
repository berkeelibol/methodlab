/**
 * Generates public/data/sample-pvalues.csv — a small SYNTHETIC column of
 * p-values for the "With your data" upload demo of the p-values module.
 *
 * The column is a realistic MIXTURE: many p-values come from true nulls
 * (Uniform(0,1)) and some from a real medium effect (right-skewed toward 0),
 * exactly as the module's two-sided one-sample z-test (sigma known = 1) would
 * produce. A few deliberately invalid rows (a blank, a 0, and a value > 1) are
 * included so the upload path's "dropped for not being a valid p-value" notice
 * is exercised on load.
 *
 * Fully reproducible: uses the same seeded mulberry32 PRNG as the site
 * (never Math.random). Run: node scripts/make-pvalues-data.mjs
 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT = resolve(__dirname, '../public/data/sample-pvalues.csv');

const SEED = 20260710;
const N = 30; // sample size per simulated study
const N_NULL = 250; // studies with no effect (delta = 0)
const N_EFFECT = 150; // studies with a real effect
const DELTA = 0.45; // effect size for the effect studies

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
// Hart/West standard-normal CDF — identical to normalCdf in src/lib/stats/pvalues.ts.
function normalCdf(z) {
  const xabs = Math.abs(z);
  let c;
  if (xabs > 37) {
    c = 0;
  } else {
    const e = Math.exp(-(xabs * xabs) / 2);
    let b;
    if (xabs < 7.07106781186547) {
      b = 3.52624965998911e-2 * xabs + 0.700383064443688;
      b = b * xabs + 6.37396220353165;
      b = b * xabs + 33.912866078383;
      b = b * xabs + 112.079291497871;
      b = b * xabs + 221.213596169931;
      b = b * xabs + 220.206867912376;
      c = e * b;
      b = 8.83883476483184e-2 * xabs + 1.75566716318264;
      b = b * xabs + 16.064177579207;
      b = b * xabs + 86.7807322029461;
      b = b * xabs + 296.564248779674;
      b = b * xabs + 637.333633378831;
      b = b * xabs + 793.826512519948;
      b = b * xabs + 440.413735824752;
      c = c / b;
    } else {
      b = xabs + 0.65;
      b = xabs + 4 / b;
      b = xabs + 3 / b;
      b = xabs + 2 / b;
      b = xabs + 1 / b;
      c = (e / b) / 2.506628274631;
    }
  }
  return z > 0 ? 1 - c : c;
}

function studyP(rng, delta) {
  let sum = 0;
  for (let i = 0; i < N; i++) sum += randNormal(rng, delta, 1);
  const z = Math.sqrt(N) * (sum / N);
  return 2 * normalCdf(-Math.abs(z));
}

const rng = mulberry32(SEED);
const rows = [];
for (let i = 0; i < N_NULL; i++) rows.push(studyP(rng, 0).toFixed(6));
for (let i = 0; i < N_EFFECT; i++) rows.push(studyP(rng, DELTA).toFixed(6));

// three deliberately invalid rows to exercise the drop-invalid notice
const invalid = ['', '0', '1.4'];

const lines = ['p', ...rows, ...invalid];
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, lines.join('\n') + '\n');
console.log(
  `Wrote ${rows.length} valid + ${invalid.length} invalid p-values to ${OUT}`
);
