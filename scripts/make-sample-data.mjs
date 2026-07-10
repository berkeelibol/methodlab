/**
 * Generates public/data/sample-scores.csv — a small SYNTHETIC dataset for the
 * "With your data" upload demo of the sampling-distributions module.
 *
 * Fully reproducible: uses the same seeded mulberry32 PRNG as the site (never
 * Math.random). Re-running this script reproduces the identical file.
 *
 * Run: node scripts/make-sample-data.mjs
 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT = resolve(__dirname, '../public/data/sample-scores.csv');
const SEED = 20260708;
const N = 300;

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
function randNormal(rng, mean = 0, sd = 1) {
  let u1 = rng();
  while (u1 === 0) u1 = rng();
  const u2 = rng();
  const z0 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + sd * z0;
}

const rng = mulberry32(SEED);

// wellbeing: sum of 5 Likert items (1..5) with mildly agreeable category probs.
const LIKERT = [0.08, 0.17, 0.3, 0.28, 0.17]; // values 1..5
function drawLikert() {
  const u = rng();
  let cum = 0;
  for (let k = 0; k < LIKERT.length; k++) {
    cum += LIKERT[k];
    if (u < cum) return k + 1;
  }
  return LIKERT.length;
}
function wellbeing() {
  let s = 0;
  for (let i = 0; i < 5; i++) s += drawLikert();
  return s; // 5..25, roughly bell-shaped
}

// reaction_ms: right-skewed (lognormal), a classic non-normal social-science var.
function reactionMs() {
  return Math.round(Math.exp(randNormal(rng, 6.2, 0.35))); // median ~492 ms, right tail
}

const lines = ['id,wellbeing,reaction_ms'];
for (let i = 1; i <= N; i++) {
  lines.push(`${i},${wellbeing()},${reactionMs()}`);
}
mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, lines.join('\n') + '\n');
console.log(`Wrote ${N} rows to ${OUT}`);
