/**
 * Generates public/data/sample-diary.csv — a small SYNTHETIC daily-diary
 * dataset for the "With your data" upload demo of the ar1-diary module.
 *
 * Long / tidy format: one row per (person, day) mood observation. Persons share
 * one AR(1) inertia phi and have person-varying means (the same model as
 * src/lib/stats/ar1.ts). Two persons have only a few days of data, so the
 * upload path's "dropped for too few observations" notice is exercised.
 *
 * Fully reproducible: uses the same seeded mulberry32 PRNG as the site (never
 * Math.random). Re-running this script reproduces the identical file.
 *
 * Run: node scripts/make-diary-data.mjs
 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT = resolve(__dirname, '../public/data/sample-diary.csv');

const SEED = 20260709;
const PHI = 0.5; // shared inertia
const SIGMA = 8; // innovation SD
const TAU = 7; // between-person SD of the mean
const GRAND_MEAN = 55; // grand mean of person means (mood 0-100 scale)
const FULL_DAYS = 21; // most persons: 3 weeks
const FULL_PERSONS = 23; // persons with a full series
const SHORT = [3, 4]; // two extra persons with too few days (get dropped)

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
const stationarySd = SIGMA / Math.sqrt(1 - PHI * PHI);

// person lengths: 23 full + 2 short (matching the module's stream flavour)
const lengths = [];
for (let p = 0; p < FULL_PERSONS; p++) lengths.push(FULL_DAYS);
for (const s of SHORT) lengths.push(s);

const lines = ['id,day,mood'];
let personIndex = 1;
for (const T of lengths) {
  const id = `p${String(personIndex).padStart(2, '0')}`;
  const mu = randNormal(rng, GRAND_MEAN, TAU);
  let prev = randNormal(rng, mu, stationarySd);
  for (let t = 0; t < T; t++) {
    const y = t === 0 ? prev : mu + PHI * (prev - mu) + randNormal(rng, 0, SIGMA);
    prev = y;
    const mood = Math.max(0, Math.min(100, Math.round(y)));
    lines.push(`${id},${t + 1},${mood}`);
  }
  personIndex += 1;
}

mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, lines.join('\n') + '\n');
console.log(`Wrote ${lines.length - 1} rows (${lengths.length} persons) to ${OUT}`);
