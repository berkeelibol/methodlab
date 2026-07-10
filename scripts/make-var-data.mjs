/**
 * Generates public/data/sample-var.csv — a small SYNTHETIC bivariate
 * experience-sampling dataset for the "With your data" upload demo of the
 * var-cross-lagged module.
 *
 * Long / tidy format: one row per (person, time) observation of two variables
 * X and Y. Persons share one VAR(1) coefficient matrix A and have person-varying
 * means (the same model as src/lib/stats/var1.ts). Two persons have only a few
 * time points, so the upload path's "dropped for too few observations" notice is
 * exercised on load.
 *
 * The generating A is a ONE-WAY spillover (X_{t-1} drives Y_t; a21 > 0, a12 = 0)
 * so the estimator has a clear signal to recover. Fully reproducible: uses the
 * same seeded mulberry32 PRNG as the site (never Math.random).
 *
 * Run: node scripts/make-var-data.mjs
 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT = resolve(__dirname, '../public/data/sample-var.csv');

const SEED = 20260710;
// coefficient matrix A = [[a11, a12], [a21, a22]] : one-way spillover X -> Y
const A = [
  [0.5, 0.0],
  [0.3, 0.4],
];
const RHO = 0.2; // innovation correlation
const TAU = 6; // between-person SD of the (display) means
const SCALE = 6; // scale factor on the unit-variance process (display only)
const GRAND = [50, 50]; // display grand means for X and Y
const FULL_T = 40; // most persons
const FULL_PERSONS = 24;
const SHORT = [3, 4]; // two extra persons with too few points (get dropped)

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
function matVec(M, v) {
  return [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
}
function matMul(P, Q) {
  return [
    [P[0][0] * Q[0][0] + P[0][1] * Q[1][0], P[0][0] * Q[0][1] + P[0][1] * Q[1][1]],
    [P[1][0] * Q[0][0] + P[1][1] * Q[1][0], P[1][0] * Q[0][1] + P[1][1] * Q[1][1]],
  ];
}
function chol2(M) {
  const l11 = Math.sqrt(M[0][0]);
  const l21 = M[1][0] / l11;
  const l22 = Math.sqrt(M[1][1] - l21 * l21);
  return [
    [l11, 0],
    [l21, l22],
  ];
}
// Lyapunov Gamma0 = A Gamma0 A' + Sigma via vec/Kronecker (4x4 solve)
function lyapunov(A, Sigma) {
  const M = [];
  for (let i = 0; i < 2; i++)
    for (let k = 0; k < 2; k++) {
      const row = [];
      for (let j = 0; j < 2; j++)
        for (let l = 0; l < 2; l++) {
          const r = 2 * i + k,
            c = 2 * j + l;
          row.push((r === c ? 1 : 0) - A[i][j] * A[k][l]);
        }
      M.push(row);
    }
  const b = [Sigma[0][0], Sigma[1][0], Sigma[0][1], Sigma[1][1]];
  // Gaussian elimination
  const a = M.map((r, i) => [...r, b[i]]);
  for (let col = 0; col < 4; col++) {
    let piv = col;
    for (let r = col + 1; r < 4; r++)
      if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
    [a[col], a[piv]] = [a[piv], a[col]];
    const d = a[col][col];
    for (let j = col; j <= 4; j++) a[col][j] /= d;
    for (let r = 0; r < 4; r++) {
      if (r === col) continue;
      const f = a[r][col];
      for (let j = col; j <= 4; j++) a[r][j] -= f * a[col][j];
    }
  }
  return [
    [a[0][4], a[2][4]],
    [a[1][4], a[3][4]],
  ];
}

const rng = mulberry32(SEED);
const Sigma = [
  [1, RHO],
  [RHO, 1],
];
const Lsig = chol2(Sigma);
const Lg = chol2(lyapunov(A, Sigma));

const lengths = [];
for (let p = 0; p < FULL_PERSONS; p++) lengths.push(FULL_T);
for (const s of SHORT) lengths.push(s);

const lines = ['id,time,x,y'];
let idx = 1;
for (const T of lengths) {
  const id = `p${String(idx).padStart(2, '0')}`;
  const mu = [randNormal(rng, 0, TAU), randNormal(rng, 0, TAU)];
  let dev = matVec(Lg, [randNormal(rng, 0, 1), randNormal(rng, 0, 1)]);
  for (let t = 0; t < T; t++) {
    if (t > 0) {
      const e = matVec(Lsig, [randNormal(rng, 0, 1), randNormal(rng, 0, 1)]);
      const nx = matVec(A, dev);
      dev = [nx[0] + e[0], nx[1] + e[1]];
    }
    const x = Math.round(GRAND[0] + mu[0] + SCALE * dev[0]);
    const y = Math.round(GRAND[1] + mu[1] + SCALE * dev[1]);
    lines.push(`${id},${t + 1},${x},${y}`);
  }
  idx += 1;
}

mkdirSync(dirname(OUT), { recursive: true });
writeFileSync(OUT, lines.join('\n') + '\n');
console.log(`Wrote ${lines.length - 1} rows (${lengths.length} persons) to ${OUT}`);
