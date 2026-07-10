/**
 * Model layer for the "cross-lagged dynamics: the VAR(1) simulator" module.
 * Pure functions only: generate(params, seed) -> data, estimateSeries(list) ->
 * results. No DOM, no charts. The multivariate extension of src/lib/stats/ar1.ts.
 *
 * Data model: a bivariate first-order vector autoregression (VAR(1)) in
 * person-centered form. For each person we draw a deviation process
 *
 *     y_t = A y_{t-1} + e_t ,   e_t ~ N(0, Sigma) ,   y_t = (x1_t, x2_t)'
 *
 * with the 2x2 coefficient matrix A = [[a11, a12], [a21, a22]] (the diagonals
 * a11, a22 are the inertia / carry-over of each variable; the off-diagonals a12,
 * a21 are the cross-lagged spillover of the OTHER variable's previous value).
 * The innovations have unit variances and correlation rho, so
 * Sigma = [[1, rho], [rho, 1]]. Each person p has a mean mu_p (a 2-vector, each
 * component ~ N(0, tau^2)); the observed series is y_t + mu_p. The deviation
 * process is initialised from the stationary distribution y_0 ~ N(0, Gamma0),
 * where Gamma0 solves the discrete Lyapunov equation
 *
 *     Gamma0 = A Gamma0 A' + Sigma
 *
 * so the process is stationary from t = 0. Gamma0 is obtained closed-form via
 * the vec/Kronecker identity vec(Gamma0) = (I - A⊗A)^{-1} vec(Sigma).
 *
 * Stationarity requires the spectral radius of A (its largest eigenvalue
 * modulus) to be < 1. Outside that region the process explodes; the UI shows a
 * warning instead of plotting garbage (a pedagogical failure mode).
 *
 * Estimators (per person): OLS of y_t on y_{t-1} — two regressions with an
 * intercept, sharing one lagged-predictor cross-product matrix — giving a 2x2
 * A-hat; pooled across persons by elementwise mean. Empirical lag-1 cross-
 * covariance/correlation are also reported.
 *
 * Correctness anchors (tests/var1.test.ts): the Lyapunov Gamma0 matches the
 * long-run empirical covariance; empirical lag-1 cross-covariance ~ A·Gamma0;
 * with a12=a21=0 the cross-lags estimate ~0 and each margin reproduces AR(1)
 * (ACF(1) ~ a11); OLS -> A at large T, biased toward 0 at small T; determinism;
 * spectral radius correct on hand cases.
 */
import { mulberry32, randNormal } from '../rng';

/** Minimum series length per person required by the upload path (need enough
 * lagged pairs for a stable 2-predictor regression). */
export const MIN_SERIES_LENGTH = 5;

export type Mat2 = number[][]; // 2x2, row-major: [[m00, m01], [m10, m11]]

export interface Var1Params {
  /** inertia of x1 (a11) */
  a11: number;
  /** inertia of x2 (a22) */
  a22: number;
  /** cross-lag: effect of x2_{t-1} on x1_t (a12) */
  a12: number;
  /** cross-lag: effect of x1_{t-1} on x2_t (a21) */
  a21: number;
  /** correlation of the innovations (Sigma off-diagonal), -0.9..0.9 */
  rho: number;
  /** time points per person (series length T) */
  timePoints: number;
  /** number of persons */
  persons: number;
  /** between-person SD of the person means (each variable), tau */
  tau: number;
}

export interface PersonSeries {
  /** person label */
  id: string;
  /** person means (mu_x1, mu_x2) */
  mu: [number, number];
  /** observed x1 series, length T */
  x1: number[];
  /** observed x2 series, length T */
  x2: number[];
  /** per-person OLS estimate of A (2x2) or null if not estimable */
  aHat: Mat2 | null;
}

export interface VarEstimate {
  /** number of persons contributing series */
  persons: number;
  /** per-person A-hat (2x2) or null */
  aHats: (Mat2 | null)[];
  /** number of persons with a finite A-hat */
  nFinite: number;
  /** pooled (elementwise mean over finite A-hats) estimate of A */
  meanA: Mat2;
  /** pooled empirical contemporaneous covariance (own-mean centered, /T) */
  empGamma0: Mat2;
  /** pooled empirical lag-1 cross-covariance E[y_t y_{t-1}'] (/T) */
  empGamma1: Mat2;
  /** empirical lag-1 cross-correlation (empGamma1 normalized by empGamma0 SDs) */
  crossCorr1: Mat2;
}

export interface Var1Result {
  params: Var1Params;
  /** the true coefficient matrix A */
  A: Mat2;
  /** the innovation covariance Sigma = [[1, rho], [rho, 1]] */
  Sigma: Mat2;
  /** stationary covariance Gamma0 (Lyapunov solution) or null if non-stationary */
  Gamma0: Mat2 | null;
  /** spectral radius of A (largest eigenvalue modulus) */
  spectralRadius: number;
  /** whether A is stationary (spectral radius < 1) */
  stationary: boolean;
  /** the drawn per-person series */
  series: PersonSeries[];
  /** estimators over the drawn series */
  estimate: VarEstimate;
}

// ---------------------------------------------------------------------------
// 2x2 / small-matrix linear algebra (kept local, no non-rng dependencies)
// ---------------------------------------------------------------------------

function mean(xs: number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return xs.length ? s / xs.length : NaN;
}

/** Multiply a 2x2 matrix by a 2-vector. */
function matVec(M: Mat2, v: [number, number]): [number, number] {
  return [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
}

/** Multiply two 2x2 matrices. */
export function matMul(A: Mat2, B: Mat2): Mat2 {
  return [
    [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
    [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]],
  ];
}

/**
 * Spectral radius of a 2x2 matrix: the largest eigenvalue modulus. Eigenvalues
 * solve lambda^2 - tr*lambda + det = 0. When the discriminant is negative the
 * eigenvalues are a complex-conjugate pair with modulus sqrt(det).
 */
export function spectralRadius(A: Mat2): number {
  const tr = A[0][0] + A[1][1];
  const det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
  const disc = tr * tr - 4 * det;
  if (disc >= 0) {
    const s = Math.sqrt(disc);
    return Math.max(Math.abs((tr + s) / 2), Math.abs((tr - s) / 2));
  }
  // complex conjugate eigenvalues: modulus^2 = product of eigenvalues = det
  return Math.sqrt(Math.max(0, det));
}

/** A is stationary iff its spectral radius is strictly below 1. */
export function isStationary(A: Mat2): boolean {
  return spectralRadius(A) < 1;
}

/**
 * Solve a 4x4 linear system M x = b by Gaussian elimination with partial
 * pivoting. Returns null if the matrix is (numerically) singular.
 */
function solve4(M: number[][], b: number[]): number[] | null {
  const n = 4;
  // augmented copy
  const a = M.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    // partial pivot
    let piv = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(a[r][col]) > Math.abs(a[piv][col])) piv = r;
    }
    if (Math.abs(a[piv][col]) < 1e-14) return null;
    [a[col], a[piv]] = [a[piv], a[col]];
    const d = a[col][col];
    for (let j = col; j <= n; j++) a[col][j] /= d;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = a[r][col];
      if (f === 0) continue;
      for (let j = col; j <= n; j++) a[r][j] -= f * a[col][j];
    }
  }
  return [a[0][n], a[1][n], a[2][n], a[3][n]];
}

/**
 * Stationary covariance Gamma0 solving the discrete Lyapunov equation
 * Gamma0 = A Gamma0 A' + Sigma, via vec(Gamma0) = (I - A⊗A)^{-1} vec(Sigma)
 * (column-major vec, standard Kronecker product). Returns null when A is not
 * stationary (the system is singular / the solution is not a valid covariance).
 */
export function lyapunovGamma0(A: Mat2, Sigma: Mat2): Mat2 | null {
  if (!isStationary(A)) return null;
  // Kronecker A⊗A (4x4): block (i,j) = A[i][j] * A. Row = 2i+k, col = 2j+l.
  const M: number[][] = [];
  for (let i = 0; i < 2; i++) {
    for (let k = 0; k < 2; k++) {
      const row: number[] = [];
      for (let j = 0; j < 2; j++) {
        for (let l = 0; l < 2; l++) {
          const kron = A[i][j] * A[k][l];
          const r = 2 * i + k;
          const c = 2 * j + l;
          row.push((r === c ? 1 : 0) - kron);
        }
      }
      M.push(row);
    }
  }
  // column-major vec(Sigma) = [S00, S10, S01, S11]
  const vecS = [Sigma[0][0], Sigma[1][0], Sigma[0][1], Sigma[1][1]];
  const g = solve4(M, vecS);
  if (!g) return null;
  // reshape column-major: g = [G00, G10, G01, G11]
  const G: Mat2 = [
    [g[0], g[2]],
    [g[1], g[3]],
  ];
  // symmetrise the tiny asymmetry from round-off
  const off = (G[0][1] + G[1][0]) / 2;
  G[0][1] = off;
  G[1][0] = off;
  if (!(G[0][0] > 0) || !(G[1][1] > 0)) return null;
  return G;
}

/** Lower Cholesky factor L of a 2x2 SPD matrix (L L' = M), or null. */
function chol2(M: Mat2): Mat2 | null {
  const l11 = Math.sqrt(M[0][0]);
  if (!(l11 > 0)) return null;
  const l21 = M[1][0] / l11;
  const d = M[1][1] - l21 * l21;
  if (!(d >= 0)) return null;
  const l22 = Math.sqrt(d);
  return [
    [l11, 0],
    [l21, l22],
  ];
}

// ---------------------------------------------------------------------------
// Estimators
// ---------------------------------------------------------------------------

/**
 * Per-person OLS estimate of A: two regressions of (x1_t, x2_t) on
 * (x1_{t-1}, x2_{t-1}) with an intercept, sharing one centered lagged-predictor
 * cross-product matrix. Returns the 2x2 A-hat, or null for series that are too
 * short or whose lagged predictors are collinear/degenerate.
 */
export function estimatePersonA(x1: number[], x2: number[]): Mat2 | null {
  const T = Math.min(x1.length, x2.length);
  const n = T - 1; // number of (t-1, t) pairs
  if (n < 3) return null;
  // predictor means (lagged values, indices 0..T-2) and response means (1..T-1)
  let mp1 = 0;
  let mp2 = 0;
  let mr1 = 0;
  let mr2 = 0;
  for (let t = 1; t < T; t++) {
    mp1 += x1[t - 1];
    mp2 += x2[t - 1];
    mr1 += x1[t];
    mr2 += x2[t];
  }
  mp1 /= n;
  mp2 /= n;
  mr1 /= n;
  mr2 /= n;
  // centered cross-products
  let s11 = 0; // sum p1*p1
  let s12 = 0; // sum p1*p2
  let s22 = 0; // sum p2*p2
  let b1p1 = 0; // sum p1*r1
  let b1p2 = 0; // sum p2*r1
  let b2p1 = 0; // sum p1*r2
  let b2p2 = 0; // sum p2*r2
  for (let t = 1; t < T; t++) {
    const p1 = x1[t - 1] - mp1;
    const p2 = x2[t - 1] - mp2;
    const r1 = x1[t] - mr1;
    const r2 = x2[t] - mr2;
    s11 += p1 * p1;
    s12 += p1 * p2;
    s22 += p2 * p2;
    b1p1 += p1 * r1;
    b1p2 += p2 * r1;
    b2p1 += p1 * r2;
    b2p2 += p2 * r2;
  }
  const det = s11 * s22 - s12 * s12;
  if (!(Math.abs(det) > 1e-12)) return null;
  // inverse of the 2x2 predictor cross-product matrix
  const i11 = s22 / det;
  const i12 = -s12 / det;
  const i22 = s11 / det;
  // row 1: [a11, a12] = Sxx^{-1} [b1p1, b1p2]
  const a11 = i11 * b1p1 + i12 * b1p2;
  const a12 = i12 * b1p1 + i22 * b1p2;
  // row 2: [a21, a22] = Sxx^{-1} [b2p1, b2p2]
  const a21 = i11 * b2p1 + i12 * b2p2;
  const a22 = i12 * b2p1 + i22 * b2p2;
  return [
    [a11, a12],
    [a21, a22],
  ];
}

/** Empirical contemporaneous (C0) and lag-1 (C1) covariance for one series,
 * own-mean centered, divided by T (biased denominator, matching the AR(1)
 * module's ACF convention). C1[i][j] = cov(y_i,t, y_j,t-1). */
function personCovs(x1: number[], x2: number[]): { c0: Mat2; c1: Mat2 } | null {
  const T = Math.min(x1.length, x2.length);
  if (T < 2) return null;
  const m1 = mean(x1.slice(0, T));
  const m2 = mean(x2.slice(0, T));
  let c000 = 0;
  let c001 = 0;
  let c011 = 0;
  let c100 = 0;
  let c101 = 0;
  let c110 = 0;
  let c111 = 0;
  for (let t = 0; t < T; t++) {
    const d1 = x1[t] - m1;
    const d2 = x2[t] - m2;
    c000 += d1 * d1;
    c001 += d1 * d2;
    c011 += d2 * d2;
    if (t >= 1) {
      const p1 = x1[t - 1] - m1;
      const p2 = x2[t - 1] - m2;
      c100 += d1 * p1;
      c101 += d1 * p2;
      c110 += d2 * p1;
      c111 += d2 * p2;
    }
  }
  const c0: Mat2 = [
    [c000 / T, c001 / T],
    [c001 / T, c011 / T],
  ];
  const c1: Mat2 = [
    [c100 / T, c101 / T],
    [c110 / T, c111 / T],
  ];
  return { c0, c1 };
}

/**
 * Estimate the pooled A-hat, empirical contemporaneous covariance, empirical
 * lag-1 cross-covariance and lag-1 cross-correlation for a set of bivariate
 * series. Shared by the generator and the upload path.
 */
export function estimateSeries(
  seriesList: { x1: number[]; x2: number[] }[]
): VarEstimate {
  const aHats = seriesList.map((s) => estimatePersonA(s.x1, s.x2));
  const finite = aHats.filter((a): a is Mat2 => a !== null && a.every((row) => row.every(Number.isFinite)));

  const meanA: Mat2 = [
    [NaN, NaN],
    [NaN, NaN],
  ];
  if (finite.length) {
    for (let i = 0; i < 2; i++) {
      for (let j = 0; j < 2; j++) {
        let s = 0;
        for (const a of finite) s += a[i][j];
        meanA[i][j] = s / finite.length;
      }
    }
  }

  // pooled empirical covariances (average the per-person matrices)
  const g0: Mat2 = [
    [0, 0],
    [0, 0],
  ];
  const g1: Mat2 = [
    [0, 0],
    [0, 0],
  ];
  let nCov = 0;
  for (const s of seriesList) {
    const cv = personCovs(s.x1, s.x2);
    if (!cv) continue;
    nCov += 1;
    for (let i = 0; i < 2; i++) {
      for (let j = 0; j < 2; j++) {
        g0[i][j] += cv.c0[i][j];
        g1[i][j] += cv.c1[i][j];
      }
    }
  }
  if (nCov) {
    for (let i = 0; i < 2; i++) {
      for (let j = 0; j < 2; j++) {
        g0[i][j] /= nCov;
        g1[i][j] /= nCov;
      }
    }
  }
  const sd1 = Math.sqrt(g0[0][0]);
  const sd2 = Math.sqrt(g0[1][1]);
  const cc: Mat2 = [
    [g1[0][0] / (sd1 * sd1), g1[0][1] / (sd1 * sd2)],
    [g1[1][0] / (sd2 * sd1), g1[1][1] / (sd2 * sd2)],
  ];

  return {
    persons: seriesList.length,
    aHats,
    nFinite: finite.length,
    meanA,
    empGamma0: g0,
    empGamma1: g1,
    crossCorr1: cc,
  };
}

// ---------------------------------------------------------------------------
// Generator
// ---------------------------------------------------------------------------

/**
 * Draw `persons` bivariate VAR(1) series from the shared-A, person-varying-mean
 * model. Stream order is fixed for reproducibility: all person means first
 * (persons draws of (mu_x1, mu_x2) from N(0, tau^2)), then each person's series
 * (a stationary initial value y_0 ~ N(0, Gamma0) followed by T-1 innovations
 * e_t ~ N(0, Sigma)). A given (params, seed) always reproduces the same data.
 *
 * When A is non-stationary Gamma0 does not exist; the process is initialised at
 * the mean and would explode, so `stationary` is false and the UI is expected
 * to show a warning rather than plot the result.
 */
export function generate(params: Var1Params, seed: number): Var1Result {
  const { a11, a22, a12, a21, rho, timePoints, persons, tau } = params;
  const T = Math.max(2, Math.trunc(timePoints));
  const P = Math.max(1, Math.trunc(persons));
  const A: Mat2 = [
    [a11, a12],
    [a21, a22],
  ];
  const r = Math.max(-0.999, Math.min(0.999, rho));
  const Sigma: Mat2 = [
    [1, r],
    [r, 1],
  ];
  const radius = spectralRadius(A);
  const stationary = radius < 1;
  const Gamma0 = lyapunovGamma0(A, Sigma);
  const Lsig = chol2(Sigma)!; // Sigma is always SPD for |rho| < 1
  const Lg = Gamma0 ? chol2(Gamma0) : null;

  const rng = mulberry32(seed >>> 0);
  const sdBetween = Math.max(0, tau);

  // 1) person means (each variable), fixed order
  const mus: [number, number][] = new Array(P);
  for (let p = 0; p < P; p++) {
    mus[p] = [randNormal(rng, 0, sdBetween), randNormal(rng, 0, sdBetween)];
  }

  // 2) per-person series
  const series: PersonSeries[] = new Array(P);
  const forEstimate: { x1: number[]; x2: number[] }[] = new Array(P);
  for (let p = 0; p < P; p++) {
    const mu = mus[p];
    const x1 = new Array<number>(T);
    const x2 = new Array<number>(T);
    // stationary initial deviation
    let dev: [number, number];
    if (Lg) {
      const z0: [number, number] = [randNormal(rng, 0, 1), randNormal(rng, 0, 1)];
      dev = matVec(Lg, z0);
    } else {
      // non-stationary: consume two draws (keep the stream aligned) and start at 0
      randNormal(rng, 0, 1);
      randNormal(rng, 0, 1);
      dev = [0, 0];
    }
    x1[0] = mu[0] + dev[0];
    x2[0] = mu[1] + dev[1];
    for (let t = 1; t < T; t++) {
      const z: [number, number] = [randNormal(rng, 0, 1), randNormal(rng, 0, 1)];
      const e = matVec(Lsig, z);
      const next = matVec(A, dev);
      dev = [next[0] + e[0], next[1] + e[1]];
      x1[t] = mu[0] + dev[0];
      x2[t] = mu[1] + dev[1];
    }
    series[p] = { id: String(p + 1), mu, x1, x2, aHat: estimatePersonA(x1, x2) };
    forEstimate[p] = { x1, x2 };
  }

  const estimate = estimateSeries(forEstimate);

  return {
    params,
    A,
    Sigma,
    Gamma0,
    spectralRadius: radius,
    stationary,
    series,
    estimate,
  };
}

// ---------------------------------------------------------------------------
// Upload path: long-format (id, time, x, y) -> per-person bivariate series
// ---------------------------------------------------------------------------

export interface VarLongRow {
  id: string;
  time: number;
  x: number;
  y: number;
}

export interface IngestResult {
  /** kept per-person series (sorted by time, length >= minLen) */
  persons: PersonSeries[];
  keptCount: number;
  droppedCount: number;
  totalCount: number;
  minLen: number;
  /** estimators over the kept series (null if none kept) */
  estimate: VarEstimate | null;
}

/**
 * Turn long-format (id, time, x, y) rows into per-person bivariate series. Rows
 * are grouped by id and sorted by time within person; rows with any non-finite
 * field are dropped. Persons with fewer than `minLen` observations are dropped
 * and counted (so the UI can show a visible notice) rather than estimated on too
 * little data.
 */
export function ingestVar(
  rows: VarLongRow[],
  minLen: number = MIN_SERIES_LENGTH
): IngestResult {
  const byId = new Map<string, { time: number; x: number; y: number }[]>();
  const order: string[] = [];
  for (const r of rows) {
    if (!Number.isFinite(r.time) || !Number.isFinite(r.x) || !Number.isFinite(r.y)) continue;
    if (!byId.has(r.id)) {
      byId.set(r.id, []);
      order.push(r.id);
    }
    byId.get(r.id)!.push({ time: r.time, x: r.x, y: r.y });
  }

  const kept: PersonSeries[] = [];
  let dropped = 0;
  for (const id of order) {
    const obs = byId.get(id)!;
    obs.sort((a, b) => a.time - b.time);
    if (obs.length >= minLen) {
      const x1 = obs.map((o) => o.x);
      const x2 = obs.map((o) => o.y);
      kept.push({
        id,
        mu: [mean(x1), mean(x2)],
        x1,
        x2,
        aHat: estimatePersonA(x1, x2),
      });
    } else {
      dropped += 1;
    }
  }

  return {
    persons: kept,
    keptCount: kept.length,
    droppedCount: dropped,
    totalCount: order.length,
    minLen,
    estimate: kept.length
      ? estimateSeries(kept.map((p) => ({ x1: p.x1, x2: p.x2 })))
      : null,
  };
}
