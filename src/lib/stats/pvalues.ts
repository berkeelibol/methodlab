/**
 * Model layer for the "p-values" module: the distribution of the p-value under
 * H0 and H1, and the false-positive inflation caused by optional stopping
 * (peeking at the data at several interim looks and stopping at the first
 * significant result).
 *
 * Pure, seeded functions only (no DOM, no charts). Unit-tested in
 * tests/pvalues.test.ts.
 *
 * ---------------------------------------------------------------------------
 * Statistical model (kept deliberately closed-form so the correctness anchors
 * are exact): a TWO-SIDED ONE-SAMPLE Z-TEST of H0: mean = 0 on data drawn from
 * N(delta, 1) with the standard deviation KNOWN and equal to 1 (sigma = 1). For
 * a sample of size m the test statistic is z = sqrt(m) * xbar (xbar = sample
 * mean), which is exactly N(0, 1) under H0, so the two-sided p-value
 * p = 2 * (1 - Phi(|z|)) is exactly Uniform(0, 1) under H0. Under H1 the
 * non-centrality is delta * sqrt(m).
 *
 * Optional stopping: with `looks` equally spaced interim analyses at sample
 * sizes m_k = round(n * k / looks), k = 1..looks (looks = 1 tests once at n),
 * the study rejects if ANY look has p < alpha. The recorded p-value is the
 * FIRST rejecting look's p (or the final look's p if it never rejects). Testing
 * repeatedly and stopping at the first hit inflates the false-positive rate
 * above alpha under H0 — the point of the module.
 *
 * ---------------------------------------------------------------------------
 * Normal CDF: `normalCdf(z)` uses the Hart / West rational-Chebyshev
 * approximation to the standard-normal integral (see G. West, "Better
 * approximations to cumulative normal functions", Wilmott, 2009). This is a
 * high-accuracy erf-class approximation; its maximum absolute error over the
 * whole real line is below 1e-15 (double-precision), far tighter than the
 * 1e-7 the tests require (e.g. Phi(1.96) = 0.9750021049). `erf` / `erfc` are
 * provided as thin wrappers for completeness.
 */
import { mulberry32, randNormal } from '../rng';

// ---------------------------------------------------------------------------
// Normal CDF / quantile (closed-form correctness anchors depend on these)
// ---------------------------------------------------------------------------

/**
 * Standard-normal cumulative distribution function Phi(z) = P(Z <= z).
 * Hart/West rational approximation; |error| < 1e-15 across the real line.
 */
export function normalCdf(z: number): number {
  const xabs = Math.abs(z);
  let cumnorm: number;
  if (xabs > 37) {
    cumnorm = 0;
  } else {
    const exponential = Math.exp(-(xabs * xabs) / 2);
    let build: number;
    if (xabs < 7.07106781186547) {
      build = 3.52624965998911e-2 * xabs + 0.700383064443688;
      build = build * xabs + 6.37396220353165;
      build = build * xabs + 33.912866078383;
      build = build * xabs + 112.079291497871;
      build = build * xabs + 221.213596169931;
      build = build * xabs + 220.206867912376;
      cumnorm = exponential * build;
      build = 8.83883476483184e-2 * xabs + 1.75566716318264;
      build = build * xabs + 16.064177579207;
      build = build * xabs + 86.7807322029461;
      build = build * xabs + 296.564248779674;
      build = build * xabs + 637.333633378831;
      build = build * xabs + 793.826512519948;
      build = build * xabs + 440.413735824752;
      cumnorm = cumnorm / build;
    } else {
      build = xabs + 0.65;
      build = xabs + 4 / build;
      build = xabs + 3 / build;
      build = xabs + 2 / build;
      build = xabs + 1 / build;
      cumnorm = exponential / build / 2.506628274631;
    }
  }
  return z > 0 ? 1 - cumnorm : cumnorm;
}

/** Error function erf(x), derived from the normal CDF. */
export function erf(x: number): number {
  return 2 * normalCdf(x * Math.SQRT2) - 1;
}

/** Complementary error function erfc(x) = 1 - erf(x). */
export function erfc(x: number): number {
  return 1 - erf(x);
}

/**
 * Inverse standard-normal CDF (probit) via Acklam's rational approximation
 * refined with one Halley step against `normalCdf`, giving full double
 * precision. Used for the critical value z_{1-alpha/2}.
 */
export function normalQuantile(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const a = [
    -3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
    1.38357751867269e2, -3.066479806614716e1, 2.506628277459239,
  ];
  const b = [
    -5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
    6.680131188771972e1, -1.328068155288572e1,
  ];
  const c = [
    -7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838,
    -2.549732539343734, 4.374664141464968, 2.938163982698783,
  ];
  const d = [
    7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996,
    3.754408661907416,
  ];
  const plow = 0.02425;
  const phigh = 1 - plow;
  let x: number;
  if (p < plow) {
    const q = Math.sqrt(-2 * Math.log(p));
    x =
      (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p <= phigh) {
    const q = p - 0.5;
    const r = q * q;
    x =
      ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) /
      (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  } else {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    x =
      -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  // one Halley refinement step
  const e = normalCdf(x) - p;
  const u = e * Math.sqrt(2 * Math.PI) * Math.exp((x * x) / 2);
  x = x - u / (1 + (x * u) / 2);
  return x;
}

/** Two-sided one-sample z-test p-value for a z statistic. */
export function twoSidedP(z: number): number {
  return 2 * normalCdf(-Math.abs(z));
}

// ---------------------------------------------------------------------------
// Closed-form power (no-peek, two-sided one-sample z-test)
// ---------------------------------------------------------------------------

/**
 * Theoretical power of the single-look two-sided z-test at effect `delta`,
 * sample size `n`, level `alpha` (sigma = 1 known):
 *
 *   power = Phi(delta*sqrt(n) - z_{1-alpha/2}) + Phi(-delta*sqrt(n) - z_{1-alpha/2})
 *
 * At delta = 0 this returns exactly alpha.
 */
export function power(delta: number, n: number, alpha: number): number {
  const zc = normalQuantile(1 - alpha / 2);
  const nc = delta * Math.sqrt(n);
  return normalCdf(nc - zc) + normalCdf(-nc - zc);
}

// ---------------------------------------------------------------------------
// Study simulation
// ---------------------------------------------------------------------------

export interface PvalParams {
  /** true effect size delta (0 = null); data ~ N(delta, 1) */
  delta: number;
  /** sample size per study (final look) */
  n: number;
  /** number of simulated studies */
  studies: number;
  /** significance level alpha */
  alpha: number;
  /** number of equally spaced interim looks (1 = a single test at n) */
  looks: number;
}

export interface PvalResult {
  params: PvalParams;
  /** recorded p per study (first-rejecting look's p, else final look's p) */
  pValues: number[];
  /** whether each study rejected at any look */
  rejections: boolean[];
  /** fraction of studies that rejected (observed rejection rate) */
  rejectionRate: number;
  /** number of studies */
  studies: number;
}

/** Interim sample sizes m_k = round(n*k/looks), clamped to [1, n], k=1..looks. */
export function lookSizes(n: number, looks: number): number[] {
  const N = Math.max(2, Math.trunc(n));
  const L = Math.max(1, Math.min(10, Math.trunc(looks)));
  const out: number[] = [];
  for (let k = 1; k <= L; k++) {
    const m = Math.min(N, Math.max(1, Math.round((N * k) / L)));
    out.push(m);
  }
  out[out.length - 1] = N; // final look is always the full sample
  return out;
}

/**
 * Simulate `studies` two-sided one-sample z-tests under the model, with
 * optional stopping at `looks` interim analyses. Deterministic in `seed`:
 * studies are drawn in order, each consuming exactly `n` N(delta, 1) draws.
 */
export function simulateStudies(params: PvalParams, seed: number): PvalResult {
  const { delta, alpha } = params;
  const N = Math.max(2, Math.trunc(params.n));
  const S = Math.max(1, Math.trunc(params.studies));
  const sizes = lookSizes(N, params.looks);
  const rng = mulberry32(seed >>> 0);

  const pValues = new Array<number>(S);
  const rejections = new Array<boolean>(S);
  let nReject = 0;

  for (let s = 0; s < S; s++) {
    // draw the full stream of N observations, tracking the running sum so each
    // look reuses the same accumulating data (a genuine sequential design)
    const obs = new Array<number>(N);
    for (let i = 0; i < N; i++) obs[i] = randNormal(rng, delta, 1);

    let recordedP = NaN;
    let rejected = false;
    let li = 0; // index into sizes
    let runSum = 0;
    for (let i = 1; i <= N; i++) {
      runSum += obs[i - 1];
      if (i === sizes[li]) {
        const m = i;
        const z = Math.sqrt(m) * (runSum / m);
        const p = twoSidedP(z);
        if (!rejected && p < alpha) {
          rejected = true;
          recordedP = p; // first rejecting look
        }
        if (li === sizes.length - 1 && !rejected) {
          recordedP = p; // final look, never rejected
        }
        li += 1;
        if (li >= sizes.length) break;
      }
    }
    // guard: if final look size collided so the loop ended without setting p
    if (Number.isNaN(recordedP)) {
      const z = Math.sqrt(N) * (runSum / N);
      recordedP = twoSidedP(z);
      if (recordedP < alpha) rejected = true;
    }

    pValues[s] = recordedP;
    rejections[s] = rejected;
    if (rejected) nReject += 1;
  }

  return {
    params,
    pValues,
    rejections,
    rejectionRate: nReject / S,
    studies: S,
  };
}

export interface InflationPoint {
  looks: number;
  rejectionRate: number;
}

/**
 * The false-positive inflation curve: rejection rate UNDER THE NULL (delta = 0)
 * as the number of interim looks grows from 1 to `maxLooks`, holding n, alpha
 * and the study count fixed. Each looks value uses an independent, seed-derived
 * stream so the curve is deterministic and the points are not identical draws.
 */
export function inflationCurve(
  params: PvalParams,
  seed: number,
  maxLooks = 10
): InflationPoint[] {
  const out: InflationPoint[] = [];
  for (let L = 1; L <= maxLooks; L++) {
    const r = simulateStudies(
      { ...params, delta: 0, looks: L },
      (Math.imul(seed >>> 0, 2654435761) ^ (L * 0x9e3779b1)) >>> 0
    );
    out.push({ looks: L, rejectionRate: r.rejectionRate });
  }
  return out;
}

// ---------------------------------------------------------------------------
// Upload path: a column of user p-values
// ---------------------------------------------------------------------------

export interface PvalUploadResult {
  /** the valid p-values kept (0 < p <= 1) */
  pValues: number[];
  keptCount: number;
  /** rows dropped for being non-finite or outside (0, 1] */
  droppedCount: number;
  totalCount: number;
  /** count and share of kept p-values below 0.05 */
  belowAlpha: number;
  shareBelowAlpha: number;
  /** the alpha used for the share summary */
  alpha: number;
}

/**
 * Validate an uploaded column of p-values: keep finite values with 0 < p <= 1,
 * drop the rest (counted for a visible notice), and summarise the share below
 * `alpha` (default 0.05).
 */
export function ingestPValues(raw: number[], alpha = 0.05): PvalUploadResult {
  const kept: number[] = [];
  let dropped = 0;
  for (const v of raw) {
    if (Number.isFinite(v) && v > 0 && v <= 1) kept.push(v);
    else dropped += 1;
  }
  let below = 0;
  for (const p of kept) if (p < alpha) below += 1;
  return {
    pValues: kept,
    keptCount: kept.length,
    droppedCount: dropped,
    totalCount: raw.length,
    belowAlpha: below,
    shareBelowAlpha: kept.length ? below / kept.length : NaN,
    alpha,
  };
}

/**
 * Bin p-values in [0, 1] into `bins` equal-width bins (default 20 => width
 * 0.05). Returns per-bin counts; a value of exactly 1 falls in the last bin.
 */
export function histogramCounts(pValues: number[], bins = 20): number[] {
  const counts = new Array<number>(bins).fill(0);
  for (const p of pValues) {
    if (!(p >= 0 && p <= 1)) continue;
    let b = Math.floor(p * bins);
    if (b >= bins) b = bins - 1;
    if (b < 0) b = 0;
    counts[b] += 1;
  }
  return counts;
}
