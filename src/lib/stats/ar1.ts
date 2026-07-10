/**
 * Model layer for the "within-person dynamics: the AR(1) daily-diary
 * simulator" module. Pure functions only: generate(params, seed) -> data,
 * estimateSeries(series) -> results. No DOM, no charts.
 *
 * Data model: for each of `persons` people we draw a first-order autoregressive
 * (AR(1)) series in mean-centered form
 *
 *     y_t = mu_p + phi * (y_{t-1} - mu_p) + eps_t ,   eps_t ~ N(0, sigma^2)
 *
 * initialised from the stationary distribution y_0 ~ N(mu_p, sigma^2/(1-phi^2))
 * so the process is stationary from t = 0. `phi` (the inertia / carry-over) is
 * shared across people; each person's mean mu_p is drawn from
 * N(GRAND_MEAN, tau^2), the "diary" flavour (between-person differences in
 * level, shared within-person dynamics).
 *
 * The lag-1 inertia is estimated per person by ordinary least squares
 * (regressing y_t on y_{t-1}); the mean of these per-person estimates is the
 * pooled estimate. In short series this OLS estimator is biased toward zero
 * (Hurwicz / Marriott-Pope bias ~ -(1 + 3*phi)/T), which the "tiny T" preset
 * makes visible against the true phi. The empirical autocorrelation function
 * (ACF) is compared with the theoretical phi^lag.
 *
 * Correctness anchors (tests/ar1.test.ts): empirical ACF(k) ~ phi^k for large
 * T; empirical stationary SD ~ sigma/sqrt(1-phi^2); mean phi-hat below true phi
 * at small T and converging at large T; determinism; phi=0 => ACF(1) ~ 0.
 */
import { mulberry32, randNormal } from '../rng';

/** Grand mean of the person means (a display offset; no ACF or phi-hat depends
 * on it, since every series is mean-centered before estimation). */
export const GRAND_MEAN = 50;

/** Minimum series length per person required by the upload path. Series shorter
 * than this are dropped (with a visible count) rather than estimated. */
export const MIN_SERIES_LENGTH = 5;

/** Largest ACF lag ever computed/plotted. */
export const MAX_ACF_LAG = 20;

export interface Ar1Params {
  /** shared lag-1 autoregressive coefficient (inertia), -0.9..0.9 */
  phi: number;
  /** time points per person (series length T) */
  timePoints: number;
  /** number of persons */
  persons: number;
  /** innovation (within-person) standard deviation, sigma */
  sigma: number;
  /** between-person standard deviation of the person means, tau */
  tau: number;
}

export interface PersonSeries {
  /** 1-based person index */
  id: number;
  /** the person's true mean mu_p */
  mu: number;
  /** the observed series, length T */
  y: number[];
  /** lag-1 OLS estimate of phi for this person (NaN if too short) */
  phiHat: number;
}

export interface SeriesEstimate {
  /** number of persons contributing */
  persons: number;
  /** per-person lag-1 OLS phi estimates (may contain NaN) */
  phiHats: number[];
  /** mean of the finite per-person phi estimates (the pooled estimate) */
  meanPhiHat: number;
  /** median of the finite per-person phi estimates */
  medianPhiHat: number;
  /** empirical ACF at lags[k], averaged across persons */
  acf: number[];
  /** the lags (1..L) the ACF is reported at */
  lags: number[];
  /** mean within-person standard deviation across persons (empirical
   * stationary SD) */
  meanSd: number;
}

export interface Ar1Result {
  params: Ar1Params;
  /** grand mean used (GRAND_MEAN) */
  trueMu: number;
  /** the drawn per-person series */
  series: PersonSeries[];
  /** estimators over the drawn series */
  estimate: SeriesEstimate;
  /** theoretical ACF phi^lag at the same lags as estimate.acf */
  theoreticalAcf: number[];
  /** theoretical stationary SD sigma/sqrt(1-phi^2) */
  stationarySd: number;
}

// ---------------------------------------------------------------------------
// Small numeric helpers (kept local so this file has no non-rng dependencies)
// ---------------------------------------------------------------------------

function mean(xs: number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return xs.length ? s / xs.length : NaN;
}

function sd(xs: number[]): number {
  const n = xs.length;
  if (n < 2) return NaN;
  const m = mean(xs);
  let ss = 0;
  for (const x of xs) ss += (x - m) * (x - m);
  return Math.sqrt(ss / (n - 1));
}

function median(xs: number[]): number {
  if (!xs.length) return NaN;
  const s = xs.slice().sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/** The theoretical stationary standard deviation of an AR(1) process,
 * sigma/sqrt(1-phi^2). Guards |phi| >= 1 (non-stationary) with NaN. */
export function stationarySd(phi: number, sigma: number): number {
  const d = 1 - phi * phi;
  return d > 0 ? sigma / Math.sqrt(d) : NaN;
}

// ---------------------------------------------------------------------------
// Estimators
// ---------------------------------------------------------------------------

/**
 * Lag-1 OLS estimate of phi for a single series: the slope of the regression of
 * y_t on y_{t-1} (t = 1..T-1). Downward-biased in short series (the failure
 * mode this module demonstrates). Returns NaN for series shorter than 3 points
 * or with no variation in the lagged predictor.
 */
export function estimatePhiOLS(y: number[]): number {
  const T = y.length;
  if (T < 3) return NaN;
  const n = T - 1; // number of (y_{t-1}, y_t) pairs
  let sx = 0;
  let sy = 0;
  for (let t = 1; t < T; t++) {
    sx += y[t - 1];
    sy += y[t];
  }
  const mx = sx / n;
  const my = sy / n;
  let sxy = 0;
  let sxx = 0;
  for (let t = 1; t < T; t++) {
    const dx = y[t - 1] - mx;
    sxy += dx * (y[t] - my);
    sxx += dx * dx;
  }
  return sxx > 0 ? sxy / sxx : NaN;
}

/**
 * Empirical autocorrelation function of a single series at lags 1..maxLag,
 * using the standard biased-denominator (divide-by-T) estimator, centered on
 * the series' own mean. For a stationary AR(1) this estimates phi^lag.
 */
export function acf(y: number[], maxLag: number): number[] {
  const T = y.length;
  const m = mean(y);
  let c0 = 0;
  for (const v of y) c0 += (v - m) * (v - m);
  c0 /= T;
  const out: number[] = [];
  for (let k = 1; k <= maxLag; k++) {
    if (k >= T || c0 <= 0) {
      out.push(NaN);
      continue;
    }
    let ck = 0;
    for (let t = k; t < T; t++) ck += (y[t] - m) * (y[t - k] - m);
    ck /= T;
    out.push(ck / c0);
  }
  return out;
}

/**
 * Estimate the per-person lag-1 OLS phi, the pooled (mean) estimate, and the
 * across-person mean ACF for a set of series. Series with fewer than 2 points
 * are skipped for the ACF/SD summaries. Works for both generated and uploaded
 * data.
 */
export function estimateSeries(series: number[][], maxLag: number): SeriesEstimate {
  const L = Math.max(1, Math.min(maxLag, MAX_ACF_LAG));
  const phiHats = series.map((y) => estimatePhiOLS(y));
  const finitePhi = phiHats.filter((p) => Number.isFinite(p));

  // Lag-wise mean ACF across persons (ignoring NaN contributions).
  const lags = Array.from({ length: L }, (_, i) => i + 1);
  const acfSum = new Array<number>(L).fill(0);
  const acfCount = new Array<number>(L).fill(0);
  const sds: number[] = [];
  for (const y of series) {
    if (y.length >= 2) {
      const s = sd(y);
      if (Number.isFinite(s)) sds.push(s);
      const a = acf(y, L);
      for (let k = 0; k < L; k++) {
        if (Number.isFinite(a[k])) {
          acfSum[k] += a[k];
          acfCount[k] += 1;
        }
      }
    }
  }
  const acfMean = acfSum.map((s, k) => (acfCount[k] > 0 ? s / acfCount[k] : NaN));

  return {
    persons: series.length,
    phiHats,
    meanPhiHat: finitePhi.length ? mean(finitePhi) : NaN,
    medianPhiHat: finitePhi.length ? median(finitePhi) : NaN,
    acf: acfMean,
    lags,
    meanSd: sds.length ? mean(sds) : NaN,
  };
}

// ---------------------------------------------------------------------------
// Generator
// ---------------------------------------------------------------------------

/**
 * Draw `persons` mean-centered AR(1) series from the shared-phi,
 * person-varying-mean model. Stream order is fixed for reproducibility: all
 * person means first (persons draws from N(GRAND_MEAN, tau^2)), then each
 * person's series in turn (a stationary initial value followed by T-1
 * innovations). A given (params, seed) therefore always reproduces the same
 * data, and re-rolling (a new seed) changes every person.
 */
export function generate(params: Ar1Params, seed: number): Ar1Result {
  const { phi, timePoints, persons, sigma, tau } = params;
  const T = Math.max(1, Math.trunc(timePoints));
  const P = Math.max(1, Math.trunc(persons));
  const rng = mulberry32(seed >>> 0);
  const sdInnov = Math.max(0, sigma);
  const sdBetween = Math.max(0, tau);
  const sd0 = stationarySd(phi, sdInnov); // stationary SD for the initial draw

  // 1) person means
  const mus = new Array<number>(P);
  for (let p = 0; p < P; p++) mus[p] = randNormal(rng, GRAND_MEAN, sdBetween);

  // 2) per-person series
  const series: PersonSeries[] = new Array(P);
  const matrix: number[][] = new Array(P);
  for (let p = 0; p < P; p++) {
    const mu = mus[p];
    const y = new Array<number>(T);
    // stationary initial value; fall back to the mean when sd0 is not finite
    y[0] = Number.isFinite(sd0) ? randNormal(rng, mu, sd0) : mu;
    for (let t = 1; t < T; t++) {
      y[t] = mu + phi * (y[t - 1] - mu) + randNormal(rng, 0, sdInnov);
    }
    matrix[p] = y;
    series[p] = { id: p + 1, mu, y, phiHat: estimatePhiOLS(y) };
  }

  const L = Math.max(1, Math.min(T - 1, MAX_ACF_LAG));
  const estimate = estimateSeries(matrix, L);
  const theoreticalAcf = estimate.lags.map((k) => Math.pow(phi, k));

  return {
    params,
    trueMu: GRAND_MEAN,
    series,
    estimate,
    theoreticalAcf,
    stationarySd: sd0,
  };
}

// ---------------------------------------------------------------------------
// Upload path: long-format (id, time, value) -> per-person series
// ---------------------------------------------------------------------------

export interface DiaryLongRow {
  id: string;
  time: number;
  value: number;
}

export interface DiaryPersonSeries {
  id: string;
  y: number[];
}

export interface IngestResult {
  /** kept per-person series (sorted by time within person, length >= minLen) */
  persons: DiaryPersonSeries[];
  /** number of persons kept */
  keptCount: number;
  /** number of persons dropped for being shorter than minLen */
  droppedCount: number;
  /** total distinct persons seen in the input */
  totalCount: number;
  /** the minimum series length applied */
  minLen: number;
  /** estimators over the kept series (null if fewer than 1 kept) */
  estimate: SeriesEstimate | null;
}

/**
 * Turn long-format (id, time, value) rows into per-person series. Rows are
 * grouped by id and sorted by time within person; non-finite values are
 * dropped. Persons with fewer than `minLen` finite observations are dropped and
 * counted (so the UI can show a visible notice) rather than silently estimated
 * on too little data.
 */
export function ingestDiary(
  rows: DiaryLongRow[],
  minLen: number = MIN_SERIES_LENGTH
): IngestResult {
  const byId = new Map<string, { time: number; value: number }[]>();
  const order: string[] = [];
  for (const r of rows) {
    if (!Number.isFinite(r.value) || !Number.isFinite(r.time)) continue;
    if (!byId.has(r.id)) {
      byId.set(r.id, []);
      order.push(r.id);
    }
    byId.get(r.id)!.push({ time: r.time, value: r.value });
  }

  const kept: DiaryPersonSeries[] = [];
  let dropped = 0;
  for (const id of order) {
    const obs = byId.get(id)!;
    obs.sort((a, b) => a.time - b.time);
    const y = obs.map((o) => o.value);
    if (y.length >= minLen) {
      kept.push({ id, y });
    } else {
      dropped += 1;
    }
  }

  const matrix = kept.map((p) => p.y);
  const maxT = matrix.reduce((mx, y) => Math.max(mx, y.length), 0);
  const L = Math.max(1, Math.min(maxT - 1, MAX_ACF_LAG));

  return {
    persons: kept,
    keptCount: kept.length,
    droppedCount: dropped,
    totalCount: order.length,
    minLen,
    estimate: kept.length ? estimateSeries(matrix, L) : null,
  };
}
