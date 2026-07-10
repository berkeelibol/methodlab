/**
 * Model layer for the "Bayesian updating" module: prior x likelihood ->
 * posterior in the two textbook CONJUGATE cases, with closed-form posteriors,
 * equal-tailed credible intervals, sequential updating, and prior sensitivity.
 *
 * Pure, seeded functions only (no DOM, no charts). Unit-tested in
 * tests/bayes.test.ts.
 *
 * ---------------------------------------------------------------------------
 * Two conjugate models:
 *
 * (a) PROPORTION — Beta-Bernoulli. Prior theta ~ Beta(alpha, beta); data are n
 *     independent Bernoulli(theta) trials with k successes. The posterior is
 *     Beta(alpha + k, beta + n - k) with posterior mean (alpha+k)/(alpha+beta+n).
 *     The normalized likelihood in theta is proportional to theta^k (1-theta)^(n-k),
 *     i.e. the density of Beta(k+1, n-k+1); it is drawn as the "scaled likelihood".
 *
 * (b) MEAN — Normal-Normal with KNOWN variance sigma^2 = 1. Prior
 *     mu ~ Normal(m0, s0^2); data are n independent Normal(mu, 1) observations
 *     with mean xbar. Working in precisions (precision = 1/variance):
 *       posterior precision = 1/s0^2 + n/sigma^2
 *       posterior mean      = (m0/s0^2 + (n/sigma^2) * xbar) / posterior precision
 *       posterior variance  = 1 / posterior precision
 *     a precision-weighted average of the prior mean and the sample mean. The
 *     normalized likelihood in mu is Normal(xbar, sigma^2/n).
 *
 * Credible intervals are EQUAL-TAILED 95% intervals: the 2.5% and 97.5%
 * quantiles of the posterior (Beta quantiles for the proportion model, Normal
 * quantiles for the mean model).
 *
 * ---------------------------------------------------------------------------
 * Special functions implemented here:
 *   - logGamma via the Lanczos approximation,
 *   - the regularized incomplete beta function I_x(a,b) via the Numerical
 *     Recipes continued-fraction (betacf), used as the Beta CDF,
 *   - a Beta quantile via bisection on I_x refined by Newton steps.
 * The standard-normal CDF and quantile are IMPORTED from ../stats/pvalues
 * (not duplicated).
 */
import { mulberry32, randNormal } from '../rng';
import { normalCdf, normalQuantile } from './pvalues';

// Known standard deviation for the Normal-Normal (MEAN) model.
export const KNOWN_SIGMA = 1;

// ---------------------------------------------------------------------------
// Special functions: logGamma, Beta pdf/cdf/quantile, Normal pdf
// ---------------------------------------------------------------------------

const LANCZOS_G = 7;
const LANCZOS_C = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028,
  771.32342877765313, -176.61502916214059, 12.507343278686905,
  -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
];

/** Natural log of the gamma function via the Lanczos approximation. */
export function logGamma(x: number): number {
  if (x < 0.5) {
    // reflection formula: Gamma(x)Gamma(1-x) = pi / sin(pi x)
    return (
      Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x)
    );
  }
  x -= 1;
  let a = LANCZOS_C[0];
  const t = x + LANCZOS_G + 0.5;
  for (let i = 1; i < LANCZOS_G + 2; i++) a += LANCZOS_C[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

/** Natural log of the beta function: ln B(a,b) = lnGamma(a)+lnGamma(b)-lnGamma(a+b). */
export function logBeta(a: number, b: number): number {
  return logGamma(a) + logGamma(b) - logGamma(a + b);
}

/** Beta(a,b) probability density at x in [0,1]; 0 outside. */
export function betaPdf(x: number, a: number, b: number): number {
  if (x < 0 || x > 1) return 0;
  if (x === 0) return a < 1 ? Infinity : a === 1 ? Math.exp(-logBeta(a, b)) : 0;
  if (x === 1) return b < 1 ? Infinity : b === 1 ? Math.exp(-logBeta(a, b)) : 0;
  return Math.exp(
    (a - 1) * Math.log(x) + (b - 1) * Math.log1p(-x) - logBeta(a, b)
  );
}

/**
 * Continued-fraction expansion of the incomplete beta function (Numerical
 * Recipes, "betacf"). Converges for x < (a+1)/(a+b+2); the caller flips
 * (x,a,b) via the symmetry I_x(a,b) = 1 - I_{1-x}(b,a) otherwise.
 */
function betacf(x: number, a: number, b: number): number {
  const MAXIT = 300;
  const EPS = 3e-14;
  const FPMIN = 1e-300;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

/**
 * Regularized incomplete beta function I_x(a,b) = B(x;a,b)/B(a,b), i.e. the CDF
 * of Beta(a,b) evaluated at x. Numerical Recipes style.
 */
export function regularizedIncompleteBeta(
  x: number,
  a: number,
  b: number
): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(
    logGamma(a + b) -
      logGamma(a) -
      logGamma(b) +
      a * Math.log(x) +
      b * Math.log1p(-x)
  );
  if (x < (a + 1) / (a + b + 2)) return (bt * betacf(x, a, b)) / a;
  return 1 - (bt * betacf(1 - x, b, a)) / b;
}

/** Beta(a,b) CDF at x (alias of the regularized incomplete beta). */
export function betaCdf(x: number, a: number, b: number): number {
  return regularizedIncompleteBeta(x, a, b);
}

/**
 * Beta(a,b) quantile (inverse CDF) at probability p in [0,1]. Bisection on the
 * monotone CDF to ~1e-13, then a few guarded Newton steps using the exact
 * density. Robust across the full parameter range used by the module.
 */
export function betaQuantile(p: number, a: number, b: number): number {
  if (p <= 0) return 0;
  if (p >= 1) return 1;
  let lo = 0;
  let hi = 1;
  let x = 0.5;
  for (let i = 0; i < 200; i++) {
    x = 0.5 * (lo + hi);
    const c = betaCdf(x, a, b);
    if (c < p) lo = x;
    else hi = x;
    if (hi - lo < 1e-14) break;
  }
  x = 0.5 * (lo + hi);
  // Newton refinement (density is the derivative of the CDF).
  for (let i = 0; i < 4; i++) {
    const err = betaCdf(x, a, b) - p;
    const dens = betaPdf(x, a, b);
    if (!Number.isFinite(dens) || dens <= 0) break;
    let step = err / dens;
    // keep the step inside the current bracket
    if (x - step <= lo || x - step >= hi) break;
    x -= step;
    if (Math.abs(step) < 1e-15) break;
  }
  return x;
}

/** Standard normal density scaled to Normal(mean, sd). */
export function normalPdf(x: number, mean: number, sd: number): number {
  const z = (x - mean) / sd;
  return Math.exp(-0.5 * z * z) / (sd * Math.sqrt(2 * Math.PI));
}

/** Normal(mean, sd) quantile at probability p. */
export function normalQuantileMS(p: number, mean: number, sd: number): number {
  return mean + sd * normalQuantile(p);
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type BayesModel = 'proportion' | 'mean';

export interface BayesParams {
  model: BayesModel;
  /** Beta prior hyperparameters (proportion model) */
  alpha: number;
  beta: number;
  /** Normal prior hyperparameters (mean model): prior mean m0 and prior SD s0 */
  m0: number;
  s0: number;
  /** true success probability (proportion model) */
  trueTheta: number;
  /** true mean (mean model) */
  trueMu: number;
  /** number of observations */
  n: number;
}

export interface DensityPoint {
  x: number;
  prior: number;
  likelihood: number;
  posterior: number;
}

export interface SeqPoint {
  /** number of observations incorporated (0 = prior only) */
  step: number;
  mean: number;
  lo: number;
  hi: number;
}

export interface BayesResult {
  model: BayesModel;
  /** the observations used (0/1 for the proportion model) */
  data: number[];
  n: number;
  /** maximum-likelihood estimate (k/n or xbar); NaN if n = 0 */
  mle: number;
  priorMean: number;
  posteriorMean: number;
  /** posterior mean minus prior mean */
  shift: number;
  /** 95% equal-tailed credible interval [lo, hi] */
  ci: [number, number];
  /** grid of prior / scaled-likelihood / posterior densities */
  densities: DensityPoint[];
  /** [lo, hi] domain of the density grid */
  domain: [number, number];
  /** posterior mean and 95% CI after each successive observation (0 = prior) */
  sequence: SeqPoint[];
  /** the true generating value (trueTheta or trueMu) */
  trueValue: number;

  // proportion model
  k?: number;
  posteriorAlpha?: number;
  posteriorBeta?: number;
  // mean model
  posteriorM?: number;
  posteriorVar?: number;
  posteriorSd?: number;
  sigma?: number;
}

const GRID = 201;
const Z975 = normalQuantile(0.975); // ~1.959963985

// ---------------------------------------------------------------------------
// Posterior computation (shared by generate + upload)
// ---------------------------------------------------------------------------

/**
 * Compute the full Bayesian result for the PROPORTION (Beta-Bernoulli) model
 * from a Beta(alpha, beta) prior and 0/1 data.
 */
export function analyzeProportion(
  alpha: number,
  beta: number,
  data: number[],
  trueValue = NaN
): BayesResult {
  const n = data.length;
  let k = 0;
  for (const d of data) k += d ? 1 : 0;
  const a2 = alpha + k;
  const b2 = beta + n - k;
  const priorMean = alpha / (alpha + beta);
  const posteriorMean = a2 / (a2 + b2); // = (alpha+k)/(alpha+beta+n)
  const ci: [number, number] = [
    betaQuantile(0.025, a2, b2),
    betaQuantile(0.975, a2, b2),
  ];

  // densities on [0, 1]
  const densities: DensityPoint[] = [];
  // normalized likelihood is Beta(k+1, n-k+1)
  const la = k + 1;
  const lb = n - k + 1;
  for (let i = 0; i < GRID; i++) {
    const x = i / (GRID - 1);
    densities.push({
      x,
      prior: betaPdf(x, alpha, beta),
      likelihood: betaPdf(x, la, lb),
      posterior: betaPdf(x, a2, b2),
    });
  }

  // sequential updating: step 0 is the prior, then one observation at a time
  const sequence: SeqPoint[] = [];
  const priorSeq: SeqPoint = {
    step: 0,
    mean: priorMean,
    lo: betaQuantile(0.025, alpha, beta),
    hi: betaQuantile(0.975, alpha, beta),
  };
  sequence.push(priorSeq);
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += data[i] ? 1 : 0;
    const ai = alpha + run;
    const bi = beta + (i + 1) - run;
    sequence.push({
      step: i + 1,
      mean: ai / (ai + bi),
      lo: betaQuantile(0.025, ai, bi),
      hi: betaQuantile(0.975, ai, bi),
    });
  }

  return {
    model: 'proportion',
    data,
    n,
    k,
    mle: n > 0 ? k / n : NaN,
    priorMean,
    posteriorMean,
    shift: posteriorMean - priorMean,
    ci,
    densities,
    domain: [0, 1],
    sequence,
    trueValue,
    posteriorAlpha: a2,
    posteriorBeta: b2,
  };
}

/**
 * Compute the full Bayesian result for the MEAN (Normal-Normal, known
 * sigma = 1) model from a Normal(m0, s0^2) prior and continuous data.
 */
export function analyzeMean(
  m0: number,
  s0: number,
  data: number[],
  trueValue = NaN,
  sigma = KNOWN_SIGMA
): BayesResult {
  const n = data.length;
  let sum = 0;
  for (const d of data) sum += d;
  const xbar = n > 0 ? sum / n : NaN;

  const priorPrec = 1 / (s0 * s0);
  const dataPrec = n / (sigma * sigma);
  const postPrec = priorPrec + dataPrec;
  const postVar = 1 / postPrec;
  const postSd = Math.sqrt(postVar);
  const postMean =
    (m0 * priorPrec + (n > 0 ? xbar * dataPrec : 0)) / postPrec;

  const priorMean = m0;
  const ci: [number, number] = [
    postMean - Z975 * postSd,
    postMean + Z975 * postSd,
  ];

  // density grid spanning prior, likelihood, and posterior
  const sdLike = n > 0 ? sigma / Math.sqrt(n) : Infinity;
  const lows = [m0 - 4 * s0, postMean - 4 * postSd];
  const highs = [m0 + 4 * s0, postMean + 4 * postSd];
  if (n > 0) {
    lows.push(xbar - 4 * sdLike);
    highs.push(xbar + 4 * sdLike);
  }
  const lo = Math.min(...lows);
  const hi = Math.max(...highs);
  const densities: DensityPoint[] = [];
  for (let i = 0; i < GRID; i++) {
    const x = lo + ((hi - lo) * i) / (GRID - 1);
    densities.push({
      x,
      prior: normalPdf(x, m0, s0),
      likelihood: n > 0 ? normalPdf(x, xbar, sdLike) : 0,
      posterior: normalPdf(x, postMean, postSd),
    });
  }

  // sequential updating: step 0 is the prior
  const sequence: SeqPoint[] = [];
  sequence.push({
    step: 0,
    mean: m0,
    lo: m0 - Z975 * s0,
    hi: m0 + Z975 * s0,
  });
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += data[i];
    const dp = (i + 1) / (sigma * sigma);
    const pp = priorPrec + dp;
    const v = 1 / pp;
    const sd = Math.sqrt(v);
    const m = (m0 * priorPrec + run / (sigma * sigma)) / pp;
    sequence.push({ step: i + 1, mean: m, lo: m - Z975 * sd, hi: m + Z975 * sd });
  }

  return {
    model: 'mean',
    data,
    n,
    mle: xbar,
    priorMean,
    posteriorMean: postMean,
    shift: postMean - priorMean,
    ci,
    densities,
    domain: [lo, hi],
    sequence,
    trueValue,
    posteriorM: postMean,
    posteriorVar: postVar,
    posteriorSd: postSd,
    sigma,
  };
}

// ---------------------------------------------------------------------------
// Seeded data generation from the true model
// ---------------------------------------------------------------------------

/** Draw n Bernoulli(theta) observations (0/1) from a seeded stream. */
export function generateBernoulli(theta: number, n: number, seed: number): number[] {
  const rng = mulberry32(seed >>> 0);
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) out[i] = rng() < theta ? 1 : 0;
  return out;
}

/** Draw n Normal(mu, sigma) observations from a seeded stream. */
export function generateNormal(
  mu: number,
  n: number,
  seed: number,
  sigma = KNOWN_SIGMA
): number[] {
  const rng = mulberry32(seed >>> 0);
  const out = new Array<number>(n);
  for (let i = 0; i < n; i++) out[i] = randNormal(rng, mu, sigma);
  return out;
}

/**
 * Generate a full simulation result: seeded draws from the true model, then the
 * closed-form posterior, credible interval, densities, and sequential updates.
 * Deterministic in `seed`.
 */
export function generateBayes(params: BayesParams, seed: number): BayesResult {
  const n = Math.max(0, Math.trunc(params.n));
  if (params.model === 'mean') {
    const data = generateNormal(params.trueMu, n, seed);
    return analyzeMean(params.m0, params.s0, data, params.trueMu);
  }
  const data = generateBernoulli(params.trueTheta, n, seed);
  return analyzeProportion(params.alpha, params.beta, data, params.trueTheta);
}

// ---------------------------------------------------------------------------
// Upload path
// ---------------------------------------------------------------------------

export interface BayesUploadResult {
  /** which conjugate model was chosen from the data */
  chosenModel: BayesModel;
  /** kept (finite) values */
  values: number[];
  keptCount: number;
  /** rows dropped for being non-numeric / non-finite */
  droppedCount: number;
  totalCount: number;
  result: BayesResult;
}

/** True if every finite value in the column is exactly 0 or 1. */
export function isBinary01(values: number[]): boolean {
  if (values.length === 0) return false;
  for (const v of values) if (v !== 0 && v !== 1) return false;
  return true;
}

/**
 * Ingest an uploaded numeric column. Non-finite rows are dropped (counted). If
 * every kept value is 0/1 the PROPORTION model is used; otherwise the MEAN
 * model (Normal-Normal, known sigma = 1) is used. The prior hyperparameters are
 * supplied by the caller (the current UI controls).
 */
export function ingestBayes(
  raw: number[],
  prior: { alpha: number; beta: number; m0: number; s0: number }
): BayesUploadResult {
  const values: number[] = [];
  let dropped = 0;
  for (const v of raw) {
    if (Number.isFinite(v)) values.push(v);
    else dropped += 1;
  }
  const chosenModel: BayesModel = isBinary01(values) ? 'proportion' : 'mean';
  const result =
    chosenModel === 'proportion'
      ? analyzeProportion(prior.alpha, prior.beta, values)
      : analyzeMean(prior.m0, prior.s0, values);
  return {
    chosenModel,
    values,
    keptCount: values.length,
    droppedCount: dropped,
    totalCount: raw.length,
    result,
  };
}

/** Numerically integrate a density sampled on the result grid (trapezoid). */
export function integrateDensity(
  densities: DensityPoint[],
  key: 'prior' | 'likelihood' | 'posterior'
): number {
  let area = 0;
  for (let i = 1; i < densities.length; i++) {
    const dx = densities[i].x - densities[i - 1].x;
    area += 0.5 * dx * (densities[i][key] + densities[i - 1][key]);
  }
  return area;
}
