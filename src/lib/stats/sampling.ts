/**
 * Model layer for the "sampling distributions & standard error" simulation.
 * Pure functions only: generate(params, seed) -> data. No DOM, no charts.
 *
 * Every population has a known (closed-form) mean and standard deviation, which
 * lets the view compare the empirical standard error of the sample means against
 * the theoretical sigma / sqrt(n). The custom population (uploaded data) is
 * treated as a finite population that is resampled WITH REPLACEMENT, so its
 * sigma is the population sd (divide by N, not N - 1).
 */
import { mulberry32, randNormal, type Rng } from '../rng';

export type Population = 'normal' | 'uniform' | 'skewed' | 'likert' | 'custom';

/**
 * Category probabilities of the 5-point Likert population, for values 1..5.
 * Symmetric, so the closed-form mean is 3. Kept here so tests can recompute the
 * mean/variance independently and compare against POPULATION_MEAN/SD.
 */
export const LIKERT_PROBS = [0.1, 0.2, 0.4, 0.2, 0.1] as const;

/** Number of population draws used to render the population chart. */
export const POP_DRAW = 4000;

export interface SamplingParams {
  population: Population;
  /** sample size drawn per replication */
  n: number;
  /** number of replications (each yields one sample mean) */
  samples: number;
  /** population values for the 'custom' (uploaded) case; resampled with replacement */
  customValues?: number[];
}

export interface SamplingResult {
  /** one mean per replication */
  sampleMeans: number[];
  /** the raw n observations of the first replication (for the sample chart) */
  currentSample: number[];
  /** mean of currentSample */
  currentSampleMean: number;
  /** draws representing the population (for the population chart) */
  populationDraws: number[];
  /** known population mean */
  popMean: number;
  /** known population standard deviation */
  popSd: number;
  /** theoretical standard error: popSd / sqrt(n) */
  seTheoretical: number;
  /** empirical standard error: sd (n-1) of the sample means */
  seEmpirical: number;
  /**
   * Empirical coverage of the nominal-95% intervals xbar +/- 1.96 * s / sqrt(n),
   * i.e. the fraction of replications whose interval contains the true popMean.
   * Under normality this approaches 0.95; at small n on a skewed population it
   * falls short, which is the coverage-instability demonstration.
   */
  coverage95: number;
}

/** Closed-form population mean for each built-in population. */
export const POPULATION_MEAN: Record<Exclude<Population, 'custom'>, number> = {
  normal: 0,
  uniform: 0.5,
  skewed: 1, // Exp(rate = 1) -> mean = 1
  likert: 3, // sum k * p_k for the symmetric probs above
};

/** Closed-form population standard deviation for each built-in population. */
export const POPULATION_SD: Record<Exclude<Population, 'custom'>, number> = {
  normal: 1, // N(0, 1)
  uniform: Math.sqrt(1 / 12), // U(0, 1) -> sd = 1/sqrt(12)
  skewed: 1, // Exp(rate = 1) -> sd = 1
  likert: Math.sqrt(1.2), // Var = E[X^2] - 3^2 = 10.2 - 9 = 1.2
};

const Z95 = 1.959963984540054; // qnorm(0.975)

/** Population variance (divide by N) of a raw array. */
function popVariance(xs: number[], m: number): number {
  let ss = 0;
  for (const x of xs) ss += (x - m) * (x - m);
  return ss / xs.length;
}

/** Sample variance (divide by n-1) of a raw array with known mean. */
function sampleVariance(xs: number[], m: number): number {
  const n = xs.length;
  if (n < 2) return NaN;
  let ss = 0;
  for (const x of xs) ss += (x - m) * (x - m);
  return ss / (n - 1);
}

function meanOf(xs: number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

/** Exponential(rate = 1) via inverse transform. u in (0, 1] -> -ln(u). */
function drawExp(rng: Rng): number {
  let u = rng();
  while (u <= 0) u = rng(); // avoid log(0)
  return -Math.log(u);
}

/** One draw from the 5-point Likert population (values 1..5). */
function drawLikert(rng: Rng): number {
  const u = rng();
  let cum = 0;
  for (let k = 0; k < LIKERT_PROBS.length; k++) {
    cum += LIKERT_PROBS[k];
    if (u < cum) return k + 1;
  }
  return LIKERT_PROBS.length;
}

/** Draw a single value from the chosen population using a seeded stream. */
function drawOne(rng: Rng, population: Population, custom?: number[]): number {
  switch (population) {
    case 'normal':
      return randNormal(rng, 0, 1);
    case 'uniform':
      return rng();
    case 'skewed':
      return drawExp(rng);
    case 'likert':
      return drawLikert(rng);
    case 'custom': {
      const pool = custom!;
      return pool[Math.floor(rng() * pool.length)]; // with replacement
    }
  }
}

/** Population mean and sd used for the theoretical SE, per population. */
export function populationMoments(
  population: Population,
  custom?: number[]
): { mean: number; sd: number } {
  if (population === 'custom') {
    const xs = custom ?? [];
    if (xs.length === 0) return { mean: NaN, sd: NaN };
    const m = meanOf(xs);
    return { mean: m, sd: Math.sqrt(popVariance(xs, m)) };
  }
  return { mean: POPULATION_MEAN[population], sd: POPULATION_SD[population] };
}

export interface PopulationInfo {
  discrete: boolean;
  /** true probability density for continuous populations */
  density?: (x: number) => number;
  /** point-mass function for discrete populations */
  pmf?: { value: number; prob: number }[];
  /** x-range to plot the population over */
  range: [number, number];
}

const SQRT_2PI = Math.sqrt(2 * Math.PI);
/** Normal probability density. */
export function normalPdf(x: number, mu: number, sigma: number): number {
  const z = (x - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (sigma * SQRT_2PI);
}

/** True generating model for the "reveal" overlay. */
export function populationInfo(population: Population, custom?: number[]): PopulationInfo {
  switch (population) {
    case 'normal':
      return { discrete: false, density: (x) => normalPdf(x, 0, 1), range: [-4, 4] };
    case 'uniform':
      return { discrete: false, density: (x) => (x >= 0 && x <= 1 ? 1 : 0), range: [-0.1, 1.1] };
    case 'skewed':
      return { discrete: false, density: (x) => (x >= 0 ? Math.exp(-x) : 0), range: [0, 6] };
    case 'likert':
      return {
        discrete: true,
        pmf: LIKERT_PROBS.map((p, i) => ({ value: i + 1, prob: p })),
        range: [0.5, 5.5],
      };
    case 'custom': {
      const xs = custom ?? [];
      if (xs.length === 0) return { discrete: false, range: [0, 1] };
      let lo = Infinity;
      let hi = -Infinity;
      for (const x of xs) {
        if (x < lo) lo = x;
        if (x > hi) hi = x;
      }
      if (lo === hi) return { discrete: false, range: [lo - 1, hi + 1] };
      const pad = (hi - lo) * 0.05;
      return { discrete: false, range: [lo - pad, hi + pad] };
    }
  }
}

/**
 * Generate `samples` sample means, each from a fresh draw of `n` observations,
 * using a single seeded stream so the same (params, seed) is reproducible.
 *
 * Stream order (fixed for reproducibility):
 *   1. POP_DRAW draws for the population chart (skipped for 'custom' — the
 *      uploaded values ARE the population and are shown directly).
 *   2. For each replication: n draws -> one sample mean (+ sample sd for the
 *      coverage interval). The first replication's raw values are kept as the
 *      "current sample".
 */
export function generate(params: SamplingParams, seed: number): SamplingResult {
  const rng = mulberry32(seed);
  const { population, n, samples, customValues } = params;

  const { mean: popMean, sd: popSd } = populationMoments(population, customValues);

  // 1. population draws for the population chart
  let populationDraws: number[];
  if (population === 'custom') {
    populationDraws = (customValues ?? []).slice();
  } else {
    populationDraws = new Array(POP_DRAW);
    for (let i = 0; i < POP_DRAW; i++) populationDraws[i] = drawOne(rng, population, customValues);
  }

  // 2. replications
  const sampleMeans = new Array<number>(samples);
  let currentSample: number[] = [];
  let coveredCount = 0;

  for (let s = 0; s < samples; s++) {
    const draws = new Array<number>(n);
    for (let i = 0; i < n; i++) draws[i] = drawOne(rng, population, customValues);
    const m = meanOf(draws);
    sampleMeans[s] = m;
    if (s === 0) currentSample = draws;

    // nominal-95% CI coverage of the true mean
    if (n >= 2) {
      const s2 = sampleVariance(draws, m);
      const halfWidth = Z95 * Math.sqrt(s2) / Math.sqrt(n);
      if (popMean >= m - halfWidth && popMean <= m + halfWidth) coveredCount++;
    }
  }

  const seTheoretical = popSd / Math.sqrt(n);
  const seEmpirical = Math.sqrt(sampleVariance(sampleMeans, meanOf(sampleMeans)));
  const coverage95 = n >= 2 ? coveredCount / samples : NaN;

  return {
    sampleMeans,
    currentSample,
    currentSampleMean: currentSample.length ? meanOf(currentSample) : NaN,
    populationDraws,
    popMean,
    popSd,
    seTheoretical,
    seEmpirical,
    coverage95,
  };
}
