/**
 * Model layer for the "Central limit theorem: rate of convergence to
 * normality" simulation. Pure functions only: generate(params, seed) -> data.
 * No DOM, no charts.
 *
 * Distinct focus vs sampling.ts / the sampling-distributions module: that
 * module shows the standard error of the mean and CLT-not-kicked-in coverage.
 * This module quantifies the RATE at which the sampling distribution of the
 * (standardized) mean approaches normality, via its empirical skewness and
 * excess kurtosis as closed-form functions of n:
 *
 *   gamma1(xbar) = gamma1(population) / sqrt(n)
 *   gamma2(xbar) = gamma2(population) / n
 *
 * These are EXACT finite-n cumulant identities for sums of iid variables (not
 * merely asymptotic): the k-th cumulant of a sum of n iid variables is
 * n * kappa_k(X), so skewness(sum) = kappa3(sum)/kappa2(sum)^1.5
 * = n*kappa3(X) / (n*sigma^2)^1.5 = gamma1(X)/sqrt(n), and
 * excess-kurtosis(sum) = kappa4(sum)/kappa2(sum)^2 = n*kappa4(X)/(n*sigma^2)^2
 * = gamma2(X)/n. Because skewness/excess-kurtosis are invariant to positive
 * affine rescaling, the same two formulas apply unchanged to the sample mean
 * and to its standardized form Z = (xbar - mu) / (sigma/sqrt(n)).
 *
 * Populations 'normal' | 'uniform' | 'skewed' | 'custom' are drawn by
 * REUSING src/lib/stats/sampling.ts's generate() (imported, not duplicated):
 * calling it with a given n returns one sample mean per replication, which is
 * exactly the quantity needed here (the raw sum is recovered as n * mean).
 * sampling.ts has no bimodal or heavy-tailed population, so 'bimodal' and
 * 'heavytail' are generated locally with their own seeded draw functions.
 */
import { mulberry32, randNormal, type Rng } from '../rng';
import {
  generate as samplingGenerate,
  type Population as BaseSamplingPopulation,
} from './sampling';

export type Population = 'normal' | 'uniform' | 'skewed' | 'bimodal' | 'heavytail' | 'custom';

/** Populations handled by delegating to sampling.ts's generate(). */
const DELEGATED: ReadonlySet<Population> = new Set(['normal', 'uniform', 'skewed', 'custom']);

// ---------------------------------------------------------------------------
// Bimodal population: 50/50 mixture of two well-separated unit-variance
// normals at +/- BIMODAL_SEP. Symmetric around 0, so its true skewness is
// exactly 0 (all odd central moments of a symmetric distribution vanish) —
// this population isolates the excess-kurtosis convergence story (bimodality
// makes the excess kurtosis strongly NEGATIVE, i.e. platykurtic) from the
// skewness story, which the 'skewed' population already covers.
// ---------------------------------------------------------------------------
export const BIMODAL_SEP = 3;
export const BIMODAL_COMPONENT_SD = 1;

function drawBimodal(rng: Rng): number {
  const mu = rng() < 0.5 ? -BIMODAL_SEP : BIMODAL_SEP;
  return randNormal(rng, mu, BIMODAL_COMPONENT_SD);
}

// ---------------------------------------------------------------------------
// Heavy-tailed population: Pareto Type I (xm = 1, alpha = PARETO_ALPHA), via
// inverse-CDF sampling x = xm * u^(-1/alpha), u ~ Uniform(0, 1).
// alpha = 10 is chosen deliberately: it keeps E[X^8] finite (alpha > 8), so
// the empirical excess-kurtosis ESTIMATOR itself has finite variance and
// converges at a standard rate as the replication count grows — a smaller
// alpha (e.g. 5) gives a "heavier" population but an excess-kurtosis
// estimator whose own sampling variance is effectively unbounded (needs
// E[X^8] < infinity, i.e. alpha > 8), which would make the correctness tests
// numerically unstable. alpha = 10 is still far heavier-tailed than
// Exponential(1) (skewness ~2.81 vs 2, excess kurtosis ~14.83 vs 6).
// Closed-form Pareto moments (Wikipedia, "Pareto distribution"):
//   mean = alpha*xm / (alpha - 1)
//   variance = xm^2 * alpha / ((alpha - 1)^2 * (alpha - 2))          [alpha > 2]
//   skewness = (2*(1+alpha)/(alpha-3)) * sqrt((alpha-2)/alpha)        [alpha > 3]
//   excess kurtosis = 6*(alpha^3+alpha^2-6*alpha-2) /
//                      (alpha*(alpha-3)*(alpha-4))                   [alpha > 4]
// ---------------------------------------------------------------------------
export const PARETO_ALPHA = 10;
export const PARETO_XM = 1;

function drawPareto(rng: Rng): number {
  let u = rng();
  while (u <= 0) u = rng(); // avoid u^(-1/alpha) = Infinity
  return PARETO_XM * Math.pow(u, -1 / PARETO_ALPHA);
}

/** Closed-form population mean for each built-in (non-custom) population. */
export const POPULATION_MEAN: Record<Exclude<Population, 'custom'>, number> = {
  normal: 0,
  uniform: 0.5,
  skewed: 1, // Exponential(rate = 1)
  bimodal: 0, // symmetric mixture
  heavytail: (PARETO_ALPHA * PARETO_XM) / (PARETO_ALPHA - 1),
};

/** Closed-form population standard deviation for each built-in population. */
export const POPULATION_SD: Record<Exclude<Population, 'custom'>, number> = {
  normal: 1,
  uniform: Math.sqrt(1 / 12),
  skewed: 1,
  bimodal: Math.sqrt(BIMODAL_COMPONENT_SD ** 2 + BIMODAL_SEP ** 2), // sqrt(10)
  heavytail: Math.sqrt(
    (PARETO_XM ** 2 * PARETO_ALPHA) / ((PARETO_ALPHA - 1) ** 2 * (PARETO_ALPHA - 2))
  ),
};

/**
 * Closed-form population skewness gamma1(X).
 * bimodal: exactly 0 by symmetry (mu1 = -mu2, equal weights, equal variances).
 */
export const POPULATION_SKEWNESS: Record<Exclude<Population, 'custom'>, number> = {
  normal: 0,
  uniform: 0,
  skewed: 2,
  bimodal: 0,
  heavytail:
    ((2 * (1 + PARETO_ALPHA)) / (PARETO_ALPHA - 3)) *
    Math.sqrt((PARETO_ALPHA - 2) / PARETO_ALPHA),
};

/**
 * Closed-form population excess kurtosis gamma2(X).
 * bimodal derivation: for X = +/-d + N(0, s^2) mixed 50/50 (mean 0),
 *   E[X^4] = d^4 + 6 d^2 s^2 + 3 s^4   (4th raw moment of N(mu_i, s^2) is
 *            mu_i^4 + 6 mu_i^2 s^2 + 3 s^4, averaged equally over mu_i = -d, d)
 *   Var(X) = s^2 + d^2
 *   gamma2 = E[X^4] / Var(X)^2 - 3
 * uniform: -6/5 (standard result for U(a,b), any a<b).
 */
export const POPULATION_EXCESS_KURTOSIS: Record<Exclude<Population, 'custom'>, number> = {
  normal: 0,
  uniform: -1.2,
  skewed: 6,
  bimodal:
    (BIMODAL_SEP ** 4 + 6 * BIMODAL_SEP ** 2 * BIMODAL_COMPONENT_SD ** 2 + 3 * BIMODAL_COMPONENT_SD ** 4) /
      (BIMODAL_COMPONENT_SD ** 2 + BIMODAL_SEP ** 2) ** 2 -
    3,
  heavytail:
    (6 * (PARETO_ALPHA ** 3 + PARETO_ALPHA ** 2 - 6 * PARETO_ALPHA - 2)) /
    (PARETO_ALPHA * (PARETO_ALPHA - 3) * (PARETO_ALPHA - 4)),
};

/** The fixed grid of sample sizes shown in the convergence-rate panel. */
export const CONVERGENCE_N_GRID = [2, 5, 10, 30, 100, 300] as const;

export interface CltParams {
  population: Population;
  /** sample size for the headline Z-histogram / sentence */
  n: number;
  /** number of replications at each n (both headline and convergence grid) */
  samples: number;
  /** population values for the 'custom' (uploaded) case; resampled with replacement */
  customValues?: number[];
}

export interface PopulationMoments {
  mean: number;
  sd: number;
  skewness: number;
  excessKurtosis: number;
}

export interface ConvergencePoint {
  n: number;
  skewnessZ: number;
  excessKurtosisZ: number;
  theoreticalSkewnessZ: number;
  theoreticalExcessKurtosisZ: number;
  varZEmpirical: number;
  varSumEmpirical: number;
  varSumTheoretical: number;
}

export interface CltResult {
  popMean: number;
  popSd: number;
  popSkewness: number;
  popExcessKurtosis: number;
  /** false for 'custom' (uploaded data) — no theoretical curve available */
  hasTheoretical: boolean;

  n: number;
  /** standardized means Z = (xbar - mu) / (sigma / sqrt(n)), one per replication, at n */
  z: number[];
  /** raw sums (n * xbar), one per replication, at n */
  rawSum: number[];
  meanZ: number;
  varZEmpirical: number;
  skewnessZ: number;
  excessKurtosisZ: number;
  theoreticalSkewnessZ: number;
  theoreticalExcessKurtosisZ: number;
  varSumEmpirical: number;
  varSumTheoretical: number;

  /** empirical vs theoretical skewness/kurtosis of Z across CONVERGENCE_N_GRID */
  convergence: ConvergencePoint[];
}

// ---------------------------------------------------------------------------
// internals
// ---------------------------------------------------------------------------

function meanOf(xs: readonly number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

/** Population variance (divide by N, not N-1) — used throughout since these
 * are moments of a fully-observed empirical distribution of replications. */
function popVariance(xs: readonly number[], m: number): number {
  let ss = 0;
  for (const x of xs) ss += (x - m) * (x - m);
  return ss / xs.length;
}

/** Empirical (method-of-moments) skewness: m3 / m2^1.5. */
function empiricalSkewness(xs: readonly number[]): number {
  const n = xs.length;
  const m = meanOf(xs);
  let m2 = 0;
  let m3 = 0;
  for (const x of xs) {
    const d = x - m;
    m2 += d * d;
    m3 += d * d * d;
  }
  m2 /= n;
  m3 /= n;
  return m3 / Math.pow(m2, 1.5);
}

/** Empirical (method-of-moments) excess kurtosis: m4 / m2^2 - 3. */
function empiricalExcessKurtosis(xs: readonly number[]): number {
  const n = xs.length;
  const m = meanOf(xs);
  let m2 = 0;
  let m4 = 0;
  for (const x of xs) {
    const d = x - m;
    m2 += d * d;
    m4 += d * d * d * d;
  }
  m2 /= n;
  m4 /= n;
  return m4 / (m2 * m2) - 3;
}

/**
 * Deterministic per-n seed derivation (no time source): lets the convergence
 * panel draw an INDEPENDENT replication stream at every grid n while keeping
 * the whole result fully reproducible from (params, seed). Uses the same
 * multiplicative mixing constant as rng.ts's nextSeed, without the time term.
 */
function deriveSeed(seed: number, tag: number): number {
  return (Math.imul(seed ^ tag, 2654435761) ^ (tag << 13)) >>> 0;
}

/** Population mean/sd/skewness/excess-kurtosis for the current population. */
export function populationMoments(
  population: Population,
  customValues?: number[]
): PopulationMoments {
  if (population === 'custom') {
    const xs = customValues ?? [];
    if (xs.length === 0) return { mean: NaN, sd: NaN, skewness: NaN, excessKurtosis: NaN };
    const m = meanOf(xs);
    const sd = Math.sqrt(popVariance(xs, m));
    return { mean: m, sd, skewness: empiricalSkewness(xs), excessKurtosis: empiricalExcessKurtosis(xs) };
  }
  return {
    mean: POPULATION_MEAN[population],
    sd: POPULATION_SD[population],
    skewness: POPULATION_SKEWNESS[population],
    excessKurtosis: POPULATION_EXCESS_KURTOSIS[population],
  };
}

/** `samples` sample means of size `n`, for the local (non-delegated) populations. */
function ownMeans(
  population: 'bimodal' | 'heavytail',
  n: number,
  samples: number,
  seed: number
): number[] {
  const rng = mulberry32(seed);
  const draw = population === 'bimodal' ? drawBimodal : drawPareto;
  const out = new Array<number>(samples);
  for (let s = 0; s < samples; s++) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += draw(rng);
    out[s] = sum / n;
  }
  return out;
}

/** `samples` sample means of size `n`, for the current population (any type). */
function meansForN(
  population: Population,
  n: number,
  samples: number,
  seed: number,
  customValues?: number[]
): number[] {
  if (DELEGATED.has(population)) {
    // Reuse sampling.ts's generator: n=1..N draws per replication, one mean
    // returned per replication — exactly what's needed here, and the raw sum
    // is recovered as n * mean (see pointForN).
    const r = samplingGenerate(
      {
        population: population as BaseSamplingPopulation,
        n,
        samples,
        customValues,
      },
      seed
    );
    return r.sampleMeans;
  }
  return ownMeans(population as 'bimodal' | 'heavytail', n, samples, seed);
}

interface Point {
  z: number[];
  rawSum: number[];
  meanZ: number;
  varZ: number;
  varSum: number;
  skewnessZ: number;
  excessKurtosisZ: number;
}

function pointForN(
  population: Population,
  n: number,
  samples: number,
  seed: number,
  customValues: number[] | undefined,
  moments: PopulationMoments
): Point {
  const pointSeed = deriveSeed(seed, n);
  const means = meansForN(population, n, samples, pointSeed, customValues);
  const se = moments.sd / Math.sqrt(n);
  const z = means.map((m) => (m - moments.mean) / se);
  const rawSum = means.map((m) => m * n);
  const mz = meanOf(z);
  return {
    z,
    rawSum,
    meanZ: mz,
    varZ: popVariance(z, mz),
    varSum: popVariance(rawSum, meanOf(rawSum)),
    skewnessZ: empiricalSkewness(z),
    excessKurtosisZ: empiricalExcessKurtosis(z),
  };
}

/**
 * Generate the headline (current n) standardized-mean distribution plus the
 * convergence-rate grid (empirical vs theoretical skewness/excess-kurtosis of
 * Z across CONVERGENCE_N_GRID) for a population and seed. Deterministic:
 * identical (params, seed) always yields identical output.
 */
export function generate(params: CltParams, seed: number): CltResult {
  const { population, n, samples, customValues } = params;
  const moments = populationMoments(population, customValues);
  const hasTheoretical = population !== 'custom';

  const current = pointForN(population, n, samples, seed, customValues, moments);

  const convergence: ConvergencePoint[] = CONVERGENCE_N_GRID.map((gn) => {
    const pt = pointForN(population, gn, samples, seed, customValues, moments);
    return {
      n: gn,
      skewnessZ: pt.skewnessZ,
      excessKurtosisZ: pt.excessKurtosisZ,
      theoreticalSkewnessZ: hasTheoretical ? moments.skewness / Math.sqrt(gn) : NaN,
      theoreticalExcessKurtosisZ: hasTheoretical ? moments.excessKurtosis / gn : NaN,
      varZEmpirical: pt.varZ,
      varSumEmpirical: pt.varSum,
      varSumTheoretical: gn * moments.sd * moments.sd,
    };
  });

  return {
    popMean: moments.mean,
    popSd: moments.sd,
    popSkewness: moments.skewness,
    popExcessKurtosis: moments.excessKurtosis,
    hasTheoretical,
    n,
    z: current.z,
    rawSum: current.rawSum,
    meanZ: current.meanZ,
    varZEmpirical: current.varZ,
    skewnessZ: current.skewnessZ,
    excessKurtosisZ: current.excessKurtosisZ,
    theoreticalSkewnessZ: hasTheoretical ? moments.skewness / Math.sqrt(n) : NaN,
    theoreticalExcessKurtosisZ: hasTheoretical ? moments.excessKurtosis / n : NaN,
    varSumEmpirical: current.varSum,
    varSumTheoretical: n * moments.sd * moments.sd,
    convergence,
  };
}

/**
 * `count` independent draws directly from the population (n = 1
 * "replications" — no averaging). Exposed so tests can cross-check the
 * hard-coded closed-form POPULATION_SKEWNESS / POPULATION_EXCESS_KURTOSIS
 * constants against a large simulated sample from the actual generator,
 * decoupled from the cost of computing the full CONVERGENCE_N_GRID.
 */
export function populationDraws(
  population: Population,
  count: number,
  seed: number,
  customValues?: number[]
): number[] {
  return meansForN(population, 1, count, seed, customValues);
}

// ---------------------------------------------------------------------------
// upload ("with your data") path
// ---------------------------------------------------------------------------

export interface IngestResult {
  values: number[];
  droppedCount: number;
  totalRows: number;
}

/**
 * Parse a role-keyed row set (from DataUpload, role "value") into a numeric
 * population array, dropping blank/non-finite cells with a count.
 */
export function ingestClt(rows: Record<string, string>[], role = 'value'): IngestResult {
  let dropped = 0;
  const values: number[] = [];
  for (const row of rows) {
    const raw = row[role];
    const x = Number(raw);
    if (raw === undefined || raw === null || String(raw).trim() === '' || !Number.isFinite(x)) {
      dropped++;
      continue;
    }
    values.push(x);
  }
  return { values, droppedCount: dropped, totalRows: rows.length };
}

/** Standard normal density, re-exported for chart overlays (avoids duplicating). */
export { normalPdf } from './sampling';
