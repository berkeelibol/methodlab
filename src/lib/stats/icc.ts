/**
 * Model layer for the "reliability & the intraclass correlation (ICC)"
 * simulation. Pure functions only: generate(params, seed) -> data,
 * estimateICC(matrix) -> results. No DOM, no charts.
 *
 * Data model: a subject x rater score matrix is generated from a two-way
 * variance-components (random-effects) model
 *
 *     x_ij = mu + s_i + r_j + e_ij ,
 *
 * with independent Gaussian components s_i ~ N(0, sigma_subject),
 * r_j ~ N(0, sigma_rater), e_ij ~ N(0, sigma_error). The three variances are
 * exposed as parameters, so the population ICC is known in closed form and the
 * estimators can be checked against it (estimate -> population as n grows).
 *
 * Estimators follow the mean-squares formulas of Shrout & Fleiss (1979) and
 * McGraw & Wong (1996) for single-measure coefficients:
 *   ICC(1)          one-way random, single measure
 *   ICC(A,1)/ICC(2,1) two-way random, absolute agreement, single measure
 *   ICC(C,1)/ICC(3,1) two-way mixed, consistency, single measure
 * They are validated against the published Shrout & Fleiss (1979) worked
 * example (6 targets x 4 judges; ICC(1)=0.17, ICC(2,1)=0.29, ICC(3,1)=0.71) in
 * tests/icc.test.ts.
 */
import { mulberry32, randNormal } from '../rng';

/** Baseline grand mean of the generated ratings (labels/scale only; does not
 * affect any ICC, which depends solely on the variance components). */
export const BASELINE_MEAN = 50;

/** Number of independent re-draws used for the sampling-variability view. */
export const N_REPLICATIONS = 240;

export interface IccParams {
  /** number of subjects (targets), the grouping units */
  subjects: number;
  /** number of raters (judges), fixed across subjects (balanced design) */
  raters: number;
  /** variance of the subject (between-target) effect, sigma_subject^2 */
  varSubject: number;
  /** variance of the rater (systematic rater bias) effect, sigma_rater^2 */
  varRater: number;
  /** residual/error variance, sigma_error^2 */
  varError: number;
}

/** The five single-measure ANOVA mean squares plus the three ICC estimates. */
export interface IccEstimate {
  /** number of subjects (rows) used */
  n: number;
  /** number of raters (columns) used */
  k: number;
  /** between-subjects (rows) mean square, BMS */
  bms: number;
  /** between-raters (columns) mean square, JMS */
  jms: number;
  /** residual mean square, EMS */
  ems: number;
  /** within-subjects mean square for the one-way model, WMS */
  wms: number;
  /** ICC(1): one-way random, single measure */
  icc1: number;
  /** ICC(A,1) = ICC(2,1): two-way random, absolute agreement, single measure */
  icc2: number;
  /** ICC(C,1) = ICC(3,1): two-way mixed, consistency, single measure */
  icc3: number;
}

export interface IccResult {
  /** the current draw: subjects x raters score matrix */
  matrix: number[][];
  /** rater labels ("R1".."Rk") for charts */
  raterLabels: string[];
  /** ICC estimates for the current draw */
  estimate: IccEstimate;
  /** ICC estimates across N_REPLICATIONS independent re-draws (same params) */
  replications: { icc1: number; icc2: number; icc3: number }[];
  /** SD of each estimator across replications (sampling variability) */
  spread: { icc1: number; icc2: number; icc3: number };
  /** mean of each estimator across replications */
  repMean: { icc1: number; icc2: number; icc3: number };
  /** population ICCs implied by the variance components */
  population: PopulationIcc;
}

export interface PopulationIcc {
  /**
   * Absolute-agreement / one-way population ICC:
   *   sigma_subject^2 / (sigma_subject^2 + sigma_rater^2 + sigma_error^2).
   * This is the estimand of BOTH ICC(1) and ICC(A,1)/ICC(2,1): rater variance
   * counts as disagreement.
   */
  agreement: number;
  /**
   * Consistency population ICC:
   *   sigma_subject^2 / (sigma_subject^2 + sigma_error^2).
   * The estimand of ICC(C,1)/ICC(3,1): systematic rater differences are
   * treated as a removable column effect, not as disagreement.
   */
  consistency: number;
}

/** Population ICCs implied by a set of variance components. */
export function populationIcc(params: IccParams): PopulationIcc {
  const { varSubject, varRater, varError } = params;
  const agreementDen = varSubject + varRater + varError;
  const consistencyDen = varSubject + varError;
  return {
    agreement: agreementDen > 0 ? varSubject / agreementDen : NaN,
    consistency: consistencyDen > 0 ? varSubject / consistencyDen : NaN,
  };
}

function meanOf(xs: number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return s / xs.length;
}

function sdOf(xs: number[]): number {
  const n = xs.length;
  if (n < 2) return NaN;
  const m = meanOf(xs);
  let ss = 0;
  for (const x of xs) ss += (x - m) * (x - m);
  return Math.sqrt(ss / (n - 1));
}

/**
 * Draw one subjects x raters score matrix from the variance-components model.
 * Stream order is fixed for reproducibility: subject effects (n), then rater
 * effects (k), then residuals row-major (n*k).
 */
export function generateMatrix(params: IccParams, seed: number): number[][] {
  const { subjects, raters, varSubject, varRater, varError } = params;
  const rng = mulberry32(seed >>> 0);
  const sdS = Math.sqrt(Math.max(0, varSubject));
  const sdR = Math.sqrt(Math.max(0, varRater));
  const sdE = Math.sqrt(Math.max(0, varError));

  const s = new Array<number>(subjects);
  for (let i = 0; i < subjects; i++) s[i] = randNormal(rng, 0, sdS);
  const r = new Array<number>(raters);
  for (let j = 0; j < raters; j++) r[j] = randNormal(rng, 0, sdR);

  const matrix: number[][] = new Array(subjects);
  for (let i = 0; i < subjects; i++) {
    const row = new Array<number>(raters);
    for (let j = 0; j < raters; j++) {
      row[j] = BASELINE_MEAN + s[i] + r[j] + randNormal(rng, 0, sdE);
    }
    matrix[i] = row;
  }
  return matrix;
}

/**
 * Estimate ICC(1), ICC(A,1)/ICC(2,1) and ICC(C,1)/ICC(3,1) from a complete
 * (balanced) subjects x raters matrix, via the Shrout & Fleiss (1979) /
 * McGraw & Wong (1996) mean-squares formulas.
 *
 * Requires n >= 2 subjects and k >= 2 raters; returns NaN estimates otherwise.
 */
export function estimateICC(matrix: number[][]): IccEstimate {
  const n = matrix.length;
  const k = n > 0 ? matrix[0].length : 0;
  const empty: IccEstimate = {
    n,
    k,
    bms: NaN,
    jms: NaN,
    ems: NaN,
    wms: NaN,
    icc1: NaN,
    icc2: NaN,
    icc3: NaN,
  };
  if (n < 2 || k < 2) return empty;

  const rowMeans = new Array<number>(n).fill(0);
  const colMeans = new Array<number>(k).fill(0);
  let grand = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < k; j++) {
      const x = matrix[i][j];
      rowMeans[i] += x;
      colMeans[j] += x;
      grand += x;
    }
  }
  for (let i = 0; i < n; i++) rowMeans[i] /= k;
  for (let j = 0; j < k; j++) colMeans[j] /= n;
  grand /= n * k;

  // Sums of squares (two-way ANOVA decomposition).
  let ssRows = 0;
  for (let i = 0; i < n; i++) ssRows += (rowMeans[i] - grand) ** 2;
  ssRows *= k;

  let ssCols = 0;
  for (let j = 0; j < k; j++) ssCols += (colMeans[j] - grand) ** 2;
  ssCols *= n;

  let ssTotal = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < k; j++) ssTotal += (matrix[i][j] - grand) ** 2;
  }
  const ssError = ssTotal - ssRows - ssCols;

  const bms = ssRows / (n - 1); // between subjects
  const jms = ssCols / (k - 1); // between raters
  const ems = ssError / ((n - 1) * (k - 1)); // residual
  const wms = (ssCols + ssError) / (n * (k - 1)); // one-way within

  const icc1 = (bms - wms) / (bms + (k - 1) * wms);
  const icc2 = (bms - ems) / (bms + (k - 1) * ems + (k / n) * (jms - ems));
  const icc3 = (bms - ems) / (bms + (k - 1) * ems);

  return { n, k, bms, jms, ems, wms, icc1, icc2, icc3 };
}

/**
 * Deterministically derive the seed of the i-th replication from a base seed,
 * so a given (params, seed) reproduces the whole sampling-variability view and
 * re-rolling (a new base seed) changes every replication.
 */
function deriveSeed(base: number, i: number): number {
  let h = (base ^ Math.imul(i + 1, 0x9e3779b9)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

export const RATER_LABEL_PREFIX = 'R';

/**
 * Full simulation result for the current (params, seed): one displayed matrix,
 * its ICC estimates, and the distribution of the three estimators across
 * N_REPLICATIONS independent re-draws (for the sampling-variability view).
 */
export function generate(params: IccParams, seed: number): IccResult {
  const matrix = generateMatrix(params, seed);
  const estimate = estimateICC(matrix);

  const replications = new Array<{ icc1: number; icc2: number; icc3: number }>(
    N_REPLICATIONS
  );
  const a1: number[] = [];
  const a2: number[] = [];
  const a3: number[] = [];
  for (let r = 0; r < N_REPLICATIONS; r++) {
    const m = generateMatrix(params, deriveSeed(seed >>> 0, r));
    const e = estimateICC(m);
    replications[r] = { icc1: e.icc1, icc2: e.icc2, icc3: e.icc3 };
    if (Number.isFinite(e.icc1)) a1.push(e.icc1);
    if (Number.isFinite(e.icc2)) a2.push(e.icc2);
    if (Number.isFinite(e.icc3)) a3.push(e.icc3);
  }

  const raterLabels = Array.from(
    { length: params.raters },
    (_, j) => `${RATER_LABEL_PREFIX}${j + 1}`
  );

  return {
    matrix,
    raterLabels,
    estimate,
    replications,
    spread: { icc1: sdOf(a1), icc2: sdOf(a2), icc3: sdOf(a3) },
    repMean: { icc1: meanOf(a1), icc2: meanOf(a2), icc3: meanOf(a3) },
    population: populationIcc(params),
  };
}

/**
 * The Shrout & Fleiss (1979) worked example: 6 targets (rows) rated by 4 judges
 * (columns). Published single-measure values: ICC(1)=0.17, ICC(2,1)=0.29,
 * ICC(3,1)=0.71. Used as the correctness anchor (tests + bundled UI dataset).
 */
export const SHROUT_FLEISS_1979: number[][] = [
  [9, 2, 5, 8],
  [6, 1, 3, 2],
  [8, 4, 6, 8],
  [7, 1, 2, 6],
  [10, 5, 6, 9],
  [6, 2, 4, 7],
];

// ---------------------------------------------------------------------------
// Upload path: long-format (id, rater, score) -> balanced subject x rater matrix
// ---------------------------------------------------------------------------

export interface LongRow {
  id: string;
  rater: string;
  score: number;
}

export interface PivotResult {
  /** complete subjects (kept) x raters matrix, raters ordered as `raterLabels` */
  matrix: number[][];
  /** distinct rater labels, in first-seen order */
  raterLabels: string[];
  /** subject ids kept (one row per id, complete across all raters) */
  keptIds: string[];
  /** number of subjects dropped for having an incomplete/duplicated rater set */
  droppedSubjects: number;
  /** total distinct subjects seen in the input */
  totalSubjects: number;
}

/**
 * Pivot long-format (id, rater, score) rows into a balanced subjects x rater
 * matrix. UNBALANCED-DATA POLICY: subjects that do not have exactly one score
 * for every observed rater are dropped, and the count of dropped subjects is
 * reported so the UI can show a visible notice (rather than silently imputing
 * or erroring). Non-finite scores make a cell missing.
 */
export function pivotLongToWide(rows: LongRow[]): PivotResult {
  const raterLabels: string[] = [];
  const raterIndex = new Map<string, number>();
  const subjectIds: string[] = [];
  // id -> (raterLabel -> score); Map preserves first-seen subject order
  const byId = new Map<string, Map<string, number>>();

  for (const row of rows) {
    if (!raterIndex.has(row.rater)) {
      raterIndex.set(row.rater, raterLabels.length);
      raterLabels.push(row.rater);
    }
    if (!byId.has(row.id)) {
      byId.set(row.id, new Map());
      subjectIds.push(row.id);
    }
    const cells = byId.get(row.id)!;
    if (Number.isFinite(row.score) && !cells.has(row.rater)) {
      cells.set(row.rater, row.score);
    } else if (Number.isFinite(row.score)) {
      // duplicate (id, rater): mark the cell as ambiguous so the subject drops
      cells.set(row.rater, NaN);
    }
  }

  const matrix: number[][] = [];
  const keptIds: string[] = [];
  for (const id of subjectIds) {
    const cells = byId.get(id)!;
    const rowVals: number[] = [];
    let complete = true;
    for (const rater of raterLabels) {
      const v = cells.get(rater);
      if (v === undefined || !Number.isFinite(v)) {
        complete = false;
        break;
      }
      rowVals.push(v);
    }
    if (complete && rowVals.length === raterLabels.length) {
      matrix.push(rowVals);
      keptIds.push(id);
    }
  }

  return {
    matrix,
    raterLabels,
    keptIds,
    droppedSubjects: subjectIds.length - keptIds.length,
    totalSubjects: subjectIds.length,
  };
}
