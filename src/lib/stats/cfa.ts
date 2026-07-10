/**
 * Model layer for the "Confirmatory factor analysis (CFA) — one-factor model"
 * module.
 *
 * Pure, seeded functions only (no DOM, no charts). Unit-tested in
 * tests/cfa.test.ts.
 *
 * ---------------------------------------------------------------------------
 * The model. A simplified one-factor CFA on the CORRELATION structure of p
 * standardized items: factor variance fixed at 1, loadings lambda_i, unique
 * variances psi_i = 1 - lambda_i^2. The model-implied correlation matrix is
 *
 *     Sigma(theta)_ii = 1
 *     Sigma(theta)_ij = theta_i * theta_j   (i != j)
 *
 * i.e. Sigma(theta) = D + theta theta^T with D = diag(1 - theta_i^2) — a
 * rank-1 update of a diagonal matrix. That structure gives a CLOSED FORM for
 * the determinant via the matrix determinant lemma:
 *
 *     det(Sigma) = det(D) * (1 + theta^T D^{-1} theta)
 *                = [prod_i (1 - theta_i^2)] * (1 + sum_i theta_i^2/(1-theta_i^2))
 *
 * `impliedLogDet` uses this closed form directly (no generic determinant
 * routine needed for Sigma(theta)). The matrix INVERSE of Sigma(theta), used
 * in the fit function's trace term, reuses `matInverse` from ggm.ts (applied
 * to the small p x p matrix Sigma(theta) built by `impliedSigma`) rather than
 * a second closed form — the prompt calls for reusing matInverse here, and at
 * p <= 10 Gauss-Jordan is effectively free.
 *
 * The determinant of the SAMPLE correlation matrix S (a general SPD matrix,
 * not rank-1 structured) is obtained via `logDetViaCholesky`, which reuses
 * `cholesky` from ggm.ts: det(S) = prod(L_ii)^2, so ln|S| = 2 * sum(ln L_ii).
 * This is the "hand-roll a determinant function" requirement, satisfied by
 * reusing the already-tested Cholesky factor rather than writing a second,
 * untested LU-based determinant.
 *
 * Fit function (maximum likelihood):
 *
 *     F_ML(theta) = ln|Sigma(theta)| + tr(S Sigma(theta)^{-1}) - ln|S| - p
 *
 * minimized over theta via a hand-rolled Nelder-Mead simplex (`nelderMead`),
 * with `RESTARTS` (see below) random/PCA-seeded restarts to avoid local
 * minima. The starting simplex for the first restart is seeded from the
 * items' first principal component (`powerIterationTopEigen`, a hand-rolled
 * power-iteration eigensolver — a well-known good starting point for
 * one-factor loadings); further restarts jitter that start or pick uniform
 * random starts, using the seeded PRNG (no Math.random).
 *
 * Fit indices: chi-square = (n-1)*F_ML at the optimum, df = p(p-1)/2 - p
 * (unique off-diagonal correlations minus free loadings), RMSEA =
 * sqrt(max(0, (chi^2/df - 1)/(n-1))). The independence/null model (all
 * correlations fixed at 0, i.e. Sigma_null = I) has a closed form too:
 * F_null = -ln|S| (ln|I| = 0, tr(S I^{-1}) = tr(S) = p exactly cancels the
 * "-p" term), so chi^2_null = -(n-1)ln|S|, df_null = p(p-1)/2. CFI and TLI
 * follow from the two chi-squares via the standard formulas (Bentler 1990 /
 * Tucker & Lewis 1973) — straightforward given the null model's closed form,
 * so both are implemented (not skipped).
 *
 * Misspecification demo: `generateCfa` can draw data from a TRUE two-factor
 * model (items split into two groups, each loading only on its own factor;
 * the two true factors correlated at FACTOR_CORR, a documented constant) and
 * always FITS the one-factor model to it. The one-factor model cannot
 * reproduce the two correlation levels (within-group vs cross-group) at once,
 * so chi-square/df and RMSEA are elevated — the module's key failure-mode
 * demonstration.
 *
 * Simplification (documented): the TRUE generating loadings are a single
 * common magnitude per item (the "loading strength" parameter) rather than
 * individually varied per item. This keeps the population correctness math
 * (and hand-checked tests) exact and simple. The FIT still estimates p
 * independent loadings via Nelder-Mead over a p-dimensional simplex — the
 * optimizer has no knowledge that the true loadings are equal, so loading
 * recovery is still a genuine test of the optimizer + fit function.
 */
import { mulberry32, randNormal } from '../rng';
import { matInverse, cholesky } from './ggm';

// ---------------------------------------------------------------------------
// Implied correlation structure (rank-1 + diagonal) and its closed-form log
// determinant.
// ---------------------------------------------------------------------------

/** Model-implied correlation matrix Sigma(theta): diag 1, off-diag theta_i*theta_j. */
export function impliedSigma(loadings: number[]): number[][] {
  const p = loadings.length;
  const Sigma: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let i = 0; i < p; i++) {
    Sigma[i][i] = 1;
    for (let j = i + 1; j < p; j++) {
      const v = loadings[i] * loadings[j];
      Sigma[i][j] = v;
      Sigma[j][i] = v;
    }
  }
  return Sigma;
}

/**
 * ln|Sigma(theta)| via the matrix determinant lemma for Sigma = D + theta theta^T,
 * D = diag(1 - theta_i^2): ln|Sigma| = sum ln(1-theta_i^2) + ln(1 + sum theta_i^2/(1-theta_i^2)).
 * Requires every |theta_i| < 1 (callers clip trial points before calling this).
 */
export function impliedLogDet(loadings: number[]): number {
  let sumLogD = 0;
  let quad = 0;
  for (const l of loadings) {
    const d = Math.max(1e-10, 1 - l * l);
    sumLogD += Math.log(d);
    quad += (l * l) / d;
  }
  return sumLogD + Math.log(1 + quad);
}

/**
 * ln|S| via the reused Cholesky factor: det(S) = prod(L_ii)^2. Returns null if
 * S is not positive-definite (Cholesky fails) — the caller's n <= p guard
 * should prevent this in practice.
 */
export function logDetViaCholesky(S: number[][]): number | null {
  const L = cholesky(S);
  if (!L) return null;
  let s = 0;
  for (let i = 0; i < L.length; i++) s += Math.log(L[i][i]);
  return 2 * s;
}

// ---------------------------------------------------------------------------
// Sample correlation matrix
// ---------------------------------------------------------------------------

/** Sample correlation matrix (covariance divisor n-1, then standardized). */
export function sampleCorrelation(data: number[][]): number[][] {
  const n = data.length;
  const p = n > 0 ? data[0].length : 0;
  const mean = new Array(p).fill(0);
  for (const row of data) for (let j = 0; j < p; j++) mean[j] += row[j];
  for (let j = 0; j < p; j++) mean[j] /= n;

  const cov: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  for (const row of data) {
    for (let i = 0; i < p; i++) {
      const di = row[i] - mean[i];
      for (let j = i; j < p; j++) cov[i][j] += di * (row[j] - mean[j]);
    }
  }
  const denom = n > 1 ? n - 1 : 1;
  for (let i = 0; i < p; i++)
    for (let j = i; j < p; j++) {
      cov[i][j] /= denom;
      cov[j][i] = cov[i][j];
    }

  const sd = Array.from({ length: p }, (_, i) => Math.sqrt(Math.max(0, cov[i][i])));
  const R: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let i = 0; i < p; i++) {
    R[i][i] = 1;
    for (let j = i + 1; j < p; j++) {
      const denomSd = sd[i] * sd[j];
      const v = denomSd > 1e-12 ? cov[i][j] / denomSd : 0;
      R[i][j] = v;
      R[j][i] = v;
    }
  }
  return R;
}

// ---------------------------------------------------------------------------
// Nelder-Mead simplex (hand-rolled, gradient-free)
// ---------------------------------------------------------------------------

export interface NelderMeadResult {
  x: number[];
  fx: number;
  iterations: number;
  /** true when the simplex shrank below tolerance before maxIter was reached. */
  converged: boolean;
}

/**
 * Standard Nelder-Mead simplex minimizer (reflect / expand / contract / shrink,
 * coefficients alpha=1, gamma=2, rho=0.5, sigma=0.5). Stops when the spread of
 * function values across the simplex falls below `tol`, or after `maxIter`
 * iterations.
 */
export function nelderMead(
  f: (x: number[]) => number,
  x0: number[],
  opts: { maxIter?: number; tol?: number; initialStep?: number } = {}
): NelderMeadResult {
  const n = x0.length;
  const maxIter = opts.maxIter ?? 200 * n;
  const tol = opts.tol ?? 1e-10;
  const step = opts.initialStep ?? 0.05;

  let simplex: number[][] = [x0.slice()];
  for (let i = 0; i < n; i++) {
    const pt = x0.slice();
    pt[i] += step;
    simplex.push(pt);
  }
  let fvals = simplex.map(f);

  const alpha = 1;
  const gamma = 2;
  const rho = 0.5;
  const sigma = 0.5;

  let iter = 0;
  let converged = false;
  for (; iter < maxIter; iter++) {
    const order = fvals.map((_, i) => i).sort((a, b) => fvals[a] - fvals[b]);
    simplex = order.map((i) => simplex[i]);
    fvals = order.map((i) => fvals[i]);

    if (Math.abs(fvals[n] - fvals[0]) < tol) {
      converged = true;
      break;
    }

    const centroid = new Array(n).fill(0);
    for (let i = 0; i < n; i++) for (let d = 0; d < n; d++) centroid[d] += simplex[i][d] / n;

    const worst = simplex[n];
    const reflected = centroid.map((c, d) => c + alpha * (c - worst[d]));
    const fr = f(reflected);

    if (fr < fvals[0]) {
      const expanded = centroid.map((c, d) => c + gamma * (reflected[d] - c));
      const fe = f(expanded);
      if (fe < fr) {
        simplex[n] = expanded;
        fvals[n] = fe;
      } else {
        simplex[n] = reflected;
        fvals[n] = fr;
      }
    } else if (fr < fvals[n - 1]) {
      simplex[n] = reflected;
      fvals[n] = fr;
    } else {
      const contracted = centroid.map((c, d) => c + rho * (worst[d] - c));
      const fc = f(contracted);
      if (fc < fvals[n]) {
        simplex[n] = contracted;
        fvals[n] = fc;
      } else {
        for (let i = 1; i <= n; i++) {
          simplex[i] = simplex[0].map((b, d) => b + sigma * (simplex[i][d] - b));
          fvals[i] = f(simplex[i]);
        }
      }
    }
  }

  const order = fvals.map((_, i) => i).sort((a, b) => fvals[a] - fvals[b]);
  return { x: simplex[order[0]], fx: fvals[order[0]], iterations: iter, converged };
}

// ---------------------------------------------------------------------------
// F_ML objective, with a soft boundary penalty keeping loadings in (LO, HI)
// so 1 - theta_i^2 stays comfortably positive (Sigma(theta) stays SPD).
// ---------------------------------------------------------------------------

const LO = 0.02;
const HI = 0.98;
const PENALTY_SCALE = 50;

function clipWithPenalty(theta: number[]): { clipped: number[]; penalty: number } {
  let penalty = 0;
  const clipped = theta.map((t) => {
    if (t < LO) {
      penalty += (LO - t) * PENALTY_SCALE;
      return LO;
    }
    if (t > HI) {
      penalty += (t - HI) * PENALTY_SCALE;
      return HI;
    }
    return t;
  });
  return { clipped, penalty };
}

/** F_ML(theta) for trial loadings theta, given the sample correlation S and ln|S|. */
export function fmlAt(theta: number[], S: number[][], logDetS: number): number {
  const { clipped, penalty } = clipWithPenalty(theta);
  const Sigma = impliedSigma(clipped);
  const logDetSigma = impliedLogDet(clipped);
  const SigmaInv = matInverse(Sigma);
  const p = S.length;
  if (!SigmaInv) return 1e8 + penalty;
  let trace = 0;
  for (let i = 0; i < p; i++)
    for (let k = 0; k < p; k++) trace += S[i][k] * SigmaInv[k][i];
  return logDetSigma + trace - logDetS - p + penalty;
}

/**
 * Power iteration for the dominant eigenvector/eigenvalue of a symmetric
 * matrix — a hand-rolled PCA (first principal component), used to seed the
 * Nelder-Mead starting simplex with a well-known good starting point for
 * one-factor loadings.
 */
export function powerIterationTopEigen(
  S: number[][],
  iters = 200
): { vector: number[]; value: number } {
  const p = S.length;
  let v = new Array(p).fill(1 / Math.sqrt(p));
  let lambda = 0;
  for (let t = 0; t < iters; t++) {
    const w = new Array(p).fill(0);
    for (let i = 0; i < p; i++) {
      let s = 0;
      for (let j = 0; j < p; j++) s += S[i][j] * v[j];
      w[i] = s;
    }
    const norm = Math.sqrt(w.reduce((a, b) => a + b * b, 0)) || 1;
    v = w.map((x) => x / norm);
    lambda = norm;
  }
  return { vector: v, value: lambda };
}

/** PCA-first-eigenvector-derived starting loadings for the Nelder-Mead simplex. */
function pcaStart(S: number[][]): number[] {
  const { vector, value } = powerIterationTopEigen(S);
  const scale = Math.sqrt(Math.max(value, 0));
  let start = vector.map((v) => v * scale);
  const meanSign = start.reduce((a, b) => a + b, 0);
  if (meanSign < 0) start = start.map((v) => -v);
  return start.map((v) => Math.min(0.9, Math.max(0.1, v)));
}

/** Number of independent Nelder-Mead restarts run per fit (1 PCA start + jittered/random starts). */
export const RESTARTS = 8;

export interface FitResult {
  /** p fitted loadings (theta*) */
  loadings: number[];
  fml: number;
  chiSq: number;
  df: number;
  rmsea: number;
  chiSqNull: number;
  dfNull: number;
  cfi: number;
  tli: number;
  /** true when the winning restart's simplex converged (spread < tol) before maxIter */
  converged: boolean;
  restarts: number;
  iterations: number;
}

/**
 * Fit the one-factor CFA model to a sample correlation matrix S (n
 * observations) by minimizing F_ML over p loadings via Nelder-Mead with
 * RESTARTS restarts (1 from the PCA-derived start, 3 from jittered PCA
 * starts, the remainder from uniform-random starts drawn from the seeded
 * PRNG). Returns the best (lowest F_ML) restart's result plus the derived fit
 * indices (chi-square, df, RMSEA, CFI, TLI against the closed-form
 * independence/null model).
 */
export function fitOneFactor(S: number[][], n: number, seed = 12345): FitResult {
  const p = S.length;
  const df = (p * (p - 1)) / 2 - p;
  const logDetS = logDetViaCholesky(S);
  if (logDetS === null) {
    throw new Error('fitOneFactor requires a positive-definite sample correlation matrix (n > p)');
  }
  const objective = (theta: number[]) => fmlAt(theta, S, logDetS);

  const pcaStartPoint = pcaStart(S);
  const rng = mulberry32(seed >>> 0);

  const starts: number[][] = [pcaStartPoint];
  for (let r = 1; r < RESTARTS; r++) {
    if (r < 4) {
      starts.push(
        pcaStartPoint.map((v) => Math.min(0.9, Math.max(0.1, v + (rng() - 0.5) * 0.3)))
      );
    } else {
      starts.push(pcaStartPoint.map(() => 0.2 + rng() * 0.6));
    }
  }

  let best: NelderMeadResult | null = null;
  for (const s0 of starts) {
    const res = nelderMead(objective, s0, { maxIter: 400 * p, tol: 1e-12, initialStep: 0.08 });
    if (!best || res.fx < best.fx) best = res;
  }

  const loadings = best!.x.map((v) => Math.min(HI, Math.max(LO, v)));
  const fml = impliedLogDet(loadings) + traceTerm(S, loadings) - logDetS - p;
  const chiSq = Math.max(0, (n - 1) * fml);
  const rmsea = Math.sqrt(Math.max(0, (chiSq / df - 1) / (n - 1)));

  const chiSqNull = Math.max(0, -(n - 1) * logDetS);
  const dfNull = (p * (p - 1)) / 2;
  const cfi = 1 - Math.max(chiSq - df, 0) / Math.max(chiSqNull - dfNull, 1e-9);
  const nullRatio = chiSqNull / dfNull;
  const tli = Math.abs(nullRatio - 1) > 1e-9 ? (nullRatio - chiSq / df) / (nullRatio - 1) : NaN;

  return {
    loadings,
    fml,
    chiSq,
    df,
    rmsea,
    chiSqNull,
    dfNull,
    cfi,
    tli,
    converged: best!.converged,
    restarts: RESTARTS,
    iterations: best!.iterations,
  };
}

function traceTerm(S: number[][], loadings: number[]): number {
  const Sigma = impliedSigma(loadings);
  const SigmaInv = matInverse(Sigma)!;
  const p = S.length;
  let trace = 0;
  for (let i = 0; i < p; i++) for (let k = 0; k < p; k++) trace += S[i][k] * SigmaInv[k][i];
  return trace;
}

// ---------------------------------------------------------------------------
// Ground-truth generation
// ---------------------------------------------------------------------------

export type TrueStructure = 'one-factor' | 'two-factor';

/**
 * Correlation between the two TRUE factors in the two-factor-truth
 * (misspecification) preset — a fixed, documented constant. 0.3 (moderate
 * positive) was chosen over 0 (which would make the failure mode almost too
 * easy to see: any nonzero cross-group correlation already breaks the
 * one-factor structure) and over a value near 1 (which would make the
 * two-factor truth nearly indistinguishable from a single factor). 0.3
 * mirrors a realistic "correlated but distinct constructs" scenario.
 */
export const FACTOR_CORR = 0.3;

export function trueLoadingsFor(
  structure: TrueStructure,
  p: number,
  strength: number
): { loadings: number[]; group: number[] } {
  const loadings = new Array(p).fill(strength);
  if (structure === 'one-factor') {
    return { loadings, group: new Array(p).fill(1) };
  }
  const k = Math.ceil(p / 2);
  const group = Array.from({ length: p }, (_, i) => (i < k ? 1 : 2));
  return { loadings, group };
}

export interface CfaParams {
  /** number of items p (5..10) */
  items: number;
  /** common true loading magnitude */
  loadingStrength: number;
  /** number of observations */
  n: number;
  /** generating structure: correctly-specified one-factor, or two-factor truth (misspecification demo) */
  structure: TrueStructure;
}

export interface CfaResult {
  items: number;
  n: number;
  structure: TrueStructure;
  loadingStrength: number;
  /** true loadings (each item's loading on its OWN true factor) */
  trueLoadings: number[];
  /** which true factor each item belongs to (all 1 for one-factor truth) */
  trueGroup: number[];
  /** correlation between the two true factors (0 for one-factor truth) */
  factorCorr: number;
  /** current sample (n x p) */
  data: number[][];
  /** sample correlation matrix S */
  sampleCorr: number[][];
  /** ln|S| (null when singular) */
  logDetS: number | null;
  /** fit result (null when the sample correlation matrix is singular, n <= p) */
  fit: FitResult | null;
  /** S - Sigma(theta*) elementwise (null when singular) */
  residual: number[][] | null;
  /** true when n <= p (the fit cannot be computed) */
  singular: boolean;
}

/**
 * Generate a full simulation result: draw n observations from the requested
 * true structure, compute the sample correlation matrix, and (when n > p) fit
 * the one-factor model and its residuals. Deterministic in `seed`.
 */
export function generateCfa(params: CfaParams, seed: number): CfaResult {
  const p = Math.max(3, Math.trunc(params.items));
  const n = Math.max(1, Math.trunc(params.n));
  const strength = params.loadingStrength;
  const { loadings: trueLoadings, group } = trueLoadingsFor(params.structure, p, strength);

  const rng = mulberry32(seed >>> 0);
  const data: number[][] = new Array(n);

  if (params.structure === 'one-factor') {
    for (let t = 0; t < n; t++) {
      const f = randNormal(rng, 0, 1);
      const row = new Array(p);
      for (let i = 0; i < p; i++) {
        const l = trueLoadings[i];
        row[i] = l * f + Math.sqrt(Math.max(0, 1 - l * l)) * randNormal(rng, 0, 1);
      }
      data[t] = row;
    }
  } else {
    // Two correlated true factors via the reused Cholesky factor of their 2x2
    // correlation matrix.
    const Lf = cholesky([
      [1, FACTOR_CORR],
      [FACTOR_CORR, 1],
    ])!;
    for (let t = 0; t < n; t++) {
      const z1 = randNormal(rng, 0, 1);
      const z2 = randNormal(rng, 0, 1);
      const f1 = Lf[0][0] * z1;
      const f2 = Lf[1][0] * z1 + Lf[1][1] * z2;
      const row = new Array(p);
      for (let i = 0; i < p; i++) {
        const l = trueLoadings[i];
        const fac = group[i] === 1 ? f1 : f2;
        row[i] = l * fac + Math.sqrt(Math.max(0, 1 - l * l)) * randNormal(rng, 0, 1);
      }
      data[t] = row;
    }
  }

  const S = sampleCorrelation(data);
  const singular = n <= p;

  let logDetS: number | null = null;
  let fit: FitResult | null = null;
  let residual: number[][] | null = null;

  if (!singular) {
    logDetS = logDetViaCholesky(S);
    if (logDetS === null) {
      // Numerically singular despite n > p (degenerate data) — treat as singular.
      return {
        items: p,
        n,
        structure: params.structure,
        loadingStrength: strength,
        trueLoadings,
        trueGroup: group,
        factorCorr: params.structure === 'two-factor' ? FACTOR_CORR : 0,
        data,
        sampleCorr: S,
        logDetS: null,
        fit: null,
        residual: null,
        singular: true,
      };
    }
    fit = fitOneFactor(S, n, seed);
    const Sigma = impliedSigma(fit.loadings);
    residual = S.map((row, i) => row.map((v, j) => v - Sigma[i][j]));
  }

  return {
    items: p,
    n,
    structure: params.structure,
    loadingStrength: strength,
    trueLoadings,
    trueGroup: group,
    factorCorr: params.structure === 'two-factor' ? FACTOR_CORR : 0,
    data,
    sampleCorr: S,
    logDetS,
    fit,
    residual,
    singular,
  };
}

// ---------------------------------------------------------------------------
// Upload path
// ---------------------------------------------------------------------------

/** Minimum kept rows relative to items: refuse (as singular) when n <= p, mirroring ggm.ts. */
export interface CfaUploadResult {
  items: string[];
  p: number;
  n: number;
  droppedCount: number;
  totalCount: number;
  singular: boolean;
  sampleCorr: number[][] | null;
  logDetS: number | null;
  fit: FitResult | null;
  residual: number[][] | null;
}

function cellNumber(v: unknown): number {
  if (v === null || v === undefined) return NaN;
  if (typeof v === 'string' && v.trim() === '') return NaN;
  return Number(v);
}

/**
 * Ingest wide-format uploaded data: `rows` are role-keyed objects, `itemKeys`
 * the mapped item columns (5..10). Rows with any non-finite item cell are
 * dropped (counted). If the kept sample size n <= p the sample correlation
 * matrix is singular and the fit refuses (mirrors ggm.ts's n <= p guard: with
 * n <= p the centered data matrix has rank <= n-1 < p, so the correlation
 * matrix cannot be positive-definite and F_ML is undefined). Otherwise the
 * same fitOneFactor is run on the uploaded data's sample correlation matrix.
 */
export function ingestCfa(
  rows: Record<string, unknown>[],
  itemKeys: string[],
  seed = 12345
): CfaUploadResult {
  const p = itemKeys.length;
  const data: number[][] = [];
  let dropped = 0;
  for (const row of rows) {
    const vals = itemKeys.map((k) => cellNumber(row[k]));
    if (vals.every((v) => Number.isFinite(v))) data.push(vals);
    else dropped += 1;
  }
  const n = data.length;

  if (n <= p) {
    return {
      items: itemKeys,
      p,
      n,
      droppedCount: dropped,
      totalCount: rows.length,
      singular: true,
      sampleCorr: null,
      logDetS: null,
      fit: null,
      residual: null,
    };
  }

  const S = sampleCorrelation(data);
  const logDetS = logDetViaCholesky(S);
  if (logDetS === null) {
    return {
      items: itemKeys,
      p,
      n,
      droppedCount: dropped,
      totalCount: rows.length,
      singular: true,
      sampleCorr: S,
      logDetS: null,
      fit: null,
      residual: null,
    };
  }

  const fit = fitOneFactor(S, n, seed);
  const Sigma = impliedSigma(fit.loadings);
  const residual = S.map((row, i) => row.map((v, j) => v - Sigma[i][j]));

  return {
    items: itemKeys,
    p,
    n,
    droppedCount: dropped,
    totalCount: rows.length,
    singular: false,
    sampleCorr: S,
    logDetS,
    fit,
    residual,
  };
}
