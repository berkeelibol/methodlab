/**
 * Model layer for the "Exploratory factor analysis (EFA)" module.
 *
 * Pure, seeded functions only (no DOM, no charts). Unit-tested in
 * tests/efa.test.ts.
 *
 * ---------------------------------------------------------------------------
 * The model. A p-item, k-factor simple-structure population loading matrix
 * Lambda (p x k) is built by `buildTrueLoadings`: item i's "main" factor is
 * i % k (round-robin assignment), with loading `mainLoading` on its main
 * factor and `crossLoading` on every other factor. Items are standardized and
 * factors are uncorrelated (orthogonal), so the unique variance is
 * psi_i = 1 - sum_k Lambda_ik^2 (floored at MIN_PSI so no item is
 * (near-)perfectly determined). n observations are generated as
 * x = Lambda f^T + e, f ~ N(0, I_k) (factor scores), e_i ~ N(0, psi_i)
 * (independent errors; `cholesky` of the diagonal Psi matrix supplies
 * sqrt(psi_i), reusing the ggm.ts factor rather than a bespoke sqrt path).
 *
 * Estimation (no ground truth used): the sample correlation matrix R is
 * eigendecomposed with a hand-rolled CYCLIC JACOBI eigensolver
 * (`jacobiEigen`), which also powers the scree eigenvalues, Horn's (1965)
 * parallel analysis, and every eigenstep of the extraction below.
 *
 * EXTRACTION VARIANT (documented per the task): iterative PRINCIPAL AXIS
 * FACTORING (principal factor method) on R. Initial communalities are the
 * squared multiple correlations SMC_i = 1 - 1/(R^{-1})_ii (`matInverse`,
 * reused from ggm.ts); each iteration replaces R's diagonal with the current
 * communality estimates, extracts the top-k eigenpairs of the resulting
 * "reduced" correlation matrix, and re-estimates communalities as the row
 * sums of squared loadings, capped at PAF_MAX_ITER iterations or a
 * max-communality-change below PAF_TOL, whichever comes first.
 *
 * ROTATION: classic pairwise (Kaiser 1958) VARIMAX — Kaiser-normalize rows,
 * then cyclically sweep every pair of factor columns, rotating each pair by
 * the closed-form angle that maximizes the varimax criterion for that pair,
 * until the total rotation angle in a sweep falls below a tolerance.
 *
 * PARALLEL ANALYSIS (Horn 1965): ~100 replicate n x p datasets of independent
 * standard-normal columns (no factor structure) are drawn, their sample
 * correlation eigenvalues averaged rank-by-rank, and the sample data's own
 * eigenvalues are compared against that average rank-by-rank.
 */
import { mulberry32, randNormal } from '../rng';
import { matInverse, cholesky, sampleCovariance } from './ggm';

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

function diagMatrix(v: number[]): number[][] {
  const p = v.length;
  return Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => (i === j ? v[i] : 0)));
}

function identity(n: number): number[][] {
  return diagMatrix(new Array(n).fill(1));
}

/** A deterministic seed derivation for internal replicate loops (parallel
 * analysis reps). Does NOT read the clock, unlike rng.nextSeed, so every
 * derived sequence is fully reproducible. Mirrors ggm.ts's private helper. */
function nextSeedDeterministic(currentSeed: number, salt: number): number {
  return (Math.imul(currentSeed ^ (salt + 0x9e3779b9), 2654435761) ^ (currentSeed >>> 5)) >>> 0;
}

// ---------------------------------------------------------------------------
// Cyclic Jacobi eigendecomposition (symmetric matrices)
// ---------------------------------------------------------------------------

export interface EigenResult {
  /** eigenvalues, sorted descending */
  values: number[];
  /** eigenvectors as columns: vectors[i][k] is the i-th component of the k-th eigenvector */
  vectors: number[][];
}

/**
 * Eigenvalues/eigenvectors of a symmetric matrix via the classic CYCLIC
 * JACOBI method: repeatedly zero the largest-magnitude off-diagonal entries
 * with Givens-style rotations (cyclic sweep over every (p,q) pair, not just
 * the single largest entry), accumulating the rotations into an orthogonal
 * eigenvector matrix, until the sum of squared off-diagonal entries falls
 * below `tol` or `maxSweeps` is reached. A = V diag(values) V^T.
 */
export function jacobiEigen(input: number[][], maxSweeps = 100, tol = 1e-12): EigenResult {
  const n = input.length;
  const A = input.map((row) => row.slice());
  let V = identity(n);

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] * A[i][j];
    if (off < tol) break;

    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        if (Math.abs(apq) < 1e-300) continue;

        const app = A[p][p];
        const aqq = A[q][q];
        const theta = (aqq - app) / (2 * apq);
        const sign = theta >= 0 ? 1 : -1;
        const t = sign / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;

        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0;
        A[q][p] = 0;

        for (let i = 0; i < n; i++) {
          if (i === p || i === q) continue;
          const aip = A[i][p];
          const aiq = A[i][q];
          A[i][p] = c * aip - s * aiq;
          A[p][i] = A[i][p];
          A[i][q] = s * aip + c * aiq;
          A[q][i] = A[i][q];
        }
        for (let i = 0; i < n; i++) {
          const vip = V[i][p];
          const viq = V[i][q];
          V[i][p] = c * vip - s * viq;
          V[i][q] = s * vip + c * viq;
        }
      }
    }
  }

  const values = A.map((row, i) => row[i]);
  const order = values
    .map((v, i) => [v, i] as [number, number])
    .sort((a, b) => b[0] - a[0]);
  const sortedValues = order.map(([v]) => v);
  const sortedVectors = Array.from({ length: n }, (_, i) => order.map(([, j]) => V[i][j]));
  return { values: sortedValues, vectors: sortedVectors };
}

// ---------------------------------------------------------------------------
// Correlation matrix
// ---------------------------------------------------------------------------

/** Sample correlation matrix of an n x p data matrix (reuses ggm.ts's sampleCovariance). */
export function correlationMatrix(data: number[][]): number[][] {
  const S = sampleCovariance(data);
  const p = S.length;
  const sd = S.map((row, i) => Math.sqrt(Math.max(row[i], 0)));
  const R: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  for (let i = 0; i < p; i++) {
    for (let j = 0; j < p; j++) {
      R[i][j] = i === j ? 1 : sd[i] > 1e-12 && sd[j] > 1e-12 ? S[i][j] / (sd[i] * sd[j]) : 0;
    }
  }
  return R;
}

// ---------------------------------------------------------------------------
// Ground-truth simple-structure loadings
// ---------------------------------------------------------------------------

const MIN_PSI = 0.05; // floor on unique variance so no item is (near-)perfectly determined

export function buildTrueLoadings(
  p: number,
  k: number,
  mainLoading: number,
  crossLoading: number
): { lambda: number[][]; psi: number[] } {
  const lambda: number[][] = Array.from({ length: p }, () => new Array(k).fill(0));
  for (let i = 0; i < p; i++) {
    const mainF = i % k;
    for (let f = 0; f < k; f++) lambda[i][f] = f === mainF ? mainLoading : crossLoading;
  }
  const psi = lambda.map((row) => {
    const commun = row.reduce((s, x) => s + x * x, 0);
    return Math.max(MIN_PSI, 1 - commun);
  });
  return { lambda, psi };
}

// ---------------------------------------------------------------------------
// Data generation
// ---------------------------------------------------------------------------

export interface EfaParams {
  /** number of items p (6..12) */
  p: number;
  /** true number of factors k (1..3) */
  k: number;
  /** main-factor loading strength */
  mainLoading: number;
  /** cross-factor loading strength */
  crossLoading: number;
  /** number of observations n */
  n: number;
}

/**
 * Draw n observations x = Lambda f + e, f ~ N(0, I_k) (factor scores),
 * e_i ~ N(0, psi_i) (independent unique factors). The diagonal Psi matrix is
 * Cholesky-factored (reusing ggm.ts's `cholesky`, which reduces to sqrt(psi_i)
 * on a diagonal input) rather than hand-rolling a separate sqrt path.
 */
export function generateData(
  lambda: number[][],
  psi: number[],
  n: number,
  seed: number
): number[][] {
  const p = lambda.length;
  const k = lambda[0]?.length ?? 0;
  const Lpsi = cholesky(diagMatrix(psi))!; // psi floored > 0 => always PD
  const rng = mulberry32(seed >>> 0);
  const data: number[][] = new Array(n);
  for (let t = 0; t < n; t++) {
    const f = Array.from({ length: k }, () => randNormal(rng, 0, 1));
    const e = Array.from({ length: p }, () => randNormal(rng, 0, 1));
    const row = new Array(p).fill(0);
    for (let i = 0; i < p; i++) {
      let common = 0;
      for (let kk = 0; kk < k; kk++) common += lambda[i][kk] * f[kk];
      let unique = 0;
      for (let c = 0; c <= i; c++) unique += Lpsi[i][c] * e[c]; // diagonal Lpsi: only c===i survives
      row[i] = common + unique;
    }
    data[t] = row;
  }
  return data;
}

// ---------------------------------------------------------------------------
// Principal axis factoring
// ---------------------------------------------------------------------------

export interface PafResult {
  /** unrotated loadings, p x k */
  loadings: number[][];
  communalities: number[];
  iterations: number;
  /** top-k eigenvalues of the final reduced correlation matrix */
  eigenvaluesReduced: number[];
  /** true if R was not invertible, so a fallback (max |correlation|) seeded the SMC */
  smcFallback: boolean;
}

const PAF_MAX_ITER = 50;
const PAF_TOL = 1e-6;

function maxOffDiagAbs(R: number[][], i: number): number {
  let m = 0;
  for (let j = 0; j < R.length; j++) if (j !== i) m = Math.max(m, Math.abs(R[i][j]));
  return Math.min(m, 0.99);
}

/**
 * Iterative principal axis factoring (principal factor method) on a
 * correlation matrix R, extracting k factors. See the module doc comment for
 * the exact variant. Iterations capped at PAF_MAX_ITER; converges early when
 * the largest communality change drops below PAF_TOL.
 */
export function principalAxisFactoring(R: number[][], k: number): PafResult {
  const p = R.length;
  const Rinv = matInverse(R);
  let smcFallback = false;
  let h: number[];
  if (Rinv) {
    h = Array.from({ length: p }, (_, i) => {
      const diagInv = Rinv[i][i];
      const smc = diagInv > 1e-12 ? 1 - 1 / diagInv : NaN;
      return Number.isFinite(smc) ? Math.min(Math.max(smc, 0), 0.99) : maxOffDiagAbs(R, i);
    });
  } else {
    smcFallback = true;
    h = Array.from({ length: p }, (_, i) => maxOffDiagAbs(R, i));
  }

  let loadings: number[][] = Array.from({ length: p }, () => new Array(k).fill(0));
  let eigenvaluesReduced: number[] = new Array(k).fill(0);
  let iterations = 0;

  for (let iter = 0; iter < PAF_MAX_ITER; iter++) {
    iterations = iter + 1;
    const Rstar = R.map((row, i) => row.map((v, j) => (i === j ? h[i] : v)));
    const { values, vectors } = jacobiEigen(Rstar);
    eigenvaluesReduced = values.slice(0, k);
    loadings = Array.from({ length: p }, (_, i) =>
      Array.from({ length: k }, (_, f) => {
        const lam = Math.max(values[f] ?? 0, 0);
        return vectors[i][f] * Math.sqrt(lam);
      })
    );
    const newH = loadings.map((row) => row.reduce((s, x) => s + x * x, 0));
    const maxDelta = Math.max(...newH.map((v, i) => Math.abs(v - h[i])));
    h = newH.map((v) => Math.min(Math.max(v, 0), 0.99));
    if (maxDelta < PAF_TOL) break;
  }

  const communalities = loadings.map((row) => row.reduce((s, x) => s + x * x, 0));
  return { loadings, communalities, iterations, eigenvaluesReduced, smcFallback };
}

// ---------------------------------------------------------------------------
// Varimax rotation (classic pairwise / Kaiser 1958)
// ---------------------------------------------------------------------------

export interface VarimaxResult {
  loadings: number[][];
  iterations: number;
}

const VARIMAX_MAX_ITER = 100;
const VARIMAX_TOL = 1e-6;

/**
 * Classic pairwise varimax (Kaiser 1958): Kaiser-normalize rows by their
 * communality, then cyclically sweep every pair of factor columns, rotating
 * each pair by the closed-form angle
 *   phi = atan2(2(p*Suv - Su*Sv), p*(Suu - Svv) - (Su^2 - Sv^2)) / 4
 * (u = x^2 - y^2, v = 2xy per row, summed over the p items) that maximizes
 * the varimax simplicity criterion for that pair, until a full sweep's total
 * |angle| drops below VARIMAX_TOL. De-normalizes at the end. k < 2 is a no-op
 * (nothing to rotate).
 */
export function varimax(lambda: number[][], maxIter = VARIMAX_MAX_ITER, tol = VARIMAX_TOL): VarimaxResult {
  const p = lambda.length;
  const k = lambda[0]?.length ?? 0;
  if (k < 2) return { loadings: lambda.map((row) => row.slice()), iterations: 0 };

  const h = lambda.map((row) => Math.sqrt(row.reduce((s, x) => s + x * x, 0)));
  const N = lambda.map((row, i) => row.map((x) => (h[i] > 1e-10 ? x / h[i] : x)));

  let iterations = 0;
  for (let iter = 0; iter < maxIter; iter++) {
    iterations = iter + 1;
    let totalAngle = 0;
    for (let a = 0; a < k; a++) {
      for (let b = a + 1; b < k; b++) {
        let sU = 0;
        let sV = 0;
        let sUU = 0;
        let sVV = 0;
        let sUV = 0;
        for (let i = 0; i < p; i++) {
          const x = N[i][a];
          const y = N[i][b];
          const u = x * x - y * y;
          const v = 2 * x * y;
          sU += u;
          sV += v;
          sUU += u * u;
          sVV += v * v;
          sUV += u * v;
        }
        const num = 2 * (p * sUV - sU * sV);
        const den = p * (sUU - sVV) - (sU * sU - sV * sV);
        if (num === 0 && den === 0) continue;
        const angle = 0.25 * Math.atan2(num, den);
        if (Math.abs(angle) < 1e-12) continue;
        totalAngle += Math.abs(angle);
        const c = Math.cos(angle);
        const s = Math.sin(angle);
        for (let i = 0; i < p; i++) {
          const x = N[i][a];
          const y = N[i][b];
          N[i][a] = c * x + s * y;
          N[i][b] = -s * x + c * y;
        }
      }
    }
    if (totalAngle < tol) break;
  }

  const loadings = N.map((row, i) => row.map((x) => x * h[i]));
  return { loadings, iterations };
}

// ---------------------------------------------------------------------------
// Tucker's congruence coefficient and factor matching
// ---------------------------------------------------------------------------

/** Tucker's congruence coefficient between two loading vectors of equal length. */
export function tuckerCongruence(a: number[], b: number[]): number {
  let num = 0;
  let da = 0;
  let db = 0;
  for (let i = 0; i < a.length; i++) {
    num += a[i] * b[i];
    da += a[i] * a[i];
    db += b[i] * b[i];
  }
  const denom = Math.sqrt(da * db);
  return denom > 1e-12 ? num / denom : 0;
}

function permutations(arr: number[]): number[][] {
  if (arr.length <= 1) return [arr.slice()];
  const out: number[][] = [];
  for (let i = 0; i < arr.length; i++) {
    const rest = arr.slice(0, i).concat(arr.slice(i + 1));
    for (const perm of permutations(rest)) out.push([arr[i], ...perm]);
  }
  return out;
}

export interface FactorMatch {
  /** for true-factor position j, the matched estimated-factor column index */
  order: number[];
  /** sign applied to the matched estimated column so the congruence is positive-oriented */
  signs: number[];
  /** per-true-factor Tucker's congruence coefficient (after best sign/permutation) */
  congruence: number[];
  meanAbsCongruence: number;
}

/**
 * Match estimated loading columns to true loading columns, trying every
 * column permutation and every sign combination (k <= 3, so at most 6 x 8 = 48
 * combinations), and keep the assignment that maximizes the summed
 * congruence — resolving the rotation's inherent column-order and
 * column-sign ambiguity.
 */
export function matchFactors(est: number[][], truth: number[][]): FactorMatch {
  const k = truth[0]?.length ?? 0;
  const idx = Array.from({ length: k }, (_, i) => i);
  let best: FactorMatch & { score: number } = { order: idx, signs: idx.map(() => 1), congruence: idx.map(() => 0), meanAbsCongruence: 0, score: -Infinity };

  for (const perm of permutations(idx)) {
    const signCombos = 1 << k;
    for (let sc = 0; sc < signCombos; sc++) {
      const signs = idx.map((_, j) => ((sc >> j) & 1 ? -1 : 1));
      const congruence = idx.map((truePos) => {
        const estF = perm[truePos];
        const sign = signs[truePos];
        const a = est.map((row) => (row[estF] ?? 0) * sign);
        const b = truth.map((row) => row[truePos]);
        return tuckerCongruence(a, b);
      });
      const score = congruence.reduce((s, c) => s + c, 0);
      if (score > best.score) {
        const meanAbsCongruence = congruence.reduce((s, c) => s + Math.abs(c), 0) / Math.max(k, 1);
        best = { order: perm.slice(), signs: signs.slice(), congruence, meanAbsCongruence, score };
      }
    }
  }
  const { score: _score, ...rest } = best;
  return rest;
}

// ---------------------------------------------------------------------------
// Parallel analysis (Horn 1965)
// ---------------------------------------------------------------------------

const PA_REPS = 100;

/**
 * Horn's (1965) parallel analysis: average, rank by rank, the sample
 * correlation eigenvalues of PA_REPS replicate n x p datasets of independent
 * standard-normal (uncorrelated) columns. Deterministic in `seed`.
 */
export function parallelAnalysisMeanEigen(n: number, p: number, seed: number, reps = PA_REPS): number[] {
  const sums = new Array(p).fill(0);
  let s = seed >>> 0;
  for (let r = 0; r < reps; r++) {
    s = nextSeedDeterministic(s, r);
    const rng = mulberry32(s);
    const data: number[][] = Array.from({ length: n }, () =>
      Array.from({ length: p }, () => randNormal(rng, 0, 1))
    );
    const R = correlationMatrix(data);
    const eig = jacobiEigen(R).values;
    for (let i = 0; i < p; i++) sums[i] += eig[i];
  }
  return sums.map((v) => v / reps);
}

// ---------------------------------------------------------------------------
// Full builtin simulation
// ---------------------------------------------------------------------------

export interface EfaResult {
  p: number;
  k: number;
  n: number;
  trueLambda: number[][];
  psi: number[];
  data: number[][];
  corr: number[][];
  /** sample correlation eigenvalues, sorted descending */
  rawEigen: number[];
  /** Horn's parallel-analysis mean eigenvalues, sorted descending, same length as rawEigen */
  paMeanEigen: number[];
  /** count of sample eigenvalues > 1 (Kaiser's rule) */
  kaiserRetained: number;
  /** count of sample eigenvalues exceeding the parallel-analysis mean at the same rank */
  paRetained: number;
  extraction: PafResult;
  /** varimax-rotated loadings, p x k */
  rotated: number[][];
  match: FactorMatch;
}

export function generateEfa(params: EfaParams, seed: number): EfaResult {
  const p = Math.max(3, Math.trunc(params.p));
  const k = Math.max(1, Math.min(3, Math.trunc(params.k)));
  const n = Math.max(3, Math.trunc(params.n));
  const { lambda, psi } = buildTrueLoadings(p, k, params.mainLoading, params.crossLoading);

  const data = generateData(lambda, psi, n, seed);
  const corr = correlationMatrix(data);
  const rawEigen = jacobiEigen(corr).values.slice().sort((a, b) => b - a);
  const paMeanEigen = parallelAnalysisMeanEigen(n, p, seed);
  const kaiserRetained = rawEigen.filter((v) => v > 1).length;
  const paRetained = rawEigen.filter((v, i) => v > (paMeanEigen[i] ?? Infinity)).length;

  const extraction = principalAxisFactoring(corr, k);
  const rotated = varimax(extraction.loadings).loadings;
  const match = matchFactors(rotated, lambda);

  return {
    p,
    k,
    n,
    trueLambda: lambda,
    psi,
    data,
    corr,
    rawEigen,
    paMeanEigen,
    kaiserRetained,
    paRetained,
    extraction,
    rotated,
    match,
  };
}

// ---------------------------------------------------------------------------
// Upload path
// ---------------------------------------------------------------------------

export interface EfaUploadResult {
  items: string[];
  p: number;
  k: number;
  n: number;
  droppedCount: number;
  totalCount: number;
  /** true when the kept sample size n is not greater than p (estimation refuses) */
  refused: boolean;
  corr: number[][] | null;
  rawEigen: number[] | null;
  paMeanEigen: number[] | null;
  kaiserRetained: number | null;
  paRetained: number | null;
  extraction: PafResult | null;
  rotated: number[][] | null;
}

/** Parse a raw cell to a number, treating empty / whitespace strings as NaN. */
function cellNumber(v: unknown): number {
  if (v === null || v === undefined) return NaN;
  if (typeof v === 'string' && v.trim() === '') return NaN;
  return Number(v);
}

/**
 * Ingest wide-format uploaded data: `rows` are role-keyed objects, `itemKeys`
 * the mapped item columns (6..12). Rows with any non-finite item cell are
 * dropped (counted). If the kept sample size n <= p, estimation refuses
 * (mirrors ggm.ts's singularity-guard wording style) rather than returning
 * garbage. `k` is the number of factors to extract (1..3).
 */
export function ingestEfa(
  rows: Record<string, unknown>[],
  itemKeys: string[],
  k: number,
  seed = 12345
): EfaUploadResult {
  const p = itemKeys.length;
  const kk = Math.max(1, Math.min(3, Math.trunc(k)));
  const data: number[][] = [];
  let dropped = 0;
  for (const row of rows) {
    const vals = itemKeys.map((key) => cellNumber(row[key]));
    if (vals.every((v) => Number.isFinite(v))) data.push(vals);
    else dropped += 1;
  }
  const n = data.length;

  if (n <= p) {
    return {
      items: itemKeys,
      p,
      k: kk,
      n,
      droppedCount: dropped,
      totalCount: rows.length,
      refused: true,
      corr: null,
      rawEigen: null,
      paMeanEigen: null,
      kaiserRetained: null,
      paRetained: null,
      extraction: null,
      rotated: null,
    };
  }

  const corr = correlationMatrix(data);
  const rawEigen = jacobiEigen(corr).values.slice().sort((a, b) => b - a);
  const paMeanEigen = parallelAnalysisMeanEigen(n, p, seed);
  const kaiserRetained = rawEigen.filter((v) => v > 1).length;
  const paRetained = rawEigen.filter((v, i) => v > (paMeanEigen[i] ?? Infinity)).length;
  const extraction = principalAxisFactoring(corr, kk);
  const rotated = varimax(extraction.loadings).loadings;

  return {
    items: itemKeys,
    p,
    k: kk,
    n,
    droppedCount: dropped,
    totalCount: rows.length,
    refused: false,
    corr,
    rawEigen,
    paMeanEigen,
    kaiserRetained,
    paRetained,
    extraction,
    rotated,
  };
}
