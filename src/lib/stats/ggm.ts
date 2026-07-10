/**
 * Model layer for the "Network models" module: the Gaussian graphical model
 * (GGM), i.e. the partial-correlation network of network psychometrics.
 *
 * Pure, seeded functions only (no DOM, no charts). Unit-tested in
 * tests/ggm.test.ts.
 *
 * ---------------------------------------------------------------------------
 * The model. A p-dimensional multivariate normal x ~ N(0, Sigma) has precision
 * matrix K = Sigma^{-1}. Two variables i, j are conditionally independent given
 * all the others iff K_ij = 0. The *partial correlation* between i and j
 * controlling for the rest is
 *
 *     pcor_ij = -K_ij / sqrt(K_ii * K_jj).
 *
 * A GGM / partial-correlation network draws one node per variable and one edge
 * per non-zero partial correlation, with the edge weight equal to pcor_ij.
 *
 * Ground truth. `buildPrecision` constructs a sparse, positive-definite K by a
 * diagonally dominant construction: off-diagonal entries K_ij = ±strength for
 * the edges of a chosen structure (chain / hub / empty), and each diagonal
 * K_ii = 1 + (degree_i * strength), which makes |K_ii| strictly greater than the
 * row sum of the off-diagonals, so K is symmetric positive-definite (Gershgorin).
 * The sign pattern alternates so the network shows both positive (solid) and
 * negative (dashed) edges.
 *
 * Data. n observations are drawn as x = L z, z ~ N(0, I_p), where Sigma = K^{-1}
 * and Sigma = L L^T (Cholesky). The sample covariance S (divisor n-1) is
 * inverted to a precision estimate, and the estimated partial correlations are
 * read off it. No regularization in v1: when n <= p the centered sample
 * covariance is singular and the estimator refuses (a warning path), rather than
 * returning garbage.
 *
 * Linear algebra implemented here (both unit-tested against hand cases):
 *   - matInverse  — Gauss-Jordan elimination with partial pivoting,
 *   - cholesky    — lower-triangular Cholesky factor of an SPD matrix.
 */
import { mulberry32, randNormal, nextSeed } from '../rng';

// ---------------------------------------------------------------------------
// Linear algebra
// ---------------------------------------------------------------------------

/** Deep-copy a square matrix. */
function cloneMatrix(a: number[][]): number[][] {
  return a.map((row) => row.slice());
}

/**
 * Inverse of a square matrix via Gauss-Jordan elimination with partial
 * pivoting. Returns null if the matrix is singular / numerically rank-deficient
 * (a pivot whose magnitude falls below a scale-relative tolerance).
 */
export function matInverse(a: number[][]): number[][] | null {
  const n = a.length;
  if (n === 0 || a.some((r) => r.length !== n)) {
    throw new Error('matInverse requires a square matrix');
  }
  // Scale-relative tolerance for the singularity test.
  let scale = 0;
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) scale = Math.max(scale, Math.abs(a[i][j]));
  const tol = Math.max(1e-14, scale * 1e-12);

  // Augment [A | I].
  const m = a.map((row, i) => {
    const r = row.slice();
    for (let j = 0; j < n; j++) r.push(i === j ? 1 : 0);
    return r;
  });

  for (let col = 0; col < n; col++) {
    // Partial pivot: largest-magnitude entry in this column at or below the row.
    let piv = col;
    let best = Math.abs(m[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(m[r][col]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (best < tol) return null; // singular
    if (piv !== col) {
      const tmp = m[piv];
      m[piv] = m[col];
      m[col] = tmp;
    }
    // Normalize the pivot row.
    const pv = m[col][col];
    for (let j = 0; j < 2 * n; j++) m[col][j] /= pv;
    // Eliminate the column from every other row.
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = m[r][col];
      if (f === 0) continue;
      for (let j = 0; j < 2 * n; j++) m[r][j] -= f * m[col][j];
    }
  }

  return m.map((row) => row.slice(n));
}

/**
 * Lower-triangular Cholesky factor L of a symmetric positive-definite matrix A
 * (A = L L^T). Returns null if A is not positive-definite (a non-positive
 * diagonal is encountered).
 */
export function cholesky(a: number[][]): number[][] | null {
  const n = a.length;
  const L: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = a[i][j];
      for (let k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
      if (i === j) {
        if (sum <= 0) return null; // not positive-definite
        L[i][j] = Math.sqrt(sum);
      } else {
        L[i][j] = sum / L[j][j];
      }
    }
  }
  return L;
}

// ---------------------------------------------------------------------------
// Partial correlations
// ---------------------------------------------------------------------------

/**
 * Partial-correlation matrix from a precision (inverse-covariance) matrix K:
 * pcor_ij = -K_ij / sqrt(K_ii * K_jj), with 1 on the diagonal.
 */
export function partialCorrelations(precision: number[][]): number[][] {
  const n = precision.length;
  const out: number[][] = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    out[i][i] = 1;
    for (let j = i + 1; j < n; j++) {
      const denom = Math.sqrt(precision[i][i] * precision[j][j]);
      let p = denom > 0 ? -precision[i][j] / denom : 0;
      if (p === 0) p = 0; // normalize -0 to 0
      out[i][j] = p;
      out[j][i] = p;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Ground-truth precision structures
// ---------------------------------------------------------------------------

export type Structure = 'chain' | 'hub' | 'empty';

/** Edges (i < j) of a structure on p nodes, as [i, j] index pairs. */
export function structureEdges(structure: Structure, p: number): [number, number][] {
  const edges: [number, number][] = [];
  if (structure === 'chain') {
    for (let i = 0; i + 1 < p; i++) edges.push([i, i + 1]);
  } else if (structure === 'hub') {
    for (let j = 1; j < p; j++) edges.push([0, j]);
  }
  // 'empty' has no edges
  return edges;
}

/**
 * Build a sparse positive-definite precision matrix K for the given structure.
 * Off-diagonal edge entries are ±strength with an alternating sign (so the
 * network shows both positive and negative partial correlations); each diagonal
 * is 1 + degree*strength, guaranteeing strict diagonal dominance (=> SPD).
 */
export function buildPrecision(
  structure: Structure,
  p: number,
  strength: number
): number[][] {
  const K: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  const degree = new Array(p).fill(0);
  const edges = structureEdges(structure, p);
  edges.forEach(([i, j], idx) => {
    // Alternate the sign of the off-diagonal entry. A positive off-diagonal
    // entry yields a NEGATIVE partial correlation and vice versa.
    const sign = idx % 2 === 0 ? -1 : 1;
    const val = sign * strength;
    K[i][j] = val;
    K[j][i] = val;
    degree[i] += 1;
    degree[j] += 1;
  });
  for (let i = 0; i < p; i++) K[i][i] = 1 + degree[i] * strength;
  return K;
}

// ---------------------------------------------------------------------------
// Sampling and estimation
// ---------------------------------------------------------------------------

/**
 * Draw n observations from N(0, Sigma) where Sigma = L L^T, using x = L z with
 * z ~ N(0, I_p). Deterministic in `seed`.
 */
export function sampleMVN(L: number[][], n: number, seed: number): number[][] {
  const p = L.length;
  const rng = mulberry32(seed >>> 0);
  const data: number[][] = new Array(n);
  for (let t = 0; t < n; t++) {
    const z = new Array(p);
    for (let k = 0; k < p; k++) z[k] = randNormal(rng, 0, 1);
    const x = new Array(p).fill(0);
    for (let i = 0; i < p; i++) {
      let s = 0;
      for (let k = 0; k <= i; k++) s += L[i][k] * z[k];
      x[i] = s;
    }
    data[t] = x;
  }
  return data;
}

/** Sample covariance matrix (divisor n-1) of an n x p data matrix. */
export function sampleCovariance(data: number[][]): number[][] {
  const n = data.length;
  const p = n > 0 ? data[0].length : 0;
  const mean = new Array(p).fill(0);
  for (const row of data) for (let j = 0; j < p; j++) mean[j] += row[j];
  for (let j = 0; j < p; j++) mean[j] /= n;
  const S: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  for (const row of data) {
    for (let i = 0; i < p; i++) {
      const di = row[i] - mean[i];
      for (let j = i; j < p; j++) {
        S[i][j] += di * (row[j] - mean[j]);
      }
    }
  }
  const denom = n > 1 ? n - 1 : 1;
  for (let i = 0; i < p; i++) {
    for (let j = i; j < p; j++) {
      const v = S[i][j] / denom;
      S[i][j] = v;
      S[j][i] = v;
    }
  }
  return S;
}

export interface Estimate {
  /** sample covariance matrix */
  cov: number[][];
  /** estimated precision matrix (null if the covariance is singular) */
  precision: number[][] | null;
  /** estimated partial-correlation matrix (null if singular) */
  pcor: number[][] | null;
  /** true when the sample covariance could not be inverted (n <= p) */
  singular: boolean;
}

/** Estimate the partial-correlation network from a data matrix (no shrinkage). */
export function estimatePcor(data: number[][]): Estimate {
  const cov = sampleCovariance(data);
  const precision = matInverse(cov);
  if (!precision) {
    return { cov, precision: null, pcor: null, singular: true };
  }
  return { cov, precision, pcor: partialCorrelations(precision), singular: false };
}

// ---------------------------------------------------------------------------
// Public result types
// ---------------------------------------------------------------------------

export interface GgmParams {
  /** number of nodes p (4..8) */
  nodes: number;
  /** number of observations n */
  n: number;
  /** ground-truth structure */
  structure: Structure;
  /** edge strength (off-diagonal magnitude of K) */
  strength: number;
}

export interface EdgeEstimate {
  i: number;
  j: number;
  /** true partial correlation */
  trueP: number;
  /** estimated partial correlation (NaN if singular) */
  estP: number;
  /** whether this pair is a true (structural) edge */
  structural: boolean;
}

export interface EdgeStability {
  i: number;
  j: number;
  trueP: number;
  /** estimated partial correlation across independent re-rolls */
  values: number[];
}

export interface GgmResult {
  nodes: number;
  n: number;
  structure: Structure;
  strength: number;
  /** true precision matrix */
  precision: number[][];
  /** true partial-correlation matrix */
  truePcor: number[][];
  /** current sample */
  data: number[][];
  /** estimate from the current sample */
  estimate: Estimate;
  /** all node pairs (i < j) with true and estimated partial correlations */
  edges: EdgeEstimate[];
  /** per-edge estimates across independent re-rolls of the SAME model */
  stability: EdgeStability[];
  /** mean absolute error of the estimated edges (NaN if singular) */
  mae: number;
  /** number of true-zero edges estimated above |0.1| (NaN if singular) */
  falseEdges: number;
  /** true when the current sample covariance is singular (n <= p) */
  singular: boolean;
}

const NEAR_ZERO = 0.1; // |pcor| threshold for "near-zero" / false-edge counting
const REROLLS = 30; // independent re-rolls for the edge-stability strip

/** All node pairs (i < j) as [i, j]. */
function allPairs(p: number): [number, number][] {
  const pairs: [number, number][] = [];
  for (let i = 0; i < p; i++) for (let j = i + 1; j < p; j++) pairs.push([i, j]);
  return pairs;
}

/**
 * Generate a full simulation result: build the ground-truth K, its partial
 * correlations and covariance, draw n observations, estimate the network, and
 * assemble the per-edge stability strip from independent re-rolls of the same
 * model. Deterministic in `seed`.
 */
export function generateGgm(params: GgmParams, seed: number): GgmResult {
  const p = Math.max(2, Math.trunc(params.nodes));
  const n = Math.max(0, Math.trunc(params.n));
  const K = buildPrecision(params.structure, p, params.strength);
  const truePcor = partialCorrelations(K);
  const Sigma = matInverse(K)!; // K is SPD by construction
  const L = cholesky(Sigma)!;

  const data = sampleMVN(L, n, seed);
  const estimate = estimatePcor(data);

  const structural = new Set(
    structureEdges(params.structure, p).map(([i, j]) => `${i}-${j}`)
  );
  const pairs = allPairs(p);

  const edges: EdgeEstimate[] = pairs.map(([i, j]) => ({
    i,
    j,
    trueP: truePcor[i][j],
    estP: estimate.pcor ? estimate.pcor[i][j] : NaN,
    structural: structural.has(`${i}-${j}`),
  }));

  // Mean absolute error and false-edge count (only when estimable).
  let mae = NaN;
  let falseEdges = NaN;
  if (estimate.pcor) {
    let sumAbs = 0;
    let fe = 0;
    for (const e of edges) {
      sumAbs += Math.abs(e.estP - e.trueP);
      if (Math.abs(e.trueP) < 1e-9 && Math.abs(e.estP) > NEAR_ZERO) fe += 1;
    }
    mae = sumAbs / edges.length;
    falseEdges = fe;
  }

  // Edge-stability strip: re-roll the SAME model with derived seeds.
  const stabilityMap: EdgeStability[] = pairs.map(([i, j]) => ({
    i,
    j,
    trueP: truePcor[i][j],
    values: [],
  }));
  let s = seed >>> 0;
  for (let r = 0; r < REROLLS; r++) {
    s = nextSeedDeterministic(s, r);
    const d = sampleMVN(L, n, s);
    const est = estimatePcor(d);
    pairs.forEach(([i, j], idx) => {
      stabilityMap[idx].values.push(est.pcor ? est.pcor[i][j] : NaN);
    });
  }

  return {
    nodes: p,
    n,
    structure: params.structure,
    strength: params.strength,
    precision: K,
    truePcor,
    data,
    estimate,
    edges,
    stability: stabilityMap,
    mae,
    falseEdges,
    singular: estimate.singular,
  };
}

/**
 * A deterministic seed derivation for the re-roll sequence (does NOT read the
 * clock, unlike rng.nextSeed), so the stability strip is fully reproducible.
 */
function nextSeedDeterministic(currentSeed: number, salt: number): number {
  return (Math.imul(currentSeed ^ (salt + 0x9e3779b9), 2654435761) ^ (currentSeed >>> 5)) >>> 0;
}

// ---------------------------------------------------------------------------
// Upload path
// ---------------------------------------------------------------------------

export interface GgmUploadResult {
  /** item column names, in order */
  items: string[];
  /** number of items p */
  nodes: number;
  /** rows kept (complete + numeric) */
  n: number;
  /** rows dropped for being incomplete / non-numeric */
  droppedCount: number;
  totalCount: number;
  /** true when n <= p (the estimator refuses) */
  singular: boolean;
  /** estimate from the uploaded data (pcor null when singular) */
  estimate: Estimate | null;
  /** all node pairs with estimated partial correlations (empty when singular) */
  edges: EdgeEstimate[];
  /** bootstrap per-edge estimates (empty when singular) */
  stability: EdgeStability[];
}

const BOOTSTRAP = 30;

/** Parse a raw cell to a number, treating empty / whitespace strings as NaN. */
function cellNumber(v: unknown): number {
  if (v === null || v === undefined) return NaN;
  if (typeof v === 'string' && v.trim() === '') return NaN;
  return Number(v);
}

/**
 * Ingest wide-format uploaded data: `rows` are role-keyed objects, `itemKeys`
 * the mapped item columns (3..8). Rows with any non-finite item cell are dropped
 * (counted). If the kept sample size n <= p the sample covariance is singular
 * and the estimator refuses (singular = true). Otherwise the same estimator and
 * a nonparametric bootstrap stability strip are computed.
 */
export function ingestGgm(
  rows: Record<string, unknown>[],
  itemKeys: string[],
  seed = 12345
): GgmUploadResult {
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
      nodes: p,
      n,
      droppedCount: dropped,
      totalCount: rows.length,
      singular: true,
      estimate: null,
      edges: [],
      stability: [],
    };
  }

  const estimate = estimatePcor(data);
  const pairs = allPairs(p);
  const edges: EdgeEstimate[] = pairs.map(([i, j]) => ({
    i,
    j,
    trueP: NaN,
    estP: estimate.pcor ? estimate.pcor[i][j] : NaN,
    structural: false,
  }));

  // Nonparametric bootstrap stability strip (resample rows with replacement).
  const stability: EdgeStability[] = pairs.map(([i, j]) => ({
    i,
    j,
    trueP: NaN,
    values: [],
  }));
  let s = seed >>> 0;
  for (let b = 0; b < BOOTSTRAP; b++) {
    s = nextSeedDeterministic(s, b);
    const rng = mulberry32(s);
    const boot: number[][] = new Array(n);
    for (let t = 0; t < n; t++) boot[t] = data[Math.floor(rng() * n)];
    const est = estimatePcor(boot);
    pairs.forEach(([i, j], idx) => {
      stability[idx].values.push(est.pcor ? est.pcor[i][j] : NaN);
    });
  }

  return {
    items: itemKeys,
    nodes: p,
    n,
    droppedCount: dropped,
    totalCount: rows.length,
    singular: estimate.singular,
    estimate,
    edges,
    stability,
  };
}

// re-export for callers/tests that want the raw re-roll helper
export { nextSeed };
