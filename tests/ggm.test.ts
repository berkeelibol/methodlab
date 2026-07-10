import { describe, it, expect } from 'vitest';
import {
  matInverse,
  cholesky,
  partialCorrelations,
  buildPrecision,
  structureEdges,
  sampleMVN,
  sampleCovariance,
  estimatePcor,
  generateGgm,
  ingestGgm,
  type GgmParams,
} from '../src/lib/stats/ggm';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function matMul(a: number[][], b: number[][]): number[][] {
  const n = a.length;
  const m = b[0].length;
  const k = b.length;
  const out = Array.from({ length: n }, () => new Array(m).fill(0));
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let t = 0; t < k; t++) s += a[i][t] * b[t][j];
      out[i][j] = s;
    }
  return out;
}
function transpose(a: number[][]): number[][] {
  return a[0].map((_, j) => a.map((row) => row[j]));
}
function maxAbsDiff(a: number[][], b: number[][]): number {
  let m = 0;
  for (let i = 0; i < a.length; i++)
    for (let j = 0; j < a[i].length; j++) m = Math.max(m, Math.abs(a[i][j] - b[i][j]));
  return m;
}

// ---------------------------------------------------------------------------
// (b) matrix inverse and Cholesky against hand-verifiable cases
// ---------------------------------------------------------------------------
describe('(b) matInverse against known inverses', () => {
  it('2x2 inverse', () => {
    // A = [[4,3],[6,3]], det = -6, A^-1 = [[-0.5,0.5],[1,-2/3]]
    const inv = matInverse([[4, 3], [6, 3]])!;
    expect(inv[0][0]).toBeCloseTo(-0.5, 12);
    expect(inv[0][1]).toBeCloseTo(0.5, 12);
    expect(inv[1][0]).toBeCloseTo(1, 12);
    expect(inv[1][1]).toBeCloseTo(-2 / 3, 12);
  });

  it('3x3 tridiagonal inverse (known closed form)', () => {
    // K = [[2,-1,0],[-1,2,-1],[0,-1,2]] has inverse
    // (1/4)[[3,2,1],[2,4,2],[1,2,3]]
    const K = [
      [2, -1, 0],
      [-1, 2, -1],
      [0, -1, 2],
    ];
    const inv = matInverse(K)!;
    const expected = [
      [3 / 4, 2 / 4, 1 / 4],
      [2 / 4, 4 / 4, 2 / 4],
      [1 / 4, 2 / 4, 3 / 4],
    ];
    expect(maxAbsDiff(inv, expected)).toBeLessThan(1e-12);
    // A * A^-1 = I
    expect(maxAbsDiff(matMul(K, inv), [[1, 0, 0], [0, 1, 0], [0, 0, 1]])).toBeLessThan(1e-12);
  });

  it('requires a pivot: returns null on a singular matrix', () => {
    // rows are linearly dependent
    expect(matInverse([[1, 2], [2, 4]])).toBeNull();
    expect(matInverse([[1, 1, 1], [2, 2, 2], [0, 1, 0]])).toBeNull();
  });

  it('partial pivoting handles a zero leading pivot', () => {
    // A = [[0,1],[1,0]] has a zero (0,0) entry; inverse is itself
    const inv = matInverse([[0, 1], [1, 0]])!;
    expect(maxAbsDiff(inv, [[0, 1], [1, 0]])).toBeLessThan(1e-12);
  });
});

describe('(b) cholesky against known factors', () => {
  it('2x2 Cholesky matches the hand factor', () => {
    // A = [[4,2],[2,3]] -> L = [[2,0],[1,sqrt(2)]]
    const L = cholesky([[4, 2], [2, 3]])!;
    expect(L[0][0]).toBeCloseTo(2, 12);
    expect(L[0][1]).toBe(0);
    expect(L[1][0]).toBeCloseTo(1, 12);
    expect(L[1][1]).toBeCloseTo(Math.sqrt(2), 12);
  });

  it('L L^T reconstructs an SPD matrix to 1e-12', () => {
    const A = [
      [4, 12, -16],
      [12, 37, -43],
      [-16, -43, 98],
    ]; // classic SPD example; L = [[2,0,0],[6,1,0],[-8,5,3]]
    const L = cholesky(A)!;
    expect(L[0][0]).toBeCloseTo(2, 12);
    expect(L[1][0]).toBeCloseTo(6, 12);
    expect(L[2][0]).toBeCloseTo(-8, 12);
    expect(L[2][1]).toBeCloseTo(5, 12);
    expect(L[2][2]).toBeCloseTo(3, 12);
    expect(maxAbsDiff(matMul(L, transpose(L)), A)).toBeLessThan(1e-12);
  });

  it('returns null when the matrix is not positive-definite', () => {
    expect(cholesky([[1, 2], [2, 1]])).toBeNull(); // indefinite
    expect(cholesky([[0, 0], [0, 0]])).toBeNull();
  });

  it('buildPrecision matrices are SPD (Cholesky succeeds)', () => {
    for (const structure of ['chain', 'hub', 'empty'] as const) {
      for (const p of [4, 6, 8]) {
        const K = buildPrecision(structure, p, 0.5);
        expect(cholesky(K)).not.toBeNull();
      }
    }
  });
});

// ---------------------------------------------------------------------------
// (a) partial-correlation formula vs precision matrix, exact on hand cases
// ---------------------------------------------------------------------------
describe('(a) partial correlations from the precision matrix', () => {
  it('2x2: pcor = -K01/sqrt(K00 K11)', () => {
    const P = partialCorrelations([[2, -1], [-1, 2]]);
    expect(P[0][1]).toBeCloseTo(0.5, 12);
    expect(P[1][0]).toBeCloseTo(0.5, 12);
    expect(P[0][0]).toBe(1);
  });

  it('3x3 chain precision: adjacent 0.5, non-adjacent exactly 0', () => {
    const K = [
      [2, -1, 0],
      [-1, 2, -1],
      [0, -1, 2],
    ];
    const P = partialCorrelations(K);
    expect(P[0][1]).toBeCloseTo(0.5, 12);
    expect(P[1][2]).toBeCloseTo(0.5, 12);
    expect(P[0][2]).toBe(0); // K02 = 0 -> conditional independence
  });

  it('sign flips: a POSITIVE off-diagonal gives a NEGATIVE partial correlation', () => {
    const P = partialCorrelations([[2, 1], [1, 2]]);
    expect(P[0][1]).toBeCloseTo(-0.5, 12);
  });

  it('buildPrecision yields alternating-sign edges and true-zero non-edges', () => {
    // chain p=3, strength 0.4: edge0 (0-1) negative K -> +pcor, edge1 (1-2) +K -> -pcor
    const K = buildPrecision('chain', 3, 0.4);
    const P = partialCorrelations(K);
    expect(P[0][1]).toBeGreaterThan(0);
    expect(P[1][2]).toBeLessThan(0);
    expect(P[0][2]).toBe(0); // non-adjacent -> true zero
    // magnitude check: pcor01 = 0.4 / sqrt(1.4 * 1.8)
    expect(P[0][1]).toBeCloseTo(0.4 / Math.sqrt(1.4 * 1.8), 12);
  });

  it('empty structure has an all-zero off-diagonal partial-correlation matrix', () => {
    const K = buildPrecision('empty', 6, 0.4);
    const P = partialCorrelations(K);
    for (let i = 0; i < 6; i++)
      for (let j = i + 1; j < 6; j++) expect(P[i][j]).toBe(0);
    expect(structureEdges('empty', 6).length).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// (c) empirical covariance of generated data -> K^{-1} at large n
// ---------------------------------------------------------------------------
describe('(c) empirical covariance -> Sigma = K^{-1}, and inv(S) -> K', () => {
  it('sample covariance matches Sigma and its inverse matches K at large n', () => {
    const K = buildPrecision('chain', 5, 0.4);
    const Sigma = matInverse(K)!;
    const L = cholesky(Sigma)!;
    const data = sampleMVN(L, 40000, 20260710);
    const S = sampleCovariance(data);
    expect(maxAbsDiff(S, Sigma)).toBeLessThan(0.05);
    const Khat = matInverse(S)!;
    expect(maxAbsDiff(Khat, K)).toBeLessThan(0.08);
  });
});

// ---------------------------------------------------------------------------
// (d) estimated partial correlations -> true partial correlations at large n;
//     true-zero edges -> ~0
// ---------------------------------------------------------------------------
describe('(d) estimated pcor -> true pcor at large n', () => {
  it('hub network: structural edges recovered, non-edges near zero', () => {
    const p: GgmParams = { nodes: 6, n: 40000, structure: 'hub', strength: 0.35 };
    const r = generateGgm(p, 13579);
    expect(r.singular).toBe(false);
    for (const e of r.edges) {
      expect(Math.abs(e.estP - e.trueP)).toBeLessThan(0.03);
      if (Math.abs(e.trueP) < 1e-9) expect(Math.abs(e.estP)).toBeLessThan(0.03);
    }
    expect(r.mae).toBeLessThan(0.02);
    expect(r.falseEdges).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// (e) empty-network preset: all estimated |pcor| small at large n
// ---------------------------------------------------------------------------
describe('(e) empty network: independence recovered', () => {
  it('all estimated partial correlations are small at large n', () => {
    const p: GgmParams = { nodes: 6, n: 40000, structure: 'empty', strength: 0.4 };
    const r = generateGgm(p, 2468);
    for (const e of r.edges) expect(Math.abs(e.estP)).toBeLessThan(0.03);
    expect(r.falseEdges).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// (f) determinism
// ---------------------------------------------------------------------------
describe('(f) determinism', () => {
  const p: GgmParams = { nodes: 6, n: 200, structure: 'chain', strength: 0.4 };
  it('same params + seed -> identical data, edges, and stability', () => {
    const a = generateGgm(p, 777);
    const b = generateGgm(p, 777);
    expect(a.data).toEqual(b.data);
    expect(a.edges.map((e) => e.estP)).toEqual(b.edges.map((e) => e.estP));
    expect(a.stability.map((s) => s.values)).toEqual(b.stability.map((s) => s.values));
    expect(a.mae).toBe(b.mae);
  });
  it('different seeds -> different data', () => {
    const a = generateGgm(p, 1);
    const b = generateGgm(p, 2);
    expect(a.data).not.toEqual(b.data);
  });
});

// ---------------------------------------------------------------------------
// (g) sample covariance is singular when n <= p -> warning path
// ---------------------------------------------------------------------------
describe('(g) singularity at small n', () => {
  it('n <= p -> singular estimate; n > p -> estimable', () => {
    const base: GgmParams = { nodes: 6, n: 6, structure: 'chain', strength: 0.4 };
    // n = p: centered rank <= n-1 < p -> singular
    expect(generateGgm({ ...base, n: 6 }, 42).singular).toBe(true);
    expect(generateGgm({ ...base, n: 4 }, 42).singular).toBe(true);
    // n > p: estimable
    const ok = generateGgm({ ...base, n: 20 }, 42);
    expect(ok.singular).toBe(false);
    expect(ok.estimate.pcor).not.toBeNull();
  });

  it('estimatePcor flags a singular covariance directly', () => {
    const K = buildPrecision('chain', 5, 0.4);
    const L = cholesky(matInverse(K)!)!;
    const data = sampleMVN(L, 5, 99); // n = p = 5
    const est = estimatePcor(data);
    expect(est.singular).toBe(true);
    expect(est.pcor).toBeNull();
  });

  it('the tiny-n preset (n=8, p=6) is unstable but estimable', () => {
    const r = generateGgm({ nodes: 6, n: 8, structure: 'chain', strength: 0.4 }, 12345);
    expect(r.singular).toBe(false);
    // instability: at least one structural edge's re-roll spread is large
    const spreads = r.stability
      .filter((s) => Math.abs(s.trueP) > 1e-9)
      .map((s) => {
        const v = s.values.filter(Number.isFinite);
        return Math.max(...v) - Math.min(...v);
      });
    expect(Math.max(...spreads)).toBeGreaterThan(0.3);
  });
});

// ---------------------------------------------------------------------------
// upload path
// ---------------------------------------------------------------------------
describe('ingestGgm upload path', () => {
  const items = ['v1', 'v2', 'v3', 'v4'];

  it('drops incomplete / non-numeric rows with a count and estimates', () => {
    const rows: Record<string, unknown>[] = [];
    // 20 complete rows (linearly independent columns -> full rank)
    for (let t = 0; t < 20; t++)
      rows.push({
        v1: Math.sin(t),
        v2: Math.cos(t),
        v3: Math.sin(2 * t + 1),
        v4: Math.cos(3 * t + 0.5),
      });
    // 2 incomplete rows
    rows.push({ v1: 1, v2: '', v3: 2, v4: 3 });
    rows.push({ v1: 'x', v2: 1, v3: 2, v4: 3 });
    const u = ingestGgm(rows, items);
    expect(u.totalCount).toBe(22);
    expect(u.n).toBe(20);
    expect(u.droppedCount).toBe(2);
    expect(u.singular).toBe(false);
    expect(u.edges.length).toBe(6); // C(4,2)
    expect(u.stability.length).toBe(6);
  });

  it('refuses (singular) when n <= p', () => {
    const rows: Record<string, unknown>[] = [];
    for (let t = 0; t < 4; t++) rows.push({ v1: t, v2: t + 1, v3: t * 2, v4: t - 1 });
    const u = ingestGgm(rows, items); // n = 4 = p
    expect(u.singular).toBe(true);
    expect(u.estimate).toBeNull();
    expect(u.edges.length).toBe(0);
  });

  it('is deterministic in its seed (bootstrap strip reproducible)', () => {
    const rows: Record<string, unknown>[] = [];
    for (let t = 0; t < 30; t++)
      rows.push({ v1: Math.sin(t), v2: Math.cos(t), v3: t % 5, v4: (t * 7) % 3 });
    const a = ingestGgm(rows, items, 555);
    const b = ingestGgm(rows, items, 555);
    expect(a.stability.map((s) => s.values)).toEqual(b.stability.map((s) => s.values));
  });
});
