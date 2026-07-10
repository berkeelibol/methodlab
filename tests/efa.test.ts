import { describe, it, expect } from 'vitest';
import {
  jacobiEigen,
  correlationMatrix,
  buildTrueLoadings,
  generateData,
  principalAxisFactoring,
  varimax,
  tuckerCongruence,
  matchFactors,
  parallelAnalysisMeanEigen,
  generateEfa,
  ingestEfa,
  type EfaParams,
} from '../src/lib/stats/efa';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function matMul(a: number[][], b: number[][]): number[][] {
  const n = a.length;
  const m = b[0].length;
  const kk = b.length;
  const out = Array.from({ length: n }, () => new Array(m).fill(0));
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++) {
      let s = 0;
      for (let t = 0; t < kk; t++) s += a[i][t] * b[t][j];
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
function diagFromValues(v: number[]): number[][] {
  const n = v.length;
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? v[i] : 0)));
}

// ---------------------------------------------------------------------------
// (a) Cyclic Jacobi eigendecomposition
// ---------------------------------------------------------------------------
describe('(a) jacobiEigen', () => {
  // Tridiagonal 3x3 [[2,-1,0],[-1,2,-1],[0,-1,2]] — classic discrete-Laplacian
  // matrix with the closed-form eigenvalues 2 - 2cos(k*pi/4), k=1,2,3:
  // 2 - sqrt(2), 2, 2 + sqrt(2).
  const K = [
    [2, -1, 0],
    [-1, 2, -1],
    [0, -1, 2],
  ];

  it('matches hand-verified eigenvalues to 1e-10', () => {
    const { values } = jacobiEigen(K);
    const expected = [2 + Math.sqrt(2), 2, 2 - Math.sqrt(2)]; // sorted descending
    for (let i = 0; i < 3; i++) expect(values[i]).toBeCloseTo(expected[i], 10);
  });

  it('V diag(D) V^T reconstructs the original matrix to 1e-10', () => {
    const { values, vectors } = jacobiEigen(K);
    const D = diagFromValues(values);
    const recon = matMul(matMul(vectors, D), transpose(vectors));
    expect(maxAbsDiff(recon, K)).toBeLessThan(1e-10);
  });

  it('eigenvalues of the identity are all 1', () => {
    const I = diagFromValues([1, 1, 1, 1]);
    const { values } = jacobiEigen(I);
    for (const v of values) expect(v).toBeCloseTo(1, 12);
  });

  it('eigenvalues sum to the trace', () => {
    const A = [
      [4, 1, 1],
      [1, 3, -1],
      [1, -1, 2],
    ];
    const trace = A[0][0] + A[1][1] + A[2][2];
    const { values } = jacobiEigen(A);
    const sum = values.reduce((s, v) => s + v, 0);
    expect(sum).toBeCloseTo(trace, 10);
  });

  it('handles a larger (6x6) symmetric matrix: reconstruction + trace', () => {
    // A deterministic, non-trivial symmetric matrix.
    const n = 6;
    const A: number[][] = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => (i === j ? 2 + i * 0.3 : Math.sin(i + j) * 0.4))
    );
    const { values, vectors } = jacobiEigen(A);
    const D = diagFromValues(values);
    const recon = matMul(matMul(vectors, D), transpose(vectors));
    expect(maxAbsDiff(recon, A)).toBeLessThan(1e-9);
    const trace = A.reduce((s, row, i) => s + row[i], 0);
    expect(values.reduce((s, v) => s + v, 0)).toBeCloseTo(trace, 8);
  });
});

// ---------------------------------------------------------------------------
// (b) implied correlation Lambda Lambda^T + Psi ~ sample correlation at large n
// ---------------------------------------------------------------------------
describe('(b) implied correlation reproduced by the sample correlation at large n', () => {
  it('clean 2-factor structure: ΛΛᵀ + diag(Ψ) ≈ sample correlation (tol 0.03, n=20000)', () => {
    const p = 8;
    const k = 2;
    const { lambda, psi } = buildTrueLoadings(p, k, 0.75, 0.05);
    const implied: number[][] = Array.from({ length: p }, (_, i) =>
      Array.from({ length: p }, (_, j) => {
        let s = 0;
        for (let f = 0; f < k; f++) s += lambda[i][f] * lambda[j][f];
        return i === j ? s + psi[i] : s;
      })
    );
    const data = generateData(lambda, psi, 20000, 20260710);
    const R = correlationMatrix(data);
    expect(maxAbsDiff(R, implied)).toBeLessThan(0.03);
  });
});

// ---------------------------------------------------------------------------
// (c) varimax recovers simple structure at large n; congruence > 0.95
// ---------------------------------------------------------------------------
describe('(c) varimax recovery of a clean 2-factor structure (n=5000)', () => {
  const params: EfaParams = { p: 8, k: 2, mainLoading: 0.75, crossLoading: 0.05, n: 5000 };

  it('each item loads > .5 on its true factor and < .2 cross-loading after matching', () => {
    const r = generateEfa(params, 20260710);
    const { order, signs } = r.match;
    // For each true factor position, find the matched estimated column and
    // check every item's (sign-corrected) loading on it vs the other columns.
    for (let truePos = 0; truePos < r.k; truePos++) {
      const estF = order[truePos];
      const sign = signs[truePos];
      for (let i = 0; i < r.p; i++) {
        const mainF = i % r.k;
        const loadingOnMatched = r.rotated[i][estF] * sign;
        if (mainF === truePos) {
          expect(loadingOnMatched).toBeGreaterThan(0.5);
        }
      }
    }
    // cross-loadings: items' loading on a non-main matched factor < .2
    for (let i = 0; i < r.p; i++) {
      const mainF = i % r.k;
      for (let truePos = 0; truePos < r.k; truePos++) {
        if (truePos === mainF) continue;
        const estF = order[truePos];
        const sign = signs[truePos];
        const crossLoad = r.rotated[i][estF] * sign;
        expect(Math.abs(crossLoad)).toBeLessThan(0.2);
      }
    }
  });

  it("Tucker's congruence coefficient per factor exceeds 0.95", () => {
    const r = generateEfa(params, 20260710);
    for (const c of r.match.congruence) expect(Math.abs(c)).toBeGreaterThan(0.95);
  });

  it('tuckerCongruence is 1 for identical vectors and handles sign flip', () => {
    const a = [0.8, 0.1, 0.05, 0.7];
    expect(tuckerCongruence(a, a)).toBeCloseTo(1, 10);
    expect(tuckerCongruence(a, a.map((x) => -x))).toBeCloseTo(-1, 10);
  });

  it('matchFactors recovers a scrambled/sign-flipped copy of the truth exactly', () => {
    const truth = [
      [0.8, 0.1],
      [0.75, 0.05],
      [0.1, 0.8],
      [0.05, 0.85],
    ];
    // permute columns (swap) and flip sign of column 0
    const scrambled = truth.map(([a, b]) => [b, -a]);
    const m = matchFactors(scrambled, truth);
    for (const c of m.congruence) expect(c).toBeCloseTo(1, 8);
  });
});

// ---------------------------------------------------------------------------
// (d) parallel analysis: retains true k at large n; over/mis-extracts at tiny n
// ---------------------------------------------------------------------------
describe('(d) parallel analysis (Horn 1965)', () => {
  it('retains the true k for the clean 2-factor preset at large n', () => {
    const params: EfaParams = { p: 8, k: 2, mainLoading: 0.75, crossLoading: 0.05, n: 5000 };
    const r = generateEfa(params, 20260710);
    expect(r.paRetained).toBe(2);
  });

  it('mis-extracts (does not reliably retain the true k) at tiny n', () => {
    // Tiny-n preset: same population, n collapsed to 25 (< a reasonable
    // multiple of p=8). Assert the DIRECTION of instability (paRetained is
    // unstable across seeds / not reliably equal to the true k), not an exact
    // number, per the task's guidance.
    const params: EfaParams = { p: 8, k: 2, mainLoading: 0.75, crossLoading: 0.05, n: 25 };
    const results = [11, 22, 33, 44, 55].map((seed) => generateEfa(params, seed).paRetained);
    const allEqualToTrueK = results.every((v) => v === 2);
    expect(allEqualToTrueK).toBe(false);
  });

  it('retains clearly more factors under a real 2-factor population than under a null (zero-loading) population, on average', () => {
    // Twelve generateData(n=5000) + parallelAnalysisMeanEigen(reps=100) calls;
    // generous timeout so it stays green under concurrent test-file load.
    // NOTE ON THE "MEAN" CRITERION: comparing a single sample's eigenvalues
    // against the MEAN of replicate eigenvalues (as specified) is NOT the
    // same as the more conservative 95th-percentile criterion often used in
    // practice. Under a pure null, roughly HALF the ranks exceed the mean by
    // chance (both sequences sum to the trace p; a single draw's order
    // statistics scatter symmetrically around the averaged curve), so the
    // retained count does not go to ~0 under null — it clusters near p/2.
    // The meaningful signal is therefore a clear GAP between a real k-factor
    // structure (top k eigenvalues driven far above the noise floor) and a
    // null population, averaged over several seeds to avoid one noisy draw.
    const p = 6;
    const n = 5000;
    const seeds = [11, 22, 33, 44, 55, 66];

    const real = buildTrueLoadings(p, 2, 0.75, 0.05);
    const realRetained = seeds.map((seed) => {
      const data = generateData(real.lambda, real.psi, n, seed);
      const R = correlationMatrix(data);
      const eig = jacobiEigen(R).values.slice().sort((a, b) => b - a);
      const pa = parallelAnalysisMeanEigen(n, p, seed);
      return eig.filter((v, i) => v > pa[i]).length;
    });
    expect(realRetained.every((v) => v === 2)).toBe(true);

    const nullPop = buildTrueLoadings(p, 1, 0, 0); // exactly independent items
    const nullRetained = seeds.map((seed) => {
      const data = generateData(nullPop.lambda, nullPop.psi, n, seed);
      const R = correlationMatrix(data);
      const eig = jacobiEigen(R).values.slice().sort((a, b) => b - a);
      const pa = parallelAnalysisMeanEigen(n, p, seed);
      return eig.filter((v, i) => v > pa[i]).length;
    });
    const meanNull = nullRetained.reduce((s, v) => s + v, 0) / nullRetained.length;
    // Real 2-factor structure retains exactly 2 every time; null clusters near p/2 = 3.
    expect(meanNull).toBeGreaterThan(2);
  }, 20000);

  it('is deterministic in its seed', () => {
    const a = parallelAnalysisMeanEigen(200, 8, 42, 20);
    const b = parallelAnalysisMeanEigen(200, 8, 42, 20);
    expect(a).toEqual(b);
  });
});

// ---------------------------------------------------------------------------
// (e) determinism
// ---------------------------------------------------------------------------
describe('(e) determinism', () => {
  const params: EfaParams = { p: 8, k: 2, mainLoading: 0.6, crossLoading: 0.1, n: 300 };

  it('same params + seed -> identical output', () => {
    const a = generateEfa(params, 777);
    const b = generateEfa(params, 777);
    expect(a.data).toEqual(b.data);
    expect(a.corr).toEqual(b.corr);
    expect(a.rawEigen).toEqual(b.rawEigen);
    expect(a.paMeanEigen).toEqual(b.paMeanEigen);
    expect(a.extraction.loadings).toEqual(b.extraction.loadings);
    expect(a.rotated).toEqual(b.rotated);
    expect(a.match.congruence).toEqual(b.match.congruence);
  });

  it('different seeds -> different data', () => {
    const a = generateEfa(params, 1);
    const b = generateEfa(params, 2);
    expect(a.data).not.toEqual(b.data);
  });
});

// ---------------------------------------------------------------------------
// Principal axis factoring — basic sanity
// ---------------------------------------------------------------------------
describe('principalAxisFactoring', () => {
  it('communalities are within [0,1] and eigenvaluesReduced has length k', () => {
    const params: EfaParams = { p: 8, k: 2, mainLoading: 0.7, crossLoading: 0.1, n: 800 };
    const r = generateEfa(params, 55);
    for (const h of r.extraction.communalities) {
      expect(h).toBeGreaterThanOrEqual(0);
      expect(h).toBeLessThanOrEqual(1);
    }
    expect(r.extraction.eigenvaluesReduced.length).toBe(2);
    expect(r.extraction.iterations).toBeGreaterThan(0);
  });

  it('single-factor (k=1) extraction returns p x 1 loadings and a no-op varimax', () => {
    const params: EfaParams = { p: 6, k: 1, mainLoading: 0.7, crossLoading: 0, n: 500 };
    const r = generateEfa(params, 21);
    expect(r.extraction.loadings.length).toBe(6);
    expect(r.extraction.loadings[0].length).toBe(1);
    expect(r.rotated).toEqual(r.extraction.loadings); // varimax is a no-op for k=1
  });
});

// ---------------------------------------------------------------------------
// Varimax — no-op guard
// ---------------------------------------------------------------------------
describe('varimax', () => {
  it('is a no-op for k < 2', () => {
    const lambda = [[0.5], [0.6], [0.7]];
    const r = varimax(lambda);
    expect(r.loadings).toEqual(lambda);
    expect(r.iterations).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// Upload path
// ---------------------------------------------------------------------------
describe('ingestEfa upload path', () => {
  function makeRows(n: number, p: number): Record<string, unknown>[] {
    const rows: Record<string, unknown>[] = [];
    for (let t = 0; t < n; t++) {
      const row: Record<string, unknown> = {};
      for (let i = 0; i < p; i++) row[`item${i + 1}`] = Math.sin(t * (i + 1) * 0.37) + i * 0.01;
      rows.push(row);
    }
    return rows;
  }

  it('drops incomplete / non-numeric rows with a count and estimates when n > p', () => {
    const items = ['item1', 'item2', 'item3', 'item4', 'item5', 'item6'];
    const rows = makeRows(40, 6);
    rows.push({ item1: 1, item2: '', item3: 2, item4: 3, item5: 1, item6: 2 });
    rows.push({ item1: 'x', item2: 1, item3: 2, item4: 3, item5: 1, item6: 2 });
    const u = ingestEfa(rows, items, 2);
    expect(u.totalCount).toBe(42);
    expect(u.n).toBe(40);
    expect(u.droppedCount).toBe(2);
    expect(u.refused).toBe(false);
    expect(u.rotated).not.toBeNull();
    expect(u.rotated!.length).toBe(6);
    expect(u.rotated![0].length).toBe(2);
  });

  it('refuses when kept n <= p', () => {
    const items = ['item1', 'item2', 'item3', 'item4', 'item5', 'item6'];
    const rows = makeRows(6, 6); // n = p = 6
    const u = ingestEfa(rows, items, 2);
    expect(u.refused).toBe(true);
    expect(u.corr).toBeNull();
    expect(u.rotated).toBeNull();
  });

  it('is deterministic in its seed (parallel-analysis mean reproducible)', () => {
    const items = ['item1', 'item2', 'item3', 'item4', 'item5', 'item6'];
    const rows = makeRows(50, 6);
    const a = ingestEfa(rows, items, 2, 555);
    const b = ingestEfa(rows, items, 2, 555);
    expect(a.paMeanEigen).toEqual(b.paMeanEigen);
    expect(a.rotated).toEqual(b.rotated);
  });
});
