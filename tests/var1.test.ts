import { describe, it, expect } from 'vitest';
import {
  generate,
  estimateSeries,
  estimatePersonA,
  spectralRadius,
  isStationary,
  lyapunovGamma0,
  matMul,
  ingestVar,
  type Var1Params,
  type Mat2,
  type VarLongRow,
} from '../src/lib/stats/var1';

const base: Var1Params = {
  a11: 0.4,
  a22: 0.4,
  a12: 0.2,
  a21: 0.0,
  rho: 0.2,
  timePoints: 50,
  persons: 20,
  tau: 1,
};

function maxAbsDiff(A: Mat2, B: Mat2): number {
  let m = 0;
  for (let i = 0; i < 2; i++)
    for (let j = 0; j < 2; j++) m = Math.max(m, Math.abs(A[i][j] - B[i][j]));
  return m;
}

// ---------------------------------------------------------------------------
// (f) spectral radius on hand-computed cases
// ---------------------------------------------------------------------------
describe('spectral radius (hand cases)', () => {
  it('diagonal matrix -> largest |diagonal|', () => {
    expect(spectralRadius([[0.5, 0], [0, 0.3]])).toBeCloseTo(0.5, 12);
  });
  it('anti-diagonal [[0,0.8],[0.8,0]] -> 0.8', () => {
    expect(spectralRadius([[0, 0.8], [0.8, 0]])).toBeCloseTo(0.8, 12);
  });
  it('triangular -> largest diagonal eigenvalue', () => {
    expect(spectralRadius([[0.6, 0.5], [0, 0.3]])).toBeCloseTo(0.6, 12);
  });
  it('complex conjugate pair -> sqrt(det)', () => {
    // A = [[0.4,0.5],[-0.5,0.4]] : eigenvalues 0.4 ± 0.5i, modulus sqrt(0.41)
    expect(spectralRadius([[0.4, 0.5], [-0.5, 0.4]])).toBeCloseTo(Math.sqrt(0.41), 12);
  });
  it('feedback [[0.35,0.25],[0.25,0.35]] -> 0.6', () => {
    expect(spectralRadius([[0.35, 0.25], [0.25, 0.35]])).toBeCloseTo(0.6, 12);
  });
  it('isStationary flags the boundary', () => {
    expect(isStationary([[0.9, 0], [0, 0.9]])).toBe(true);
    expect(isStationary([[1.0, 0], [0, 0.5]])).toBe(false);
    expect(isStationary([[0.7, 0.5], [0.5, 0.7]])).toBe(false); // eig 1.2
  });
});

// ---------------------------------------------------------------------------
// Lyapunov Gamma0 closed form
// ---------------------------------------------------------------------------
describe('Lyapunov Gamma0 solves Gamma0 = A Gamma0 A^T + Sigma', () => {
  it('reconstruction residual is ~0', () => {
    const A: Mat2 = [[0.5, 0.2], [-0.1, 0.4]];
    const Sigma: Mat2 = [[1, 0.3], [0.3, 1]];
    const G = lyapunovGamma0(A, Sigma)!;
    // A G A^T + Sigma should equal G
    const AG = matMul(A, G);
    const AGAt = matMul(AG, [[A[0][0], A[1][0]], [A[0][1], A[1][1]]]);
    const recon: Mat2 = [
      [AGAt[0][0] + Sigma[0][0], AGAt[0][1] + Sigma[0][1]],
      [AGAt[1][0] + Sigma[1][0], AGAt[1][1] + Sigma[1][1]],
    ];
    expect(maxAbsDiff(recon, G)).toBeLessThan(1e-10);
  });

  it('decoupled AR(1) diagonal has the closed-form marginal variance', () => {
    // A = 0.5 I, Sigma = [[1,rho],[rho,1]] -> g11 = 1/(1-0.25), g12 = rho/(1-0.25)
    const A: Mat2 = [[0.5, 0], [0, 0.5]];
    const rho = 0.3;
    const G = lyapunovGamma0(A, [[1, rho], [rho, 1]])!;
    expect(G[0][0]).toBeCloseTo(1 / (1 - 0.25), 10);
    expect(G[1][1]).toBeCloseTo(1 / (1 - 0.25), 10);
    expect(G[0][1]).toBeCloseTo(rho / (1 - 0.25), 10);
  });

  it('returns null for a non-stationary A', () => {
    expect(lyapunovGamma0([[1.1, 0], [0, 0.5]], [[1, 0], [0, 1]])).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// (a) stationary covariance ~ long-run empirical covariance
// ---------------------------------------------------------------------------
describe('empirical Gamma0 ~ Lyapunov Gamma0 (long run)', () => {
  it('one long series matches the closed form', () => {
    const p: Var1Params = { a11: 0.5, a22: 0.4, a12: 0.2, a21: -0.1, rho: 0.3, timePoints: 60000, persons: 1, tau: 0 };
    const r = generate(p, 2024);
    const G = r.Gamma0!;
    expect(maxAbsDiff(r.estimate.empGamma0, G)).toBeLessThan(0.06);
  });
});

// ---------------------------------------------------------------------------
// (b) empirical lag-1 cross-covariance ~ A * Gamma0
// ---------------------------------------------------------------------------
describe('empirical Gamma1 ~ A * Gamma0', () => {
  it('lag-1 cross-covariance matches A*Gamma0', () => {
    const p: Var1Params = { a11: 0.5, a22: 0.3, a12: 0.25, a21: 0.1, rho: 0.2, timePoints: 60000, persons: 1, tau: 0 };
    const r = generate(p, 909);
    const AG = matMul(r.A, r.Gamma0!);
    expect(maxAbsDiff(r.estimate.empGamma1, AG)).toBeLessThan(0.06);
  });
});

// ---------------------------------------------------------------------------
// (c) a12=a21=0 -> cross-lags ~0 and margins reproduce AR(1) (ACF(1) ~ a11)
// ---------------------------------------------------------------------------
describe('no spillover: cross-lags vanish, margins are AR(1)', () => {
  const p: Var1Params = { a11: 0.6, a22: 0.4, a12: 0, a21: 0, rho: 0, timePoints: 40000, persons: 1, tau: 0 };
  const r = generate(p, 4321);

  it('estimated cross-lags are near zero', () => {
    const a = r.estimate.meanA;
    expect(Math.abs(a[0][1])).toBeLessThan(0.02);
    expect(Math.abs(a[1][0])).toBeLessThan(0.02);
  });

  it('estimated inertia recovers a11, a22', () => {
    expect(r.estimate.meanA[0][0]).toBeCloseTo(0.6, 1);
    expect(r.estimate.meanA[1][1]).toBeCloseTo(0.4, 1);
  });

  it('lag-1 autocorrelation of each margin ~ its inertia', () => {
    // crossCorr1 diagonal is the lag-1 autocorrelation of each variable
    expect(r.estimate.crossCorr1[0][0]).toBeCloseTo(0.6, 1);
    expect(r.estimate.crossCorr1[1][1]).toBeCloseTo(0.4, 1);
    // off-diagonal lag-1 cross-correlation ~ 0 with no spillover and rho=0
    expect(Math.abs(r.estimate.crossCorr1[0][1])).toBeLessThan(0.03);
    expect(Math.abs(r.estimate.crossCorr1[1][0])).toBeLessThan(0.03);
  });
});

// ---------------------------------------------------------------------------
// (d) OLS -> A at large T, biased toward 0 at small T
// ---------------------------------------------------------------------------
describe('OLS convergence and small-T bias', () => {
  const A: Mat2 = [[0.5, 0.3], [0.0, 0.5]];
  const mk = (T: number, seed: number) =>
    generate({ a11: 0.5, a22: 0.5, a12: 0.3, a21: 0, rho: 0.2, timePoints: T, persons: 300, tau: 0.5 }, seed);

  it('converges to true A at large T', () => {
    const r = mk(600, 111);
    expect(maxAbsDiff(r.estimate.meanA, A)).toBeLessThan(0.03);
  });

  it('inertia (own-lag) terms are attenuated toward 0 at small T', () => {
    // The Nickell-type small-T bias attenuates the OWN-lag (inertia) terms; the
    // cross-lag terms are NOT reliably attenuated (see the DEVLOG note), so this
    // test only asserts the robust inertia attenuation.
    const small = mk(10, 111);
    expect(small.estimate.meanA[0][0]).toBeLessThan(0.5 - 0.05); // a11 < 0.45
    expect(small.estimate.meanA[1][1]).toBeLessThan(0.5 - 0.05); // a22 < 0.45
  });

  it('inertia bias shrinks as T grows', () => {
    const small = mk(10, 222).estimate.meanA[0][0];
    const large = mk(400, 222).estimate.meanA[0][0];
    expect(0.5 - small).toBeGreaterThan(0.5 - large);
    expect(large).toBeLessThanOrEqual(0.5 + 0.03);
  });
});

// ---------------------------------------------------------------------------
// (e) determinism
// ---------------------------------------------------------------------------
describe('determinism', () => {
  it('same params + seed -> identical series and estimate', () => {
    const a = generate(base, 777);
    const b = generate(base, 777);
    expect(a.series.map((s) => s.x1)).toEqual(b.series.map((s) => s.x1));
    expect(a.series.map((s) => s.x2)).toEqual(b.series.map((s) => s.x2));
    expect(a.estimate.meanA).toEqual(b.estimate.meanA);
  });

  it('different seeds -> different series', () => {
    const a = generate(base, 1);
    const b = generate(base, 2);
    expect(a.series[0].x1).not.toEqual(b.series[0].x1);
  });
});

// ---------------------------------------------------------------------------
// non-stationary generation flag
// ---------------------------------------------------------------------------
describe('non-stationary region', () => {
  it('flags non-stationary A and returns null Gamma0', () => {
    const r = generate({ a11: 0.9, a22: 0.9, a12: 0.5, a21: 0.5, rho: 0, timePoints: 20, persons: 3, tau: 0 }, 5);
    expect(r.stationary).toBe(false);
    expect(r.spectralRadius).toBeGreaterThanOrEqual(1);
    expect(r.Gamma0).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// estimatePersonA edge cases
// ---------------------------------------------------------------------------
describe('estimatePersonA edge cases', () => {
  it('returns null for a too-short series', () => {
    expect(estimatePersonA([1, 2, 3], [1, 2, 3])).toBeNull();
  });
  it('returns null for a constant (degenerate) predictor', () => {
    expect(estimatePersonA([1, 1, 1, 1, 1], [2, 2, 2, 2, 2])).toBeNull();
  });
  it('estimateSeries reports nFinite and pooled mean over finite A-hats only', () => {
    const good = generate({ a11: 0.5, a22: 0.5, a12: 0, a21: 0, rho: 0, timePoints: 200, persons: 1, tau: 0 }, 3).series[0];
    const est = estimateSeries([
      { x1: good.x1, x2: good.x2 },
      { x1: [1, 1, 1, 1, 1], x2: [2, 2, 2, 2, 2] }, // degenerate -> null
    ]);
    expect(est.aHats.length).toBe(2);
    expect(est.aHats[1]).toBeNull();
    expect(est.nFinite).toBe(1);
    expect(Number.isFinite(est.meanA[0][0])).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// ingestVar upload path
// ---------------------------------------------------------------------------
describe('ingestVar upload path', () => {
  const rows: VarLongRow[] = [];
  // person A: 6 observations, out of time order
  [
    [3, 12, 22],
    [1, 10, 20],
    [2, 11, 21],
    [5, 14, 24],
    [4, 13, 23],
    [6, 15, 25],
  ].forEach(([t, x, y]) => rows.push({ id: 'A', time: t, x, y }));
  // person B: only 3 observations -> dropped (< MIN_SERIES_LENGTH = 5)
  [
    [1, 1, 1],
    [2, 2, 2],
    [3, 3, 3],
  ].forEach(([t, x, y]) => rows.push({ id: 'B', time: t, x, y }));

  it('sorts within person and keeps long-enough persons', () => {
    const res = ingestVar(rows);
    expect(res.keptCount).toBe(1);
    expect(res.droppedCount).toBe(1);
    expect(res.totalCount).toBe(2);
    expect(res.persons[0].id).toBe('A');
    expect(res.persons[0].x1).toEqual([10, 11, 12, 13, 14, 15]);
    expect(res.persons[0].x2).toEqual([20, 21, 22, 23, 24, 25]);
  });

  it('respects a custom minimum length', () => {
    const res = ingestVar(rows, 3);
    expect(res.keptCount).toBe(2);
    expect(res.droppedCount).toBe(0);
  });

  it('drops rows with any non-finite field', () => {
    const noisy: VarLongRow[] = [
      { id: 'X', time: 1, x: 1, y: 1 },
      { id: 'X', time: 2, x: NaN, y: 2 },
      { id: 'X', time: 3, x: 3, y: 3 },
      { id: 'X', time: 4, x: 4, y: 4 },
      { id: 'X', time: 5, x: 5, y: 5 },
      { id: 'X', time: 6, x: 6, y: 6 },
    ];
    const res = ingestVar(noisy);
    expect(res.persons[0].x1).toEqual([1, 3, 4, 5, 6]);
  });

  it('estimate is null when no person is long enough', () => {
    const res = ingestVar([
      { id: 'A', time: 1, x: 1, y: 1 },
      { id: 'A', time: 2, x: 2, y: 2 },
    ]);
    expect(res.estimate).toBeNull();
    expect(res.keptCount).toBe(0);
  });
});
