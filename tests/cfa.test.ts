import { describe, it, expect } from 'vitest';
import {
  impliedSigma,
  impliedLogDet,
  logDetViaCholesky,
  sampleCorrelation,
  nelderMead,
  fmlAt,
  fitOneFactor,
  generateCfa,
  ingestCfa,
  trueLoadingsFor,
  FACTOR_CORR,
  RESTARTS,
  type CfaParams,
} from '../src/lib/stats/cfa';
import { cholesky } from '../src/lib/stats/ggm';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function maxAbsDiff(a: number[][], b: number[][]): number {
  let m = 0;
  for (let i = 0; i < a.length; i++)
    for (let j = 0; j < a[i].length; j++) m = Math.max(m, Math.abs(a[i][j] - b[i][j]));
  return m;
}

/** Direct 3x3 determinant via cofactor expansion, for hand-checking impliedLogDet. */
function det3(a: number[][]): number {
  return (
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
    a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
    a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
  );
}

// ---------------------------------------------------------------------------
// (e) hand-checked helper correctness: impliedLogDet, logDetViaCholesky,
//     sampleCorrelation, nelderMead. matInverse/cholesky themselves are
//     already hand-checked in tests/ggm.test.ts and are reused here, not
//     duplicated.
// ---------------------------------------------------------------------------
describe('(e) hand-checked helper correctness', () => {
  it('impliedLogDet matches a direct cofactor-expansion determinant (p=3 hand case)', () => {
    const loadings = [0.5, 0.6, 0.4];
    const Sigma = impliedSigma(loadings);
    // Sigma = [[1,.30,.20],[.30,1,.24],[.20,.24,1]]
    expect(Sigma[0][1]).toBeCloseTo(0.3, 12);
    expect(Sigma[0][2]).toBeCloseTo(0.2, 12);
    expect(Sigma[1][2]).toBeCloseTo(0.24, 12);
    const directDet = det3(Sigma);
    // hand-computed: 1*(1-0.0576) - 0.3*(0.3-0.048) + 0.2*(0.072-0.2) = 0.9424 - 0.0756 - 0.0256 = 0.8412
    expect(directDet).toBeCloseTo(0.8412, 9);
    expect(Math.exp(impliedLogDet(loadings))).toBeCloseTo(directDet, 9);
  });

  it('impliedLogDet matrix-determinant-lemma matches det(D)*(1+theta^T D^-1 theta) directly', () => {
    const loadings = [0.7, 0.3, 0.5, 0.6];
    const D = loadings.map((l) => 1 - l * l);
    const detD = D.reduce((a, b) => a * b, 1);
    const quad = loadings.reduce((s, l, i) => s + (l * l) / D[i], 0);
    expect(impliedLogDet(loadings)).toBeCloseTo(Math.log(detD * (1 + quad)), 10);
  });

  it('logDetViaCholesky matches a known determinant (classic SPD example, det=36)', () => {
    // A = [[4,12,-16],[12,37,-43],[-16,-43,98]]; L=[[2,0,0],[6,1,0],[-8,5,3]] -> det(L)=6 -> det(A)=36
    const A = [
      [4, 12, -16],
      [12, 37, -43],
      [-16, -43, 98],
    ];
    expect(logDetViaCholesky(A)!).toBeCloseTo(Math.log(36), 9);
  });

  it('sampleCorrelation of a hand-built 3-column dataset matches a hand-computed correlation', () => {
    // x = [1,2,3,4], y = 2x exactly (r=1), z independent-ish fixed values.
    const data = [
      [1, 2, 5],
      [2, 4, 1],
      [3, 6, 8],
      [4, 8, 2],
    ];
    const R = sampleCorrelation(data);
    expect(R[0][1]).toBeCloseTo(1, 9); // y = 2x exactly -> r = 1
    expect(R[0][0]).toBe(1);
    // hand-computed corr(x,z): x=[1,2,3,4] mean 2.5, z=[5,1,8,2] mean 4
    // cov = ((1-2.5)(5-4)+(2-2.5)(1-4)+(3-2.5)(8-4)+(4-2.5)(2-4))/3
    //     = (-1.5*1 + -0.5*-3 + 0.5*4 + 1.5*-2)/3 = (-1.5+1.5+2-3)/3 = -1/3
    // sdx = sqrt(((1.5)^2+(.5)^2+(.5)^2+(1.5)^2)/3) = sqrt(5/3); sdz=sqrt(((1)^2+3^2+4^2+2^2)/3)=sqrt(30/3)=sqrt(10)
    const covXZ = -1 / 3;
    const sdX = Math.sqrt(5 / 3);
    const sdZ = Math.sqrt(10);
    expect(R[0][2]).toBeCloseTo(covXZ / (sdX * sdZ), 9);
  });

  it('nelderMead recovers the minimum of a known convex quadratic', () => {
    // f(x0,x1) = (x0-3)^2 + (x1+2)^2, minimum 0 at (3,-2)
    const f = (x: number[]) => (x[0] - 3) ** 2 + (x[1] + 2) ** 2;
    const res = nelderMead(f, [0, 0], { maxIter: 2000, tol: 1e-14 });
    expect(res.x[0]).toBeCloseTo(3, 4);
    expect(res.x[1]).toBeCloseTo(-2, 4);
    expect(res.fx).toBeLessThan(1e-6);
    expect(res.converged).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// (a) Nelder-Mead + F_ML recovers the true loadings at large n, correct spec
// ---------------------------------------------------------------------------
describe('(a) loading recovery at large n under correct one-factor specification', () => {
  it('fitted loadings are within 0.03 of the true loadings (n=8000, p=6, strength=0.65, seed=13579)', () => {
    const params: CfaParams = { items: 6, loadingStrength: 0.65, n: 8000, structure: 'one-factor' };
    const r = generateCfa(params, 13579);
    expect(r.singular).toBe(false);
    expect(r.fit).not.toBeNull();
    for (let i = 0; i < r.items; i++) {
      expect(Math.abs(r.fit!.loadings[i] - r.trueLoadings[i])).toBeLessThan(0.03);
    }
  });

  it('is robust across restarts (RESTARTS documented and > 1)', () => {
    expect(RESTARTS).toBeGreaterThan(1);
  });
});

// ---------------------------------------------------------------------------
// (b) at large n, correct spec: chi^2/df ~ 1, RMSEA ~ 0 (averaged over seeds
//     since a single seed is noisy)
// ---------------------------------------------------------------------------
describe('(b) chi^2/df and RMSEA at large n under correct specification', () => {
  it('averaged over 5 seeds, chi^2/df is close to 1 and RMSEA is close to 0 (n=5000, p=6)', () => {
    const params: CfaParams = { items: 6, loadingStrength: 0.7, n: 5000, structure: 'one-factor' };
    const seeds = [1, 2, 3, 4, 5];
    const ratios: number[] = [];
    const rmseas: number[] = [];
    for (const seed of seeds) {
      const r = generateCfa(params, seed * 1000 + 1);
      expect(r.fit).not.toBeNull();
      ratios.push(r.fit!.chiSq / r.fit!.df);
      rmseas.push(r.fit!.rmsea);
    }
    const meanRatio = ratios.reduce((a, b) => a + b, 0) / ratios.length;
    const meanRmsea = rmseas.reduce((a, b) => a + b, 0) / rmseas.length;
    // chi^2/df has expectation ~1 under correct specification; tolerate sampling noise
    expect(meanRatio).toBeGreaterThan(0.7);
    expect(meanRatio).toBeLessThan(1.4);
    expect(meanRmsea).toBeLessThan(0.03);
  });
});

// ---------------------------------------------------------------------------
// (c) two-factor-truth misspecification: chi^2/df clearly elevated, RMSEA
//     clearly elevated vs the correct-specification case
// ---------------------------------------------------------------------------
describe('(c) misspecification: elevated chi^2/df and RMSEA under two-factor truth', () => {
  it('chi^2/df > 2 under two-factor truth fit with one factor (n=5000, p=8)', () => {
    const params: CfaParams = { items: 8, loadingStrength: 0.7, n: 5000, structure: 'two-factor' };
    const r = generateCfa(params, 2468);
    expect(r.singular).toBe(false);
    expect(r.fit!.chiSq / r.fit!.df).toBeGreaterThan(2);
  });

  it('RMSEA under misspecification is clearly higher than under correct specification (same n, p, strength)', () => {
    const correct = generateCfa(
      { items: 8, loadingStrength: 0.7, n: 5000, structure: 'one-factor' },
      2468
    );
    const misspecified = generateCfa(
      { items: 8, loadingStrength: 0.7, n: 5000, structure: 'two-factor' },
      2468
    );
    expect(misspecified.fit!.rmsea).toBeGreaterThan(correct.fit!.rmsea + 0.05);
  });

  it('CFI/TLI are also degraded under misspecification', () => {
    const correct = generateCfa(
      { items: 8, loadingStrength: 0.7, n: 5000, structure: 'one-factor' },
      777
    );
    const misspecified = generateCfa(
      { items: 8, loadingStrength: 0.7, n: 5000, structure: 'two-factor' },
      777
    );
    expect(misspecified.fit!.cfi).toBeLessThan(correct.fit!.cfi);
    expect(misspecified.fit!.tli).toBeLessThan(correct.fit!.tli);
  });
});

// ---------------------------------------------------------------------------
// (d) determinism
// ---------------------------------------------------------------------------
describe('(d) determinism', () => {
  const params: CfaParams = { items: 6, loadingStrength: 0.6, n: 300, structure: 'one-factor' };
  it('same params + seed -> identical data, fit, and fit indices', () => {
    const a = generateCfa(params, 999);
    const b = generateCfa(params, 999);
    expect(a.data).toEqual(b.data);
    expect(a.fit!.loadings).toEqual(b.fit!.loadings);
    expect(a.fit!.chiSq).toBe(b.fit!.chiSq);
    expect(a.fit!.rmsea).toBe(b.fit!.rmsea);
    expect(a.fit!.cfi).toBe(b.fit!.cfi);
  });
  it('different seeds -> different data and (generally) different fit', () => {
    const a = generateCfa(params, 1);
    const b = generateCfa(params, 2);
    expect(a.data).not.toEqual(b.data);
  });
});

// ---------------------------------------------------------------------------
// Optimizer convergence report (not a folklore-precise assertion — reports
// whether the restarts reliably converge, per module instructions).
// ---------------------------------------------------------------------------
describe('optimizer convergence across presets', () => {
  it('the winning restart reports converged=true across a battery of params/seeds', () => {
    const battery: [CfaParams, number][] = [
      [{ items: 5, loadingStrength: 0.75, n: 800, structure: 'one-factor' }, 11],
      [{ items: 6, loadingStrength: 0.35, n: 40, structure: 'one-factor' }, 22],
      [{ items: 8, loadingStrength: 0.7, n: 500, structure: 'two-factor' }, 33],
      [{ items: 6, loadingStrength: 0.85, n: 5000, structure: 'one-factor' }, 44],
      [{ items: 10, loadingStrength: 0.5, n: 1000, structure: 'one-factor' }, 55],
    ];
    for (const [params, seed] of battery) {
      const r = generateCfa(params, seed);
      expect(r.fit).not.toBeNull();
      expect(r.fit!.converged).toBe(true);
    }
  });
});

// ---------------------------------------------------------------------------
// singularity at small n
// ---------------------------------------------------------------------------
describe('singularity at n <= p', () => {
  it('n <= p -> singular result; n > p -> fittable', () => {
    const base: CfaParams = { items: 6, loadingStrength: 0.5, n: 6, structure: 'one-factor' };
    expect(generateCfa({ ...base, n: 6 }, 42).singular).toBe(true);
    expect(generateCfa({ ...base, n: 4 }, 42).singular).toBe(true);
    const ok = generateCfa({ ...base, n: 30 }, 42);
    expect(ok.singular).toBe(false);
    expect(ok.fit).not.toBeNull();
  });
});

// ---------------------------------------------------------------------------
// small-n instability (visible, not hidden)
// ---------------------------------------------------------------------------
describe('small-n instability', () => {
  it('weak loadings + small n produce visibly unstable/poor loading recovery vs large n', () => {
    const smallN = generateCfa({ items: 6, loadingStrength: 0.35, n: 40, structure: 'one-factor' }, 12345);
    const largeN = generateCfa({ items: 6, loadingStrength: 0.35, n: 8000, structure: 'one-factor' }, 12345);
    const errSmall = smallN.fit!.loadings.reduce(
      (s, l, i) => s + Math.abs(l - smallN.trueLoadings[i]),
      0
    ) / smallN.items;
    const errLarge = largeN.fit!.loadings.reduce(
      (s, l, i) => s + Math.abs(l - largeN.trueLoadings[i]),
      0
    ) / largeN.items;
    expect(errSmall).toBeGreaterThan(errLarge);
  });
});

// ---------------------------------------------------------------------------
// group structure helper
// ---------------------------------------------------------------------------
describe('trueLoadingsFor', () => {
  it('one-factor: all items in group 1', () => {
    const { group } = trueLoadingsFor('one-factor', 6, 0.6);
    expect(group).toEqual([1, 1, 1, 1, 1, 1]);
  });
  it('two-factor: splits items into two groups, first half (ceil) group 1', () => {
    const { group } = trueLoadingsFor('two-factor', 7, 0.6);
    expect(group).toEqual([1, 1, 1, 1, 2, 2, 2]);
  });
  it('FACTOR_CORR is a fixed documented constant strictly between 0 and 1', () => {
    expect(FACTOR_CORR).toBeGreaterThan(0);
    expect(FACTOR_CORR).toBeLessThan(1);
  });
});

// ---------------------------------------------------------------------------
// upload path
// ---------------------------------------------------------------------------
describe('ingestCfa upload path', () => {
  it('recovers a one-factor structure from wide-format rows and reports fit indices', () => {
    const params: CfaParams = { items: 6, loadingStrength: 0.7, n: 2000, structure: 'one-factor' };
    const truth = generateCfa(params, 555);
    const items = ['item1', 'item2', 'item3', 'item4', 'item5', 'item6'];
    const rows = truth.data.map((row) => Object.fromEntries(items.map((k, i) => [k, row[i]])));
    const u = ingestCfa(rows, items, 555);
    expect(u.singular).toBe(false);
    expect(u.n).toBe(2000);
    expect(u.droppedCount).toBe(0);
    expect(u.fit).not.toBeNull();
    for (let i = 0; i < items.length; i++) {
      expect(Math.abs(u.fit!.loadings[i] - truth.trueLoadings[i])).toBeLessThan(0.05);
    }
  });

  it('drops incomplete / non-numeric rows with a count', () => {
    const items = ['item1', 'item2', 'item3', 'item4', 'item5'];
    const rows: Record<string, unknown>[] = [];
    for (let t = 0; t < 30; t++) {
      rows.push({
        item1: Math.sin(t),
        item2: Math.cos(t),
        item3: Math.sin(2 * t + 1),
        item4: Math.cos(3 * t + 0.5),
        item5: Math.sin(t + 2),
      });
    }
    rows.push({ item1: 1, item2: '', item3: 2, item4: 3, item5: 4 });
    rows.push({ item1: 'x', item2: 1, item3: 2, item4: 3, item5: 4 });
    const u = ingestCfa(rows, items);
    expect(u.totalCount).toBe(32);
    expect(u.n).toBe(30);
    expect(u.droppedCount).toBe(2);
  });

  it('refuses (singular) when n <= p', () => {
    const items = ['item1', 'item2', 'item3', 'item4', 'item5'];
    const rows: Record<string, unknown>[] = [];
    for (let t = 0; t < 5; t++)
      rows.push({ item1: t, item2: t + 1, item3: t * 2, item4: t - 1, item5: t * 3 });
    const u = ingestCfa(rows, items); // n = 5 = p
    expect(u.singular).toBe(true);
    expect(u.fit).toBeNull();
  });

  it('is deterministic in its seed', () => {
    const items = ['item1', 'item2', 'item3', 'item4', 'item5'];
    const rows: Record<string, unknown>[] = [];
    for (let t = 0; t < 50; t++)
      rows.push({
        item1: Math.sin(t),
        item2: Math.cos(t),
        item3: t % 5,
        item4: (t * 7) % 3,
        item5: Math.sin(t * 1.3),
      });
    const a = ingestCfa(rows, items, 321);
    const b = ingestCfa(rows, items, 321);
    expect(a.fit!.loadings).toEqual(b.fit!.loadings);
  });
});

// ---------------------------------------------------------------------------
// fmlAt sanity: at the TRUE loadings and huge n, F_ML should be close to 0
// (population-level correct-specification check, deterministic single case).
// ---------------------------------------------------------------------------
describe('fmlAt at the population optimum', () => {
  it('F_ML at the true loadings is near 0 when S is generated at very large n', () => {
    const params: CfaParams = { items: 6, loadingStrength: 0.6, n: 200000, structure: 'one-factor' };
    const r = generateCfa(params, 90210);
    const logDetS = r.logDetS!;
    const f = fmlAt(r.trueLoadings, r.sampleCorr, logDetS);
    expect(f).toBeLessThan(0.01);
  });
});
