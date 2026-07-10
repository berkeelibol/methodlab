import { describe, it, expect } from 'vitest';
import {
  generate,
  populationMoments,
  populationDraws,
  ingestClt,
  POPULATION_MEAN,
  POPULATION_SD,
  POPULATION_SKEWNESS,
  POPULATION_EXCESS_KURTOSIS,
  CONVERGENCE_N_GRID,
  PARETO_ALPHA,
  BIMODAL_SEP,
  type Population,
  type CltParams,
} from '../src/lib/stats/clt';

function meanOf(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}
function popSkew(xs: number[]): number {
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
function popKurtExcess(xs: number[]): number {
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

const BUILTINS: Exclude<Population, 'custom'>[] = ['normal', 'uniform', 'skewed', 'bimodal', 'heavytail'];

describe('determinism', () => {
  it('same params + seed -> identical output (built-in)', () => {
    const p: CltParams = { population: 'heavytail', n: 30, samples: 4000 };
    const a = generate(p, 2024);
    const b = generate(p, 2024);
    expect(a.z).toEqual(b.z);
    expect(a.rawSum).toEqual(b.rawSum);
    expect(a.convergence).toEqual(b.convergence);
  });

  it('same params + seed -> identical output (custom / resampling)', () => {
    const customValues = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 2, 7];
    const p: CltParams = { population: 'custom', n: 12, samples: 3000, customValues };
    const a = generate(p, 99);
    const b = generate(p, 99);
    expect(a.z).toEqual(b.z);
    expect(a.skewnessZ).toBe(b.skewnessZ);
  });

  it('different seeds -> different output', () => {
    const p: CltParams = { population: 'normal', n: 10, samples: 2000 };
    expect(generate(p, 1).z).not.toEqual(generate(p, 2).z);
  });
});

describe('(a) population skewness/kurtosis constants cross-checked against the generator', () => {
  // Large single-sample (n = 1, no averaging) draw directly from each
  // population's generator, compared against the hard-coded closed-form
  // POPULATION_SKEWNESS / POPULATION_EXCESS_KURTOSIS constants. 400,000 draws
  // per population; tolerance is wider for kurtosis (noisier 4th-moment
  // statistic) and widest for heavytail (Pareto, alpha=10 — heaviest tail
  // offered, so its empirical 4th moment is the slowest to converge).
  const N = 400_000;

  it('normal: skew ~ 0, kurtosis ~ 0', () => {
    const xs = populationDraws('normal', N, 7);
    expect(popSkew(xs)).toBeCloseTo(POPULATION_SKEWNESS.normal, 1);
    expect(popKurtExcess(xs)).toBeCloseTo(POPULATION_EXCESS_KURTOSIS.normal, 1);
  });

  it('uniform: skew ~ 0, kurtosis ~ -1.2', () => {
    const xs = populationDraws('uniform', N, 7);
    expect(popSkew(xs)).toBeCloseTo(POPULATION_SKEWNESS.uniform, 1);
    expect(Math.abs(popKurtExcess(xs) - POPULATION_EXCESS_KURTOSIS.uniform)).toBeLessThan(0.05);
  });

  it('skewed (Exponential(1)): skew ~ 2, kurtosis ~ 6', () => {
    const xs = populationDraws('skewed', N, 7);
    expect(Math.abs(popSkew(xs) - POPULATION_SKEWNESS.skewed)).toBeLessThan(0.15);
    expect(Math.abs(popKurtExcess(xs) - POPULATION_EXCESS_KURTOSIS.skewed)).toBeLessThan(1.0);
  });

  it('bimodal (mixture of N(-3,1) and N(3,1)): skew ~ 0, kurtosis ~ -1.62', () => {
    const xs = populationDraws('bimodal', N, 7);
    expect(popSkew(xs)).toBeCloseTo(POPULATION_SKEWNESS.bimodal, 1);
    expect(Math.abs(popKurtExcess(xs) - POPULATION_EXCESS_KURTOSIS.bimodal)).toBeLessThan(0.1);
  });

  it('heavytail (Pareto, alpha=10): skew ~ 2.81, kurtosis ~ 14.83', () => {
    const xs = populationDraws('heavytail', N, 7);
    expect(Math.abs(popSkew(xs) - POPULATION_SKEWNESS.heavytail)).toBeLessThan(0.5);
    expect(Math.abs(popKurtExcess(xs) - POPULATION_EXCESS_KURTOSIS.heavytail)).toBeLessThan(4.0);
  });

  it('closed-form constants match independently-derived formulas (Pareto, alpha=10)', () => {
    // mean = alpha/(alpha-1), var = alpha/((alpha-1)^2*(alpha-2))
    expect(POPULATION_MEAN.heavytail).toBeCloseTo(PARETO_ALPHA / (PARETO_ALPHA - 1), 12);
    const variance = PARETO_ALPHA / ((PARETO_ALPHA - 1) ** 2 * (PARETO_ALPHA - 2));
    expect(POPULATION_SD.heavytail).toBeCloseTo(Math.sqrt(variance), 12);
    expect(POPULATION_SKEWNESS.heavytail).toBeCloseTo(2.811057, 5);
    expect(POPULATION_EXCESS_KURTOSIS.heavytail).toBeCloseTo(14.828571, 5);
  });

  it('closed-form constants match independently-derived formulas (bimodal)', () => {
    const d = BIMODAL_SEP;
    const s = 1;
    const variance = s * s + d * d;
    expect(POPULATION_SD.bimodal).toBeCloseTo(Math.sqrt(variance), 12);
    const m4 = d ** 4 + 6 * d * d * s * s + 3 * s ** 4;
    expect(POPULATION_EXCESS_KURTOSIS.bimodal).toBeCloseTo(m4 / (variance * variance) - 3, 12);
    expect(POPULATION_EXCESS_KURTOSIS.bimodal).toBeCloseTo(-1.62, 2);
  });
});

describe('(b) empirical skewness/kurtosis of Z matches theoretical gamma1/sqrt(n), gamma2/n', () => {
  // 30,000 replications per grid point (so every generate() call, which
  // computes the full CONVERGENCE_N_GRID = [2,5,10,30,100,300], stays fast —
  // ~13.4M total draws). Checked at n=10 and n=100 for three population
  // shapes with different signs/magnitudes of skew and kurtosis (skewed,
  // bimodal, heavytail). Tolerance is absolute (theoretical values shrink
  // toward 0 as n grows, so a relative tolerance would be meaningless near 0):
  // 0.06 for skewness, 0.15 for excess kurtosis (kurtosis is the noisier
  // 4th-moment statistic, widened further for heavytail below).
  const SAMPLES = 30_000;

  function pointAt(population: Population, n: number, seed: number) {
    const r = generate({ population, n, samples: SAMPLES }, seed);
    const pt = r.convergence.find((c) => c.n === n);
    if (!pt) throw new Error(`n=${n} not in CONVERGENCE_N_GRID`);
    return pt;
  }

  for (const population of ['skewed', 'bimodal'] as Population[]) {
    for (const n of [10, 100]) {
      it(`${population} at n=${n}: skewnessZ ~ gamma1/sqrt(n), excessKurtosisZ ~ gamma2/n`, () => {
        const pt = pointAt(population, n, 555);
        expect(Math.abs(pt.skewnessZ - pt.theoreticalSkewnessZ)).toBeLessThan(0.06);
        expect(Math.abs(pt.excessKurtosisZ - pt.theoreticalExcessKurtosisZ)).toBeLessThan(0.15);
      });
    }
  }

  for (const n of [10, 100]) {
    it(`heavytail at n=${n}: skewnessZ ~ gamma1/sqrt(n), excessKurtosisZ ~ gamma2/n (wider kurtosis tolerance)`, () => {
      const pt = pointAt('heavytail', n, 555);
      expect(Math.abs(pt.skewnessZ - pt.theoreticalSkewnessZ)).toBeLessThan(0.15);
      expect(Math.abs(pt.excessKurtosisZ - pt.theoreticalExcessKurtosisZ)).toBeLessThan(1.5);
    });
  }
});

describe('(c) normal population: Z skewness/kurtosis are ~0 at ALL n', () => {
  it('every grid n has |skewnessZ| and |excessKurtosisZ| small', () => {
    const r = generate({ population: 'normal', n: 30, samples: 20_000 }, 8);
    for (const pt of r.convergence) {
      expect(Math.abs(pt.skewnessZ)).toBeLessThan(0.08);
      expect(Math.abs(pt.excessKurtosisZ)).toBeLessThan(0.15);
      expect(pt.theoreticalSkewnessZ).toBe(0);
      expect(pt.theoreticalExcessKurtosisZ).toBe(0);
    }
  });
});

describe('(e) raw sum variance scales with n; Z variance stays ~1', () => {
  it('Var(rawSum) ~= n * sigma^2 and Var(Z) ~= 1, across the grid, for a skewed population', () => {
    const r = generate({ population: 'skewed', n: 30, samples: 20_000 }, 3);
    for (const pt of r.convergence) {
      expect(pt.varSumEmpirical / pt.varSumTheoretical).toBeGreaterThan(0.9);
      expect(pt.varSumEmpirical / pt.varSumTheoretical).toBeLessThan(1.1);
      expect(pt.varZEmpirical).toBeGreaterThan(0.9);
      expect(pt.varZEmpirical).toBeLessThan(1.1);
    }
    // and the raw sum's scale strictly grows with n while its theoretical variance is n*sigma^2
    const byN = [...r.convergence].sort((a, b) => a.n - b.n);
    for (let i = 1; i < byN.length; i++) {
      expect(byN[i].varSumTheoretical).toBeGreaterThan(byN[i - 1].varSumTheoretical);
    }
  });
});

describe('closed-form population moments', () => {
  it('uniform U(0,1): mean=0.5, sd=1/sqrt(12)', () => {
    expect(POPULATION_MEAN.uniform).toBeCloseTo(0.5, 12);
    expect(POPULATION_SD.uniform).toBeCloseTo(1 / Math.sqrt(12), 12);
  });

  it('skewed Exponential(1): mean=1, sd=1', () => {
    expect(POPULATION_MEAN.skewed).toBeCloseTo(1, 12);
    expect(POPULATION_SD.skewed).toBeCloseTo(1, 12);
  });

  it('populationMoments(custom) computes empirical mean/sd/skew/kurtosis', () => {
    const xs = [1, 2, 3, 4, 5, 100]; // one outlier -> strongly right-skewed
    const m = populationMoments('custom', xs);
    const expectedMean = xs.reduce((a, b) => a + b, 0) / xs.length;
    expect(m.mean).toBeCloseTo(expectedMean, 10);
    expect(m.skewness).toBeGreaterThan(1); // clearly right-skewed by the outlier
  });
});

describe('convergence grid shape', () => {
  it('CONVERGENCE_N_GRID matches the documented sizes', () => {
    expect(CONVERGENCE_N_GRID).toEqual([2, 5, 10, 30, 100, 300]);
  });

  it('generate() returns one convergence point per grid n, in order', () => {
    const r = generate({ population: 'uniform', n: 10, samples: 500 }, 1);
    expect(r.convergence.map((c) => c.n)).toEqual([...CONVERGENCE_N_GRID]);
  });

  it('custom population has hasTheoretical=false and NaN theoretical curves', () => {
    const r = generate(
      { population: 'custom', n: 10, samples: 500, customValues: [1, 2, 3, 4, 5, 6, 7, 8] },
      1
    );
    expect(r.hasTheoretical).toBe(false);
    expect(Number.isNaN(r.theoreticalSkewnessZ)).toBe(true);
    for (const pt of r.convergence) {
      expect(Number.isNaN(pt.theoreticalSkewnessZ)).toBe(true);
      expect(Number.isNaN(pt.theoreticalExcessKurtosisZ)).toBe(true);
    }
  });
});

describe('ingestClt (upload path)', () => {
  it('drops blank/non-numeric rows with a count', () => {
    const rows = [{ value: '1' }, { value: '2' }, { value: '' }, { value: 'abc' }, { value: '5' }];
    const r = ingestClt(rows);
    expect(r.values).toEqual([1, 2, 5]);
    expect(r.droppedCount).toBe(2);
    expect(r.totalRows).toBe(5);
  });

  it('handles an all-numeric column with zero drops', () => {
    const rows = [{ value: '10' }, { value: '20' }, { value: '30' }];
    const r = ingestClt(rows);
    expect(r.droppedCount).toBe(0);
    expect(r.values).toEqual([10, 20, 30]);
  });
});
