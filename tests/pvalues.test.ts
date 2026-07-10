import { describe, it, expect } from 'vitest';
import {
  normalCdf,
  normalQuantile,
  power,
  simulateStudies,
  inflationCurve,
  lookSizes,
  ingestPValues,
  histogramCounts,
  twoSidedP,
  type PvalParams,
} from '../src/lib/stats/pvalues';

// ---------------------------------------------------------------------------
// (e) normal CDF accuracy vs known values
// ---------------------------------------------------------------------------
describe('normalCdf accuracy', () => {
  it('matches tabulated Phi values to 1e-7', () => {
    expect(normalCdf(0)).toBeCloseTo(0.5, 12);
    expect(normalCdf(1)).toBeCloseTo(0.8413447461, 9);
    expect(normalCdf(-1)).toBeCloseTo(0.1586552539, 9);
    expect(normalCdf(1.96)).toBeCloseTo(0.9750021049, 9);
    expect(normalCdf(-1.96)).toBeCloseTo(0.0249978951, 9);
    expect(normalCdf(1.959963985)).toBeCloseTo(0.975, 9);
    expect(normalCdf(2.575829304)).toBeCloseTo(0.995, 9);
    expect(normalCdf(3)).toBeCloseTo(0.9986501020, 9);
  });

  it('is symmetric: Phi(-z) = 1 - Phi(z)', () => {
    for (const z of [0.3, 1.1, 2.4, 3.7, 5.0]) {
      expect(normalCdf(-z)).toBeCloseTo(1 - normalCdf(z), 12);
    }
  });

  it('normalQuantile inverts normalCdf', () => {
    for (const p of [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975, 0.99]) {
      expect(normalCdf(normalQuantile(p))).toBeCloseTo(p, 10);
    }
    expect(normalQuantile(0.975)).toBeCloseTo(1.959963985, 7);
    expect(normalQuantile(0.995)).toBeCloseTo(2.575829304, 7);
  });

  it('twoSidedP is 2*(1-Phi(|z|)) and hits 0.05 at 1.96', () => {
    expect(twoSidedP(1.959963985)).toBeCloseTo(0.05, 9);
    expect(twoSidedP(0)).toBeCloseTo(1, 12);
  });
});

// ---------------------------------------------------------------------------
// lookSizes structure
// ---------------------------------------------------------------------------
describe('lookSizes', () => {
  it('one look tests once at n', () => {
    expect(lookSizes(30, 1)).toEqual([30]);
  });
  it('equally spaced, final look is n, all in [1, n]', () => {
    const s = lookSizes(30, 5);
    expect(s.length).toBe(5);
    expect(s[s.length - 1]).toBe(30);
    for (const m of s) expect(m).toBeGreaterThanOrEqual(1);
    for (const m of s) expect(m).toBeLessThanOrEqual(30);
    expect(s).toEqual([6, 12, 18, 24, 30]);
  });
});

// ---------------------------------------------------------------------------
// (a) under H0 with one look: p is uniform and rejection rate ~ alpha
// ---------------------------------------------------------------------------
describe('H0, one look: uniform p-values and rejection rate ~ alpha', () => {
  const params: PvalParams = { delta: 0, n: 30, studies: 50000, alpha: 0.05, looks: 1 };
  const res = simulateStudies(params, 20260710);

  it('rejection rate is close to alpha', () => {
    expect(res.rejectionRate).toBeCloseTo(0.05, 2); // within 0.005
  });

  it('p-values pass a chi-square goodness-of-fit to Uniform(0,1) over 20 bins', () => {
    const bins = 20;
    const counts = histogramCounts(res.pValues, bins);
    const expected = res.pValues.length / bins;
    let chi2 = 0;
    for (const c of counts) chi2 += ((c - expected) * (c - expected)) / expected;
    // df = 19; critical value at p=0.001 is ~43.82. Use a generous threshold.
    expect(chi2).toBeLessThan(43.82);
    // sanity: all bins are populated near the expected count
    for (const c of counts) {
      expect(c).toBeGreaterThan(expected * 0.8);
      expect(c).toBeLessThan(expected * 1.2);
    }
  });

  it('rejection rate ~ alpha holds at alpha = 0.10 too', () => {
    const r = simulateStudies({ ...params, alpha: 0.1 }, 424242);
    expect(r.rejectionRate).toBeCloseTo(0.1, 2);
  });
});

// ---------------------------------------------------------------------------
// (b) power at delta=0.5, n=30, alpha=.05 matches the closed form
// ---------------------------------------------------------------------------
describe('power matches the closed form', () => {
  it('power(0)=alpha exactly', () => {
    expect(power(0, 30, 0.05)).toBeCloseTo(0.05, 12);
    expect(power(0, 100, 0.1)).toBeCloseTo(0.1, 12);
  });

  it('empirical rejection rate ~ closed-form power (delta=0.5, n=30)', () => {
    const theo = power(0.5, 30, 0.05);
    const res = simulateStudies(
      { delta: 0.5, n: 30, studies: 40000, alpha: 0.05, looks: 1 },
      13579
    );
    expect(res.rejectionRate).toBeCloseTo(theo, 2); // within 0.005, tol ~0.01 asked
    // and the mean recorded p is well below the null mean of 0.5
    const meanP = res.pValues.reduce((a, b) => a + b, 0) / res.pValues.length;
    expect(meanP).toBeLessThan(0.5);
  });

  it('closed-form power is monotone increasing in delta and n', () => {
    expect(power(0.6, 30, 0.05)).toBeGreaterThan(power(0.3, 30, 0.05));
    expect(power(0.5, 60, 0.05)).toBeGreaterThan(power(0.5, 30, 0.05));
  });
});

// ---------------------------------------------------------------------------
// (c) looks>1 under H0: rejection rate > alpha and nondecreasing in looks
// ---------------------------------------------------------------------------
describe('optional stopping inflates the false-positive rate', () => {
  const base: PvalParams = { delta: 0, n: 40, studies: 20000, alpha: 0.05, looks: 1 };

  it('more looks under H0 => higher rejection rate than alpha', () => {
    for (const L of [2, 5, 10]) {
      const r = simulateStudies({ ...base, looks: L }, 97531);
      expect(r.rejectionRate).toBeGreaterThan(base.alpha);
    }
  });

  it('rejection rate is (weakly) nondecreasing across 1,2,5,10 looks', () => {
    const rates = [1, 2, 5, 10].map(
      (L) => simulateStudies({ ...base, looks: L }, 97531).rejectionRate
    );
    for (let i = 1; i < rates.length; i++) {
      expect(rates[i]).toBeGreaterThanOrEqual(rates[i - 1] - 1e-9);
    }
    // 5+ looks visibly exceed ~0.10 (do not hardcode folklore values)
    expect(rates[2]).toBeGreaterThan(0.1); // 5 looks
    expect(rates[3]).toBeGreaterThan(rates[0]); // 10 looks > 1 look
  });

  it('inflationCurve is monotone nondecreasing and starts near alpha', () => {
    const curve = inflationCurve(base, 2468);
    expect(curve[0].rejectionRate).toBeCloseTo(0.05, 2); // 1 look ~ alpha
    for (let i = 1; i < curve.length; i++) {
      expect(curve[i].rejectionRate).toBeGreaterThanOrEqual(
        curve[i - 1].rejectionRate - 0.02
      );
    }
    expect(curve[curve.length - 1].rejectionRate).toBeGreaterThan(curve[0].rejectionRate);
  });
});

// ---------------------------------------------------------------------------
// (d) determinism
// ---------------------------------------------------------------------------
describe('determinism', () => {
  const params: PvalParams = { delta: 0.3, n: 25, studies: 500, alpha: 0.05, looks: 3 };
  it('same params + seed -> identical p-values and rejections', () => {
    const a = simulateStudies(params, 777);
    const b = simulateStudies(params, 777);
    expect(a.pValues).toEqual(b.pValues);
    expect(a.rejections).toEqual(b.rejections);
    expect(a.rejectionRate).toBe(b.rejectionRate);
  });
  it('different seeds -> different p-values', () => {
    const a = simulateStudies(params, 1);
    const b = simulateStudies(params, 2);
    expect(a.pValues).not.toEqual(b.pValues);
  });
  it('inflationCurve is deterministic in seed', () => {
    expect(inflationCurve(params, 99)).toEqual(inflationCurve(params, 99));
  });
});

// ---------------------------------------------------------------------------
// upload path
// ---------------------------------------------------------------------------
describe('ingestPValues upload path', () => {
  it('keeps 0 < p <= 1 and drops the rest with a count', () => {
    const res = ingestPValues([0.01, 0.5, 1, 0, -0.2, 1.4, NaN, 0.049]);
    expect(res.keptCount).toBe(4); // 0.01, 0.5, 1, 0.049
    expect(res.droppedCount).toBe(4); // 0, -0.2, 1.4, NaN
    expect(res.totalCount).toBe(8);
  });
  it('summarises the share below alpha', () => {
    const res = ingestPValues([0.01, 0.02, 0.049, 0.2, 0.9], 0.05);
    expect(res.belowAlpha).toBe(3);
    expect(res.shareBelowAlpha).toBeCloseTo(3 / 5, 12);
  });
  it('empty / all-invalid input yields NaN share', () => {
    const res = ingestPValues([1.2, -1, NaN]);
    expect(res.keptCount).toBe(0);
    expect(Number.isNaN(res.shareBelowAlpha)).toBe(true);
  });
});

describe('histogramCounts', () => {
  it('bins into 20 equal-width bins, p=1 in the last bin', () => {
    const counts = histogramCounts([0.0, 0.049, 0.05, 0.999, 1.0], 20);
    expect(counts.length).toBe(20);
    expect(counts[0]).toBe(2); // 0.0, 0.049
    expect(counts[1]).toBe(1); // 0.05
    expect(counts[19]).toBe(2); // 0.999, 1.0
    expect(counts.reduce((a, b) => a + b, 0)).toBe(5);
  });
});
