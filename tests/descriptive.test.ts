import { describe, it, expect } from 'vitest';
import { mean, sd, se, histogram } from '../src/lib/stats/descriptive';

describe('mean', () => {
  it('computes the arithmetic mean of a known array', () => {
    expect(mean([1, 2, 3, 4, 5])).toBe(3);
    expect(mean([2, 4, 4, 4, 5, 5, 7, 9])).toBe(5);
  });

  it('returns NaN for an empty array', () => {
    expect(Number.isNaN(mean([]))).toBe(true);
  });
});

describe('sd (sample, n-1)', () => {
  it('matches the Bessel-corrected sd of a known array', () => {
    // sqrt(2.5) = 1.5811388300841898
    expect(sd([1, 2, 3, 4, 5])).toBeCloseTo(1.5811388300841898, 12);
    // sum of squared deviations = 32, /7 = 4.5714..., sqrt = 2.13809...
    expect(sd([2, 4, 4, 4, 5, 5, 7, 9])).toBeCloseTo(2.138089935299395, 12);
  });

  it('returns NaN for fewer than two values', () => {
    expect(Number.isNaN(sd([42]))).toBe(true);
  });
});

describe('se', () => {
  it('equals sd / sqrt(n)', () => {
    const xs = [1, 2, 3, 4, 5];
    expect(se(xs)).toBeCloseTo(sd(xs) / Math.sqrt(5), 12);
  });
});

describe('histogram', () => {
  it('preserves the total count and bin count', () => {
    const xs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
    const bins = histogram(xs, 5);
    expect(bins.length).toBe(5);
    expect(bins.reduce((a, b) => a + b.count, 0)).toBe(xs.length);
  });

  it('handles all-identical values as a single bin', () => {
    const bins = histogram([3, 3, 3], 10);
    expect(bins.length).toBe(1);
    expect(bins[0].count).toBe(3);
  });

  it('returns an empty array for no data', () => {
    expect(histogram([], 10)).toEqual([]);
  });
});
