import { describe, it, expect } from 'vitest';
import { mulberry32, randNormal, randInt, sample } from '../src/lib/rng';
import { mean, sd } from '../src/lib/stats/descriptive';
import { generate } from '../src/lib/stats/sampling';

function take(rng: () => number, k: number): number[] {
  return Array.from({ length: k }, () => rng());
}

describe('mulberry32', () => {
  it('is deterministic: same seed -> identical sequence', () => {
    const a = take(mulberry32(42), 10);
    const b = take(mulberry32(42), 10);
    expect(a).toEqual(b);
  });

  it('produces different sequences for different seeds', () => {
    const a = take(mulberry32(1), 10);
    const b = take(mulberry32(2), 10);
    expect(a).not.toEqual(b);
  });

  it('stays in [0, 1)', () => {
    const xs = take(mulberry32(7), 1000);
    for (const x of xs) {
      expect(x).toBeGreaterThanOrEqual(0);
      expect(x).toBeLessThan(1);
    }
  });
});

describe('randNormal', () => {
  it('converges to mean ~0 and sd ~1 for large n', () => {
    const rng = mulberry32(123);
    const xs = Array.from({ length: 100_000 }, () => randNormal(rng));
    expect(mean(xs)).toBeCloseTo(0, 1); // within ~0.05
    expect(sd(xs)).toBeCloseTo(1, 1);
  });

  it('shifts and scales with mean and sd arguments', () => {
    const rng = mulberry32(99);
    const xs = Array.from({ length: 100_000 }, () => randNormal(rng, 10, 2));
    expect(mean(xs)).toBeCloseTo(10, 1);
    expect(sd(xs)).toBeCloseTo(2, 1);
  });
});

describe('randInt', () => {
  it('stays within the inclusive range', () => {
    const rng = mulberry32(5);
    for (let i = 0; i < 1000; i++) {
      const v = randInt(rng, 3, 8);
      expect(v).toBeGreaterThanOrEqual(3);
      expect(v).toBeLessThanOrEqual(8);
      expect(Number.isInteger(v)).toBe(true);
    }
  });
});

describe('sample', () => {
  it('returns k distinct elements drawn from the array', () => {
    const rng = mulberry32(11);
    const arr = [10, 20, 30, 40, 50];
    const out = sample(rng, arr, 3);
    expect(out.length).toBe(3);
    expect(new Set(out).size).toBe(3);
    for (const v of out) expect(arr).toContain(v);
  });
});

describe('sampling model', () => {
  it('is reproducible for the same params and seed', () => {
    const p = { population: 'normal' as const, n: 20, samples: 100 };
    const r1 = generate(p, 2024);
    const r2 = generate(p, 2024);
    expect(r1.sampleMeans).toEqual(r2.sampleMeans);
  });

  it('empirical SE approaches sigma/sqrt(n) for many samples', () => {
    const r = generate({ population: 'normal', n: 25, samples: 20_000 }, 7);
    // theoretical = 1/sqrt(25) = 0.2
    expect(r.seTheoretical).toBeCloseTo(0.2, 10);
    expect(r.seEmpirical).toBeCloseTo(0.2, 1); // within ~0.05
  });
});
