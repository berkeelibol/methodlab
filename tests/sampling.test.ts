import { describe, it, expect } from 'vitest';
import {
  generate,
  populationMoments,
  populationInfo,
  POPULATION_MEAN,
  POPULATION_SD,
  LIKERT_PROBS,
  type Population,
  type SamplingParams,
} from '../src/lib/stats/sampling';

/** Sample sd (n-1) helper for test assertions. */
function sd(xs: number[]): number {
  const n = xs.length;
  const m = xs.reduce((a, b) => a + b, 0) / n;
  let ss = 0;
  for (const x of xs) ss += (x - m) * (x - m);
  return Math.sqrt(ss / (n - 1));
}
function mean(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

const BUILTINS: Exclude<Population, 'custom'>[] = ['normal', 'uniform', 'skewed', 'likert'];

describe('determinism', () => {
  it('same params + seed -> identical output (built-in)', () => {
    const p: SamplingParams = { population: 'skewed', n: 20, samples: 200 };
    const a = generate(p, 2024);
    const b = generate(p, 2024);
    expect(a.sampleMeans).toEqual(b.sampleMeans);
    expect(a.currentSample).toEqual(b.currentSample);
    expect(a.coverage95).toBe(b.coverage95);
  });

  it('same params + seed -> identical output (custom / resampling)', () => {
    const customValues = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
    const p: SamplingParams = { population: 'custom', n: 8, samples: 300, customValues };
    const a = generate(p, 99);
    const b = generate(p, 99);
    expect(a.sampleMeans).toEqual(b.sampleMeans);
  });

  it('different seeds -> different output', () => {
    const p: SamplingParams = { population: 'normal', n: 10, samples: 100 };
    expect(generate(p, 1).sampleMeans).not.toEqual(generate(p, 2).sampleMeans);
  });
});

describe('empirical SE approaches sigma/sqrt(n) for every population', () => {
  const n = 25;
  const samples = 20_000;
  for (const population of BUILTINS) {
    it(`${population}: seEmpirical ~= seTheoretical`, () => {
      const r = generate({ population, n, samples }, 4242);
      expect(r.seTheoretical).toBeCloseTo(POPULATION_SD[population] / Math.sqrt(n), 12);
      // within ~5% relative
      expect(r.seEmpirical / r.seTheoretical).toBeGreaterThan(0.95);
      expect(r.seEmpirical / r.seTheoretical).toBeLessThan(1.05);
    });
  }

  it('custom (resample with replacement): seEmpirical ~= popSd/sqrt(n)', () => {
    const customValues = [1, 2, 3, 4, 5]; // pop mean 3, pop sd sqrt(2)
    const r = generate({ population: 'custom', n: 25, samples: 20_000, customValues }, 7);
    expect(r.popSd).toBeCloseTo(Math.SQRT2, 12);
    expect(r.seTheoretical).toBeCloseTo(Math.SQRT2 / 5, 12);
    expect(r.seEmpirical / r.seTheoretical).toBeGreaterThan(0.95);
    expect(r.seEmpirical / r.seTheoretical).toBeLessThan(1.05);
  });
});

describe('closed-form population moments', () => {
  it('Likert mean/sd match the moments of LIKERT_PROBS', () => {
    // independent recomputation from the probability vector
    let m = 0;
    LIKERT_PROBS.forEach((p, i) => (m += (i + 1) * p));
    let e2 = 0;
    LIKERT_PROBS.forEach((p, i) => (e2 += (i + 1) * (i + 1) * p));
    const variance = e2 - m * m;
    expect(POPULATION_MEAN.likert).toBeCloseTo(m, 12);
    expect(POPULATION_SD.likert).toBeCloseTo(Math.sqrt(variance), 12);
    // and the empirical draw agrees
    const r = generate({ population: 'likert', n: 1, samples: 40_000 }, 5);
    expect(mean(r.sampleMeans)).toBeCloseTo(m, 1);
    expect(sd(r.sampleMeans)).toBeCloseTo(Math.sqrt(variance), 1);
  });

  it('uniform U(0,1): sd = 1/sqrt(12), empirical mean/sd agree', () => {
    expect(POPULATION_SD.uniform).toBeCloseTo(1 / Math.sqrt(12), 12);
    const r = generate({ population: 'uniform', n: 1, samples: 40_000 }, 11);
    expect(mean(r.sampleMeans)).toBeCloseTo(0.5, 1);
    expect(sd(r.sampleMeans)).toBeCloseTo(1 / Math.sqrt(12), 1);
  });

  it('exponential(1): mean=1, sd=1, right-skewed (empirical skew ~ 2)', () => {
    const r = generate({ population: 'skewed', n: 1, samples: 60_000 }, 21);
    const xs = r.sampleMeans; // n=1 -> individual population draws
    const m = mean(xs);
    const s = sd(xs);
    expect(m).toBeCloseTo(1, 1);
    expect(s).toBeCloseTo(1, 1);
    // theoretical skewness of Exp is 2
    const skew = xs.reduce((a, x) => a + ((x - m) / s) ** 3, 0) / xs.length;
    expect(skew).toBeGreaterThan(1.6);
    expect(skew).toBeLessThan(2.4);
  });

  it('populationMoments(custom) uses the finite-population sd (divide by N)', () => {
    const { mean: m, sd: s } = populationMoments('custom', [1, 2, 3, 4, 5]);
    expect(m).toBeCloseTo(3, 12);
    expect(s).toBeCloseTo(Math.SQRT2, 12); // sqrt(10/5) = sqrt(2), NOT sqrt(10/4)
  });
});

describe('small-sample instability and assumption violation', () => {
  it('normal at n=50 has ~95% CI coverage', () => {
    const r = generate({ population: 'normal', n: 50, samples: 20_000 }, 8);
    expect(r.coverage95).toBeGreaterThan(0.93);
    expect(r.coverage95).toBeLessThan(0.965);
  });

  it('skewed + tiny n under-covers (CLT not yet kicked in)', () => {
    const skewedTiny = generate({ population: 'skewed', n: 4, samples: 20_000 }, 8);
    const normalTiny = generate({ population: 'normal', n: 4, samples: 20_000 }, 8);
    // the skewed sampling distribution's t-based CIs miss the mean far more often
    expect(skewedTiny.coverage95).toBeLessThan(0.90);
    expect(skewedTiny.coverage95).toBeLessThan(normalTiny.coverage95);
  });

  it('the reveal overlay exposes the correct true model per population', () => {
    expect(populationInfo('likert').discrete).toBe(true);
    expect(populationInfo('normal').discrete).toBe(false);
    expect(populationInfo('normal').density!(0)).toBeCloseTo(1 / Math.sqrt(2 * Math.PI), 12);
    expect(populationInfo('uniform').density!(0.5)).toBe(1);
    expect(populationInfo('skewed').density!(0)).toBeCloseTo(1, 12);
  });
});
