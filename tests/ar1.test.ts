import { describe, it, expect } from 'vitest';
import {
  generate,
  estimateSeries,
  estimatePhiOLS,
  acf,
  stationarySd,
  ingestDiary,
  GRAND_MEAN,
  type Ar1Params,
  type DiaryLongRow,
} from '../src/lib/stats/ar1';

const base: Ar1Params = {
  phi: 0.5,
  timePoints: 30,
  persons: 20,
  sigma: 1,
  tau: 0.6,
};

describe('determinism', () => {
  it('same params + seed -> identical series', () => {
    const a = generate(base, 4242);
    const b = generate(base, 4242);
    expect(a.series.map((p) => p.y)).toEqual(b.series.map((p) => p.y));
    expect(a.estimate).toEqual(b.estimate);
  });

  it('different seeds -> different series', () => {
    const a = generate(base, 1);
    const b = generate(base, 2);
    expect(a.series[0].y).not.toEqual(b.series[0].y);
  });
});

describe('empirical ACF(k) ~ phi^k for large T', () => {
  // One long series (T large) so the sample ACF is close to the theoretical
  // phi^k. Uses a single person to isolate the within-person ACF.
  const phi = 0.6;
  const T = 4000;
  const r = generate({ phi, timePoints: T, persons: 1, sigma: 1, tau: 0 }, 90210);
  const a = r.estimate.acf;

  it('ACF(1) ~ phi', () => {
    expect(a[0]).toBeCloseTo(phi, 1); // |acf1 - 0.6| < 0.05
    expect(Math.abs(a[0] - phi)).toBeLessThan(0.03);
  });

  it('ACF(2) ~ phi^2 and ACF(3) ~ phi^3', () => {
    expect(Math.abs(a[1] - phi ** 2)).toBeLessThan(0.04);
    expect(Math.abs(a[2] - phi ** 3)).toBeLessThan(0.05);
  });

  it('theoreticalAcf equals phi^lag exactly', () => {
    r.theoreticalAcf.forEach((v, i) => {
      expect(v).toBeCloseTo(phi ** (i + 1), 12);
    });
  });
});

describe('empirical stationary SD ~ sigma/sqrt(1-phi^2)', () => {
  it('matches the closed form for a long series', () => {
    const phi = 0.7;
    const sigma = 1.3;
    const target = stationarySd(phi, sigma); // 1.3 / sqrt(1-0.49) = 1.8205...
    expect(target).toBeCloseTo(1.3 / Math.sqrt(1 - 0.49), 12);
    const r = generate(
      { phi, timePoints: 6000, persons: 1, sigma, tau: 0 },
      31337
    );
    expect(Math.abs(r.estimate.meanSd - target)).toBeLessThan(0.06);
  });
});

describe('small-T downward bias of the OLS inertia estimate', () => {
  // Averaging over many persons stabilises the mean phi-hat. At small T the
  // mean is BELOW the true phi (Hurwicz / Marriott-Pope bias); at large T it
  // converges up to phi.
  const phi = 0.6;

  it('mean phi-hat is well below true phi at small T', () => {
    const r = generate({ phi, timePoints: 8, persons: 400, sigma: 1, tau: 0.5 }, 555);
    expect(r.estimate.meanPhiHat).toBeLessThan(phi - 0.1);
  });

  it('mean phi-hat converges to true phi at large T', () => {
    const r = generate({ phi, timePoints: 800, persons: 400, sigma: 1, tau: 0.5 }, 555);
    expect(Math.abs(r.estimate.meanPhiHat - phi)).toBeLessThan(0.02);
  });

  it('bias shrinks monotonically as T grows (small < medium < large)', () => {
    const mk = (T: number) =>
      generate({ phi, timePoints: T, persons: 400, sigma: 1, tau: 0.5 }, 987)
        .estimate.meanPhiHat;
    const small = mk(8);
    const medium = mk(30);
    const large = mk(400);
    expect(small).toBeLessThan(medium);
    expect(medium).toBeLessThan(large);
    expect(large).toBeLessThanOrEqual(phi + 0.02);
  });
});

describe('phi = 0 gives near-zero ACF(1)', () => {
  it('white noise: ACF(1) ~ 0 and mean phi-hat ~ 0', () => {
    const r = generate({ phi: 0, timePoints: 3000, persons: 1, sigma: 1, tau: 0 }, 24);
    expect(Math.abs(r.estimate.acf[0])).toBeLessThan(0.05);
    const r2 = generate({ phi: 0, timePoints: 60, persons: 400, sigma: 1, tau: 0.5 }, 24);
    // small downward pull of the estimator around 0, but essentially centred
    expect(Math.abs(r2.estimate.meanPhiHat)).toBeLessThan(0.05);
  });
});

describe('negative phi alternates the ACF sign', () => {
  it('ACF(1) < 0 and ACF(2) > 0 for phi < 0', () => {
    const r = generate({ phi: -0.5, timePoints: 4000, persons: 1, sigma: 1, tau: 0 }, 7);
    expect(r.estimate.acf[0]).toBeLessThan(-0.4);
    expect(r.estimate.acf[1]).toBeGreaterThan(0.15);
  });
});

describe('estimatePhiOLS / acf edge cases', () => {
  it('returns NaN for series shorter than 3', () => {
    expect(estimatePhiOLS([1, 2])).toBeNaN();
  });
  it('acf of a constant series is NaN (no variance)', () => {
    expect(acf([5, 5, 5, 5], 2)[0]).toBeNaN();
  });
  it('estimateSeries skips too-short persons for the ACF but reports all phiHats', () => {
    const est = estimateSeries([[1, 2], [1, 2, 3, 4, 5]], 2);
    expect(est.phiHats.length).toBe(2);
    expect(est.phiHats[0]).toBeNaN();
    expect(Number.isFinite(est.phiHats[1])).toBe(true);
  });
});

describe('person means: level offsets do not move phi/ACF', () => {
  it('draws person means around GRAND_MEAN with spread ~ tau', () => {
    const r = generate({ phi: 0.4, timePoints: 40, persons: 2000, sigma: 1, tau: 2 }, 11);
    const mus = r.series.map((p) => p.mu);
    const m = mus.reduce((a, b) => a + b, 0) / mus.length;
    expect(Math.abs(m - GRAND_MEAN)).toBeLessThan(0.2);
    const v = mus.reduce((a, b) => a + (b - m) ** 2, 0) / (mus.length - 1);
    expect(Math.sqrt(v)).toBeCloseTo(2, 0); // spread ~ tau = 2
  });
});

describe('ingestDiary — upload path', () => {
  const rows: DiaryLongRow[] = [];
  // person A: 6 points, out of order in time
  [
    [3, 12],
    [1, 10],
    [2, 11],
    [5, 14],
    [4, 13],
    [6, 15],
  ].forEach(([t, v]) => rows.push({ id: 'A', time: t, value: v }));
  // person B: only 3 points (below MIN_SERIES_LENGTH = 5) -> dropped
  [
    [1, 1],
    [2, 2],
    [3, 3],
  ].forEach(([t, v]) => rows.push({ id: 'B', time: t, value: v }));

  it('sorts by time within person and keeps long-enough persons', () => {
    const res = ingestDiary(rows);
    expect(res.keptCount).toBe(1);
    expect(res.droppedCount).toBe(1);
    expect(res.totalCount).toBe(2);
    expect(res.persons[0].id).toBe('A');
    expect(res.persons[0].y).toEqual([10, 11, 12, 13, 14, 15]);
  });

  it('respects a custom minimum length', () => {
    const res = ingestDiary(rows, 3);
    expect(res.keptCount).toBe(2);
    expect(res.droppedCount).toBe(0);
  });

  it('drops non-finite values before length checks', () => {
    const noisy: DiaryLongRow[] = [
      { id: 'X', time: 1, value: 1 },
      { id: 'X', time: 2, value: NaN },
      { id: 'X', time: 3, value: 3 },
      { id: 'X', time: 4, value: 4 },
      { id: 'X', time: 5, value: 5 },
      { id: 'X', time: 6, value: 6 },
    ];
    const res = ingestDiary(noisy);
    // one value dropped -> 5 remain -> kept, sorted, NaN removed
    expect(res.persons[0].y).toEqual([1, 3, 4, 5, 6]);
  });

  it('estimate is null when no person is long enough', () => {
    const res = ingestDiary([
      { id: 'A', time: 1, value: 1 },
      { id: 'A', time: 2, value: 2 },
    ]);
    expect(res.estimate).toBeNull();
    expect(res.keptCount).toBe(0);
  });
});
