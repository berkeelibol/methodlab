import { describe, it, expect } from 'vitest';
import {
  generate,
  generateMatrix,
  estimateICC,
  populationIcc,
  pivotLongToWide,
  SHROUT_FLEISS_1979,
  type IccParams,
  type LongRow,
} from '../src/lib/stats/icc';

describe('Shrout & Fleiss (1979) worked example — correctness anchor', () => {
  // 6 targets x 4 judges; published single-measure values:
  // ICC(1) = 0.17, ICC(2,1) = 0.29, ICC(3,1) = 0.71.
  const e = estimateICC(SHROUT_FLEISS_1979);

  it('reproduces the published ICC(1) = 0.17', () => {
    expect(e.icc1).toBeCloseTo(0.17, 2);
  });
  it('reproduces the published ICC(2,1) = 0.29', () => {
    expect(e.icc2).toBeCloseTo(0.29, 2);
  });
  it('reproduces the published ICC(3,1) = 0.71', () => {
    expect(e.icc3).toBeCloseTo(0.71, 2);
  });

  it('reproduces the mean squares (BMS, JMS, EMS)', () => {
    // Hand-computed from the 6x4 matrix.
    expect(e.bms).toBeCloseTo(11.2417, 3);
    expect(e.jms).toBeCloseTo(32.4861, 3);
    expect(e.ems).toBeCloseTo(1.0194, 3);
    expect(e.n).toBe(6);
    expect(e.k).toBe(4);
  });

  it('orders the three coefficients ICC(1) < ICC(2,1) < ICC(3,1)', () => {
    expect(e.icc1).toBeLessThan(e.icc2);
    expect(e.icc2).toBeLessThan(e.icc3);
  });
});

describe('determinism', () => {
  const params: IccParams = {
    subjects: 15,
    raters: 4,
    varSubject: 1,
    varRater: 0.3,
    varError: 0.5,
  };

  it('same params + seed -> identical matrix', () => {
    expect(generateMatrix(params, 777)).toEqual(generateMatrix(params, 777));
  });

  it('same params + seed -> identical full result (matrix + replications)', () => {
    const a = generate(params, 2024);
    const b = generate(params, 2024);
    expect(a.matrix).toEqual(b.matrix);
    expect(a.estimate).toEqual(b.estimate);
    expect(a.replications).toEqual(b.replications);
  });

  it('different seeds -> different matrices', () => {
    expect(generateMatrix(params, 1)).not.toEqual(generateMatrix(params, 2));
  });
});

describe('estimators converge to the population ICC on large samples', () => {
  // The design is crossed (the same raters score every subject), i.e. the
  // two-way model. ICC(2,1) is the consistent estimator of the absolute-
  // agreement estimand and ICC(3,1) of the consistency estimand. ICC(1) is NOT
  // asserted to converge to either: it assumes a one-way/nested design (each
  // subject rated by a different set of raters). Because the rater variance is
  // estimated from only k rater means, ICC(2,1) needs many raters as well as
  // many subjects; the mean over independent draws is used to average out that
  // (df = k-1) sampling noise.
  const params: IccParams = {
    subjects: 300,
    raters: 40,
    varSubject: 1,
    varRater: 0.4,
    varError: 0.6,
  };
  const pop = populationIcc(params); // agree = 0.5, consistency = 0.625
  const R = 16;
  let m2 = 0;
  let m3 = 0;
  for (let r = 0; r < R; r++) {
    const e = estimateICC(generateMatrix(params, 5000 + r * 13));
    m2 += e.icc2;
    m3 += e.icc3;
  }
  m2 /= R;
  m3 /= R;

  it('agreement estimand: mean ICC(2,1) approaches sigma_s^2/(s_s^2+s_r^2+s_e^2)', () => {
    expect(pop.agreement).toBeCloseTo(0.5, 12);
    expect(m2).toBeCloseTo(pop.agreement, 1); // |m2 - 0.5| < 0.05
    expect(Math.abs(m2 - pop.agreement)).toBeLessThan(0.03);
  });

  it('consistency estimand: mean ICC(3,1) approaches sigma_s^2/(s_s^2+s_e^2)', () => {
    expect(pop.consistency).toBeCloseTo(0.625, 12);
    expect(Math.abs(m3 - pop.consistency)).toBeLessThan(0.03);
  });
});

describe('rater bias separates agreement from consistency', () => {
  it('large rater variance: ICC(2,1) << ICC(3,1) at the population and in a large sample', () => {
    const params: IccParams = {
      subjects: 800,
      raters: 4,
      varSubject: 1,
      varRater: 1.5, // strong systematic rater differences
      varError: 0.3,
    };
    const pop = populationIcc(params);
    // agreement = 1/2.8 ≈ 0.357, consistency = 1/1.3 ≈ 0.769
    expect(pop.agreement).toBeCloseTo(1 / 2.8, 12);
    expect(pop.consistency).toBeCloseTo(1 / 1.3, 12);
    expect(pop.consistency - pop.agreement).toBeGreaterThan(0.3);

    const e = estimateICC(generateMatrix(params, 9001));
    expect(e.icc3 - e.icc2).toBeGreaterThan(0.25);
  });

  it('no rater variance: ICC(2,1) and ICC(3,1) coincide (agreement == consistency)', () => {
    const params: IccParams = {
      subjects: 800,
      raters: 4,
      varSubject: 1,
      varRater: 0,
      varError: 0.5,
    };
    const pop = populationIcc(params);
    expect(pop.agreement).toBeCloseTo(pop.consistency, 12);
    const e = estimateICC(generateMatrix(params, 4242));
    expect(Math.abs(e.icc2 - e.icc3)).toBeLessThan(0.03);
  });
});

describe('small-sample instability is visible', () => {
  it('a small pilot has a much larger spread of ICC(2,1) than a large study', () => {
    const base = { raters: 3, varSubject: 1, varRater: 0.1, varError: 0.4 };
    const small = generate({ ...base, subjects: 5 }, 123);
    const large = generate({ ...base, subjects: 60 }, 123);
    expect(small.spread.icc2).toBeGreaterThan(large.spread.icc2);
    // the small design is genuinely unstable
    expect(small.spread.icc2).toBeGreaterThan(0.1);
  });
});

describe('pivotLongToWide — unbalanced-data policy', () => {
  it('pivots complete long data into a subjects x raters matrix', () => {
    const rows: LongRow[] = [
      { id: 's1', rater: 'A', score: 3 },
      { id: 's1', rater: 'B', score: 4 },
      { id: 's2', rater: 'A', score: 5 },
      { id: 's2', rater: 'B', score: 6 },
    ];
    const p = pivotLongToWide(rows);
    expect(p.raterLabels).toEqual(['A', 'B']);
    expect(p.matrix).toEqual([
      [3, 4],
      [5, 6],
    ]);
    expect(p.droppedSubjects).toBe(0);
    expect(p.totalSubjects).toBe(2);
  });

  it('drops subjects with an incomplete rater set and reports the count', () => {
    const rows: LongRow[] = [
      { id: 's1', rater: 'A', score: 3 },
      { id: 's1', rater: 'B', score: 4 },
      { id: 's2', rater: 'A', score: 5 }, // missing rater B -> dropped
      { id: 's3', rater: 'A', score: 7 },
      { id: 's3', rater: 'B', score: 8 },
    ];
    const p = pivotLongToWide(rows);
    expect(p.keptIds).toEqual(['s1', 's3']);
    expect(p.matrix).toEqual([
      [3, 4],
      [7, 8],
    ]);
    expect(p.droppedSubjects).toBe(1);
    expect(p.totalSubjects).toBe(3);
  });

  it('reproduces the Shrout & Fleiss matrix from its long form', () => {
    const rows: LongRow[] = [];
    SHROUT_FLEISS_1979.forEach((row, i) =>
      row.forEach((score, j) =>
        rows.push({ id: `S${i + 1}`, rater: `J${j + 1}`, score })
      )
    );
    const p = pivotLongToWide(rows);
    expect(p.matrix).toEqual(SHROUT_FLEISS_1979);
    const e = estimateICC(p.matrix);
    expect(e.icc1).toBeCloseTo(0.17, 2);
    expect(e.icc2).toBeCloseTo(0.29, 2);
    expect(e.icc3).toBeCloseTo(0.71, 2);
  });
});
