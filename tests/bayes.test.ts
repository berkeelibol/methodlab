import { describe, it, expect } from 'vitest';
import {
  logBeta,
  betaPdf,
  betaCdf,
  regularizedIncompleteBeta,
  betaQuantile,
  normalPdf,
  analyzeProportion,
  analyzeMean,
  generateBayes,
  ingestBayes,
  isBinary01,
  integrateDensity,
  KNOWN_SIGMA,
  type BayesParams,
} from '../src/lib/stats/bayes';

// ---------------------------------------------------------------------------
// Reference values.
//
// All Beta CDF/quantile reference numbers below were produced with R 4.x
// (double precision, options(digits=17)) via pbeta()/qbeta()/dbeta(), and
// independently confirmed with Python scipy.stats.beta (v1.15). The commands
// and outputs are quoted at each assertion. pbeta values for integer shape
// parameters are additionally cross-checked against the Beta-Binomial identity
//   I_x(a, b) = P(Binomial(a + b - 1, x) >= a)      (Abramowitz & Stegun 26.5.24)
// which is evaluated directly (a fresh binomial sum) in a dedicated test below.
// ---------------------------------------------------------------------------

describe('special functions: logBeta / betaPdf', () => {
  it('logBeta matches ln B(a,b)', () => {
    // B(2,3) = 1/12  => ln = -2.484906649788
    expect(logBeta(2, 3)).toBeCloseTo(Math.log(1 / 12), 12);
    // B(1,1) = 1 => 0
    expect(logBeta(1, 1)).toBeCloseTo(0, 12);
  });

  it('betaPdf matches R dbeta', () => {
    // R: dbeta(0.5,2,2) = 1.5
    expect(betaPdf(0.5, 2, 2)).toBeCloseTo(1.5, 12);
    // Beta(1,1) is Uniform(0,1): density 1 everywhere, including the endpoints
    expect(betaPdf(0.3, 1, 1)).toBeCloseTo(1, 12);
    expect(betaPdf(0, 1, 1)).toBeCloseTo(1, 12);
    expect(betaPdf(1, 1, 1)).toBeCloseTo(1, 12);
    // Beta(1,b) density at 0 equals b: dbeta(0,1,4)=4
    expect(betaPdf(0, 1, 4)).toBeCloseTo(4, 12);
  });

  it('betaPdf integrates to 1 over [0,1]', () => {
    for (const [a, b] of [[3, 9], [2, 2], [8, 14], [1, 1]] as const) {
      let area = 0;
      const M = 20000;
      let prev = betaPdf(0.5 / M, a, b);
      for (let i = 1; i <= M; i++) {
        const x = (i + 0.5) / M;
        const cur = x < 1 ? betaPdf(x, a, b) : 0;
        area += ((prev + cur) / 2) * (1 / M);
        prev = cur;
      }
      expect(area).toBeCloseTo(1, 2);
    }
  });
});

describe('regularized incomplete beta (Beta CDF) vs R pbeta', () => {
  it('matches R pbeta to 1e-9', () => {
    // R: pbeta(0.3,3,9) = 0.68725954574999992
    expect(regularizedIncompleteBeta(0.3, 3, 9)).toBeCloseTo(0.6872595457499999, 9);
    // R: pbeta(0.5,2,2) = 0.5
    expect(betaCdf(0.5, 2, 2)).toBeCloseTo(0.5, 12);
    // R: pbeta(0.2,8,14) = 0.043052633178180179
    expect(betaCdf(0.2, 8, 14)).toBeCloseTo(0.04305263317818018, 9);
  });

  it('is monotone and hits 0 and 1 at the edges', () => {
    expect(betaCdf(0, 3, 9)).toBe(0);
    expect(betaCdf(1, 3, 9)).toBe(1);
    let prev = -1;
    for (let i = 0; i <= 20; i++) {
      const c = betaCdf(i / 20, 3, 9);
      expect(c).toBeGreaterThanOrEqual(prev);
      prev = c;
    }
  });

  it('satisfies the Beta-Binomial identity I_x(a,b)=P(Bin(a+b-1,x)>=a)', () => {
    // Independent reference: direct binomial upper-tail sum (A&S 26.5.24).
    function binomUpper(kMin: number, N: number, x: number): number {
      // sum_{j=kMin}^{N} C(N,j) x^j (1-x)^{N-j}
      let logC = 0; // log C(N, 0)
      let total = 0;
      for (let j = 0; j <= N; j++) {
        if (j > 0) logC += Math.log((N - j + 1) / j);
        if (j >= kMin) {
          total += Math.exp(logC + j * Math.log(x) + (N - j) * Math.log1p(-x));
        }
      }
      return total;
    }
    for (const [a, b, x] of [
      [3, 9, 0.3],
      [8, 14, 0.2],
      [2, 5, 0.4],
      [5, 5, 0.55],
    ] as const) {
      const N = a + b - 1;
      expect(regularizedIncompleteBeta(x, a, b)).toBeCloseTo(binomUpper(a, N, x), 9);
    }
  });
});

describe('betaQuantile vs R qbeta', () => {
  it('matches R qbeta to 1e-9', () => {
    // R: qbeta(0.025,3,9) = 0.060217734172906622
    expect(betaQuantile(0.025, 3, 9)).toBeCloseTo(0.06021773417290662, 9);
    // R: qbeta(0.975,3,9) = 0.51775585236017263
    expect(betaQuantile(0.975, 3, 9)).toBeCloseTo(0.5177558523601726, 9);
    // R: qbeta(0.5,3,9) = 0.23578552663582836
    expect(betaQuantile(0.5, 3, 9)).toBeCloseTo(0.2357855266358284, 9);
    // R: qbeta(0.025,8,14) = 0.1810716255401732
    expect(betaQuantile(0.025, 8, 14)).toBeCloseTo(0.1810716255401732, 9);
    // R: qbeta(0.975,8,14) = 0.56967548290412418
    expect(betaQuantile(0.975, 8, 14)).toBeCloseTo(0.5696754829041242, 9);
    // R: qbeta(0.025,2,2) = 0.094299324050246089
    expect(betaQuantile(0.025, 2, 2)).toBeCloseTo(0.09429932405024609, 9);
    // R: qbeta(0.975,2,2) = 0.9057006759497539
    expect(betaQuantile(0.975, 2, 2)).toBeCloseTo(0.9057006759497539, 9);
  });

  it('inverts betaCdf', () => {
    for (const p of [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975, 0.99]) {
      const q = betaQuantile(p, 4, 7);
      expect(betaCdf(q, 4, 7)).toBeCloseTo(p, 9);
    }
  });
});

describe('normalPdf', () => {
  it('matches the standard normal at 0 and 1', () => {
    expect(normalPdf(0, 0, 1)).toBeCloseTo(0.3989422804014327, 12);
    expect(normalPdf(1, 0, 1)).toBeCloseTo(0.2419707245191434, 12);
  });
});

// ---------------------------------------------------------------------------
// (a) Beta-Binomial posterior params + mean exact
// ---------------------------------------------------------------------------
describe('(a) proportion: exact posterior parameters and mean', () => {
  it('posterior is Beta(alpha+k, beta+n-k), mean=(alpha+k)/(alpha+beta+n)', () => {
    // prior Beta(1,1), data 2 successes out of 10 -> posterior Beta(3,9)
    const data = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    const r = analyzeProportion(1, 1, data);
    expect(r.k).toBe(2);
    expect(r.posteriorAlpha).toBe(3);
    expect(r.posteriorBeta).toBe(9);
    expect(r.posteriorMean).toBeCloseTo(3 / 12, 12); // (1+2)/(1+1+10)
    expect(r.mle).toBeCloseTo(0.2, 12);
    expect(r.priorMean).toBeCloseTo(0.5, 12);
  });

  it('posterior mean equals (alpha+k)/(alpha+beta+n) for an informative prior', () => {
    const data = [1, 1, 1, 0, 0]; // k=3, n=5
    const r = analyzeProportion(2, 8, data);
    expect(r.posteriorAlpha).toBe(5);
    expect(r.posteriorBeta).toBe(10);
    expect(r.posteriorMean).toBeCloseTo(5 / 15, 12); // (2+3)/(2+8+5)
  });
});

// ---------------------------------------------------------------------------
// (b) Normal-Normal posterior mean/var = precision weighting
// ---------------------------------------------------------------------------
describe('(b) mean: precision-weighted posterior matches the closed form', () => {
  it('matches hand-computed precision weighting', () => {
    // prior N(0, s0=2) -> prior precision 1/4; data: 4 obs, xbar=3, sigma=1
    const data = [2, 3, 4, 3]; // sum 12, xbar 3, n 4
    const r = analyzeMean(0, 2, data);
    const priorPrec = 1 / 4;
    const dataPrec = 4 / 1;
    const postPrec = priorPrec + dataPrec; // 4.25
    const postMean = (0 * priorPrec + 3 * dataPrec) / postPrec; // 12/4.25
    const postVar = 1 / postPrec;
    expect(r.posteriorVar).toBeCloseTo(postVar, 12);
    expect(r.posteriorSd).toBeCloseTo(Math.sqrt(postVar), 12);
    expect(r.posteriorMean).toBeCloseTo(postMean, 12);
    expect(r.mle).toBeCloseTo(3, 12);
    expect(r.sigma).toBe(KNOWN_SIGMA);
  });

  it('posterior mean lies between the prior mean and xbar (shrinkage)', () => {
    const data = [5, 5, 5, 5, 5]; // xbar 5
    const r = analyzeMean(0, 1, data);
    expect(r.posteriorMean).toBeGreaterThan(0);
    expect(r.posteriorMean).toBeLessThan(5);
  });
});

// ---------------------------------------------------------------------------
// (c) credible-interval endpoints match verified R quantiles
// ---------------------------------------------------------------------------
describe('(c) credible intervals match verified reference quantiles', () => {
  it('proportion CI = Beta(3,9) 2.5%/97.5% quantiles (R qbeta)', () => {
    // prior Beta(1,1) + 2/10 successes -> posterior Beta(3,9).
    // R: qbeta(0.025,3,9)=0.060217734172906622; qbeta(0.975,3,9)=0.51775585236017263
    const r = analyzeProportion(1, 1, [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]);
    expect(r.ci[0]).toBeCloseTo(0.06021773417290662, 9);
    expect(r.ci[1]).toBeCloseTo(0.5177558523601726, 9);
  });

  it('mean CI = posterior mean +/- 1.959963985 * posterior SD', () => {
    const data = [2, 3, 4, 3];
    const r = analyzeMean(0, 2, data);
    const z = 1.959963984540054;
    expect(r.ci[0]).toBeCloseTo(r.posteriorMean - z * (r.posteriorSd as number), 9);
    expect(r.ci[1]).toBeCloseTo(r.posteriorMean + z * (r.posteriorSd as number), 9);
  });
});

// ---------------------------------------------------------------------------
// (d) large n -> posterior mean -> true parameter (consistency)
// ---------------------------------------------------------------------------
describe('(d) consistency: posterior mean -> true value as n grows', () => {
  it('proportion posterior mean -> true theta', () => {
    const p: BayesParams = {
      model: 'proportion',
      alpha: 2,
      beta: 2,
      m0: 0,
      s0: 1,
      trueTheta: 0.7,
      trueMu: 0,
      n: 8000,
    };
    const r = generateBayes(p, 20260710);
    expect(r.posteriorMean).toBeCloseTo(0.7, 2); // within ~0.01
    // credible interval tightens well below the prior width
    expect(r.ci[1] - r.ci[0]).toBeLessThan(0.05);
  });

  it('mean posterior mean -> true mu', () => {
    const p: BayesParams = {
      model: 'mean',
      alpha: 1,
      beta: 1,
      m0: 0,
      s0: 3,
      trueTheta: 0,
      trueMu: 2.5,
      n: 8000,
    };
    const r = generateBayes(p, 987654);
    expect(r.posteriorMean).toBeCloseTo(2.5, 1); // within ~0.05
    expect(r.ci[1] - r.ci[0]).toBeLessThan(0.1);
  });
});

// ---------------------------------------------------------------------------
// (e) prior-data conflict: posterior between prior mean and MLE, -> MLE with n
// ---------------------------------------------------------------------------
describe('(e) prior-data conflict: ordering and movement toward the MLE', () => {
  it('posterior sits between the prior mean and the MLE, closer to MLE as n grows', () => {
    // prior Beta(2,18): prior mean 0.1, strongly favoring a small proportion.
    // true theta 0.7, so data pull upward. Assert ordering, not folklore numbers.
    const base: BayesParams = {
      model: 'proportion',
      alpha: 2,
      beta: 18,
      m0: 0,
      s0: 1,
      trueTheta: 0.7,
      trueMu: 0,
      n: 30,
    };
    const small = generateBayes({ ...base, n: 30 }, 424242);
    const large = generateBayes({ ...base, n: 300 }, 424242);

    for (const r of [small, large]) {
      expect(r.priorMean).toBeCloseTo(0.1, 12);
      // posterior strictly between prior mean and the MLE
      expect(r.posteriorMean).toBeGreaterThan(r.priorMean);
      expect(r.posteriorMean).toBeLessThan(r.mle);
    }
    // distance from the MLE shrinks with n (posterior moves toward the data)
    const dSmall = Math.abs(small.posteriorMean - small.mle);
    const dLarge = Math.abs(large.posteriorMean - large.mle);
    expect(dLarge).toBeLessThan(dSmall);
    expect(small.shift).toBeGreaterThan(0); // data moved the estimate up
  });

  it('mean model: posterior between prior mean and xbar, closer with n', () => {
    const base: BayesParams = {
      model: 'mean',
      alpha: 1,
      beta: 1,
      m0: 0,
      s0: 1, // moderately informative prior at 0
      trueTheta: 0,
      trueMu: 3,
      n: 20,
    };
    const small = generateBayes({ ...base, n: 20 }, 111);
    const large = generateBayes({ ...base, n: 400 }, 111);
    for (const r of [small, large]) {
      expect(r.posteriorMean).toBeGreaterThan(r.priorMean);
      expect(r.posteriorMean).toBeLessThan(r.mle);
    }
    expect(Math.abs(large.posteriorMean - large.mle)).toBeLessThan(
      Math.abs(small.posteriorMean - small.mle)
    );
  });
});

// ---------------------------------------------------------------------------
// (f) density functions integrate to ~1 numerically
// ---------------------------------------------------------------------------
describe('(f) densities integrate to ~1 on the grid', () => {
  it('proportion prior/likelihood/posterior each ~1', () => {
    const r = analyzeProportion(2, 3, [1, 1, 0, 1, 0, 0, 1]);
    expect(integrateDensity(r.densities, 'prior')).toBeCloseTo(1, 2);
    expect(integrateDensity(r.densities, 'likelihood')).toBeCloseTo(1, 2);
    expect(integrateDensity(r.densities, 'posterior')).toBeCloseTo(1, 2);
  });

  it('mean prior/likelihood/posterior each ~1', () => {
    const r = analyzeMean(0, 2, [1.2, 0.4, 2.1, -0.3, 0.9]);
    expect(integrateDensity(r.densities, 'prior')).toBeCloseTo(1, 1);
    expect(integrateDensity(r.densities, 'likelihood')).toBeCloseTo(1, 1);
    expect(integrateDensity(r.densities, 'posterior')).toBeCloseTo(1, 1);
  });
});

// ---------------------------------------------------------------------------
// (g) determinism
// ---------------------------------------------------------------------------
describe('(g) determinism', () => {
  const p: BayesParams = {
    model: 'proportion',
    alpha: 1,
    beta: 1,
    m0: 0,
    s0: 1,
    trueTheta: 0.6,
    trueMu: 0,
    n: 50,
  };
  it('same params + seed -> identical result', () => {
    const a = generateBayes(p, 777);
    const b = generateBayes(p, 777);
    expect(a.data).toEqual(b.data);
    expect(a.posteriorMean).toBe(b.posteriorMean);
    expect(a.ci).toEqual(b.ci);
  });
  it('different seeds -> different data', () => {
    const a = generateBayes(p, 1);
    const b = generateBayes(p, 2);
    expect(a.data).not.toEqual(b.data);
  });
  it('mean model is deterministic too', () => {
    const q: BayesParams = { ...p, model: 'mean', trueMu: 1.5 };
    expect(generateBayes(q, 42).posteriorMean).toBe(generateBayes(q, 42).posteriorMean);
  });
});

// ---------------------------------------------------------------------------
// sequential updating structure
// ---------------------------------------------------------------------------
describe('sequential updating', () => {
  it('has n+1 steps (prior + one per observation) and ends at the full posterior', () => {
    const r = analyzeProportion(1, 1, [1, 0, 1, 1, 0]);
    expect(r.sequence.length).toBe(6);
    expect(r.sequence[0].step).toBe(0);
    expect(r.sequence[0].mean).toBeCloseTo(0.5, 12); // prior mean
    const last = r.sequence[r.sequence.length - 1];
    expect(last.mean).toBeCloseTo(r.posteriorMean, 12);
    expect(last.lo).toBeCloseTo(r.ci[0], 9);
    expect(last.hi).toBeCloseTo(r.ci[1], 9);
  });

  it('mean model sequence ends at the full posterior', () => {
    const r = analyzeMean(0, 2, [1, 2, 3]);
    const last = r.sequence[r.sequence.length - 1];
    expect(last.mean).toBeCloseTo(r.posteriorMean, 12);
    expect(last.lo).toBeCloseTo(r.ci[0], 9);
  });
});

// ---------------------------------------------------------------------------
// upload path
// ---------------------------------------------------------------------------
describe('ingestBayes upload path', () => {
  const prior = { alpha: 1, beta: 1, m0: 0, s0: 5 };

  it('all-0/1 column -> proportion model', () => {
    expect(isBinary01([0, 1, 1, 0, 1])).toBe(true);
    const u = ingestBayes([1, 0, 1, 1, 0, 1], prior);
    expect(u.chosenModel).toBe('proportion');
    expect(u.result.k).toBe(4);
    expect(u.result.posteriorAlpha).toBe(5); // 1 + 4
    expect(u.result.posteriorBeta).toBe(3); // 1 + (6-4)
  });

  it('non-binary column -> mean model', () => {
    expect(isBinary01([0, 1, 2])).toBe(false);
    const u = ingestBayes([1.5, 2.5, 0.5, 3.0], prior);
    expect(u.chosenModel).toBe('mean');
    expect(u.result.mle).toBeCloseTo(1.875, 12);
  });

  it('drops non-finite rows with a count', () => {
    const u = ingestBayes([1, 0, NaN, 1, Infinity, 0], prior);
    expect(u.totalCount).toBe(6);
    expect(u.keptCount).toBe(4);
    expect(u.droppedCount).toBe(2);
    expect(u.chosenModel).toBe('proportion');
  });

  it('empty kept column is treated as the mean model (isBinary01 false)', () => {
    const u = ingestBayes([NaN, Infinity], prior);
    expect(u.keptCount).toBe(0);
    expect(u.chosenModel).toBe('mean');
  });
});
