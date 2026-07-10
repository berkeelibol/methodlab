/**
 * Descriptive statistics helpers. Pure functions, no DOM — unit-tested against
 * known values in tests/descriptive.test.ts.
 */

/** Arithmetic mean. Returns NaN for an empty array. */
export function mean(xs: readonly number[]): number {
  const n = xs.length;
  if (n === 0) return NaN;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += xs[i];
  return sum / n;
}

/**
 * Sample standard deviation (Bessel-corrected, divides by n - 1).
 * Returns NaN for arrays of length < 2.
 */
export function sd(xs: readonly number[]): number {
  const n = xs.length;
  if (n < 2) return NaN;
  const m = mean(xs);
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = xs[i] - m;
    ss += d * d;
  }
  return Math.sqrt(ss / (n - 1));
}

/** Standard error of the mean: sample sd / sqrt(n). */
export function se(xs: readonly number[]): number {
  const n = xs.length;
  if (n < 2) return NaN;
  return sd(xs) / Math.sqrt(n);
}

export interface HistogramBin {
  x0: number;
  x1: number;
  count: number;
}

/**
 * Bin `xs` into `binCount` equal-width bins spanning [min, max].
 * Values equal to the overall max fall into the last bin.
 * Returns an empty array if there are no values.
 */
export function histogram(xs: readonly number[], binCount = 30): HistogramBin[] {
  const n = xs.length;
  if (n === 0 || binCount < 1) return [];

  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    if (xs[i] < lo) lo = xs[i];
    if (xs[i] > hi) hi = xs[i];
  }

  // Degenerate case: all values identical → a single unit-width bin.
  if (lo === hi) {
    return [{ x0: lo, x1: lo + 1, count: n }];
  }

  const width = (hi - lo) / binCount;
  const bins: HistogramBin[] = [];
  for (let b = 0; b < binCount; b++) {
    bins.push({ x0: lo + b * width, x1: lo + (b + 1) * width, count: 0 });
  }

  for (let i = 0; i < n; i++) {
    let idx = Math.floor((xs[i] - lo) / width);
    if (idx >= binCount) idx = binCount - 1; // include the max value
    if (idx < 0) idx = 0;
    bins[idx].count++;
  }

  return bins;
}
