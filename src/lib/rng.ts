/**
 * Seeded pseudo-random number generation for reproducible simulations.
 *
 * Simulations MUST use these helpers and never `Math.random()`, so that a given
 * (params, seed) pair always produces identical output — a correctness
 * requirement for the site.
 */

/** A function that returns a float in [0, 1). */
export type Rng = () => number;

/**
 * mulberry32 — a small, fast, well-distributed 32-bit seeded PRNG.
 * Returns a generator function; each call yields the next float in [0, 1).
 */
export function mulberry32(seed: number): Rng {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Standard normal deviate via the Box-Muller transform, drawn from a seeded
 * stream. Pass `mean` and `sd` to shift/scale.
 */
export function randNormal(rng: Rng, mean = 0, sd = 1): number {
  // Guard against u1 === 0 (log(0) = -Infinity).
  let u1 = rng();
  while (u1 === 0) u1 = rng();
  const u2 = rng();
  const z0 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + sd * z0;
}

/** Uniform integer in the inclusive range [min, max]. */
export function randInt(rng: Rng, min: number, max: number): number {
  const lo = Math.ceil(min);
  const hi = Math.floor(max);
  return lo + Math.floor(rng() * (hi - lo + 1));
}

/**
 * Sample `k` elements from `arr` without replacement (partial Fisher-Yates).
 * If `k >= arr.length`, returns a shuffled copy of the whole array.
 */
export function sample<T>(rng: Rng, arr: readonly T[], k: number): T[] {
  const pool = arr.slice();
  const n = pool.length;
  const count = Math.min(k, n);
  for (let i = 0; i < count; i++) {
    const j = i + Math.floor(rng() * (n - i));
    const tmp = pool[i];
    pool[i] = pool[j];
    pool[j] = tmp;
  }
  return pool.slice(0, count);
}

/**
 * Derive a fresh (but non-`Math.random`) seed for a "re-roll" UI action.
 * Combines a time source with the current seed so successive re-rolls differ
 * while never touching `Math.random`.
 */
export function nextSeed(currentSeed: number): number {
  const t =
    typeof performance !== 'undefined' && typeof performance.now === 'function'
      ? Math.floor(performance.now() * 1000)
      : Date.now();
  return (Math.imul(currentSeed ^ t, 2654435761) ^ (t >>> 3)) >>> 0;
}
