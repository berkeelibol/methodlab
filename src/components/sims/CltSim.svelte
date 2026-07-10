<script lang="ts">
  /**
   * CltSim — draws `samples` samples of size n from a chosen population and
   * quantifies the RATE at which the standardized mean Z = (xbar - mu) /
   * (sigma/sqrt(n)) approaches normality, via its empirical skewness and
   * excess kurtosis as functions of n, against the closed-form
   * gamma1(population)/sqrt(n) and gamma2(population)/n curves. Also shows
   * the raw-sum-vs-standardized-mean contrast: the raw sum's variance grows
   * with n (Var(sum) = n*sigma^2) while the standardized mean's variance
   * stays ~1 at every n — only the STANDARDIZED shape converges.
   *
   * Distinct from SamplingDistSim (the standard-error / CLT-not-kicked-in
   * module): this component does not show standard error or CI coverage; it
   * is about convergence RATE (skewness/kurtosis vs n) across a wider
   * population-shape gallery, including bimodal and heavy-tailed shapes that
   * sampling.ts does not offer.
   *
   * All model logic lives in src/lib/stats/clt.ts (pure, seeded,
   * unit-tested; reuses sampling.ts's generate() for normal/uniform/skewed/
   * custom populations). This component is control + view wiring only.
   *
   * mode="upload": an uploaded numeric column becomes the population and is
   * resampled with replacement; no theoretical curve is available for
   * arbitrary uploaded data, stated plainly in the UI.
   */
  import * as Plot from '@observablehq/plot';
  import Papa from 'papaparse';
  import SimPanel, {
    initialSimState,
    type ParamSpec,
    type Preset,
    type SimState,
  } from '../core/SimPanel.svelte';
  import DataUpload, { type MappedData } from '../core/DataUpload.svelte';
  import DynamicSentence from '../core/DynamicSentence.svelte';
  import {
    generate,
    ingestClt,
    normalPdf,
    CONVERGENCE_N_GRID,
    type Population,
    type CltParams,
  } from '../../lib/stats/clt';

  interface Props {
    mode?: 'builtin' | 'upload';
  }
  let { mode = 'builtin' }: Props = $props();

  const POP_LABEL: Record<Population, string> = {
    normal: 'normal',
    uniform: 'uniform',
    skewed: 'right-skewed (exponential)',
    bimodal: 'bimodal',
    heavytail: 'heavy-tailed (Pareto)',
    custom: 'uploaded',
  };

  // ---- controls -------------------------------------------------------------
  const builtinSchema: ParamSpec[] = [
    {
      key: 'population',
      label: 'Population shape',
      type: 'select',
      options: [
        { label: 'Normal', value: 'normal' },
        { label: 'Uniform', value: 'uniform' },
        { label: 'Right-skewed (exponential)', value: 'skewed' },
        { label: 'Bimodal (two peaks)', value: 'bimodal' },
        { label: 'Heavy-tailed (Pareto)', value: 'heavytail' },
      ],
      default: 'normal',
    },
    { key: 'n', label: 'Sample size (n)', type: 'int', min: 2, max: 300, step: 1, default: 10 },
    { key: 'samples', label: 'Replications', type: 'int', min: 500, max: 8000, step: 500, default: 2000 },
  ];

  const uploadSchema: ParamSpec[] = [
    { key: 'n', label: 'Resample size (n)', type: 'int', min: 2, max: 300, step: 1, default: 10 },
    { key: 'samples', label: 'Replications', type: 'int', min: 500, max: 8000, step: 500, default: 2000 },
  ];

  const builtinPresets: Preset[] = [
    { label: 'Normal population (already Gaussian)', values: { population: 'normal', n: 10, samples: 2000 } },
    { label: 'Skewed, small n (CLT not yet visible)', values: { population: 'skewed', n: 5, samples: 3000 } },
    { label: 'Skewed, large n (CLT kicks in)', values: { population: 'skewed', n: 100, samples: 2000 } },
    { label: 'Bimodal population', values: { population: 'bimodal', n: 10, samples: 2000 } },
    { label: 'Heavy-tailed population (Pareto)', values: { population: 'heavytail', n: 30, samples: 2000 } },
  ];

  const uploadPresets: Preset[] = [
    { label: 'Resample n = 10', values: { n: 10, samples: 2000 } },
    { label: 'Tiny resample n = 3', values: { n: 3, samples: 3000 } },
    { label: 'Large resample n = 100', values: { n: 100, samples: 2000 } },
  ];

  const schema = mode === 'upload' ? uploadSchema : builtinSchema;
  const presets = mode === 'upload' ? uploadPresets : builtinPresets;

  // ---- state ------------------------------------------------------------
  // Seed the parent state with the exact state SimPanel lands on (first
  // preset merged over schema defaults) so the server-rendered HTML matches
  // the controls before hydration.
  let sim = $state<SimState>(initialSimState(schema, presets));
  let reveal = $state(false);

  let uploaded = $state<number[] | null>(null);
  let uploadInfo = $state<{ kept: number; dropped: number; total: number; col: string } | null>(null);
  let uploadError = $state('');
  let sampleLoading = $state(false);

  const population = $derived<Population>(
    mode === 'upload' ? 'custom' : ((sim.values.population as Population) ?? 'normal')
  );

  const ready = $derived(mode !== 'upload' || (uploaded !== null && uploaded.length >= 2));

  const params = $derived<CltParams>({
    population,
    n: Number(sim.values.n ?? 10),
    samples: Number(sim.values.samples ?? 2000),
    customValues: uploaded ?? undefined,
  });

  const result = $derived(ready ? generate(params, sim.seed) : null);

  // ---- upload handlers ----------------------------------------------------
  function ingestRows(rows: Record<string, string>[], col: string) {
    const r = ingestClt(rows, 'value');
    uploaded = r.values;
    uploadInfo = { kept: r.values.length, dropped: r.droppedCount, total: r.totalRows, col };
  }

  function onUpload(data: MappedData) {
    uploadError = '';
    ingestRows(data.rows, data.mapping.value);
  }

  async function loadSample() {
    sampleLoading = true;
    uploadError = '';
    try {
      const url = `${import.meta.env.BASE_URL}data/sample-clt.csv`;
      const text = await (await fetch(url)).text();
      const parsed = Papa.parse<Record<string, string>>(text, { header: true, skipEmptyLines: true });
      ingestRows(parsed.data, 'value');
    } catch (err) {
      uploadError = `Could not load the bundled example: ${(err as Error).message}`;
    } finally {
      sampleLoading = false;
    }
  }

  // ---- charts -------------------------------------------------------------
  const AXIS = { fontFamily: 'var(--font-sans)' };

  let zEl = $state<HTMLDivElement | null>(null);
  let skewEl = $state<HTMLDivElement | null>(null);
  let kurtEl = $state<HTMLDivElement | null>(null);
  let sumVarEl = $state<HTMLDivElement | null>(null);
  let zVarEl = $state<HTMLDivElement | null>(null);

  function widthOf(el: HTMLDivElement | null): number {
    return Math.max(240, el?.clientWidth || 280);
  }

  function histogram(xs: number[], binCount: number): { x0: number; x1: number; count: number }[] {
    if (xs.length === 0) return [];
    let lo = Infinity;
    let hi = -Infinity;
    for (const x of xs) {
      if (x < lo) lo = x;
      if (x > hi) hi = x;
    }
    if (lo === hi) return [{ x0: lo, x1: lo + 1, count: xs.length }];
    const width = (hi - lo) / binCount;
    const bins = Array.from({ length: binCount }, (_, b) => ({ x0: lo + b * width, x1: lo + (b + 1) * width, count: 0 }));
    for (const x of xs) {
      let idx = Math.floor((x - lo) / width);
      if (idx >= binCount) idx = binCount - 1;
      if (idx < 0) idx = 0;
      bins[idx].count++;
    }
    return bins;
  }

  // Chart 1: histogram of the standardized mean Z, with the standard-normal
  // density overlaid on reveal.
  $effect(() => {
    if (!zEl || !result) return;
    const bins = histogram(result.z, 30);
    const binW = bins.length ? bins[0].x1 - bins[0].x0 : 1;
    const total = result.z.length || 1;
    const rects = bins.map((b) => ({ x0: b.x0, x1: b.x1, dens: b.count / (total * binW) }));
    const marks: Plot.Markish[] = [
      Plot.rectY(rects, { x1: 'x0', x2: 'x1', y: 'dens', fill: 'var(--highlight)' }),
    ];
    if (reveal) {
      const lo = bins.length ? bins[0].x0 : -4;
      const hi = bins.length ? bins[bins.length - 1].x1 : 4;
      const xs = Array.from({ length: 200 }, (_, i) => lo + ((hi - lo) * i) / 199);
      const curve = xs.map((x) => ({ x, d: normalPdf(x, 0, 1) }));
      marks.push(Plot.line(curve, { x: 'x', y: 'd', stroke: 'var(--accent)', strokeWidth: 2 }));
      marks.push(Plot.ruleX([0], { stroke: 'var(--accent)', strokeDasharray: '4 3' }));
    }
    marks.push(Plot.ruleY([0]));
    zEl.replaceChildren(
      Plot.plot({
        width: widthOf(zEl),
        height: 240,
        marginLeft: 44,
        style: AXIS,
        x: { label: 'Z = (x̄ − μ) / (σ/√n) →' },
        y: { label: '↑ Density', grid: true },
        marks,
      })
    );
  });

  // Chart 2a/2b: convergence-rate panel. |skewness Z| and |excess kurtosis Z|
  // across CONVERGENCE_N_GRID, empirical always shown; theoretical curves
  // (gamma1/sqrt(n), gamma2/n) shown on reveal only.
  $effect(() => {
    if (!skewEl || !result) return;
    const data = result.convergence;
    const marks: Plot.Markish[] = [
      Plot.line(data, { x: 'n', y: (d) => Math.abs(d.skewnessZ), stroke: 'var(--line-strong)' }),
      Plot.dot(data, { x: 'n', y: (d) => Math.abs(d.skewnessZ), fill: 'var(--line-strong)', r: 3 }),
    ];
    if (reveal && result.hasTheoretical) {
      marks.push(
        Plot.line(data, {
          x: 'n',
          y: (d) => Math.abs(d.theoreticalSkewnessZ),
          stroke: 'var(--accent)',
          strokeWidth: 2,
          strokeDasharray: '4 3',
        })
      );
    }
    marks.push(Plot.ruleY([0]));
    skewEl.replaceChildren(
      Plot.plot({
        width: widthOf(skewEl),
        height: 220,
        marginLeft: 44,
        style: AXIS,
        x: { type: 'log', label: 'n (log scale) →', ticks: [...CONVERGENCE_N_GRID] },
        y: { label: '↑ |skewness Z|', grid: true },
        marks,
      })
    );
  });

  $effect(() => {
    if (!kurtEl || !result) return;
    const data = result.convergence;
    const marks: Plot.Markish[] = [
      Plot.line(data, { x: 'n', y: (d) => Math.abs(d.excessKurtosisZ), stroke: 'var(--highlight)' }),
      Plot.dot(data, { x: 'n', y: (d) => Math.abs(d.excessKurtosisZ), fill: 'var(--highlight)', r: 3 }),
    ];
    if (reveal && result.hasTheoretical) {
      marks.push(
        Plot.line(data, {
          x: 'n',
          y: (d) => Math.abs(d.theoreticalExcessKurtosisZ),
          stroke: 'var(--accent)',
          strokeWidth: 2,
          strokeDasharray: '4 3',
        })
      );
    }
    marks.push(Plot.ruleY([0]));
    kurtEl.replaceChildren(
      Plot.plot({
        width: widthOf(kurtEl),
        height: 220,
        marginLeft: 44,
        style: AXIS,
        x: { type: 'log', label: 'n (log scale) →', ticks: [...CONVERGENCE_N_GRID] },
        y: { label: '↑ |excess kurtosis Z|', grid: true },
        marks,
      })
    );
  });

  // Chart 3a/3b: raw sum vs standardized mean. The raw sum's variance grows
  // as n*sigma^2 (its SCALE diverges); the standardized mean's variance
  // stays ~1 at every n (its SHAPE is what converges). Always shown — this is
  // a scaling identity, not a hidden generating-model parameter.
  $effect(() => {
    if (!sumVarEl || !result) return;
    const data = result.convergence;
    sumVarEl.replaceChildren(
      Plot.plot({
        width: widthOf(sumVarEl),
        height: 220,
        marginLeft: 52,
        style: AXIS,
        x: { type: 'log', label: 'n (log scale) →', ticks: [...CONVERGENCE_N_GRID] },
        y: { type: 'log', label: '↑ Var(raw sum), log scale', grid: true },
        marks: [
          Plot.line(data, { x: 'n', y: 'varSumTheoretical', stroke: 'var(--accent)', strokeWidth: 2, strokeDasharray: '4 3' }),
          Plot.line(data, { x: 'n', y: 'varSumEmpirical', stroke: 'var(--line-strong)' }),
          Plot.dot(data, { x: 'n', y: 'varSumEmpirical', fill: 'var(--line-strong)', r: 3 }),
        ],
      })
    );
  });

  $effect(() => {
    if (!zVarEl || !result) return;
    const data = result.convergence;
    zVarEl.replaceChildren(
      Plot.plot({
        width: widthOf(zVarEl),
        height: 220,
        marginLeft: 44,
        style: AXIS,
        x: { type: 'log', label: 'n (log scale) →', ticks: [...CONVERGENCE_N_GRID] },
        y: { label: '↑ Var(Z)', domain: [0, 2], grid: true },
        marks: [
          Plot.ruleY([1], { stroke: 'var(--accent)', strokeWidth: 2, strokeDasharray: '4 3' }),
          Plot.line(data, { x: 'n', y: 'varZEmpirical', stroke: 'var(--highlight)' }),
          Plot.dot(data, { x: 'n', y: 'varZEmpirical', fill: 'var(--highlight)', r: 3 }),
        ],
      })
    );
  });

  // ---- downloads ------------------------------------------------------------
  function getSVG(): SVGSVGElement | null {
    return zEl?.querySelector('svg') ?? null;
  }

  function getCSV(): string {
    if (!result) return 'replication,z,raw_sum\n';
    const lines = ['replication,z,raw_sum'];
    result.z.forEach((z, i) => lines.push(`${i + 1},${z},${result.rawSum[i]}`));
    return lines.join('\n') + '\n';
  }

  function fmt(x: number, d = 3): string {
    return Number.isFinite(x) ? x.toFixed(d) : '—';
  }

  const popName = $derived(POP_LABEL[population]);
</script>

{#if mode === 'upload'}
  <DataUpload roles={['value']} minRows={2} ondata={onUpload} />

  <div class="sample-load">
    <button type="button" class="btn" onclick={loadSample} disabled={sampleLoading}>
      {sampleLoading ? 'Loading…' : 'Load the bundled sample dataset'}
    </button>
    <span class="sample-load__hint">one numeric column, resampled with replacement</span>
  </div>

  {#if uploadError}
    <p class="notice notice--error" role="alert">{uploadError}</p>
  {/if}

  {#if uploadInfo && uploadInfo.dropped > 0}
    <DynamicSentence
      template={'{dropped} of {total} rows were dropped as blank or non-numeric; {kept} numeric values were kept.'}
      values={{ dropped: uploadInfo.dropped, total: uploadInfo.total, kept: uploadInfo.kept }}
    />
  {/if}
{/if}

{#if ready}
  <SimPanel {schema} {presets} onchange={(s) => (sim = s)} {getCSV} {getSVG}>
    <div class="reveal">
      <button
        type="button"
        class="btn"
        class:btn--on={reveal}
        aria-pressed={reveal}
        onclick={() => (reveal = !reveal)}
      >
        {reveal ? 'Hide the generating model' : 'Reveal the generating model'}
      </button>
      {#if reveal && result}
        <span class="reveal__truth">
          {#if result.hasTheoretical}
            γ1(X) = {fmt(result.popSkewness)} · γ2(X) = {fmt(result.popExcessKurtosis)} ·
            γ1(x̄) = γ1(X)/√n · γ2(x̄) = γ2(X)/n
          {:else}
            γ1(X) ≈ {fmt(result.popSkewness)} · γ2(X) ≈ {fmt(result.popExcessKurtosis)} (empirical, from the uploaded data — no theoretical curve for arbitrary data)
          {/if}
        </span>
      {/if}
    </div>

    <div class="charts">
      <figure class="charts__cell charts__cell--wide">
        <figcaption>Standardized mean Z (n = {params.n}, {params.samples} replications)</figcaption>
        <div class="chart" bind:this={zEl} role="img"
             aria-label={`Histogram of the standardized sample mean Z for n = ${params.n} from a ${popName} population`}></div>
      </figure>

      <figure class="charts__cell charts__cell--wide">
        <figcaption>Convergence rate: |skewness| and |excess kurtosis| of Z vs n</figcaption>
        <div class="charts__pair">
          <div class="chart" bind:this={skewEl} role="img"
               aria-label="Empirical absolute skewness of the standardized mean across sample sizes, with the theoretical curve on reveal"></div>
          <div class="chart" bind:this={kurtEl} role="img"
               aria-label="Empirical absolute excess kurtosis of the standardized mean across sample sizes, with the theoretical curve on reveal"></div>
        </div>
      </figure>

      <figure class="charts__cell charts__cell--wide">
        <figcaption>Raw sum vs standardized mean: scale diverges, shape converges</figcaption>
        <div class="charts__pair">
          <div class="chart" bind:this={sumVarEl} role="img"
               aria-label="Variance of the raw sum grows with n, matching n times the population variance"></div>
          <div class="chart" bind:this={zVarEl} role="img"
               aria-label="Variance of the standardized mean Z stays close to 1 at every sample size"></div>
        </div>
      </figure>
    </div>
  </SimPanel>

  <div class="sim-readout">
    {#if result}
      {#if result.hasTheoretical}
        <DynamicSentence
          template={'At n = {n} from a {pop} population, the standardized mean’s empirical skewness is {skewEmp} (theoretical γ1/√n = {skewTheo}) and its empirical excess kurtosis is {kurtEmp} (theoretical γ2/n = {kurtTheo}), from {samples} replications.'}
          values={{
            n: params.n,
            pop: popName,
            skewEmp: fmt(result.skewnessZ),
            skewTheo: fmt(result.theoreticalSkewnessZ),
            kurtEmp: fmt(result.excessKurtosisZ),
            kurtTheo: fmt(result.theoreticalExcessKurtosisZ),
            samples: params.samples,
          }}
        />
      {:else}
        <DynamicSentence
          template={'At n = {n} resampled from the uploaded data, the standardized mean’s empirical skewness is {skewEmp} and excess kurtosis is {kurtEmp}, from {samples} replications. No theoretical curve is available for arbitrary uploaded data.'}
          values={{
            n: params.n,
            skewEmp: fmt(result.skewnessZ),
            kurtEmp: fmt(result.excessKurtosisZ),
            samples: params.samples,
          }}
        />
      {/if}
    {/if}
  </div>
{:else}
  <p class="upload-hint" role="note">
    Upload a CSV and map a numeric column to <code>value</code>, or load the bundled sample dataset above.
  </p>
{/if}

<style>
  .reveal {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-s);
  }
  .reveal__truth {
    font-family: var(--font-mono);
    font-size: var(--step--1);
    color: var(--accent);
  }

  .charts {
    display: grid;
    gap: var(--space-m);
  }
  .charts__cell {
    margin: 0;
    min-width: 0;
  }
  .charts__cell figcaption {
    font-size: var(--step--1);
    font-weight: 600;
    color: var(--ink-soft);
    margin-bottom: var(--space-2xs);
  }
  .charts__pair {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--space-m);
  }
  @media (max-width: 40rem) {
    .charts__pair {
      grid-template-columns: 1fr;
    }
  }

  .chart {
    width: 100%;
  }
  .chart :global(svg) {
    max-width: 100%;
    height: auto;
    font-family: var(--font-sans);
  }

  .btn {
    font-family: var(--font-sans);
    font-size: var(--step--1);
    padding: var(--space-2xs) var(--space-s);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius);
    background: var(--paper);
    color: var(--ink);
    cursor: pointer;
  }
  .btn:hover:not(:disabled) {
    border-color: var(--highlight);
  }
  .btn:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .btn--on {
    background: var(--highlight);
    border-color: var(--highlight);
    color: #fff;
  }

  .sim-readout {
    margin-top: var(--space-m);
  }

  .sample-load {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: var(--space-s);
    margin-top: var(--space-m);
  }
  .sample-load__hint {
    font-size: var(--step--1);
    color: var(--ink-faint);
  }

  .notice {
    margin: var(--space-m) 0 0;
    padding: var(--space-s) var(--space-m);
    border: 1px dashed var(--line-strong);
    border-radius: var(--radius);
    font-size: var(--step--1);
    color: var(--ink-soft);
  }
  .notice--error {
    border-style: solid;
    border-color: var(--accent);
    color: var(--accent);
  }

  .upload-hint {
    margin: var(--space-m) 0 0;
    padding: var(--space-s) var(--space-m);
    border: 1px dashed var(--line-strong);
    border-radius: var(--radius);
    font-size: var(--step--1);
    color: var(--ink-soft);
  }
</style>
