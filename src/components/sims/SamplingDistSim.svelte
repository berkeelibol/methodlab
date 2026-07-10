<script lang="ts">
  /**
   * SamplingDistSim — draws `samples` samples of size `n` from a chosen
   * population and shows three linked charts: the population, one current
   * sample, and the histogram of sample means. It compares the empirical
   * standard error of the mean against the theoretical sigma / sqrt(n) and
   * reports the coverage of nominal-95% intervals.
   *
   * All model logic lives in src/lib/stats/sampling.ts (pure, seeded,
   * unit-tested). This component is control + view wiring only.
   *
   * mode="upload": an uploaded numeric column becomes the population and is
   * resampled with replacement; the same charts and sentence apply.
   */
  import * as Plot from '@observablehq/plot';
  import SimPanel, {
    type ParamSpec,
    type Preset,
    type SimState,
  } from '../core/SimPanel.svelte';
  import DataUpload, { type MappedData } from '../core/DataUpload.svelte';
  import DynamicSentence from '../core/DynamicSentence.svelte';
  import { histogram } from '../../lib/stats/descriptive';
  import {
    generate,
    populationInfo,
    normalPdf,
    type Population,
    type SamplingParams,
  } from '../../lib/stats/sampling';

  interface Props {
    mode?: 'builtin' | 'upload';
  }
  let { mode = 'builtin' }: Props = $props();

  const POP_LABEL: Record<Population, string> = {
    normal: 'normal',
    uniform: 'uniform',
    skewed: 'right-skewed',
    likert: '5-point Likert',
    custom: 'uploaded',
  };

  // ---- controls -----------------------------------------------------------
  const builtinSchema: ParamSpec[] = [
    {
      key: 'population',
      label: 'Population shape',
      type: 'select',
      options: [
        { label: 'Normal', value: 'normal' },
        { label: 'Uniform', value: 'uniform' },
        { label: 'Right-skewed (exponential)', value: 'skewed' },
        { label: 'Likert 1–5 (discrete)', value: 'likert' },
      ],
      default: 'normal',
    },
    { key: 'n', label: 'Sample size (n)', type: 'int', min: 2, max: 200, step: 1, default: 30 },
    { key: 'samples', label: 'Number of samples', type: 'int', min: 50, max: 3000, step: 50, default: 800 },
  ];

  const uploadSchema: ParamSpec[] = [
    { key: 'n', label: 'Resample size (n)', type: 'int', min: 2, max: 200, step: 1, default: 30 },
    { key: 'samples', label: 'Number of resamples', type: 'int', min: 50, max: 3000, step: 50, default: 800 },
  ];

  const builtinPresets: Preset[] = [
    { label: 'Small pilot study', values: { population: 'normal', n: 12, samples: 800 } },
    { label: 'Large survey', values: { population: 'likert', n: 120, samples: 800 } },
    { label: 'Skewed + tiny n (CLT not kicked in)', values: { population: 'skewed', n: 4, samples: 1500 } },
    { label: 'Uniform, moderate n', values: { population: 'uniform', n: 30, samples: 800 } },
  ];

  const uploadPresets: Preset[] = [
    { label: 'Resample n = 30', values: { n: 30, samples: 800 } },
    { label: 'Tiny resamples n = 5', values: { n: 5, samples: 1500 } },
    { label: 'Large resamples n = 100', values: { n: 100, samples: 800 } },
  ];

  const schema = mode === 'upload' ? uploadSchema : builtinSchema;
  const presets = mode === 'upload' ? uploadPresets : builtinPresets;

  // ---- state --------------------------------------------------------------
  let sim = $state<SimState>({ values: {}, seed: 0 });
  let reveal = $state(false);
  let uploaded = $state<number[] | null>(null);
  let uploadInfo = $state<{ rows: number; col: string } | null>(null);

  let popEl = $state<HTMLDivElement | null>(null);
  let sampleEl = $state<HTMLDivElement | null>(null);
  let meansEl = $state<HTMLDivElement | null>(null);

  const population = $derived<Population>(
    mode === 'upload' ? 'custom' : ((sim.values.population as Population) ?? 'normal')
  );

  const ready = $derived(mode !== 'upload' || (uploaded !== null && uploaded.length >= 2));

  const params = $derived<SamplingParams>({
    population,
    n: Number(sim.values.n ?? 30),
    samples: Number(sim.values.samples ?? 800),
    customValues: uploaded ?? undefined,
  });

  const result = $derived(ready ? generate(params, sim.seed) : null);

  function onUpload(data: MappedData) {
    const col = data.mapping.value;
    const vals = data.rows
      .map((r) => Number(r.value))
      .filter((x) => Number.isFinite(x));
    uploaded = vals;
    uploadInfo = { rows: vals.length, col };
  }

  // ---- charts -------------------------------------------------------------
  const AXIS = {
    fontFamily: 'var(--font-sans)',
  };

  function widthOf(el: HTMLDivElement | null): number {
    return Math.max(280, el?.clientWidth || 320);
  }

  // Population chart: histogram (or bars for discrete) + optional true model.
  $effect(() => {
    if (!popEl || !result) return;
    const info = populationInfo(population, uploaded ?? undefined);
    const draws = result.populationDraws;
    const marks: Plot.Markish[] = [];

    if (info.discrete && info.pmf) {
      // discrete population: relative-frequency bars + true pmf dots on reveal
      const n = draws.length || 1;
      const counts = new Map<number, number>();
      for (const v of draws) counts.set(v, (counts.get(v) ?? 0) + 1);
      const bars = info.pmf.map((p) => ({ value: p.value, prob: (counts.get(p.value) ?? 0) / n }));
      marks.push(
        Plot.barY(bars, { x: 'value', y: 'prob', fill: 'var(--line-strong)', inset: 6 })
      );
      if (reveal) {
        marks.push(Plot.dot(info.pmf, { x: 'value', y: 'prob', fill: 'var(--accent)', r: 4 }));
        marks.push(Plot.ruleY([0]));
      }
    } else {
      const bins = histogram(draws, 32);
      const binW = bins.length ? bins[0].x1 - bins[0].x0 : 1;
      const total = draws.length || 1;
      // y = relative frequency density so the true pdf overlays directly
      const rects = bins.map((b) => ({ x0: b.x0, x1: b.x1, dens: b.count / (total * binW) }));
      marks.push(
        Plot.rectY(rects, { x1: 'x0', x2: 'x1', y: 'dens', fill: 'var(--line-strong)' })
      );
      if (reveal && info.density) {
        const [lo, hi] = info.range;
        const xs = Array.from({ length: 200 }, (_, i) => lo + ((hi - lo) * i) / 199);
        const curve = xs.map((x) => ({ x, d: info.density!(x) }));
        marks.push(Plot.line(curve, { x: 'x', y: 'd', stroke: 'var(--accent)', strokeWidth: 2 }));
      }
    }
    if (reveal) marks.push(Plot.ruleX([result.popMean], { stroke: 'var(--accent)', strokeDasharray: '4 3' }));
    marks.push(Plot.ruleY([0]));

    popEl.replaceChildren(
      Plot.plot({
        width: widthOf(popEl),
        height: 220,
        marginLeft: 44,
        style: AXIS,
        x: { label: 'Value →' },
        y: { label: '↑ Density', grid: true },
        marks,
      })
    );
  });

  // Current sample chart: the n raw observations, with the sample mean rule.
  $effect(() => {
    if (!sampleEl || !result) return;
    const xs = result.currentSample;
    sampleEl.replaceChildren(
      Plot.plot({
        width: widthOf(sampleEl),
        height: 220,
        marginLeft: 44,
        style: AXIS,
        x: { label: 'Value →' },
        y: { label: '↑ Count', grid: true },
        marks: [
          Plot.rectY(xs, Plot.binX({ y: 'count' }, { x: (d: number) => d, fill: 'var(--highlight)', thresholds: Math.min(20, Math.max(5, Math.round(xs.length / 2))) })),
          Plot.ruleX([result.currentSampleMean], { stroke: 'var(--accent)', strokeWidth: 2 }),
          Plot.ruleY([0]),
        ],
      })
    );
  });

  // Sampling distribution of the mean: histogram + normal(mu, sigma/sqrt n) on reveal.
  $effect(() => {
    if (!meansEl || !result) return;
    const means = result.sampleMeans;
    const bins = histogram(means, 30);
    const binW = bins.length ? bins[0].x1 - bins[0].x0 : 1;
    const total = means.length || 1;
    const rects = bins.map((b) => ({ x0: b.x0, x1: b.x1, dens: b.count / (total * binW) }));
    const marks: Plot.Markish[] = [
      Plot.rectY(rects, { x1: 'x0', x2: 'x1', y: 'dens', fill: 'var(--highlight)' }),
    ];
    if (reveal) {
      const lo = bins.length ? bins[0].x0 : result.popMean - 1;
      const hi = bins.length ? bins[bins.length - 1].x1 : result.popMean + 1;
      const xs = Array.from({ length: 200 }, (_, i) => lo + ((hi - lo) * i) / 199);
      const curve = xs.map((x) => ({ x, d: normalPdf(x, result.popMean, result.seTheoretical) }));
      marks.push(Plot.line(curve, { x: 'x', y: 'd', stroke: 'var(--accent)', strokeWidth: 2 }));
      marks.push(Plot.ruleX([result.popMean], { stroke: 'var(--accent)', strokeDasharray: '4 3' }));
    }
    marks.push(Plot.ruleY([0]));

    meansEl.replaceChildren(
      Plot.plot({
        width: widthOf(meansEl),
        height: 240,
        marginLeft: 44,
        style: AXIS,
        x: { label: 'Sample mean →' },
        y: { label: '↑ Density', grid: true },
        marks,
      })
    );
  });

  // ---- downloads ----------------------------------------------------------
  function getSVG(): SVGSVGElement | null {
    return meansEl?.querySelector('svg') ?? null; // headline chart
  }

  function getCSV(): string {
    if (!result) return 'replication,sample_mean\n';
    const lines = ['replication,sample_mean'];
    result.sampleMeans.forEach((m, i) => lines.push(`${i + 1},${m}`));
    return lines.join('\n') + '\n';
  }

  const popName = $derived(POP_LABEL[population]);
</script>

{#if mode === 'upload'}
  <DataUpload roles={['value']} minRows={2} ondata={onUpload} />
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
          μ = {result.popMean.toFixed(3)} · σ = {result.popSd.toFixed(3)} · σ/√n = {result.seTheoretical.toFixed(3)}
        </span>
      {/if}
    </div>

    <div class="charts">
      <figure class="charts__cell">
        <figcaption>Population {mode === 'upload' && uploadInfo ? `(uploaded “${uploadInfo.col}”, ${uploadInfo.rows} values)` : `(${popName})`}</figcaption>
        <div class="chart" bind:this={popEl} role="img"
             aria-label={`Distribution of the ${popName} population`}></div>
      </figure>
      <figure class="charts__cell">
        <figcaption>One current sample (n = {params.n})</figcaption>
        <div class="chart" bind:this={sampleEl} role="img"
             aria-label={`The ${params.n} observations of the current sample`}></div>
      </figure>
      <figure class="charts__cell charts__cell--wide">
        <figcaption>Sampling distribution of the mean ({params.samples} samples)</figcaption>
        <div class="chart" bind:this={meansEl} role="img"
             aria-label={`Histogram of ${params.samples} sample means for n = ${params.n} from a ${popName} population`}></div>
      </figure>
    </div>
  </SimPanel>

  <div class="sim-readout">
    {#if result}
      <DynamicSentence
        template={'With n = {n} drawn from a {pop} population, the empirical standard error of the sample mean is {seEmp}, versus the theoretical σ/√n = {seTheo} (ratio {ratio}). Nominal-95% intervals x̄ ± 1.96·s/√n covered the true mean in {cover}% of {samples} samples.'}
        values={{
          n: params.n,
          pop: popName,
          seEmp: result.seEmpirical.toFixed(3),
          seTheo: result.seTheoretical.toFixed(3),
          ratio: (result.seEmpirical / result.seTheoretical).toFixed(2),
          cover: (result.coverage95 * 100).toFixed(1),
          samples: params.samples,
        }}
      />
    {/if}
  </div>
{:else}
  <p class="upload-hint" role="note">
    Upload a CSV and map a numeric column to <code>value</code> to use your own data as the population.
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
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--space-m);
  }
  .charts__cell {
    margin: 0;
    min-width: 0;
  }
  .charts__cell--wide {
    grid-column: 1 / -1;
  }
  .charts__cell figcaption {
    font-size: var(--step--1);
    font-weight: 600;
    color: var(--ink-soft);
    margin-bottom: var(--space-2xs);
  }
  @media (max-width: 40rem) {
    .charts {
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
  .btn:hover {
    border-color: var(--highlight);
  }
  .btn--on {
    background: var(--highlight);
    border-color: var(--highlight);
    color: #fff;
  }

  .sim-readout {
    margin-top: var(--space-m);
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
