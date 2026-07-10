<script lang="ts">
  /**
   * PvalSim — simulates many two-sided one-sample z-tests (sigma known = 1) and
   * shows (1) the distribution of the recorded p-value across studies against
   * the flat Uniform(0,1) reference height expected under H0, and (2) the
   * false-positive inflation curve: the rejection rate UNDER THE NULL as the
   * number of interim looks (optional stopping) grows from 1 to 10.
   *
   * All model logic lives in src/lib/stats/pvalues.ts (pure, seeded, tested).
   * This component is control + view wiring only.
   *
   * mode="upload": the visitor uploads a single column of p-values from their
   * own analyses; values outside (0, 1] are dropped with a visible count, and
   * the same histogram + uniform reference and a share-below-alpha summary run
   * on the rest.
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
    simulateStudies,
    inflationCurve,
    power,
    ingestPValues,
    type PvalParams,
    type PvalResult,
    type PvalUploadResult,
  } from '../../lib/stats/pvalues';

  interface Props {
    mode?: 'builtin' | 'upload';
  }
  let { mode = 'builtin' }: Props = $props();

  const MAX_LOOKS = 10;
  const NBINS = 20;

  // ---- controls -----------------------------------------------------------
  const schema: ParamSpec[] = [
    { key: 'delta', label: 'True effect δ (0 = null)', type: 'float', min: 0, max: 1, step: 0.05, default: 0 },
    { key: 'n', label: 'Sample size per study n', type: 'int', min: 5, max: 200, step: 1, default: 30 },
    { key: 'studies', label: 'Number of studies', type: 'int', min: 200, max: 5000, step: 100, default: 2000 },
    { key: 'alpha', label: 'Significance level α', type: 'float', min: 0.01, max: 0.1, step: 0.01, default: 0.05 },
    { key: 'looks', label: 'Interim looks (optional stopping)', type: 'int', min: 1, max: MAX_LOOKS, step: 1, default: 1 },
  ];

  const presets: Preset[] = [
    {
      label: 'Null effect, one test',
      values: { delta: 0, n: 30, studies: 2000, alpha: 0.05, looks: 1 },
    },
    {
      label: 'Medium effect, n = 30',
      values: { delta: 0.5, n: 30, studies: 2000, alpha: 0.05, looks: 1 },
    },
    {
      label: 'Null + peeking (10 looks)',
      values: { delta: 0, n: 30, studies: 2000, alpha: 0.05, looks: 10 },
    },
    {
      label: 'Underpowered study (small δ, small n)',
      values: { delta: 0.2, n: 10, studies: 2000, alpha: 0.05, looks: 1 },
    },
  ];

  // ---- state --------------------------------------------------------------
  let sim = $state<SimState>(initialSimState(schema, presets));
  let reveal = $state(false);

  // upload-mode state
  let upload = $state<PvalUploadResult | null>(null);
  let uploadError = $state('');
  let sampleLoading = $state(false);

  const params = $derived<PvalParams>({
    delta: Number(sim.values.delta ?? 0),
    n: Number(sim.values.n ?? 30),
    studies: Number(sim.values.studies ?? 2000),
    alpha: Number(sim.values.alpha ?? 0.05),
    looks: Number(sim.values.looks ?? 1),
  });

  const result = $derived<PvalResult | null>(
    mode === 'builtin' ? simulateStudies(params, sim.seed) : null
  );
  const inflation = $derived(
    mode === 'builtin' ? inflationCurve(params, sim.seed, MAX_LOOKS) : []
  );

  // The p-values currently on screen (either mode) and the uniform height.
  const activeP = $derived<number[]>(
    mode === 'upload' ? (upload?.pValues ?? []) : (result?.pValues ?? [])
  );
  const uniformHeight = $derived(activeP.length ? activeP.length / NBINS : 0);
  const nullRateAtLooks = $derived(
    mode === 'builtin' && inflation.length ? inflation[Math.max(0, params.looks - 1)]?.rejectionRate ?? NaN : NaN
  );
  const theoPower = $derived(mode === 'builtin' ? power(params.delta, params.n, params.alpha) : NaN);

  // ---- upload handlers ----------------------------------------------------
  function ingest(raw: number[]) {
    const res = ingestPValues(raw, 0.05);
    if (res.keptCount < 1) {
      upload = res;
      uploadError = 'No valid p-values found (need finite values with 0 < p ≤ 1).';
      return;
    }
    uploadError = '';
    upload = res;
  }

  function onUpload(data: MappedData) {
    ingest(data.rows.map((r) => Number(r.p)));
  }

  async function loadSample() {
    sampleLoading = true;
    uploadError = '';
    try {
      const url = `${import.meta.env.BASE_URL}data/sample-pvalues.csv`;
      const text = await (await fetch(url)).text();
      const parsed = Papa.parse<Record<string, string>>(text, {
        header: true,
        skipEmptyLines: true,
      });
      ingest(parsed.data.map((r) => Number(r.p)));
    } catch (err) {
      uploadError = `Could not load the bundled example: ${(err as Error).message}`;
    } finally {
      sampleLoading = false;
    }
  }

  // ---- charts -------------------------------------------------------------
  const AXIS = { fontFamily: 'var(--font-sans)' };

  let histEl = $state<HTMLDivElement | null>(null);
  let curveEl = $state<HTMLDivElement | null>(null);

  function widthOf(el: HTMLDivElement | null): number {
    return Math.max(280, el?.clientWidth || 320);
  }

  // Histogram of p-values with the flat Uniform(0,1) reference height.
  $effect(() => {
    if (!histEl) return;
    const ps = activeP;
    if (!ps.length) {
      histEl.replaceChildren();
      return;
    }
    const h = uniformHeight;
    histEl.replaceChildren(
      Plot.plot({
        width: widthOf(histEl),
        height: 260,
        marginLeft: 52,
        marginBottom: 42,
        style: AXIS,
        x: { label: 'p-value →', domain: [0, 1] },
        y: { label: '↑ Studies', grid: true },
        marks: [
          Plot.rectY(
            ps.map((p) => ({ p })),
            Plot.binX({ y: 'count' }, { x: 'p', domain: [0, 1], interval: 1 / NBINS, fill: 'var(--highlight)', fillOpacity: 0.75 })
          ),
          Plot.ruleY([h], { stroke: 'var(--accent)', strokeWidth: 2, strokeDasharray: '5 4' }),
          Plot.ruleX([params.alpha ?? 0.05], { stroke: 'var(--line-strong)', strokeDasharray: '2 3' }),
          Plot.ruleY([0]),
        ],
      })
    );
  });

  // False-positive inflation curve (builtin only): rejection rate under H0 vs looks.
  $effect(() => {
    if (!curveEl) return;
    if (mode !== 'builtin' || !inflation.length) {
      curveEl.replaceChildren();
      return;
    }
    const data = inflation;
    const ymax = Math.max(params.alpha * 1.5, ...data.map((d) => d.rejectionRate)) + 0.02;
    curveEl.replaceChildren(
      Plot.plot({
        width: widthOf(curveEl),
        height: 260,
        marginLeft: 52,
        marginBottom: 42,
        style: AXIS,
        x: { label: 'Number of interim looks →', domain: [1, MAX_LOOKS], ticks: MAX_LOOKS },
        y: { label: '↑ Rejection rate under H0', domain: [0, ymax], grid: true },
        marks: [
          Plot.ruleY([params.alpha], { stroke: 'var(--accent)', strokeWidth: 2, strokeDasharray: '5 4' }),
          Plot.line(data, { x: 'looks', y: 'rejectionRate', stroke: 'var(--highlight)', strokeWidth: 1.5 }),
          Plot.dot(data, { x: 'looks', y: 'rejectionRate', fill: 'var(--highlight)', r: 3 }),
          Plot.ruleY([0]),
        ],
      })
    );
  });

  // ---- downloads ----------------------------------------------------------
  function getSVG(): SVGSVGElement | null {
    return histEl?.querySelector('svg') ?? null;
  }
  function getCSV(): string {
    const lines = ['p'];
    for (const p of activeP) lines.push(p.toFixed(6));
    return lines.join('\n') + '\n';
  }

  function fmt(x: number): string {
    return Number.isFinite(x) ? x.toFixed(3) : '—';
  }
  function pct(x: number): string {
    return Number.isFinite(x) ? (100 * x).toFixed(1) + '%' : '—';
  }
</script>

{#if mode === 'upload'}
  <DataUpload roles={['p']} minRows={1} ondata={onUpload} />

  <div class="sample-load">
    <button type="button" class="btn" onclick={loadSample} disabled={sampleLoading}>
      {sampleLoading ? 'Loading…' : 'Load the bundled sample dataset'}
    </button>
    <span class="sample-load__hint">one column of p-values · values must be 0 &lt; p ≤ 1</span>
  </div>

  {#if uploadError}
    <p class="notice notice--error" role="alert">{uploadError}</p>
  {/if}

  {#if upload && upload.droppedCount > 0}
    <DynamicSentence
      template={'{dropped} of {total} rows were dropped for not being a valid p-value (0 < p ≤ 1); the histogram uses the {kept} valid values.'}
      values={{ dropped: upload.droppedCount, total: upload.totalCount, kept: upload.keptCount }}
    />
  {/if}

  {#if upload && upload.keptCount >= 1}
    <figure class="chart-cell">
      <figcaption>Your p-values (dashed line: flat Uniform(0,1) height expected under H0)</figcaption>
      <div class="chart" bind:this={histEl} role="img" aria-label="Histogram of uploaded p-values"></div>
    </figure>

    <DynamicSentence
      template={'Across {kept} p-values, {below} ({share}) are below {alpha}. Under a true null the expected share below {alpha} is {alpha}, and the histogram would be flat at about {height} per 0.05-wide bin.'}
      values={{
        kept: upload.keptCount,
        below: upload.belowAlpha,
        share: pct(upload.shareBelowAlpha),
        alpha: fmt(upload.alpha),
        height: fmt(uniformHeight),
      }}
    />
  {:else if !uploadError}
    <p class="notice" role="note">
      Upload a CSV with a column of p-values and map the <code>p</code> column,
      or load the bundled example above.
    </p>
  {/if}
{:else}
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
      {#if reveal}
        <span class="reveal__truth">
          two-sided one-sample z-test (σ known = 1) · true δ = {fmt(params.delta)} · no-peek power = {fmt(theoPower)} · flat H0 height = {fmt(uniformHeight)} per bin
        </span>
      {/if}
    </div>

    <figure class="chart-cell">
      <figcaption>Distribution of the p-value across {params.studies} studies (dashed line: flat Uniform(0,1) height under H0; thin rule: α)</figcaption>
      <div class="chart" bind:this={histEl} role="img" aria-label="Histogram of simulated p-values"></div>
    </figure>

    <figure class="chart-cell">
      <figcaption>False-positive inflation: rejection rate under H0 vs number of interim looks (dashed line: nominal α)</figcaption>
      <div class="chart" bind:this={curveEl} role="img" aria-label="Rejection rate under the null as a function of the number of looks"></div>
    </figure>
  </SimPanel>

  {#if result}
    <div class="sim-readout">
      <DynamicSentence
        template={'With δ = {delta}, n = {n} and {looks} look(s) at α = {alpha}, the observed rejection rate over {studies} studies is {rate}. Under the null (δ = 0) with the same {looks} look(s), the false-positive rate is {nullRate} — {cmp} α = {alpha}.'}
        values={{
          delta: fmt(params.delta),
          n: params.n,
          looks: params.looks,
          alpha: fmt(params.alpha),
          studies: params.studies,
          rate: pct(result.rejectionRate),
          nullRate: pct(nullRateAtLooks),
          cmp: params.looks > 1 ? 'inflated above' : 'about',
        }}
      />
    </div>
  {/if}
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

  .chart-cell {
    margin: var(--space-m) 0 0;
    min-width: 0;
  }
  .chart-cell figcaption {
    font-size: var(--step--1);
    font-weight: 600;
    color: var(--ink-soft);
    margin-bottom: var(--space-2xs);
  }

  .chart {
    width: 100%;
  }
  .chart :global(svg) {
    max-width: 100%;
    height: auto;
    font-family: var(--font-sans);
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
</style>
