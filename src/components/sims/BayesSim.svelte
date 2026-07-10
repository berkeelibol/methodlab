<script lang="ts">
  /**
   * BayesSim — Bayesian updating in the two conjugate cases:
   *   PROPORTION  Beta prior + Bernoulli data -> Beta posterior
   *   MEAN        Normal prior + Normal data (sigma known = 1) -> Normal posterior
   *
   * Shows (1) the prior, scaled likelihood, and posterior densities on one axis,
   * and (2) a sequential-updating panel: the posterior mean and 95% credible
   * interval after each successive observation.
   *
   * All model logic lives in src/lib/stats/bayes.ts (pure, seeded, tested). This
   * component is control + view wiring only.
   *
   * mode="upload": the visitor uploads one numeric column. If every value is
   * 0/1 the proportion model is used; otherwise the mean model. The same two
   * charts and the same interpretive sentence run on the uploaded data.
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
    generateBayes,
    ingestBayes,
    type BayesParams,
    type BayesResult,
    type BayesUploadResult,
  } from '../../lib/stats/bayes';

  interface Props {
    mode?: 'builtin' | 'upload';
  }
  let { mode = 'builtin' }: Props = $props();

  // ---- controls -----------------------------------------------------------
  const schema: ParamSpec[] = [
    {
      key: 'model',
      label: 'Model',
      type: 'select',
      default: 'proportion',
      options: [
        { label: 'Proportion (Beta–Bernoulli)', value: 'proportion' },
        { label: 'Mean (Normal–Normal, σ known = 1)', value: 'mean' },
      ],
    },
    { key: 'alpha', label: 'Beta prior α', type: 'float', min: 0.5, max: 40, step: 0.5, default: 1 },
    { key: 'beta', label: 'Beta prior β', type: 'float', min: 0.5, max: 40, step: 0.5, default: 1 },
    { key: 'm0', label: 'Normal prior mean m₀', type: 'float', min: -5, max: 5, step: 0.1, default: 0 },
    { key: 's0', label: 'Normal prior SD s₀', type: 'float', min: 0.2, max: 5, step: 0.1, default: 1 },
    { key: 'trueTheta', label: 'True proportion θ', type: 'float', min: 0.05, max: 0.95, step: 0.05, default: 0.7 },
    { key: 'trueMu', label: 'True mean μ', type: 'float', min: -3, max: 3, step: 0.1, default: 1 },
    { key: 'n', label: 'Sample size n', type: 'int', min: 1, max: 500, step: 1, default: 40 },
  ];

  const presets: Preset[] = [
    {
      label: 'Flat prior (Beta(1,1))',
      values: { model: 'proportion', alpha: 1, beta: 1, m0: 0, s0: 1, trueTheta: 0.7, trueMu: 1, n: 40 },
    },
    {
      label: 'Informative prior, small n',
      values: { model: 'proportion', alpha: 20, beta: 20, m0: 0, s0: 1, trueTheta: 0.7, trueMu: 1, n: 10 },
    },
    {
      label: 'Prior–data conflict',
      values: { model: 'proportion', alpha: 2, beta: 18, m0: 0, s0: 1, trueTheta: 0.7, trueMu: 1, n: 30 },
    },
    {
      label: 'Data swamp the prior (large n)',
      values: { model: 'proportion', alpha: 2, beta: 18, m0: 0, s0: 1, trueTheta: 0.7, trueMu: 1, n: 500 },
    },
  ];

  // ---- state --------------------------------------------------------------
  let sim = $state<SimState>(initialSimState(schema, presets));
  let reveal = $state(false);

  // upload-mode state
  let uploadRaw = $state<number[] | null>(null);
  let uploadError = $state('');
  let sampleLoading = $state(false);
  // prior controls for the upload path (Beta prior if the data is 0/1, else Normal)
  let pAlpha = $state(1);
  let pBeta = $state(1);
  let pM0 = $state(0);
  let pS0 = $state(2);

  const params = $derived<BayesParams>({
    model: (sim.values.model as BayesParams['model']) ?? 'proportion',
    alpha: Number(sim.values.alpha ?? 1),
    beta: Number(sim.values.beta ?? 1),
    m0: Number(sim.values.m0 ?? 0),
    s0: Number(sim.values.s0 ?? 1),
    trueTheta: Number(sim.values.trueTheta ?? 0.7),
    trueMu: Number(sim.values.trueMu ?? 1),
    n: Number(sim.values.n ?? 40),
  });

  const builtinResult = $derived<BayesResult | null>(
    mode === 'builtin' ? generateBayes(params, sim.seed) : null
  );

  const upload = $derived<BayesUploadResult | null>(
    mode === 'upload' && uploadRaw
      ? ingestBayes(uploadRaw, { alpha: pAlpha, beta: pBeta, m0: pM0, s0: pS0 })
      : null
  );

  const active = $derived<BayesResult | null>(
    mode === 'builtin' ? builtinResult : upload?.result ?? null
  );

  // ---- upload handlers ----------------------------------------------------
  function onUpload(data: MappedData) {
    uploadRaw = data.rows.map((r) => Number(r.value));
    uploadError = '';
  }

  async function loadSample() {
    sampleLoading = true;
    uploadError = '';
    try {
      const url = `${import.meta.env.BASE_URL}data/sample-bayes.csv`;
      const text = await (await fetch(url)).text();
      const parsed = Papa.parse<Record<string, string>>(text, {
        header: true,
        skipEmptyLines: true,
      });
      uploadRaw = parsed.data.map((r) => Number(r.value));
    } catch (err) {
      uploadError = `Could not load the bundled example: ${(err as Error).message}`;
    } finally {
      sampleLoading = false;
    }
  }

  // ---- formatting ---------------------------------------------------------
  function fmt(x: number | undefined, d = 3): string {
    return typeof x === 'number' && Number.isFinite(x) ? x.toFixed(d) : '—';
  }
  const modelName = $derived(active?.model === 'mean' ? 'μ' : 'θ');

  // ---- charts -------------------------------------------------------------
  const AXIS = { fontFamily: 'var(--font-sans)' };
  let densEl = $state<HTMLDivElement | null>(null);
  let seqEl = $state<HTMLDivElement | null>(null);

  function widthOf(el: HTMLDivElement | null): number {
    return Math.max(280, el?.clientWidth || 320);
  }

  // Prior / scaled-likelihood / posterior densities on one axis.
  $effect(() => {
    if (!densEl) return;
    const r = active;
    if (!r) {
      densEl.replaceChildren();
      return;
    }
    const rows = r.densities;
    const yLabel = r.model === 'mean' ? '↑ density' : '↑ density';
    const marks = [
      Plot.line(rows, { x: 'x', y: 'prior', stroke: 'var(--ink-soft)', strokeWidth: 1.5, strokeDasharray: '4 4' }),
      Plot.line(rows, { x: 'x', y: 'likelihood', stroke: 'var(--accent)', strokeWidth: 1.5, strokeDasharray: '1 3' }),
      Plot.line(rows, { x: 'x', y: 'posterior', stroke: 'var(--highlight)', strokeWidth: 2 }),
      Plot.ruleY([0]),
    ];
    if (reveal && Number.isFinite(r.trueValue)) {
      marks.push(
        Plot.ruleX([r.trueValue], { stroke: 'var(--line-strong)', strokeWidth: 1.5, strokeDasharray: '2 3' })
      );
    }
    densEl.replaceChildren(
      Plot.plot({
        width: widthOf(densEl),
        height: 260,
        marginLeft: 52,
        marginBottom: 42,
        style: AXIS,
        x: { label: `${r.model === 'mean' ? 'μ' : 'θ'} →`, domain: r.domain },
        y: { label: yLabel, grid: true },
        marks,
      })
    );
  });

  // Sequential updating: posterior mean + 95% CI after each observation.
  $effect(() => {
    if (!seqEl) return;
    const r = active;
    if (!r || r.sequence.length === 0) {
      seqEl.replaceChildren();
      return;
    }
    const seq = r.sequence;
    const yOpts =
      r.model === 'proportion'
        ? { label: '↑ posterior mean (θ)', domain: [0, 1] as [number, number], grid: true }
        : { label: '↑ posterior mean (μ)', grid: true };
    const marks = [
      Plot.areaY(seq, {
        x: 'step',
        y1: 'lo',
        y2: 'hi',
        curve: 'step-after',
        fill: 'var(--highlight)',
        fillOpacity: 0.15,
      }),
      Plot.line(seq, { x: 'step', y: 'mean', curve: 'step-after', stroke: 'var(--highlight)', strokeWidth: 1.5 }),
      Plot.ruleY([0]),
    ];
    if (seq.length <= 60) {
      marks.push(Plot.dot(seq, { x: 'step', y: 'mean', fill: 'var(--highlight)', r: 2 }));
    }
    if (reveal && Number.isFinite(r.trueValue)) {
      marks.push(
        Plot.ruleY([r.trueValue], { stroke: 'var(--line-strong)', strokeWidth: 1.5, strokeDasharray: '2 3' })
      );
    }
    seqEl.replaceChildren(
      Plot.plot({
        width: widthOf(seqEl),
        height: 260,
        marginLeft: 56,
        marginBottom: 42,
        style: AXIS,
        x: { label: 'observations incorporated →', domain: [0, Math.max(1, r.n)] },
        y: yOpts,
        marks,
      })
    );
  });

  // ---- downloads ----------------------------------------------------------
  function getSVG(): SVGSVGElement | null {
    return densEl?.querySelector('svg') ?? null;
  }
  function getCSV(): string {
    const r = active;
    const lines = ['value'];
    if (r) for (const d of r.data) lines.push(r.model === 'proportion' ? String(d) : d.toFixed(6));
    return lines.join('\n') + '\n';
  }

  // reveal / sentence helpers
  const posteriorLabel = $derived.by(() => {
    const r = active;
    if (!r) return '—';
    if (r.model === 'proportion') return `Beta(α = ${fmt(r.posteriorAlpha, 1)}, β = ${fmt(r.posteriorBeta, 1)})`;
    return `Normal(mean = ${fmt(r.posteriorM)}, sd = ${fmt(r.posteriorSd)})`;
  });
</script>

{#if mode === 'upload'}
  <DataUpload roles={['value']} minRows={1} ondata={onUpload} />

  <div class="sample-load">
    <button type="button" class="btn" onclick={loadSample} disabled={sampleLoading}>
      {sampleLoading ? 'Loading…' : 'Load the bundled sample dataset'}
    </button>
    <span class="sample-load__hint">one numeric column · all 0/1 → proportion, otherwise mean</span>
  </div>

  {#if uploadError}
    <p class="notice notice--error" role="alert">{uploadError}</p>
  {/if}

  {#if upload}
    <DynamicSentence
      template={'The mapped column is {kind}, so the {model} model is used. {dropped} of {total} rows were dropped as non-numeric; {kept} values were kept.'}
      values={{
        kind: upload.chosenModel === 'proportion' ? 'all 0/1' : 'not all 0/1',
        model:
          upload.chosenModel === 'proportion'
            ? 'proportion (Beta–Bernoulli)'
            : 'mean (Normal–Normal, σ known = 1)',
        dropped: upload.droppedCount,
        total: upload.totalCount,
        kept: upload.keptCount,
      }}
    />

    {#if upload.keptCount >= 1}
      <div class="prior-controls" role="group" aria-label="Prior hyperparameters">
        {#if upload.chosenModel === 'proportion'}
          <label class="control__label">Beta prior α <span class="control__value">{pAlpha.toFixed(1)}</span>
            <input type="range" min="0.5" max="40" step="0.5" value={pAlpha} oninput={(e) => (pAlpha = Number(e.currentTarget.value))} />
          </label>
          <label class="control__label">Beta prior β <span class="control__value">{pBeta.toFixed(1)}</span>
            <input type="range" min="0.5" max="40" step="0.5" value={pBeta} oninput={(e) => (pBeta = Number(e.currentTarget.value))} />
          </label>
        {:else}
          <label class="control__label">Normal prior mean m₀ <span class="control__value">{pM0.toFixed(1)}</span>
            <input type="range" min="-10" max="10" step="0.5" value={pM0} oninput={(e) => (pM0 = Number(e.currentTarget.value))} />
          </label>
          <label class="control__label">Normal prior SD s₀ <span class="control__value">{pS0.toFixed(1)}</span>
            <input type="range" min="0.2" max="10" step="0.2" value={pS0} oninput={(e) => (pS0 = Number(e.currentTarget.value))} />
          </label>
        {/if}
      </div>

      {#if upload.chosenModel === 'mean'}
        <p class="notice" role="note">The mean model assumes a known σ = 1; unusually scaled data will make the likelihood very tight.</p>
      {/if}

      <div class="reveal">
        <button type="button" class="btn" class:btn--on={reveal} aria-pressed={reveal} onclick={() => (reveal = !reveal)}>
          {reveal ? 'Hide the closed-form posterior' : 'Reveal the closed-form posterior'}
        </button>
        {#if reveal}
          <span class="reveal__truth">posterior {posteriorLabel}</span>
        {/if}
      </div>

      <figure class="chart-cell">
        <figcaption>Prior (dashed), scaled likelihood (dotted), posterior (solid)</figcaption>
        <div class="chart" bind:this={densEl} role="img" aria-label="Prior, likelihood and posterior densities"></div>
      </figure>

      <figure class="chart-cell">
        <figcaption>Posterior mean and 95% credible interval after each observation (step 0 = prior)</figcaption>
        <div class="chart" bind:this={seqEl} role="img" aria-label="Sequential posterior mean and credible interval"></div>
      </figure>

      <DynamicSentence
        template={'After n = {n} observations the posterior mean is {postMean}, with a 95% credible interval [{lo}, {hi}]. The prior mean was {priorMean}; the data shifted the estimate by {shift} (MLE = {mle}).'}
        values={{
          n: upload.result.n,
          postMean: fmt(upload.result.posteriorMean),
          lo: fmt(upload.result.ci[0]),
          hi: fmt(upload.result.ci[1]),
          priorMean: fmt(upload.result.priorMean),
          shift: fmt(upload.result.shift),
          mle: fmt(upload.result.mle),
        }}
      />
    {/if}
  {:else if !uploadError}
    <p class="notice" role="note">
      Upload a CSV with one numeric column and map the <code>value</code> column,
      or load the bundled example above.
    </p>
  {/if}
{:else}
  <SimPanel {schema} {presets} onchange={(s) => (sim = s)} {getCSV} {getSVG}>
    <div class="reveal">
      <button type="button" class="btn" class:btn--on={reveal} aria-pressed={reveal} onclick={() => (reveal = !reveal)}>
        {reveal ? 'Hide the generating model' : 'Reveal the generating model'}
      </button>
      {#if reveal && active}
        <span class="reveal__truth">
          true {modelName} = {fmt(active.trueValue, active.model === 'mean' ? 2 : 2)} · posterior {posteriorLabel} · MLE = {fmt(active.mle)}
        </span>
      {/if}
    </div>

    <figure class="chart-cell">
      <figcaption>Prior (dashed), scaled likelihood (dotted), posterior (solid){reveal ? ' · rule = true value' : ''}</figcaption>
      <div class="chart" bind:this={densEl} role="img" aria-label="Prior, likelihood and posterior densities"></div>
    </figure>

    <figure class="chart-cell">
      <figcaption>Posterior mean and 95% credible interval after each observation (step 0 = prior)</figcaption>
      <div class="chart" bind:this={seqEl} role="img" aria-label="Sequential posterior mean and credible interval"></div>
    </figure>
  </SimPanel>

  {#if active}
    <div class="sim-readout">
      <DynamicSentence
        template={'After n = {n} observations the posterior mean is {postMean}, with a 95% credible interval [{lo}, {hi}]. The prior mean was {priorMean}; the data shifted the estimate by {shift} (MLE = {mle}).'}
        values={{
          n: active.n,
          postMean: fmt(active.posteriorMean),
          lo: fmt(active.ci[0]),
          hi: fmt(active.ci[1]),
          priorMean: fmt(active.priorMean),
          shift: fmt(active.shift),
          mle: fmt(active.mle),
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

  .prior-controls {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 15rem), 1fr));
    gap: var(--space-m);
    margin-top: var(--space-m);
  }
  .control__label {
    display: grid;
    gap: var(--space-2xs);
    font-size: var(--step--1);
    font-weight: 600;
    color: var(--ink-soft);
  }
  .control__value {
    font-family: var(--font-mono);
    font-weight: 400;
    color: var(--accent);
  }
  .control__label input[type='range'] {
    width: 100%;
    accent-color: var(--highlight);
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
