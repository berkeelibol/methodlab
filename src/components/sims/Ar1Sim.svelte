<script lang="ts">
  /**
   * Ar1Sim — draws mean-centered AR(1) daily-diary series for many persons
   * (shared inertia phi, person-varying means) and estimates the per-person
   * lag-1 OLS inertia, the pooled mean estimate, and the empirical ACF. It
   * shows the persons' trajectories (spaghetti), the empirical ACF against the
   * theoretical phi^lag, and the distribution of per-person phi-hats against the
   * true phi — so the small-T downward bias of the inertia estimate is visible.
   *
   * All model logic lives in src/lib/stats/ar1.ts (pure, seeded, unit-tested).
   * This component is control + view wiring only.
   *
   * mode="upload": long-format (id, time, value) CSV is grouped by person and
   * sorted by time; persons with fewer than MIN_SERIES_LENGTH observations are
   * dropped with a visible count, and the same estimators + charts run on the
   * rest.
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
    ingestDiary,
    type Ar1Params,
    type SeriesEstimate,
    type DiaryLongRow,
    MIN_SERIES_LENGTH,
    GRAND_MEAN,
  } from '../../lib/stats/ar1';

  interface Props {
    mode?: 'builtin' | 'upload';
  }
  let { mode = 'builtin' }: Props = $props();

  // ---- controls -----------------------------------------------------------
  const schema: ParamSpec[] = [
    { key: 'phi', label: 'Inertia φ (lag-1)', type: 'float', min: -0.9, max: 0.9, step: 0.05, default: 0.4 },
    { key: 'timePoints', label: 'Time points per person T', type: 'int', min: 5, max: 200, step: 1, default: 14 },
    { key: 'persons', label: 'Persons', type: 'int', min: 1, max: 80, step: 1, default: 30 },
    { key: 'sigma', label: 'Innovation SD σ', type: 'float', min: 0.1, max: 3, step: 0.05, default: 1.0 },
    { key: 'tau', label: 'Between-person SD τ', type: 'float', min: 0, max: 3, step: 0.05, default: 0.6 },
  ];

  const presets: Preset[] = [
    {
      label: 'Typical daily diary (2 weeks)',
      values: { phi: 0.4, timePoints: 14, persons: 30, sigma: 1.0, tau: 0.6 },
    },
    {
      label: 'High-inertia mood',
      values: { phi: 0.8, timePoints: 30, persons: 20, sigma: 1.0, tau: 0.6 },
    },
    {
      label: 'Tiny T: biased inertia estimates',
      values: { phi: 0.6, timePoints: 7, persons: 40, sigma: 1.0, tau: 0.5 },
    },
    {
      label: 'Near-white noise (φ ≈ 0)',
      values: { phi: 0.0, timePoints: 30, persons: 30, sigma: 1.0, tau: 0.5 },
    },
  ];

  // ---- state --------------------------------------------------------------
  // Seed parent state with the exact state SimPanel lands on (first preset over
  // schema defaults) so SSR output matches the controls before hydration.
  let sim = $state<SimState>(initialSimState(schema, presets));
  let reveal = $state(false);

  // upload-mode state
  let uploadSeries = $state<{ id: string; y: number[] }[]>([]);
  let uploadEstimate = $state<SeriesEstimate | null>(null);
  let uploadInfo = $state<{ kept: number; dropped: number; total: number } | null>(null);
  let uploadError = $state('');
  let sampleLoading = $state(false);

  const params = $derived<Ar1Params>({
    phi: Number(sim.values.phi ?? 0.4),
    timePoints: Number(sim.values.timePoints ?? 14),
    persons: Number(sim.values.persons ?? 30),
    sigma: Number(sim.values.sigma ?? 1.0),
    tau: Number(sim.values.tau ?? 0.6),
  });

  const result = $derived(mode === 'builtin' ? generate(params, sim.seed) : null);

  // The series matrix + estimate currently on screen (either mode).
  const activeMatrix = $derived<number[][]>(
    mode === 'upload' ? uploadSeries.map((p) => p.y) : (result?.series.map((s) => s.y) ?? [])
  );
  const activeIds = $derived<string[]>(
    mode === 'upload'
      ? uploadSeries.map((p) => p.id)
      : (result?.series.map((s) => String(s.id)) ?? [])
  );
  const activeEstimate = $derived<SeriesEstimate | null>(
    mode === 'upload' ? uploadEstimate : (result?.estimate ?? null)
  );

  // ---- upload handlers ----------------------------------------------------
  function ingest(rows: DiaryLongRow[]) {
    const res = ingestDiary(rows);
    if (res.keptCount < 1 || !res.estimate) {
      uploadSeries = [];
      uploadEstimate = null;
      uploadInfo = { kept: res.keptCount, dropped: res.droppedCount, total: res.totalCount };
      uploadError = `No person has at least ${MIN_SERIES_LENGTH} observations, so there is nothing to estimate.`;
      return;
    }
    uploadError = '';
    uploadSeries = res.persons;
    uploadEstimate = res.estimate;
    uploadInfo = { kept: res.keptCount, dropped: res.droppedCount, total: res.totalCount };
  }

  function onUpload(data: MappedData) {
    const rows: DiaryLongRow[] = data.rows.map((r) => ({
      id: String(r.id),
      time: Number(r.time),
      value: Number(r.value),
    }));
    ingest(rows);
  }

  async function loadSample() {
    sampleLoading = true;
    uploadError = '';
    try {
      const url = `${import.meta.env.BASE_URL}data/sample-diary.csv`;
      const text = await (await fetch(url)).text();
      const parsed = Papa.parse<Record<string, string>>(text, {
        header: true,
        skipEmptyLines: true,
      });
      const rows: DiaryLongRow[] = parsed.data.map((r) => ({
        id: String(r.id),
        time: Number(r.day),
        value: Number(r.mood),
      }));
      ingest(rows);
    } catch (err) {
      uploadError = `Could not load the bundled example: ${(err as Error).message}`;
    } finally {
      sampleLoading = false;
    }
  }

  // ---- charts -------------------------------------------------------------
  const AXIS = { fontFamily: 'var(--font-sans)' };

  let seriesEl = $state<HTMLDivElement | null>(null);
  let acfEl = $state<HTMLDivElement | null>(null);
  let phiEl = $state<HTMLDivElement | null>(null);

  function widthOf(el: HTMLDivElement | null): number {
    return Math.max(280, el?.clientWidth || 320);
  }

  // Spaghetti: each person's trajectory over time; one thin low-opacity line per
  // person. On reveal, the grand mean and ± the stationary SD band are drawn.
  $effect(() => {
    if (!seriesEl) return;
    const matrix = activeMatrix;
    const ids = activeIds;
    if (matrix.length < 1) {
      seriesEl.replaceChildren();
      return;
    }
    const data: { t: number; y: number; id: string }[] = [];
    for (let p = 0; p < matrix.length; p++) {
      for (let t = 0; t < matrix[p].length; t++) {
        data.push({ t: t + 1, y: matrix[p][t], id: ids[p] });
      }
    }
    const marks: Plot.Markish[] = [
      Plot.line(data, {
        x: 't',
        y: 'y',
        z: 'id',
        stroke: 'var(--highlight)',
        strokeWidth: 1,
        strokeOpacity: 0.35,
      }),
    ];
    if (mode === 'builtin' && reveal && result) {
      const mu = result.trueMu;
      const s = result.stationarySd;
      marks.push(
        Plot.ruleY([mu], { stroke: 'var(--ink)', strokeWidth: 1.5, strokeDasharray: '4 3' })
      );
      if (Number.isFinite(s)) {
        marks.push(
          Plot.ruleY([mu - s, mu + s], {
            stroke: 'var(--accent)',
            strokeWidth: 1.5,
            strokeDasharray: '2 3',
          })
        );
      }
    }
    seriesEl.replaceChildren(
      Plot.plot({
        width: widthOf(seriesEl),
        height: 260,
        marginLeft: 48,
        marginBottom: 40,
        style: AXIS,
        x: { label: 'Time (day) →' },
        y: { label: '↑ Value', grid: true },
        marks,
      })
    );
  });

  // Empirical ACF (stems + dots). On reveal (builtin only), overlay phi^lag.
  $effect(() => {
    if (!acfEl) return;
    const est = activeEstimate;
    if (!est) {
      acfEl.replaceChildren();
      return;
    }
    const acfData = est.lags
      .map((lag, i) => ({ lag, v: est.acf[i] }))
      .filter((d) => Number.isFinite(d.v));
    const marks: Plot.Markish[] = [
      Plot.ruleY([0]),
      Plot.ruleX(acfData, { x: 'lag', y1: 0, y2: 'v', stroke: 'var(--highlight)', strokeWidth: 1.5 }),
      Plot.dot(acfData, { x: 'lag', y: 'v', fill: 'var(--highlight)', r: 3.5 }),
    ];
    if (mode === 'builtin' && reveal && result) {
      const theo = est.lags
        .map((lag, i) => ({ lag, v: result.theoreticalAcf[i] }))
        .filter((d) => Number.isFinite(d.v));
      marks.push(
        Plot.line(theo, { x: 'lag', y: 'v', stroke: 'var(--accent)', strokeWidth: 1.5 }),
        Plot.dot(theo, { x: 'lag', y: 'v', fill: 'var(--accent)', r: 2.5 })
      );
    }
    acfEl.replaceChildren(
      Plot.plot({
        width: widthOf(acfEl),
        height: 240,
        marginLeft: 48,
        marginBottom: 40,
        style: AXIS,
        x: { label: 'Lag (days) →', tickFormat: (d: number) => String(d) },
        y: { label: '↑ Autocorrelation', grid: true, domain: [-1, 1] },
        marks,
      })
    );
  });

  // Per-person phi-hat distribution. True phi (accent, solid) and the mean
  // phi-hat (ink, dashed) are both drawn, so the small-T downward bias shows as
  // the gap between them.
  $effect(() => {
    if (!phiEl) return;
    const est = activeEstimate;
    if (!est) {
      phiEl.replaceChildren();
      return;
    }
    const vals = est.phiHats.filter((p) => Number.isFinite(p)).map((v) => ({ v }));
    if (!vals.length) {
      phiEl.replaceChildren();
      return;
    }
    const truePhi = mode === 'builtin' ? params.phi : null;
    const xs = vals.map((d) => d.v);
    const lo = Math.min(-0.2, ...xs, truePhi ?? 0) - 0.05;
    const hi = Math.max(1, ...xs, truePhi ?? 0) + 0.05;
    const marks: Plot.Markish[] = [
      Plot.rectY(vals, Plot.binX({ y: 'count' }, { x: 'v', fill: 'var(--highlight)', fillOpacity: 0.6, thresholds: 24 })),
      Plot.ruleY([0]),
      Plot.ruleX([est.meanPhiHat], { stroke: 'var(--ink)', strokeWidth: 2, strokeDasharray: '4 3' }),
    ];
    if (truePhi !== null) {
      marks.push(Plot.ruleX([truePhi], { stroke: 'var(--accent)', strokeWidth: 2 }));
    }
    phiEl.replaceChildren(
      Plot.plot({
        width: widthOf(phiEl),
        height: 240,
        marginLeft: 48,
        marginBottom: 40,
        style: AXIS,
        x: { label: 'Per-person φ̂ (lag-1 OLS) →', domain: [lo, hi] },
        y: { label: '↑ Count', grid: true },
        marks,
      })
    );
  });

  // ---- downloads ----------------------------------------------------------
  function getSVG(): SVGSVGElement | null {
    return seriesEl?.querySelector('svg') ?? null;
  }

  function getCSV(): string {
    const matrix = activeMatrix;
    const ids = activeIds;
    if (!matrix.length) return 'id,time,value\n';
    const lines = ['id,time,value'];
    for (let p = 0; p < matrix.length; p++) {
      for (let t = 0; t < matrix[p].length; t++) {
        lines.push(`${ids[p]},${t + 1},${matrix[p][t].toFixed(4)}`);
      }
    }
    return lines.join('\n') + '\n';
  }

  function fmt(x: number): string {
    return Number.isFinite(x) ? x.toFixed(3) : '—';
  }

  const biasDir = $derived(
    result ? (result.estimate.meanPhiHat < params.phi ? 'downward bias' : 'upward departure') : ''
  );
</script>

{#if mode === 'upload'}
  <DataUpload roles={['id', 'time', 'value']} minRows={MIN_SERIES_LENGTH} ondata={onUpload} />

  <div class="sample-load">
    <button type="button" class="btn" onclick={loadSample} disabled={sampleLoading}>
      {sampleLoading ? 'Loading…' : 'Load the bundled sample diary'}
    </button>
    <span class="sample-load__hint">
      long format (id, time, value) · needs ≥ {MIN_SERIES_LENGTH} points per person
    </span>
  </div>

  {#if uploadError}
    <p class="notice notice--error" role="alert">{uploadError}</p>
  {/if}

  {#if uploadInfo && uploadInfo.dropped > 0}
    <DynamicSentence
      template={'{dropped} of {total} persons were dropped for having fewer than {min} observations; the estimates use the {kept} remaining persons.'}
      values={{ dropped: uploadInfo.dropped, total: uploadInfo.total, kept: uploadInfo.kept, min: MIN_SERIES_LENGTH }}
    />
  {/if}

  {#if activeEstimate && activeMatrix.length >= 1}
    <div class="ar1-panel">
      <figure class="chart-cell">
        <figcaption>Per-person trajectories ({activeMatrix.length} persons)</figcaption>
        <div class="chart" bind:this={seriesEl} role="img"
             aria-label="Each person's value over time"></div>
      </figure>
      <div class="charts">
        <figure class="chart-cell">
          <figcaption>Empirical ACF (averaged over persons)</figcaption>
          <div class="chart" bind:this={acfEl} role="img"
               aria-label="Empirical autocorrelation by lag"></div>
        </figure>
        <figure class="chart-cell">
          <figcaption>Per-person inertia estimates φ̂ (dashed rule: mean)</figcaption>
          <div class="chart" bind:this={phiEl} role="img"
               aria-label="Histogram of per-person lag-1 OLS estimates"></div>
        </figure>
      </div>

      <DynamicSentence
        template={'Across {persons} persons, the mean lag-1 OLS inertia is φ̂ = {meanPhi} (median {medPhi}); the pooled empirical ACF(1) = {acf1} and mean within-person SD = {sd}.'}
        values={{
          persons: activeEstimate.persons,
          meanPhi: fmt(activeEstimate.meanPhiHat),
          medPhi: fmt(activeEstimate.medianPhiHat),
          acf1: fmt(activeEstimate.acf[0]),
          sd: fmt(activeEstimate.meanSd),
        }}
      />
    </div>
  {:else if !uploadError}
    <p class="notice" role="note">
      Upload a long-format CSV (one row per person–day observation) and map the
      <code>id</code>, <code>time</code>, and <code>value</code> columns, or load the
      bundled example above.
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
      {#if reveal && result}
        <span class="reveal__truth">
          φ = {params.phi.toFixed(2)} · μ = {result.trueMu.toFixed(0)} · σ = {params.sigma.toFixed(2)} · τ = {params.tau.toFixed(2)}
          → stationary SD = σ/√(1−φ²) = {fmt(result.stationarySd)} · theoretical ACF(k) = φ^k
        </span>
      {/if}
    </div>

    <figure class="chart-cell">
      <figcaption>
        Per-person trajectories (this draw)
        {#if reveal}(dashed ink: grand mean μ; dashed accent: μ ± stationary SD){/if}
      </figcaption>
      <div class="chart" bind:this={seriesEl} role="img"
           aria-label="Each person's value over time"></div>
    </figure>

    <div class="charts">
      <figure class="chart-cell">
        <figcaption>
          Empirical ACF vs lag
          {#if reveal}(accent line: theoretical φ^lag){/if}
        </figcaption>
        <div class="chart" bind:this={acfEl} role="img"
             aria-label="Empirical autocorrelation by lag, with theoretical overlay on reveal"></div>
      </figure>
      <figure class="chart-cell">
        <figcaption>Per-person φ̂ vs true φ (accent rule: true φ; dashed: mean φ̂)</figcaption>
        <div class="chart" bind:this={phiEl} role="img"
             aria-label="Histogram of per-person lag-1 OLS estimates against the true phi"></div>
      </figure>
    </div>
  </SimPanel>

  {#if result}
    <div class="sim-readout">
      <DynamicSentence
        template={'Across {persons} persons of T = {T}, the mean lag-1 OLS estimate is φ̂ = {meanPhi} against the true φ = {truePhi} — a {biasDir} of {biasAbs}. The pooled empirical ACF(1) = {acf1} (theoretical φ = {truePhi}).'}
        values={{
          persons: params.persons,
          T: params.timePoints,
          meanPhi: fmt(result.estimate.meanPhiHat),
          truePhi: params.phi.toFixed(2),
          biasDir,
          biasAbs: fmt(Math.abs(result.estimate.meanPhiHat - params.phi)),
          acf1: fmt(result.estimate.acf[0]),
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

  .charts {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: var(--space-m);
    margin-top: var(--space-m);
  }
  .chart-cell {
    margin: 0;
    min-width: 0;
  }
  .chart-cell figcaption {
    font-size: var(--step--1);
    font-weight: 600;
    color: var(--ink-soft);
    margin-bottom: var(--space-2xs);
  }
  @media (max-width: 46rem) {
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

  .ar1-panel {
    display: grid;
    gap: var(--space-m);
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
