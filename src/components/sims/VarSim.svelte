<script lang="ts">
  /**
   * VarSim — draws bivariate VAR(1) series for many persons (shared coefficient
   * matrix A, person-varying means) and estimates per-person A by OLS, pooled by
   * elementwise mean. It shows one sampled person's two-variable trajectory and
   * the distribution of per-person coefficient estimates against the true A, so
   * the small-T bias of the inertia terms is visible. When the coefficients imply
   * a spectral radius >= 1 the process is non-stationary and a warning is shown
   * instead of a chart (a pedagogical failure mode).
   *
   * All model logic lives in src/lib/stats/var1.ts (pure, seeded, unit-tested).
   * This component is control + view wiring only.
   *
   * mode="upload": long-format (id, time, x, y) CSV is grouped by person and
   * sorted by time; persons with fewer than MIN_SERIES_LENGTH observations are
   * dropped with a visible count, and the same estimators + charts run on the rest.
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
    ingestVar,
    type Var1Params,
    type VarEstimate,
    type PersonSeries,
    type VarLongRow,
    type Mat2,
    MIN_SERIES_LENGTH,
  } from '../../lib/stats/var1';

  interface Props {
    mode?: 'builtin' | 'upload';
  }
  let { mode = 'builtin' }: Props = $props();

  // ---- controls -----------------------------------------------------------
  const schema: ParamSpec[] = [
    { key: 'a11', label: 'X inertia a₁₁', type: 'float', min: -0.9, max: 0.9, step: 0.05, default: 0.5 },
    { key: 'a22', label: 'Y inertia a₂₂', type: 'float', min: -0.9, max: 0.9, step: 0.05, default: 0.4 },
    { key: 'a12', label: 'Cross-lag a₁₂ (Y→X)', type: 'float', min: -0.9, max: 0.9, step: 0.05, default: 0.0 },
    { key: 'a21', label: 'Cross-lag a₂₁ (X→Y)', type: 'float', min: -0.9, max: 0.9, step: 0.05, default: 0.0 },
    { key: 'rho', label: 'Innovation corr ρ', type: 'float', min: -0.9, max: 0.9, step: 0.05, default: 0.2 },
    { key: 'timePoints', label: 'Time points per person T', type: 'int', min: 10, max: 200, step: 1, default: 50 },
    { key: 'persons', label: 'Persons', type: 'int', min: 1, max: 80, step: 1, default: 30 },
    { key: 'tau', label: 'Between-person SD τ', type: 'float', min: 0, max: 3, step: 0.05, default: 1.0 },
  ];

  const presets: Preset[] = [
    {
      label: 'Independent inertia',
      values: { a11: 0.5, a22: 0.4, a12: 0.0, a21: 0.0, rho: 0.2, timePoints: 50, persons: 30, tau: 1.0 },
    },
    {
      label: 'One-way spillover (X→Y)',
      values: { a11: 0.5, a22: 0.4, a12: 0.0, a21: 0.3, rho: 0.2, timePoints: 50, persons: 30, tau: 1.0 },
    },
    {
      label: 'Feedback loop',
      values: { a11: 0.35, a22: 0.35, a12: 0.25, a21: 0.25, rho: 0.2, timePoints: 50, persons: 30, tau: 1.0 },
    },
    {
      label: 'Tiny T: biased estimates',
      values: { a11: 0.5, a22: 0.4, a12: 0.0, a21: 0.3, rho: 0.2, timePoints: 12, persons: 60, tau: 1.0 },
    },
  ];

  // ---- state --------------------------------------------------------------
  let sim = $state<SimState>(initialSimState(schema, presets));
  let reveal = $state(false);

  // upload-mode state
  let uploadPersons = $state<PersonSeries[]>([]);
  let uploadEstimate = $state<VarEstimate | null>(null);
  let uploadInfo = $state<{ kept: number; dropped: number; total: number } | null>(null);
  let uploadError = $state('');
  let sampleLoading = $state(false);

  const params = $derived<Var1Params>({
    a11: Number(sim.values.a11 ?? 0.5),
    a22: Number(sim.values.a22 ?? 0.4),
    a12: Number(sim.values.a12 ?? 0.0),
    a21: Number(sim.values.a21 ?? 0.0),
    rho: Number(sim.values.rho ?? 0.2),
    timePoints: Number(sim.values.timePoints ?? 50),
    persons: Number(sim.values.persons ?? 30),
    tau: Number(sim.values.tau ?? 1.0),
  });

  const result = $derived(mode === 'builtin' ? generate(params, sim.seed) : null);
  const stationary = $derived(mode === 'upload' ? true : (result?.stationary ?? true));

  // The series + estimate currently on screen (either mode).
  const activeSeries = $derived<PersonSeries[]>(
    mode === 'upload' ? uploadPersons : (result?.series ?? [])
  );
  const activeEstimate = $derived<VarEstimate | null>(
    mode === 'upload' ? uploadEstimate : (result?.estimate ?? null)
  );

  // ---- upload handlers ----------------------------------------------------
  function ingest(rows: VarLongRow[]) {
    const res = ingestVar(rows);
    if (res.keptCount < 1 || !res.estimate) {
      uploadPersons = [];
      uploadEstimate = null;
      uploadInfo = { kept: res.keptCount, dropped: res.droppedCount, total: res.totalCount };
      uploadError = `No person has at least ${MIN_SERIES_LENGTH} observations, so there is nothing to estimate.`;
      return;
    }
    uploadError = '';
    uploadPersons = res.persons;
    uploadEstimate = res.estimate;
    uploadInfo = { kept: res.keptCount, dropped: res.droppedCount, total: res.totalCount };
  }

  function onUpload(data: MappedData) {
    const rows: VarLongRow[] = data.rows.map((r) => ({
      id: String(r.id),
      time: Number(r.time),
      x: Number(r.x),
      y: Number(r.y),
    }));
    ingest(rows);
  }

  async function loadSample() {
    sampleLoading = true;
    uploadError = '';
    try {
      const url = `${import.meta.env.BASE_URL}data/sample-var.csv`;
      const text = await (await fetch(url)).text();
      const parsed = Papa.parse<Record<string, string>>(text, {
        header: true,
        skipEmptyLines: true,
      });
      const rows: VarLongRow[] = parsed.data.map((r) => ({
        id: String(r.id),
        time: Number(r.time),
        x: Number(r.x),
        y: Number(r.y),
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

  let tsEl = $state<HTMLDivElement | null>(null);
  let coefEl = $state<HTMLDivElement | null>(null);

  function widthOf(el: HTMLDivElement | null): number {
    return Math.max(280, el?.clientWidth || 320);
  }

  const COEFS: { key: [number, number]; label: string }[] = [
    { key: [0, 0], label: 'a₁₁ · X inertia' },
    { key: [0, 1], label: 'a₁₂ · Y→X' },
    { key: [1, 0], label: 'a₂₁ · X→Y' },
    { key: [1, 1], label: 'a₂₂ · Y inertia' },
  ];
  const COEF_ORDER = COEFS.map((c) => c.label);

  // Two-variable time series for one sampled person.
  $effect(() => {
    if (!tsEl) return;
    if (mode === 'builtin' && !stationary) {
      tsEl.replaceChildren();
      return;
    }
    const person = activeSeries[0];
    if (!person) {
      tsEl.replaceChildren();
      return;
    }
    const data: { t: number; v: number; series: string }[] = [];
    for (let t = 0; t < person.x1.length; t++) {
      data.push({ t: t + 1, v: person.x1[t], series: 'X' });
      data.push({ t: t + 1, v: person.x2[t], series: 'Y' });
    }
    tsEl.replaceChildren(
      Plot.plot({
        width: widthOf(tsEl),
        height: 260,
        marginLeft: 48,
        marginBottom: 40,
        style: AXIS,
        color: { domain: ['X', 'Y'], range: ['var(--highlight)', 'var(--accent)'], legend: true },
        x: { label: 'Time →' },
        y: { label: '↑ Value', grid: true },
        marks: [
          Plot.line(data, { x: 't', y: 'v', stroke: 'series', strokeWidth: 1.5 }),
          Plot.dot(data, { x: 't', y: 'v', fill: 'series', r: 2 }),
        ],
      })
    );
  });

  // Per-person coefficient estimates vs the true A (accent tick) and the pooled
  // mean estimate (dashed ink tick), one row per coefficient.
  $effect(() => {
    if (!coefEl) return;
    const est = activeEstimate;
    if (!est || (mode === 'builtin' && !stationary)) {
      coefEl.replaceChildren();
      return;
    }
    const points: { coef: string; v: number }[] = [];
    for (const a of est.aHats) {
      if (!a) continue;
      for (const c of COEFS) {
        const val = a[c.key[0]][c.key[1]];
        if (Number.isFinite(val)) points.push({ coef: c.label, v: val });
      }
    }
    if (!points.length) {
      coefEl.replaceChildren();
      return;
    }
    const meanRows = COEFS.map((c) => ({ coef: c.label, v: est.meanA[c.key[0]][c.key[1]] }))
      .filter((d) => Number.isFinite(d.v));
    const marks: Plot.Markish[] = [
      Plot.ruleX([0], { stroke: 'var(--line-strong)' }),
      Plot.dot(points, { x: 'v', y: 'coef', fill: 'var(--highlight)', fillOpacity: 0.35, r: 3 }),
      Plot.tickX(meanRows, { x: 'v', y: 'coef', stroke: 'var(--ink)', strokeWidth: 2, strokeDasharray: '4 3' }),
    ];
    if (mode === 'builtin' && result) {
      const trueRows = COEFS.map((c) => ({ coef: c.label, v: result.A[c.key[0]][c.key[1]] }));
      marks.push(Plot.tickX(trueRows, { x: 'v', y: 'coef', stroke: 'var(--accent)', strokeWidth: 2 }));
    }
    const xs = points.map((p) => p.v);
    const lo = Math.min(-0.5, ...xs) - 0.05;
    const hi = Math.max(1, ...xs) + 0.05;
    coefEl.replaceChildren(
      Plot.plot({
        width: widthOf(coefEl),
        height: 260,
        marginLeft: 110,
        marginBottom: 40,
        style: AXIS,
        x: { label: 'Coefficient estimate →', domain: [lo, hi] },
        y: { label: null, domain: COEF_ORDER },
        marks,
      })
    );
  });

  // ---- downloads ----------------------------------------------------------
  function getSVG(): SVGSVGElement | null {
    return tsEl?.querySelector('svg') ?? null;
  }

  function getCSV(): string {
    const lines = ['id,time,x,y'];
    for (const p of activeSeries) {
      for (let t = 0; t < p.x1.length; t++) {
        lines.push(`${p.id},${t + 1},${p.x1[t].toFixed(4)},${p.x2[t].toFixed(4)}`);
      }
    }
    return lines.join('\n') + '\n';
  }

  function fmt(x: number): string {
    return Number.isFinite(x) ? x.toFixed(3) : '—';
  }
  function fmt2(x: number): string {
    return Number.isFinite(x) ? x.toFixed(2) : '—';
  }
  function matStr(M: Mat2 | null): string {
    if (!M) return '—';
    return `[[${fmt2(M[0][0])}, ${fmt2(M[0][1])}], [${fmt2(M[1][0])}, ${fmt2(M[1][1])}]]`;
  }
</script>

{#if mode === 'upload'}
  <DataUpload roles={['id', 'time', 'x', 'y']} minRows={MIN_SERIES_LENGTH} ondata={onUpload} />

  <div class="sample-load">
    <button type="button" class="btn" onclick={loadSample} disabled={sampleLoading}>
      {sampleLoading ? 'Loading…' : 'Load the bundled sample dataset'}
    </button>
    <span class="sample-load__hint">
      long format (id, time, x, y) · needs ≥ {MIN_SERIES_LENGTH} points per person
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

  {#if activeEstimate && activeSeries.length >= 1}
    <div class="var-panel">
      <figure class="chart-cell">
        <figcaption>Person {activeSeries[0].id}: X and Y over time</figcaption>
        <div class="chart" bind:this={tsEl} role="img" aria-label="One person's two variables over time"></div>
      </figure>
      <figure class="chart-cell">
        <figcaption>Per-person coefficient estimates (dashed rule: pooled mean)</figcaption>
        <div class="chart" bind:this={coefEl} role="img" aria-label="Per-person VAR(1) coefficient estimates"></div>
      </figure>

      <DynamicSentence
        template={'Across {persons} persons ({nFinite} estimable), the mean estimated matrix is Â = {A}. Empirical lag-1 cross-correlations: X→Y = {cyx}, Y→X = {cxy}.'}
        values={{
          persons: activeEstimate.persons,
          nFinite: activeEstimate.nFinite,
          A: matStr(activeEstimate.meanA),
          cyx: fmt(activeEstimate.crossCorr1[1][0]),
          cxy: fmt(activeEstimate.crossCorr1[0][1]),
        }}
      />
    </div>
  {:else if !uploadError}
    <p class="notice" role="note">
      Upload a long-format CSV (one row per person–time observation of two
      variables) and map the <code>id</code>, <code>time</code>, <code>x</code>,
      and <code>y</code> columns, or load the bundled example above.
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
          A = {matStr(result.A)} · Σ = {matStr(result.Sigma)} · Γ₀ = {matStr(result.Gamma0)} · spectral radius = {fmt(result.spectralRadius)}
        </span>
      {/if}
    </div>

    {#if result && !result.stationary}
      <p class="notice notice--warn" role="alert">
        These coefficients give a spectral radius of {fmt(result.spectralRadius)} (≥ 1), so the
        VAR(1) process is non-stationary — it does not settle to a stable
        distribution and would grow without bound. Lower the inertia or cross-lags
        until the spectral radius drops below 1.
      </p>
    {:else}
      <figure class="chart-cell">
        <figcaption>
          Person {activeSeries[0]?.id ?? '1'}: X and Y over time (one draw)
        </figcaption>
        <div class="chart" bind:this={tsEl} role="img" aria-label="One person's two variables over time"></div>
      </figure>

      <figure class="chart-cell">
        <figcaption>
          Per-person coefficient estimates
          {#if reveal}(accent tick: true value; dashed: pooled mean){:else}(dashed: pooled mean){/if}
        </figcaption>
        <div class="chart" bind:this={coefEl} role="img" aria-label="Per-person VAR(1) coefficient estimates against the true matrix"></div>
      </figure>
    {/if}
  </SimPanel>

  {#if result && result.stationary}
    <div class="sim-readout">
      <DynamicSentence
        template={'At T = {T} across {persons} persons, the mean estimated inertia is â₁₁ = {a11h} (true {a11}), â₂₂ = {a22h} (true {a22}); the cross-lags are â₁₂ = {a12h} (true {a12}) and â₂₁ = {a21h} (true {a21}).'}
        values={{
          T: params.timePoints,
          persons: params.persons,
          a11h: fmt(result.estimate.meanA[0][0]), a11: fmt2(params.a11),
          a22h: fmt(result.estimate.meanA[1][1]), a22: fmt2(params.a22),
          a12h: fmt(result.estimate.meanA[0][1]), a12: fmt2(params.a12),
          a21h: fmt(result.estimate.meanA[1][0]), a21: fmt2(params.a21),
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

  .var-panel {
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
  .notice--warn {
    border-style: solid;
    border-color: var(--accent);
    color: var(--accent);
  }
</style>
