<script lang="ts">
  /**
   * IccSim — generates a subjects x raters score matrix from a two-way
   * variance-components model and estimates three single-measure intraclass
   * correlation coefficients: ICC(1), ICC(A,1)/ICC(2,1) (absolute agreement)
   * and ICC(C,1)/ICC(3,1) (consistency). It shows the rater spread across
   * subjects and the sampling variability of the estimators across independent
   * re-draws, and — on "reveal" — the true variance components and the
   * population ICCs they imply.
   *
   * All model logic lives in src/lib/stats/icc.ts (pure, seeded, unit-tested
   * against the Shrout & Fleiss (1979) worked example). This component is
   * control + view wiring only.
   *
   * mode="upload": long-format (id, rater, score) CSV is pivoted to a balanced
   * subjects x raters matrix and the same estimators + rater-spread chart run
   * on it. Incomplete subjects are dropped with a visible count notice.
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
    estimateICC,
    pivotLongToWide,
    type IccParams,
    type IccEstimate,
    type LongRow,
  } from '../../lib/stats/icc';

  interface Props {
    mode?: 'builtin' | 'upload';
  }
  let { mode = 'builtin' }: Props = $props();

  // ---- controls -----------------------------------------------------------
  const schema: ParamSpec[] = [
    { key: 'subjects', label: 'Subjects (targets)', type: 'int', min: 3, max: 60, step: 1, default: 20 },
    { key: 'raters', label: 'Raters (judges)', type: 'int', min: 2, max: 10, step: 1, default: 4 },
    { key: 'varSubject', label: 'Subject variance σ²ₛ', type: 'float', min: 0, max: 3, step: 0.05, default: 1.0 },
    { key: 'varRater', label: 'Rater variance σ²ᵣ (bias)', type: 'float', min: 0, max: 3, step: 0.05, default: 0.1 },
    { key: 'varError', label: 'Error variance σ²ₑ', type: 'float', min: 0.05, max: 3, step: 0.05, default: 0.35 },
  ];

  const presets: Preset[] = [
    {
      label: 'Typical inter-rater study',
      values: { subjects: 20, raters: 4, varSubject: 1.0, varRater: 0.1, varError: 0.35 },
    },
    {
      label: 'Small pilot (unstable)',
      values: { subjects: 5, raters: 3, varSubject: 1.0, varRater: 0.1, varError: 0.35 },
    },
    {
      label: 'Rater bias: ICC(2,1) ≠ ICC(3,1)',
      values: { subjects: 20, raters: 4, varSubject: 1.0, varRater: 1.5, varError: 0.3 },
    },
    {
      label: 'Near-perfect agreement',
      values: { subjects: 30, raters: 5, varSubject: 1.0, varRater: 0.02, varError: 0.08 },
    },
  ];

  // ---- state --------------------------------------------------------------
  // Seed the parent state with the exact state SimPanel lands on (first preset
  // merged over schema defaults) so the server-rendered HTML matches the
  // controls before hydration.
  let sim = $state<SimState>(initialSimState(schema, presets));
  let reveal = $state(false);

  // upload-mode state
  let uploadMatrix = $state<number[][] | null>(null);
  let uploadRaterLabels = $state<string[]>([]);
  let uploadInfo = $state<{ kept: number; dropped: number; total: number } | null>(null);
  let uploadError = $state('');
  let sampleLoading = $state(false);

  const params = $derived<IccParams>({
    subjects: Number(sim.values.subjects ?? 20),
    raters: Number(sim.values.raters ?? 4),
    varSubject: Number(sim.values.varSubject ?? 1.0),
    varRater: Number(sim.values.varRater ?? 0.1),
    varError: Number(sim.values.varError ?? 0.35),
  });

  const result = $derived(mode === 'builtin' ? generate(params, sim.seed) : null);

  // upload estimate
  const uploadEstimate = $derived<IccEstimate | null>(
    uploadMatrix && uploadMatrix.length >= 2 && uploadMatrix[0].length >= 2
      ? estimateICC(uploadMatrix)
      : null
  );

  // The matrix + rater labels currently on screen (either mode).
  const activeMatrix = $derived<number[][]>(
    mode === 'upload' ? (uploadMatrix ?? []) : (result?.matrix ?? [])
  );
  const activeRaters = $derived<string[]>(
    mode === 'upload' ? uploadRaterLabels : (result?.raterLabels ?? [])
  );
  const activeEstimate = $derived<IccEstimate | null>(
    mode === 'upload' ? uploadEstimate : (result?.estimate ?? null)
  );

  // ---- upload handlers ----------------------------------------------------
  function ingestLong(rows: LongRow[]) {
    const pivot = pivotLongToWide(rows);
    if (pivot.matrix.length < 2) {
      uploadMatrix = null;
      uploadRaterLabels = [];
      uploadInfo = { kept: pivot.matrix.length, dropped: pivot.droppedSubjects, total: pivot.totalSubjects };
      uploadError = 'Need at least 2 complete subjects (each scored by every rater) to estimate an ICC.';
      return;
    }
    if (pivot.raterLabels.length < 2) {
      uploadMatrix = null;
      uploadRaterLabels = [];
      uploadInfo = null;
      uploadError = 'Need at least 2 distinct raters.';
      return;
    }
    uploadError = '';
    uploadMatrix = pivot.matrix;
    uploadRaterLabels = pivot.raterLabels;
    uploadInfo = { kept: pivot.keptIds.length, dropped: pivot.droppedSubjects, total: pivot.totalSubjects };
  }

  function onUpload(data: MappedData) {
    const rows: LongRow[] = data.rows.map((r) => ({
      id: String(r.id),
      rater: String(r.rater),
      score: Number(r.score),
    }));
    ingestLong(rows);
  }

  async function loadSample() {
    sampleLoading = true;
    uploadError = '';
    try {
      const url = `${import.meta.env.BASE_URL}data/shrout-fleiss-1979.csv`;
      const text = await (await fetch(url)).text();
      const parsed = Papa.parse<Record<string, string>>(text, {
        header: true,
        skipEmptyLines: true,
      });
      const rows: LongRow[] = parsed.data.map((r) => ({
        id: String(r.id),
        rater: String(r.rater),
        score: Number(r.score),
      }));
      ingestLong(rows);
    } catch (err) {
      uploadError = `Could not load the bundled example: ${(err as Error).message}`;
    } finally {
      sampleLoading = false;
    }
  }

  // ---- charts -------------------------------------------------------------
  const AXIS = { fontFamily: 'var(--font-sans)' };

  let spreadEl = $state<HTMLDivElement | null>(null);
  let variabilityEl = $state<HTMLDivElement | null>(null);

  function widthOf(el: HTMLDivElement | null): number {
    return Math.max(280, el?.clientWidth || 320);
  }

  // Rater-spread chart: subjects (sorted by their mean rating) on x, score on y,
  // one line + dots per rater. Vertical separation of the rater lines is rater
  // bias; scatter within a subject is disagreement.
  $effect(() => {
    if (!spreadEl) return;
    const matrix = activeMatrix;
    const raters = activeRaters;
    if (matrix.length < 1 || raters.length < 1) {
      spreadEl.replaceChildren();
      return;
    }
    const rowMeans = matrix.map((row) => row.reduce((a, b) => a + b, 0) / row.length);
    const order = matrix.map((_, i) => i).sort((a, b) => rowMeans[a] - rowMeans[b]);
    const rank = new Array<number>(matrix.length);
    order.forEach((idx, pos) => (rank[idx] = pos + 1));

    const data: { rank: number; rater: string; score: number }[] = [];
    for (let i = 0; i < matrix.length; i++) {
      for (let j = 0; j < raters.length; j++) {
        data.push({ rank: rank[i], rater: raters[j], score: matrix[i][j] });
      }
    }

    spreadEl.replaceChildren(
      Plot.plot({
        width: widthOf(spreadEl),
        height: 260,
        marginLeft: 48,
        marginBottom: 40,
        style: AXIS,
        x: { label: 'Subjects (sorted by mean score) →' },
        y: { label: '↑ Score', grid: true },
        color: { legend: true, scheme: 'tableau10' },
        marks: [
          Plot.line(data, { x: 'rank', y: 'score', stroke: 'rater', strokeWidth: 1, strokeOpacity: 0.5, curve: 'catmull-rom' }),
          Plot.dot(data, { x: 'rank', y: 'score', fill: 'rater', r: 3 }),
          Plot.ruleY([0]),
        ],
      })
    );
  });

  // Sampling-variability chart (builtin only): distribution of ICC(2,1) and
  // ICC(3,1) across independent re-draws. On the rater-bias preset the two
  // distributions separate. On reveal, dashed rules mark the population values.
  $effect(() => {
    if (mode !== 'builtin' || !variabilityEl || !result) return;
    const data: { estimator: string; v: number }[] = [];
    for (const r of result.replications) {
      if (Number.isFinite(r.icc2)) data.push({ estimator: 'ICC(A,1)/ICC(2,1)', v: r.icc2 });
      if (Number.isFinite(r.icc3)) data.push({ estimator: 'ICC(C,1)/ICC(3,1)', v: r.icc3 });
    }
    const marks: Plot.Markish[] = [
      Plot.rectY(
        data,
        Plot.binX({ y: 'count' }, { x: 'v', fill: 'estimator', fillOpacity: 0.55, thresholds: 34 })
      ),
      Plot.ruleY([0]),
    ];
    if (reveal) {
      marks.push(
        Plot.ruleX([result.population.agreement], { stroke: 'var(--accent)', strokeWidth: 2, strokeDasharray: '4 3' }),
        Plot.ruleX([result.population.consistency], { stroke: 'var(--ink)', strokeWidth: 2, strokeDasharray: '4 3' })
      );
    }
    variabilityEl.replaceChildren(
      Plot.plot({
        width: widthOf(variabilityEl),
        height: 240,
        marginLeft: 48,
        marginBottom: 40,
        style: AXIS,
        x: { label: 'Estimated ICC across re-draws →', domain: [Math.min(0, ...data.map((d) => d.v)), 1] },
        y: { label: '↑ Count', grid: true },
        color: { legend: true, scheme: 'set2' },
        marks,
      })
    );
  });

  // ---- downloads ----------------------------------------------------------
  function getSVG(): SVGSVGElement | null {
    return spreadEl?.querySelector('svg') ?? null;
  }

  function getCSV(): string {
    const matrix = activeMatrix;
    const raters = activeRaters;
    if (!matrix.length || !raters.length) return 'subject\n';
    const header = ['subject', ...raters].join(',');
    const lines = [header];
    matrix.forEach((row, i) => lines.push([i + 1, ...row.map((v) => v.toFixed(4))].join(',')));
    return lines.join('\n') + '\n';
  }

  function fmt(x: number): string {
    return Number.isFinite(x) ? x.toFixed(3) : '—';
  }
</script>

{#if mode === 'upload'}
  <DataUpload roles={['id', 'rater', 'score']} minRows={4} ondata={onUpload} />

  <div class="sample-load">
    <button type="button" class="btn" onclick={loadSample} disabled={sampleLoading}>
      {sampleLoading ? 'Loading…' : 'Load the Shrout & Fleiss (1979) example'}
    </button>
    <span class="sample-load__hint">6 subjects × 4 raters · long format (id, rater, score)</span>
  </div>

  {#if uploadError}
    <p class="notice notice--error" role="alert">{uploadError}</p>
  {/if}

  {#if uploadInfo && uploadInfo.dropped > 0}
    <DynamicSentence
      template={'{dropped} of {total} subjects were dropped for not having a complete set of rater scores; the ICC is computed on the {kept} complete subjects.'}
      values={{ dropped: uploadInfo.dropped, total: uploadInfo.total, kept: uploadInfo.kept }}
    />
  {/if}

  {#if activeEstimate && activeMatrix.length >= 2}
    <div class="icc-panel">
      <figure class="chart-cell">
        <figcaption>Rater spread across subjects ({activeMatrix.length} subjects × {activeRaters.length} raters)</figcaption>
        <div class="chart" bind:this={spreadEl} role="img"
             aria-label="Each rater's scores across subjects, sorted by subject mean"></div>
      </figure>

      {@render estimateTable(activeEstimate)}

      <DynamicSentence
        template={'On {n} subjects × {k} raters, ICC(1) = {icc1}, ICC(A,1)/ICC(2,1) = {icc2} (absolute agreement), ICC(C,1)/ICC(3,1) = {icc3} (consistency).'}
        values={{
          n: activeEstimate.n,
          k: activeEstimate.k,
          icc1: fmt(activeEstimate.icc1),
          icc2: fmt(activeEstimate.icc2),
          icc3: fmt(activeEstimate.icc3),
        }}
      />
    </div>
  {:else if !uploadError}
    <p class="notice" role="note">
      Upload a long-format CSV (one row per subject–rater rating) and map the
      <code>id</code>, <code>rater</code>, and <code>score</code> columns, or load the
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
          σ²ₛ = {params.varSubject.toFixed(2)} · σ²ᵣ = {params.varRater.toFixed(2)} · σ²ₑ = {params.varError.toFixed(2)}
          → population ICC: agreement = {fmt(result.population.agreement)}, consistency = {fmt(result.population.consistency)}
        </span>
      {/if}
    </div>

    <div class="charts">
      <figure class="chart-cell">
        <figcaption>Rater spread across subjects (this draw)</figcaption>
        <div class="chart" bind:this={spreadEl} role="img"
             aria-label="Each rater's scores across subjects, sorted by subject mean"></div>
      </figure>
      <figure class="chart-cell">
        <figcaption>
          Sampling variability of the estimators across re-draws
          {#if reveal}(dashed rules: population agreement in accent, consistency in ink){/if}
        </figcaption>
        <div class="chart" bind:this={variabilityEl} role="img"
             aria-label="Histograms of ICC(2,1) and ICC(3,1) across independent re-draws"></div>
      </figure>
    </div>

    {#if activeEstimate}
      {@render estimateTable(activeEstimate)}
    {/if}
  </SimPanel>

  {#if result}
    <div class="sim-readout">
      <DynamicSentence
        template={'At {n} subjects × {k} raters, this draw gives ICC(1) = {icc1}, ICC(A,1)/ICC(2,1) = {icc2}, ICC(C,1)/ICC(3,1) = {icc3}. Across {reps} independent re-draws, ICC(2,1) has SD {sd2} (mean {m2}) and ICC(3,1) SD {sd3} (mean {m3}).'}
        values={{
          n: params.subjects,
          k: params.raters,
          icc1: fmt(result.estimate.icc1),
          icc2: fmt(result.estimate.icc2),
          icc3: fmt(result.estimate.icc3),
          reps: result.replications.length,
          sd2: fmt(result.spread.icc2),
          m2: fmt(result.repMean.icc2),
          sd3: fmt(result.spread.icc3),
          m3: fmt(result.repMean.icc3),
        }}
      />
    </div>
  {/if}
{/if}

{#snippet estimateTable(e: IccEstimate)}
  <table class="icc-table">
    <thead>
      <tr><th>Coefficient</th><th>Model</th><th class="num">Estimate</th></tr>
    </thead>
    <tbody>
      <tr>
        <td>ICC(1)</td>
        <td>one-way random, single measure</td>
        <td class="num">{fmt(e.icc1)}</td>
      </tr>
      <tr>
        <td>ICC(A,1) = ICC(2,1)</td>
        <td>two-way random, absolute agreement</td>
        <td class="num">{fmt(e.icc2)}</td>
      </tr>
      <tr>
        <td>ICC(C,1) = ICC(3,1)</td>
        <td>two-way mixed, consistency</td>
        <td class="num">{fmt(e.icc3)}</td>
      </tr>
    </tbody>
  </table>
{/snippet}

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

  .icc-panel {
    display: grid;
    gap: var(--space-m);
    margin-top: var(--space-m);
  }

  .icc-table {
    border-collapse: collapse;
    width: 100%;
    font-size: var(--step--1);
    margin-top: var(--space-s);
  }
  .icc-table th,
  .icc-table td {
    text-align: left;
    padding: var(--space-2xs) var(--space-s);
    border-bottom: 1px solid var(--line);
  }
  .icc-table thead th {
    color: var(--ink-soft);
    font-weight: 600;
    border-bottom: 1px solid var(--line-strong);
  }
  .icc-table .num {
    text-align: right;
    font-family: var(--font-mono);
    color: var(--accent);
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
