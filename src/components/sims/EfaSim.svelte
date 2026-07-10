<script lang="ts">
  /**
   * EfaSim — exploratory factor analysis: a k-factor simple-structure
   * population loading matrix Lambda generates standardized items; the sample
   * correlation matrix is eigendecomposed (a hand-rolled cyclic Jacobi
   * eigensolver), factors are extracted by iterative principal axis factoring
   * and rotated to simple structure with classic pairwise varimax, and Horn's
   * (1965) parallel analysis diagnoses how many factors the data support.
   * Shows:
   *   (1) a scree plot — sample eigenvalues, the parallel-analysis mean line,
   *       and the Kaiser y=1 reference line;
   *   (2) the rotated (estimated) loading matrix as a plain table, with the
   *       true Lambda shown alongside on "Reveal";
   * DynamicSentences report the retained-factor counts (parallel analysis vs
   * Kaiser's rule vs the true k) and the per-factor Tucker's congruence
   * coefficient between the rotated estimate and the true model.
   *
   * All model logic lives in src/lib/stats/efa.ts (pure, seeded, tested). This
   * component is control + view wiring only.
   *
   * mode="upload": the visitor maps 6-12 numeric item columns and chooses how
   * many factors to extract; the same extraction + rotation + parallel
   * analysis run on the uploaded data (no true model, so no congruence).
   */
  import * as Plot from '@observablehq/plot';
  import SimPanel, {
    initialSimState,
    type ParamSpec,
    type Preset,
    type SimState,
  } from '../core/SimPanel.svelte';
  import DataUpload, { type MappedData } from '../core/DataUpload.svelte';
  import DynamicSentence from '../core/DynamicSentence.svelte';
  import {
    generateEfa,
    ingestEfa,
    type EfaParams,
    type EfaResult,
    type EfaUploadResult,
  } from '../../lib/stats/efa';

  interface Props {
    mode?: 'builtin' | 'upload';
  }
  let { mode = 'builtin' }: Props = $props();

  // ---- controls -----------------------------------------------------------
  const schema: ParamSpec[] = [
    { key: 'p', label: 'Items p', type: 'int', min: 6, max: 12, step: 1, default: 8 },
    { key: 'k', label: 'True factors k', type: 'int', min: 1, max: 3, step: 1, default: 2 },
    { key: 'mainLoading', label: 'Main loading', type: 'float', min: 0.2, max: 0.9, step: 0.05, default: 0.75 },
    { key: 'crossLoading', label: 'Cross-loading', type: 'float', min: 0, max: 0.4, step: 0.05, default: 0.05 },
    { key: 'n', label: 'Sample size n', type: 'int', min: 20, max: 2000, step: 10, default: 500 },
  ];

  const presets: Preset[] = [
    { label: 'Clean 2-factor structure', values: { p: 8, k: 2, mainLoading: 0.75, crossLoading: 0.05, n: 500 } },
    { label: 'Single factor', values: { p: 6, k: 1, mainLoading: 0.7, crossLoading: 0, n: 300 } },
    { label: 'Weak loadings', values: { p: 8, k: 2, mainLoading: 0.35, crossLoading: 0.2, n: 500 } },
    { label: 'Tiny n: unstable structure', values: { p: 8, k: 2, mainLoading: 0.75, crossLoading: 0.05, n: 25 } },
  ];

  // ---- state ----------------------------------------------------------------
  let sim = $state<SimState>(initialSimState(schema, presets));
  let reveal = $state(false);

  // upload-mode state
  let itemCount = $state(8);
  let extractFactors = $state(2);
  let uploadRows = $state<Record<string, string>[] | null>(null);
  let uploadKeys = $state<string[]>([]);
  let uploadError = $state('');
  let sampleLoading = $state(false);

  const params = $derived<EfaParams>({
    p: Number(sim.values.p ?? 8),
    k: Number(sim.values.k ?? 2),
    mainLoading: Number(sim.values.mainLoading ?? 0.75),
    crossLoading: Number(sim.values.crossLoading ?? 0.05),
    n: Number(sim.values.n ?? 500),
  });

  const builtin = $derived<EfaResult | null>(
    mode === 'builtin' ? generateEfa(params, sim.seed) : null
  );

  const upload = $derived<EfaUploadResult | null>(
    mode === 'upload' && uploadRows ? ingestEfa(uploadRows, uploadKeys, extractFactors, sim.seed) : null
  );

  // ---- upload handlers ------------------------------------------------------
  const roles = $derived(Array.from({ length: itemCount }, (_, i) => `item${i + 1}`));

  function onUpload(data: MappedData) {
    uploadKeys = roles.slice();
    uploadRows = data.rows;
    uploadError = '';
  }

  async function loadSample() {
    sampleLoading = true;
    uploadError = '';
    try {
      const Papa = (await import('papaparse')).default;
      const url = `${import.meta.env.BASE_URL}data/sample-efa.csv`;
      const text = await (await fetch(url)).text();
      const parsed = Papa.parse<Record<string, string>>(text, { header: true, skipEmptyLines: true });
      const cols = (parsed.meta.fields ?? []).slice(0, 12);
      itemCount = cols.length;
      uploadKeys = cols;
      uploadRows = parsed.data;
    } catch (err) {
      uploadError = `Could not load the bundled example: ${(err as Error).message}`;
    } finally {
      sampleLoading = false;
    }
  }

  // ---- formatting -------------------------------------------------------
  function fmt(x: number | null | undefined, d = 2): string {
    return typeof x === 'number' && Number.isFinite(x) ? x.toFixed(d) : '—';
  }

  // ---- aligned display of the rotated loadings against the true factor order
  // (reveal only — otherwise showing this ordering would leak the hidden
  // structure through column order alone).
  const alignedRotated = $derived.by<number[][] | null>(() => {
    if (!builtin || !reveal) return builtin?.rotated ?? null;
    const { order, signs } = builtin.match;
    return builtin.rotated.map((row) => order.map((estF, pos) => row[estF] * signs[pos]));
  });

  // ---- scree chart --------------------------------------------------------
  let screeEl = $state<HTMLDivElement | null>(null);

  function widthOf(el: HTMLDivElement | null): number {
    return Math.max(280, el?.clientWidth || 320);
  }

  const activeRawEigen = $derived<number[] | null>(
    mode === 'builtin' ? builtin?.rawEigen ?? null : upload?.rawEigen ?? null
  );
  const activePaMean = $derived<number[] | null>(
    mode === 'builtin' ? builtin?.paMeanEigen ?? null : upload?.paMeanEigen ?? null
  );

  $effect(() => {
    if (!screeEl) return;
    const rawEigen = activeRawEigen;
    const paMean = activePaMean;
    if (!rawEigen || !paMean) {
      screeEl.replaceChildren();
      return;
    }
    const data = rawEigen.map((v, i) => ({ idx: i + 1, sample: v, pa: paMean[i] }));
    screeEl.replaceChildren(
      Plot.plot({
        width: widthOf(screeEl),
        height: 260,
        marginLeft: 48,
        marginBottom: 40,
        style: { fontFamily: 'var(--font-sans)' },
        x: { label: 'component →', domain: [1, rawEigen.length] },
        y: { label: '↑ eigenvalue', grid: true },
        marks: [
          Plot.ruleY([1], { stroke: 'var(--line-strong)', strokeDasharray: '2 2' }),
          Plot.line(data, { x: 'idx', y: 'pa', stroke: 'var(--ink-soft)', strokeDasharray: '4 2' }),
          Plot.dot(data, { x: 'idx', y: 'pa', r: 2.5, fill: 'var(--ink-soft)' }),
          Plot.line(data, { x: 'idx', y: 'sample', stroke: 'var(--ink)' }),
          Plot.dot(data, { x: 'idx', y: 'sample', r: 3.5, fill: 'var(--ink)' }),
        ],
      })
    );
  });

  // ---- downloads ------------------------------------------------------------
  function getSVG(): SVGSVGElement | null {
    return screeEl?.querySelector('svg') ?? null;
  }
  function getCSV(): string {
    if (mode !== 'builtin' || !builtin) return '';
    const labs = Array.from({ length: builtin.p }, (_, i) => `item${i + 1}`);
    const lines = [labs.join(',')];
    for (const row of builtin.data) lines.push(row.map((x) => x.toFixed(6)).join(','));
    return lines.join('\n') + '\n';
  }
</script>

{#snippet loadingTable(labs: string[], matrix: number[][], communalities: number[] | null)}
  <table class="efa-table">
    <thead>
      <tr>
        <th>Item</th>
        {#each matrix[0] ?? [] as _, f (f)}<th class="num">Factor {f + 1}</th>{/each}
        {#if communalities}<th class="num">h²</th>{/if}
      </tr>
    </thead>
    <tbody>
      {#each matrix as row, i (i)}
        <tr>
          <td>{labs[i] ?? `item${i + 1}`}</td>
          {#each row as v, f (f)}
            <td class="num" class:strong={Math.abs(v) > 0.5}>{fmt(v, 2)}</td>
          {/each}
          {#if communalities}<td class="num">{fmt(communalities[i], 2)}</td>{/if}
        </tr>
      {/each}
    </tbody>
  </table>
{/snippet}

{#if mode === 'upload'}
  <div class="itemcount">
    <label class="control__label" for="efa-itemcount">
      Number of item columns
      <span class="control__value">{itemCount}</span>
    </label>
    <input
      id="efa-itemcount"
      type="range"
      min="6"
      max="12"
      step="1"
      value={itemCount}
      oninput={(e) => (itemCount = Number(e.currentTarget.value))}
    />
    <label class="control__label" for="efa-extractk">
      Factors to extract
      <span class="control__value">{extractFactors}</span>
    </label>
    <input
      id="efa-extractk"
      type="range"
      min="1"
      max="3"
      step="1"
      value={extractFactors}
      oninput={(e) => (extractFactors = Number(e.currentTarget.value))}
    />
    <p class="itemcount__hint">Map {itemCount} numeric item columns (6–12). Rows with any blank or non-numeric item cell are dropped.</p>
  </div>

  {#key itemCount}
    <DataUpload roles={roles} minRows={itemCount + 1} ondata={onUpload} />
  {/key}

  <div class="sample-load">
    <button type="button" class="btn" onclick={loadSample} disabled={sampleLoading}>
      {sampleLoading ? 'Loading…' : 'Load the bundled sample dataset'}
    </button>
    <span class="sample-load__hint">8 items, wide format</span>
  </div>

  {#if uploadError}
    <p class="notice notice--error" role="alert">{uploadError}</p>
  {/if}

  {#if upload}
    <DynamicSentence
      template={'{dropped} of {total} rows were dropped (incomplete or non-numeric); {kept} rows across {p} items were kept.'}
      values={{ dropped: upload.droppedCount, total: upload.totalCount, kept: upload.n, p: upload.p }}
    />

    {#if upload.refused}
      <p class="notice notice--error" role="alert">
        The kept sample size n = {upload.n} is not greater than p = {upload.p} items, so the correlation
        matrix cannot be factored. Provide more than {upload.p} complete rows.
      </p>
    {:else if upload.rotated}
      <figure class="chart-cell">
        <figcaption>Sample eigenvalues (solid) vs Horn's (1965) parallel-analysis mean (dashed) vs Kaiser's rule y = 1 (dotted)</figcaption>
        <div class="chart" bind:this={screeEl} role="img" aria-label="Scree plot"></div>
      </figure>

      <DynamicSentence
        template={'Parallel analysis retains {pa} factors; Kaiser’s rule (eigenvalue > 1) retains {kaiser}; {k} factors were extracted.'}
        values={{ pa: upload.paRetained ?? '—', kaiser: upload.kaiserRetained ?? '—', k: upload.k }}
      />

      <figure class="chart-cell">
        <figcaption>Rotated (varimax) loading matrix — items × factors</figcaption>
        {@render loadingTable(upload.items, upload.rotated, upload.extraction?.communalities ?? null)}
      </figure>
    {/if}
  {:else if !uploadError}
    <p class="notice" role="note">
      Upload a wide CSV (one row per case, one column per item) and map the item
      columns, or load the bundled example above.
    </p>
  {/if}
{:else}
  <SimPanel {schema} {presets} onchange={(s) => (sim = s)} {getCSV} {getSVG}>
    <div class="reveal">
      <button type="button" class="btn" class:btn--on={reveal} aria-pressed={reveal} onclick={() => (reveal = !reveal)}>
        {reveal ? 'Hide the generating model' : 'Reveal the generating model'}
      </button>
      {#if reveal && builtin}
        <span class="reveal__truth">
          k = {builtin.k} · main loading {fmt(params.mainLoading)} · cross-loading {fmt(params.crossLoading)}
        </span>
      {/if}
    </div>

    <figure class="chart-cell">
      <figcaption>Sample eigenvalues (solid) vs Horn's (1965) parallel-analysis mean (dashed) vs Kaiser's rule y = 1 (dotted)</figcaption>
      <div class="chart" bind:this={screeEl} role="img" aria-label="Scree plot"></div>
    </figure>
  </SimPanel>

  {#if builtin}
    <div class="sim-readout">
      <DynamicSentence
        template={'At n = {n} parallel analysis retains {pa} factors, Kaiser’s rule retains {kaiser}, and the true model has k = {k}.'}
        values={{ n: builtin.n, pa: builtin.paRetained, kaiser: builtin.kaiserRetained, k: builtin.k }}
      />
      <DynamicSentence
        template={'Tucker’s congruence coefficient between the rotated estimate and the true loadings is {congruence} (mean over {k} factors); values above 0.95 are considered a good match.'}
        values={{
          congruence: builtin.match.congruence.map((c) => fmt(Math.abs(c))).join(', '),
          k: builtin.k,
        }}
      />
    </div>

    <div class="tables">
      <figure class="chart-cell">
        <figcaption>Rotated (varimax) loading matrix — items × factors</figcaption>
        {@render loadingTable(
          Array.from({ length: builtin.p }, (_, i) => `item${i + 1}`),
          alignedRotated ?? builtin.rotated,
          builtin.extraction.communalities
        )}
      </figure>

      {#if reveal}
        <figure class="chart-cell">
          <figcaption>True generating loading matrix Λ — items × factors</figcaption>
          {@render loadingTable(
            Array.from({ length: builtin.p }, (_, i) => `item${i + 1}`),
            builtin.trueLambda,
            null
          )}
        </figure>
      {/if}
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

  .tables {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 20rem), 1fr));
    gap: var(--space-m);
  }

  .efa-table {
    border-collapse: collapse;
    width: 100%;
    font-size: var(--step--1);
    margin-top: var(--space-s);
  }
  .efa-table th,
  .efa-table td {
    text-align: left;
    padding: var(--space-2xs) var(--space-s);
    border-bottom: 1px solid var(--line);
  }
  .efa-table thead th {
    color: var(--ink-soft);
    font-weight: 600;
    border-bottom: 1px solid var(--line-strong);
  }
  .efa-table .num {
    text-align: right;
    font-family: var(--font-mono);
    color: var(--ink);
  }
  .efa-table .num.strong {
    color: var(--accent);
    font-weight: 600;
  }

  .itemcount {
    display: grid;
    gap: var(--space-2xs);
    margin-bottom: var(--space-m);
  }
  .itemcount__hint {
    margin: 0;
    font-size: var(--step--1);
    color: var(--ink-faint);
  }
  .control__label {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: var(--space-xs);
    font-size: var(--step--1);
    font-weight: 600;
    color: var(--ink-soft);
  }
  .control__value {
    font-family: var(--font-mono);
    font-weight: 400;
    color: var(--accent);
  }
  .itemcount input[type='range'] {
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
    display: grid;
    gap: var(--space-s);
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
