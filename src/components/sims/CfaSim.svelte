<script lang="ts">
  /**
   * CfaSim — one-factor confirmatory factor analysis (CFA) on the correlation
   * structure of p standardized items.
   *
   * A true loading vector (a single common magnitude per item, "loading
   * strength") plus unique variances 1 - lambda^2 define a model-implied
   * correlation matrix; n observations are drawn from it (or, under the
   * "two-factor truth" structure, from a TRUE two-factor model whose two
   * factors correlate at a fixed constant). The one-factor model is always
   * FIT to the sample correlation matrix via maximum likelihood (Nelder-Mead
   * over the loadings), giving chi-square, df, RMSEA, CFI, and TLI. Under the
   * two-factor truth, the one-factor fit is misspecified and its fit indices
   * are visibly worse — the module's key failure-mode demonstration.
   *
   * All model logic lives in src/lib/stats/cfa.ts (pure, seeded, tested,
   * reusing matInverse/cholesky from ggm.ts). This component is control +
   * view wiring only.
   *
   * Charts: (1) a plain SVG path diagram — one "Factor" node, one line per
   * item labeled with its fitted loading; on Reveal, each item's true loading
   * (and true factor, under the two-factor truth) is printed alongside; (2) a
   * plain HTML table of the residual correlations S - Sigma(theta*), sorted
   * by |residual| descending, since large residuals are the visual tell for
   * misspecification (chosen over a colored heat-strip: a plain sorted table
   * keeps to the site's plain-design principle — no color gradients).
   *
   * mode="upload": the visitor maps 5-10 numeric item columns; the same
   * fitOneFactor runs on the uploaded data's sample correlation matrix.
   */
  import SimPanel, {
    initialSimState,
    type ParamSpec,
    type Preset,
    type SimState,
  } from '../core/SimPanel.svelte';
  import DataUpload, { type MappedData } from '../core/DataUpload.svelte';
  import DynamicSentence from '../core/DynamicSentence.svelte';
  import {
    generateCfa,
    ingestCfa,
    type CfaParams,
    type CfaResult,
    type CfaUploadResult,
    type TrueStructure,
    type FitResult,
  } from '../../lib/stats/cfa';

  interface Props {
    mode?: 'builtin' | 'upload';
  }
  let { mode = 'builtin' }: Props = $props();

  // ---- controls -------------------------------------------------------------
  const schema: ParamSpec[] = [
    {
      key: 'structure',
      label: 'Generating model',
      type: 'select',
      default: 'one-factor',
      options: [
        { label: 'One-factor (correctly specified)', value: 'one-factor' },
        { label: 'Two-factor truth (misspecified fit)', value: 'two-factor' },
      ],
    },
    { key: 'items', label: 'Items p', type: 'int', min: 5, max: 10, step: 1, default: 6 },
    {
      key: 'loadingStrength',
      label: 'True loading strength',
      type: 'float',
      min: 0.2,
      max: 0.9,
      step: 0.05,
      default: 0.6,
    },
    { key: 'n', label: 'Sample size n', type: 'int', min: 10, max: 5000, step: 10, default: 500 },
  ];

  const presets: Preset[] = [
    {
      label: 'Good fit, large n',
      values: { structure: 'one-factor', items: 6, loadingStrength: 0.7, n: 500 },
    },
    {
      label: 'Weak loadings, small n',
      values: { structure: 'one-factor', items: 6, loadingStrength: 0.35, n: 40 },
    },
    {
      label: 'Model misspecification',
      values: { structure: 'two-factor', items: 8, loadingStrength: 0.7, n: 500 },
    },
    {
      label: 'Perfect population fit',
      values: { structure: 'one-factor', items: 6, loadingStrength: 0.85, n: 5000 },
    },
  ];

  // ---- state ------------------------------------------------------------
  let sim = $state<SimState>(initialSimState(schema, presets));
  let reveal = $state(false);

  // upload-mode state
  let itemCount = $state(6);
  let uploadRows = $state<Record<string, string>[] | null>(null);
  let uploadKeys = $state<string[]>([]);
  let uploadError = $state('');
  let sampleLoading = $state(false);

  const params = $derived<CfaParams>({
    structure: (sim.values.structure as TrueStructure) ?? 'one-factor',
    items: Number(sim.values.items ?? 6),
    loadingStrength: Number(sim.values.loadingStrength ?? 0.6),
    n: Number(sim.values.n ?? 500),
  });

  const builtin = $derived<CfaResult | null>(
    mode === 'builtin' ? generateCfa(params, sim.seed) : null
  );

  const upload = $derived<CfaUploadResult | null>(
    mode === 'upload' && uploadRows ? ingestCfa(uploadRows, uploadKeys, sim.seed) : null
  );

  const labels = $derived<string[]>(
    mode === 'upload'
      ? uploadKeys
      : Array.from({ length: params.items }, (_, i) => `item${i + 1}`)
  );

  // ---- upload handlers ----------------------------------------------------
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
      const url = `${import.meta.env.BASE_URL}data/sample-cfa.csv`;
      const text = await (await fetch(url)).text();
      const parsed = Papa.parse<Record<string, string>>(text, { header: true, skipEmptyLines: true });
      const cols = (parsed.meta.fields ?? []).slice(0, 10);
      itemCount = cols.length;
      uploadKeys = cols;
      uploadRows = parsed.data;
    } catch (err) {
      uploadError = `Could not load the bundled example: ${(err as Error).message}`;
    } finally {
      sampleLoading = false;
    }
  }

  // ---- formatting -----------------------------------------------------------
  function fmt(x: number | undefined | null, d = 3): string {
    return typeof x === 'number' && Number.isFinite(x) ? x.toFixed(d) : '—';
  }

  // ---- unified active state across modes -------------------------------
  const activeFit = $derived<FitResult | null>(mode === 'builtin' ? builtin?.fit ?? null : upload?.fit ?? null);
  const activeSingular = $derived<boolean>(
    mode === 'builtin' ? builtin?.singular ?? false : upload?.singular ?? false
  );
  const activeResidual = $derived<number[][] | null>(
    mode === 'builtin' ? builtin?.residual ?? null : upload?.residual ?? null
  );
  const activeSampleCorr = $derived<number[][] | null>(
    mode === 'builtin' ? builtin?.sampleCorr ?? null : upload?.sampleCorr ?? null
  );

  // ---- path-diagram SVG (plain SVG, no decorative styling) --------------
  const SVGNS = 'http://www.w3.org/2000/svg';

  function ink(name: string): string {
    if (typeof window === 'undefined') return '#000';
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#000';
  }

  function buildDiagramSVG(
    loadings: number[],
    labs: string[],
    trueLoadings: number[] | null,
    trueGroup: number[] | null,
    width: number
  ): SVGSVGElement {
    const p = labs.length;
    const rowH = 36;
    const height = Math.max(160, p * rowH + 50);
    const svg = document.createElementNS(SVGNS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('width', String(width));
    svg.setAttribute('height', String(height));
    svg.setAttribute('font-family', 'var(--font-sans)');

    const inkStrong = ink('--line-strong') || '#333';
    const inkColor = ink('--ink') || '#111';
    const accent = ink('--accent') || '#a00';
    const paper = ink('--paper') || '#fff';

    const factorX = 56;
    const factorY = height / 2;
    const itemX = width - 90;
    const top = 30;

    // edges + labels first (below nodes)
    for (let i = 0; i < p; i++) {
      const y = top + i * rowH + rowH / 2;
      const l = loadings[i];
      const line = document.createElementNS(SVGNS, 'line');
      line.setAttribute('x1', String(factorX));
      line.setAttribute('y1', String(factorY));
      line.setAttribute('x2', String(itemX));
      line.setAttribute('y2', String(y));
      line.setAttribute('stroke', inkColor);
      line.setAttribute('stroke-width', String(1 + Math.min(Math.abs(l), 0.95) * 5));
      svg.appendChild(line);

      const midX = factorX + (itemX - factorX) * 0.42;
      const midY = factorY + (y - factorY) * 0.42;
      const t = document.createElementNS(SVGNS, 'text');
      t.setAttribute('x', String(midX));
      t.setAttribute('y', String(midY - 4));
      t.setAttribute('font-size', '10.5');
      t.setAttribute('fill', inkColor);
      t.setAttribute('text-anchor', 'middle');
      t.textContent = l.toFixed(2);
      svg.appendChild(t);

      if (trueLoadings) {
        const tt = document.createElementNS(SVGNS, 'text');
        tt.setAttribute('x', String(midX));
        tt.setAttribute('y', String(midY + 10));
        tt.setAttribute('font-size', '10');
        tt.setAttribute('fill', accent);
        tt.setAttribute('text-anchor', 'middle');
        const grp = trueGroup && trueGroup[i] ? ` F${trueGroup[i]}` : '';
        tt.textContent = `true ${trueLoadings[i].toFixed(2)}${grp}`;
        svg.appendChild(tt);
      }
    }

    // item nodes
    for (let i = 0; i < p; i++) {
      const y = top + i * rowH + rowH / 2;
      const c = document.createElementNS(SVGNS, 'circle');
      c.setAttribute('cx', String(itemX));
      c.setAttribute('cy', String(y));
      c.setAttribute('r', '4');
      c.setAttribute('fill', inkColor);
      svg.appendChild(c);

      const lab = document.createElementNS(SVGNS, 'text');
      lab.setAttribute('x', String(itemX + 10));
      lab.setAttribute('y', String(y));
      lab.setAttribute('dominant-baseline', 'central');
      lab.setAttribute('font-size', '11');
      lab.setAttribute('fill', inkColor);
      lab.textContent = labs[i];
      svg.appendChild(lab);
    }

    // factor node (drawn last, on top of the line origins)
    const fc = document.createElementNS(SVGNS, 'circle');
    fc.setAttribute('cx', String(factorX));
    fc.setAttribute('cy', String(factorY));
    fc.setAttribute('r', '22');
    fc.setAttribute('fill', paper);
    fc.setAttribute('stroke', inkStrong);
    fc.setAttribute('stroke-width', '1.5');
    svg.appendChild(fc);
    const ft = document.createElementNS(SVGNS, 'text');
    ft.setAttribute('x', String(factorX));
    ft.setAttribute('y', String(factorY));
    ft.setAttribute('text-anchor', 'middle');
    ft.setAttribute('dominant-baseline', 'central');
    ft.setAttribute('font-size', '10.5');
    ft.setAttribute('fill', inkColor);
    ft.textContent = 'Factor';
    svg.appendChild(ft);

    return svg;
  }

  let diagEl = $state<HTMLDivElement | null>(null);

  function widthOf(el: HTMLDivElement | null): number {
    return Math.max(300, Math.min(460, el?.clientWidth || 380));
  }

  $effect(() => {
    if (!diagEl) return;
    diagEl.replaceChildren();
    if (activeSingular || !activeFit) return;
    const width = widthOf(diagEl);
    const showTrue = mode === 'builtin' && reveal && builtin;
    diagEl.appendChild(
      buildDiagramSVG(
        activeFit.loadings,
        labels,
        showTrue ? builtin!.trueLoadings : null,
        showTrue && builtin!.structure === 'two-factor' ? builtin!.trueGroup : null,
        width
      )
    );
  });

  // ---- residual table rows (sorted by |residual| descending) -------------
  const residualRows = $derived.by(() => {
    if (!activeResidual || !activeSampleCorr) return [] as { pair: string; s: number; sigma: number; resid: number }[];
    const p = labels.length;
    const rows: { pair: string; s: number; sigma: number; resid: number }[] = [];
    for (let i = 0; i < p; i++) {
      for (let j = i + 1; j < p; j++) {
        const resid = activeResidual[i][j];
        rows.push({
          pair: `${labels[i]}–${labels[j]}`,
          s: activeSampleCorr[i][j],
          sigma: activeSampleCorr[i][j] - resid,
          resid,
        });
      }
    }
    rows.sort((a, b) => Math.abs(b.resid) - Math.abs(a.resid));
    return rows;
  });

  // ---- downloads ----------------------------------------------------------
  function getSVG(): SVGSVGElement | null {
    return diagEl?.querySelector('svg') ?? null;
  }
  function getCSV(): string {
    const data = mode === 'builtin' ? builtin?.data : null;
    const labs = labels;
    const lines = [labs.join(',')];
    if (data) for (const row of data) lines.push(row.map((x) => x.toFixed(6)).join(','));
    return lines.join('\n') + '\n';
  }
</script>

{#if mode === 'upload'}
  <div class="itemcount">
    <label class="control__label" for="cfa-itemcount">
      Number of item columns
      <span class="control__value">{itemCount}</span>
    </label>
    <input
      id="cfa-itemcount"
      type="range"
      min="5"
      max="10"
      step="1"
      value={itemCount}
      oninput={(e) => (itemCount = Number(e.currentTarget.value))}
    />
    <p class="itemcount__hint">Map {itemCount} numeric item columns (5–10). Rows with any blank or non-numeric item cell are dropped.</p>
  </div>

  {#key itemCount}
    <DataUpload roles={roles} minRows={itemCount + 1} ondata={onUpload} />
  {/key}

  <div class="sample-load">
    <button type="button" class="btn" onclick={loadSample} disabled={sampleLoading}>
      {sampleLoading ? 'Loading…' : 'Load the bundled sample dataset'}
    </button>
    <span class="sample-load__hint">6 items, wide format</span>
  </div>

  {#if uploadError}
    <p class="notice notice--error" role="alert">{uploadError}</p>
  {/if}

  {#if upload}
    <DynamicSentence
      template={'{dropped} of {total} rows were dropped (incomplete or non-numeric); {kept} rows across {p} items were kept.'}
      values={{ dropped: upload.droppedCount, total: upload.totalCount, kept: upload.n, p: upload.p }}
    />

    {#if upload.singular}
      <p class="notice notice--error" role="alert">
        The sample correlation matrix is singular because n = {upload.n} is not greater than p = {upload.p}.
        The fit function is undefined. Provide more than {upload.p} complete rows.
      </p>
    {:else if upload.fit}
      <figure class="chart-cell">
        <figcaption>Fitted one-factor path diagram — line width ∝ |loading|, label = fitted loading</figcaption>
        <div class="chart chart--center" bind:this={diagEl} role="img" aria-label="Fitted one-factor path diagram"></div>
      </figure>

      <DynamicSentence
        template={'χ² = {chisq} (df = {df}); RMSEA = {rmsea}; χ²/df = {ratio}.'}
        values={{
          chisq: fmt(upload.fit.chiSq, 1),
          df: upload.fit.df,
          rmsea: fmt(upload.fit.rmsea),
          ratio: fmt(upload.fit.chiSq / upload.fit.df, 2),
        }}
      />

      <figure class="chart-cell">
        <figcaption>Residual correlations (S − Σ(θ*)), sorted by |residual| descending</figcaption>
        <div class="residual-table">
          <table>
            <thead><tr><th>Pair</th><th>S</th><th>Σ(θ*)</th><th>Residual</th></tr></thead>
            <tbody>
              {#each residualRows as r (r.pair)}
                <tr>
                  <td>{r.pair}</td>
                  <td>{fmt(r.s)}</td>
                  <td>{fmt(r.sigma)}</td>
                  <td class:resid-big={Math.abs(r.resid) > 0.1}>{fmt(r.resid)}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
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
          {builtin.structure === 'two-factor' ? `two-factor truth, r(F1,F2) = ${fmt(builtin.factorCorr, 2)}` : 'one-factor truth'}
          · loading strength {fmt(builtin.loadingStrength, 2)}
        </span>
      {/if}
    </div>

    {#if activeSingular}
      <p class="notice notice--error" role="alert">
        The sample correlation matrix is singular because n = {params.n} is not greater than p = {params.items}.
        The fit function is undefined — raise n above {params.items}.
      </p>
    {:else if activeFit}
      <figure class="chart-cell">
        <figcaption>
          Fitted one-factor path diagram — line width ∝ |loading|, black label = fitted loading{reveal ? ', accent label = true loading' : ''}
        </figcaption>
        <div class="chart chart--center" bind:this={diagEl} role="img" aria-label="Fitted one-factor path diagram"></div>
      </figure>

      <div class="sim-readout">
        <DynamicSentence
          template={'χ² = {chisq} (df = {df}); RMSEA = {rmsea}; χ²/df = {ratio}.'}
          values={{
            chisq: fmt(activeFit.chiSq, 1),
            df: activeFit.df,
            rmsea: fmt(activeFit.rmsea),
            ratio: fmt(activeFit.chiSq / activeFit.df, 2),
          }}
        />
      </div>

      <figure class="chart-cell">
        <figcaption>Residual correlations (S − Σ(θ*)), sorted by |residual| descending</figcaption>
        <div class="residual-table">
          <table>
            <thead><tr><th>Pair</th><th>S</th><th>Σ(θ*)</th><th>Residual</th></tr></thead>
            <tbody>
              {#each residualRows as r (r.pair)}
                <tr>
                  <td>{r.pair}</td>
                  <td>{fmt(r.s)}</td>
                  <td>{fmt(r.sigma)}</td>
                  <td class:resid-big={Math.abs(r.resid) > 0.1}>{fmt(r.resid)}</td>
                </tr>
              {/each}
            </tbody>
          </table>
        </div>
      </figure>
    {/if}
  </SimPanel>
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
  .chart--center {
    display: flex;
    justify-content: center;
  }
  .chart :global(svg) {
    max-width: 100%;
    height: auto;
    font-family: var(--font-sans);
  }

  .residual-table {
    overflow-x: auto;
    border: 1px solid var(--line);
    border-radius: var(--radius);
  }
  .residual-table table {
    width: 100%;
    border-collapse: collapse;
    font-size: var(--step--1);
    font-family: var(--font-mono);
  }
  .residual-table th,
  .residual-table td {
    padding: var(--space-2xs) var(--space-s);
    text-align: right;
    border-bottom: 1px solid var(--line);
  }
  .residual-table th:first-child,
  .residual-table td:first-child {
    text-align: left;
    font-family: var(--font-sans);
  }
  .residual-table thead th {
    font-weight: 600;
    color: var(--ink-soft);
    background: var(--paper-raised);
  }
  .residual-table .resid-big {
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
