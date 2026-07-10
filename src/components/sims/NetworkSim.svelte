<script lang="ts">
  /**
   * NetworkSim — the Gaussian graphical model / partial-correlation network of
   * network psychometrics.
   *
   * A sparse positive-definite precision matrix K defines a ground-truth network
   * (edge_ij = partial correlation = -K_ij / sqrt(K_ii K_jj)). n multivariate-
   * normal observations are drawn from N(0, K^{-1}); the sample covariance is
   * inverted (no regularization) to estimate the network. The module shows:
   *   (1) a circular-layout network — edge width proportional to |pcor|, solid
   *       for positive, dashed for negative, faint grey for near-zero; the true
   *       network is drawn beside the estimate when "Reveal" is on;
   *   (2) an edge-stability strip — per-edge estimates across independent
   *       re-rolls of the same model, with the true value marked as a tick.
   * When n <= p the sample covariance is singular and a warning replaces the
   * charts instead of showing garbage.
   *
   * All model logic lives in src/lib/stats/ggm.ts (pure, seeded, tested). This
   * component is control + view wiring only.
   *
   * mode="upload": the visitor maps 3-8 numeric item columns; the same estimator
   * runs on the uploaded data, with a nonparametric bootstrap stability strip.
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
    generateGgm,
    ingestGgm,
    type GgmParams,
    type GgmResult,
    type GgmUploadResult,
    type Structure,
    type EdgeStability,
  } from '../../lib/stats/ggm';

  interface Props {
    mode?: 'builtin' | 'upload';
  }
  let { mode = 'builtin' }: Props = $props();

  const NEAR_ZERO = 0.1;

  // ---- controls -----------------------------------------------------------
  const schema: ParamSpec[] = [
    {
      key: 'structure',
      label: 'Structure',
      type: 'select',
      default: 'chain',
      options: [
        { label: 'Sparse chain', value: 'chain' },
        { label: 'Hub node', value: 'hub' },
        { label: 'Empty (independence)', value: 'empty' },
      ],
    },
    { key: 'nodes', label: 'Nodes p', type: 'int', min: 4, max: 8, step: 1, default: 6 },
    { key: 'n', label: 'Sample size n', type: 'int', min: 4, max: 500, step: 1, default: 200 },
    { key: 'strength', label: 'Edge strength', type: 'float', min: 0.1, max: 0.6, step: 0.05, default: 0.4 },
  ];

  const presets: Preset[] = [
    { label: 'Sparse chain', values: { structure: 'chain', nodes: 6, n: 200, strength: 0.4 } },
    { label: 'Hub node', values: { structure: 'hub', nodes: 6, n: 200, strength: 0.35 } },
    { label: 'Empty network (independence)', values: { structure: 'empty', nodes: 6, n: 200, strength: 0.4 } },
    { label: 'Tiny n: unstable edges', values: { structure: 'chain', nodes: 6, n: 8, strength: 0.4 } },
  ];

  // ---- state --------------------------------------------------------------
  let sim = $state<SimState>(initialSimState(schema, presets));
  let reveal = $state(false);

  // upload-mode state
  let itemCount = $state(6);
  let uploadRows = $state<Record<string, string>[] | null>(null);
  let uploadKeys = $state<string[]>([]);
  let uploadError = $state('');
  let sampleLoading = $state(false);

  const params = $derived<GgmParams>({
    structure: (sim.values.structure as Structure) ?? 'chain',
    nodes: Number(sim.values.nodes ?? 6),
    n: Number(sim.values.n ?? 200),
    strength: Number(sim.values.strength ?? 0.4),
  });

  const builtin = $derived<GgmResult | null>(
    mode === 'builtin' ? generateGgm(params, sim.seed) : null
  );

  const upload = $derived<GgmUploadResult | null>(
    mode === 'upload' && uploadRows ? ingestGgm(uploadRows, uploadKeys, sim.seed) : null
  );

  // labels for the current network
  const labels = $derived<string[]>(
    mode === 'upload'
      ? uploadKeys
      : Array.from({ length: params.nodes }, (_, i) => String(i + 1))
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
      const url = `${import.meta.env.BASE_URL}data/sample-network.csv`;
      const text = await (await fetch(url)).text();
      const parsed = Papa.parse<Record<string, string>>(text, { header: true, skipEmptyLines: true });
      const cols = (parsed.meta.fields ?? []).slice(0, 8);
      itemCount = cols.length;
      uploadKeys = cols;
      uploadRows = parsed.data;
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

  // ---- upload readout helpers (pure) --------------------------------------
  function topEdge(u: GgmUploadResult): { i: number; j: number; v: number } | null {
    let best: { i: number; j: number; v: number } | null = null;
    for (const e of u.edges) {
      if (!Number.isFinite(e.estP)) continue;
      if (!best || Math.abs(e.estP) > Math.abs(best.v)) best = { i: e.i, j: e.j, v: e.estP };
    }
    return best;
  }
  function topEdgeLabel(u: GgmUploadResult): string {
    const t = topEdge(u);
    return t ? `${u.items[t.i]}–${u.items[t.j]}` : '—';
  }
  function topEdgeVal(u: GgmUploadResult): number {
    const t = topEdge(u);
    return t ? t.v : NaN;
  }
  function aboveCount(u: GgmUploadResult): number {
    return u.edges.filter((e) => Number.isFinite(e.estP) && Math.abs(e.estP) > NEAR_ZERO).length;
  }

  // ---- network SVG (circular layout, plain SVG) ---------------------------
  const SVGNS = 'http://www.w3.org/2000/svg';

  function ink(name: string): string {
    if (typeof window === 'undefined') return '#000';
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#000';
  }

  function buildNetworkSVG(matrix: number[][], labs: string[], size: number): SVGSVGElement {
    const p = labs.length;
    const svg = document.createElementNS(SVGNS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${size} ${size}`);
    svg.setAttribute('width', String(size));
    svg.setAttribute('height', String(size));
    svg.setAttribute('font-family', 'var(--font-sans)');

    const cx = size / 2;
    const cy = size / 2;
    const R = size / 2 - 30;
    const pos = labs.map((_, i) => {
      const a = -Math.PI / 2 + (2 * Math.PI * i) / p;
      return { x: cx + R * Math.cos(a), y: cy + R * Math.sin(a) };
    });

    const inkStrong = ink('--line-strong') || '#333';
    const inkColor = ink('--ink') || '#111';
    const faint = ink('--line') || '#ccc';

    // edges first (below nodes)
    for (let i = 0; i < p; i++) {
      for (let j = i + 1; j < p; j++) {
        const v = matrix?.[i]?.[j];
        if (v === undefined || !Number.isFinite(v)) continue;
        const abs = Math.abs(v);
        const line = document.createElementNS(SVGNS, 'line');
        line.setAttribute('x1', String(pos[i].x));
        line.setAttribute('y1', String(pos[i].y));
        line.setAttribute('x2', String(pos[j].x));
        line.setAttribute('y2', String(pos[j].y));
        if (abs < NEAR_ZERO) {
          line.setAttribute('stroke', faint);
          line.setAttribute('stroke-width', '0.75');
          line.setAttribute('stroke-opacity', '0.7');
        } else {
          line.setAttribute('stroke', inkColor);
          line.setAttribute('stroke-width', String(1 + Math.min(abs, 0.8) * 7));
          if (v < 0) line.setAttribute('stroke-dasharray', '5 3');
        }
        svg.appendChild(line);
      }
    }

    // nodes on top
    for (let i = 0; i < p; i++) {
      const c = document.createElementNS(SVGNS, 'circle');
      c.setAttribute('cx', String(pos[i].x));
      c.setAttribute('cy', String(pos[i].y));
      c.setAttribute('r', '11');
      c.setAttribute('fill', ink('--paper') || '#fff');
      c.setAttribute('stroke', inkStrong);
      c.setAttribute('stroke-width', '1.25');
      svg.appendChild(c);

      const t = document.createElementNS(SVGNS, 'text');
      t.setAttribute('x', String(pos[i].x));
      t.setAttribute('y', String(pos[i].y));
      t.setAttribute('text-anchor', 'middle');
      t.setAttribute('dominant-baseline', 'central');
      t.setAttribute('font-size', '11');
      t.setAttribute('fill', inkColor);
      const s = labs[i];
      t.textContent = s.length > 4 ? s.slice(0, 4) : s;
      svg.appendChild(t);
    }
    return svg;
  }

  let netEl = $state<HTMLDivElement | null>(null);
  let stripEl = $state<HTMLDivElement | null>(null);

  function widthOf(el: HTMLDivElement | null): number {
    return Math.max(280, el?.clientWidth || 320);
  }

  // current active estimate + singular flag, unified across modes
  const activeEstPcor = $derived<number[][] | null>(
    mode === 'builtin'
      ? builtin?.estimate.pcor ?? null
      : upload?.estimate?.pcor ?? null
  );
  const activeTruePcor = $derived<number[][] | null>(
    mode === 'builtin' ? builtin?.truePcor ?? null : null
  );
  const activeSingular = $derived<boolean>(
    mode === 'builtin' ? builtin?.singular ?? false : upload?.singular ?? false
  );
  const activeStability = $derived<EdgeStability[]>(
    mode === 'builtin' ? builtin?.stability ?? [] : upload?.stability ?? []
  );

  // ---- network render -----------------------------------------------------
  $effect(() => {
    if (!netEl) return;
    netEl.replaceChildren();
    if (activeSingular || !activeEstPcor) return;

    const total = widthOf(netEl);
    const showBoth = mode === 'builtin' && reveal && activeTruePcor;
    if (showBoth) {
      const each = Math.min(300, Math.floor((total - 24) / 2));
      const wrap = document.createElement('div');
      wrap.className = 'net-pair';
      for (const [title, mat] of [
        ['True network', activeTruePcor as number[][]],
        ['Estimated network', activeEstPcor],
      ] as [string, number[][]][]) {
        const cell = document.createElement('div');
        cell.className = 'net-cell';
        const cap = document.createElement('div');
        cap.className = 'net-cap';
        cap.textContent = title;
        cell.appendChild(cap);
        cell.appendChild(buildNetworkSVG(mat, labels, each));
        wrap.appendChild(cell);
      }
      netEl.appendChild(wrap);
    } else {
      const size = Math.min(340, total);
      netEl.appendChild(buildNetworkSVG(activeEstPcor, labels, size));
    }
  });

  // ---- edge-stability strip -----------------------------------------------
  $effect(() => {
    if (!stripEl) return;
    stripEl.replaceChildren();
    if (activeSingular || activeStability.length === 0) return;

    const hasTruth = mode === 'builtin';
    // sort edges: strongest (by truth, else median |estimate|) on top
    const withKey = activeStability.map((s) => {
      const finite = s.values.filter(Number.isFinite);
      const sorted = finite.slice().sort((a, b) => a - b);
      const median = sorted.length ? sorted[Math.floor(sorted.length / 2)] : 0;
      const key = hasTruth ? Math.abs(s.trueP) : Math.abs(median);
      return { s, median, key };
    });
    withKey.sort((a, b) => b.key - a.key);

    const rows: { edge: string; v: number }[] = [];
    const ticks: { edge: string; t: number }[] = [];
    for (const { s } of withKey) {
      const edge = `${labels[s.i]}–${labels[s.j]}`;
      for (const v of s.values) if (Number.isFinite(v)) rows.push({ edge, v });
      if (hasTruth && Number.isFinite(s.trueP)) ticks.push({ edge, t: s.trueP });
    }
    const order = withKey.map(({ s }) => `${labels[s.i]}–${labels[s.j]}`);

    const marks = [
      Plot.ruleX([0], { stroke: 'var(--line-strong)', strokeOpacity: 0.5 }),
      Plot.dot(rows, {
        x: 'v',
        y: 'edge',
        r: 2,
        fill: 'var(--highlight)',
        fillOpacity: 0.45,
      }),
    ];
    if (hasTruth) {
      marks.push(
        Plot.tickX(ticks, { x: 't', y: 'edge', stroke: 'var(--accent)', strokeWidth: 2.5 })
      );
    }

    stripEl.replaceChildren(
      Plot.plot({
        width: widthOf(stripEl),
        height: Math.max(160, order.length * 22 + 46),
        marginLeft: 58,
        marginBottom: 34,
        style: { fontFamily: 'var(--font-sans)' },
        x: { label: 'estimated partial correlation →', domain: [-1, 1], grid: true },
        y: { label: null, domain: order },
        marks,
      })
    );
  });

  // ---- downloads ----------------------------------------------------------
  function getSVG(): SVGSVGElement | null {
    return netEl?.querySelector('svg') ?? null;
  }
  function getCSV(): string {
    const data = mode === 'builtin' ? builtin?.data : null;
    const labs = labels;
    const lines = [labs.map((l) => `item_${l}`).join(',')];
    if (data) for (const row of data) lines.push(row.map((x) => x.toFixed(6)).join(','));
    return lines.join('\n') + '\n';
  }

  // ---- reveal readout -----------------------------------------------------
  const trueEdgeCount = $derived(
    builtin ? builtin.edges.filter((e) => e.structural).length : 0
  );
</script>

{#if mode === 'upload'}
  <div class="itemcount">
    <label class="control__label" for="ggm-itemcount">
      Number of item columns
      <span class="control__value">{itemCount}</span>
    </label>
    <input
      id="ggm-itemcount"
      type="range"
      min="3"
      max="8"
      step="1"
      value={itemCount}
      oninput={(e) => (itemCount = Number(e.currentTarget.value))}
    />
    <p class="itemcount__hint">Map {itemCount} numeric item columns (3–8). Rows with any blank or non-numeric item cell are dropped.</p>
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
      values={{ dropped: upload.droppedCount, total: upload.totalCount, kept: upload.n, p: upload.nodes }}
    />

    {#if upload.singular}
      <p class="notice notice--error" role="alert">
        The sample covariance is singular because n = {upload.n} is not greater than p = {upload.nodes}.
        With no regularization the partial correlations cannot be estimated. Provide more than {upload.nodes} complete rows.
      </p>
    {:else if upload.estimate?.pcor}
      <figure class="chart-cell">
        <figcaption>Estimated partial-correlation network — solid = positive, dashed = negative, width ∝ |pcor|, faint grey = near-zero (|pcor| &lt; 0.1)</figcaption>
        <div class="chart chart--center" bind:this={netEl} role="img" aria-label="Estimated partial-correlation network"></div>
      </figure>

      <figure class="chart-cell">
        <figcaption>Bootstrap edge stability — each dot is one resample's estimate</figcaption>
        <div class="chart" bind:this={stripEl} role="img" aria-label="Bootstrap edge stability strip"></div>
      </figure>

      <DynamicSentence
        template={'Across {p} items the strongest estimated edge is {topEdge} at {topVal}; {above} of {pairs} pairs exceed |pcor| = 0.1.'}
        values={{
          p: upload.nodes,
          topEdge: topEdgeLabel(upload),
          topVal: fmt(topEdgeVal(upload)),
          above: aboveCount(upload),
          pairs: upload.edges.length,
        }}
      />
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
          {builtin.structure} · {trueEdgeCount} true edges · edge strength {fmt(builtin.strength, 2)}
        </span>
      {/if}
    </div>

    {#if activeSingular}
      <p class="notice notice--error" role="alert">
        The sample covariance is singular because n = {params.n} is not greater than p = {params.nodes}.
        With no regularization the partial correlations cannot be estimated — raise n above {params.nodes}.
      </p>
    {:else}
      <figure class="chart-cell">
        <figcaption>
          {reveal ? 'True (left) vs estimated (right) network' : 'Estimated partial-correlation network'}
          — solid = positive, dashed = negative, width ∝ |pcor|, faint grey = near-zero (|pcor| &lt; 0.1)
        </figcaption>
        <div class="chart chart--center" bind:this={netEl} role="img" aria-label="Partial-correlation network"></div>
      </figure>

      <figure class="chart-cell">
        <figcaption>Edge stability across {30} re-rolls of the same model — orange tick = true value</figcaption>
        <div class="chart" bind:this={stripEl} role="img" aria-label="Edge stability strip"></div>
      </figure>
    {/if}
  </SimPanel>

  {#if builtin && !builtin.singular}
    <div class="sim-readout">
      <DynamicSentence
        template={'At n = {n} the mean absolute error of the {pairs} estimated edges is {mae}; {falseEdges} of the {zeros} true-zero edges are estimated above |pcor| = 0.1.'}
        values={{
          n: builtin.n,
          pairs: builtin.edges.length,
          mae: fmt(builtin.mae),
          falseEdges: builtin.falseEdges,
          zeros: builtin.edges.filter((e) => Math.abs(e.trueP) < 1e-9).length,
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
  .chart--center {
    display: flex;
    justify-content: center;
  }
  .chart :global(svg) {
    max-width: 100%;
    height: auto;
    font-family: var(--font-sans);
  }
  .chart :global(.net-pair) {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-m);
    justify-content: center;
    width: 100%;
  }
  .chart :global(.net-cell) {
    display: flex;
    flex-direction: column;
    align-items: center;
  }
  .chart :global(.net-cap) {
    font-size: var(--step--1);
    font-weight: 600;
    color: var(--ink-soft);
    margin-bottom: var(--space-2xs);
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
