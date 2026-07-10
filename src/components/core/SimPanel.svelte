<script lang="ts" module>
  export type ParamType = 'int' | 'float' | 'select';

  export interface SelectOption {
    label: string;
    value: string;
  }

  export interface ParamSpec {
    key: string;
    label: string;
    type: ParamType;
    min?: number;
    max?: number;
    step?: number;
    default?: number | string;
    /** for type: 'select' — strings or {label, value} objects */
    options?: (string | SelectOption)[];
  }

  export interface Preset {
    label: string;
    values: Record<string, number | string>;
  }

  export interface SimState {
    values: Record<string, number | string>;
    seed: number;
  }

  export const INITIAL_SEED = 12345;

  function normalizeOptions(spec: ParamSpec): SelectOption[] {
    return (spec.options ?? []).map((o) =>
      typeof o === 'string' ? { label: o, value: o } : o
    );
  }

  function defaultsFromSchema(schema: ParamSpec[]): Record<string, number | string> {
    const out: Record<string, number | string> = {};
    for (const p of schema) {
      if (p.default !== undefined) {
        out[p.key] = p.default;
      } else if (p.type === 'select') {
        out[p.key] = normalizeOptions(p)[0]?.value ?? '';
      } else {
        out[p.key] = p.min ?? 0;
      }
    }
    return out;
  }

  /**
   * The exact state SimPanel lands on at mount: schema defaults merged with the
   * first preset, plus the initial seed. Parents that consume `onchange` MUST
   * initialize their own state with this so the server-rendered HTML agrees
   * with the controls before hydration (fixes the "frozen at schema defaults"
   * SSR mismatch found in Phase 1 verification).
   */
  export function initialSimState(schema: ParamSpec[], presets: Preset[] = []): SimState {
    return {
      values: { ...defaultsFromSchema(schema), ...(presets[0]?.values ?? {}) },
      seed: INITIAL_SEED,
    };
  }
</script>

<script lang="ts">
  import { onMount } from 'svelte';
  import { nextSeed } from '../../lib/rng';

  interface Props {
    schema: ParamSpec[];
    presets?: Preset[];
    /** Fired with a plain snapshot whenever values or seed change. */
    onchange?: (state: SimState) => void;
    /** Return the current data as CSV text (enables the Download data button). */
    getCSV?: () => string;
    /** Return the current chart's <svg> (enables the Download plot button). */
    getSVG?: () => SVGSVGElement | null;
    /** Chart area, rendered below the controls. */
    children?: import('svelte').Snippet;
  }

  let {
    schema,
    presets = [],
    onchange,
    getCSV,
    getSVG,
    children,
  }: Props = $props();

  // Land on the first preset (never blank controls), merged over schema defaults.
  const initial = initialSimState(schema, presets);

  let values = $state<Record<string, number | string>>(initial.values);
  let seed = $state(initial.seed);
  let locked = $state(false);
  let activePreset = $state<number>(presets.length > 0 ? 0 : -1);

  /**
   * Emit a plain snapshot to the parent. Called explicitly and synchronously
   * from every mutation site (NOT from an $effect): the effect-based bridge
   * proved fragile in the production build, and explicit calls make the
   * control -> model data flow deterministic. Also called once on mount for
   * parents that do not seed their state with initialSimState().
   */
  function emit() {
    onchange?.({ values: { ...$state.snapshot(values) }, seed });
  }

  onMount(() => {
    emit();
  });

  function applyPreset(i: number) {
    const preset = presets[i];
    if (!preset) return;
    values = { ...initialSimState(schema).values, ...preset.values };
    activePreset = i;
    emit();
  }

  function updateValue(spec: ParamSpec, raw: string) {
    if (spec.type === 'select') {
      values = { ...values, [spec.key]: raw };
    } else {
      const n = Number(raw);
      values = { ...values, [spec.key]: spec.type === 'int' ? Math.round(n) : n };
    }
    activePreset = -1; // no longer a named preset
    emit();
  }

  function updateSeed(raw: string) {
    seed = Math.trunc(Number(raw)) >>> 0;
    emit();
  }

  function reroll() {
    if (locked) return;
    seed = nextSeed(seed);
    emit();
  }

  function toggleLock() {
    locked = !locked;
  }

  function download(filename: string, content: string | Blob, mime: string) {
    const blob = content instanceof Blob ? content : new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function downloadData() {
    if (!getCSV) return;
    download('methodlab-data.csv', getCSV(), 'text/csv;charset=utf-8');
  }

  function downloadPlot() {
    if (!getSVG) return;
    const svg = getSVG();
    if (!svg) return;
    const clone = svg.cloneNode(true) as SVGSVGElement;
    clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    const text = new XMLSerializer().serializeToString(clone);
    download('methodlab-plot.svg', '<?xml version="1.0" encoding="UTF-8"?>\n' + text, 'image/svg+xml');
  }

  function displayValue(spec: ParamSpec): string {
    const v = values[spec.key];
    if (spec.type === 'float' && typeof v === 'number') {
      return v.toFixed(2);
    }
    return String(v);
  }
</script>

<section class="simpanel" aria-label="Simulation controls">
  {#if presets.length > 0}
    <div class="simpanel__presets" role="group" aria-label="Presets">
      {#each presets as preset, i (preset.label)}
        <button
          type="button"
          class="chip"
          class:chip--active={activePreset === i}
          aria-pressed={activePreset === i}
          onclick={() => applyPreset(i)}
        >
          {preset.label}
        </button>
      {/each}
    </div>
  {/if}

  <div class="simpanel__controls">
    {#each schema as spec (spec.key)}
      <div class="control">
        <label class="control__label" for={`ctl-${spec.key}`}>
          {spec.label}
          <span class="control__value">{displayValue(spec)}</span>
        </label>
        {#if spec.type === 'select'}
          <select
            id={`ctl-${spec.key}`}
            value={String(values[spec.key])}
            onchange={(e) => updateValue(spec, e.currentTarget.value)}
          >
            {#each normalizeOptions(spec) as opt (opt.value)}
              <option value={opt.value}>{opt.label}</option>
            {/each}
          </select>
        {:else}
          <input
            id={`ctl-${spec.key}`}
            type="range"
            min={spec.min}
            max={spec.max}
            step={spec.step ?? (spec.type === 'int' ? 1 : 'any')}
            value={Number(values[spec.key])}
            oninput={(e) => updateValue(spec, e.currentTarget.value)}
          />
        {/if}
      </div>
    {/each}
  </div>

  <div class="simpanel__seed">
    <div class="seed">
      <label class="seed__label" for="ctl-seed">Seed</label>
      <input
        id="ctl-seed"
        class="seed__input"
        type="number"
        value={seed}
        readonly={locked}
        oninput={(e) => (seed = Math.trunc(Number(e.currentTarget.value)) >>> 0)}
      />
    </div>
    <div class="simpanel__actions">
      <button type="button" class="btn" onclick={reroll} disabled={locked}>
        Re-roll
      </button>
      <button
        type="button"
        class="btn"
        class:btn--on={locked}
        aria-pressed={locked}
        onclick={toggleLock}
      >
        {locked ? 'Seed locked' : 'Lock seed'}
      </button>
      <button type="button" class="btn" onclick={downloadPlot} disabled={!getSVG}>
        Download plot
      </button>
      <button type="button" class="btn" onclick={downloadData} disabled={!getCSV}>
        Download data
      </button>
    </div>
  </div>

  <div class="simpanel__chart">
    {@render children?.()}
  </div>
</section>

<style>
  .simpanel {
    display: grid;
    gap: var(--space-m);
    padding: var(--space-m);
    border: 1px solid var(--line);
    border-radius: var(--radius-lg);
    background: var(--paper-raised);
    box-shadow: var(--shadow);
  }

  .simpanel__presets {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-xs);
  }

  .chip {
    font-family: var(--font-sans);
    font-size: var(--step--1);
    padding: var(--space-2xs) var(--space-s);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius);
    background: transparent;
    color: var(--ink-soft);
    cursor: pointer;
  }
  .chip:hover {
    border-color: var(--highlight);
    color: var(--ink);
  }
  .chip--active {
    background: var(--accent);
    border-color: var(--accent);
    color: #fff;
  }

  .simpanel__controls {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 15rem), 1fr));
    gap: var(--space-m);
  }

  .control {
    display: grid;
    gap: var(--space-2xs);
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

  .control input[type='range'] {
    width: 100%;
    accent-color: var(--highlight);
  }

  .control select {
    width: 100%;
    padding: var(--space-2xs) var(--space-xs);
    font: inherit;
    font-size: var(--step--1);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius);
    background: var(--paper);
    color: var(--ink);
  }

  .simpanel__seed {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: var(--space-m);
    padding-top: var(--space-m);
    border-top: 1px solid var(--line);
  }

  .seed {
    display: grid;
    gap: var(--space-2xs);
  }

  .seed__label {
    font-size: var(--step--1);
    font-weight: 600;
    color: var(--ink-soft);
  }

  .seed__input {
    width: 11rem;
    padding: var(--space-2xs) var(--space-xs);
    font-family: var(--font-mono);
    font-size: var(--step--1);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius);
    background: var(--paper);
    color: var(--ink);
  }

  .simpanel__actions {
    display: flex;
    flex-wrap: wrap;
    gap: var(--space-xs);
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

  .simpanel__chart {
    overflow-x: auto;
  }
</style>
