<script lang="ts" module>
  export interface MappedData {
    /** column role -> source column name */
    mapping: Record<string, string>;
    /** rows as role-keyed objects */
    rows: Record<string, string>[];
    meta: {
      rowCount: number;
      /** role -> count of missing/empty cells */
      missing: Record<string, number>;
      /** role -> whether every non-missing value parses as a number */
      numeric: Record<string, boolean>;
    };
  }
</script>

<script lang="ts">
  import Papa from 'papaparse';

  interface Props {
    /** roles the module wants mapped, e.g. ['id', 'time', 'value'] */
    roles: string[];
    minRows?: number;
    ondata?: (data: MappedData) => void;
  }

  let { roles, minRows = 1, ondata }: Props = $props();

  const WORKER_THRESHOLD = 1_000_000; // parse in a Web Worker above ~1 MB

  let status = $state<'idle' | 'parsing' | 'ready' | 'error'>('idle');
  let errorMsg = $state('');
  let fields = $state<string[]>([]);
  let rawRows = $state<Record<string, string>[]>([]);
  let mapping = $state<Record<string, string>>({});
  let fileName = $state('');

  function guessColumn(role: string, cols: string[]): string {
    const lc = role.toLowerCase();
    const hit = cols.find((c) => c.toLowerCase() === lc) ??
      cols.find((c) => c.toLowerCase().includes(lc));
    return hit ?? cols[0] ?? '';
  }

  function onFile(e: Event) {
    const input = e.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;

    fileName = file.name;
    status = 'parsing';
    errorMsg = '';

    Papa.parse<Record<string, string>>(file, {
      header: true,
      skipEmptyLines: true,
      worker: file.size > WORKER_THRESHOLD,
      complete: (res) => {
        const cols = (res.meta.fields ?? []).filter((f) => f && f.length > 0);
        if (cols.length === 0) {
          status = 'error';
          errorMsg = 'No columns detected. Is this a CSV with a header row?';
          return;
        }
        fields = cols;
        rawRows = res.data;
        const m: Record<string, string> = {};
        for (const role of roles) m[role] = guessColumn(role, cols);
        mapping = m;
        status = 'ready';
      },
      error: (err) => {
        status = 'error';
        errorMsg = err.message;
      },
    });
  }

  function isNumeric(v: string): boolean {
    if (v === undefined || v === null || v.trim() === '') return false;
    return !Number.isNaN(Number(v));
  }

  // Live validation over the current mapping.
  const report = $derived.by(() => {
    const missing: Record<string, number> = {};
    const numeric: Record<string, boolean> = {};
    for (const role of roles) {
      const col = mapping[role];
      let miss = 0;
      let allNum = rawRows.length > 0;
      for (const row of rawRows) {
        const cell = row[col];
        if (cell === undefined || cell === null || String(cell).trim() === '') {
          miss++;
        } else if (!isNumeric(String(cell))) {
          allNum = false;
        }
      }
      missing[role] = miss;
      numeric[role] = allNum;
    }
    return { missing, numeric, rowCount: rawRows.length };
  });

  const enoughRows = $derived(report.rowCount >= minRows);
  const distinctMapping = $derived(
    new Set(roles.map((r) => mapping[r])).size === roles.length
  );

  function emit() {
    const rows = rawRows.map((row) => {
      const out: Record<string, string> = {};
      for (const role of roles) out[role] = row[mapping[role]];
      return out;
    });
    ondata?.({
      mapping: { ...$state.snapshot(mapping) },
      rows,
      meta: {
        rowCount: report.rowCount,
        missing: report.missing,
        numeric: report.numeric,
      },
    });
  }
</script>

<div class="upload">
  <p class="upload__banner" role="note">
    Your file is processed in your browser and never uploaded.
  </p>

  <label class="upload__file">
    <span class="upload__file-label">Choose a CSV file</span>
    <input type="file" accept=".csv,text/csv" onchange={onFile} />
  </label>

  {#if status === 'parsing'}
    <p class="upload__status">Parsing {fileName}…</p>
  {:else if status === 'error'}
    <p class="upload__status upload__status--error">Could not parse the file: {errorMsg}</p>
  {:else if status === 'ready'}
    <div class="upload__map">
      <h4 class="upload__map-title">Map your columns</h4>
      <div class="upload__roles">
        {#each roles as role (role)}
          <div class="role">
            <label class="role__label" for={`map-${role}`}>{role}</label>
            <select id={`map-${role}`} bind:value={mapping[role]}>
              {#each fields as f (f)}
                <option value={f}>{f}</option>
              {/each}
            </select>
            <p class="role__meta">
              {report.missing[role]} missing ·
              {report.numeric[role] ? 'numeric' : 'non-numeric'}
            </p>
          </div>
        {/each}
      </div>

      <ul class="upload__checks">
        <li class:ok={enoughRows} class:bad={!enoughRows}>
          {report.rowCount} rows (need ≥ {minRows})
        </li>
        <li class:ok={distinctMapping} class:bad={!distinctMapping}>
          {distinctMapping ? 'Each role mapped to a distinct column' : 'Two roles share a column'}
        </li>
      </ul>

      <button
        type="button"
        class="btn"
        disabled={!enoughRows || !distinctMapping}
        onclick={emit}
      >
        Use this mapping
      </button>
    </div>
  {/if}
</div>

<style>
  .upload {
    display: grid;
    gap: var(--space-m);
    padding: var(--space-m);
    border: 1px solid var(--line);
    border-radius: var(--radius-lg);
    background: var(--paper-raised);
  }

  .upload__banner {
    margin: 0;
    padding: var(--space-xs) var(--space-s);
    background: var(--highlight-wash);
    border: 1px solid var(--highlight);
    border-radius: var(--radius);
    font-size: var(--step--1);
    color: var(--ink);
  }

  .upload__file {
    display: grid;
    gap: var(--space-2xs);
    font-size: var(--step--1);
    font-weight: 600;
    color: var(--ink-soft);
  }

  .upload__status {
    margin: 0;
    font-size: var(--step--1);
  }
  .upload__status--error {
    color: var(--accent);
  }

  .upload__map-title {
    font-size: var(--step-1);
    margin-bottom: var(--space-s);
  }

  .upload__roles {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 12rem), 1fr));
    gap: var(--space-m);
  }

  .role {
    display: grid;
    gap: var(--space-2xs);
  }
  .role__label {
    font-size: var(--step--1);
    font-weight: 600;
    text-transform: capitalize;
    color: var(--ink-soft);
  }
  .role select {
    padding: var(--space-2xs) var(--space-xs);
    font: inherit;
    font-size: var(--step--1);
    border: 1px solid var(--line-strong);
    border-radius: var(--radius);
    background: var(--paper);
    color: var(--ink);
  }
  .role__meta {
    margin: 0;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    color: var(--ink-faint);
  }

  .upload__checks {
    list-style: none;
    margin: var(--space-m) 0 0;
    padding: 0;
    display: grid;
    gap: var(--space-2xs);
    font-size: var(--step--1);
  }
  .upload__checks li::before {
    content: '• ';
  }
  .upload__checks .ok {
    color: var(--highlight);
  }
  .upload__checks .bad {
    color: var(--accent);
  }

  .btn {
    justify-self: start;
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
</style>
