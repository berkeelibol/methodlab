<script lang="ts">
  /**
   * DynamicSentence — renders one templated interpretive sentence from values
   * computed in a simulation. Placeholders of the form {key} in `template` are
   * replaced by String(values[key]).
   *
   * This is NOT AI-generated prose: the sentence is a fixed template filled with
   * live simulation numbers, which the text policy explicitly permits.
   */
  interface Props {
    template: string;
    values?: Record<string, string | number>;
  }

  let { template, values = {} }: Props = $props();

  const text = $derived(
    template.replace(/\{(\w+)\}/g, (match, key: string) =>
      key in values ? String(values[key]) : match
    )
  );
</script>

<p class="dynamic-sentence" aria-live="polite">{text}</p>

<style>
  .dynamic-sentence {
    margin: 0;
    padding: var(--space-s) var(--space-m);
    background: var(--highlight-wash);
    border-radius: var(--radius);
    border: 1px solid var(--line);
    font-family: var(--font-serif);
    font-size: var(--step-1);
    line-height: 1.4;
    color: var(--ink);
  }
</style>
