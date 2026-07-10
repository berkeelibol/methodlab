// @ts-check
import { defineConfig } from 'astro/config';
import { unified } from '@astrojs/markdown-remark';
import mdx from '@astrojs/mdx';
import svelte from '@astrojs/svelte';
import sitemap from '@astrojs/sitemap';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// `site` and `base` come from the environment so local dev serves at root
// (BASE_PATH unset → '/') while the GitHub Pages workflow injects the real
// values from the repo context. base MUST keep its trailing slash — the nav
// links and sample-data fetches concatenate onto import.meta.env.BASE_URL.
// Moving to a root-domain host (e.g. Cloudflare Pages) needs no base at all.
export default defineConfig({
  site: process.env.SITE_URL || 'https://example.com',
  base: process.env.BASE_PATH || '/',
  integrations: [
    mdx(),
    svelte(),
    sitemap(),
  ],
  markdown: {
    // Astro 7: math plugins go on the unified() processor (the MDX integration
    // inherits these via extendMarkdownConfig, so KaTeX works in .mdx too).
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [rehypeKatex],
      // Wikipedia excerpts must render character-verbatim: no smart quotes,
      // no en/em-dash or ellipsis substitution.
      smartypants: false,
    }),
  },
});
